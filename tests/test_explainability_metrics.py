import json
import unittest

from engine import simulate
from metrics import summary, deletion_dynamics, deletion_counts
from policies.dtlm import DTLM
from policies.gdsf import GDSF
from policies.lru import LRU


class _StubPolicy:
    """Minimal policy carrying only what the deletion-aggregation metrics read."""

    def __init__(self, deletion_log, warmup_end_ms=None, ttl_active=None, ttl_skipped=None):
        self.deletion_log = deletion_log
        self.warmup_end_ms = warmup_end_ms
        if ttl_active is not None:
            self.ttl_layer_active_scans = ttl_active
        if ttl_skipped is not None:
            self.ttl_layer_skipped_scans = ttl_skipped


class ExplainabilityMetricsTests(unittest.TestCase):
    def test_eviction_only_policy_has_zero_expiry_induced_cold_starts(self):
        functions_info = {
            "a": {"m_i": 1, "c_i": 10},
            "b": {"m_i": 1, "c_i": 10},
            "c": {"m_i": 1, "c_i": 10},
        }
        policy = LRU(M=2, functions_info=functions_info)
        stream = [
            (0, "a", "app", 1),
            (30000, "b", "app", 1),
            (70000, "c", "app", 1),
            (130000, "a", "app", 1),
        ]

        results = simulate(policy, stream, warmup_end_ms=0)
        metrics = summary(results, functions_info, 2, policy=policy, skip_warmup=True)
        breakdown = metrics["cold_start_breakdown"]

        self.assertEqual(breakdown["expiry_induced_cold_starts"], 0)
        self.assertEqual(breakdown["expiry_induced_cold_cost"], 0.0)
        self.assertGreater(breakdown["eviction_induced_cold_starts"], 0)
        self.assertIn("per_function_stats", metrics)
        self.assertEqual(metrics["per_function_stats"]["a"]["request_count"], 2)
        self.assertEqual(metrics["per_function_stats"]["a"]["cold_start_count"], 2)
        self.assertEqual(metrics["per_function_stats"]["b"]["request_count"], 1)
        self.assertEqual(metrics["per_function_stats"]["c"]["request_count"], 1)

    def test_dtlm_collects_both_deletion_reasons_and_utilization_samples(self):
        functions_info = {
            "a": {"m_i": 1, "c_i": 10},
            "b": {"m_i": 1, "c_i": 10},
            "c": {"m_i": 1, "c_i": 10},
            "d": {"m_i": 1, "c_i": 10},
            "e": {"m_i": 1, "c_i": 10},
        }
        policy = DTLM(
            M=3,
            functions_info=functions_info,
            p_deactivate=0.95,
            t_protect_ms=0,
            tau_cold_ms=60000,
            tau_warm_ms=60000,
            tau_hot_ms=60000,
            physical_delete_requires_pressure=False,
        )
        stream = [
            (0, "a", "app", 1),
            (30000, "b", "app", 1),
            (70000, "c", "app", 1),
            (80000, "d", "app", 1),
            (90000, "e", "app", 1),
            (130000, "a", "app", 1),
        ]

        results = simulate(policy, stream, warmup_end_ms=0)
        metrics = summary(results, functions_info, 3, policy=policy, skip_warmup=True)

        reasons = {row["reason"] for row in policy.deletion_log}
        self.assertIn("expiry", reasons)
        self.assertIn("eviction", reasons)

        time_weighted = metrics["utilization_stats"]["time_weighted"]
        self.assertGreater(time_weighted["sample_count"], 0)
        for key in ("mean", "p5", "p50", "p95"):
            self.assertGreaterEqual(time_weighted[key], 0.0)
            self.assertLessEqual(time_weighted[key], 1.0)

    def test_track_c_derived_metrics_on_synthetic_lru_sample(self):
        # Fully hand-traceable LRU(M=3) sample; all ts < 60000 so no TTL scan fires
        # and utilization sampling stays empty (avg falls back to request-weighted mem/M).
        functions_info = {
            "a": {"m_i": 1, "c_i": 10},
            "b": {"m_i": 1, "c_i": 20},
            "c": {"m_i": 1, "c_i": 30},
            "d": {"m_i": 1, "c_i": 40},
        }
        policy = LRU(M=3, functions_info=functions_info)
        stream = [
            (0, "a", "app", 1),      # warmup, excluded by cutoff=1000
            (2000, "b", "app", 1),   # cold initial
            (3000, "c", "app", 1),   # cold initial
            (4000, "a", "app", 1),   # hit
            (5000, "d", "app", 1),   # cold initial, evicts b
            (6000, "b", "app", 1),   # cold eviction_induced, evicts c
            (7000, "a", "app", 1),   # hit
        ]

        results = simulate(policy, stream, warmup_end_ms=1000)
        metrics = summary(results, functions_info, 3, policy=policy, skip_warmup=True)

        # Existing keys remain present.
        for key in (
            "cold_start_rate", "total_cold_start_cost", "avg_memory_utilization",
            "peak_memory_mb", "total_requests", "total_cold_starts",
            "cold_start_breakdown", "utilization_stats", "per_function_stats", "hit_rate",
        ):
            self.assertIn(key, metrics)

        # Existing keys: exact hand-computed values on the post-warmup window.
        self.assertEqual(metrics["total_requests"], 6)
        self.assertEqual(metrics["total_cold_starts"], 4)
        self.assertAlmostEqual(metrics["cold_start_rate"], 4 / 6)
        self.assertAlmostEqual(metrics["total_cold_start_cost"], 110.0)
        self.assertAlmostEqual(metrics["avg_memory_utilization"], 17 / 18)
        self.assertEqual(metrics["peak_memory_mb"], 3)

        # cache_hit_rate in [0,1] and equals 1 - cold_start_rate (== 2/6 hits here).
        chr_ = metrics["cache_hit_rate"]
        self.assertGreaterEqual(chr_, 0.0)
        self.assertLessEqual(chr_, 1.0)
        self.assertAlmostEqual(chr_, 1 - metrics["cold_start_rate"])
        self.assertAlmostEqual(chr_, 2 / 6)

        # utilization_stats gained p99 (after p95), still a valid utilization in [0,1].
        time_weighted = metrics["utilization_stats"]["time_weighted"]
        self.assertIn("p99", time_weighted)
        self.assertGreaterEqual(time_weighted["p99"], time_weighted["p95"])
        self.assertGreaterEqual(time_weighted["p99"], 0.0)
        self.assertLessEqual(time_weighted["p99"], 1.0)

        # cold_start_share: every share in [0,1].
        for cause_share in metrics["cold_start_share"].values():
            self.assertGreaterEqual(cause_share["event_share"], 0.0)
            self.assertLessEqual(cause_share["event_share"], 1.0)
            self.assertGreaterEqual(cause_share["cost_share"], 0.0)
            self.assertLessEqual(cause_share["cost_share"], 1.0)
        # initial: 3/4 events, 90/110 cost; eviction_induced: 1/4, 20/110.
        self.assertAlmostEqual(metrics["cold_start_share"]["initial"]["event_share"], 3 / 4)
        self.assertAlmostEqual(metrics["cold_start_share"]["eviction_induced"]["cost_share"], 20 / 110)

        # cold_start_cost_tail.overall: monotone tail, count == post-warmup cold starts.
        overall = metrics["cold_start_cost_tail"]["overall"]
        self.assertGreaterEqual(overall["max"], overall["p99"])
        self.assertGreaterEqual(overall["p99"], overall["p95"])
        self.assertGreaterEqual(overall["p95"], overall["p50"])
        post_warmup_cold = sum(1 for ev in policy.cold_start_log if ev["timestamp"] >= 1000)
        self.assertEqual(overall["count"], post_warmup_cold)
        self.assertEqual(overall["count"], metrics["total_cold_starts"])

        # deletion_counts: total == expiry + eviction (LRU only evicts → {0, 2, 2}).
        dc = metrics["deletion_counts"]
        self.assertEqual(dc["total"], dc["expiry"] + dc["eviction"])
        self.assertEqual(dc, {"expiry": 0, "eviction": 2, "total": 2})


    def test_deletion_dynamics_aggregation_on_stub(self):
        # 4 expiry deletions in 2 scans (3 @120000, 1 @180000) + 2 pre-warmup expiry @60000
        # that must be dropped; 3 eviction deletions in 2 request paths.
        deletion_log = [
            {"reason": "expiry", "timestamp": 60000, "func_id": "x", "memory_utilization": 0.5},
            {"reason": "expiry", "timestamp": 60000, "func_id": "y", "memory_utilization": 0.5},
            {"reason": "expiry", "timestamp": 120000, "func_id": "a", "memory_utilization": 0.9},
            {"reason": "expiry", "timestamp": 120000, "func_id": "b", "memory_utilization": 0.9},
            {"reason": "expiry", "timestamp": 120000, "func_id": "c", "memory_utilization": 0.9},
            {"reason": "expiry", "timestamp": 180000, "func_id": "d", "memory_utilization": 0.8},
            {"reason": "eviction", "timestamp": 130000, "func_id": "e", "memory_utilization": 0.7},
            {"reason": "eviction", "timestamp": 130000, "func_id": "f", "memory_utilization": 0.7},
            {"reason": "eviction", "timestamp": 200000, "func_id": "g", "memory_utilization": 0.6},
        ]
        policy = _StubPolicy(deletion_log, warmup_end_ms=100000)
        dd = deletion_dynamics(policy, total_requests=1000, skip_warmup=True)
        dc = deletion_counts(policy, skip_warmup=True)

        # field existence
        for key in ("expiry", "eviction", "ttl_scan_counters"):
            self.assertIn(key, dd)
        for key in ("n_deletions", "n_batches", "batch_size", "interval_ms",
                    "deletions_per_1k_requests", "batches_per_1k_requests"):
            self.assertIn(key, dd["expiry"])

        expiry = dd["expiry"]
        # n_deletions matches deletion_counts; pre-warmup @60000 excluded (else it would be 6)
        self.assertEqual(expiry["n_deletions"], dc["expiry"])
        self.assertEqual(dd["eviction"]["n_deletions"], dc["eviction"])
        self.assertEqual(expiry["n_deletions"], 4)
        self.assertEqual(expiry["n_batches"], 2)
        self.assertEqual(expiry["batch_size"]["max"], 3)
        self.assertEqual(expiry["batch_size"]["mean"], 2.0)

        # exactly two batches -> single interval == time gap, zero spread
        self.assertEqual(expiry["interval_ms"]["mean"], 180000 - 120000)
        self.assertEqual(expiry["interval_ms"]["std"], 0.0)
        self.assertEqual(expiry["interval_ms"]["cv"], 0.0)

        # quantile monotonicity
        self.assertGreaterEqual(expiry["batch_size"]["p99"], expiry["batch_size"]["p95"])
        self.assertGreaterEqual(expiry["batch_size"]["p95"], expiry["batch_size"]["p50"])

        # frequency fields non-negative
        for reason in ("expiry", "eviction"):
            self.assertGreaterEqual(dd[reason]["deletions_per_1k_requests"], 0.0)
            self.assertGreaterEqual(dd[reason]["batches_per_1k_requests"], 0.0)
        self.assertEqual(expiry["deletions_per_1k_requests"], 4.0)
        self.assertEqual(expiry["batches_per_1k_requests"], 2.0)

        # total_requests == 0 -> frequency fields are 0.0 (no division)
        dd_zero = deletion_dynamics(policy, total_requests=0, skip_warmup=True)
        self.assertEqual(dd_zero["expiry"]["deletions_per_1k_requests"], 0.0)
        self.assertEqual(dd_zero["expiry"]["batches_per_1k_requests"], 0.0)

    def test_ttl_scan_counters_present_and_absent(self):
        present = _StubPolicy([], warmup_end_ms=0, ttl_active=5, ttl_skipped=7)
        dd = deletion_dynamics(present, total_requests=0)
        self.assertEqual(dd["ttl_scan_counters"], {"active": 5, "skipped": 7, "total": 12})

        functions_info = {"a": {"m_i": 1, "c_i": 10}}
        for policy in (LRU(M=1, functions_info=functions_info),
                       GDSF(M=1, functions_info=functions_info)):
            counters = deletion_dynamics(policy, total_requests=0)["ttl_scan_counters"]
            self.assertEqual(counters, {"active": None, "skipped": None, "total": None})

    def test_deletion_dynamics_present_in_summary_and_serializable(self):
        functions_info = {
            "a": {"m_i": 1, "c_i": 10},
            "b": {"m_i": 1, "c_i": 10},
            "c": {"m_i": 1, "c_i": 10},
        }
        policy = LRU(M=2, functions_info=functions_info)
        stream = [
            (0, "a", "app", 1),
            (30000, "b", "app", 1),
            (70000, "c", "app", 1),
            (130000, "a", "app", 1),
        ]
        results = simulate(policy, stream, warmup_end_ms=0)
        metrics = summary(results, functions_info, 2, policy=policy, skip_warmup=True)

        self.assertIn("deletion_dynamics", metrics)
        dd = metrics["deletion_dynamics"]
        self.assertEqual(dd["eviction"]["n_deletions"], metrics["deletion_counts"]["eviction"])
        self.assertEqual(dd["expiry"]["n_deletions"], metrics["deletion_counts"]["expiry"])
        self.assertEqual(dd["ttl_scan_counters"], {"active": None, "skipped": None, "total": None})
        # whole metrics dict must be JSON-serializable (no leaked numpy scalars)
        json.dumps(metrics)


if __name__ == "__main__":
    unittest.main()
