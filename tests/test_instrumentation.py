"""Read-only instrumentation (C metrics) tests: counters tie back to unmodified metrics."""
import unittest

from engine import simulate
from metrics import summary
from policies.dtlm import DTLM
from policies.lru import LRU


def _dtlm_mixed():
    """DTLM run with hits, two expiry episodes, and one eviction."""
    functions_info = {
        "a": {"m_i": 1, "c_i": 10},
        "b": {"m_i": 1, "c_i": 20},
        "c": {"m_i": 1, "c_i": 30},
        "d": {"m_i": 1, "c_i": 40},
        "e": {"m_i": 1, "c_i": 50},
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
        (5000, "b", "app", 1),
        (6000, "b", "app", 1),
        (70000, "c", "app", 1),
        (71000, "c", "app", 1),
        (130000, "d", "app", 1),
        (140000, "e", "app", 1),
        (260000, "a", "app", 1),
    ]
    results = simulate(policy, stream, warmup_end_ms=0)
    metrics = summary(results, functions_info, 3, policy=policy, skip_warmup=True)
    return policy, metrics


def _lru_with_hits():
    """Eviction-only LRU run that contains warm hits (no TTL layer)."""
    functions_info = {fid: {"m_i": 1, "c_i": 10} for fid in ("a", "b", "c")}
    policy = LRU(M=2, functions_info=functions_info)
    stream = [
        (0, "a", "app", 1),
        (1000, "a", "app", 1),
        (2000, "b", "app", 1),
        (3000, "b", "app", 1),
        (4000, "c", "app", 1),
        (5000, "b", "app", 1),
        (7000, "a", "app", 1),
    ]
    results = simulate(policy, stream, warmup_end_ms=0)
    metrics = summary(results, functions_info, 2, policy=policy, skip_warmup=True)
    return policy, metrics


class InstrumentationTests(unittest.TestCase):
    def test_hit_count_partitions_invocations(self):
        scenarios = [_dtlm_mixed(), _lru_with_hits()]
        for _, metrics in scenarios:
            self.assertEqual(
                metrics["hit_count"] + metrics["total_cold_starts"],
                metrics["total_invocations"],
            )
            self.assertAlmostEqual(metrics["hit_rate"], 1 - metrics["cold_start_rate"])
        # both scenarios actually exercise warm hits
        self.assertGreater(scenarios[0][1]["hit_count"], 0)
        self.assertGreater(scenarios[1][1]["hit_count"], 0)

    def test_batch_counts_match_unchanged_expiry_count(self):
        # Ties the NEW batch log to the UNMODIFIED expiry deletion count:
        # equality proves no expiry removal was added or dropped.
        policy, metrics = _dtlm_mixed()
        cutoff = policy.warmup_end_ms
        batch_sum = sum(
            batch["count"]
            for batch in policy.deletion_batches
            if batch["timestamp"] >= cutoff
        )
        expiry_count = metrics["utilization_stats"]["deletion_time"]["expiry"]["count"]
        self.assertEqual(batch_sum, expiry_count)
        self.assertGreater(batch_sum, 0)

    def test_eviction_comparisons_bound_eviction_count(self):
        for policy, metrics in (_dtlm_mixed(), _lru_with_hits()):
            eviction_count = metrics["decision_overhead"]["eviction_count"]
            self.assertGreaterEqual(policy.eviction_candidate_comparisons, eviction_count)
            self.assertGreater(eviction_count, 0)

    def test_cost_proxy_sample_count_equals_cold_starts(self):
        for _, metrics in (_dtlm_mixed(), _lru_with_hits()):
            self.assertEqual(
                metrics["cold_start_cost_proxy"]["sample_count"],
                metrics["total_cold_starts"],
            )

    def test_decision_overhead_safe_for_non_dtlm(self):
        _, metrics = _lru_with_hits()
        overhead = metrics["decision_overhead"]
        # LRU has no TTL layer: optional counters fall back to None, not errors.
        self.assertIsNone(overhead["ttl_reclaim_count"])
        self.assertIsNone(overhead["ttl_active_scans"])
        self.assertIsNone(overhead["ttl_skipped_scans"])
        self.assertEqual(overhead["ttl_scan_visits"], 0)

    def test_interval_stats_defined_with_multiple_episodes(self):
        _, metrics = _dtlm_mixed()
        self.assertEqual(metrics["deletion_batch_stats"]["episode_count"], 2)
        interval = metrics["deletion_interval_stats"]
        self.assertIsNotNone(interval["interval_cv"])
        self.assertGreater(interval["eval_window_ms"], 0)

    def test_frozen_existing_metrics_do_not_drift(self):
        # Golden values for the unmodified metrics on this exact scenario.
        _, metrics = _dtlm_mixed()
        self.assertEqual(metrics["cold_start_rate"], 0.75)
        self.assertEqual(metrics["total_cold_start_cost"], 160.0)
        self.assertEqual(metrics["peak_memory_mb"], 3.0)
        self.assertEqual(
            metrics["cold_start_breakdown"],
            {
                "initial_cold_starts": 5,
                "initial_cold_cost": 150.0,
                "expiry_induced_cold_starts": 1,
                "expiry_induced_cold_cost": 10.0,
                "eviction_induced_cold_starts": 0,
                "eviction_induced_cold_cost": 0.0,
                "admission_failure_cold_starts": 0,
                "admission_failure_cold_cost": 0.0,
            },
        )


if __name__ == "__main__":
    unittest.main()
