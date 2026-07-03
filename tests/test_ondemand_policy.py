import unittest

from policies.dtlm_ei import DTLMExpInf
from policies.dtlm_ondemand import DTLMExpInfOnDemand
from runner import POLICY_MAP
from engine import simulate
from metrics import summary


class OnDemandPolicyTests(unittest.TestCase):
    def _od(self, M, functions_info, **kwargs):
        # Equal taus (=1000ms) + no protect window so idle-expiry is fully controllable.
        kwargs.setdefault("tau_hot_ms", 1000)
        kwargs.setdefault("tau_warm_ms", 1000)
        kwargs.setdefault("tau_cold_ms", 1000)
        kwargs.setdefault("t_protect_ms", 0)
        return DTLMExpInfOnDemand(M, functions_info, **kwargs)

    def test_policy_registered(self):
        self.assertIn("ei_dtlm_ondemand", POLICY_MAP)
        self.assertIs(POLICY_MAP["ei_dtlm_ondemand"], DTLMExpInfOnDemand)

    def test_request_path_methods_not_overridden(self):
        # OnDemand only diverges in check_ttl; the whole admission/eviction path
        # (incl. __init__) is the inherited EI-DTLM one.
        own = DTLMExpInfOnDemand.__dict__
        self.assertIn("check_ttl", own)
        for name in ("__init__", "on_request", "_evict_until_fit", "_evict_one"):
            self.assertNotIn(name, own)
        self.assertIs(DTLMExpInfOnDemand.on_request, DTLMExpInf.on_request)
        self.assertIs(DTLMExpInfOnDemand._evict_until_fit, DTLMExpInf._evict_until_fit)
        self.assertIs(DTLMExpInfOnDemand._evict_one, DTLMExpInf._evict_one)
        self.assertIsNot(DTLMExpInfOnDemand.check_ttl, DTLMExpInf.check_ttl)

    def test_ttl_scan_marks_only_no_physical_deletion(self):
        # Test A: a TTL scan marks the idle container as logically expired but
        # never physically deletes it during the scan.
        fi = {"a": {"m_i": 1, "c_i": 10}}
        p = self._od(100, fi)
        p.on_request(0, "a")
        self.assertFalse(p.warm_pool["a"]["logically_expired"])

        p.check_ttl(10000)  # idle 10000 >= tau 1000 -> mark only

        # container survives the scan; no scan-time expiry deletion happened
        self.assertIn("a", p.warm_pool)
        self.assertEqual([r for r in p.deletion_log if r["reason"] == "expiry"], [])
        self.assertEqual(p.ttl_reclaim_count, 0)
        # the scan actually ran
        self.assertGreater(p.ttl_scan_visits, 0)
        # trap-guard: the logical-expiry mark must still be produced. If the parent's
        # marking branch were dropped along with physical deletion, OnDemand would
        # silently degrade to plain GDSF and this assertion would fail.
        self.assertTrue(p.warm_pool["a"]["logically_expired"])
        self.assertEqual(p.warm_pool["a"]["expired_at"], 10000)

    def test_scan_counted_as_skipped_not_active(self):
        # A scan that runs but never physically reclaims is counted as skipped, so
        # cross-policy ttl_scan_counters.active stays 0 (watermark-consistent).
        fi = {"a": {"m_i": 1, "c_i": 10}}
        p = self._od(100, fi)
        p.on_request(0, "a")

        p.check_ttl(10000)  # one real scan: marks "a", no physical reclaim

        self.assertGreater(p.ttl_scan_visits, 0)          # scan actually ran
        self.assertEqual(p.ttl_layer_active_scans, 0)     # never active (no reclaim)
        self.assertEqual(p.ttl_layer_skipped_scans, 1)    # counted as skipped
        self.assertEqual(                                 # total == active + skipped
            p.ttl_layer_active_scans + p.ttl_layer_skipped_scans, 1
        )
        self.assertTrue(p.warm_pool["a"]["logically_expired"])
        self.assertEqual([r for r in p.deletion_log if r["reason"] == "expiry"], [])

    def test_refreshed_container_is_cleared_not_marked(self):
        # A container touched within tau is cleared (stays not logically expired),
        # confirming the clear branch survived the subtraction too.
        fi = {"a": {"m_i": 1, "c_i": 10}}
        p = self._od(100, fi)
        p.on_request(0, "a")
        p.check_ttl(10000)                 # mark
        self.assertTrue(p.warm_pool["a"]["logically_expired"])
        p.on_request(10000, "a")           # refresh clears via on_request
        p.check_ttl(70000)                 # idle 60000 >= tau -> would re-mark
        self.assertTrue(p.warm_pool["a"]["logically_expired"])
        p.on_request(70000, "a")
        p.check_ttl(70500)                 # idle 500 < tau -> clear
        self.assertFalse(p.warm_pool["a"]["logically_expired"])
        self.assertIsNone(p.warm_pool["a"]["expired_at"])

    def test_overflow_eviction_prefers_logically_expired_victim(self):
        # Test B: on memory overflow the inherited EI-GDSF path evicts the logically
        # expired container first, even though it has the HIGHER GDSF priority.
        fi = {
            "keep_cheap": {"m_i": 1, "c_i": 1},      # low priority, fresh
            "drop_expensive": {"m_i": 1, "c_i": 100},  # high priority, will expire
            "new": {"m_i": 1, "c_i": 1},
        }
        p = self._od(2, fi)  # room for exactly 2 containers
        p.on_request(0, "keep_cheap")
        p.on_request(0, "drop_expensive")

        # refresh keep_cheap, leave drop_expensive idle, then scan: only drop_expensive
        # becomes logically expired (via OnDemand's own check_ttl).
        p.on_request(10000, "keep_cheap")
        p.check_ttl(10000)
        self.assertTrue(p.warm_pool["drop_expensive"]["logically_expired"])
        self.assertFalse(p.warm_pool["keep_cheap"]["logically_expired"])
        # vanilla GDSF would target the lower-priority container, not the expired one
        self.assertLess(
            p.warm_pool["keep_cheap"]["priority"],
            p.warm_pool["drop_expensive"]["priority"],
        )

        # pre-check: this admission must actually cause a reason="eviction".
        evictions_before = sum(1 for r in p.deletion_log if r["reason"] == "eviction")
        p.on_request(10001, "new")  # forces one eviction (memory full)
        evictions_after = sum(1 for r in p.deletion_log if r["reason"] == "eviction")
        self.assertEqual(
            evictions_after, evictions_before + 1,
            "admission did not trigger eviction; fix the test scenario, not the policy",
        )

        # the logically expired victim was evicted; the fresh low-priority one kept
        self.assertNotIn("drop_expensive", p.warm_pool)
        self.assertIn("keep_cheap", p.warm_pool)
        self.assertIn("new", p.warm_pool)
        # eviction reason stays "eviction"; no scan-time expiry deletion anywhere
        self.assertEqual(p.deletion_log[-1]["reason"], "eviction")
        self.assertEqual([r for r in p.deletion_log if r["reason"] == "expiry"], [])

    def test_no_deletion_even_when_pressure_over_one(self):
        # Anti-disguise guard: OnDemand has NO pressure gate, so even normalized
        # pressure > 1 must not trigger scan-time deletion. A p_deactivate=1.0
        # disguise (parent still deletes once pressure exceeds p_deactivate) would
        # physically delete here; OnDemand must not.
        fi = {"big": {"m_i": 10, "c_i": 10}}
        p = self._od(2, fi)  # single 10MB container exceeds M=2 -> pressure = 5.0
        p.on_request(0, "big")
        self.assertGreater(p.current_memory / p.M, 1.0)  # pressure > 1 confirmed

        p.check_ttl(10000)  # idle 10000 >= tau 1000

        self.assertIn("big", p.warm_pool)                       # NOT deleted at pressure 5.0
        self.assertTrue(p.warm_pool["big"]["logically_expired"])  # only marked
        self.assertEqual([r for r in p.deletion_log if r["reason"] == "expiry"], [])
        self.assertEqual(p.ttl_reclaim_count, 0)
        self.assertGreater(p.ttl_scan_visits, 0)

    def test_registered_policy_runs_on_toy_trace(self):
        # Test C: the registered policy runs end-to-end through simulate + summary
        # on a minimal toy trace and produces a well-formed summary.
        fi = {"a": {"m_i": 1, "c_i": 10}, "b": {"m_i": 1, "c_i": 20}}
        policy = POLICY_MAP["ei_dtlm_ondemand"](2, fi, t_protect_ms=0,
                                                tau_hot_ms=1000, tau_warm_ms=1000, tau_cold_ms=1000)
        # (ts, func_id, app_id, m_mb); ts past 60000 forces minute-boundary TTL scans.
        stream = [
            (0, "a", "app", 1),
            (0, "b", "app", 1),
            (120000, "a", "app", 1),
            (130000, "b", "app", 1),
            (200000, "a", "app", 1),
        ]
        results = simulate(policy, stream, warmup_end_ms=0)
        m = summary(results, fi, 2, policy=policy)

        for field in ("cold_start_rate", "total_cold_start_cost", "avg_memory_utilization",
                      "peak_memory_mb", "total_requests", "total_cold_starts"):
            self.assertIn(field, m)
        self.assertEqual(m["total_requests"], len(stream))
        self.assertTrue(0.0 <= m["cold_start_rate"] <= 1.0)
        self.assertGreater(policy.ttl_scan_visits, 0)  # scans really ran, no error


if __name__ == "__main__":
    unittest.main()
