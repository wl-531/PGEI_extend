import unittest

from policies.dtlm_ei import DTLMExpInf
from policies.dtlm_watermark import DTLMExpInfWatermark
from runner import POLICY_MAP


class WatermarkPolicyTests(unittest.TestCase):
    def _wm(self, M, functions_info, **kwargs):
        # Equal taus (=1000ms) + no protect window so idle-expiry is fully controllable.
        kwargs.setdefault("tau_hot_ms", 1000)
        kwargs.setdefault("tau_warm_ms", 1000)
        kwargs.setdefault("tau_cold_ms", 1000)
        kwargs.setdefault("t_protect_ms", 0)
        return DTLMExpInfWatermark(M, functions_info, **kwargs)

    def test_policy_registered(self):
        self.assertIn("ei_dtlm_watermark", POLICY_MAP)
        self.assertIs(POLICY_MAP["ei_dtlm_watermark"], DTLMExpInfWatermark)

    def test_invalid_watermarks_raise(self):
        fi = {"a": {"m_i": 1, "c_i": 1}}
        with self.assertRaises(ValueError):
            DTLMExpInfWatermark(10, fi, p_high=0.90, p_low=0.95)   # p_low > p_high
        with self.assertRaises(ValueError):
            DTLMExpInfWatermark(10, fi, p_high=0.90, p_low=0.90)   # p_low == p_high
        with self.assertRaises(ValueError):
            DTLMExpInfWatermark(10, fi, p_high=1.5, p_low=0.5)     # p_high > 1
        with self.assertRaises(ValueError):
            DTLMExpInfWatermark(10, fi, p_high=0.9, p_low=-0.1)    # p_low < 0

    def test_param_compat_and_defaults(self):
        fi = {"a": {"m_i": 1, "c_i": 1}}
        # default p_high/p_low
        p = DTLMExpInfWatermark(10, fi)
        self.assertEqual(p.p_high, 0.95)
        self.assertEqual(p.p_low, 0.90)
        # p_deactivate fills p_high when p_high not given explicitly
        p = DTLMExpInfWatermark(10, fi, p_deactivate=0.95)
        self.assertEqual(p.p_high, 0.95)
        # explicit p_high overrides p_deactivate
        p = DTLMExpInfWatermark(10, fi, p_high=0.97, p_deactivate=0.80, p_low=0.5)
        self.assertEqual(p.p_high, 0.97)
        # physical_delete_requires_pressure is fixed True regardless of caller
        p = DTLMExpInfWatermark(10, fi, physical_delete_requires_pressure=False)
        self.assertTrue(p.physical_delete_requires_pressure)

    def test_no_physical_delete_below_high_watermark(self):
        fi = {"a": {"m_i": 1, "c_i": 10}, "b": {"m_i": 1, "c_i": 10}}
        p = self._wm(100, fi, p_high=0.95, p_low=0.90)
        p.on_request(0, "a")
        p.on_request(0, "b")

        p.check_ttl(10000)  # idle 10000 >= tau 1000 -> mark; pressure 2/100 <= p_high

        self.assertTrue(p.warm_pool["a"]["logically_expired"])
        self.assertTrue(p.warm_pool["b"]["logically_expired"])
        self.assertIn("a", p.warm_pool)
        self.assertIn("b", p.warm_pool)
        self.assertEqual([r for r in p.deletion_log if r["reason"] == "expiry"], [])
        self.assertEqual(p.ttl_layer_skipped_scans, 1)
        self.assertEqual(p.ttl_layer_active_scans, 0)
        self.assertEqual(p.ttl_reclaim_count, 0)

    def test_drain_to_low_watermark_partial(self):
        fi = {k: {"m_i": 1, "c_i": c} for k, c in
              [("a", 10), ("b", 20), ("c", 30), ("d", 40), ("e", 50)]}
        p = self._wm(5, fi, p_high=0.95, p_low=0.50)
        for k in ("a", "b", "c", "d", "e"):
            p.on_request(0, k)
        self.assertEqual(p.current_memory, 5)

        p.check_ttl(10000)  # all expired; pressure 1.0 > p_high -> drain to <= p_low

        # lowest GDSF priority (== c_i here) removed first, stop once <= p_low
        expiry = [r["func_id"] for r in p.deletion_log if r["reason"] == "expiry"]
        self.assertEqual(expiry, ["a", "b", "c"])
        for k in ("a", "b", "c"):
            self.assertNotIn(k, p.warm_pool)
        self.assertIn("d", p.warm_pool)
        self.assertIn("e", p.warm_pool)
        self.assertLessEqual(p.current_memory / p.M, p.p_low)
        self.assertEqual(p.ttl_reclaim_count, 3)
        self.assertEqual(p.ttl_layer_active_scans, 1)
        # not all expired were deleted (d, e survived because p_low was reached)
        self.assertTrue(p.warm_pool["d"]["logically_expired"])
        self.assertTrue(p.warm_pool["e"]["logically_expired"])

    def test_victim_is_lowest_gdsf_priority_not_insertion_order(self):
        fi = {"hi": {"m_i": 1, "c_i": 100}, "lo": {"m_i": 1, "c_i": 1}}
        p = self._wm(2, fi, p_high=0.95, p_low=0.50)
        p.on_request(0, "hi")   # inserted first, high priority
        p.on_request(0, "lo")   # inserted second, low priority

        p.check_ttl(10000)      # both expired, pressure 1.0 -> remove 1 to reach p_low

        expiry = [r["func_id"] for r in p.deletion_log if r["reason"] == "expiry"]
        self.assertEqual(expiry, ["lo"])     # lowest priority chosen, not insertion order
        self.assertIn("hi", p.warm_pool)

    def test_only_logically_expired_are_deleted(self):
        fi = {k: {"m_i": 1, "c_i": 10} for k in ("a", "b", "c", "d", "e")}
        p = self._wm(5, fi, p_high=0.95, p_low=0.10)
        for k in ("a", "b", "c", "d", "e"):
            p.on_request(0, k)
        for k in ("c", "d", "e"):   # refresh c,d,e so they are NOT idle-expired
            p.on_request(10000, k)

        p.check_ttl(10000)  # a,b expired; c,d,e fresh; pressure 1.0 > p_high

        # p_low=0.10 is unreachable using only {a,b}; must STOP, never touch fresh ones
        expiry = sorted(r["func_id"] for r in p.deletion_log if r["reason"] == "expiry")
        self.assertEqual(expiry, ["a", "b"])
        for k in ("c", "d", "e"):
            self.assertIn(k, p.warm_pool)
            self.assertFalse(p.warm_pool[k]["logically_expired"])
        self.assertGreater(p.current_memory / p.M, p.p_low)  # stopped above p_low
        self.assertEqual(p.ttl_reclaim_count, 2)

    def test_request_path_methods_not_overridden(self):
        own = DTLMExpInfWatermark.__dict__
        self.assertIn("__init__", own)
        self.assertIn("check_ttl", own)
        for name in ("on_request", "_evict_until_fit", "_evict_one"):
            self.assertNotIn(name, own)
        # resolved request-path methods are the inherited EI ones
        self.assertIs(DTLMExpInfWatermark.on_request, DTLMExpInf.on_request)
        self.assertIs(DTLMExpInfWatermark._evict_until_fit, DTLMExpInf._evict_until_fit)
        self.assertIs(DTLMExpInfWatermark._evict_one, DTLMExpInf._evict_one)
        # only check_ttl diverges
        self.assertIsNot(DTLMExpInfWatermark.check_ttl, DTLMExpInf.check_ttl)

    def test_ei_dtlm_eviction_prefers_logically_expired_unchanged(self):
        # Regression guard on the inherited EI-GDSF admission path: eviction prefers a
        # logically-expired victim even if it has higher GDSF priority than a fresh one.
        fi = {
            "keep_cheap": {"m_i": 1, "c_i": 1},
            "drop_expensive": {"m_i": 1, "c_i": 100},
            "new": {"m_i": 1, "c_i": 1},
        }
        p = DTLMExpInf(M=2, functions_info=fi, t_protect_ms=0)
        p.on_request(0, "keep_cheap")
        p.on_request(0, "drop_expensive")
        p.warm_pool["drop_expensive"]["logically_expired"] = True

        p.on_request(1, "new")  # forces one eviction

        self.assertNotIn("drop_expensive", p.warm_pool)  # expired evicted despite high priority
        self.assertIn("keep_cheap", p.warm_pool)         # fresh low-priority kept
        self.assertIn("new", p.warm_pool)
        self.assertEqual(p.deletion_log[-1]["reason"], "eviction")


if __name__ == "__main__":
    unittest.main()
