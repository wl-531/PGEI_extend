"""Logical-only OnDemand variant of PGEI (EI-DTLM).

Only check_ttl() differs from DTLMExpInf. TTL scans update logical-expiry state
only (mark idle-expired containers, clear refreshed ones); no physical deletion
ever happens during a scan. When memory is insufficient on admission, eviction is
inherited unchanged from DTLMExpInf (_evict_until_fit / _evict_one), i.e., the
expiry-informed GDSF admission path is fully preserved and prefers logically
expired victims first.
"""

from policies.dtlm_ei import DTLMExpInf


class DTLMExpInfOnDemand(DTLMExpInf):
    """EI-DTLM whose TTL scan only marks logical expiry, never deletes physically."""

    def check_ttl(self, current_time):
        # Derived from DTLMVanillaGDSFPolicy.check_ttl by subtraction: keep the
        # scan-interval gate, the scan-visit instrumentation, and the logical-expiry
        # state update; drop pressure computation/gating, _remove, the deletion
        # batch, and all scan-time physical deletion.

        # 1. scan-interval gate (unchanged from parent)
        if self._last_ttl_scan_ms is not None and current_time - self._last_ttl_scan_ms < self.ttl_scan_interval_ms:
            return
        self._last_ttl_scan_ms = current_time

        # 2. OnDemand never performs scan-time physical reclamation, so scans are
        # counted as skipped to align with watermark semantics (active = a scan that
        # physically reclaimed). ttl_scan_visits still records that the scan ran.
        self.ttl_layer_skipped_scans += 1
        self.ttl_scan_visits += len(self.warm_pool)

        # 3. logical-expiry state update only (marking moved out of the parent's
        # pressure gate so it runs on every scan); never physically delete here.
        for func_id in list(self.warm_pool):
            entry = self.warm_pool[func_id]
            if current_time - entry["load_time"] < self.t_protect_ms:
                continue
            idle = current_time - entry["last_access_time"]
            tau_ms = self._get_tau(func_id, current_time)
            if idle >= tau_ms:
                self._mark_logical_expiry(entry, current_time)
            else:
                self._clear_logical_expiry(entry)
