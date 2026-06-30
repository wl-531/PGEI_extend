"""Watermark-PGEI: EI-DTLM with high/low watermark hysteresis on the TTL expiry path.

Only check_ttl() differs from DTLMExpInf. Physical expiry reclaim is gated by a high
watermark (p_high) and drains memory down to a low watermark (p_low), deleting ONLY
logically-expired containers (lowest GDSF priority first). The request-admission path
(on_request / _evict_until_fit / _evict_one) is inherited unchanged from DTLMExpInf, so
the EI-GDSF admission behavior is fully preserved.
"""

from policies.dtlm_ei import DTLMExpInf


class DTLMExpInfWatermark(DTLMExpInf):
    """EI-DTLM whose TTL expiry reclaim is gated by p_high/p_low watermarks."""

    def __init__(self, M, functions_info, p_high=None, p_low=0.90, **kwargs):
        # Backward compat: fall back to p_deactivate when p_high is not given explicitly.
        if p_high is None:
            p_deactivate = kwargs.get("p_deactivate")
            p_high = p_deactivate if p_deactivate is not None else 0.95
        if not (0 <= p_low < p_high <= 1):
            raise ValueError(
                f"watermark requires 0 <= p_low < p_high <= 1, got p_low={p_low}, p_high={p_high}"
            )
        # Watermark reclaims under pressure only; this flag is fixed True here.
        kwargs.pop("physical_delete_requires_pressure", None)
        super().__init__(M, functions_info, physical_delete_requires_pressure=True, **kwargs)
        self.p_high = p_high
        self.p_low = p_low

    def check_ttl(self, current_time):
        # 1. scan-interval gate (unchanged from parent)
        if self._last_ttl_scan_ms is not None and current_time - self._last_ttl_scan_ms < self.ttl_scan_interval_ms:
            return
        self._last_ttl_scan_ms = current_time
        # instrumentation only: visited-container count per scan, before the pressure branch
        # (parent-symmetric; captures warm_pool size at scan start)
        self.ttl_scan_visits += len(self.warm_pool)

        # 2. current memory pressure
        pressure = self.current_memory / self.M if self.M > 0 else 0.0

        # 3. logical-expiry state update only (no physical deletion in this pass)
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

        # 4. at/below the high watermark: marking only, no physical reclaim this scan
        if pressure <= self.p_high:
            self.ttl_layer_skipped_scans += 1
            return

        # 5. above the high watermark: drain logically-expired down to the low watermark.
        # Only on_request mutates priorities / logical_expired; no request interleaves within
        # one check_ttl, so the expired set and its priorities are stable during the drain and
        # can be sorted once. Never touch non-expired containers here. Deletions go through
        # _remove -> remove_from_cache, so deletion_log / deletion_dynamics track them.
        self.ttl_layer_active_scans += 1
        expired = sorted(
            (fid for fid, entry in self.warm_pool.items() if entry["logically_expired"]),
            key=lambda fid: self.warm_pool[fid]["priority"],
        )
        # instrumentation only: wrap just the physical-deletion drain (parent-symmetric);
        # the low-pressure early-return path above never opens a batch.
        self._begin_deletion_batch(current_time)
        for victim in expired:
            if pressure <= self.p_low:
                break
            self._remove(victim, "expiry", current_time)
            self.ttl_reclaim_count += 1
            pressure = self.current_memory / self.M if self.M > 0 else 0.0
        self._end_deletion_batch()
