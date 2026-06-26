from policies.base import CachePolicy

EMA_ALPHA = 0.3
DEFAULT_MULTIPLIER = 2.0


class AdaptiveTTLOnly(CachePolicy):
    """IAT-Adaptive TTL (admission-gated, no eviction).

    Capacity-constrained: when free memory < m_i, the request executes
    as a transient cold start but the container is NOT retained
    (admission failure). Space is only freed by TTL expiry.
    """

    def __init__(self, M, functions_info, multiplier=DEFAULT_MULTIPLIER):
        super().__init__(M, functions_info)
        self.multiplier = multiplier
        self.warm = {}
        self.ema_iat = {}
        self.last_arrival = {}
        self._mem_used = 0.0

    def _get_ttl(self, func_id):
        if func_id in self.ema_iat:
            return self.ema_iat[func_id] * self.multiplier
        return 600000

    def _update_iat(self, func_id, timestamp_ms):
        if func_id in self.last_arrival:
            iat = timestamp_ms - self.last_arrival[func_id]
            if func_id in self.ema_iat:
                self.ema_iat[func_id] = EMA_ALPHA * iat + (1 - EMA_ALPHA) * self.ema_iat[func_id]
            else:
                self.ema_iat[func_id] = iat
        self.last_arrival[func_id] = timestamp_ms

    def check_ttl(self, current_time_ms):
        self._begin_deletion_batch(current_time_ms)
        self.ttl_scan_visits += len(self.warm)
        expired = []
        for fid, value in self.warm.items():
            ttl = self._get_ttl(fid)
            if current_time_ms - value["last_access"] > ttl:
                expired.append(fid)
        for fid in expired:
            self.remove_from_cache(fid, "expiry", current_time_ms)
        self._end_deletion_batch()

    def on_request(self, timestamp_ms, func_id):
        self._last_cold_admitted = True  # reset per base contract
        self._update_iat(func_id, timestamp_ms)

        if func_id in self.warm:
            self.warm[func_id]["last_access"] = timestamp_ms
            return False  # hit

        m_i = self.functions_info[func_id]["m_i"]

        # Hard memory constraint: no eviction ability.
        # If m_i > M the function can never be cached — this is real behavior, not a bug.
        if self._mem_used + m_i > self.M:
            self._last_cold_admitted = False
            return True  # transient cold execution, container not retained

        self.warm[func_id] = {"m_i": m_i, "last_access": timestamp_ms}
        self._mem_used += m_i
        self._last_cold_admitted = True
        # 不在此处调用 mark_cache_inserted()——由 engine 统一管理
        return True  # cold start, cached

    def memory_used(self):
        return self._mem_used

    def get_state(self):
        return dict(self.warm)
