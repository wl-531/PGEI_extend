from policies.base import CachePolicy

EMA_ALPHA = 0.3
DEFAULT_MULTIPLIER = 2.0


class AdaptiveTTL_GDSF(CachePolicy):
    """Adaptive TTL + GDSF eviction."""

    def __init__(self, M, functions_info, multiplier=DEFAULT_MULTIPLIER):
        super().__init__(M, functions_info)
        self.multiplier = multiplier
        self.warm = {}
        self.ema_iat = {}
        self.last_arrival = {}
        self._mem_used = 0.0
        self.clock = 0.0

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

    def _gdsf_priority(self, func_id):
        entry = self.warm[func_id]
        return self.clock + (entry["freq"] * entry["c_i"]) / entry["m_i"]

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
        self._update_iat(func_id, timestamp_ms)
        if func_id in self.warm:
            entry = self.warm[func_id]
            entry["last_access"] = timestamp_ms
            entry["freq"] += 1
            entry["priority"] = self._gdsf_priority(func_id)
            return False

        info = self.functions_info[func_id]
        m_i = info["m_i"]
        c_i = info["c_i"]
        while self._mem_used + m_i > self.M and self.warm:
            victim = min(self.warm, key=lambda fid: self.warm[fid]["priority"])
            self.clock = self.warm[victim]["priority"]
            self.remove_from_cache(victim, "eviction", timestamp_ms)

        self.warm[func_id] = {
            "m_i": m_i,
            "c_i": c_i,
            "freq": 1,
            "last_access": timestamp_ms,
            "priority": 0.0,
        }
        self._mem_used += m_i
        self.warm[func_id]["priority"] = self._gdsf_priority(func_id)
        self.mark_cache_inserted(func_id)
        return True

    def memory_used(self):
        return self._mem_used

    def get_state(self):
        return dict(self.warm)
