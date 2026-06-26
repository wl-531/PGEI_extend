from collections import defaultdict

import numpy as np


def _warmup_cutoff(policy, skip_warmup):
    if not skip_warmup or policy is None:
        return None
    return getattr(policy, "warmup_end_ms", None)


def _after_cutoff(timestamp, cutoff):
    return cutoff is None or timestamp >= cutoff


def _filtered_results(results, skip_warmup=True):
    return [
        (ts, fid, cold, mem, wu)
        for ts, fid, cold, mem, wu in results
        if not (skip_warmup and wu)
    ]


def _quantile(values, q):
    if not values:
        return 0.0
    return float(np.quantile(values, q))


def cold_start_rate(results, skip_warmup=True):
    filtered = _filtered_results(results, skip_warmup)
    if not filtered:
        return 0.0
    cold_count = sum(1 for _, _, cold, _, _ in filtered if cold)
    return cold_count / len(filtered)


def total_cold_start_cost(results, functions_info, skip_warmup=True):
    filtered = _filtered_results(results, skip_warmup)
    cost = 0.0
    for _, fid, cold, _, _ in filtered:
        if cold:
            cost += functions_info.get(fid, {}).get("c_i", 0.0)
    return cost


def _request_weighted_avg_utilization(results, M, skip_warmup=True):
    filtered = [mem for _, _, _, mem, wu in results if not (skip_warmup and wu)]
    if not filtered or M <= 0:
        return 0.0
    return float(np.mean(filtered) / M)


def avg_memory_utilization(results, M, policy=None, skip_warmup=True):
    if policy is not None:
        stats = utilization_stats(results, M, policy=policy, skip_warmup=skip_warmup)
        sample_count = stats["time_weighted"]["sample_count"]
        if sample_count > 0:
            return stats["time_weighted"]["mean"]
    return _request_weighted_avg_utilization(results, M, skip_warmup)


def peak_memory(results, skip_warmup=True):
    filtered = [mem for _, _, _, mem, wu in results if not (skip_warmup and wu)]
    if not filtered:
        return 0.0
    return max(filtered)


def cold_start_breakdown(policy, functions_info, skip_warmup=True):
    breakdown = {
        "initial_cold_starts": 0,
        "initial_cold_cost": 0.0,
        "expiry_induced_cold_starts": 0,
        "expiry_induced_cold_cost": 0.0,
        "eviction_induced_cold_starts": 0,
        "eviction_induced_cold_cost": 0.0,
        "admission_failure_cold_starts": 0,
        "admission_failure_cold_cost": 0.0,
    }
    if policy is None:
        return breakdown

    cutoff = _warmup_cutoff(policy, skip_warmup)
    for event in policy.cold_start_log:
        if not _after_cutoff(event["timestamp"], cutoff):
            continue
        func_id = event["func_id"]
        cost = functions_info.get(func_id, {}).get("c_i", 0.0)
        cause = event["cause"]
        if cause == "initial":
            breakdown["initial_cold_starts"] += 1
            breakdown["initial_cold_cost"] += cost
        elif cause == "expiry_induced":
            breakdown["expiry_induced_cold_starts"] += 1
            breakdown["expiry_induced_cold_cost"] += cost
        elif cause == "eviction_induced":
            breakdown["eviction_induced_cold_starts"] += 1
            breakdown["eviction_induced_cold_cost"] += cost
        elif cause == "admission_failure":
            breakdown["admission_failure_cold_starts"] += 1
            breakdown["admission_failure_cold_cost"] += cost
    return breakdown


def utilization_stats(results, M, policy=None, skip_warmup=True):
    cutoff = _warmup_cutoff(policy, skip_warmup)
    utilization_values = []
    if policy is not None:
        utilization_values = [
            row["memory_utilization"]
            for row in policy.utilization_samples
            if _after_cutoff(row["timestamp"], cutoff)
        ]
    if not utilization_values:
        filtered = [mem / M for _, _, _, mem, wu in results if M > 0 and not (skip_warmup and wu)]
        utilization_values = filtered

    time_weighted = {
        "mean": float(np.mean(utilization_values)) if utilization_values else 0.0,
        "p5": _quantile(utilization_values, 0.05),
        "p50": _quantile(utilization_values, 0.50),
        "p95": _quantile(utilization_values, 0.95),
        "p99": _quantile(utilization_values, 0.99),
        "sample_count": len(utilization_values),
    }

    deletion_time = {}
    for reason in ("expiry", "eviction"):
        values = []
        if policy is not None:
            values = [
                row["memory_utilization"]
                for row in policy.deletion_log
                if row["reason"] == reason and _after_cutoff(row["timestamp"], cutoff)
            ]
        deletion_time[reason] = {
            "count": len(values),
            "mean": float(np.mean(values)) if values else 0.0,
            "median": _quantile(values, 0.50),
            "p95": _quantile(values, 0.95),
        }

    return {
        "time_weighted": time_weighted,
        "deletion_time": deletion_time,
    }


def _pmax(values):
    """{p50,p95,p99,max} over a list of values; zeros on empty."""
    return {
        "p50": _quantile(values, 0.50),
        "p95": _quantile(values, 0.95),
        "p99": _quantile(values, 0.99),
        "max": float(max(values)) if values else 0.0,
    }


def cold_start_cost_proxy(policy, functions_info, skip_warmup=True):
    """Per cold-start cost proxy (memory-tier step function c_i), NOT measured latency."""
    block = {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0, "max": 0.0, "sample_count": 0}
    if policy is None:
        return block
    cutoff = _warmup_cutoff(policy, skip_warmup)
    costs = [
        functions_info.get(event["func_id"], {}).get("c_i", 0.0)
        for event in policy.cold_start_log
        if _after_cutoff(event["timestamp"], cutoff)
    ]
    if not costs:
        return block
    return {
        "p50": _quantile(costs, 0.50),
        "p95": _quantile(costs, 0.95),
        "p99": _quantile(costs, 0.99),
        "mean": float(np.mean(costs)),
        "max": float(max(costs)),
        "sample_count": len(costs),
    }


def deletion_batch_stats(policy, skip_warmup=True):
    """Per reclaim episode (one TTL scan that actually freed memory)."""
    empty = {
        "episode_count": 0,
        "batch_size": {"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "mean": 0.0},
        "mem_freed_mb": {"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "sum": 0.0},
        "cost_proxy_freed": {"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "sum": 0.0},
    }
    if policy is None:
        return empty
    cutoff = _warmup_cutoff(policy, skip_warmup)
    episodes = [
        batch
        for batch in getattr(policy, "deletion_batches", [])
        if _after_cutoff(batch["timestamp"], cutoff)
    ]
    if not episodes:
        return empty
    counts = [batch["count"] for batch in episodes]
    mems = [batch["mem_freed_mb"] for batch in episodes]
    costs = [batch["cost_proxy_freed"] for batch in episodes]
    batch_size = _pmax(counts)
    batch_size["mean"] = float(np.mean(counts))
    mem_freed = _pmax(mems)
    mem_freed["sum"] = float(sum(mems))
    cost_freed = _pmax(costs)
    cost_freed["sum"] = float(sum(costs))
    return {
        "episode_count": len(episodes),
        "batch_size": batch_size,
        "mem_freed_mb": mem_freed,
        "cost_proxy_freed": cost_freed,
    }


def deletion_interval_stats(policy, results, total_invocations, skip_warmup=True):
    """Spacing between reclaim episodes plus reclaim-frequency normalizers."""
    filtered = _filtered_results(results, skip_warmup)
    timestamps = [ts for ts, _, _, _, _ in filtered]
    eval_window_ms = float(max(timestamps) - min(timestamps)) if timestamps else 0.0
    eval_hours = eval_window_ms / 3600000.0

    episode_ts = []
    if policy is not None:
        cutoff = _warmup_cutoff(policy, skip_warmup)
        episode_ts = sorted(
            batch["timestamp"]
            for batch in getattr(policy, "deletion_batches", [])
            if _after_cutoff(batch["timestamp"], cutoff)
        )
    episode_count = len(episode_ts)
    intervals = [episode_ts[i + 1] - episode_ts[i] for i in range(episode_count - 1)]
    interval_mean = float(np.mean(intervals)) if intervals else 0.0
    interval_std = float(np.std(intervals, ddof=1)) if len(intervals) >= 2 else 0.0
    if episode_count < 2 or interval_mean <= 0:
        interval_cv = None
    else:
        interval_cv = interval_std / interval_mean

    return {
        "interval_ms": {
            "mean": interval_mean,
            "std": interval_std,
            "p50": _quantile(intervals, 0.50),
            "p95": _quantile(intervals, 0.95),
        },
        "interval_cv": interval_cv,
        "reclaim_frequency_per_hour": (episode_count / eval_hours) if eval_hours > 0 else 0.0,
        "reclaim_frequency_per_1k_invocations": (
            episode_count / total_invocations * 1000 if total_invocations > 0 else 0.0
        ),
        "eval_window_ms": eval_window_ms,
    }


def decision_overhead(policy, total_invocations):
    """Whole-run overhead proxies (include warmup); not exact instruction counts."""
    if policy is None:
        return {
            "eviction_candidate_comparisons": None,
            "ttl_scan_visits": None,
            "eviction_count": None,
            "ttl_reclaim_count": None,
            "ttl_active_scans": None,
            "ttl_skipped_scans": None,
            "comparisons_per_1k_invocations": None,
            "ttl_visits_per_1k_invocations": None,
        }
    comparisons = getattr(policy, "eviction_candidate_comparisons", 0)
    visits = getattr(policy, "ttl_scan_visits", 0)
    eviction_count = getattr(policy, "eviction_count", None)
    if eviction_count is None:
        eviction_count = sum(1 for row in policy.deletion_log if row["reason"] == "eviction")

    def per_1k(value):
        return value / total_invocations * 1000 if total_invocations > 0 else None

    return {
        "eviction_candidate_comparisons": comparisons,
        "ttl_scan_visits": visits,
        "eviction_count": eviction_count,
        "ttl_reclaim_count": getattr(policy, "ttl_reclaim_count", None),
        "ttl_active_scans": getattr(policy, "ttl_layer_active_scans", None),
        "ttl_skipped_scans": getattr(policy, "ttl_layer_skipped_scans", None),
        "comparisons_per_1k_invocations": per_1k(comparisons),
        "ttl_visits_per_1k_invocations": per_1k(visits),
    }


def deletion_counts(policy, skip_warmup=True):
    """Deletion-log counts by reason after the warmup cutoff (reasons are expiry/eviction only)."""
    counts = {"expiry": 0, "eviction": 0, "total": 0}
    if policy is None:
        return counts
    cutoff = _warmup_cutoff(policy, skip_warmup)
    for row in policy.deletion_log:
        if not _after_cutoff(row["timestamp"], cutoff):
            continue
        reason = row["reason"]
        if reason == "expiry":
            counts["expiry"] += 1
            counts["total"] += 1
        elif reason == "eviction":
            counts["eviction"] += 1
            counts["total"] += 1
    return counts


def cold_start_cost_tail(policy, functions_info, skip_warmup=True):
    """Tail of the cold-start COST (c_i) distribution; not end-to-end latency (no queueing)."""
    causes = ("initial", "expiry_induced", "eviction_induced", "admission_failure")
    overall = {"count": 0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    by_cause = {c: {"count": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0} for c in causes}
    if policy is None:
        return {"overall": overall, "by_cause": by_cause}
    cutoff = _warmup_cutoff(policy, skip_warmup)
    all_costs = []
    cause_costs = {c: [] for c in causes}
    for event in policy.cold_start_log:
        if not _after_cutoff(event["timestamp"], cutoff):
            continue
        cost = functions_info.get(event["func_id"], {}).get("c_i", 0.0)
        all_costs.append(cost)
        if event["cause"] in cause_costs:
            cause_costs[event["cause"]].append(cost)
    if all_costs:
        overall = {
            "count": len(all_costs),
            "mean": float(np.mean(all_costs)),
            "p50": _quantile(all_costs, 0.50),
            "p90": _quantile(all_costs, 0.90),
            "p95": _quantile(all_costs, 0.95),
            "p99": _quantile(all_costs, 0.99),
            "max": float(max(all_costs)),
        }
    for cause, costs in cause_costs.items():
        if costs:
            by_cause[cause] = {
                "count": len(costs),
                "p50": _quantile(costs, 0.50),
                "p95": _quantile(costs, 0.95),
                "p99": _quantile(costs, 0.99),
                "max": float(max(costs)),
            }
    return {"overall": overall, "by_cause": by_cause}


def cold_start_share(breakdown):
    """Per-cause share of cold-start events and cost from cold_start_breakdown (zero-safe)."""
    causes = ("initial", "expiry_induced", "eviction_induced", "admission_failure")
    total_starts = sum(breakdown[f"{c}_cold_starts"] for c in causes)
    total_cost = sum(breakdown[f"{c}_cold_cost"] for c in causes)

    def share(numerator, denominator):
        return numerator / denominator if denominator > 0 else 0.0

    return {
        cause: {
            "event_share": share(breakdown[f"{cause}_cold_starts"], total_starts),
            "cost_share": share(breakdown[f"{cause}_cold_cost"], total_cost),
        }
        for cause in causes
    }


def _deletion_reason_block(policy, reason, total_requests, skip_warmup):
    cutoff = _warmup_cutoff(policy, skip_warmup)
    batches = defaultdict(int)
    if policy is not None:
        for row in policy.deletion_log:
            if row["reason"] != reason:
                continue
            if not _after_cutoff(row["timestamp"], cutoff):
                continue
            batches[row["timestamp"]] += 1

    batch_sizes = list(batches.values())
    n_deletions = int(sum(batch_sizes))
    n_batches = int(len(batch_sizes))

    timestamps = sorted(batches.keys())
    intervals = [timestamps[i + 1] - timestamps[i] for i in range(n_batches - 1)]
    if intervals:
        interval_mean = float(np.mean(intervals))
        interval_std = float(np.std(intervals))  # population std (ddof=0)
        interval_cv = interval_std / interval_mean if interval_mean > 0 else 0.0
    else:
        interval_mean = interval_std = interval_cv = 0.0

    def per_1k(value):
        return value / total_requests * 1000 if total_requests > 0 else 0.0

    return {
        "n_deletions": n_deletions,
        "n_batches": n_batches,
        "batch_size": {
            "mean": float(np.mean(batch_sizes)) if batch_sizes else 0.0,
            "p50": _quantile(batch_sizes, 0.50),
            "p95": _quantile(batch_sizes, 0.95),
            "p99": _quantile(batch_sizes, 0.99),
            "max": int(max(batch_sizes)) if batch_sizes else 0,
        },
        "interval_ms": {
            "mean": interval_mean,
            "std": interval_std,
            "cv": interval_cv,
        },
        "deletions_per_1k_requests": per_1k(n_deletions),
        "batches_per_1k_requests": per_1k(n_batches),
    }


def deletion_dynamics(policy, total_requests=0, skip_warmup=True):
    """Per-scan/per-request deletion batching and reclaim frequency, grouped by deletion timestamp.

    A deletion batch is all same-reason deletions sharing one timestamp: expiry deletions sharing a
    check_ttl(current_time) scan, eviction deletions sharing one on_request path. Per-reason blocks
    are warmup-truncated via _warmup_cutoff/_after_cutoff (same cutoff as cold_start_breakdown /
    deletion_counts).

    ttl_scan_counters are policy-private counters (DTLM family only). They cover the whole run and
    are NOT warmup-truncated, so they are reference-only: do not divide them against the
    warmup-filtered n_batches as a strict ratio. Use batches_per_1k_requests and
    deletions_per_1k_requests as the primary reclaim-frequency fields.
    """
    result = {
        reason: _deletion_reason_block(policy, reason, total_requests, skip_warmup)
        for reason in ("expiry", "eviction")
    }

    active = getattr(policy, "ttl_layer_active_scans", None)
    skipped = getattr(policy, "ttl_layer_skipped_scans", None)
    if active is not None and skipped is not None:
        result["ttl_scan_counters"] = {
            "active": int(active),
            "skipped": int(skipped),
            "total": int(active) + int(skipped),
        }
    else:
        result["ttl_scan_counters"] = {"active": None, "skipped": None, "total": None}
    return result


def summary(results, functions_info, M, policy=None, memory_unconstrained=False, skip_warmup=True):
    filtered = _filtered_results(results, skip_warmup)
    total_reqs = len(filtered)
    total_colds = sum(1 for _, _, cold, _, _ in filtered if cold)
    hit_count = sum(1 for _, _, cold, _, _ in filtered if not cold)
    total_invocations = total_reqs
    hit_rate = hit_count / total_invocations if total_invocations > 0 else 0.0
    breakdown = cold_start_breakdown(policy, functions_info, skip_warmup=skip_warmup)
    util_stats = utilization_stats(results, M, policy=policy, skip_warmup=skip_warmup)
    per_function_stats = {}
    if policy is not None:
        per_function_stats = {
            func_id: {
                "cold_start_cost": float(stats["cold_start_cost"]),
                "cold_start_count": int(stats["cold_start_count"]),
                "request_count": int(stats["request_count"]),
            }
            for func_id, stats in policy.per_function_stats.items()
        }

    return {
        "cold_start_rate": cold_start_rate(results, skip_warmup),
        "total_cold_start_cost": total_cold_start_cost(results, functions_info, skip_warmup),
        "avg_memory_utilization": avg_memory_utilization(results, M, policy=policy, skip_warmup=skip_warmup),
        "peak_memory_mb": peak_memory(results, skip_warmup),
        "total_requests": total_reqs,
        "total_cold_starts": total_colds,
        "memory_unconstrained": memory_unconstrained,
        "cold_start_breakdown": breakdown,
        "utilization_stats": util_stats,
        "per_function_stats": per_function_stats,
        # --- read-only instrumentation (C metrics); all keys additive ---
        "total_invocations": total_invocations,
        "hit_count": hit_count,
        "hit_rate": hit_rate,
        "cold_start_cost_proxy": cold_start_cost_proxy(policy, functions_info, skip_warmup=skip_warmup),
        "deletion_batch_stats": deletion_batch_stats(policy, skip_warmup=skip_warmup),
        "deletion_interval_stats": deletion_interval_stats(policy, results, total_invocations, skip_warmup=skip_warmup),
        "decision_overhead": decision_overhead(policy, total_invocations),
        # --- Track C derived/aggregated metrics; all keys additive ---
        "cache_hit_rate": hit_count / total_reqs if total_reqs > 0 else 0.0,
        "deletion_counts": deletion_counts(policy, skip_warmup=skip_warmup),
        "cold_start_cost_tail": cold_start_cost_tail(policy, functions_info, skip_warmup=skip_warmup),
        "cold_start_share": cold_start_share(breakdown),
        "deletion_dynamics": deletion_dynamics(policy, total_reqs, skip_warmup=skip_warmup),
    }
