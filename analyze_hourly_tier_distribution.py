"""Analyze hourly activity-tier support in the paper trace subset."""

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import SEED
from data_loader import build_request_stream, forced_tail_sample, load_invocations_for_apps, load_memory
from runner import DAY_MS


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output"

PAPER_DAYS = (3, 12)
EVAL_DAYS = (5, 12)
HOUR_MS = 60 * 60 * 1000
EVAL_HOURS = (EVAL_DAYS[1] - EVAL_DAYS[0] + 1) * 24

HOT_THRESHOLD = 10
WARM_THRESHOLD = 1
DENSITY_RATIO_THRESHOLD = 2.0
SLOPE_CHANGE_THRESHOLD = 0.25


def ccdf_at(sorted_counts, threshold):
    if len(sorted_counts) == 0:
        return 0.0
    index = np.searchsorted(sorted_counts, threshold, side="left")
    return float((len(sorted_counts) - index) / len(sorted_counts))


def local_log_slope(sorted_counts, lo, hi):
    xs = []
    ys = []
    for x in range(lo, hi + 1):
        y = ccdf_at(sorted_counts, x)
        if y > 0:
            xs.append(np.log(float(x)))
            ys.append(np.log(y))
    if len(xs) < 2:
        return None
    slope, _ = np.polyfit(xs, ys, 1)
    return float(slope)


def slope_change_at_10(nonzero_counts):
    if len(nonzero_counts) == 0:
        return 0.0, None, None
    sorted_counts = np.sort(nonzero_counts)
    left = local_log_slope(sorted_counts, 5, 9)
    right = local_log_slope(sorted_counts, 10, 20)
    if left is None or right is None:
        return 0.0, left, right
    return abs(right - left), left, right


def collect_hourly_counts(stream):
    eval_start_ms = (EVAL_DAYS[0] - 1) * DAY_MS
    eval_end_ms = EVAL_DAYS[1] * DAY_MS

    first_seen_ms = {}
    hourly = Counter()
    eval_event_count = 0
    eval_app_ids = set()
    eval_func_ids = set()
    first_eval_events = []

    for timestamp_ms, func_id, app_id, _m_mb in stream:
        first_seen_ms.setdefault(func_id, timestamp_ms)
        if eval_start_ms <= timestamp_ms < eval_end_ms:
            hour_index = int((timestamp_ms - eval_start_ms) // HOUR_MS)
            hourly[(func_id, hour_index)] += 1
            eval_event_count += 1
            eval_app_ids.add(app_id)
            eval_func_ids.add(func_id)
            if len(first_eval_events) < 10:
                first_eval_events.append(
                    {
                        "function_id": func_id,
                        "timestamp_ms": int(timestamp_ms),
                        "hour_index": hour_index,
                    }
                )

    nonzero = np.array(list(hourly.values()), dtype=np.int64)

    with_zero = []
    resident_func_ids = set()
    for func_id in sorted(first_seen_ms):
        first_ts = first_seen_ms[func_id]
        if first_ts >= eval_end_ms:
            continue
        resident_func_ids.add(func_id)
        for hour_index in range(EVAL_HOURS):
            count = hourly.get((func_id, hour_index), 0)
            hour_start = eval_start_ms + hour_index * HOUR_MS
            if count > 0 or first_ts < hour_start:
                with_zero.append(count)

    return {
        "nonzero": nonzero,
        "with_zero": np.array(with_zero, dtype=np.int64),
        "hourly": hourly,
        "eval_event_count": eval_event_count,
        "eval_app_ids": sorted(eval_app_ids),
        "eval_func_ids": sorted(eval_func_ids),
        "resident_func_ids": sorted(resident_func_ids),
        "first_eval_events": first_eval_events,
    }


def compute_stats(nonzero_counts, with_zero_counts):
    if len(with_zero_counts) == 0:
        p_zero = 0.0
    else:
        p_zero = float(np.mean(with_zero_counts == 0))

    if len(nonzero_counts) == 0:
        p_warm_range = 0.0
        p_hot = 0.0
        density_ratio = 0.0
    else:
        p_warm_range = float(np.mean((nonzero_counts >= WARM_THRESHOLD) & (nonzero_counts < HOT_THRESHOLD)))
        p_hot = float(np.mean(nonzero_counts >= HOT_THRESHOLD))
        count_1 = int(np.sum(nonzero_counts == 1))
        count_2 = int(np.sum(nonzero_counts == 2))
        if count_2 == 0:
            density_ratio = float("inf") if count_1 > 0 else 0.0
        else:
            density_ratio = float(count_1 / count_2)

    slope_change, slope_left, slope_right = slope_change_at_10(nonzero_counts)
    count_1_mode = density_ratio >= DENSITY_RATIO_THRESHOLD
    kink_at_10 = slope_change >= SLOPE_CHANGE_THRESHOLD

    if 0.01 <= p_hot <= 0.15 and count_1_mode and kink_at_10:
        branch = "A"
        message = "BRANCH A: alpha version supported by distribution"
    elif 0.01 <= p_hot <= 0.30:
        branch = "B"
        message = "BRANCH B: alpha weak variant appropriate (tiering of continuous distribution)"
    else:
        branch = "C"
        message = "BRANCH C: beta version required; review whether algorithm effectively degenerates to 2-tier"

    return {
        "p_zero": p_zero,
        "p_warm_range": p_warm_range,
        "p_hot": p_hot,
        "density_ratio_1_over_2": density_ratio,
        "ccdf_slope_change_at_10": slope_change,
        "ccdf_slope_left_5_to_9": slope_left,
        "ccdf_slope_right_10_to_20": slope_right,
        "count_1_mode": count_1_mode,
        "kink_at_10": kink_at_10,
        "branch": branch,
        "branch_message": message,
    }


def make_figure(nonzero_counts, with_zero_counts, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

    max_count = int(max(with_zero_counts.max(initial=0), nonzero_counts.max(initial=0)))
    max_edge = max(1000.5, max_count + 0.5)
    bins = [-0.5, 0.5, 1.5, 4.5, 9.5, 19.5, 49.5, 99.5, 499.5, 999.5, max_edge]
    axes[0].hist(with_zero_counts, bins=bins, color="#4c78a8", edgecolor="white")
    axes[0].set_xscale("symlog", linthresh=2)
    axes[0].set_xticks([0, 1, 2, 5, 10, 20, 50, 100, 500, 1000])
    axes[0].set_xticklabels(["0", "1", "2", "5", "10", "20", "50", "100", "500", "1000+"])
    for threshold in [0, 1, 10]:
        axes[0].axvline(threshold, color="#d62728", linestyle="--", linewidth=1)
    axes[0].set_title("Hourly Invocation Count Distribution (with idle)")
    axes[0].set_xlabel("invocations per hour")
    axes[0].set_ylabel("count of (function, hour) pairs")
    axes[0].grid(True, axis="y", alpha=0.25)

    ax = axes[1]
    if len(nonzero_counts) > 0:
        sorted_counts = np.sort(nonzero_counts)
        x_values = sorted(set(nonzero_counts.tolist()) | {1, HOT_THRESHOLD})
        y_values = [ccdf_at(sorted_counts, x) for x in x_values]
        ax.step(x_values, y_values, where="post", color="#2ca02c", linewidth=2)
        for threshold in [1, HOT_THRESHOLD]:
            y = ccdf_at(sorted_counts, threshold)
            ax.axvline(threshold, color="#d62728", linestyle="--", linewidth=1)
            ax.axhline(y, color="#d62728", linestyle=":", linewidth=1)
            ax.annotate(
                f"P(X >= {threshold}) = {y:.3f}",
                xy=(threshold, y),
                xytext=(6, -14 if threshold == 1 else 8),
                textcoords="offset points",
                fontsize=9,
                color="#333333",
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(left=1)
        min_y = min(y for y in y_values if y > 0)
        ax.set_ylim(bottom=max(min_y * 0.8, 1e-4), top=1.2)
    ax.set_title("CCDF of Hourly Invocation Count (active hours only)")
    ax.set_xlabel("invocations per hour")
    ax.set_ylabel("P(X >= x)")
    ax.grid(True, which="both", alpha=0.25)

    fig.savefig(path, dpi=200)
    plt.close(fig)


def json_ready(value):
    if isinstance(value, float) and np.isinf(value):
        return "inf"
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    return value


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Hourly tier distribution analysis ===")
    print(f"seed={SEED}, paper_days={PAPER_DAYS}, evaluation_days={EVAL_DAYS}, hours={EVAL_HOURS}")

    app_mem = load_memory()
    sampled = forced_tail_sample(app_mem, seed=SEED)
    sampled_apps = sorted(sampled["HashApp"].tolist())
    inv = load_invocations_for_apps(set(sampled_apps))
    stream = build_request_stream(inv, sampled, day_range=PAPER_DAYS, seed=SEED)
    counts = collect_hourly_counts(stream)

    nonzero_path = OUT_DIR / "hourly_counts_nonzero.npy"
    with_zero_path = OUT_DIR / "hourly_counts_with_zero.npy"
    figure_path = OUT_DIR / "hourly_tier_distribution.png"
    stats_path = OUT_DIR / "hourly_tier_distribution_stats.json"

    np.save(nonzero_path, counts["nonzero"])
    np.save(with_zero_path, counts["with_zero"])
    make_figure(counts["nonzero"], counts["with_zero"], figure_path)
    stats = compute_stats(counts["nonzero"], counts["with_zero"])

    metadata = {
        "seed": SEED,
        "paper_days": PAPER_DAYS,
        "evaluation_days": EVAL_DAYS,
        "evaluation_hours": EVAL_HOURS,
        "selected_app_count": len(sampled_apps),
        "selected_app_ids": sampled_apps,
        "main_stream_event_count": len(stream),
        "evaluation_event_count": counts["eval_event_count"],
        "evaluation_app_count": len(counts["eval_app_ids"]),
        "evaluation_function_count": len(counts["eval_func_ids"]),
        "resident_function_count": len(counts["resident_func_ids"]),
        "evaluation_function_ids": counts["eval_func_ids"],
        "resident_function_ids": counts["resident_func_ids"],
        "first_eval_events": counts["first_eval_events"],
        "nonzero_pair_count": int(len(counts["nonzero"])),
        "with_zero_pair_count": int(len(counts["with_zero"])),
        "nonzero_output": str(nonzero_path.relative_to(ROOT)),
        "with_zero_output": str(with_zero_path.relative_to(ROOT)),
        "figure_output": str(figure_path.relative_to(ROOT)),
        "stats": stats,
        "decision_rule": {
            "density_ratio_threshold": DENSITY_RATIO_THRESHOLD,
            "slope_change_threshold": SLOPE_CHANGE_THRESHOLD,
            "branch_a": "0.01 <= p_hot <= 0.15 and count_1_mode and kink_at_10",
            "branch_b": "0.01 <= p_hot <= 0.30 and not branch_a",
            "branch_c": "p_hot < 0.01 or p_hot > 0.30",
        },
    }
    with stats_path.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(metadata), handle, indent=2)

    print(f"Selected app IDs ({len(sampled_apps)}):")
    print(json.dumps(sampled_apps, ensure_ascii=True))
    print(f"Evaluation function IDs ({len(counts['eval_func_ids'])}):")
    print(json.dumps(counts["eval_func_ids"], ensure_ascii=True))
    print(f"Main simulation events: {len(stream)}")
    print(f"Evaluation invocation events: {counts['eval_event_count']}")
    print("First evaluation invocation samples (function_id, timestamp_ms, hour_index):")
    for event in counts["first_eval_events"]:
        print(f"  {event['function_id']}, {event['timestamp_ms']}, {event['hour_index']}")

    print(f"Saved: {nonzero_path.relative_to(ROOT)}")
    print(f"Saved: {with_zero_path.relative_to(ROOT)}")
    print(f"Saved: {stats_path.relative_to(ROOT)}")

    print(f"p_zero = {stats['p_zero']:.6f}")
    print(f"p_warm_range = {stats['p_warm_range']:.6f}")
    print(f"p_hot = {stats['p_hot']:.6f}")
    density = stats["density_ratio_1_over_2"]
    density_text = "inf" if np.isinf(density) else f"{density:.6f}"
    print(f"density_ratio_1_over_2 = {density_text}")
    print(f"ccdf_slope_change_at_10 = {stats['ccdf_slope_change_at_10']:.6f}")
    print(f"count_1_mode = {stats['count_1_mode']}")
    print(f"kink_at_10 = {stats['kink_at_10']}")
    print(stats["branch_message"])
    print(f"VERDICT: BRANCH {stats['branch']}")
    print("Figure saved to: output/hourly_tier_distribution.png")


if __name__ == "__main__":
    main()
