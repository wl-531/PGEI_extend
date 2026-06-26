"""Run PGEI p_deactivate sensitivity matrix."""

import json
import time
from pathlib import Path

from run_paper_experiments import (
    COLD_START_SCALE,
    DAYS,
    DTLM_VFINAL_KWARGS,
    SEED,
    WARMUP_DAYS,
    WORKING_SET_DAYS,
)
from runner import prepare_data, run_single


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "results" / "p_deactivate_sensitivity"
BASELINE_DIR = ROOT / "results" / "ei_baseline"

M_RATIOS = [0.3, 0.5, 0.7]
P_DEACTIVATE_VALUES = [0.85, 0.90, 0.95]
POLICY_NAME = "ei_dtlm"


def fmt_m(value):
    return f"{value:.1f}"


def fmt_p(value):
    return f"{value:.2f}"


def output_path(m_ratio, p_deactivate):
    return OUTPUT_DIR / f"{POLICY_NAME}_M{fmt_m(m_ratio)}_p{fmt_p(p_deactivate)}.json"


def load_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def metric(payload, name):
    return payload["metrics"][name]


def strip_runtime_seconds(value):
    if isinstance(value, dict):
        return {
            key: strip_runtime_seconds(item)
            for key, item in value.items()
            if key != "runtime_seconds"
        }
    if isinstance(value, list):
        return [strip_runtime_seconds(item) for item in value]
    return value


# Read-only instrumentation keys added to metrics for the journal extension.
# The sanity check below ignores them so it keeps comparing only pre-existing
# fields against older baselines (which do not carry these keys).
INSTRUMENTATION_METRIC_KEYS = {
    "total_invocations",
    "hit_count",
    "hit_rate",
    "cold_start_cost_proxy",
    "deletion_batch_stats",
    "deletion_interval_stats",
    "decision_overhead",
}


def strip_instrumentation(payload):
    if not isinstance(payload, dict):
        return payload
    cleaned = dict(payload)
    metrics = cleaned.get("metrics")
    if isinstance(metrics, dict):
        cleaned["metrics"] = {
            key: item
            for key, item in metrics.items()
            if key not in INSTRUMENTATION_METRIC_KEYS
        }
    return cleaned


def make_table(title, rows, formatter):
    lines = [
        f"## {title}",
        "",
        "| M_ratio | p=0.85 | p=0.90 | p=0.95 |",
        "|---:|---:|---:|---:|",
    ]
    for m_ratio in M_RATIOS:
        values = [formatter(rows[(m_ratio, p_value)]) for p_value in P_DEACTIVATE_VALUES]
        lines.append(f"| {fmt_m(m_ratio)} | {values[0]} | {values[1]} | {values[2]} |")
    lines.append("")
    return lines


def build_sanity_lines(rows):
    lines = ["## Sanity Check", ""]
    lines.append("Expected baseline files:")
    lines.append("")
    lines.append("| M_ratio | baseline path | exact_json | stable_payload_without_runtime | note |")
    lines.append("|---:|---|---|---|---|")

    for m_ratio in M_RATIOS:
        baseline_path = BASELINE_DIR / f"{POLICY_NAME}_{fmt_m(m_ratio)}.json"
        fresh_path = output_path(m_ratio, 0.95)
        if not baseline_path.exists():
            lines.append(
                f"| {fmt_m(m_ratio)} | `{baseline_path}` | MISSING | MISSING | "
                "baseline file not found |"
            )
            continue

        baseline = load_json(baseline_path)
        fresh = rows[(m_ratio, 0.95)]
        fresh_existing = strip_instrumentation(fresh)
        baseline_existing = strip_instrumentation(baseline)
        exact_json = "PASS" if fresh_existing == baseline_existing else "FAIL"
        stable_equal = strip_runtime_seconds(fresh_existing) == strip_runtime_seconds(baseline_existing)
        stable_payload = "PASS" if stable_equal else "FAIL"
        note = "identical" if exact_json == "PASS" else "differs"
        lines.append(
            f"| {fmt_m(m_ratio)} | `{baseline_path}` | {exact_json} | "
            f"{stable_payload} | {note} |"
        )

    lines.append("")
    return lines


def build_summary(rows, elapsed_seconds):
    lines = [
        "# PGEI p_deactivate Sensitivity",
        "",
        f"- policy: `{POLICY_NAME}`",
        f"- seed: `{SEED}`",
        f"- DAYS: `{DAYS}`",
        f"- WORKING_SET_DAYS: `{WORKING_SET_DAYS}`",
        f"- WARMUP_DAYS: `{WARMUP_DAYS}`",
        f"- cold_start_scale: `{COLD_START_SCALE}`",
        f"- base policy kwargs: `DTLM_VFINAL_KWARGS` from `run_paper_experiments.py`",
        f"- varied parameter: `p_deactivate` in `{P_DEACTIVATE_VALUES}`",
        f"- output_dir: `{OUTPUT_DIR}`",
        f"- elapsed_seconds: `{elapsed_seconds:.1f}`",
        "",
    ]

    lines.extend(
        make_table(
            "total_cold_start_cost",
            rows,
            lambda row: f"{metric(row, 'total_cold_start_cost'):,.0f}",
        )
    )

    def pct_change(row):
        baseline = metric(rows[(row["M_ratio"], 0.95)], "total_cold_start_cost")
        current = metric(row, "total_cold_start_cost")
        if baseline == 0:
            return "NA"
        return f"{((current - baseline) / baseline) * 100:+.2f}%"

    lines.extend(make_table("total_cold_start_cost change vs p=0.95", rows, pct_change))
    lines.extend(make_table("cold_start_rate", rows, lambda row: f"{metric(row, 'cold_start_rate'):.6f}"))
    lines.extend(build_sanity_lines(rows))
    return "\n".join(lines)


def run_matrix():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = prepare_data(seed=SEED, days=DAYS, working_set_days=WORKING_SET_DAYS)
    rows = {}
    total = len(M_RATIOS) * len(P_DEACTIVATE_VALUES)
    run_index = 0

    for m_ratio in M_RATIOS:
        for p_deactivate in P_DEACTIVATE_VALUES:
            run_index += 1
            policy_kwargs = dict(DTLM_VFINAL_KWARGS)
            policy_kwargs["p_deactivate"] = p_deactivate
            path = output_path(m_ratio, p_deactivate)
            print(
                f"[{run_index}/{total}] {POLICY_NAME} "
                f"M={fmt_m(m_ratio)} p={fmt_p(p_deactivate)}"
            )
            rows[(m_ratio, p_deactivate)] = run_single(
                data,
                POLICY_NAME,
                m_ratio,
                cold_start_scale=COLD_START_SCALE,
                policy_kwargs=policy_kwargs,
                output_path=str(path),
                warmup_days=WARMUP_DAYS,
            )

    return rows


def main():
    start = time.time()
    rows = run_matrix()
    elapsed_seconds = time.time() - start
    summary = build_summary(rows, elapsed_seconds)
    summary_path = OUTPUT_DIR / "summary.md"
    summary_path.write_text(summary + "\n", encoding="utf-8")
    print()
    print(summary)


if __name__ == "__main__":
    main()
