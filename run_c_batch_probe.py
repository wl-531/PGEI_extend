"""Step C: frozen EI-DTLM + GDSF on the real trace, panel_a regression gate, batch-stat extraction.

Read-only: reuses runner.run_single + the existing prepare_data convention, changes no policy
and no metrics. Step 1 regenerates the files panel_a reads and runs the project's own
validate_panel_a; step 2 only proceeds if the gate is fully PASS.
"""

import contextlib
import io
import json
import sys
import time
from pathlib import Path

from runner import prepare_data, run_single
from run_ei_full_experiments import (
    DTLM_V31_KWARGS,
    SEED,
    DAYS,
    WORKING_SET_DAYS,
    WARMUP_DAYS,
)
from generate_fig3_origin_csv import (
    PANEL_A_DTLM_TRUTH,
    PANEL_A_GDSF_TRUTH,
    build_panel_a_rows,
    validate_panel_a,
)

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
EI_BASELINE_DIR = RESULTS_DIR / "ei_baseline"
EI_ABLATION_DIR = RESULTS_DIR / "ei_ablation"
BASELINE_DIR = RESULTS_DIR / "baseline"
PROBE_DIR = RESULTS_DIR / "c_batch_probe"

M_RATIOS = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]


def fmt(value):
    return f"{value:.1f}"


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def has_batch_stats(path):
    if not Path(path).exists():
        return False
    try:
        payload = load_json(path)
    except Exception:
        return False
    return "deletion_batch_stats" in payload.get("metrics", {})


def find_reusable_dtlm(m):
    """Reuse only from ei_baseline/ or ei_ablation/, and only if deletion_batch_stats is present."""
    for path in (
        EI_BASELINE_DIR / f"ei_dtlm_{fmt(m)}.json",
        EI_BASELINE_DIR / f"dtlm_{fmt(m)}.json",
        EI_ABLATION_DIR / f"ei_dtlm_{fmt(m)}.json",
        EI_ABLATION_DIR / f"dtlm_{fmt(m)}.json",
    ):
        if has_batch_stats(path):
            return path
    return None


def find_reusable_gdsf(m):
    path = BASELINE_DIR / f"gdsf_{fmt(m)}.json"
    return path if path.exists() else None


def run_experiments(data):
    EI_BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    dtlm_paths = {}
    provenance = []

    for m in M_RATIOS:
        reuse = find_reusable_dtlm(m)
        if reuse is not None:
            dtlm_paths[m] = reuse
            provenance.append((m, "dtlm", "REUSE", str(reuse)))
        else:
            out = EI_BASELINE_DIR / f"ei_dtlm_{fmt(m)}.json"
            run_single(
                data,
                "ei_dtlm",
                m,
                cold_start_scale=1.0,
                policy_kwargs=dict(DTLM_V31_KWARGS),
                output_path=str(out),
                warmup_days=WARMUP_DAYS,
            )
            dtlm_paths[m] = out
            provenance.append((m, "dtlm", "RUN", str(out)))

        reuse_g = find_reusable_gdsf(m)
        if reuse_g is not None:
            provenance.append((m, "gdsf", "REUSE", str(reuse_g)))
        else:
            out_g = BASELINE_DIR / f"gdsf_{fmt(m)}.json"
            run_single(
                data,
                "gdsf",
                m,
                cold_start_scale=1.0,
                output_path=str(out_g),
                warmup_days=WARMUP_DAYS,
            )
            provenance.append((m, "gdsf", "RUN", str(out_g)))

    return dtlm_paths, provenance


def run_gate():
    """Run the project's own validate_panel_a; return (passed, captured_text, error)."""
    rows = build_panel_a_rows()
    buffer = io.StringIO()
    error = None
    try:
        with contextlib.redirect_stdout(buffer):
            validate_panel_a(rows)
    except Exception as exc:  # noqa: BLE001 - we want the message verbatim
        error = str(exc)
    return error is None, buffer.getvalue(), error, rows


def report_gate_failure(rows):
    index = {row["M"]: row for row in rows}
    print("\nDTLM actual vs frozen truth:")
    for m_str, expected in PANEL_A_DTLM_TRUTH.items():
        actual = index[m_str]["DTLM"]
        if actual == "NA":
            print(f"  M={m_str}: actual=NA expected={expected} diff=NA")
        else:
            diff = int(actual) - int(expected)
            print(f"  M={m_str}: actual={actual} expected={expected} diff={diff:+d}")
    print("GDSF actual vs frozen truth:")
    for m_str, expected in PANEL_A_GDSF_TRUTH.items():
        actual = index[m_str]["GDSF"]
        if actual == "NA":
            print(f"  M={m_str}: actual=NA expected={expected} diff=NA")
        else:
            diff = int(actual) - int(expected)
            print(f"  M={m_str}: actual={actual} expected={expected} diff={diff:+d}")


def extract_batch_row(m, path):
    metrics = load_json(path)["metrics"]
    dbs = metrics["deletion_batch_stats"]
    dis = metrics["deletion_interval_stats"]
    do = metrics["decision_overhead"]
    return {
        "M_ratio": m,
        "result_path": str(path),
        "episode_count": dbs["episode_count"],
        "batch_size": {k: dbs["batch_size"][k] for k in ("p50", "p95", "p99", "max", "mean")},
        "cost_proxy_freed": {k: dbs["cost_proxy_freed"][k] for k in ("p50", "p95", "p99", "sum")},
        "interval_cv": dis["interval_cv"],
        "reclaim_frequency_per_1k_invocations": dis["reclaim_frequency_per_1k_invocations"],
        "ttl_active_scans": do["ttl_active_scans"],
        "ttl_skipped_scans": do["ttl_skipped_scans"],
        "ttl_reclaim_count": do["ttl_reclaim_count"],
    }


def fnum(value):
    if value is None:
        return "None"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def build_table(rows):
    header = [
        "M", "episodes",
        "bs_p50", "bs_p95", "bs_p99", "bs_max", "bs_mean",
        "cost_p50", "cost_p95", "cost_p99", "cost_sum",
        "interval_cv", "reclaim/1k",
        "ttl_active", "ttl_skip", "ttl_reclaim",
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        bs = r["batch_size"]
        cf = r["cost_proxy_freed"]
        cells = [
            fmt(r["M_ratio"]), str(r["episode_count"]),
            fnum(bs["p50"]), fnum(bs["p95"]), fnum(bs["p99"]), fnum(bs["max"]), fnum(bs["mean"]),
            fnum(cf["p50"]), fnum(cf["p95"]), fnum(cf["p99"]), fnum(cf["sum"]),
            fnum(r["interval_cv"]), fnum(r["reclaim_frequency_per_1k_invocations"]),
            fnum(r["ttl_active_scans"]), fnum(r["ttl_skipped_scans"]), fnum(r["ttl_reclaim_count"]),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    t0 = time.time()
    print("=" * 72)
    print("STEP C batch probe")
    print(f"frozen DTLM kwargs: {DTLM_V31_KWARGS}")
    print(f"seed={SEED} days={DAYS} working_set_days={WORKING_SET_DAYS} warmup_days={WARMUP_DAYS}")
    print("=" * 72)

    data = prepare_data(seed=SEED, days=DAYS, working_set_days=WORKING_SET_DAYS)
    dtlm_paths, provenance = run_experiments(data)

    print("\n--- per-M provenance ---")
    for m, policy, kind, path in provenance:
        print(f"  M={fmt(m)} {policy}: {kind}  {path}")

    print("\n" + "=" * 72)
    print("STEP 1 GATE: generate_fig3_origin_csv.validate_panel_a")
    print("=" * 72)
    passed, gate_text, gate_error, rows = run_gate()
    print(gate_text, end="")
    if not passed:
        print(f"\nGATE FAILED: {gate_error}")
        report_gate_failure(rows)
        print("\nStopping before step 2 (frozen value mismatch).")
        sys.exit(1)
    print("GATE PASSED: all panel_a DTLM + GDSF frozen values match.")

    print("\n" + "=" * 72)
    print("STEP 2: deletion_batch_stats by M")
    print("=" * 72)
    batch_rows = [extract_batch_row(m, dtlm_paths[m]) for m in M_RATIOS]
    table = build_table(batch_rows)
    print(table)

    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    out_json = PROBE_DIR / "batch_size_by_M.json"
    payload = {
        "meta": {
            "policy": "ei_dtlm (DTLMExpInf, EI-GDSF full)",
            "frozen_kwargs": DTLM_V31_KWARGS,
            "seed": SEED,
            "days": list(DAYS),
            "working_set_days": list(WORKING_SET_DAYS),
            "warmup_days": WARMUP_DAYS,
            "M_ratios": M_RATIOS,
        },
        "by_M": {fmt(r["M_ratio"]): r for r in batch_rows},
    }
    with open(out_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"\nSAVED: {out_json}")
    print(f"\nTotal elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
