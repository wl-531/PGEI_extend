"""Sweep the TTL multiplier for adaptive_ttl_gdsf at higher memory ratios."""

import csv
import json
from pathlib import Path

from runner import prepare_data, run_single

ROOT = Path(__file__).resolve().parent
BASELINE_DIR = ROOT / "results" / "baseline"
OUT_DIR = ROOT / "results" / "adaptive_ttl_gdsf_multiplier_sweep"

SEED = 42
DAYS = (3, 12)
WORKING_SET_DAYS = (5, 12)
WARMUP_DAYS = 2

M_RATIOS = [0.5, 0.7, 1.0]
MULTIPLIERS = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 24.0, 32.0]


def ensure_dirs():
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def read_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, payload):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"SAVED: {path}")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"SAVED: {path}")


def baseline_metrics(policy_name, m_ratio):
    path = BASELINE_DIR / f"{policy_name}_{m_ratio:.1f}.json"
    return read_json(path)["metrics"]


def result_path(m_ratio, multiplier):
    mult_tag = str(multiplier).replace(".", "p")
    return OUT_DIR / f"adaptive_ttl_gdsf_m{m_ratio:.1f}_mult{mult_tag}.json"


def summarize_best(rows):
    best_rows = []
    for m_ratio in M_RATIOS:
        candidates = [row for row in rows if row["M_ratio"] == m_ratio]
        best_rows.append(min(candidates, key=lambda row: row["total_cold_start_cost"]))
    return best_rows


def load_or_run(data, m_ratio, multiplier):
    output_path = result_path(m_ratio, multiplier)
    if output_path.exists():
        print(f"REUSE: {output_path}")
        return read_json(output_path)
    return run_single(
        data,
        "adaptive_ttl_gdsf",
        m_ratio,
        policy_kwargs={"multiplier": multiplier},
        output_path=str(output_path),
        warmup_days=WARMUP_DAYS,
    )


def write_markdown_summary(path, best_rows):
    lines = [
        "# Adaptive-TTL+GDSF multiplier sweep",
        "",
        f"- seed: {SEED}",
        f"- days: {DAYS}",
        f"- working_set_days: {WORKING_SET_DAYS}",
        f"- warmup_days: {WARMUP_DAYS}",
        f"- multipliers: {MULTIPLIERS}",
        f"- M_ratios: {M_RATIOS}",
        "",
        "| M | best multiplier | cost | csr | util | cost / GDSF | cost / DTLM |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in best_rows:
        lines.append(
            "| "
            f"{row['M_ratio']:.1f} | "
            f"{row['multiplier']:.1f} | "
            f"{row['total_cold_start_cost']:.1f} | "
            f"{row['cold_start_rate']:.6f} | "
            f"{row['avg_memory_utilization']:.6f} | "
            f"{row['cost_vs_gdsf']:.4f} | "
            f"{row['cost_vs_dtlm']:.4f} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"SAVED: {path}")


def main():
    ensure_dirs()
    data = prepare_data(seed=SEED, days=DAYS, working_set_days=WORKING_SET_DAYS)

    rows = []
    for multiplier in MULTIPLIERS:
        for m_ratio in M_RATIOS:
            result = load_or_run(data, m_ratio, multiplier)
            metrics = result["metrics"]
            gdsf = baseline_metrics("gdsf", m_ratio)
            dtlm = baseline_metrics("dtlm", m_ratio)
            rows.append(
                {
                    "M_ratio": m_ratio,
                    "multiplier": multiplier,
                    "cold_start_rate": metrics["cold_start_rate"],
                    "total_cold_start_cost": metrics["total_cold_start_cost"],
                    "avg_memory_utilization": metrics["avg_memory_utilization"],
                    "runtime_seconds": metrics["runtime_seconds"],
                    "cost_vs_gdsf": metrics["total_cold_start_cost"] / gdsf["total_cold_start_cost"],
                    "cost_vs_dtlm": metrics["total_cold_start_cost"] / dtlm["total_cold_start_cost"],
                    "csr_vs_gdsf": metrics["cold_start_rate"] / gdsf["cold_start_rate"],
                    "csr_vs_dtlm": metrics["cold_start_rate"] / dtlm["cold_start_rate"],
                }
            )
            print(
                "SWEEP "
                f"M={m_ratio:.1f} "
                f"mult={multiplier:.1f} "
                f"cost={metrics['total_cold_start_cost']:.1f} "
                f"csr={metrics['cold_start_rate']:.6f} "
                f"util={metrics['avg_memory_utilization']:.6f}"
            )

    rows.sort(key=lambda row: (row["M_ratio"], row["total_cold_start_cost"], row["multiplier"]))
    best_rows = summarize_best(rows)

    write_csv(OUT_DIR / "sweep_results.csv", rows)
    write_json(
        OUT_DIR / "best_by_m_ratio.json",
        {
            "seed": SEED,
            "days": list(DAYS),
            "working_set_days": list(WORKING_SET_DAYS),
            "warmup_days": WARMUP_DAYS,
            "multipliers": MULTIPLIERS,
            "M_ratios": M_RATIOS,
            "best_rows": best_rows,
        },
    )
    write_markdown_summary(OUT_DIR / "best_summary.md", best_rows)


if __name__ == "__main__":
    main()
