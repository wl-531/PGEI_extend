"""Generate deletion-pressure comparison table for four policies."""

import csv
import json
import time
from pathlib import Path

import numpy as np

from engine import simulate
from metrics import summary
from runner import DAY_MS, POLICY_MAP, prepare_data


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results" / "deletion_pressure_comparison_table"
FIGURES_DIR = ROOT / "figures"

SEED = 42
DAYS = (3, 12)
WORKING_SET_DAYS = (5, 12)
WARMUP_DAYS = 2
M_RATIOS = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]

DTLM_BASE_KWARGS = {
    "p_deactivate": 0.95,
    "hot_threshold": 10,
    "warm_threshold": 1,
    "tau_hot_ms": 1200000,
    "tau_warm_ms": 360000,
    "tau_cold_ms": 120000,
    "t_protect_ms": 60000,
    "ttl_scan_interval_ms": 60000,
}

POLICIES = [
    (
        "dtlm_gate_on",
        "DTLM",
        "dtlm_vanilla_gdsf",
        {**DTLM_BASE_KWARGS, "physical_delete_requires_pressure": True},
    ),
    (
        "simple_overlay",
        "Simple overlay",
        "dtlm_vanilla_gdsf",
        {**DTLM_BASE_KWARGS, "physical_delete_requires_pressure": False},
    ),
    ("adaptive_ttl_lru", "Adpt.-TTL+LRU", "adaptive_ttl_lru", {}),
    ("fixed_ttl_lru", "OpenWhisk-default", "fixed_ttl_lru", {}),
]


def json_default(value):
    """Convert numpy scalar values before JSON dump."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {value.__class__.__name__} is not JSON serializable")


def load_existing(path):
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return None


def extract_expiry_pressures(policy, warmup_end_ms):
    return [
        float(row["memory_utilization"])
        for row in policy.deletion_log
        if row["reason"] == "expiry" and row["timestamp"] >= warmup_end_ms
    ]


def pressure_summary(samples):
    values = np.array(samples, dtype=float)
    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)) if len(values) else 0.0,
        "pct_le_085": float(np.mean(values <= 0.85) * 100.0) if len(values) else 0.0,
        "pressure_samples": [round(float(value), 6) for value in values],
    }


def run_one(data, output_key, display_name, policy_name, policy_kwargs, m_ratio):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS_DIR / f"{output_key}_{m_ratio:.1f}.json"
    existing = load_existing(output_path)
    if existing is not None:
        print(f"REUSE: {output_path}")
        return existing

    functions_info = data["functions_info"]
    memory_budget = data["ws_mean"] * m_ratio
    warmup_end_ms = data["day_offset_ms"] + WARMUP_DAYS * DAY_MS
    policy_cls = POLICY_MAP[policy_name]

    started = time.time()
    policy = policy_cls(memory_budget, functions_info, **policy_kwargs)
    results = simulate(policy, data["stream"], warmup_end_ms=warmup_end_ms)
    metrics = summary(results, functions_info, memory_budget, policy=policy, skip_warmup=True)
    runtime_seconds = round(time.time() - started, 1)
    expiry = pressure_summary(extract_expiry_pressures(policy, warmup_end_ms))

    payload = {
        "output_key": output_key,
        "display_name": display_name,
        "policy": policy_name,
        "M_ratio": m_ratio,
        "M_MB": round(memory_budget, 1),
        "seed": data["seed"],
        "days": list(data["days"]),
        "working_set_days": list(data["working_set_days"]),
        "warmup_days": WARMUP_DAYS,
        "working_set_mean_MB": round(data["ws_mean"], 1),
        "policy_kwargs": dict(policy_kwargs),
        "runtime_seconds": runtime_seconds,
        "metrics": metrics,
        "expiry_deletion_pressure": expiry,
    }
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=json_default)
    print(f"SAVED: {output_path}")
    return payload


def table_row(payload):
    expiry = payload["expiry_deletion_pressure"]
    return {
        "Policy": payload["display_name"],
        "M": f"{payload['M_ratio']:.1f}",
        "Expiry count": int(expiry["count"]),
        "Mean p(t)": float(expiry["mean"]),
        "<=0.85": float(expiry["pct_le_085"]),
        "Total cold-start cost": float(payload["metrics"]["total_cold_start_cost"]),
    }


def format_markdown(rows):
    headers = ["Policy", "M", "Expiry count", "Mean p(t)", "<=0.85", "Total cold-start cost"]
    formatted = []
    for row in rows:
        formatted.append(
            {
                "Policy": row["Policy"],
                "M": row["M"],
                "Expiry count": f"{row['Expiry count']:,}",
                "Mean p(t)": f"{row['Mean p(t)']:.6f}",
                "<=0.85": f"{row['<=0.85']:.2f}%",
                "Total cold-start cost": f"{row['Total cold-start cost']:,.0f}",
            }
        )

    widths = {header: max(len(header), *(len(row[header]) for row in formatted)) for header in headers}
    lines = [
        "| " + " | ".join(header.ljust(widths[header]) for header in headers) + " |",
        "| " + " | ".join("-" * widths[header] for header in headers) + " |",
    ]
    for row in formatted:
        lines.append("| " + " | ".join(row[header].ljust(widths[header]) for header in headers) + " |")
    return "\n".join(lines)


def save_outputs(rows, markdown):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = FIGURES_DIR / "deletion_pressure_comparison_table.csv"
    md_path = FIGURES_DIR / "deletion_pressure_comparison_table.md"
    json_path = FIGURES_DIR / "deletion_pressure_comparison_table.json"

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    md_path.write_text(markdown + "\n", encoding="utf-8")
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump({"rows": rows, "raw_result_dir": str(RESULTS_DIR)}, handle, indent=2, default=json_default)

    print(f"SAVED: {csv_path}")
    print(f"SAVED: {md_path}")
    print(f"SAVED: {json_path}")


def main():
    print("Experiment setup")
    print(f"  seed: {SEED}")
    print(f"  days: {DAYS}")
    print(f"  working_set_days: {WORKING_SET_DAYS}")
    print(f"  warmup_days: {WARMUP_DAYS}")
    print(f"  M_ratios: {M_RATIOS}")
    print("  policies: " + ", ".join(display for _, display, _, _ in POLICIES))

    data = prepare_data(seed=SEED, days=DAYS, working_set_days=WORKING_SET_DAYS)
    rows = []
    for output_key, display_name, policy_name, policy_kwargs in POLICIES:
        for m_ratio in M_RATIOS:
            print(f"\nRunning {display_name}, M={m_ratio:.1f}")
            payload = run_one(data, output_key, display_name, policy_name, policy_kwargs, m_ratio)
            rows.append(table_row(payload))

    markdown = format_markdown(rows)
    save_outputs(rows, markdown)
    print("\n" + markdown)


if __name__ == "__main__":
    main()
