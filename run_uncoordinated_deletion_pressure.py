"""Run deletion-pressure comparison for three policy combinations."""

import csv
import json
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from engine import simulate
from metrics import summary
from runner import DAY_MS, POLICY_MAP, prepare_data


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results" / "uncoordinated_deletion_pressure"
FIGURES_DIR = ROOT / "figures"

SEED = 42
DAYS = (3, 12)
WORKING_SET_DAYS = (5, 12)
WARMUP_DAYS = 2
M_RATIOS = [0.3, 0.5, 0.7, 1.0]

THRESHOLD_LOW = 0.85
THRESHOLD_HIGH = 0.95

DTLM_VFINAL_KWARGS = {
    "physical_delete_requires_pressure": True,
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
    ("dtlm", "DTLM", dict(DTLM_VFINAL_KWARGS)),
    ("adaptive_ttl_lru", "Adpt.-TTL+LRU", None),
    ("fixed_ttl_lru", "OpenWhisk-default", None),
]

COLORS = {
    "dtlm": "#111111",
    "adaptive_ttl_lru": "#FF7F0E",
    "fixed_ttl_lru": "#E377C2",
}


def json_default(value):
    """Convert numpy scalars before writing result files."""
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


def quantile(values, q):
    """Return a safe quantile for possibly empty arrays."""
    return float(np.quantile(values, q)) if len(values) else 0.0


def extract_pressures(policy, reason, warmup_end_ms):
    return [
        float(row["memory_utilization"])
        for row in policy.deletion_log
        if row["reason"] == reason and row["timestamp"] >= warmup_end_ms
    ]


def pressure_stats(samples):
    values = np.array(samples, dtype=float)
    bins = np.linspace(0.0, 1.0, 21)
    hist, edges = np.histogram(values, bins=bins)
    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)) if len(values) else 0.0,
        "median": quantile(values, 0.50),
        "p5": quantile(values, 0.05),
        "p25": quantile(values, 0.25),
        "p75": quantile(values, 0.75),
        "p95": quantile(values, 0.95),
        "pct_le_085": float(np.mean(values <= THRESHOLD_LOW) * 100) if len(values) else 0.0,
        "pct_ge_095": float(np.mean(values >= THRESHOLD_HIGH) * 100) if len(values) else 0.0,
        "hist_bins": [round(float(value), 2) for value in edges],
        "hist_counts": [int(value) for value in hist],
    }


def run_one(data, policy_name, display_name, policy_kwargs, m_ratio):
    output_path = RESULTS_DIR / f"{policy_name}_{m_ratio:.1f}.json"
    existing = load_existing(output_path)
    if existing is not None:
        print(f"REUSE: {output_path}")
        return existing

    functions_info = data["functions_info"]
    memory_budget = data["ws_mean"] * m_ratio
    warmup_end_ms = data["day_offset_ms"] + WARMUP_DAYS * DAY_MS

    policy_cls = POLICY_MAP[policy_name]
    kwargs = dict(policy_kwargs or {})
    policy = policy_cls(memory_budget, functions_info, **kwargs)

    started = time.time()
    results = simulate(policy, data["stream"], warmup_end_ms=warmup_end_ms)
    metrics = summary(results, functions_info, memory_budget, policy=policy, skip_warmup=True)
    runtime_seconds = round(time.time() - started, 1)

    expiry_samples = extract_pressures(policy, "expiry", warmup_end_ms)
    eviction_samples = extract_pressures(policy, "eviction", warmup_end_ms)
    expiry_stats = pressure_stats(expiry_samples)
    eviction_stats = pressure_stats(eviction_samples)

    payload = {
        "policy": policy_name,
        "display_name": display_name,
        "M_ratio": m_ratio,
        "M_MB": round(memory_budget, 1),
        "seed": data["seed"],
        "days": list(data["days"]),
        "working_set_days": list(data["working_set_days"]),
        "warmup_days": WARMUP_DAYS,
        "working_set_mean_MB": round(data["ws_mean"], 1),
        "policy_kwargs": kwargs,
        "runtime_seconds": runtime_seconds,
        "metrics": metrics,
        "final_state": policy.get_state(),
        "expiry_deletion_pressure": {
            **expiry_stats,
            "pressure_samples": [round(value, 6) for value in expiry_samples],
        },
        "eviction_deletion_pressure": {
            **eviction_stats,
            "pressure_samples": [round(value, 6) for value in eviction_samples],
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=json_default)
    print(f"SAVED: {output_path}")
    return payload


def summary_row(payload):
    metrics = payload["metrics"]
    expiry = payload["expiry_deletion_pressure"]
    eviction = payload["eviction_deletion_pressure"]
    breakdown = metrics["cold_start_breakdown"]
    return {
        "policy": payload["policy"],
        "display_name": payload["display_name"],
        "M_ratio": f"{payload['M_ratio']:.1f}",
        "M_MB": payload["M_MB"],
        "expiry_count": expiry["count"],
        "expiry_mean_pressure": round(expiry["mean"], 6),
        "expiry_median_pressure": round(expiry["median"], 6),
        "expiry_p95_pressure": round(expiry["p95"], 6),
        "expiry_pct_le_085": round(expiry["pct_le_085"], 2),
        "expiry_pct_ge_095": round(expiry["pct_ge_095"], 2),
        "eviction_count": eviction["count"],
        "eviction_mean_pressure": round(eviction["mean"], 6),
        "total_cold_start_cost": round(metrics["total_cold_start_cost"], 1),
        "total_cold_starts": metrics["total_cold_starts"],
        "cold_start_rate": round(metrics["cold_start_rate"], 8),
        "avg_memory_utilization": round(metrics["avg_memory_utilization"], 6),
        "expiry_induced_cold_starts": breakdown["expiry_induced_cold_starts"],
        "expiry_induced_cold_cost": round(breakdown["expiry_induced_cold_cost"], 1),
        "eviction_induced_cold_starts": breakdown["eviction_induced_cold_starts"],
        "eviction_induced_cold_cost": round(breakdown["eviction_induced_cold_cost"], 1),
        "runtime_seconds": payload["runtime_seconds"],
    }


def save_summary(rows, payloads):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    json_path = FIGURES_DIR / "uncoordinated_deletion_pressure_stats.json"
    csv_path = FIGURES_DIR / "uncoordinated_deletion_pressure_summary.csv"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "seed": SEED,
                "days": list(DAYS),
                "working_set_days": list(WORKING_SET_DAYS),
                "warmup_days": WARMUP_DAYS,
                "m_ratios": M_RATIOS,
                "policies": [
                    {"policy": name, "display_name": display}
                    for name, display, _ in POLICIES
                ],
                "summary": rows,
                "raw_result_dir": str(RESULTS_DIR),
                "raw_results": [
                    str(RESULTS_DIR / f"{item['policy']}_{item['M_ratio']:.1f}.json")
                    for item in payloads
                ],
            },
            handle,
            indent=2,
            default=json_default,
        )

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"SAVED: {json_path}")
    print(f"SAVED: {csv_path}")
    return json_path, csv_path


def plot_m1_histograms(payloads):
    selected = [item for item in payloads if abs(item["M_ratio"] - 1.0) < 1e-9]
    bins = np.linspace(0.0, 1.0, 21)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(8.1, 2.8), sharex=True)
    for ax, payload in zip(axes, selected):
        policy_name = payload["policy"]
        display_name = payload["display_name"]
        expiry = payload["expiry_deletion_pressure"]
        values = np.array(expiry["pressure_samples"], dtype=float)
        ax.hist(values, bins=bins, color=COLORS[policy_name], edgecolor="white", linewidth=0.45)
        ax.axvline(expiry["mean"], color="#B22222", linewidth=1.2, linestyle="--")
        ax.set_title(display_name)
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks(np.linspace(0.0, 1.0, 6))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        note = (
            f"mean = {expiry['mean']:.2f}\n"
            f"n = {expiry['count']:,}\n"
            f"{expiry['pct_le_085']:.1f}% <= 0.85"
        )
        ax.annotate(
            note,
            xy=(0.97, 0.95),
            xycoords="axes fraction",
            ha="right",
            va="top",
            fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="gray", alpha=0.85),
        )

    axes[0].set_ylabel("Expiry deletions")
    for ax in axes:
        ax.set_xlabel(r"Deletion pressure $p(t)$")

    fig.tight_layout()
    pdf_path = FIGURES_DIR / "uncoordinated_deletion_pressure_m1.pdf"
    png_path = FIGURES_DIR / "uncoordinated_deletion_pressure_m1.png"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"SAVED: {pdf_path}")
    print(f"SAVED: {png_path}")
    return pdf_path, png_path


def plot_summary(payloads):
    by_policy = {name: [] for name, _, _ in POLICIES}
    for payload in payloads:
        by_policy[payload["policy"]].append(payload)
    for rows in by_policy.values():
        rows.sort(key=lambda item: item["M_ratio"])

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharex=True)
    for policy_name, display_name, _ in POLICIES:
        rows = by_policy[policy_name]
        x = [row["M_ratio"] for row in rows]
        mean_pressure = [row["expiry_deletion_pressure"]["mean"] for row in rows]
        pct_le_085 = [row["expiry_deletion_pressure"]["pct_le_085"] for row in rows]
        axes[0].plot(x, mean_pressure, marker="o", linewidth=1.4, label=display_name, color=COLORS[policy_name])
        axes[1].plot(x, pct_le_085, marker="o", linewidth=1.4, label=display_name, color=COLORS[policy_name])

    axes[0].set_ylabel("Mean deletion pressure")
    axes[1].set_ylabel(r"Expiry deletions <= 0.85 (%)")
    for ax in axes:
        ax.set_xlabel(r"Memory budget ratio $M$ / working set")
        ax.set_xticks(M_RATIOS)
        ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.65)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(frameon=False, fontsize=7.5)

    fig.tight_layout()
    pdf_path = FIGURES_DIR / "uncoordinated_deletion_pressure_summary.pdf"
    png_path = FIGURES_DIR / "uncoordinated_deletion_pressure_summary.png"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"SAVED: {pdf_path}")
    print(f"SAVED: {png_path}")
    return pdf_path, png_path


def main():
    print("Experiment setup")
    print(f"  seed: {SEED}")
    print(f"  days: {DAYS}")
    print(f"  working_set_days: {WORKING_SET_DAYS}")
    print(f"  warmup_days: {WARMUP_DAYS}")
    print(f"  M_ratios: {M_RATIOS}")
    print("  policies: " + ", ".join(display for _, display, _ in POLICIES))

    data = prepare_data(seed=SEED, days=DAYS, working_set_days=WORKING_SET_DAYS)
    payloads = []
    rows = []
    for policy_name, display_name, policy_kwargs in POLICIES:
        for m_ratio in M_RATIOS:
            print(f"\nRunning {display_name} ({policy_name}), M={m_ratio:.1f}")
            payload = run_one(data, policy_name, display_name, policy_kwargs, m_ratio)
            payloads.append(payload)
            row = summary_row(payload)
            rows.append(row)
            print(
                f"  expiry_count={row['expiry_count']}, "
                f"mean_p={row['expiry_mean_pressure']:.4f}, "
                f"pct<=0.85={row['expiry_pct_le_085']:.2f}%, "
                f"cost={row['total_cold_start_cost']:,.0f}"
            )

    save_summary(rows, payloads)
    plot_m1_histograms(payloads)
    plot_summary(payloads)


if __name__ == "__main__":
    main()
