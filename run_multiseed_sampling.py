"""Run multi-seed workload sampling experiments for baseline policies."""

import argparse
import csv
import json
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from policies.dtlm_ei import DTLMExpInf
from policies.dtlm_vanilla_gdsf import DTLMVanillaGDSF
from runner import POLICY_MAP, prepare_data, run_single

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
OUTPUT_DIR = RESULTS_DIR / "multiseed"
BASELINE_DIR = RESULTS_DIR / "baseline"
EI_ABLATION_DIR = RESULTS_DIR / "ei_ablation"
PAPER_TABLE3_PATH = ROOT / "figures" / "fig3_panel_a.csv"
ERROR_LOG_PATH = OUTPUT_DIR / "errors.json"

SEEDS = [42, 123, 456, 789, 1024]
NEW_SEEDS = [123, 456, 789, 1024]
WORKLOAD_SEED_OVERRIDES = {
    123: 4123,
}
DAYS = (3, 12)
WORKING_SET_DAYS = (5, 12)
WARMUP_DAYS = 2
M_RATIOS = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]

POLICIES = [
    "dtlm",
    "gdsf",
    "lru",
    "lfu",
    "c2rd_sr",
    "iat_adaptive_ttl",
    "adaptive_ttl_lru",
    "fixed_ttl_lru",
    "ttlmin_extnd",
]

DTLM_KWARGS = {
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

POLICY_LABELS = {
    "dtlm": "DTLM",
    "gdsf": "GDSF",
    "lru": "LRU",
    "lfu": "LFU",
    "c2rd_sr": "C2RD-SR",
    "iat_adaptive_ttl": "IAT-Adaptive-TTL",
    "adaptive_ttl_lru": "Adaptive-TTL-LRU",
    "fixed_ttl_lru": "Fixed-TTL-LRU",
    "ttlmin_extnd": "TTL-Min-Extnd",
}

PAPER_TABLE_COLUMNS = {
    "dtlm": "DTLM",
    "gdsf": "GDSF",
    "lru": "LRU",
    "lfu": "LFU",
    "c2rd_sr": "C2RD-SR",
    "iat_adaptive_ttl": "IAT-Adaptive TTL (Adm.)",
    "adaptive_ttl_lru": "Adaptive-TTL+LRU",
    "fixed_ttl_lru": "OpenWhisk-default",
    "ttlmin_extnd": "TTLmin_extnd",
}


def fmt_ratio(value):
    return f"{float(value):.1f}"


def format_cost(value):
    if value is None:
        return ""
    value = float(value)
    if abs(value - round(value)) < 1e-6:
        return str(int(round(value)))
    return f"{value:.6f}"


def format_pct(value):
    if value is None:
        return "-"
    return f"{value:+.1f}%"


def load_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def result_path(seed, policy, m_ratio):
    filename = f"{policy}_{fmt_ratio(m_ratio)}.json"
    if int(seed) == 42:
        if policy == "dtlm":
            return EI_ABLATION_DIR / f"ei_dtlm_{fmt_ratio(m_ratio)}.json"
        return BASELINE_DIR / filename
    return OUTPUT_DIR / f"seed_{seed}" / filename


def workload_seed_for(seed):
    return WORKLOAD_SEED_OVERRIDES.get(int(seed), int(seed))


def prepare_workload_data(seed):
    workload_seed = workload_seed_for(seed)
    data = prepare_data(seed=workload_seed, days=DAYS, working_set_days=WORKING_SET_DAYS)
    data["reported_seed"] = int(seed)
    data["workload_seed"] = workload_seed
    return data


def validate_policies():
    missing = [policy for policy in POLICIES if policy not in POLICY_MAP]
    if missing:
        raise ValueError(f"Missing policies in runner.POLICY_MAP: {missing}")
    if POLICY_MAP["dtlm"] is not DTLMExpInf:
        raise ValueError("runner.POLICY_MAP['dtlm'] must point to policies.dtlm_ei.DTLMExpInf")
    if POLICY_MAP.get("dtlm_vanilla_gdsf") is not DTLMVanillaGDSF:
        raise ValueError("runner.POLICY_MAP must expose dtlm_vanilla_gdsf for the vanilla-GDSF ablation")


def validate_and_save_sample_stats(data, seed):
    """验证抽样保留了 full trace 的三个关键分布特征"""
    stream = data["stream"]
    functions_info = data["functions_info"]
    ws_mean = data["ws_mean"]

    stats = {
        "seed": seed,
        "workload_seed": data.get("workload_seed", seed),
        "n_functions": len(functions_info),
        "n_requests": len(stream),
        "working_set_mean_mb": round(float(ws_mean), 1),
    }

    func_counts = Counter(event[1] for event in stream)
    sorted_counts = sorted(func_counts.values(), reverse=True)
    if sorted_counts:
        top_10_pct_n = max(1, len(sorted_counts) // 10)
        top_10_pct_share = sum(sorted_counts[:top_10_pct_n]) / sum(sorted_counts)
        stats["zipfian_top10pct_request_share"] = round(top_10_pct_share, 4)
    else:
        stats["zipfian_top10pct_request_share"] = 0.0

    mem_values = [info["m_i"] for info in functions_info.values()]
    if mem_values:
        mem_mean = float(np.mean(mem_values))
        mem_std = float(np.std(mem_values))
        stats["mem_footprint_mean_mb"] = round(mem_mean, 1)
        stats["mem_footprint_std_mb"] = round(mem_std, 1)
        stats["mem_footprint_cv"] = round(mem_std / mem_mean, 4) if mem_mean else 0.0
        stats["mem_footprint_min_mb"] = round(min(mem_values), 1)
        stats["mem_footprint_max_mb"] = round(max(mem_values), 1)

    func_timestamps = defaultdict(list)
    for ts, fid, _, _ in stream:
        func_timestamps[fid].append(ts)

    all_iats = []
    for ts_list in func_timestamps.values():
        ts_list.sort()
        for i in range(1, len(ts_list)):
            all_iats.append(ts_list[i] - ts_list[i - 1])

    if all_iats:
        all_iats_sec = [iat / 1000 for iat in all_iats]
        stats["iat_median_sec"] = round(float(np.median(all_iats_sec)), 2)
        stats["iat_p10_sec"] = round(float(np.percentile(all_iats_sec, 10)), 2)
        stats["iat_p90_sec"] = round(float(np.percentile(all_iats_sec, 90)), 2)

    output_dir = OUTPUT_DIR / f"seed_{seed}"
    save_json(output_dir / "sample_stats.json", stats)
    print(f"[Seed {seed}] Sample stats saved: {stats}")
    return stats


def policy_kwargs_for(policy):
    if policy == "dtlm":
        return dict(DTLM_KWARGS)
    return None


def read_total_cost(path):
    payload = load_json(path)
    return float(payload["metrics"]["total_cold_start_cost"])


def load_paper_table3_costs():
    if not PAPER_TABLE3_PATH.exists():
        return {}

    costs = {}
    with open(PAPER_TABLE3_PATH, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            m_ratio = float(row["M"])
            for policy, column in PAPER_TABLE_COLUMNS.items():
                if column in row and row[column] not in ("", "NA"):
                    costs[(42, m_ratio, policy)] = float(row[column])
    return costs


def existing_result_is_reusable(path, policy, seed=None):
    if not path.exists():
        return False
    if seed is not None:
        expected_workload_seed = workload_seed_for(seed)
        payload = load_json(path)
        if int(payload.get("workload_seed", payload.get("data_seed", payload.get("seed", seed)))) != expected_workload_seed:
            return False
    else:
        payload = None

    if policy != "dtlm":
        return True

    if payload is None:
        payload = load_json(path)
    if payload.get("policy_class") != "policies.dtlm_ei.DTLMExpInf":
        return False
    saved_kwargs = dict(payload.get("policy_kwargs", {}))
    saved_kwargs.pop("sim_start_ms", None)
    return saved_kwargs == DTLM_KWARGS


def collect_costs(seeds=SEEDS, m_ratios=M_RATIOS, policies=POLICIES):
    costs = {}
    missing = []
    invalid = []
    table3_costs = load_paper_table3_costs()
    for seed in seeds:
        for m_ratio in m_ratios:
            for policy in policies:
                key = (seed, m_ratio, policy)
                if key in table3_costs:
                    costs[key] = table3_costs[key]
                    continue

                path = result_path(seed, policy, m_ratio)
                if not path.exists():
                    costs[key] = None
                    missing.append(str(path))
                    continue
                if not existing_result_is_reusable(path, policy, seed):
                    costs[key] = None
                    invalid.append({"path": str(path), "error": "stale result does not match current workload or policy class"})
                    continue
                try:
                    costs[key] = read_total_cost(path)
                except Exception as exc:
                    costs[key] = None
                    invalid.append({"path": str(path), "error": str(exc)})
    return costs, missing, invalid


def rank_for_dtlm(policy_costs):
    dtlm_cost = policy_costs.get("dtlm")
    if dtlm_cost is None:
        return None
    return 1 + sum(1 for cost in policy_costs.values() if cost is not None and cost < dtlm_cost)


def build_ranking_row(seed, m_ratio, costs):
    policy_costs = {
        policy: costs.get((seed, m_ratio, policy))
        for policy in POLICIES
    }
    row = {
        "seed": seed,
        "M": fmt_ratio(m_ratio),
    }
    for policy in POLICIES:
        row[f"{policy}_cost"] = format_cost(policy_costs[policy])

    if any(cost is None for cost in policy_costs.values()):
        row.update(
            {
                "dtlm_rank": "",
                "runner_up": "",
                "runner_up_cost": "",
                "gap_pct": "",
            }
        )
        return row

    dtlm_cost = policy_costs["dtlm"]
    dtlm_rank = rank_for_dtlm(policy_costs)
    row["dtlm_rank"] = dtlm_rank

    if dtlm_rank == 1:
        row["runner_up"] = "-"
        row["runner_up_cost"] = "-"
        row["gap_pct"] = "-"
        return row

    better_items = [
        (policy, cost)
        for policy, cost in policy_costs.items()
        if cost < dtlm_cost
    ]
    better_items.sort(key=lambda item: (item[1], POLICIES.index(item[0])))
    runner_policy, runner_cost = better_items[0]
    row["runner_up"] = POLICY_LABELS.get(runner_policy, runner_policy)
    row["runner_up_cost"] = format_cost(runner_cost)
    row["gap_pct"] = format_pct((dtlm_cost - runner_cost) / runner_cost * 100)
    return row


def generate_ranking_summary():
    costs, missing, invalid = collect_costs()
    rows = []
    for seed in SEEDS:
        for m_ratio in M_RATIOS:
            rows.append(build_ranking_row(seed, m_ratio, costs))

    output_path = OUTPUT_DIR / "ranking_summary.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        ["seed", "M"]
        + [f"{policy}_cost" for policy in POLICIES]
        + ["dtlm_rank", "runner_up", "runner_up_cost", "gap_pct"]
    )
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Ranking summary saved: {output_path}")
    if missing:
        print(f"Ranking summary missing result files: {len(missing)}")
    if invalid:
        print(f"Ranking summary invalid result files: {len(invalid)}")
    return rows


def summarize_non_first_ranks(ranks):
    non_first = [rank for rank in ranks if rank != 1]
    if not non_first:
        return "-"

    counts = Counter(non_first)
    parts = [f"Rank {rank} ({count})" for rank, count in sorted(counts.items())]
    if len(counts) == 1 and len(non_first) == len(ranks):
        return f"Rank {non_first[0]} (all)"
    return ", ".join(parts)


def median_and_range(values):
    if not values:
        return "-", "-"
    median = float(np.median(values))
    low = min(values)
    high = max(values)
    return f"{median:+.1f}%", f"[{low:+.1f}%, {high:+.1f}%]"


def sorted_policy_costs(policy_costs):
    items = [
        (policy, cost)
        for policy, cost in policy_costs.items()
        if cost is not None
    ]
    return sorted(items, key=lambda item: (item[1], POLICIES.index(item[0])))


def format_policy_cost(policy, cost):
    return f"{POLICY_LABELS.get(policy, policy)} ({format_cost(cost)})"


def generate_three_tier_report():
    costs, missing, invalid = collect_costs()
    lines = [
        "# Multi-Seed Workload Sampling Report",
        "",
        "## Setup",
        "",
        f"- Seeds: {', '.join(str(seed) for seed in SEEDS)}; seed=42 is reused from `{PAPER_TABLE3_PATH.relative_to(ROOT)}` when available.",
        f"- New seeds run by this script: {', '.join(str(seed) for seed in NEW_SEEDS)}.",
        f"- Workload seed overrides: `{json.dumps(WORKLOAD_SEED_OVERRIDES, sort_keys=True)}`.",
        f"- Days: {DAYS}; working-set days: {WORKING_SET_DAYS}; warmup days: {WARMUP_DAYS}.",
        f"- M ratios: {', '.join(fmt_ratio(value) for value in M_RATIOS)}.",
        f"- Policies: {', '.join(POLICIES)}.",
        f"- DTLM kwargs: `{json.dumps(DTLM_KWARGS, sort_keys=True)}`.",
        f"- Completeness: {len(SEEDS) * len(M_RATIOS)} ranking cells expected; missing={len(missing)}, invalid={len(invalid)}.",
        "- Rank is computed by ascending `total_cold_start_cost`; lower cost is better.",
        "",
        "## 第一层：排名稳定性",
        "",
        "Summary across 5 seeds. `Rank-1` means DTLM has the lowest `total_cold_start_cost` among all listed policies for that M.",
        "",
        "| M | DTLM Rank-1 次数 (x/5) | 非 Rank-1 时的排名 |",
        "|---|---:|---|",
    ]

    complete_rank_count = 0
    for m_ratio in M_RATIOS:
        ranks = []
        for seed in SEEDS:
            policy_costs = {
                policy: costs.get((seed, m_ratio, policy))
                for policy in POLICIES
            }
            if any(cost is None for cost in policy_costs.values()):
                continue
            ranks.append(rank_for_dtlm(policy_costs))

        complete_rank_count += len(ranks)
        rank_1_count = sum(1 for rank in ranks if rank == 1)
        rank_cell = f"{rank_1_count}/5"
        if len(ranks) < len(SEEDS):
            rank_cell += f" ({len(ranks)}/5 complete)"
        non_first_cell = summarize_non_first_ranks(ranks) if ranks else "insufficient data"
        lines.append(f"| {fmt_ratio(m_ratio)} | {rank_cell} | {non_first_cell} |")

    lines.extend(
        [
            "",
            "### Rank by seed",
            "",
            "| M | seed 42 | seed 123 | seed 456 | seed 789 | seed 1024 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for m_ratio in M_RATIOS:
        cells = []
        for seed in SEEDS:
            policy_costs = {
                policy: costs.get((seed, m_ratio, policy))
                for policy in POLICIES
            }
            rank = rank_for_dtlm(policy_costs)
            cells.append(f"Rank {rank}" if rank is not None else "NA")
        lines.append(f"| {fmt_ratio(m_ratio)} | {' | '.join(cells)} |")

    lines.extend(
        [
            "",
            "### M=1.0 rank-2 check",
            "",
            "The DTLM value is rank-2 when exactly one policy has lower cost than DTLM.",
            "",
            "| seed | Winner | DTLM cost | Next higher cost | Rank-2 window |",
            "|---:|---|---:|---|---|",
        ]
    )
    for seed in SEEDS:
        m_ratio = 1.0
        policy_costs = {
            policy: costs.get((seed, m_ratio, policy))
            for policy in POLICIES
        }
        items = sorted_policy_costs(policy_costs)
        policy_order = [policy for policy, _ in items]
        if "dtlm" not in policy_order:
            lines.append(f"| {seed} | NA | NA | NA | insufficient data |")
            continue
        dtlm_index = policy_order.index("dtlm")
        winner_policy, winner_cost = items[0]
        next_cell = "-"
        if dtlm_index + 1 < len(items):
            next_policy, next_cost = items[dtlm_index + 1]
            next_cell = format_policy_cost(next_policy, next_cost)
            window = f"({format_cost(winner_cost)}, {format_cost(next_cost)})"
        else:
            window = f"> {format_cost(winner_cost)}"
        lines.append(
            f"| {seed} | {format_policy_cost(winner_policy, winner_cost)} | "
            f"{format_cost(policy_costs['dtlm'])} | {next_cell} | {window} |"
        )

    lines.extend(
        [
            "",
            "## 第二层：改善幅度",
            "",
            "Improvement is reported as `(DTLM - GDSF) / GDSF`; negative values mean lower DTLM cost.",
            "",
            "| M | vs GDSF 中位改善 | vs GDSF 改善范围 |",
            "|---|---:|---|",
        ]
    )

    for m_ratio in [0.3, 0.5, 0.7]:
        deltas = []
        for seed in SEEDS:
            dtlm_cost = costs.get((seed, m_ratio, "dtlm"))
            gdsf_cost = costs.get((seed, m_ratio, "gdsf"))
            if dtlm_cost is None or gdsf_cost in (None, 0):
                continue
            deltas.append((dtlm_cost - gdsf_cost) / gdsf_cost * 100)
        median, value_range = median_and_range(deltas)
        if len(deltas) < len(SEEDS) and deltas:
            value_range += f" ({len(deltas)}/5 complete)"
        elif not deltas:
            value_range = "insufficient data"
        lines.append(f"| {fmt_ratio(m_ratio)} | {median} | {value_range} |")

    lines.extend(
        [
            "",
            "### Per-seed delta vs GDSF",
            "",
            "Values are `(DTLM - GDSF) / GDSF`. Negative means DTLM is lower than GDSF.",
            "",
            "| seed | M=0.3 | M=0.5 | M=0.7 |",
            "|---:|---:|---:|---:|",
        ]
    )
    for seed in SEEDS:
        row = []
        for m_ratio in [0.3, 0.5, 0.7]:
            dtlm_cost = costs.get((seed, m_ratio, "dtlm"))
            gdsf_cost = costs.get((seed, m_ratio, "gdsf"))
            if dtlm_cost is None or gdsf_cost in (None, 0):
                row.append("NA")
            else:
                row.append(format_pct((dtlm_cost - gdsf_cost) / gdsf_cost * 100))
        lines.append(f"| {seed} | {' | '.join(row)} |")

    reversals = []
    for seed in SEEDS:
        for m_ratio in M_RATIOS:
            dtlm_cost = costs.get((seed, m_ratio, "dtlm"))
            gdsf_cost = costs.get((seed, m_ratio, "gdsf"))
            if dtlm_cost is None or gdsf_cost in (None, 0):
                continue
            delta_pct = (dtlm_cost - gdsf_cost) / gdsf_cost * 100
            if delta_pct > 2.0:
                reversals.append((seed, m_ratio, dtlm_cost, gdsf_cost, delta_pct))

    max_delta_by_m = []
    for m_ratio in M_RATIOS:
        deltas = []
        for seed in SEEDS:
            dtlm_cost = costs.get((seed, m_ratio, "dtlm"))
            gdsf_cost = costs.get((seed, m_ratio, "gdsf"))
            if dtlm_cost is None or gdsf_cost in (None, 0):
                continue
            delta_pct = (dtlm_cost - gdsf_cost) / gdsf_cost * 100
            deltas.append((delta_pct, seed, dtlm_cost, gdsf_cost))
        if deltas:
            max_delta_by_m.append((m_ratio, max(deltas, key=lambda item: item[0])))

    lines.extend(
        [
            "",
            "## 第三层：结论翻转检查",
            "",
            "是否存在任何 seed 下 DTLM 的 total_cold_start_cost 显著高于 GDSF（差值 > +2%）？",
            "",
        ]
    )

    if not reversals:
        lines.append("- No reversal detected")
    else:
        lines.append("| seed | M | DTLM cost | GDSF cost | delta |")
        lines.append("|---:|---:|---:|---:|---:|")
        for seed, m_ratio, dtlm_cost, gdsf_cost, delta_pct in reversals:
            lines.append(
                f"| {seed} | {fmt_ratio(m_ratio)} | {format_cost(dtlm_cost)} | "
                f"{format_cost(gdsf_cost)} | {format_pct(delta_pct)} |"
            )

    lines.extend(
        [
            "",
            "### Largest DTLM-vs-GDSF delta by M",
            "",
            "This table shows the worst seed for each M under the reversal rule.",
            "",
            "| M | worst seed | DTLM cost | GDSF cost | delta | verdict |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for m_ratio, (delta_pct, seed, dtlm_cost, gdsf_cost) in max_delta_by_m:
        verdict = "needs attention" if delta_pct > 2.0 else "pass"
        lines.append(
            f"| {fmt_ratio(m_ratio)} | {seed} | {format_cost(dtlm_cost)} | "
            f"{format_cost(gdsf_cost)} | {format_pct(delta_pct)} | {verdict} |"
        )

    lines.extend(
        [
            "",
            "## Data Completeness",
            "",
            f"- Complete ranking cells: {complete_rank_count}/{len(SEEDS) * len(M_RATIOS)}.",
            f"- Missing result files: {len(missing)}.",
            f"- Invalid result files: {len(invalid)}.",
            f"- Ranking summary CSV: `{(OUTPUT_DIR / 'ranking_summary.csv').relative_to(ROOT)}`.",
        ]
    )

    output_path = OUTPUT_DIR / "three_tier_report.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Three-tier report saved: {output_path}")
    return output_path


def load_errors():
    if not ERROR_LOG_PATH.exists():
        return []
    try:
        return load_json(ERROR_LOG_PATH)
    except Exception:
        return []


def record_error(seed, m_ratio, policy, exc):
    error = {
        "seed": seed,
        "M": fmt_ratio(m_ratio),
        "policy": policy,
        "error": str(exc),
        "traceback": traceback.format_exc(),
    }
    errors = load_errors()
    errors.append(error)
    save_json(ERROR_LOG_PATH, errors)
    print(f"ERROR recorded for seed={seed}, policy={policy}, M={fmt_ratio(m_ratio)}: {exc}")


def parse_seed_subset(seed_text):
    if not seed_text:
        return list(NEW_SEEDS)

    selected = []
    for item in seed_text.split(","):
        item = item.strip()
        if not item:
            continue
        selected.append(int(item))

    if 42 in selected:
        print("seed=42 is reused from results/baseline/ and will not be rerun.")
        selected = [seed for seed in selected if seed != 42]

    unknown = [seed for seed in selected if seed not in NEW_SEEDS]
    if unknown:
        raise ValueError(f"--seeds must be a subset of {NEW_SEEDS}; got invalid seeds: {unknown}")
    return selected


def print_experiment_setup(seeds, m_ratios, policies, dry_run):
    run_count = len(seeds) * len(m_ratios) * len(policies)
    mode = "dry-run" if dry_run else "full/subset"
    print("Multi-seed workload sampling setup")
    print(f"- Mode: {mode}")
    print(f"- Compared policies: {', '.join(policies)}")
    print("- DTLM policy: EI-GDSF full DTLM via runner.POLICY_MAP['dtlm']")
    print(f"- DTLM parameters: hard-coded DTLM_VFINAL_KWARGS from run_paper_experiments.py")
    print(f"- Evaluation metric: metrics.total_cold_start_cost after {WARMUP_DAYS} warmup days")
    print(f"- New simulations planned: {run_count}")
    print(f"- Checkpointing: one JSON per (seed, policy, M); existing files are skipped")


def run_planned_experiments(seeds, m_ratios, policies):
    total = len(seeds) * len(m_ratios) * len(policies)
    progress = 0

    for seed in seeds:
        print(f"\nPreparing data for seed={seed}")
        data = prepare_workload_data(seed)
        validate_and_save_sample_stats(data, seed)

        for m_ratio in m_ratios:
            for policy in policies:
                progress += 1
                output_path = result_path(seed, policy, m_ratio)
                print(f"\n[{progress}/{total}] seed={seed}, policy={policy}, M={fmt_ratio(m_ratio)}")
                if existing_result_is_reusable(output_path, policy, seed):
                    print(f"已有结果，跳过: {output_path}")
                    continue
                if output_path.exists():
                    print(f"已有结果与当前 workload/策略口径不一致，重新运行: {output_path}")
                try:
                    run_single(
                        data,
                        policy,
                        m_ratio,
                        cold_start_scale=1.0,
                        policy_kwargs=policy_kwargs_for(policy),
                        output_path=str(output_path),
                        warmup_days=WARMUP_DAYS,
                    )
                except Exception as exc:
                    record_error(seed, m_ratio, policy, exc)
                    continue


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run multi-seed workload sampling experiments."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only run seed=123, M=0.3, policies=[dtlm, gdsf].",
    )
    parser.add_argument(
        "--seeds",
        help="Comma-separated new seed subset to run, e.g. --seeds 123,456.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    validate_policies()

    if args.dry_run:
        seeds = [123]
        m_ratios = [0.3]
        policies = ["dtlm", "gdsf"]
    else:
        seeds = parse_seed_subset(args.seeds)
        m_ratios = list(M_RATIOS)
        policies = list(POLICIES)

    print_experiment_setup(seeds, m_ratios, policies, args.dry_run)
    run_planned_experiments(seeds, m_ratios, policies)
    generate_ranking_summary()
    generate_three_tier_report()


if __name__ == "__main__":
    main()
