#!/usr/bin/env python3
"""Parse NCU CSV exports to extract key metrics for graph algorithm analysis.

Extracts: occupancy, CPI, warp stall breakdown, DRAM throughput, L2 hit rate.
Saves structured JSON for report generation.

Usage:
  python scripts/parse_ncu_results.py
"""

import csv
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
PROFILE_DIR = PROJECT_ROOT / "profiles"
ANALYSIS_DIR = PROJECT_ROOT / "analysis"

# NCU profiles to parse
NCU_PROFILES = {
    "pagerank_soc-LiveJournal1": "graph_ncu_pagerank_soc-LiveJournal1",
    "bfs_soc-LiveJournal1": "graph_ncu_bfs_soc-LiveJournal1",
    "sssp_roadNet-CA": "graph_ncu_sssp_roadNet-CA",
}

# Key metrics to extract (metric name -> friendly name)
KEY_METRICS = {
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "SM_Throughput_pct",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "DRAM_Throughput_pct",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed": "Memory_Throughput_pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "Achieved_Occupancy_pct",
    "launch__occupancy_limit_warps": "Theoretical_Occupancy_warps",
    "sm__warps_active.avg.per_cycle_active": "Active_Warps_Per_Cycle",
    "smsp__cycles_active.avg.per_cycle_elapsed": "SM_Active_Ratio",
    "sm__inst_executed.avg.per_cycle_active": "IPC_Active",
    "sm__inst_executed.avg.per_cycle_elapsed": "IPC_Elapsed",
    "l1tex__t_sector_hit_rate.pct": "L1_Hit_Rate_pct",
    "lts__t_sector_hit_rate.pct": "L2_Hit_Rate_pct",
    # Warp stall metrics (per issue_active)
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio": "Stall_Long_Scoreboard",
    "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio": "Stall_Wait",
    "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio": "Stall_Short_Scoreboard",
    "smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio": "Stall_Not_Selected",
    "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio": "Stall_Math_Pipe",
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio": "Stall_Barrier",
    "smsp__average_warps_issue_stalled_membar_per_issue_active.ratio": "Stall_Membar",
    "smsp__average_warps_issue_stalled_drain_per_issue_active.ratio": "Stall_Drain",
    "smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio": "Stall_Dispatch",
    "smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio": "Stall_Branch",
    "smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio": "Stall_Sleeping",
    "smsp__average_warps_issue_stalled_selected_per_issue_active.ratio": "Stall_Selected",
    "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio": "Stall_LG_Throttle",
    "smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio": "Stall_Tex_Throttle",
    "smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio": "Stall_MIO_Throttle",
}


def export_ncu_csv(ncu_rep_name):
    """Export .ncu-rep to CSV via ncu --import."""
    rep_path = PROFILE_DIR / f"{ncu_rep_name}.ncu-rep"
    csv_path = ANALYSIS_DIR / f"{ncu_rep_name}.csv"

    if not rep_path.exists():
        print(f"  WARNING: {rep_path} not found, skipping")
        return None

    result = subprocess.run(
        ["ncu", "--import", str(rep_path), "--csv"],
        capture_output=True, text=True, timeout=120
    )
    csv_text = result.stdout
    with open(csv_path, "w") as f:
        f.write(csv_text)
    print(f"  Exported {csv_path}")
    return csv_text


def parse_csv(csv_text):
    """Parse NCU CSV into per-kernel metric dictionaries."""
    reader = csv.DictReader(csv_text.strip().split("\n"))
    # Group by (kernel_name, kernel_id)
    kernels = defaultdict(dict)
    for row in reader:
        kernel = row.get("Kernel Name", "unknown")
        metric = row.get("Metric Name", "")
        value = row.get("Metric Value", "")
        kid = row.get("ID", "0")
        key = f"{kernel}___{kid}"

        if metric in KEY_METRICS:
            friendly = KEY_METRICS[metric]
            try:
                kernels[key][friendly] = float(value.replace(",", ""))
            except (ValueError, TypeError):
                kernels[key][friendly] = value

        # Also grab block/grid size
        if "Block Size" in row:
            kernels[key]["Block_Size"] = row["Block Size"]
        if "Grid Size" in row:
            kernels[key]["Grid_Size"] = row["Grid Size"]

    return dict(kernels)


def compute_cpi_and_stall_pct(metrics):
    """Compute CPI and stall percentages from per-issue-active ratios."""
    stall_keys = [k for k in metrics if k.startswith("Stall_")]
    total_cpi = sum(metrics.get(k, 0) for k in stall_keys)
    if total_cpi > 0:
        metrics["Total_CPI"] = total_cpi
        for k in stall_keys:
            v = metrics.get(k, 0)
            metrics[f"{k}_pct"] = (v / total_cpi) * 100 if total_cpi > 0 else 0
    return metrics


def summarize_kernel(kernels_dict, kernel_substring):
    """Average metrics across all instances of a kernel matching substring."""
    matching = {k: v for k, v in kernels_dict.items() if kernel_substring in k}
    if not matching:
        return None

    # Average all numeric metrics
    all_metrics = defaultdict(list)
    for metrics in matching.values():
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                all_metrics[k].append(v)

    averaged = {}
    for k, vals in all_metrics.items():
        averaged[k] = sum(vals) / len(vals)

    # Get block/grid from first instance
    first = list(matching.values())[0]
    for k in ["Block_Size", "Grid_Size"]:
        if k in first:
            averaged[k] = first[k]

    averaged["num_instances"] = len(matching)
    return compute_cpi_and_stall_pct(averaged)


def main():
    print("Parsing NCU results...")
    all_results = {}

    for label, ncu_rep_name in NCU_PROFILES.items():
        print(f"\n  Processing: {label}")
        csv_text = export_ncu_csv(ncu_rep_name)
        if csv_text is None:
            continue

        kernels = parse_csv(csv_text)
        print(f"    Found {len(kernels)} kernel instances")

        # Identify dominant kernel for each algo
        if "pagerank" in label or "bfs" in label:
            summary = summarize_kernel(kernels, "csrmv_v3_kernel")
            kernel_name = "csrmv_v3_kernel"
        elif "sssp" in label:
            summary = summarize_kernel(kernels, "scatter_gather")
            if summary is None:
                summary = summarize_kernel(kernels, "scatter")
            kernel_name = "scatter_gather_kernel"
        else:
            summary = None
            kernel_name = "unknown"

        if summary:
            all_results[label] = {
                "dominant_kernel": kernel_name,
                "metrics": summary,
            }

            # Print key metrics
            m = summary

            def fmt(val, spec=".1f"):
                try:
                    return f"{float(val):{spec}}"
                except (ValueError, TypeError):
                    return str(val)

            print(f"    Kernel: {kernel_name} ({m.get('num_instances', 0)} instances)")
            print(f"    SM Throughput: {fmt(m.get('SM_Throughput_pct', 'N/A'))}%")
            print(f"    DRAM Throughput: {fmt(m.get('DRAM_Throughput_pct', 'N/A'))}%")
            print(f"    Achieved Occupancy: {fmt(m.get('Achieved_Occupancy_pct', 'N/A'))}%")
            print(f"    IPC Active: {fmt(m.get('IPC_Active', 'N/A'), '.2f')}")
            total_cpi = m.get("Total_CPI", None)
            if total_cpi:
                print(f"    Total CPI: {fmt(total_cpi)}")
                ls = m.get("Stall_Long_Scoreboard", 0)
                print(f"    Long Scoreboard: {fmt(ls, '.2f')} ({fmt(m.get('Stall_Long_Scoreboard_pct', 0))}%)")
                print(f"    Wait: {fmt(m.get('Stall_Wait', 0), '.2f')} ({fmt(m.get('Stall_Wait_pct', 0))}%)")
                print(f"    Short Scoreboard: {fmt(m.get('Stall_Short_Scoreboard', 0), '.2f')} ({fmt(m.get('Stall_Short_Scoreboard_pct', 0))}%)")
                print(f"    Not Selected: {fmt(m.get('Stall_Not_Selected', 0), '.2f')} ({fmt(m.get('Stall_Not_Selected_pct', 0))}%)")
                print(f"    Selected: {fmt(m.get('Stall_Selected', 0), '.2f')} ({fmt(m.get('Stall_Selected_pct', 0))}%)")

        # Also parse secondary kernels for SSSP/BFS
        if "sssp" in label:
            idx_summary = summarize_kernel(kernels, "index_elementwise")
            if idx_summary:
                all_results[f"{label}_gather"] = {
                    "dominant_kernel": "index_elementwise_kernel",
                    "metrics": idx_summary,
                }
        if "bfs" in label:
            elem_summary = summarize_kernel(kernels, "vectorized_elementwise")
            if elem_summary:
                all_results[f"{label}_elementwise"] = {
                    "dominant_kernel": "vectorized_elementwise_kernel",
                    "metrics": elem_summary,
                }

    # Save
    out_path = ANALYSIS_DIR / "ncu_graph_results.json"
    # Convert for JSON serialization
    serializable = {}
    for k, v in all_results.items():
        serializable[k] = {
            "dominant_kernel": v["dominant_kernel"],
            "metrics": {mk: float(mv) if isinstance(mv, (int, float)) else mv
                        for mk, mv in v["metrics"].items()},
        }

    with open(out_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nNCU results saved to: {out_path}")


if __name__ == "__main__":
    main()
