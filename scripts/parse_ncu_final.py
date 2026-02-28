#!/usr/bin/env python3
"""Parse NCU standard CSV exports into structured JSON for report."""

import csv
import json
from collections import defaultdict, Counter
from pathlib import Path

ANALYSIS_DIR = Path(__file__).parent.parent / "analysis"


def read_csv_safe(csv_path):
    """Read NCU CSV, skipping any non-CSV header lines."""
    lines = []
    started = False
    with open(csv_path) as f:
        for line in f:
            if line.startswith('"ID"'):
                started = True
            if started:
                lines.append(line)
    return lines


def extract_kernel_metrics(csv_path, kernel_substr):
    """Parse NCU CSV, extract and average metrics for matching kernels."""
    lines = read_csv_safe(csv_path)
    if not lines:
        return {}, 0

    reader = csv.reader(lines)
    header = next(reader)
    ki = header.index("Kernel Name")
    mi = header.index("Metric Name")
    vi = header.index("Metric Value")

    kernel_data = defaultdict(dict)
    for row in reader:
        if len(row) <= vi:
            continue
        if kernel_substr in row[ki]:
            kernel_data[row[0]][row[mi]] = row[vi]

    if not kernel_data:
        return {}, 0

    # Average numeric metrics across instances
    all_numeric = defaultdict(list)
    all_str = {}
    for inst in kernel_data.values():
        for k, v in inst.items():
            try:
                all_numeric[k].append(float(v.replace(",", "")))
            except ValueError:
                all_str[k] = v

    averaged = {}
    for k, vals in all_numeric.items():
        if vals:
            averaged[k] = sum(vals) / len(vals)
    averaged.update(all_str)
    return averaged, len(kernel_data)


def list_kernels(csv_path):
    """List unique kernel names in a CSV."""
    lines = read_csv_safe(csv_path)
    if not lines:
        return Counter()
    reader = csv.reader(lines)
    header = next(reader)
    ki = header.index("Kernel Name")
    kernels = Counter()
    for row in reader:
        if len(row) > ki:
            kernels[row[ki][:100]] += 1
    return kernels


def print_summary(label, m, n):
    print(f"\n{'='*70}")
    print(f"{label} ({n} instances)")
    print(f"{'='*70}")

    for k in [
        "Block Size", "Grid Size", "Achieved Occupancy", "Theoretical Occupancy",
        "DRAM Throughput", "Compute (SM) Throughput", "Executed Ipc Active",
        "Executed Ipc Elapsed", "L2 Hit Rate", "L1/TEX Hit Rate", "Duration",
        "Eligible Warps Per Scheduler", "No Eligible", "Active Warps Per Scheduler",
    ]:
        v = m.get(k, "N/A")
        if isinstance(v, float):
            print(f"  {k}: {v:.2f}")
        else:
            print(f"  {k}: {v}")

    # Stalls
    stalls = {k: v for k, v in m.items() if "Stall" in k and isinstance(v, (int, float))}
    if stalls:
        total = sum(stalls.values())
        print(f"  --- Stall breakdown (sum={total:.2f}) ---")
        for k, v in sorted(stalls.items(), key=lambda x: -x[1])[:8]:
            pct = v / total * 100 if total > 0 else 0
            print(f"    {k}: {v:.2f} ({pct:.1f}%)")
    return stalls


def main():
    results = {}

    # PageRank
    pr_csv = ANALYSIS_DIR / "graph_ncu_pagerank_soc-LiveJournal1.csv"
    pr_m, n_pr = extract_kernel_metrics(pr_csv, "csrmv")
    if n_pr > 0:
        print_summary("PageRank csrmv_v3_kernel", pr_m, n_pr)
        results["pagerank_csrmv"] = pr_m

    # BFS — check what kernels exist
    bfs_csv = ANALYSIS_DIR / "graph_ncu_bfs_soc-LiveJournal1_v2.csv"
    if bfs_csv.exists():
        bfs_m, n_bfs = extract_kernel_metrics(bfs_csv, "csrmv")
        if n_bfs > 0:
            print_summary("BFS csrmv_v3_kernel", bfs_m, n_bfs)
            results["bfs_csrmv"] = bfs_m
        else:
            print("\nBFS: no csrmv kernel found. Available kernels:")
            for k, c in list_kernels(bfs_csv).most_common(5):
                print(f"  {c:5d}  {k}")
            # Try csr_partition as available
            bfs_m, n_bfs = extract_kernel_metrics(bfs_csv, "csr_partition")
            if n_bfs > 0:
                print_summary("BFS csr_partition_kernel", bfs_m, n_bfs)
                results["bfs_csr_partition"] = bfs_m

    # Fallback: use original BFS CSV
    bfs_csv_orig = ANALYSIS_DIR / "graph_ncu_bfs_soc-LiveJournal1.csv"
    if "bfs_csrmv" not in results and bfs_csv_orig.exists():
        bfs_m, n_bfs = extract_kernel_metrics(bfs_csv_orig, "csrmv")
        if n_bfs > 0:
            print_summary("BFS csrmv_v3_kernel (orig)", bfs_m, n_bfs)
            results["bfs_csrmv"] = bfs_m
        else:
            print("\nBFS orig: Available kernels:")
            for k, c in list_kernels(bfs_csv_orig).most_common(5):
                print(f"  {c:5d}  {k}")

    # SSSP scatter
    sssp_csv = ANALYSIS_DIR / "graph_ncu_sssp_roadNet-CA.csv"
    if sssp_csv.exists():
        sssp_m, n_sssp = extract_kernel_metrics(sssp_csv, "scatter_gather")
        if n_sssp > 0:
            print_summary("SSSP scatter_gather_kernel", sssp_m, n_sssp)
            results["sssp_scatter"] = sssp_m

        # SSSP gather
        sssp_g, n_g = extract_kernel_metrics(sssp_csv, "index_elementwise")
        if n_g > 0:
            print_summary("SSSP index_elementwise (gather)", sssp_g, n_g)
            results["sssp_gather"] = sssp_g

    # Save
    safe = {}
    for label, m in results.items():
        safe[label] = {k: v for k, v in m.items() if isinstance(v, (int, float, str))}

    out_path = ANALYSIS_DIR / "ncu_graph_results.json"
    with open(out_path, "w") as f:
        json.dump(safe, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
