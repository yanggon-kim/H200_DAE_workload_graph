#!/usr/bin/env python3
"""Generate visualization plots for graph algorithm analysis on H200.

Creates 8+ plots:
  1. Roofline — all 3 algos x 5 datasets
  2. BW Efficiency — grouped bars by algo x dataset
  3. Stall Breakdown — stacked bars (placeholder until NCU data)
  4. Algorithm Comparison — per-dataset comparison
  5. Gap Decomposition — stacked bars: floor / LL deficit / dep chain
  6. DAE Speedup — BW-based per algorithm
  7. Graph vs SpMV — side-by-side comparison
  8. Edges vs BW — scatter with trend

Usage:
  python scripts/generate_plots.py
  python scripts/generate_plots.py --profiling-json analysis/graph_profiling_results.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
ANALYSIS_DIR = PROJECT_ROOT / "analysis"

# ── Colors ────────────────────────────────────────────────────────────────
C_PAGERANK = "#2196F3"  # blue
C_BFS = "#FF9800"       # orange
C_SSSP = "#4CAF50"      # green
C_FLOOR = "#2196F3"
C_LL = "#FF9800"
C_DEP = "#F44336"
C_DAE_BW = "#AB47BC"
C_DAE_CPI = "#EF5350"
ALGO_COLORS = {"pagerank": C_PAGERANK, "bfs": C_BFS, "sssp": C_SSSP}

# ── H200 specs ────────────────────────────────────────────────────────────
PEAK_BW = 4800  # GB/s
PEAK_FLOPS = 66.9e3  # GFLOPS
RIDGE = PEAK_FLOPS / PEAK_BW
LL_HEADROOM = 0.751  # from first-principles: 64/85.2

DATASETS_ORDER = ["web-Google", "wiki-Talk", "roadNet-CA", "soc-LiveJournal1", "com-Orkut"]
ALGOS_ORDER = ["pagerank", "bfs", "sssp"]
DS_SHORT = {"web-Google": "web-Google", "wiki-Talk": "wiki-Talk", "roadNet-CA": "roadNet-CA",
            "soc-LiveJournal1": "soc-LJ1", "com-Orkut": "com-Orkut"}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.facecolor": "white",
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def load_results(profiling_json=None):
    """Load profiling results."""
    if profiling_json is None:
        profiling_json = ANALYSIS_DIR / "graph_profiling_results.json"
    with open(profiling_json) as f:
        results = json.load(f)
    # Build lookup: (algo, dataset) -> result
    lookup = {}
    for r in results:
        lookup[(r["algo"], r["dataset"])] = r
    return results, lookup


def load_first_principles():
    """Load first-principles analysis."""
    fp_path = ANALYSIS_DIR / "graph_first_principles.json"
    if fp_path.exists():
        with open(fp_path) as f:
            return json.load(f)
    return None


# ── Plot 1: Roofline ─────────────────────────────────────────────────────
def plot_roofline(lookup):
    fig, ax = plt.subplots(figsize=(12, 7))

    # Roofline lines
    ai_range = np.logspace(-3, 3, 500)
    bw_line = ai_range * PEAK_BW  # memory-bound
    compute_line = np.full_like(ai_range, PEAK_FLOPS)
    roofline = np.minimum(bw_line, compute_line)

    ax.loglog(ai_range, roofline, "k-", lw=2.5, label="H200 Roofline")
    ax.axvline(RIDGE, color="gray", ls=":", lw=1, alpha=0.5)
    ax.text(RIDGE * 1.1, PEAK_FLOPS * 0.7, f"Ridge\n{RIDGE:.1f}", fontsize=8, color="gray")

    # LL ceiling line
    ll_bw_line = ai_range * PEAK_BW * LL_HEADROOM
    ax.loglog(ai_range, ll_bw_line, "r--", lw=1.5, alpha=0.5, label=f"LL Ceiling ({LL_HEADROOM*100:.0f}%)")

    markers = {"pagerank": "o", "bfs": "s", "sssp": "D"}

    for algo in ALGOS_ORDER:
        for ds in DATASETS_ORDER:
            key = (algo, ds)
            if key not in lookup:
                continue
            r = lookup[key]
            ai = r["arithmetic_intensity"]
            gflops = r["gflops"]
            ax.scatter(ai, gflops, c=ALGO_COLORS[algo], marker=markers[algo],
                       s=80, zorder=5, edgecolors="black", linewidths=0.5)

    # Legend entries
    for algo in ALGOS_ORDER:
        ax.scatter([], [], c=ALGO_COLORS[algo], marker=markers[algo],
                   s=80, label=algo.upper(), edgecolors="black", linewidths=0.5)

    ax.set_xlabel("Arithmetic Intensity (FLOP/byte)")
    ax.set_ylabel("Performance (GFLOPS)")
    ax.set_title("Roofline Analysis — Graph Algorithms on H200")
    ax.legend(fontsize=10, loc="upper left")
    ax.set_xlim(0.05, 100)
    ax.set_ylim(10, PEAK_FLOPS * 1.5)
    ax.grid(True, alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig(ANALYSIS_DIR / "graph_roofline_h200.png")
    plt.close(fig)
    print("  -> graph_roofline_h200.png")


# ── Plot 2: BW Efficiency Grouped Bars ──────────────────────────────────
def plot_bw_efficiency(lookup):
    fig, ax = plt.subplots(figsize=(14, 6))

    x = np.arange(len(DATASETS_ORDER))
    n_algos = len(ALGOS_ORDER)
    width = 0.25

    for i, algo in enumerate(ALGOS_ORDER):
        pcts = []
        for ds in DATASETS_ORDER:
            key = (algo, ds)
            if key in lookup:
                pcts.append(lookup[key]["pct_peak_bw"])
            else:
                pcts.append(0)

        bars = ax.bar(x + i * width - width, pcts, width,
                      color=ALGO_COLORS[algo], label=algo.upper(),
                      edgecolor="white", linewidth=0.5)

        for j, v in enumerate(pcts):
            if v > 0:
                ax.text(x[j] + i * width - width, v + 0.8, f"{v:.0f}%",
                        ha="center", fontsize=7.5, fontweight="bold")

    # Efficiency tiers
    ax.axhline(75.1, color="green", ls="--", lw=1.5, alpha=0.5, label="LL Ceiling (75.1%)")
    ax.axhline(50, color="orange", ls=":", lw=1, alpha=0.4)
    ax.axhline(25, color="red", ls=":", lw=1, alpha=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels([DS_SHORT[d] for d in DATASETS_ORDER], fontsize=10)
    ax.set_ylabel("% Peak Memory Bandwidth")
    ax.set_title("Memory Bandwidth Efficiency — Graph Algorithms on H200 (4800 GB/s peak)")
    ax.legend(fontsize=10, loc="upper left")
    ax.set_ylim(0, 85)

    fig.tight_layout()
    fig.savefig(ANALYSIS_DIR / "graph_bw_efficiency.png")
    plt.close(fig)
    print("  -> graph_bw_efficiency.png")


# ── Plot 3: Stall Breakdown (real NCU data) ─────────────────────────────
def plot_stall_breakdown(lookup):
    """Stall breakdown from real NCU warp stall data."""
    fig, ax = plt.subplots(figsize=(12, 6))

    # Load real NCU stall data
    stall_path = ANALYSIS_DIR / "ncu_stall_breakdown.json"
    if stall_path.exists():
        with open(stall_path) as f:
            stall_data = json.load(f)
    else:
        stall_data = {}

    kernel_labels = [
        ("pagerank_csrmv", "PageRank\ncsrmv_v3"),
        ("bfs_csrmv", "BFS\ncsrmv_v3"),
        ("sssp_scatter", "SSSP\nscatter_gather"),
        ("sssp_gather", "SSSP\nindex_elementwise"),
    ]

    categories = [
        ("smsp__long_scoreboard", "Long Scoreboard"),
        ("smsp__short_scoreboard", "Short Scoreboard"),
        ("smsp__wait", "Wait"),
        ("smsp__not_selected", "Not Selected"),
        ("smsp__selected", "Selected"),
    ]
    colors = ["#F44336", "#FFC107", "#FF9800", "#9E9E9E", "#4CAF50"]

    labels = []
    cat_pcts = {cat_key: [] for cat_key, _ in categories}
    other_pcts = []

    for key, label in kernel_labels:
        if key not in stall_data:
            continue
        sd = stall_data[key]
        total = sum(sd.values())
        if total == 0:
            continue
        labels.append(label)
        known = 0
        for cat_key, _ in categories:
            pct = sd.get(cat_key, 0) / total * 100
            cat_pcts[cat_key].append(pct)
            known += pct
        other_pcts.append(100 - known)

    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))

    for (cat_key, cat_name), color in zip(categories, colors):
        vals = cat_pcts[cat_key]
        ax.bar(x, vals, bottom=bottom, color=color, label=cat_name,
               edgecolor="white", linewidth=0.5, width=0.6)
        for j, v in enumerate(vals):
            if v >= 6:
                ax.text(j, bottom[j] + v/2, f"{v:.0f}%", ha="center", va="center",
                        fontsize=8, fontweight="bold",
                        color="white" if cat_key in ("smsp__long_scoreboard", "smsp__wait") else "black")
        bottom = [b + v for b, v in zip(bottom, vals)]

    # Other
    ax.bar(x, other_pcts, bottom=bottom, color="#BDBDBD", label="Other",
           edgecolor="white", linewidth=0.5, width=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("% of Total CPI")
    ax.set_title("Warp Stall Breakdown — Graph Algorithm Kernels on H200 (NCU Data)")
    ax.legend(fontsize=9, loc="upper right", bbox_to_anchor=(1.22, 1.0))
    ax.set_ylim(0, 110)

    fig.tight_layout()
    fig.savefig(ANALYSIS_DIR / "graph_stall_breakdown.png")
    plt.close(fig)
    print("  -> graph_stall_breakdown.png")


# ── Plot 4: Algorithm Comparison (per-dataset) ──────────────────────────
def plot_algo_comparison(lookup):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    metrics = [
        ("avg_ms", "Time per Iter (ms)", "Execution Time"),
        ("eff_bw_gbs", "Effective BW (GB/s)", "Memory Bandwidth"),
        ("pct_peak_bw", "% Peak BW", "BW Utilization"),
    ]

    for ax, (metric_key, ylabel, title) in zip(axes, metrics):
        x = np.arange(len(DATASETS_ORDER))
        width = 0.25

        for i, algo in enumerate(ALGOS_ORDER):
            vals = []
            for ds in DATASETS_ORDER:
                key = (algo, ds)
                if key in lookup:
                    vals.append(lookup[key][metric_key])
                else:
                    vals.append(0)
            ax.bar(x + i * width - width, vals, width,
                   color=ALGO_COLORS[algo], label=algo.upper() if ax == axes[0] else "",
                   edgecolor="white", linewidth=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels([DS_SHORT[d] for d in DATASETS_ORDER], fontsize=8, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    axes[0].legend(fontsize=10)
    fig.suptitle("Algorithm Comparison — Graph Algorithms on H200", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(ANALYSIS_DIR / "graph_algo_comparison.png")
    plt.close(fig)
    print("  -> graph_algo_comparison.png")


# ── Plot 5: Gap Decomposition ───────────────────────────────────────────
def plot_gap_decomposition(lookup):
    """Stacked horizontal bars showing floor / LL deficit / dep chain for all pairs."""
    # Group by algorithm
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

    for ax, algo in zip(axes, ALGOS_ORDER):
        labels = []
        floor_vals = []
        ll_vals = []
        dep_vals = []
        actual_vals = []

        for ds in DATASETS_ORDER:
            key = (algo, ds)
            if key not in lookup:
                continue
            r = lookup[key]
            floor_ms = r["floor_ms"]
            actual_ms = r["avg_ms"]
            ll_time = floor_ms / LL_HEADROOM
            ll_deficit = ll_time - floor_ms
            dep_other = max(actual_ms - ll_time, 0)

            labels.append(DS_SHORT[ds])
            floor_vals.append(floor_ms)
            ll_vals.append(ll_deficit)
            dep_vals.append(dep_other)
            actual_vals.append(actual_ms)

        y = np.arange(len(labels))
        h = 0.55

        ax.barh(y, floor_vals, height=h, color=C_FLOOR, label="Physical Floor")
        left1 = floor_vals
        ax.barh(y, ll_vals, height=h, left=left1, color=C_LL, label="LL Deficit")
        left2 = [f + l for f, l in zip(floor_vals, ll_vals)]
        ax.barh(y, dep_vals, height=h, left=left2, color=C_DEP, label="Dep Chain + Other", alpha=0.85)

        for i, a in enumerate(actual_vals):
            ax.text(a + max(actual_vals) * 0.02, i, f"{a:.3f} ms", va="center",
                    fontsize=8, fontweight="bold")

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Time (ms)")
        ax.set_title(algo.upper())
        ax.invert_yaxis()

    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Gap Decomposition — Graph Algorithms on H200", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(ANALYSIS_DIR / "graph_gap_decomposition.png")
    plt.close(fig)
    print("  -> graph_gap_decomposition.png")


# ── Plot 6: DAE Speedup ─────────────────────────────────────────────────
def plot_dae_speedup(lookup):
    fig, ax = plt.subplots(figsize=(14, 6))

    x = np.arange(len(DATASETS_ORDER))
    width = 0.25

    for i, algo in enumerate(ALGOS_ORDER):
        speedups = []
        for ds in DATASETS_ORDER:
            key = (algo, ds)
            if key in lookup:
                r = lookup[key]
                eff_bw = r["eff_bw_gbs"]
                dae_ceiling = LL_HEADROOM * PEAK_BW
                sp = min(dae_ceiling / eff_bw, 2.0)
                speedups.append(max(sp, 1.0))
            else:
                speedups.append(0)

        bars = ax.bar(x + i * width - width, speedups, width,
                      color=ALGO_COLORS[algo], label=f"{algo.upper()} (BW-based)",
                      edgecolor="white", linewidth=0.5)

        for j, v in enumerate(speedups):
            if v > 0:
                ax.text(x[j] + i * width - width, v + 0.02, f"{v:.2f}x",
                        ha="center", fontsize=7.5, fontweight="bold")

    ax.axhline(1.0, color="#999", ls="--", lw=0.8, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([DS_SHORT[d] for d in DATASETS_ORDER], fontsize=10)
    ax.set_ylabel("Predicted DAE Speedup")
    ax.set_title("DAE Benefit Prediction — Graph Algorithms on H200\n(BW-based: LL ceiling / measured BW)")
    ax.legend(fontsize=10)
    ax.set_ylim(0, 2.5)

    fig.tight_layout()
    fig.savefig(ANALYSIS_DIR / "graph_dae_speedup.png")
    plt.close(fig)
    print("  -> graph_dae_speedup.png")


# ── Plot 7: Graph vs SpMV ───────────────────────────────────────────────
def plot_graph_vs_spmv(lookup):
    """Side-by-side comparison of PageRank on SNAP vs SpMV on SuiteSparse."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # SpMV data from 00_SpMV study
    spmv_matrices = ["webbase-1M", "cant", "pwtk", "ldoor", "circuit5M", "cage15"]
    spmv_nnz = [3_105_536, 4_007_383, 11_634_424, 46_522_475, 59_524_291, 99_199_551]
    spmv_bw = [1296.4, 1204.6, 2157.6, 2920.3, 2501.4, 2745.4]
    spmv_pct = [bw / PEAK_BW * 100 for bw in spmv_bw]

    # PageRank data from graph study
    pr_datasets = []
    pr_edges = []
    pr_bw = []
    pr_pct = []
    for ds in DATASETS_ORDER:
        key = ("pagerank", ds)
        if key in lookup:
            r = lookup[key]
            pr_datasets.append(DS_SHORT[ds])
            pr_edges.append(r["num_edges"])
            pr_bw.append(r["eff_bw_gbs"])
            pr_pct.append(r["pct_peak_bw"])

    # Left: BW comparison
    x1 = np.arange(len(spmv_matrices))
    x2 = np.arange(len(pr_datasets))

    ax1.bar(x1, spmv_pct, color="#5C6BC0", label="SpMV (SuiteSparse)", alpha=0.8)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(spmv_matrices, fontsize=8, rotation=20, ha="right")
    ax1.set_ylabel("% Peak BW")
    ax1.set_title("SpMV on SuiteSparse")
    ax1.set_ylim(0, 85)
    ax1.axhline(75.1, color="green", ls="--", lw=1.5, alpha=0.5, label="LL Ceiling")
    ax1.legend(fontsize=9)

    if pr_datasets:
        ax2.bar(x2, pr_pct, color=C_PAGERANK, label="PageRank (SNAP)", alpha=0.8)
        ax2.set_xticks(x2)
        ax2.set_xticklabels(pr_datasets, fontsize=8, rotation=20, ha="right")
        ax2.set_ylabel("% Peak BW")
        ax2.set_title("PageRank on SNAP")
        ax2.set_ylim(0, 85)
        ax2.axhline(75.1, color="green", ls="--", lw=1.5, alpha=0.5, label="LL Ceiling")
        ax2.legend(fontsize=9)
    else:
        ax2.text(0.5, 0.5, "No PageRank data available yet", ha="center", va="center",
                 transform=ax2.transAxes, fontsize=12, color="gray")
        ax2.set_title("PageRank on SNAP")

    fig.suptitle("Cross-Study Comparison: SpMV vs Graph Algorithms on H200", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(ANALYSIS_DIR / "graph_vs_spmv.png")
    plt.close(fig)
    print("  -> graph_vs_spmv.png")


# ── Plot 8: Edges vs BW Scatter ─────────────────────────────────────────
def plot_edges_vs_bw(lookup):
    fig, ax = plt.subplots(figsize=(11, 6))

    markers = {"pagerank": "o", "bfs": "s", "sssp": "D"}

    for algo in ALGOS_ORDER:
        edges_list = []
        bw_list = []
        for ds in DATASETS_ORDER:
            key = (algo, ds)
            if key in lookup:
                r = lookup[key]
                edges_list.append(r["num_edges"])
                bw_list.append(r["eff_bw_gbs"])

        if edges_list:
            ax.scatter(edges_list, bw_list, c=ALGO_COLORS[algo], marker=markers[algo],
                       s=100, label=algo.upper(), edgecolors="black", linewidths=0.5, zorder=5)

            # Trend line
            log_edges = np.log10(edges_list)
            coeffs = np.polyfit(log_edges, bw_list, 1)
            trend_x = np.linspace(min(log_edges), max(log_edges), 50)
            trend_y = np.polyval(coeffs, trend_x)
            ax.plot(10**trend_x, trend_y, color=ALGO_COLORS[algo], ls="--", lw=1, alpha=0.5)

    ax.set_xscale("log")
    ax.axhline(PEAK_BW, color="red", ls="--", lw=1.5, alpha=0.3, label=f"Peak BW ({PEAK_BW} GB/s)")
    ax.axhline(PEAK_BW * LL_HEADROOM, color="green", ls="--", lw=1.5, alpha=0.3,
               label=f"LL Ceiling ({PEAK_BW * LL_HEADROOM:.0f} GB/s)")

    ax.set_xlabel("Number of Edges")
    ax.set_ylabel("Effective Bandwidth (GB/s)")
    ax.set_title("Edge Count vs Effective BW — Graph Algorithms on H200")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(ANALYSIS_DIR / "graph_edges_vs_bw.png")
    plt.close(fig)
    print("  -> graph_edges_vs_bw.png")


# ── Main ─────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Generate graph analysis plots")
    parser.add_argument("--profiling-json", default=None,
                        help="Path to graph_profiling_results.json")
    args = parser.parse_args()

    print("Generating graph analysis plots...")

    try:
        results, lookup = load_results(args.profiling_json)
    except FileNotFoundError:
        print("WARNING: No profiling results found. Generating placeholder plots only.")
        lookup = {}
        results = []

    plot_roofline(lookup)
    plot_bw_efficiency(lookup)
    plot_stall_breakdown(lookup)
    plot_algo_comparison(lookup)
    plot_gap_decomposition(lookup)
    plot_dae_speedup(lookup)
    plot_graph_vs_spmv(lookup)
    plot_edges_vs_bw(lookup)

    print("\nDone. All plots saved to analysis/")


if __name__ == "__main__":
    main()
