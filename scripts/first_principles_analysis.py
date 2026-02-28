#!/usr/bin/env python3
"""First-principles analysis for graph algorithm profiling on H200.

Computes physical floors, Little's Law analysis, gap decomposition, and
DAE speedup predictions for all (algo, dataset) pairs.

Usage:
  python scripts/first_principles_analysis.py
  python scripts/first_principles_analysis.py --profiling-json analysis/graph_profiling_results.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "analysis"

# ============================================================================
# H200 Specs
# ============================================================================

H200 = {
    "peak_bw_gbs": 4800,
    "peak_fp32_tflops": 66.9,
    "sm_count": 132,
    "sm_clock_mhz": 1980,
    "warps_per_sm_max": 64,
    "max_threads_per_sm": 2048,
    "hbm_latency_ns": 300,
    "cache_line_bytes": 128,
    "l2_cache_mb": 50,
    "warp_schedulers_per_sm": 4,
}

# Ridge point: peak_FLOPS / peak_BW
RIDGE_POINT = (H200["peak_fp32_tflops"] * 1e12) / (H200["peak_bw_gbs"] * 1e9)


# ============================================================================
# Little's Law Analysis
# ============================================================================

def littles_law_analysis(peak_bw_gbs, latency_ns, cache_line_bytes, sm_count, warps_per_sm_max):
    """Compute Little's Law bandwidth ceiling.

    Required outstanding bytes = peak_BW * latency
    Required warps/SM = outstanding_bytes / cache_line / sm_count
    Headroom = min(warps_available / warps_required, 1.0)
    """
    outstanding_bytes = peak_bw_gbs * 1e9 * latency_ns * 1e-9
    warps_total = outstanding_bytes / cache_line_bytes
    warps_per_sm = warps_total / sm_count
    headroom = min(warps_per_sm_max / warps_per_sm, 1.0)

    return {
        "outstanding_bytes_total": outstanding_bytes,
        "warps_required_total": warps_total,
        "warps_per_sm_required": warps_per_sm,
        "headroom_ratio": headroom,
        "max_bw_pct": headroom * 100,
        "note": (f"max_warps({warps_per_sm_max}) / warps_required({warps_per_sm:.1f}) "
                 f"= {headroom*100:.1f}% peak BW ceiling"),
    }


def dep_chain_analysis(warps_per_sm_required, warps_per_sm_max, dep_factor=2.0):
    """Dependent load chain further reduces effective MLP.

    With a dependent chain (e.g., A[i] -> x[A[i]]), the effective outstanding
    requests are halved because the second load must wait for the first.
    """
    effective_warps_needed = warps_per_sm_required * dep_factor
    headroom = min(warps_per_sm_max / effective_warps_needed, 1.0)
    return {
        "effective_warps_per_sm_required": effective_warps_needed,
        "headroom_with_dep_chain": headroom,
        "max_bw_pct_with_dep": headroom * 100,
    }


# ============================================================================
# Byte Count Functions
# ============================================================================

def pagerank_bytes(num_nodes, num_edges):
    """Same as profile_graph.py — SpMV + vector ops."""
    spmv_bytes = (
        num_edges * 4 +
        num_edges * 8 +
        (num_nodes + 1) * 8 +
        num_nodes * 4 +
        num_nodes * 8
    )
    vec_ops = num_nodes * 4 + num_nodes * 4
    return spmv_bytes + vec_ops


def bfs_bytes(num_nodes, num_edges):
    """SpMV + threshold + mask."""
    spmv_bytes = (
        num_edges * 4 +
        num_edges * 8 +
        (num_nodes + 1) * 8 +
        num_nodes * 4 +
        num_nodes * 8
    )
    mask_bytes = num_nodes * 4 * 4
    return spmv_bytes + mask_bytes


def sssp_bytes(num_edges):
    """Gather + add + scatter_reduce."""
    return num_edges * 8 + num_edges * 4 + num_edges * 8


BYTES_FN = {
    "pagerank": lambda n, e: pagerank_bytes(n, e),
    "bfs": lambda n, e: bfs_bytes(n, e),
    "sssp": lambda n, e: sssp_bytes(e),  # SSSP bytes depend only on edges
}

FLOPS_FN = {
    "pagerank": lambda n, e: 2 * e + 2 * n,
    "bfs": lambda n, e: 2 * e + 3 * n,
    "sssp": lambda n, e: 2 * e,
}


# ============================================================================
# Gap Decomposition
# ============================================================================

def decompose_gap(actual_ms, floor_ms, ll_headroom):
    """Decompose the gap between actual and floor into components.

    Components:
    1. Physical floor (irreducible)
    2. Little's Law deficit (even with perfect code, limited by warp count)
    3. Dependent chain + other (remaining gap)
    """
    ll_time = floor_ms / ll_headroom  # time with LL ceiling
    ll_deficit = ll_time - floor_ms
    dep_other = max(actual_ms - ll_time, 0)

    return {
        "floor_ms": floor_ms,
        "ll_time_ms": ll_time,
        "ll_deficit_ms": ll_deficit,
        "dep_other_ms": dep_other,
        "actual_ms": actual_ms,
        "gap_ratio": actual_ms / floor_ms if floor_ms > 0 else 0,
    }


# ============================================================================
# DAE Speedup Prediction
# ============================================================================

def dae_speedup_bw_based(eff_bw_gbs, ll_headroom, peak_bw_gbs):
    """BW-based DAE speedup: assumes DAE eliminates latency bottleneck up to LL ceiling."""
    dae_ceiling_bw = ll_headroom * peak_bw_gbs
    speedup = min(dae_ceiling_bw / eff_bw_gbs, 2.0)
    return max(speedup, 1.0)


def dae_speedup_cpi_based(cpi, ls_stall):
    """CPI-based DAE speedup: assumes DAE eliminates Long Scoreboard stalls."""
    if cpi is None or ls_stall is None:
        return None
    new_cpi = cpi - ls_stall
    if new_cpi <= 0:
        return None
    return cpi / new_cpi


# ============================================================================
# Main Analysis
# ============================================================================

def run_analysis(profiling_json=None):
    """Run full first-principles analysis."""

    # Load profiling results if available
    profiling_results = []
    if profiling_json:
        json_path = Path(profiling_json)
        if json_path.exists():
            with open(json_path) as f:
                profiling_results = json.load(f)

    # Build lookup: (algo, dataset) -> result
    result_lookup = {}
    for r in profiling_results:
        key = (r["algo"], r["dataset"])
        result_lookup[key] = r

    # Little's Law analysis
    ll = littles_law_analysis(
        H200["peak_bw_gbs"], H200["hbm_latency_ns"],
        H200["cache_line_bytes"], H200["sm_count"], H200["warps_per_sm_max"]
    )
    dep = dep_chain_analysis(ll["warps_per_sm_required"], H200["warps_per_sm_max"])

    # Sensitivity analysis at different latencies
    sensitivity = {}
    for lat_ns in [200, 300, 400]:
        s = littles_law_analysis(
            H200["peak_bw_gbs"], lat_ns,
            H200["cache_line_bytes"], H200["sm_count"], H200["warps_per_sm_max"]
        )
        sensitivity[f"dram_latency_{lat_ns}ns"] = s

    # Per-(algo, dataset) analysis
    # Fallback edge/node counts from SNAP metadata (used only when profiling
    # JSON is unavailable).  The profiling JSON uses the actual CSR which
    # bidirectionalises undirected graphs and removes self-loops, so its
    # edge counts are authoritative.
    datasets_info_fallback = {
        "web-Google":       {"nodes": 875713,  "edges": 5105039},
        "wiki-Talk":        {"nodes": 2394385, "edges": 5021410},
        "roadNet-CA":       {"nodes": 1965206, "edges": 5533214},
        "soc-LiveJournal1": {"nodes": 4847571, "edges": 68993773},
        "com-Orkut":        {"nodes": 3072441, "edges": 117185083},
    }

    # Build authoritative edge/node counts per dataset from profiling data.
    # Use the first profiling entry we find for each dataset.
    datasets_info = {}
    for ds_name, fallback in datasets_info_fallback.items():
        # Check if any profiling entry exists for this dataset
        found = False
        for algo_check in ["pagerank", "bfs", "sssp"]:
            key = (algo_check, ds_name)
            if key in result_lookup:
                datasets_info[ds_name] = {
                    "nodes": result_lookup[key]["num_nodes"],
                    "edges": result_lookup[key]["num_edges"],
                }
                found = True
                break
        if not found:
            datasets_info[ds_name] = fallback

    algo_analyses = {}
    for algo in ["pagerank", "bfs", "sssp"]:
        algo_analyses[algo] = {}
        for ds_name, ds_info in datasets_info.items():
            N = ds_info["nodes"]
            E = ds_info["edges"]

            bytes_moved = BYTES_FN[algo](N, E)
            flops = FLOPS_FN[algo](N, E)
            ai = flops / bytes_moved
            floor_ms = bytes_moved / (H200["peak_bw_gbs"] * 1e9) * 1000

            # Use profiling data if available
            key = (algo, ds_name)
            actual_ms = result_lookup[key]["avg_ms"] if key in result_lookup else None
            eff_bw = result_lookup[key]["eff_bw_gbs"] if key in result_lookup else None

            gap_decomp = None
            dae_bw = None
            if actual_ms is not None:
                gap_decomp = decompose_gap(actual_ms, floor_ms, ll["headroom_ratio"])
                dae_bw = dae_speedup_bw_based(eff_bw, ll["headroom_ratio"],
                                               H200["peak_bw_gbs"])

            entry = {
                "num_nodes": N,
                "num_edges": E,
                "bytes_moved": bytes_moved,
                "flops": flops,
                "arithmetic_intensity": ai,
                "floor_ms": floor_ms,
            }

            if actual_ms is not None:
                entry["actual_ms"] = actual_ms
                entry["eff_bw_gbs"] = eff_bw
                entry["pct_peak_bw"] = eff_bw / H200["peak_bw_gbs"] * 100
                entry["gap_ratio"] = actual_ms / floor_ms
                entry["gap_decomposition"] = gap_decomp
                entry["dae_speedup_bw"] = dae_bw

            algo_analyses[algo][ds_name] = entry

    # Compile output
    output = {
        "h200_specs": H200,
        "ridge_point": RIDGE_POINT,
        "little_law": ll,
        "dep_chain": dep,
        "sensitivity_analysis": sensitivity,
        "algo_analysis": algo_analyses,
    }

    return output


def main():
    parser = argparse.ArgumentParser(description="First-principles analysis for graph algorithms")
    parser.add_argument("--profiling-json", default=None,
                        help="Path to graph_profiling_results.json (optional)")
    args = parser.parse_args()

    json_path = args.profiling_json
    if json_path is None:
        default_path = OUTPUT_DIR / "graph_profiling_results.json"
        if default_path.exists():
            json_path = str(default_path)

    output = run_analysis(json_path)

    out_path = OUTPUT_DIR / "graph_first_principles.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"First-principles analysis saved to: {out_path}")

    # Print summary
    print(f"\n{'=' * 100}")
    print("First-Principles Summary")
    print(f"{'=' * 100}")
    print(f"  Ridge point: {output['ridge_point']:.2f} FLOP/byte")
    ll = output["little_law"]
    print(f"  Little's Law: {ll['warps_per_sm_required']:.1f} warps/SM needed, "
          f"{H200['warps_per_sm_max']} available -> {ll['max_bw_pct']:.1f}% ceiling")

    for algo in ["pagerank", "bfs", "sssp"]:
        print(f"\n  {algo.upper()}:")
        for ds_name, entry in output["algo_analysis"][algo].items():
            floor = entry["floor_ms"]
            actual = entry.get("actual_ms", None)
            if actual:
                print(f"    {ds_name:<20} floor={floor:.4f} ms, actual={actual:.4f} ms, "
                      f"gap={entry['gap_ratio']:.2f}x, BW={entry['eff_bw_gbs']:.0f} GB/s "
                      f"({entry['pct_peak_bw']:.1f}%), DAE={entry.get('dae_speedup_bw', 'N/A'):.2f}x")
            else:
                print(f"    {ds_name:<20} floor={floor:.4f} ms (no profiling data)")


if __name__ == "__main__":
    main()
