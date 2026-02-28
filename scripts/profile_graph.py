#!/usr/bin/env python3
"""
Graph Algorithm Profiling on NVIDIA H200 using SNAP Datasets.

Profiles BFS, PageRank, and SSSP via PyTorch sparse ops (cuSPARSE backend)
across 5 SNAP graph datasets, with CUDA event timing, NVTX markers,
and comprehensive bandwidth/throughput analysis.

Usage:
  python scripts/profile_graph.py --mode sweep
  python scripts/profile_graph.py --mode single --algo pagerank --dataset web-Google
  python scripts/profile_graph.py --mode nsys-prep --algo pagerank --dataset com-Orkut
  python scripts/profile_graph.py --mode ncu-prep --algo sssp --dataset roadNet-CA
  python scripts/profile_graph.py --mode validate  # correctness check vs NetworkX
"""

import argparse
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.sparse
import torch

# ============================================================================
# Configuration
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "analysis"
TRACE_DIR = PROJECT_ROOT / "traces"
PROFILE_DIR = PROJECT_ROOT / "profiles"
SNAP_DIR = PROJECT_ROOT / "models" / "snap"

for d in [OUTPUT_DIR, TRACE_DIR, PROFILE_DIR, SNAP_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Add scripts dir to path for dataset loader
sys.path.insert(0, str(Path(__file__).parent))
from download_snap import load_dataset, DATASETS

DATASET_NAMES = list(DATASETS.keys())
ALGO_NAMES = ["pagerank", "bfs", "sssp"]

NUM_WARMUP = 5
NUM_MEASURED = 20

# H200 specs
PEAK_BW_GBS = 4800
PEAK_FP32_TFLOPS = 66.9
SM_COUNT = 132
WARPS_PER_SM = 64
DRAM_LATENCY_NS = 300
CACHE_LINE_BYTES = 128


# ============================================================================
# Utilities
# ============================================================================

class CUDATimer:
    """GPU-synchronized timer using CUDA events."""
    def __init__(self):
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event = torch.cuda.Event(enable_timing=True)

    def start(self):
        self.start_event.record()

    def stop(self):
        self.end_event.record()
        torch.cuda.synchronize()
        return self.start_event.elapsed_time(self.end_event)


def print_system_info():
    print(f"{'=' * 80}")
    print("SYSTEM INFO")
    print(f"{'=' * 80}")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA: {torch.version.cuda}")
    props = torch.cuda.get_device_properties(0)
    print(f"  GPU: {props.name}")
    print(f"  GPU Memory: {props.total_memory / 1e9:.1f} GB")
    print(f"  SMs: {props.multi_processor_count}")
    print(f"  Compute Capability: {props.major}.{props.minor}")


def scipy_csr_to_torch(csr, device="cuda"):
    """Convert scipy CSR to torch sparse CSR tensor on GPU."""
    crow = torch.from_numpy(csr.indptr.astype(np.int64)).to(device)
    col = torch.from_numpy(csr.indices.astype(np.int64)).to(device)
    vals = torch.from_numpy(csr.data.astype(np.float32)).to(device)
    return torch.sparse_csr_tensor(crow, col, vals,
                                   size=csr.shape, dtype=torch.float32, device=device)


# ============================================================================
# Byte Count Formulas (First Principles)
# ============================================================================

def pagerank_bytes_per_iter(num_nodes, num_edges):
    """Bytes moved per PageRank iteration: x_new = alpha * M @ x + (1-alpha)/N.

    M is the column-stochastic transition matrix (same NNZ as adjacency).
    Core is SpMV: same formula as SpMV study.
    Plus: vector add (x_new = alpha*Mx + teleport) — 3 vector reads + 1 write.
    """
    # SpMV part: M @ x
    spmv_bytes = (
        num_edges * 4 +           # values (float32)
        num_edges * 8 +           # col_indices (int64)
        (num_nodes + 1) * 8 +     # crow_indices (int64)
        num_nodes * 4 +           # x vector read (float32)
        num_nodes * 8             # y vector read+write (float32, merge-based)
    )
    # Vector scaling + addition: alpha * y + teleport → x_new
    # Reads y (4B), writes x_new (4B)
    vec_ops_bytes = num_nodes * 4 + num_nodes * 4
    return spmv_bytes + vec_ops_bytes


def pagerank_flops_per_iter(num_nodes, num_edges):
    """FLOPs per PageRank iteration."""
    spmv_flops = 2 * num_edges  # FMA per nonzero
    vec_flops = 2 * num_nodes   # scale + add
    return spmv_flops + vec_flops


def bfs_bytes_per_level(num_nodes, num_edges):
    """Bytes moved per BFS level: frontier_new = (A @ frontier) > 0, masked by visited.

    SpMV on binary frontier vector + threshold + mask operations.
    """
    # SpMV: A @ frontier
    spmv_bytes = (
        num_edges * 4 +           # values (float32)
        num_edges * 8 +           # col_indices (int64)
        (num_nodes + 1) * 8 +     # crow_indices (int64)
        num_nodes * 4 +           # frontier vector read (float32)
        num_nodes * 8             # result vector read+write (float32)
    )
    # Threshold + mask: read result (4B), read visited (4B), write new_frontier (4B), write visited (4B)
    mask_bytes = num_nodes * 4 * 4
    return spmv_bytes + mask_bytes


def bfs_flops_per_level(num_nodes, num_edges):
    """FLOPs per BFS level."""
    spmv_flops = 2 * num_edges
    mask_flops = 3 * num_nodes  # threshold + AND + OR
    return spmv_flops + mask_flops


def sssp_bytes_per_iter(num_edges):
    """Bytes moved per SSSP Bellman-Ford iteration (gather + add + scatter_reduce).

    gather: read dist[src] for each edge (8B — float32 via index)
    weight read: 4B per edge
    add: compute candidate = dist[src] + weight
    scatter_reduce(min): read dist[dst] (4B) + write dist[dst] (4B) per edge
    """
    bytes_moved = (
        num_edges * 8 +   # gather dist[src] (indirect read, assume 2x for non-coalesced)
        num_edges * 4 +   # weight read
        num_edges * 8     # scatter_reduce min: read + write dist[dst]
    )
    return bytes_moved


def sssp_flops_per_iter(num_edges):
    """FLOPs per SSSP Bellman-Ford iteration."""
    return 2 * num_edges  # add + min comparison


# ============================================================================
# Algorithm Implementations
# ============================================================================

def run_pagerank_iter(M_csr_gpu, x, alpha=0.85):
    """One PageRank iteration: x_new = alpha * M @ x + (1-alpha)/N.
    Returns new x vector.
    """
    N = x.shape[0]
    Mx = torch.sparse.mm(M_csr_gpu, x)
    x_new = alpha * Mx + (1.0 - alpha) / N
    return x_new


def run_bfs_level(A_csr_gpu, frontier, visited):
    """One BFS level: propagate frontier through adjacency matrix.

    frontier: float32 vector (1.0 = in frontier, 0.0 = not)
    visited: float32 vector (1.0 = visited, 0.0 = not)
    Returns (new_frontier, updated_visited).
    """
    # SpMV: propagate
    result = torch.sparse.mm(A_csr_gpu, frontier)
    # Threshold: any neighbor in frontier -> candidate
    candidates = (result > 0.0).float()
    # Mask out already visited
    new_frontier = candidates * (1.0 - visited)
    # Update visited
    visited_new = torch.maximum(visited, new_frontier)
    return new_frontier, visited_new


def run_sssp_iter(src_indices, dst_indices, weights, dist):
    """One Bellman-Ford SSSP iteration using gather + scatter_reduce.

    src_indices, dst_indices: edge endpoints (int64, on GPU)
    weights: edge weights (float32, on GPU)
    dist: current distances (float32, on GPU)
    Returns (new_dist, changed) where changed is whether any update happened.
    """
    # Gather: candidate distances
    gathered = dist[src_indices]   # dist[src] for each edge
    candidates = gathered + weights  # candidate = dist[src] + weight

    # Scatter reduce (min): update dist[dst] = min(dist[dst], candidate)
    new_dist = dist.clone()
    new_dist.scatter_reduce_(0, dst_indices, candidates, reduce="amin", include_self=True)

    changed = not torch.equal(new_dist, dist)
    return new_dist, changed


# ============================================================================
# Profiling Functions
# ============================================================================

def profile_pagerank(dataset_name, num_warmup=NUM_WARMUP, num_measured=NUM_MEASURED,
                     use_nvtx=False, num_iters_per_run=10):
    """Profile PageRank on a dataset. Measures time for num_iters_per_run iterations."""
    adj, M_pr, _, meta = load_dataset(dataset_name)
    N = meta["num_nodes"]
    E = M_pr.nnz  # edges in transition matrix

    M_gpu = scipy_csr_to_torch(M_pr)
    x = torch.full((N, 1), 1.0 / N, device="cuda", dtype=torch.float32)

    bytes_per_iter = pagerank_bytes_per_iter(N, E)
    flops_per_iter = pagerank_flops_per_iter(N, E)
    total_bytes = bytes_per_iter * num_iters_per_run
    total_flops = flops_per_iter * num_iters_per_run
    ai = total_flops / total_bytes

    # Warmup
    x_warm = x.clone()
    for _ in range(num_warmup):
        for _ in range(num_iters_per_run):
            x_warm = run_pagerank_iter(M_gpu, x_warm)
    torch.cuda.synchronize()

    # Measured runs
    timer = CUDATimer()
    times_ms = []

    for run in range(num_measured):
        x_run = x.clone()

        if use_nvtx:
            torch.cuda.nvtx.range_push(f"pagerank_{dataset_name}")

        timer.start()
        for _ in range(num_iters_per_run):
            x_run = run_pagerank_iter(M_gpu, x_run)
        elapsed = timer.stop()

        if use_nvtx:
            torch.cuda.nvtx.range_pop()

        times_ms.append(elapsed)

    times_ms = np.array(times_ms)
    # Per-iteration timing
    per_iter_ms = times_ms / num_iters_per_run
    avg_ms = float(np.mean(per_iter_ms))
    std_ms = float(np.std(per_iter_ms))
    med_ms = float(np.median(per_iter_ms))

    eff_bw = bytes_per_iter / (avg_ms * 1e-3) / 1e9
    gflops = flops_per_iter / (avg_ms * 1e-3) / 1e9
    floor_ms = bytes_per_iter / (PEAK_BW_GBS * 1e9) * 1000

    return {
        "algo": "pagerank",
        "dataset": dataset_name,
        "num_nodes": N,
        "num_edges": E,
        "num_iters_per_run": num_iters_per_run,
        "bytes_per_iter": bytes_per_iter,
        "flops_per_iter": flops_per_iter,
        "arithmetic_intensity": ai,
        "avg_ms": avg_ms,
        "std_ms": std_ms,
        "med_ms": med_ms,
        "cov_pct": 100 * std_ms / avg_ms if avg_ms > 0 else 0,
        "eff_bw_gbs": eff_bw,
        "gflops": gflops,
        "floor_ms": floor_ms,
        "gap_ratio": avg_ms / floor_ms if floor_ms > 0 else 0,
        "pct_peak_bw": eff_bw / PEAK_BW_GBS * 100,
        "times_ms": per_iter_ms.tolist(),
    }


def profile_bfs(dataset_name, num_warmup=NUM_WARMUP, num_measured=NUM_MEASURED,
                use_nvtx=False, source_node=0):
    """Profile BFS on a dataset. Measures per-level cost, reports average across levels."""
    adj, _, _, meta = load_dataset(dataset_name)
    N = meta["num_nodes"]
    E = meta["num_edges"]

    A_gpu = scipy_csr_to_torch(adj)

    bytes_per_level = bfs_bytes_per_level(N, E)
    flops_per_level = bfs_flops_per_level(N, E)
    ai = flops_per_level / bytes_per_level

    # Warmup
    for _ in range(num_warmup):
        frontier = torch.zeros(N, 1, device="cuda", dtype=torch.float32)
        frontier[source_node] = 1.0
        visited = frontier.clone()
        for _ in range(5):  # run 5 levels
            frontier, visited = run_bfs_level(A_gpu, frontier, visited)
    torch.cuda.synchronize()

    # Measure: time each level separately, collect per-level times
    timer = CUDATimer()
    all_level_times = []

    for run in range(num_measured):
        frontier = torch.zeros(N, 1, device="cuda", dtype=torch.float32)
        frontier[source_node] = 1.0
        visited = frontier.clone()

        level_times = []
        for level in range(50):  # cap at 50 levels
            if frontier.sum().item() == 0:
                break

            if use_nvtx:
                torch.cuda.nvtx.range_push(f"bfs_{dataset_name}_level_{level}")

            timer.start()
            frontier, visited = run_bfs_level(A_gpu, frontier, visited)
            elapsed = timer.stop()

            if use_nvtx:
                torch.cuda.nvtx.range_pop()

            level_times.append(elapsed)

        all_level_times.append(level_times)

    # Compute statistics over all levels across all runs
    # Use average per-level cost (since each level has same asymptotic cost)
    flat_times = [t for run_times in all_level_times for t in run_times]
    flat_times = np.array(flat_times)
    avg_levels = np.mean([len(lt) for lt in all_level_times])

    avg_ms = float(np.mean(flat_times))
    std_ms = float(np.std(flat_times))
    med_ms = float(np.median(flat_times))

    eff_bw = bytes_per_level / (avg_ms * 1e-3) / 1e9
    gflops = flops_per_level / (avg_ms * 1e-3) / 1e9
    floor_ms = bytes_per_level / (PEAK_BW_GBS * 1e9) * 1000

    return {
        "algo": "bfs",
        "dataset": dataset_name,
        "num_nodes": N,
        "num_edges": E,
        "avg_levels": float(avg_levels),
        "source_node": source_node,
        "bytes_per_level": bytes_per_level,
        "flops_per_level": flops_per_level,
        "arithmetic_intensity": ai,
        "avg_ms": avg_ms,
        "std_ms": std_ms,
        "med_ms": med_ms,
        "cov_pct": 100 * std_ms / avg_ms if avg_ms > 0 else 0,
        "eff_bw_gbs": eff_bw,
        "gflops": gflops,
        "floor_ms": floor_ms,
        "gap_ratio": avg_ms / floor_ms if floor_ms > 0 else 0,
        "pct_peak_bw": eff_bw / PEAK_BW_GBS * 100,
        "times_ms": flat_times.tolist(),
    }


def profile_sssp(dataset_name, num_warmup=NUM_WARMUP, num_measured=NUM_MEASURED,
                 use_nvtx=False, source_node=0, max_iters=100):
    """Profile SSSP (Bellman-Ford) on a dataset. Measures per-iteration cost."""
    adj, _, sssp_weights, meta = load_dataset(dataset_name)
    N = meta["num_nodes"]
    E = meta["num_edges"]

    # Build edge list from CSR for gather/scatter
    coo = adj.tocoo()
    src_indices = torch.from_numpy(coo.row.astype(np.int64)).cuda()
    dst_indices = torch.from_numpy(coo.col.astype(np.int64)).cuda()
    weights_gpu = torch.from_numpy(sssp_weights).cuda()

    bytes_per_iter = sssp_bytes_per_iter(E)
    flops_per_iter = sssp_flops_per_iter(E)
    ai = flops_per_iter / bytes_per_iter

    # Warmup
    for _ in range(num_warmup):
        dist = torch.full((N,), float("inf"), device="cuda", dtype=torch.float32)
        dist[source_node] = 0.0
        for _ in range(3):
            dist, _ = run_sssp_iter(src_indices, dst_indices, weights_gpu, dist)
    torch.cuda.synchronize()

    # Measured: run fixed number of iterations, time each
    timer = CUDATimer()
    num_iters_per_run = min(10, max_iters)  # profile 10 iterations per run
    times_ms = []

    for run in range(num_measured):
        dist = torch.full((N,), float("inf"), device="cuda", dtype=torch.float32)
        dist[source_node] = 0.0

        if use_nvtx:
            torch.cuda.nvtx.range_push(f"sssp_{dataset_name}")

        timer.start()
        for it in range(num_iters_per_run):
            dist, _ = run_sssp_iter(src_indices, dst_indices, weights_gpu, dist)
        elapsed = timer.stop()

        if use_nvtx:
            torch.cuda.nvtx.range_pop()

        times_ms.append(elapsed)

    times_ms = np.array(times_ms)
    per_iter_ms = times_ms / num_iters_per_run
    avg_ms = float(np.mean(per_iter_ms))
    std_ms = float(np.std(per_iter_ms))
    med_ms = float(np.median(per_iter_ms))

    eff_bw = bytes_per_iter / (avg_ms * 1e-3) / 1e9
    gflops = flops_per_iter / (avg_ms * 1e-3) / 1e9
    floor_ms = bytes_per_iter / (PEAK_BW_GBS * 1e9) * 1000

    return {
        "algo": "sssp",
        "dataset": dataset_name,
        "num_nodes": N,
        "num_edges": E,
        "num_iters_per_run": num_iters_per_run,
        "bytes_per_iter": bytes_per_iter,
        "flops_per_iter": flops_per_iter,
        "arithmetic_intensity": ai,
        "avg_ms": avg_ms,
        "std_ms": std_ms,
        "med_ms": med_ms,
        "cov_pct": 100 * std_ms / avg_ms if avg_ms > 0 else 0,
        "eff_bw_gbs": eff_bw,
        "gflops": gflops,
        "floor_ms": floor_ms,
        "gap_ratio": avg_ms / floor_ms if floor_ms > 0 else 0,
        "pct_peak_bw": eff_bw / PEAK_BW_GBS * 100,
        "times_ms": per_iter_ms.tolist(),
    }


# ============================================================================
# Modes
# ============================================================================

PROFILE_FNS = {
    "pagerank": profile_pagerank,
    "bfs": profile_bfs,
    "sssp": profile_sssp,
}


def run_sweep(algos=None, datasets=None, use_nvtx=False):
    """Profile all (algo, dataset) combinations."""
    print_system_info()
    if algos is None:
        algos = ALGO_NAMES
    if datasets is None:
        datasets = DATASET_NAMES

    results = []
    for algo in algos:
        for dataset in datasets:
            print(f"\n{'=' * 60}")
            print(f"Algorithm: {algo} | Dataset: {dataset}")
            print(f"{'=' * 60}")
            try:
                result = PROFILE_FNS[algo](dataset, use_nvtx=use_nvtx)
                results.append(result)
                print(f"  Time:  {result['avg_ms']:.4f} ms (std: {result['std_ms']:.4f}, CoV: {result['cov_pct']:.1f}%)")
                print(f"  BW:    {result['eff_bw_gbs']:.1f} GB/s ({result['pct_peak_bw']:.1f}% peak)")
                print(f"  GFLOPS: {result['gflops']:.1f}")
                print(f"  AI:    {result['arithmetic_intensity']:.4f} FLOP/byte")
                print(f"  Floor: {result['floor_ms']:.4f} ms (gap: {result['gap_ratio']:.2f}x)")
            except Exception as e:
                print(f"  ERROR: {e}")
                import traceback
                traceback.print_exc()

            gc.collect()
            torch.cuda.empty_cache()

    return results


def run_nsys_prep(algo, dataset, num_iters=5):
    """Run algorithm with NVTX markers for nsys profiling."""
    print_system_info()
    print(f"\nPreparing nsys run: {algo} on {dataset} ({num_iters} iterations)...")

    if algo == "pagerank":
        _, M_pr, _, meta = load_dataset(dataset)
        M_gpu = scipy_csr_to_torch(M_pr)
        N = meta["num_nodes"]
        x = torch.full((N, 1), 1.0 / N, device="cuda", dtype=torch.float32)
        # Warmup
        for _ in range(NUM_WARMUP):
            x_w = x.clone()
            for _ in range(num_iters):
                x_w = run_pagerank_iter(M_gpu, x_w)
        torch.cuda.synchronize()
        # Profiled
        for i in range(num_iters):
            torch.cuda.nvtx.range_push(f"pagerank_iter_{i}")
            x = run_pagerank_iter(M_gpu, x)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()

    elif algo == "bfs":
        adj, _, _, meta = load_dataset(dataset)
        A_gpu = scipy_csr_to_torch(adj)
        N = meta["num_nodes"]
        # Warmup
        for _ in range(NUM_WARMUP):
            f = torch.zeros(N, 1, device="cuda", dtype=torch.float32)
            f[0] = 1.0
            v = f.clone()
            for _ in range(5):
                f, v = run_bfs_level(A_gpu, f, v)
        torch.cuda.synchronize()
        # Profiled
        frontier = torch.zeros(N, 1, device="cuda", dtype=torch.float32)
        frontier[0] = 1.0
        visited = frontier.clone()
        for i in range(num_iters):
            torch.cuda.nvtx.range_push(f"bfs_level_{i}")
            frontier, visited = run_bfs_level(A_gpu, frontier, visited)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()

    elif algo == "sssp":
        adj, _, sssp_weights, meta = load_dataset(dataset)
        N = meta["num_nodes"]
        coo = adj.tocoo()
        src_idx = torch.from_numpy(coo.row.astype(np.int64)).cuda()
        dst_idx = torch.from_numpy(coo.col.astype(np.int64)).cuda()
        wt = torch.from_numpy(sssp_weights).cuda()
        # Warmup
        for _ in range(NUM_WARMUP):
            d = torch.full((N,), float("inf"), device="cuda", dtype=torch.float32)
            d[0] = 0.0
            for _ in range(3):
                d, _ = run_sssp_iter(src_idx, dst_idx, wt, d)
        torch.cuda.synchronize()
        # Profiled
        dist = torch.full((N,), float("inf"), device="cuda", dtype=torch.float32)
        dist[0] = 0.0
        for i in range(num_iters):
            torch.cuda.nvtx.range_push(f"sssp_iter_{i}")
            dist, _ = run_sssp_iter(src_idx, dst_idx, wt, dist)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()

    print(f"Done. Run with:")
    print(f"  nsys profile -o profiles/graph_nsys_{algo}_{dataset} --trace=cuda,nvtx -f true \\")
    print(f"      python scripts/profile_graph.py --mode nsys-prep --algo {algo} --dataset {dataset}")


def run_ncu_prep(algo, dataset):
    """Run algorithm with cudaProfiler markers for ncu profiling."""
    print_system_info()
    print(f"\nPreparing ncu run: {algo} on {dataset}...")

    if algo == "pagerank":
        _, M_pr, _, meta = load_dataset(dataset)
        M_gpu = scipy_csr_to_torch(M_pr)
        N = meta["num_nodes"]
        x = torch.full((N, 1), 1.0 / N, device="cuda", dtype=torch.float32)
        for _ in range(NUM_WARMUP):
            x_w = x.clone()
            x_w = run_pagerank_iter(M_gpu, x_w)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        torch.cuda.nvtx.range_push(f"pagerank_{dataset}")
        x = run_pagerank_iter(M_gpu, x)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
        torch.cuda.cudart().cudaProfilerStop()

    elif algo == "bfs":
        adj, _, _, meta = load_dataset(dataset)
        A_gpu = scipy_csr_to_torch(adj)
        N = meta["num_nodes"]
        for _ in range(NUM_WARMUP):
            f = torch.zeros(N, 1, device="cuda", dtype=torch.float32)
            f[0] = 1.0
            v = f.clone()
            f, v = run_bfs_level(A_gpu, f, v)
        torch.cuda.synchronize()
        frontier = torch.zeros(N, 1, device="cuda", dtype=torch.float32)
        frontier[0] = 1.0
        visited = frontier.clone()
        torch.cuda.cudart().cudaProfilerStart()
        torch.cuda.nvtx.range_push(f"bfs_{dataset}")
        frontier, visited = run_bfs_level(A_gpu, frontier, visited)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
        torch.cuda.cudart().cudaProfilerStop()

    elif algo == "sssp":
        adj, _, sssp_weights, meta = load_dataset(dataset)
        N = meta["num_nodes"]
        coo = adj.tocoo()
        src_idx = torch.from_numpy(coo.row.astype(np.int64)).cuda()
        dst_idx = torch.from_numpy(coo.col.astype(np.int64)).cuda()
        wt = torch.from_numpy(sssp_weights).cuda()
        for _ in range(NUM_WARMUP):
            d = torch.full((N,), float("inf"), device="cuda", dtype=torch.float32)
            d[0] = 0.0
            d, _ = run_sssp_iter(src_idx, dst_idx, wt, d)
        torch.cuda.synchronize()
        dist = torch.full((N,), float("inf"), device="cuda", dtype=torch.float32)
        dist[0] = 0.0
        torch.cuda.cudart().cudaProfilerStart()
        torch.cuda.nvtx.range_push(f"sssp_{dataset}")
        dist, _ = run_sssp_iter(src_idx, dst_idx, wt, dist)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
        torch.cuda.cudart().cudaProfilerStop()

    print(f"Done. NCU will capture the profiled iteration.")
    print(f"  ncu --set full -k \"regex:csrmv|scatter|gather|elementwise\" -c 5 \\")
    print(f"      -o profiles/graph_ncu_{algo}_{dataset} -f \\")
    print(f"      python scripts/profile_graph.py --mode ncu-prep --algo {algo} --dataset {dataset}")


def run_validate():
    """Validate algorithm correctness against NetworkX on web-Google (smallest)."""
    import networkx as nx

    dataset = "web-Google"
    print(f"Validating against NetworkX on {dataset}...")

    adj, M_pr, sssp_weights, meta = load_dataset(dataset)
    N = meta["num_nodes"]

    # Build NetworkX graph
    coo = adj.tocoo()
    G = nx.DiGraph()
    for s, d, w in zip(coo.row, coo.col, sssp_weights):
        G.add_edge(int(s), int(d), weight=float(w))

    print(f"  NetworkX graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # --- PageRank validation ---
    print("\n  PageRank validation:")
    # GPU
    M_gpu = scipy_csr_to_torch(M_pr)
    x = torch.full((N, 1), 1.0 / N, device="cuda", dtype=torch.float32)
    for _ in range(100):
        x = run_pagerank_iter(M_gpu, x)
    gpu_pr = x.squeeze().cpu().numpy()

    # NetworkX
    nx_pr = nx.pagerank(G, alpha=0.85, max_iter=100, tol=0)
    nx_pr_arr = np.zeros(N, dtype=np.float32)
    for node, val in nx_pr.items():
        nx_pr_arr[node] = val

    # Compare top-10 nodes
    gpu_top10 = np.argsort(gpu_pr)[-10:][::-1]
    nx_top10 = np.argsort(nx_pr_arr)[-10:][::-1]

    overlap = len(set(gpu_top10) & set(nx_top10))
    rank_corr = np.corrcoef(gpu_pr, nx_pr_arr)[0, 1]
    print(f"    Top-10 overlap: {overlap}/10")
    print(f"    Rank correlation: {rank_corr:.6f}")
    print(f"    PASS" if overlap >= 8 and rank_corr > 0.99 else f"    FAIL")

    del M_gpu, x
    gc.collect()
    torch.cuda.empty_cache()

    # --- BFS validation ---
    print("\n  BFS validation:")
    A_gpu = scipy_csr_to_torch(adj)
    source = 0
    frontier = torch.zeros(N, 1, device="cuda", dtype=torch.float32)
    frontier[source] = 1.0
    visited = frontier.clone()
    gpu_levels = torch.full((N,), -1, device="cuda", dtype=torch.int32)
    gpu_levels[source] = 0
    level = 0
    while frontier.sum().item() > 0:
        level += 1
        frontier, visited = run_bfs_level(A_gpu, frontier, visited)
        # Mark level for nodes in new frontier
        mask = frontier.squeeze() > 0
        gpu_levels[mask] = level
    gpu_bfs = gpu_levels.cpu().numpy()

    # NetworkX BFS
    nx_bfs = dict(nx.single_source_shortest_path_length(G, source))

    # Compare: for nodes reachable in both, check level match
    match = 0
    total = 0
    for node, nx_level in nx_bfs.items():
        if gpu_bfs[node] >= 0:
            total += 1
            if gpu_bfs[node] == nx_level:
                match += 1

    print(f"    Reachable nodes (GPU): {int((gpu_bfs >= 0).sum())}")
    print(f"    Reachable nodes (NX):  {len(nx_bfs)}")
    print(f"    Level match: {match}/{total} ({100*match/max(total,1):.1f}%)")
    print(f"    PASS" if total > 0 and match / total > 0.95 else f"    FAIL")

    del A_gpu, frontier, visited
    gc.collect()
    torch.cuda.empty_cache()

    # --- SSSP validation ---
    print("\n  SSSP validation:")
    source = 0
    src_idx = torch.from_numpy(coo.row.astype(np.int64)).cuda()
    dst_idx = torch.from_numpy(coo.col.astype(np.int64)).cuda()
    wt = torch.from_numpy(sssp_weights).cuda()

    dist = torch.full((N,), float("inf"), device="cuda", dtype=torch.float32)
    dist[source] = 0.0
    for _ in range(100):  # enough iterations for convergence
        dist, changed = run_sssp_iter(src_idx, dst_idx, wt, dist)
        if not changed:
            break
    gpu_dist = dist.cpu().numpy()

    # NetworkX SSSP
    nx_dist = nx.single_source_dijkstra_path_length(G, source)

    # Compare
    match = 0
    total = 0
    max_err = 0.0
    for node, nx_d in list(nx_dist.items())[:1000]:  # sample for speed
        if gpu_dist[node] < float("inf"):
            total += 1
            err = abs(gpu_dist[node] - nx_d)
            max_err = max(max_err, err)
            if err < 1e-3:
                match += 1

    print(f"    Reachable nodes (GPU): {int((gpu_dist < float('inf')).sum())}")
    print(f"    Reachable nodes (NX):  {len(nx_dist)}")
    print(f"    Distance match (sampled): {match}/{total} (max error: {max_err:.6f})")
    print(f"    PASS" if total > 0 and match / total > 0.95 else f"    FAIL")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Graph Algorithm Profiling on H200")
    parser.add_argument("--mode", default="sweep",
                        choices=["sweep", "single", "nsys-prep", "ncu-prep", "validate"],
                        help="Profiling mode")
    parser.add_argument("--algo", default="pagerank",
                        choices=ALGO_NAMES,
                        help="Algorithm for single/nsys/ncu modes")
    parser.add_argument("--dataset", default="web-Google",
                        help="Dataset for single/nsys/ncu modes")
    parser.add_argument("--use-nvtx", action="store_true",
                        help="Enable NVTX markers in sweep mode")
    args = parser.parse_args()

    if args.mode == "sweep":
        results = run_sweep(use_nvtx=args.use_nvtx)

        output_path = OUTPUT_DIR / "graph_profiling_results.json"
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to: {output_path}")

        # Print summary table
        print(f"\n{'=' * 110}")
        print(f"{'Algo':<10} {'Dataset':<20} {'Edges':>10} {'Time (ms)':>10} "
              f"{'Eff. BW':>10} {'GFLOPS':>8} {'AI':>8} {'% Peak':>7} {'Gap':>5}")
        print(f"{'=' * 110}")
        for r in results:
            print(f"  {r['algo']:<8} {r['dataset']:<18} {r['num_edges']:>10,} "
                  f"{r['avg_ms']:>10.4f} {r['eff_bw_gbs']:>9.1f} "
                  f"{r['gflops']:>8.1f} {r['arithmetic_intensity']:>8.4f} "
                  f"{r['pct_peak_bw']:>6.1f}% {r['gap_ratio']:>5.2f}x")

    elif args.mode == "single":
        results = run_sweep(algos=[args.algo], datasets=[args.dataset])
        output_path = OUTPUT_DIR / f"graph_{args.algo}_{args.dataset}_results.json"
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to: {output_path}")

    elif args.mode == "nsys-prep":
        run_nsys_prep(args.algo, args.dataset)

    elif args.mode == "ncu-prep":
        run_ncu_prep(args.algo, args.dataset)

    elif args.mode == "validate":
        run_validate()


if __name__ == "__main__":
    main()
