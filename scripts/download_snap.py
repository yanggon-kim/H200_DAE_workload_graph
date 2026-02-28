#!/usr/bin/env python3
"""Download and prepare SNAP graph datasets for GPU profiling.

Downloads 5 SNAP datasets, parses edge lists, remaps to 0-indexed contiguous IDs,
builds scipy CSR matrices, and saves as .npz for fast reloading.
Also builds the PageRank column-stochastic transition matrix and SSSP edge weights.

Usage:
  python scripts/download_snap.py                   # download all
  python scripts/download_snap.py --dataset web-Google  # download one
  python scripts/download_snap.py --summary          # print summary of cached data
"""

import argparse
import gzip
import os
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np
import scipy.sparse

PROJECT_ROOT = Path(__file__).parent.parent
SNAP_DIR = PROJECT_ROOT / "models" / "snap"
SNAP_DIR.mkdir(parents=True, exist_ok=True)

# SNAP dataset URLs — all are gzipped edge lists
DATASETS = {
    "web-Google": {
        "url": "https://snap.stanford.edu/data/web-Google.txt.gz",
        "directed": True,
        "description": "Web graph from Google",
    },
    "wiki-Talk": {
        "url": "https://snap.stanford.edu/data/wiki-Talk.txt.gz",
        "directed": True,
        "description": "Wikipedia talk network",
    },
    "roadNet-CA": {
        "url": "https://snap.stanford.edu/data/roadNet-CA.txt.gz",
        "directed": False,
        "description": "California road network",
    },
    "soc-LiveJournal1": {
        "url": "https://snap.stanford.edu/data/soc-LiveJournal1.txt.gz",
        "directed": True,
        "description": "LiveJournal social network",
    },
    "com-Orkut": {
        "url": "https://snap.stanford.edu/data/bigdata/communities/com-orkut.ungraph.txt.gz",
        "directed": False,
        "description": "Orkut social network",
    },
}


def download_file(url, dest_path):
    """Download a file with progress reporting."""
    print(f"  Downloading {url}...")
    urllib.request.urlretrieve(url, dest_path)
    size_mb = os.path.getsize(dest_path) / 1e6
    print(f"  Downloaded {size_mb:.1f} MB to {dest_path}")


def parse_edge_list(gz_path):
    """Parse a SNAP gzipped edge list. Returns (src_arr, dst_arr) as raw IDs."""
    srcs = []
    dsts = []
    with gzip.open(gz_path, "rt") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                srcs.append(int(parts[0]))
                dsts.append(int(parts[1]))
    return np.array(srcs, dtype=np.int64), np.array(dsts, dtype=np.int64)


def remap_ids(srcs, dsts):
    """Remap node IDs to 0-indexed contiguous range. Returns (new_srcs, new_dsts, num_nodes)."""
    all_ids = np.union1d(srcs, dsts)
    num_nodes = len(all_ids)
    # Build mapping: old_id -> new_id
    id_map = np.full(all_ids.max() + 1, -1, dtype=np.int64)
    id_map[all_ids] = np.arange(num_nodes, dtype=np.int64)
    new_srcs = id_map[srcs]
    new_dsts = id_map[dsts]
    assert (new_srcs >= 0).all() and (new_dsts >= 0).all()
    return new_srcs, new_dsts, num_nodes


def build_csr(srcs, dsts, num_nodes, directed):
    """Build scipy CSR adjacency matrix. For undirected graphs, adds both directions."""
    if not directed:
        # Add reverse edges
        all_srcs = np.concatenate([srcs, dsts])
        all_dsts = np.concatenate([dsts, srcs])
    else:
        all_srcs = srcs
        all_dsts = dsts

    # Remove self-loops and duplicates
    mask = all_srcs != all_dsts
    all_srcs = all_srcs[mask]
    all_dsts = all_dsts[mask]

    # Remove duplicates via COO -> CSR conversion (scipy handles dedup with sum)
    vals = np.ones(len(all_srcs), dtype=np.float32)
    coo = scipy.sparse.coo_matrix((vals, (all_srcs, all_dsts)), shape=(num_nodes, num_nodes))
    csr = coo.tocsr()

    # Clip values to 1.0 (remove duplicate edge counts)
    csr.data = np.minimum(csr.data, 1.0).astype(np.float32)
    csr.eliminate_zeros()

    return csr


def build_pagerank_matrix(csr):
    """Build column-stochastic transition matrix M = (D_out^{-1} A)^T for PageRank.

    PageRank iteration: x = alpha * M @ x + (1-alpha)/N
    M_{ij} = 1/out_degree(j) if edge j->i exists, else 0.
    """
    n = csr.shape[0]
    # Out-degree = row sums of adjacency matrix
    out_degree = np.array(csr.sum(axis=1)).flatten()

    # Handle dangling nodes (out_degree = 0) — treat as teleporting to all nodes
    dangling = out_degree == 0
    out_degree[dangling] = 1.0  # avoid division by zero; handled by teleportation

    # Build D_inv @ A
    d_inv = scipy.sparse.diags(1.0 / out_degree, format="csr")
    normalized = d_inv @ csr  # row-stochastic

    # Transpose to get column-stochastic
    M = normalized.T.tocsr()
    M = M.astype(np.float32)

    num_dangling = int(dangling.sum())
    return M, num_dangling


def generate_sssp_weights(csr, dataset_name, seed=42):
    """Generate edge weights for SSSP. Road networks get random weights [1, 100];
    others get unit weights (unweighted SSSP = BFS)."""
    rng = np.random.RandomState(seed)
    if "roadNet" in dataset_name:
        weights = rng.uniform(1.0, 100.0, size=csr.nnz).astype(np.float32)
    else:
        weights = np.ones(csr.nnz, dtype=np.float32)
    return weights


def process_dataset(name):
    """Download, parse, build CSR, and save a single SNAP dataset."""
    info = DATASETS[name]
    npz_path = SNAP_DIR / f"{name}.npz"

    if npz_path.exists():
        print(f"  {name}: already cached at {npz_path}")
        data = np.load(npz_path, allow_pickle=True)
        meta = data["meta"].item()
        print(f"    Nodes: {meta['num_nodes']:,}, Edges: {meta['num_edges']:,}, "
              f"Avg degree: {meta['avg_degree']:.1f}")
        return meta

    gz_path = SNAP_DIR / f"{name}.txt.gz"

    # Download if needed
    if not gz_path.exists():
        download_file(info["url"], str(gz_path))

    # Parse
    print(f"  Parsing {name}...")
    srcs, dsts = parse_edge_list(gz_path)
    print(f"    Raw edges: {len(srcs):,}")

    # Remap
    srcs, dsts, num_nodes = remap_ids(srcs, dsts)
    print(f"    Remapped to {num_nodes:,} nodes")

    # Build CSR adjacency
    csr = build_csr(srcs, dsts, num_nodes, info["directed"])
    num_edges = csr.nnz
    avg_degree = num_edges / num_nodes
    print(f"    CSR: {num_nodes:,} x {num_nodes:,}, {num_edges:,} edges, "
          f"avg degree: {avg_degree:.1f}")

    # Build PageRank transition matrix
    M_pr, num_dangling = build_pagerank_matrix(csr)
    print(f"    PageRank matrix: {M_pr.nnz:,} nonzeros, {num_dangling:,} dangling nodes")

    # Generate SSSP weights
    sssp_weights = generate_sssp_weights(csr, name)
    print(f"    SSSP weights: {'random [1,100]' if 'roadNet' in name else 'unit (1.0)'}")

    # Memory footprint estimate
    csr_bytes = (csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes)
    pr_bytes = (M_pr.data.nbytes + M_pr.indices.nbytes + M_pr.indptr.nbytes)
    print(f"    Memory: CSR {csr_bytes / 1e6:.1f} MB, PageRank {pr_bytes / 1e6:.1f} MB")

    meta = {
        "name": name,
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "avg_degree": float(avg_degree),
        "directed": info["directed"],
        "description": info["description"],
        "num_dangling": num_dangling,
        "csr_bytes": int(csr_bytes),
    }

    # Save as npz
    np.savez_compressed(
        npz_path,
        # Adjacency CSR
        adj_data=csr.data,
        adj_indices=csr.indices,
        adj_indptr=csr.indptr,
        adj_shape=np.array(csr.shape),
        # PageRank transition matrix CSR
        pr_data=M_pr.data,
        pr_indices=M_pr.indices,
        pr_indptr=M_pr.indptr,
        # SSSP weights
        sssp_weights=sssp_weights,
        # Metadata
        meta=meta,
    )
    print(f"    Saved to {npz_path}")

    # Clean up raw gz file
    if gz_path.exists():
        gz_path.unlink()
        print(f"    Cleaned up {gz_path}")

    return meta


def load_dataset(name):
    """Load a cached SNAP dataset as scipy CSR matrices and metadata."""
    npz_path = SNAP_DIR / f"{name}.npz"
    if not npz_path.exists():
        process_dataset(name)

    data = np.load(npz_path, allow_pickle=True)
    meta = data["meta"].item()
    n = meta["num_nodes"]

    # Adjacency CSR
    adj = scipy.sparse.csr_matrix(
        (data["adj_data"], data["adj_indices"], data["adj_indptr"]),
        shape=(n, n),
    )

    # PageRank transition matrix CSR
    M_pr = scipy.sparse.csr_matrix(
        (data["pr_data"], data["pr_indices"], data["pr_indptr"]),
        shape=(n, n),
    )

    # SSSP weights
    sssp_weights = data["sssp_weights"]

    return adj, M_pr, sssp_weights, meta


def print_summary():
    """Print summary table of all datasets."""
    print(f"\n{'=' * 90}")
    print(f"{'Dataset':<20} {'Nodes':>10} {'Edges':>12} {'Avg Deg':>8} "
          f"{'Directed':>8} {'CSR (MB)':>10}")
    print(f"{'=' * 90}")

    for name in DATASETS:
        npz_path = SNAP_DIR / f"{name}.npz"
        if npz_path.exists():
            data = np.load(npz_path, allow_pickle=True)
            meta = data["meta"].item()
            print(f"  {name:<18} {meta['num_nodes']:>10,} {meta['num_edges']:>12,} "
                  f"{meta['avg_degree']:>8.1f} {str(meta['directed']):>8} "
                  f"{meta['csr_bytes']/1e6:>10.1f}")
        else:
            print(f"  {name:<18} {'(not downloaded)':>50}")

    print(f"{'=' * 90}")


def main():
    parser = argparse.ArgumentParser(description="Download and prepare SNAP datasets")
    parser.add_argument("--dataset", default=None,
                        help="Download a specific dataset (default: all)")
    parser.add_argument("--summary", action="store_true",
                        help="Print summary of cached datasets")
    args = parser.parse_args()

    if args.summary:
        print_summary()
        return

    if args.dataset:
        if args.dataset not in DATASETS:
            print(f"Unknown dataset: {args.dataset}")
            print(f"Available: {', '.join(DATASETS.keys())}")
            sys.exit(1)
        process_dataset(args.dataset)
    else:
        print("Downloading all SNAP datasets...")
        for name in DATASETS:
            print(f"\n{'=' * 60}")
            print(f"Dataset: {name}")
            print(f"{'=' * 60}")
            process_dataset(name)

    print_summary()


if __name__ == "__main__":
    main()
