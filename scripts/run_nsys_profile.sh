#!/bin/bash
# Run nsys profiling for 3 representative (algo, dataset) pairs.
# Usage: bash scripts/run_nsys_profile.sh
#
# Requires: nsys at /usr/local/cuda/bin/nsys
# Conda env: /storage/scratch1/6/jkim4112/envs/scaleai

set -euo pipefail
cd "$(dirname "$0")/.."

NSYS=/usr/local/cuda/bin/nsys
PYTHON=python

echo "============================================================"
echo "NSight Systems Profiling — Graph Algorithms on H200"
echo "============================================================"

# Pair 1: PageRank on com-Orkut (largest graph, SpMV-dominated)
echo ""
echo ">>> PageRank on com-Orkut"
$NSYS profile \
    -o profiles/graph_nsys_pagerank_com-Orkut \
    --trace=cuda,nvtx \
    -f true \
    $PYTHON scripts/profile_graph.py --mode nsys-prep --algo pagerank --dataset com-Orkut

echo ""
echo ">>> Extracting kernel summary..."
$NSYS stats --report cuda_gpu_kern_sum \
    profiles/graph_nsys_pagerank_com-Orkut.nsys-rep \
    > analysis/nsys_pagerank_com-Orkut_kern_sum.txt 2>&1 || true

# Pair 2: BFS on soc-LiveJournal1 (large power-law graph)
echo ""
echo ">>> BFS on soc-LiveJournal1"
$NSYS profile \
    -o profiles/graph_nsys_bfs_soc-LiveJournal1 \
    --trace=cuda,nvtx \
    -f true \
    $PYTHON scripts/profile_graph.py --mode nsys-prep --algo bfs --dataset soc-LiveJournal1

echo ""
echo ">>> Extracting kernel summary..."
$NSYS stats --report cuda_gpu_kern_sum \
    profiles/graph_nsys_bfs_soc-LiveJournal1.nsys-rep \
    > analysis/nsys_bfs_soc-LiveJournal1_kern_sum.txt 2>&1 || true

# Pair 3: SSSP on roadNet-CA (regular graph, weighted, scatter_reduce)
echo ""
echo ">>> SSSP on roadNet-CA"
$NSYS profile \
    -o profiles/graph_nsys_sssp_roadNet-CA \
    --trace=cuda,nvtx \
    -f true \
    $PYTHON scripts/profile_graph.py --mode nsys-prep --algo sssp --dataset roadNet-CA

echo ""
echo ">>> Extracting kernel summary..."
$NSYS stats --report cuda_gpu_kern_sum \
    profiles/graph_nsys_sssp_roadNet-CA.nsys-rep \
    > analysis/nsys_sssp_roadNet-CA_kern_sum.txt 2>&1 || true

echo ""
echo "============================================================"
echo "nsys profiling complete. Reports in analysis/"
echo "============================================================"
