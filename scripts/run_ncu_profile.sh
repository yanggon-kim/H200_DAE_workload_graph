#!/bin/bash
# Run NCU (NSight Compute) profiling for 3 representative (algo, dataset) pairs.
# Usage: bash scripts/run_ncu_profile.sh
#
# Requires: ncu at /usr/local/cuda/bin/ncu
# Conda env: /storage/scratch1/6/jkim4112/envs/scaleai
#
# WARNING: ncu --set full is slow (5-30 min per pair). Always filter by kernel name.

set -euo pipefail
cd "$(dirname "$0")/.."

NCU=/usr/local/cuda/bin/ncu
PYTHON=python

echo "============================================================"
echo "NSight Compute Profiling — Graph Algorithms on H200"
echo "============================================================"

# Pair 1: PageRank on com-Orkut (csrmv_v3_kernel focus)
echo ""
echo ">>> PageRank on com-Orkut"
$NCU --set full \
    -k "regex:csrmv|scalar_multiply|elementwise" \
    -c 5 \
    -o profiles/graph_ncu_pagerank_com-Orkut \
    -f \
    $PYTHON scripts/profile_graph.py --mode ncu-prep --algo pagerank --dataset com-Orkut

echo ""
echo ">>> Exporting CSV..."
$NCU --import profiles/graph_ncu_pagerank_com-Orkut.ncu-rep \
    --csv > analysis/ncu_pagerank_com-Orkut.csv 2>&1 || true

# Pair 2: BFS on soc-LiveJournal1 (csrmv + elementwise)
echo ""
echo ">>> BFS on soc-LiveJournal1"
$NCU --set full \
    -k "regex:csrmv|elementwise|threshold|vectorized" \
    -c 5 \
    -o profiles/graph_ncu_bfs_soc-LiveJournal1 \
    -f \
    $PYTHON scripts/profile_graph.py --mode ncu-prep --algo bfs --dataset soc-LiveJournal1

echo ""
echo ">>> Exporting CSV..."
$NCU --import profiles/graph_ncu_bfs_soc-LiveJournal1.ncu-rep \
    --csv > analysis/ncu_bfs_soc-LiveJournal1.csv 2>&1 || true

# Pair 3: SSSP on roadNet-CA (scatter_reduce + gather)
echo ""
echo ">>> SSSP on roadNet-CA"
$NCU --set full \
    -k "regex:scatter|gather|index|reduce" \
    -c 5 \
    -o profiles/graph_ncu_sssp_roadNet-CA \
    -f \
    $PYTHON scripts/profile_graph.py --mode ncu-prep --algo sssp --dataset roadNet-CA

echo ""
echo ">>> Exporting CSV..."
$NCU --import profiles/graph_ncu_sssp_roadNet-CA.ncu-rep \
    --csv > analysis/ncu_sssp_roadNet-CA.csv 2>&1 || true

echo ""
echo "============================================================"
echo "NCU profiling complete. Reports and CSVs in analysis/"
echo "============================================================"
