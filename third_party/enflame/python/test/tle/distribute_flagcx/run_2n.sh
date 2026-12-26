#!/usr/bin/env bash
set -euo pipefail

# Generic two-node (inter) launcher for the FlagCX/TLE tests in this directory.
# Start it once on every node; node 0 must start first (static rendezvous).
#
#   # node 0
#   NNODES=2 NODE_RANK=0 MASTER_ADDR=<node0 ip> MASTER_PORT=29521 \
#       bash run_2n.sh test_tle_get_node_rank.py
#   # node 1
#   NNODES=2 NODE_RANK=1 MASTER_ADDR=<node0 ip> MASTER_PORT=29521 \
#       bash run_2n.sh test_tle_get_node_rank.py
#
# LOCAL_WORLD_SIZE is the number of processes per node (GPUs per node), and it
# must be identical on every node. Tests that compute `nnodes` from it
# (get_node_rank, signal, signal_wait) need LOCAL_WORLD_SIZE=1 on 1-GCU hosts.
#
# Optional overrides: NPROC_PER_NODE (defaults to LOCAL_WORLD_SIZE), and the
# usual FlagCX knobs (FLAGCX_LIB_PATH / FLAGCX_INCLUDE_PATH /
# FLAGCX_BITCODE_PATH / FLAGCX_IB_HCA ...).

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
test_file="${1:?usage: run_2n.sh <test.py> [extra args]}"
shift || true

nnodes="${NNODES:-2}"
node_rank="${NODE_RANK:-0}"
local_world_size="${LOCAL_WORLD_SIZE:-1}"
nproc_per_node="${NPROC_PER_NODE:-${local_world_size}}"
master_port="${MASTER_PORT:-29521}"

export LOCAL_WORLD_SIZE="${local_world_size}"
export NODE_RANK="${node_rank}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth2}"
export TP_SOCKET_IFNAME="${TP_SOCKET_IFNAME:-eth2}"
export FLAGTREE_LITE_DIST="${FLAGTREE_LITE_DIST:-1}"
export FLAGCX_IB_HCA="${FLAGCX_IB_HCA:-mlx5_0}"

if [[ "${nnodes}" -gt 1 ]]; then
    master_addr="${MASTER_ADDR:?The multi-node runtime must set MASTER_ADDR (node 0 address)}"
else
    master_addr="${MASTER_ADDR:-localhost}"
fi

if [[ "${node_rank}" -lt 0 || "${node_rank}" -ge "${nnodes}" ]]; then
    echo "NODE_RANK=${node_rank} is out of bounds. Valid range is 0 to $((nnodes - 1))" >&2
    exit 1
fi

echo "Running ${test_file}: node_rank=${node_rank}/${nnodes}, nproc_per_node=${nproc_per_node}, " \
     "local_world_size=${local_world_size}, master=${master_addr}:${master_port}"

exec torchrun --nproc-per-node="${nproc_per_node}" --nnodes="${nnodes}" --node-rank="${node_rank}" \
    --rdzv_backend=static --rdzv-endpoint="${master_addr}:${master_port}" \
    --master-addr="${master_addr}" --master-port="${master_port}" \
    "${script_dir}/${test_file}" "$@"
