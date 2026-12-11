#!/usr/bin/env bash
# Before running this script, it is necessary to set the environment variables
# NNODES, NODE_RANK, MASTER_ADDR and MASTER_PORT for the distributed nodes.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export FLAGCX_IB_HCA=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_6,mlx5_7,mlx5_8,mlx5_9
export FLAGCX_USE_HETERO_COMM=1
export FLAGCX_MEM_ENABLE=1
export FLAGCX_VMM_ENABLE=0
# Backends whose windows only have a node-local data path (MUSA, HCU, MetaX)
# need P2P enabled; the rest keep the historical default of forcing the network.
if [ -z "${FLAGCX_P2P_DISABLE+x}" ]; then
    case "${FLAGTREE_BACKEND:-}" in
        mthreads | hcu | metax) export FLAGCX_P2P_DISABLE=0 ;;
        *) export FLAGCX_P2P_DISABLE=1 ;;
    esac
fi


nproc_per_node="${NPROC_PER_NODE:-2}"
nnodes="${NNODES:-2}"
node_rank="${NODE_RANK:-0}"
master_port="${MASTER_PORT:-8353}"

if [[ "${nnodes}" -gt 1 ]]; then
    master_addr="${MASTER_ADDR:?The multi-node runtime must set MASTER_ADDR (the reachable IP or hostname of node 0)}"
else
    master_addr="${MASTER_ADDR:-localhost}"
fi

if [[ "${node_rank}" -lt 0 || "${node_rank}" -ge "${nnodes}" ]]; then
    echo "NODE_RANK=${node_rank} is out of bounds. Valid range is 0 to $((nnodes - 1))" >&2
    exit 1
fi

echo "Starting TLE signal_wait test: node_rank=${node_rank}/${nnodes}, "
echo "nproc_per_node=${nproc_per_node}, master=${master_addr}:${master_port}"

exec torchrun \
    --nproc_per_node="${nproc_per_node}" \
    --nnodes="${nnodes}" \
    --node_rank="${node_rank}" \
    --master_addr="${master_addr}" \
    --master_port="${master_port}" \
    "${script_dir}/test_tle_signal_wait.py"
