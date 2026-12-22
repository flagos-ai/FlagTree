#!/usr/bin/env bash
set -euo pipefail

# Multi-node (inter) TLE node-space test: start once on every node.
#
#   # node 0 (master)
#   NNODES=2 NODE_RANK=0 MASTER_ADDR=10.12.181.73 bash test_tle_distributed_node.sh
#   # node 1
#   NNODES=2 NODE_RANK=1 MASTER_ADDR=10.12.181.73 bash test_tle_distributed_node.sh
#
# FLAGCX_* selections are only fallbacks; the runtime resolves libflagcx.so /
# libflagcx_device.bc / headers from /usr unless the caller overrides them.
# Network-path knobs (e.g. FLAGCX_USE_HETERO_COMM=1, FLAGCX_MEM_ENABLE=1,
# FLAGCX_VMM_ENABLE=0) can be exported by the caller.

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

nproc_per_node="${NPROC_PER_NODE:-1}"
nnodes="${NNODES:-2}"
node_rank="${NODE_RANK:-0}"
master_port="${MASTER_PORT:-29521}"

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

echo "Starting TLE node test: node_rank=${node_rank}, nproc_per_node=${nproc_per_node}, master=${master_addr}:${master_port}"

exec torchrun --nproc-per-node="${nproc_per_node}" --nnodes="${nnodes}" --node-rank="${node_rank}" \
    --master-addr="${master_addr}" --master-port="${master_port}" \
    "${script_dir}/test_tle_distributed_node.py"
