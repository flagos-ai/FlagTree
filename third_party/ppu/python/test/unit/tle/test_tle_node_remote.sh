#!/bin/bash
# Two-node tle.remote(space="node") GET/PUT test for the PPU backend.
#
# Real two-node run (start once on each node, changing NODE_RANK):
#   NNODES=2 NODE_RANK=0 MASTER_ADDR=10.0.0.1 NPROC_PER_NODE=1 bash test_tle_node_remote.sh
#   NNODES=2 NODE_RANK=1 MASTER_ADDR=10.0.0.1 NPROC_PER_NODE=1 bash test_tle_node_remote.sh
#
# Single-host plumbing check (not a cross-node result):
#   TLE_NODE_ALLOW_SINGLE_NODE=1 TLE_NODE_FORCE_NET=1 NPROC_PER_NODE=2 ... bash test_tle_node_remote.sh
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-python3}"
nproc_per_node="${NPROC_PER_NODE:-1}"
nnodes="${NNODES:-1}"
node_rank="${NODE_RANK:-0}"
master_addr="${MASTER_ADDR:-127.0.0.1}"
port="${MASTER_PORT:-29661}"
run_timeout="${RUN_TIMEOUT:-900}"
allow_single_node="${TLE_NODE_ALLOW_SINGLE_NODE:-0}"
force_net="${TLE_NODE_FORCE_NET:-0}"

export LOCAL_WORLD_SIZE="${LOCAL_WORLD_SIZE:-${nproc_per_node}}"
export FLAGCX_ADAPTOR="${FLAGCX_ADAPTOR:-ppu}"
export FLAGCX_USE_HETERO_COMM="${FLAGCX_USE_HETERO_COMM:-1}"
export FLAGCX_MEM_ENABLE="${FLAGCX_MEM_ENABLE:-1}"
export FLAGCX_VMM_ENABLE="${FLAGCX_VMM_ENABLE:-0}"
export FLAGCX_P2P_TRANSPORT="${FLAGCX_P2P_TRANSPORT:-accl}"
export FLAGCX_P2P_BUFFER_SIZE="${FLAGCX_P2P_BUFFER_SIZE:-1048576}"
export FLAGCX_P2P_CHUNK_SIZE="${FLAGCX_P2P_CHUNK_SIZE:-1048576}"
export FLAGCX_DEBUG="${FLAGCX_DEBUG:-WARN}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"

if [ "${force_net}" = "1" ]; then
    export FLAGCX_DEVICE_ONE_SIDED_FORCE_NET=1
fi
if [ "${allow_single_node}" = "1" ]; then
    export TLE_NODE_ALLOW_SINGLE_NODE=1
fi
if [[ "${nnodes}" -gt 1 ]]; then
    master_addr="${MASTER_ADDR:?The multi-node runtime must set MASTER_ADDR (reachable address of node 0)}"
elif [ "${allow_single_node}" != "1" ]; then
    echo "NNODES=${nnodes}: set TLE_NODE_ALLOW_SINGLE_NODE=1 only for the local plumbing check" >&2
    exit 1
fi
if [[ "${nnodes}" -eq 1 ]]; then
    while ss -ltn 2>/dev/null | grep -q ":${port} "; do
        port=$((port + 2))
    done
fi

exec timeout --signal=KILL "${run_timeout}" "${python_bin}" -m torch.distributed.run \
    --nproc_per_node="${nproc_per_node}" --nnodes="${nnodes}" --node-rank="${node_rank}" \
    --master-addr="${master_addr}" --master-port="${port}" \
    "${script_dir}/test_tle_node_remote.py"
