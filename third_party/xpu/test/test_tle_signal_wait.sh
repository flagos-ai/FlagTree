#!/bin/bash
# For multi-node runs, set NNODES, NODE_RANK, MASTER_ADDR and MASTER_PORT.

set -euo pipefail

export FLAGCX_XPU_DEVICE_HOME="${FLAGCX_XPU_DEVICE_HOME:-${XPU_HOME:-${XPU_SDK_HOME:-${DEVICE_HOME:-/usr/local/xpu}}}}"
export FLAGCX_XPU_CCL_HOME="${FLAGCX_XPU_CCL_HOME:-${XCCL_HOME:-${BKCL_HOME:-${CCL_HOME:-/usr/local/xccl}}}}"
xpu_home="${FLAGCX_XPU_DEVICE_HOME}"
xccl_home="${FLAGCX_XPU_CCL_HOME}"

export PATH="${xpu_home}/bin:${PATH}"
export LD_LIBRARY_PATH="${xpu_home}/so:${xpu_home}/lib64:${xccl_home}/so${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

if [ "${1:-}" = "debug" ]; then
    export FLAGCX_DEBUG=INFO
    export FLAGCX_DEBUG_SUBSYS=ALL
    echo "FlagCX debug information enabled."
fi

export FLAGCX_USE_HETERO_COMM=1
export FLAGCX_MEM_ENABLE=1
export FLAGCX_VMM_ENABLE=0

export FLAGCX_P2P_DISABLE=1

for path in "${xpu_home}" "${xccl_home}"; do
    if [ ! -d "${path}" ]; then
        echo "ERROR: SDK directory not found: ${path}" >&2
        echo "Set FLAGCX_XPU_DEVICE_HOME or FLAGCX_XPU_CCL_HOME to select the SDK directory." >&2
        exit 1
    fi
done

nproc_per_node="${NPROC_PER_NODE:-2}"
nnodes="${NNODES:-1}"
node_rank="${NODE_RANK:-0}"
master_addr="${MASTER_ADDR:-}"
master_port="${MASTER_PORT:-}"

if [ "${node_rank}" -lt 0 ] || [ "${node_rank}" -ge "${nnodes}" ]; then
    echo "ERROR: NODE_RANK=${node_rank} is out of bounds for NNODES=${nnodes}" >&2
    exit 1
fi
if [ "${nnodes}" -gt 1 ]; then
    master_addr="${master_addr:?Set MASTER_ADDR to the reachable address of node 0}"
fi

if [ "${nnodes}" -eq 1 ] && [ -z "${master_addr}" ] && [ -z "${master_port}" ]; then
    exec torchrun \
        --nproc_per_node="${nproc_per_node}" \
        --nnodes=1 \
        --standalone \
        third_party/xpu/test/test_tle_signal_wait.py
fi

exec torchrun \
    --nproc_per_node="${nproc_per_node}" \
    --nnodes="${nnodes}" \
    --node_rank="${node_rank}" \
    --master_addr="${master_addr:-localhost}" \
    --master_port="${master_port:-8352}" \
    third_party/xpu/test/test_tle_signal_wait.py
