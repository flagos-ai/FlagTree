#!/bin/bash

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

export FLAGCX_P2P_DISABLE="${FLAGCX_P2P_DISABLE:-0}"
export TRITON_STORE_BINARY_ONLY=0

exec torchrun \
    --nproc_per_node=2 \
    --nnodes=1 \
    --standalone \
    third_party/xpu/test/test_tle_get_local_pe.py
