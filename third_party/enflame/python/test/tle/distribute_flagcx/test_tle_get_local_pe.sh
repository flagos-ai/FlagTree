#!/usr/bin/env bash
# Run the enflame FlagCX/TLE get-local-pe test (2 ranks).
#
#   bash test_tle_get_local_pe.sh          # full run (needs a TLE-aware toolkit)
#   bash test_tle_get_local_pe.sh ttir     # stop after TTIR and print it
#
# The FlagCX paths default to the local FlagCX checkout; override them for an
# installed FlagCX wheel or a cached build.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mode="${1:-run}"

FLAGCX_ROOT="${FLAGCX_ROOT:-/home/xingxing.li/aicompiler_3.0/flagcx/FlagCX}"
export FLAGCX_BITCODE_PATH="${FLAGCX_BITCODE_PATH:-${FLAGCX_ROOT}/build/lib/libflagcx_device.bc}"
export FLAGCX_LIB_PATH="${FLAGCX_LIB_PATH:-${FLAGCX_ROOT}/build/lib/libflagcx.so}"
export FLAGCX_INCLUDE_PATH="${FLAGCX_INCLUDE_PATH:-${FLAGCX_ROOT}/flagcx/include}"

# Enables the JIT-level injection of the two device pointers.
export FLAGTREE_LITE_DIST="${FLAGTREE_LITE_DIST:-1}"

if [ "${mode}" = "ttir" ]; then
    export MLIR_ENABLE_DUMP="${MLIR_ENABLE_DUMP:-1}"
    export TRITON_KERNEL_DUMP="${TRITON_KERNEL_DUMP:-1}"
    export TRITON_ALWAYS_COMPILE="${TRITON_ALWAYS_COMPILE:-1}"
    entry="${script_dir}/run_ttir_only.py"
else
    entry="${script_dir}/test_tle_get_local_pe.py"
fi

port="${MASTER_PORT:-8351}"
while ss -ltn 2>/dev/null | grep -q ":${port} "; do
    port=$((port + 2))
done

echo "Using master_port=${port}, entry=${entry}"
torchrun \
    --nproc_per_node=2 \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=localhost \
    --master_port="${port}" \
    "${entry}"
