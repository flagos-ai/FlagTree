#!/usr/bin/env bash
# Run one enflame FlagCX TLE test with 2 ranks (2 GCUs).
#
#   bash run_2p.sh test_tle_d2d_barrier.py
#
# The FlagCX paths default to the local checkout; the wheel built with
# USE_FLAGCX=ON already ships libflagcx.so/.bc/include, so they are optional.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
test_file="${1:?usage: run_2p.sh <test.py>}"
shift || true

FLAGCX_ROOT="${FLAGCX_ROOT:-/home/xingxing.li/aicompiler_3.0/flagcx/FlagCX}"
export FLAGCX_BITCODE_PATH="${FLAGCX_BITCODE_PATH:-${FLAGCX_ROOT}/build/lib/libflagcx_device.bc}"
export FLAGCX_LIB_PATH="${FLAGCX_LIB_PATH:-${FLAGCX_ROOT}/build/lib/libflagcx.so}"
export FLAGCX_INCLUDE_PATH="${FLAGCX_INCLUDE_PATH:-${FLAGCX_ROOT}/flagcx/include}"
export FLAGTREE_LITE_DIST="${FLAGTREE_LITE_DIST:-1}"

port="${MASTER_PORT:-8361}"
while ss -ltn 2>/dev/null | grep -q ":${port} "; do
    port=$((port + 2))
done

echo "Using master_port=${port}, test=${test_file}"
torchrun \
    --nproc_per_node=2 \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=localhost \
    --master_port="${port}" \
    "${script_dir}/${test_file}" "$@"
