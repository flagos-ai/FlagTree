#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Use intra-node CUDA IPC by default. Allow overrides for other FlagCX setups.
export FLAGCX_DEV="${FLAGCX_DEV:-ON}"
export FLAGCX_USE_HETERO_COMM="${FLAGCX_USE_HETERO_COMM:-1}"
export FLAGCX_MEM_ENABLE="${FLAGCX_MEM_ENABLE:-1}"
export FLAGCX_P2P_DISABLE="${FLAGCX_P2P_DISABLE:-0}"
export FLAGCX_VMM_ENABLE="${FLAGCX_VMM_ENABLE:-0}"
export FLAGCX_IB_DISABLE="${FLAGCX_IB_DISABLE:-1}"
export FLAGCX_DEVICE_ONE_SIDED_FORCE_NET="${FLAGCX_DEVICE_ONE_SIDED_FORCE_NET:-0}"

# The kernels select mode="copy" explicitly.
export FLAGCX_LOAD="${FLAGCX_LOAD:-OFF}"

exec python -m torch.distributed.run --standalone --nproc-per-node=2 \
    "$script_dir/test_tle_remote_transfer.py"
