#!/usr/bin/env bash
set -euo pipefail

# Run on all visible GPUs by default, or select a subset and process count:
#   CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 bash benchmark_intra_node_allgather.sh
#   M=8192 N=12288 bash benchmark_intra_node_allgather.sh
#   bash benchmark_intra_node_allgather.sh --retune --warmup 10 --repeat 50 --rounds 6
# --retune repeats configuration selection without clearing the Triton compiler cache.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Match the tutorial's FlagCX defaults while preserving caller overrides.
# Set FLAGCX_IB_HCA externally if the machine needs a particular network adapter.
export FLAGCX_MEM_ENABLE="${FLAGCX_MEM_ENABLE:-1}"
export FLAGCX_USE_HETERO_COMM="${FLAGCX_USE_HETERO_COMM:-1}"
export FLAGCX_VMM_ENABLE="${FLAGCX_VMM_ENABLE:-0}"
export FLAGCX_P2P_DISABLE="${FLAGCX_P2P_DISABLE:-0}"
export FLAGCX_IB_DISABLE=1 
exec torchrun \
    --nproc_per_node="${NPROC_PER_NODE:-gpu}" \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr="${MASTER_ADDR:-localhost}" \
    --master_port="${MASTER_PORT:-8333}" \
    "${SCRIPT_DIR}/benchmark_intra_node_allgather.py" \
    "$@"
