#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root on one node:
# CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 RS_NORM_AG_PLATFORM=ppu \
# TOKENS=256,512,1024,2048,4096,8192 ITERS=20 \
# bash python/tutorials/tle/12-intra-node-rs-mhc-prenorm-big-ag.sh

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec torchrun \
    --nproc-per-node="${NPROC_PER_NODE:-8}" \
    --nnodes=1 \
    --node-rank=0 \
    --master-addr="${MASTER_ADDR:-localhost}" \
    --master-port="${MASTER_PORT:-29501}" \
    "$script_dir/12-intra-node-rs-mhc-prenorm-big-ag.py" "$@"
