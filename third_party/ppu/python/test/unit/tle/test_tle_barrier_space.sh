#!/bin/bash
# Single-node multi-rank FlagCX space barrier test for the PPU backend.
#
#   PYTHON_BIN=/path/to/venv/bin/python NPROC_PER_NODE=2 \
#       CUDA_VISIBLE_DEVICES=1,3 bash test_tle_barrier_space.sh
#
# RUN_TIMEOUT turns a lost barrier into a wall-clock failure instead of an
# indefinitely blocked job.  Thin wrapper over run_tle_distributed.sh.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${MASTER_PORT:=29681}"
: "${RUN_TIMEOUT:=1800}"
export MASTER_PORT RUN_TIMEOUT

exec bash "${script_dir}/run_tle_distributed.sh" \
    "${script_dir}/test_tle_barrier_space.py"
