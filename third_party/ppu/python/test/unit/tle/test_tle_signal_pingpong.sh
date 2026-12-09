#!/bin/bash
# Device-side signal/wait ping-pong test for the PPU backend.
#
#   PYTHON_BIN=/path/to/venv/bin/python NPROC_PER_NODE=2 \
#       bash test_tle_signal_pingpong.sh
#
# RUN_TIMEOUT turns a lost signal into a wall-clock failure instead of an
# indefinitely blocked job.  Thin wrapper over run_tle_distributed.sh.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${MASTER_PORT:=29661}"
: "${RUN_TIMEOUT:=900}"
export MASTER_PORT RUN_TIMEOUT

exec bash "${script_dir}/run_tle_distributed.sh" \
    "${script_dir}/test_tle_signal_pingpong.py"
