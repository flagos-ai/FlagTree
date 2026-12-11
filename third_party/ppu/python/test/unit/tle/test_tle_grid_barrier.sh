#!/bin/bash
# PPU TLE grid / grid_axis barrier runtime test.
#
#   PYTHON_BIN=/path/to/venv/bin/python CUDA_VISIBLE_DEVICES=1 \
#       bash test_tle_grid_barrier.sh
#
# Grid barriers are intra-GPU CTA barriers; no torchrun/FlagCX communicator is
# required.  RUN_TIMEOUT turns an unexpected lost arrival into a wall-clock
# failure instead of an indefinitely blocked job.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-python3}"
run_timeout="${RUN_TIMEOUT:-900}"

exec timeout "${run_timeout}" "${python_bin}" -m pytest -q -p no:warnings \
    "${script_dir}/test_tle_grid_barrier.py"
