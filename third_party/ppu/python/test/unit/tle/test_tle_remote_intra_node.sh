#!/bin/bash
# Multi-rank intra-node tle.remote check for the PPU backend.
#
#   PYTHON_BIN=/path/to/venv/bin/python NPROC_PER_NODE=2 \
#       bash test_tle_remote_intra_node.sh
#
# Thin wrapper over run_tle_distributed.sh; see that script for the common
# FlagCX environment and torchrun options.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${MASTER_PORT:=29641}"
export MASTER_PORT

exec bash "${script_dir}/run_tle_distributed.sh" \
    "${script_dir}/test_tle_remote_intra_node.py"
