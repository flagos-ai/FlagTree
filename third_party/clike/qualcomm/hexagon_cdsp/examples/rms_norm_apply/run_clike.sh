#!/bin/bash
# Compile kernel.py with clike and run it on the QCS8550 board.
set -e
cd "$(dirname "$0")"
HERE=$(pwd)
source "$HERE/../../runtime/env.sh"

clike_hexagon_run "$HERE/run_clike.py" "$@"
