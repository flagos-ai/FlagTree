#!/bin/bash
# Source this to set up the Hexagon cDSP environment. Toolchain and FastRPC files live in ~/armfm.

export CLIKE_HEXAGON_ROOT=${CLIKE_HEXAGON_ROOT:-$HOME/armfm}
export HEXAGON_TOOLS_ROOT=${HEXAGON_TOOLS_ROOT:-$CLIKE_HEXAGON_ROOT/tools}
export HEXAGON_SDK_ROOT=${HEXAGON_SDK_ROOT:-$HOME/armloop/sdk}
export FLAGMEGA_HEXAGON_HOST_LIBRARY=${FLAGMEGA_HEXAGON_HOST_LIBRARY:-$CLIKE_HEXAGON_ROOT/run/libflagmega_hexagon_host.so}
export ADSP_LIBRARY_PATH=${ADSP_LIBRARY_PATH:-$CLIKE_HEXAGON_ROOT/rfsa;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/vendor/dsp}

# Run one DSP job, serialized with the board's other DSP jobs and at least 35 s after the previous one.
clike_hexagon_run() {
    local lock=/tmp/qwen3-q35-8550.lock stamp=/tmp/qwen3-q35-8550.last_dsp wait rc
    exec 9>"$lock"
    flock 9
    wait=$((35 - ($(date +%s) - $(cat "$stamp" 2>/dev/null || echo 0))))
    if [ "$wait" -gt 0 ]; then sleep "$wait"; fi
    rc=0
    python3 "$@" 9>&- || rc=$?
    date +%s > "$stamp"
    exec 9>&-
    return "$rc"
}
