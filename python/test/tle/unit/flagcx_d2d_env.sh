# Sourced by the D2D launchers. Only MUSA treats FLAGCX_PATH as a module alias.
flagcx_lib_dir="${FLAGCX_PATH:+$FLAGCX_PATH/lib}"
if [ "${FLAGTREE_BACKEND:-}" = "mthreads" ]; then
    # MUSA requires runtime handles for a constexpr DistributedRtContext.
    export FLAGTREE_LITE_DIST="${FLAGTREE_LITE_DIST:-1}"
    flagcx_lib_dir="${FLAGCX_MODULE_PATH:-${FLAGCX_PATH:-}}"
    if [ -n "${FLAGCX_LIB_PATH:-}" ]; then
        flagcx_lib_dir="$FLAGCX_LIB_PATH"
        if [ ! -d "$flagcx_lib_dir" ]; then
            flagcx_lib_dir="$(dirname "$flagcx_lib_dir")"
        fi
    elif [ -n "$flagcx_lib_dir" ] && [ -d "$flagcx_lib_dir/lib" ]; then
        flagcx_lib_dir="$flagcx_lib_dir/lib"
    fi
fi
if [ -n "$flagcx_lib_dir" ]; then
    export LD_LIBRARY_PATH="$flagcx_lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
unset flagcx_lib_dir

# Direct peer pointers require a local mapping, including for non-VMM IPC.
export FLAGCX_P2P_DISABLE="${FLAGCX_P2P_DISABLE:-0}"
