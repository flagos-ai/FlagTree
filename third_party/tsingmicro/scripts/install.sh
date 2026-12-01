#!/bin/bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/env.sh
source "$script_dir/lib/env.sh"

use_venv=ON
[ "${1:-}" = "no_venv" ] && use_venv=OFF

# The venv lives outside the checkout: /opt/venv-3.<minor> by default, or
# whatever TSM_VENV_DIR points at. This is the only script that creates one.
venv_dir=""
if [ "$use_venv" = "ON" ]; then
    venv_dir="$(tsm_venv_dir || true)"
    if [ -z "$venv_dir" ]; then
        base_python="$(command -v "python3.$TSM_PY_MINOR" || true)"
        if [ -z "$base_python" ]; then
            echo "error: python3.$TSM_PY_MINOR not found; cannot create a venv" >&2
            exit 1
        fi
        for candidate in "${TSM_VENV_DIR:-}" "/opt/venv-3.$TSM_PY_MINOR" \
                         "$WORKSPACE/venv-3.$TSM_PY_MINOR"; do
            [ -n "$candidate" ] || continue
            [ -w "$(dirname "$candidate")" ] || continue
            venv_dir="$candidate"
            break
        done
        if [ -z "$venv_dir" ]; then
            echo "error: no writable location for a venv (set TSM_VENV_DIR)" >&2
            exit 1
        fi
        echo "[env] creating $venv_dir with $base_python"
        "$base_python" -m venv "$venv_dir"
    fi
    PYTHON="$venv_dir/bin/python3"
    export PYTHON
    echo "[env] using $PYTHON"
fi

tsm_setup_proxy

for _tool in git ccache; do
    command -v "$_tool" >/dev/null 2>&1 || \
        echo "warning: $_tool not found; install it if the build needs it" >&2
done
command -v ld.lld >/dev/null 2>&1 || \
    echo "warning: ld.lld not found; point LLVM_SYSPATH at an LLVM that provides lld" >&2

triton_origin_req="$PROJECT_DIR/python/requirements.txt"
[ -f "$triton_origin_req" ] || triton_origin_req="$script_dir/requirements.txt"
[ -f "$triton_origin_req" ] || { echo "error: cannot find requirements.txt" >&2; exit 1; }

"$PYTHON" -m pip install -r "$triton_origin_req"
"$PYTHON" -m pip install -r "$script_dir/requirements_ts.txt"

# torch_txda is built against a specific torch ABI; validate the pair when it is
# present instead of relying on a hardcoded version alone.
if "$PYTHON" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('torch_txda') else 1)"; then
    if ! "$PYTHON" -c "import torch, torch_txda, torch.txda; assert torch.txda.is_available()"; then
        echo "error: torch_txda is not compatible with the installed torch" >&2
        "$PYTHON" -c "import torch; print('installed torch', torch.__version__)" >&2 || true
        exit 1
    fi
else
    echo "note: torch_txda is not installed; install it before running Triton" >&2
fi
