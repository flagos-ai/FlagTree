#!/bin/bash
# Build the standalone Python extension `_triton_specialize` (JIT-cache proxy +
# native specialization helpers) without modifying the Triton source tree or
# recompiling libtriton.so.
#
# Usage: build_triton_specialize.sh [output_dir]
#   output_dir defaults to <kurama>/build/lib, or $1 when given.
#
# One extension is built per Python ABI. By default the interpreters listed in
# $TRITON_SPECIALIZE_PYTHONS are used (or $PYTHON when explicitly set, for a
# single-ABI build), falling back to every supported interpreter found on PATH.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$(cd "$HERE/../.." && pwd)/build/lib}"
mkdir -p "$OUT"

if [ -n "${TRITON_SPECIALIZE_PYTHONS:-}" ]; then
  PY_LIST="$TRITON_SPECIALIZE_PYTHONS"
elif [ -n "${PYTHON:-}" ]; then
  PY_LIST="$PYTHON"
else
  PY_LIST="python3.9 python3.10 python3.11 python3.12"
fi

CXX="${CXX:-g++}"
BUILT=0
for PY_BIN in $PY_LIST; do
  if ! command -v "$PY_BIN" >/dev/null 2>&1; then
    echo "skip $PY_BIN: interpreter not found" >&2
    continue
  fi
  PYINC=$("$PY_BIN" -c "import sysconfig; print(sysconfig.get_path('include'))")
  if ! PBINC=$("$PY_BIN" -c "import pybind11; print(pybind11.get_include())" 2>/dev/null); then
    echo "skip $PY_BIN: pybind11 not available" >&2
    continue
  fi
  EXT=$("$PY_BIN" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
  SO="$OUT/_triton_specialize$EXT"
  "$CXX" -O3 -shared -fPIC -std=c++17 -I"$PYINC" -I"$PBINC" \
    "$HERE/specialize_standalone.cc" "$HERE/specialize_module.cc" \
    -o "$SO"
  echo "built $SO"
  BUILT=$((BUILT + 1))
done

if [ "$BUILT" -eq 0 ]; then
  echo "error: no _triton_specialize extension was built" >&2
  exit 1
fi
