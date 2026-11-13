#!/usr/bin/env bash
# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: build_flagtree_evas.sh [--wheel|--editable|--check]

Build the in-tree FlagTree Triton with the EVAS backend (Python 3.10-3.14;
match the target bundled EVAS SDK Python ABI when building release wheels).
  --wheel     Build a Release wheel without debug information or diagnostic plugins
              in WHEEL_DIR (default: <FlagTree>/dist). CLI tools remain outside the wheel.
  --editable  Build and install into the selected Python environment.
  --check     Check sources and build prerequisites without building/downloading.
  --help      Show this help.

Environment:
  PYTHON                Python 3.10-3.14 executable (default: python3 from PATH).
  MAX_JOBS              Parallel build jobs (default: 8).
  WHEEL_DIR             Wheel output directory, relative to the FlagTree root.
  LLVM_SYSPATH          Optional compatible LLVM/MLIR development installation.
  USE_FLIR              OFF to use an already prepared third_party/flir checkout.
  TRITON_BUILD_DIR      Optional CMake build directory, handled by FlagTree.
  TRITON_OFFLINE_BUILD  Use FlagTree's offline dependency resolution.
  TRITON_APPEND_CMAKE_ARGS  Additional options passed through by setup.py;
                           explicit options override the wheel's Release default.

Requires EVAS sources under third_party/evas, including CMakeLists.txt,
backend/, include/, lib/, bin/ and language/. This script does not apply
patches or install the SDK.
The common FlagTree setup.py resolves LLVM. Offline builds also require any
backend source dependencies to be available according to the backend CMake rules.

Example (from the FlagTree root):
  python3.10 -m venv .venv
  source .venv/bin/activate
  python -m pip install -r python/requirements.txt pybind11-stubgen
  bash third_party/evas/scripts/build_flagtree_evas.sh --wheel

The wheel includes libtriton, Python modules, FLAGTREE_BACKEND and licenses.
EVAS setup excludes diagnostic plugins and triton-opt from wheels and retains
their development build outputs. Debug information is stripped only from wheel
copies of shared libraries; the original build outputs retain their symbols for
development.
Both wheel and editable builds produce the standalone triton-opt CLI under
<build-dir>/bin without enabling NVIDIA/AMD codegen backends:
  export PATH=<build-dir>/bin:$PATH

SDK/evofc environment setup and device execution are separate runtime steps.
EOF
}

die() {
  printf '[evas-build] ERROR: %s\n' "$*" >&2
  exit 1
}

MODE="${1:---wheel}"
[[ "$#" -le 1 ]] || die "Choose one mode: --wheel, --editable or --check."
if [[ "$MODE" == "--help" || "$MODE" == "-h" ]]; then
  usage
  exit 0
fi
case "$MODE" in
  --wheel|--editable|--check) ;;
  *) die "Unknown option: $MODE. Use --help for usage." ;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
FLAGTREE_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
cd "$FLAGTREE_ROOT"

PYTHON_BIN="$(command -v "${PYTHON:-python3}")" || die "Python executable not found: ${PYTHON:-python3}"
export FLAGTREE_BACKEND=evas
export TRITON_BUILD_PROTON="${TRITON_BUILD_PROTON:-OFF}"
export MAX_JOBS="${MAX_JOBS:-8}"
[[ "$MAX_JOBS" =~ ^[1-9][0-9]*$ ]] || die "MAX_JOBS must be a positive integer."
case "${TRITON_OFFLINE_BUILD:-}" in
  [Oo][Nn]|1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss]|[Yy])
    export TRITON_OFFLINE_BUILD=ON
    ;;
esac

"$PYTHON_BIN" - <<'PY'
import sys

if not ((3, 10) <= sys.version_info[:2] <= (3, 14)):
    raise SystemExit(
        f"[evas-build] Python 3.10-3.14 is required; found {sys.version.split()[0]} ({sys.executable})."
    )
PY

for source_path in CMakeLists.txt backend/compiler.py backend/driver.py triton_evas.cc \
                   include lib bin/CMakeLists.txt bin/triton-opt.cpp language; do
  [[ -e "third_party/evas/${source_path}" ]] || \
    die "Missing EVAS source: third_party/evas/${source_path}."
done
for tool in cmake ninja git; do
  command -v "$tool" >/dev/null || die "Missing build tool: $tool. Install Git and the tools from python/requirements.txt."
done
if [[ "$MODE" != "--editable" ]]; then
  command -v strip >/dev/null || die "Missing strip. Install the host binutils package."
fi

"$PYTHON_BIN" - "$MODE" <<'PY'
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import sys

required = ("pip", "setuptools", "wheel", "pybind11", "pybind11_stubgen")
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit("[evas-build] Missing Python build dependencies: " + ", ".join(missing) +
                     ". Install python/requirements.txt and pybind11-stubgen.")

offline = (os.environ.get("TRITON_OFFLINE_BUILD", "").upper() in ("ON", "1", "TRUE", "YES", "Y")
           or bool(os.environ.get("FLAGTREE_OFFLINE_BUILD_DIR")))
flir_root = Path("third_party/flir")
if all((flir_root / name).is_file() for name in ("CMakeLists.txt", "LICENSE")):
    print(f"[evas-build] FLIR: {flir_root.resolve()}")
elif flir_root.exists() or offline or sys.argv[1] == "--check" or os.environ.get("USE_FLIR", "ON") != "ON":
    raise SystemExit(f"[evas-build] FLIR requires CMakeLists.txt and LICENSE in {flir_root}. "
                     "Prepare the FLIR revision registered "
                     "in python/setup_tools/utils/__init__.py, or use the setup downloader with USE_FLIR=ON "
                     "in an online build when third_party/flir is absent.")
else:
    print("[evas-build] FlagTree setup will obtain the pinned public FLIR checkout.")

try:
    importlib.metadata.version("mlir")
    has_mlir_wheel = True
except importlib.metadata.PackageNotFoundError:
    has_mlir_wheel = False
llvm_envs = [name for name in ("LLVM_SYSPATH", "LLVM_INCLUDE_DIRS", "LLVM_LIBRARY_DIR") if name in os.environ]
if has_mlir_wheel and llvm_envs and not os.environ.get("USE_FLAGTREE_MLIR_BUILD"):
    raise SystemExit("[evas-build] Choose the mlir wheel or explicit LLVM paths, as required by FlagTree setup.py.")
llvm_root = os.environ.get("LLVM_SYSPATH")
if has_mlir_wheel:
    print("[evas-build] LLVM/MLIR: installed mlir wheel (resolved by FlagTree setup.py)")
elif llvm_root:
    for relative in ("bin/mlir-tblgen", "lib/cmake/llvm/LLVMConfig.cmake", "lib/cmake/mlir/MLIRConfig.cmake"):
        if not (Path(llvm_root) / relative).is_file():
            raise SystemExit(f"[evas-build] LLVM_SYSPATH is missing {relative}: {llvm_root}")
    print(f"[evas-build] LLVM/MLIR: {llvm_root}")
elif offline:
    raise SystemExit("[evas-build] Offline build requires LLVM_SYSPATH or a compatible mlir wheel.")
else:
    print("[evas-build] LLVM/MLIR: common FlagTree cache/download, using cmake/llvm-hash.txt")
print(f"[evas-build] Python: {sys.executable}")
PY

if [[ "$MODE" == "--check" ]]; then
  printf '[evas-build] Source and prerequisite checks passed; compilation was not run.\n'
elif [[ "$MODE" == "--editable" ]]; then
  "$PYTHON_BIN" -m pip install --editable . --no-build-isolation --no-deps --verbose
else
  export TRITON_APPEND_CMAKE_ARGS="-DCMAKE_BUILD_TYPE=Release ${TRITON_APPEND_CMAKE_ARGS:-}"
  wheel_stage="$(mktemp -d)"
  output_stage=""
  trap 'rm -rf -- "$wheel_stage"; if [[ -n "$output_stage" ]]; then rm -rf -- "$output_stage"; fi' EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  "$PYTHON_BIN" -m pip wheel . --no-build-isolation --no-deps --verbose --wheel-dir "$wheel_stage/wheel"
  shopt -s nullglob
  wheels=("$wheel_stage"/wheel/*.whl)
  [[ "${#wheels[@]}" == 1 ]] || die "Expected exactly one built wheel; found ${#wheels[@]}."
  "$PYTHON_BIN" -m wheel unpack "${wheels[0]}" --dest "$wheel_stage/unpacked"
  unpacked=("$wheel_stage"/unpacked/*)
  [[ "${#unpacked[@]}" == 1 && -d "${unpacked[0]}" ]] || die "Expected one unpacked wheel directory."
  # A file list keeps find failures visible to set -e, unlike process substitution.
  find "${unpacked[0]}" -type f \( -name '*.so' -o -name '*.so.*' \) -print0 > "$wheel_stage/libraries"
  while IFS= read -r -d '' library; do
    strip --strip-debug "$library"
  done < "$wheel_stage/libraries"
  mkdir -- "$wheel_stage/repacked"
  "$PYTHON_BIN" -m wheel pack "${unpacked[0]}" --dest-dir "$wheel_stage/repacked"
  repacked=("$wheel_stage"/repacked/*.whl)
  [[ "${#repacked[@]}" == 1 ]] || die "Expected exactly one repacked wheel."
  wheel_output="${WHEEL_DIR:-${FLAGTREE_ROOT}/dist}"
  mkdir -p -- "$wheel_output"
  # Copy on the destination filesystem, then publish with a single rename.
  output_stage="$(mktemp -d -- "$wheel_output/.evas-wheel-XXXXXXXX")"
  cp -- "${repacked[0]}" "$output_stage/"
  mv -fT -- "$output_stage/${repacked[0]##*/}" "$wheel_output/${repacked[0]##*/}"
  printf '[evas-build] Wheel: %s/%s\n' "$wheel_output" "${repacked[0]##*/}"
fi
