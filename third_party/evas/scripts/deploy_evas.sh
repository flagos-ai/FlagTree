#!/usr/bin/env bash
# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: deploy_evas.sh --sdk-root DIR [options]

Install only a FlagTree wheel into an existing SDK virtual environment.
Prepare the bundled EVAS SDK and its Python dependencies before running this
script.

  --sdk-root DIR        Extracted EVAS SDK with base_env/ and application/.
  --venv DIR            Existing SDK venv; default: $PWD/.flagtree/sdk/venv.
  --wheel FILE          Local FlagTree wheel (required unless --check).
  --fc-bin DIR          Explicit fc-opt/fc-translate pair; default: SDK EPU tools.
                        Skips the epu Python package requirement when set.
  --check               Check an existing installation without installing a wheel.
  --help                Show this help.

Wheel installation uses --no-index --no-deps and does not install SDK packages.
Both modes compile a temporary host link probe; no device kernel is run.
Build wheels or editable installations with build_flagtree_evas.sh.
EVAS_GCC_INSTALL_DIR is freely configured by the user when needed with no
automatic detection.
EOF
}

die() { printf '[evas-deploy] ERROR: %s\n' "$*" >&2; exit 1; }
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SDK_ROOT="" VENV_DIR="" FLAGTREE_WHEEL="" FC_BIN="" CHECK_ONLY=0
while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --check) CHECK_ONLY=1; shift ;;
    --sdk-root|--venv|--wheel|--fc-bin)
      [[ "$#" -ge 2 && -n "$2" && "$2" != --* ]] || die "$1 requires a value"
      case "$1" in
        --sdk-root) SDK_ROOT="$2" ;;
        --venv) VENV_DIR="$2" ;;
        --wheel) FLAGTREE_WHEEL="$2" ;;
        --fc-bin) FC_BIN="$2" ;;
      esac
      shift 2 ;;
    *) die "Unknown option: $1" ;;
  esac
done
if [[ -z "$VENV_DIR" ]]; then
  VENV_DIR="${PWD}/.flagtree/sdk/venv"
fi
[[ -d "$SDK_ROOT" ]] || die "--sdk-root must name an extracted SDK directory"
[[ "$CHECK_ONLY" == 0 || -z "$FLAGTREE_WHEEL" ]] || die "--check and --wheel cannot be combined"
if [[ "$CHECK_ONLY" == 0 ]]; then
  [[ -f "$FLAGTREE_WHEEL" && "$FLAGTREE_WHEEL" == *.whl ]] || die "--wheel requires a local FlagTree wheel"
fi
source "$SCRIPT_DIR/env_evas.sh" "$SDK_ROOT" "$VENV_DIR" "$FC_BIN"
SDK_ROOT="$EVAS_SDK_ROOT"
if [[ -n "$FC_BIN" ]]; then
  FC_BIN="$(cd -- "$FC_BIN" && pwd -P)"
fi
PYTHON_BIN="$VIRTUAL_ENV/bin/python"
# Validate package metadata before pip can replace an existing installation.
"$PYTHON_BIN" -I - "$FLAGTREE_WHEEL" "$FC_BIN" <<'PY'
from email.parser import Parser
import importlib.metadata as metadata
import sys
import zipfile

wheel_path, fc_bin = sys.argv[1], sys.argv[2]
if wheel_path:
    try:
        with zipfile.ZipFile(wheel_path) as wheel:
            names = set(wheel.namelist())
            entries = [name for name in names if name.endswith(".dist-info/METADATA")]
            if len(entries) != 1 or Parser().parsestr(wheel.read(entries[0]).decode()).get("Name", "").lower() != "flagtree":
                raise SystemExit("--wheel must be a FlagTree wheel; install SDK packages using the SDK flow")
            required = (
                "triton/FLAGTREE_BACKEND",
                "triton/_C/libtriton.so",
                "triton/backends/evas/compiler.py",
                "triton/backends/evas/driver.py",
                "triton/backends/evas/LICENSE.FLIR",
                "triton/language/extra/evas/__init__.py",
            )
            missing = [name for name in required if name not in names]
            if missing:
                raise SystemExit(
                    "--wheel must contain the EVAS backend, marker, language extension, license and native libtriton "
                    f"(missing: {', '.join(missing)})"
                )
            marker = wheel.read("triton/FLAGTREE_BACKEND").decode().strip()
            if marker != "evas":
                raise SystemExit(f"--wheel FLAGTREE_BACKEND must be 'evas', found {marker!r}")
    except (OSError, zipfile.BadZipFile, UnicodeDecodeError) as error:
        raise SystemExit(f"Invalid FlagTree wheel: {error}") from error
try:
    metadata.distribution("triton")
except metadata.PackageNotFoundError:
    pass
else:
    raise SystemExit("A separate triton distribution is installed. Use a clean venv for FlagTree.")
required_pkgs = ["torch", "torch-lpu"] + ([] if fc_bin else ["epu"])
for name in required_pkgs:
    try:
        metadata.version(name)
    except metadata.PackageNotFoundError:
        raise SystemExit(f"Missing SDK package: {name}; install it using the SDK flow") from None
PY
if [[ "$CHECK_ONLY" == 0 ]]; then
  "$PYTHON_BIN" -I -m pip install --no-index --no-deps --force-reinstall "$FLAGTREE_WHEEL"
fi

"$PYTHON_BIN" -I - <<'PY'
import importlib.metadata as metadata
import pathlib
import subprocess
import tempfile

import torch
import torch_lpu  # noqa: F401
import triton
from triton._C import libtriton
from triton._flagtree_backend import FLAGTREE_BACKEND
from triton.backends import get_backend
from triton.backends.compiler import GPUTarget
from triton.backends.evas import compiler, driver, launcher, utils
import triton.language.extra.evas  # noqa: F401

if not torch._C._GLIBCXX_USE_CXX11_ABI:
    raise SystemExit("PyTorch C++11 ABI is required for torch_lpu")
if FLAGTREE_BACKEND != "evas":
    raise SystemExit(f"Installed triton/FLAGTREE_BACKEND must be 'evas', found {FLAGTREE_BACKEND!r}")
if not hasattr(libtriton, "evas") or not libtriton.evas.is_evas_available():
    raise SystemExit("libtriton was built without EVAS bindings")
expected_target = GPUTarget("evaca", "epoch100", 0)
active_driver = driver.EvasDriver()
if not active_driver.is_active():
    raise SystemExit("EvasDriver is not active")
target = active_driver.get_current_target()
if target != expected_target:
    raise SystemExit(f"Unexpected EVAS target: {target!r} (expected {expected_target!r})")
if get_backend(target).compiler is not compiler.EvasBackend:
    raise SystemExit(f"Target {target!r} did not route to EvasBackend")
tools = compiler.sdk_compiler_paths()
help_output = subprocess.check_output([tools[0], "--help"], text=True)
if "--evofc-flagtree-evas-codegen-pipeline" not in help_output:
    raise SystemExit("fc-opt is missing the FlagTree codegen pipeline")
include = pathlib.Path(utils.get_py_include_dir()) / "Python.h"
if not include.is_file():
    raise SystemExit(f"Missing Python development header: {include}")
with tempfile.TemporaryDirectory(prefix="evas-host-check-") as directory:
    source = pathlib.Path(directory) / "probe.cc"
    source.write_text('#include <Python.h>\n#include <hpe.h>\n'
                      'extern "C" int evas_probe() { return (int)evDeviceSynchronize(); }\n')
    library = source.with_suffix(".so")
    command = launcher.compile_mod_command(str(source), str(library))
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env=utils.sdk_environment(command[0]))
    if result.returncode:
        raise SystemExit("evcc host link check failed:\n" + result.stdout)
    if not library.is_file() or not library.read_bytes().startswith(b"\x7fELF"):
        raise SystemExit("evcc host link check did not produce an ELF shared library")
print(f"[evas-deploy] FlagTree {metadata.version('flagtree')}: {triton.__file__}")
print(f"[evas-deploy] Target: {target}")
print(f"[evas-deploy] SDK compilers: {tools[0]}, {tools[1]}")
print("[evas-deploy] Imports, target routing, SDK compiler registration and host launcher linking passed. No device kernel was run.")
PY
printf '[evas-deploy] For each Bash session: source %q %q %q' "$SCRIPT_DIR/env_evas.sh" "$SDK_ROOT" "$VIRTUAL_ENV"
[[ -z "$FC_BIN" ]] || printf ' %q' "$FC_BIN"
printf '\n'
