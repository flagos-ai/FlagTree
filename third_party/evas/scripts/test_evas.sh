#!/usr/bin/env bash
# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: test_evas.sh [MODE] [options] [-- <extra-pytest-args...>]

Run EVAS backend CI and local regression suites from the FlagTree root.

Modes (choose at most one; default: --host):
  --host                Run full host frontend/runtime/CLI/packaging regression
                        (MLIR lit + full host pytest; ignores EVAS_SDK_ROOT).
  --standalone          Run lightweight runtime + packaging pytest only
                        (no Triton build, no LLVM tools, no SDK required).
  --lit                 Run MLIR lit tests only (Dialect/Conversion/Transform/FLIR).
  --sdk                 Run real EVAS SDK ELF compilation tests (fails if any
                        SDK test is skipped or uncollected).
  --all                 Run --host followed by --sdk.
  --help, -h            Show this help.

Options:
  --build-dir DIR       CMake build directory containing bin/triton-opt and
                        third_party/evas/test (default: TRITON_BUILD_DIR or the
                        unique build/cmake.* directory under FlagTree).
  --llvm-dir DIR        LLVM/MLIR install directory for FileCheck/mlir-opt/llc
                        (default: LLVM_SYSPATH or CMakeCache.txt in build-dir).
  --python BIN          Python executable (default: PYTHON, $VIRTUAL_ENV/bin/python,
                        or python3).
  --rebuild             Incrementally build triton-opt and triton before testing.
  --sdk-root DIR        Extracted EVAS SDK root for --sdk/--all (default: EVAS_SDK_ROOT).
  --venv DIR            Activate an existing SDK venv via env_evas.sh for --sdk/--all.
  --fc-bin DIR          Explicit directory containing fc-opt and fc-translate.
  --gcc-install-dir DIR Explicit host GCC install directory (sets EVAS_GCC_INSTALL_DIR).
  --junit-dir DIR       Write JUnit XML reports (lit.xml, pytest-*.xml) into DIR.
  --allow-skips         Do not fail --sdk mode if any collected test is skipped.

Environment:
  PYTHON, TRITON_BUILD_DIR, LLVM_SYSPATH, EVAS_SDK_ROOT, EVAS_GCC_INSTALL_DIR.

Examples:
  # Lightweight PR check (no build, no SDK)
  bash third_party/evas/scripts/test_evas.sh --standalone

  # Full host CI gate (auto-detects build/cmake.* and LLVM from CMakeCache)
  bash third_party/evas/scripts/test_evas.sh --host --rebuild --junit-dir reports/

  # Real SDK ELF compilation gate
  bash third_party/evas/scripts/test_evas.sh --sdk \
    --sdk-root /path/to/evas-sdk \
    --gcc-install-dir /usr/lib/gcc/x86_64-linux-gnu/8

  # Full CI gate with pytest filter forwarded after --
  bash third_party/evas/scripts/test_evas.sh --host -- -k matmul -v
EOF
}

die() {
  printf '[evas-test] ERROR: %s\n' "$*" >&2
  exit 1
}

log() {
  printf '[evas-test] %s\n' "$*"
}

require_value() {
  [[ "$#" -ge 2 && -n "$2" && "$2" != --* ]] || die "$1 requires a value"
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
FLAGTREE_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd -P)"

MODE=""
BUILD_DIR="${TRITON_BUILD_DIR:-}"
LLVM_DIR="${LLVM_SYSPATH:-}"
PYTHON_BIN="${PYTHON:-}"
REBUILD=0
SDK_ROOT="${EVAS_SDK_ROOT:-}"
SDK_VENV=""
FC_BIN=""
GCC_INSTALL_DIR="${EVAS_GCC_INSTALL_DIR:-}"
JUNIT_DIR=""
ALLOW_SKIPS=0
EXTRA_PYTEST_ARGS=()

set_mode() {
  [[ -z "$MODE" ]] || die "Choose only one mode (already set: $MODE, got: $1)."
  MODE="$1"
}

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --host|--standalone|--lit|--sdk|--all)
      set_mode "$1"
      shift ;;
    --rebuild)
      REBUILD=1
      shift ;;
    --allow-skips)
      ALLOW_SKIPS=1
      shift ;;
    --build-dir|--llvm-dir|--python|--sdk-root|--venv|--fc-bin|--gcc-install-dir|--junit-dir)
      require_value "$@"
      case "$1" in
        --build-dir) BUILD_DIR="$2" ;;
        --llvm-dir) LLVM_DIR="$2" ;;
        --python) PYTHON_BIN="$2" ;;
        --sdk-root) SDK_ROOT="$2" ;;
        --venv) SDK_VENV="$2" ;;
        --fc-bin) FC_BIN="$2" ;;
        --gcc-install-dir) GCC_INSTALL_DIR="$2" ;;
        --junit-dir) JUNIT_DIR="$2" ;;
      esac
      shift 2 ;;
    --)
      shift
      EXTRA_PYTEST_ARGS=("$@")
      break ;;
    *)
      die "Unknown option: $1. Use --help for usage." ;;
  esac
done

MODE="${MODE:---host}"

resolve_python() {
  if [[ -n "$PYTHON_BIN" ]]; then
    PYTHON_BIN="$(command -v "$PYTHON_BIN")" || die "Python executable not found: $PYTHON_BIN"
  elif [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    PYTHON_BIN="${VIRTUAL_ENV}/bin/python"
  else
    PYTHON_BIN="$(command -v python3)" || die "python3 not found on PATH; pass --python BIN."
  fi
}

resolve_build_dir() {
  if [[ -z "$BUILD_DIR" ]]; then
    shopt -s nullglob
    local candidates=("$FLAGTREE_ROOT"/build/cmake.*)
    shopt -u nullglob
    if [[ "${#candidates[@]}" == 1 && -d "${candidates[0]}" ]]; then
      BUILD_DIR="${candidates[0]}"
    elif [[ "${#candidates[@]}" -gt 1 ]]; then
      die "Multiple build directories found under build/cmake.*; pass --build-dir DIR explicitly."
    else
      die "No build directory found under build/cmake.*; pass --build-dir DIR or build EVAS first."
    fi
  fi
  [[ -d "$BUILD_DIR" ]] || die "Build directory does not exist: $BUILD_DIR"
  BUILD_DIR="$(cd -- "$BUILD_DIR" && pwd -P)"
}

resolve_llvm_bin() {
  if [[ -n "$LLVM_DIR" ]]; then
    [[ -d "$LLVM_DIR/bin" ]] || die "LLVM directory is missing bin/: $LLVM_DIR"
    printf '%s' "$(cd -- "$LLVM_DIR/bin" && pwd -P)"
    return 0
  fi
  if [[ -n "$BUILD_DIR" && -f "$BUILD_DIR/CMakeCache.txt" ]]; then
    local val
    val="$(sed -n 's/^LLVM_TOOLS_BINARY_DIR:[^=]*=//p' "$BUILD_DIR/CMakeCache.txt" | head -n 1)"
    if [[ -n "$val" && -d "$val" ]]; then
      printf '%s' "$(cd -- "$val" && pwd -P)"
      return 0
    fi
    val="$(sed -n 's/^LLVM_SYSPATH:[^=]*=//p' "$BUILD_DIR/CMakeCache.txt" | head -n 1)"
    if [[ -n "$val" && -d "$val/bin" ]]; then
      printf '%s' "$(cd -- "$val/bin" && pwd -P)"
      return 0
    fi
    for key in LLVM_DIR MLIR_DIR; do
      val="$(sed -n "s/^${key}:[^=]*=//p" "$BUILD_DIR/CMakeCache.txt" | head -n 1)"
      if [[ -n "$val" && -d "$val/../../../bin" ]]; then
        printf '%s' "$(cd -- "$val/../../../bin" && pwd -P)"
        return 0
      fi
    done
  fi
  return 0
}

find_lit_cmd() {
  local py_dir
  py_dir="$(dirname -- "$PYTHON_BIN")"
  if [[ -x "$py_dir/lit" ]]; then
    printf '%s' "$py_dir/lit"
    return 0
  fi
  if command -v lit >/dev/null 2>&1; then
    command -v lit
    return 0
  fi
  return 1
}

run_rebuild() {
  [[ -n "$BUILD_DIR" ]] || resolve_build_dir
  log "Rebuilding triton-opt and triton in $BUILD_DIR ..."
  if [[ -f "$BUILD_DIR/build.ninja" ]] && command -v ninja >/dev/null 2>&1; then
    ninja -C "$BUILD_DIR" triton-opt triton
  else
    cmake --build "$BUILD_DIR" --target triton-opt triton
  fi
}

run_lit_suite() {
  resolve_build_dir
  [[ -x "$BUILD_DIR/bin/triton-opt" ]] || \
    die "Missing $BUILD_DIR/bin/triton-opt. Build EVAS or run with --rebuild."
  [[ -d "$BUILD_DIR/third_party/evas/test" ]] || \
    die "Missing lit test tree: $BUILD_DIR/third_party/evas/test (reconfigure the EVAS build directory)."

  local llvm_bin py_dir run_path lit_bin
  llvm_bin="$(resolve_llvm_bin)"
  py_dir="$(dirname -- "$PYTHON_BIN")"
  run_path="$BUILD_DIR/bin${llvm_bin:+:$llvm_bin}:$py_dir:$PATH"

  if ! PATH="$run_path" command -v FileCheck >/dev/null 2>&1; then
    die "FileCheck not found on PATH; pass --llvm-dir DIR pointing to your LLVM/MLIR installation."
  fi

  local -a lit_cmd
  if lit_bin="$(PATH="$run_path" find_lit_cmd)"; then
    lit_cmd=("$lit_bin")
  elif "$PYTHON_BIN" -c 'import lit' >/dev/null 2>&1; then
    lit_cmd=("$PYTHON_BIN" -m lit)
  else
    die "lit not found for $PYTHON_BIN; install lit (pip install lit)."
  fi

  local -a lit_args=(-sv)
  if [[ -n "$JUNIT_DIR" ]]; then
    mkdir -p -- "$JUNIT_DIR"
    lit_args+=(--xunit-xml-output "$JUNIT_DIR/lit.xml")
  fi
  lit_args+=("$BUILD_DIR/third_party/evas/test")

  log "Running MLIR lit suite ..."
  env -u EVAS_SDK_ROOT PATH="$run_path" "${lit_cmd[@]}" "${lit_args[@]}"
}

run_standalone_suite() {
  local -a pytest_args=(-q)
  if [[ -n "$JUNIT_DIR" ]]; then
    mkdir -p -- "$JUNIT_DIR"
    pytest_args+=("--junitxml=$JUNIT_DIR/pytest-standalone.xml")
  fi
  pytest_args+=(third_party/evas/test/python/runtime third_party/evas/test/packaging)
  if [[ "${#EXTRA_PYTEST_ARGS[@]}" -gt 0 ]]; then
    pytest_args+=("${EXTRA_PYTEST_ARGS[@]}")
  fi

  log "Running standalone runtime & packaging pytest suite (isolated, SDK-free) ..."
  (
    cd "$FLAGTREE_ROOT"
    env -u EVAS_SDK_ROOT \
      PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
      TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
      TRITON_KERNEL_DUMP=0 \
      "$PYTHON_BIN" -I -m pytest "${pytest_args[@]}"
  )
}

run_host_suite() {
  resolve_build_dir
  if [[ "$REBUILD" == 1 ]]; then
    run_rebuild
  fi
  run_lit_suite

  local llvm_bin py_dir run_path
  llvm_bin="$(resolve_llvm_bin)"
  py_dir="$(dirname -- "$PYTHON_BIN")"
  run_path="$BUILD_DIR/bin${llvm_bin:+:$llvm_bin}:$py_dir:$PATH"

  local -a pytest_args=(-q)
  if [[ -n "$JUNIT_DIR" ]]; then
    mkdir -p -- "$JUNIT_DIR"
    pytest_args+=("--junitxml=$JUNIT_DIR/pytest-host.xml")
  fi
  pytest_args+=(third_party/evas/test)
  if [[ "${#EXTRA_PYTEST_ARGS[@]}" -gt 0 ]]; then
    pytest_args+=("${EXTRA_PYTEST_ARGS[@]}")
  fi

  log "Running full host pytest suite (third_party/evas/test, SDK-free) ..."
  (
    cd "$FLAGTREE_ROOT"
    env -u EVAS_SDK_ROOT \
      TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
      TRITON_KERNEL_DUMP=0 \
      PATH="$run_path" \
      "$PYTHON_BIN" -m pytest "${pytest_args[@]}"
  )
}

run_sdk_suite() {
  [[ -n "$SDK_ROOT" ]] || die "--sdk requires --sdk-root DIR or EVAS_SDK_ROOT to be set."
  [[ -d "$SDK_ROOT" ]] || die "EVAS SDK directory does not exist: $SDK_ROOT"
  SDK_ROOT="$(cd -- "$SDK_ROOT" && pwd -P)"

  if [[ -n "$FC_BIN" ]]; then
    [[ -d "$FC_BIN" ]] || die "--fc-bin directory does not exist: $FC_BIN"
    FC_BIN="$(cd -- "$FC_BIN" && pwd -P)"
  fi

  local -a sdk_tests=()
  shopt -s nullglob
  local f
  for f in "$FLAGTREE_ROOT"/third_party/evas/test/python/compiler/test_sdk_*.py; do
    [[ "$(basename -- "$f")" == "test_sdk_compat.py" ]] && continue
    sdk_tests+=("${f#"$FLAGTREE_ROOT/"}")
  done
  shopt -u nullglob
  sdk_tests+=("third_party/evas/test/python/compiler/test_compiler.py::test_sdk_incbin_embeds_exact_aligned_constants_with_spaced_paths")
  [[ "${#sdk_tests[@]}" -gt 0 ]] || die "No real SDK test files discovered under third_party/evas/test/python/compiler/."

  local -a pytest_args=(-q)
  if [[ -n "$JUNIT_DIR" ]]; then
    mkdir -p -- "$JUNIT_DIR"
    pytest_args+=("--junitxml=$JUNIT_DIR/pytest-sdk.xml")
  fi
  pytest_args+=("${sdk_tests[@]}")
  if [[ "${#EXTRA_PYTEST_ARGS[@]}" -gt 0 ]]; then
    pytest_args+=("${EXTRA_PYTEST_ARGS[@]}")
  fi

  log "Running real EVAS SDK ELF compilation suite (SDK: $SDK_ROOT) ..."
  (
    cd "$FLAGTREE_ROOT"
    if [[ -n "$GCC_INSTALL_DIR" ]]; then
      export EVAS_GCC_INSTALL_DIR="$GCC_INSTALL_DIR"
    fi
    if [[ -n "$SDK_VENV" ]]; then
      source "$SCRIPT_DIR/env_evas.sh" "$SDK_ROOT" "$SDK_VENV" "$FC_BIN"
      PYTHON_BIN="$VIRTUAL_ENV/bin/python"
    else
      [[ -x "$SDK_ROOT/base_env/hgss/bin/evcc" ]] || die "Missing executable evcc under $SDK_ROOT/base_env/hgss/bin/evcc"
      export EVAS_SDK_ROOT="$SDK_ROOT"
      local extra_path=""
      [[ -n "$FC_BIN" ]] && extra_path="${FC_BIN}"
      [[ -n "$BUILD_DIR" && -d "$BUILD_DIR/bin" ]] && extra_path="${extra_path:+${extra_path}:}$BUILD_DIR/bin"
      local llvm_bin
      llvm_bin="$(resolve_llvm_bin)"
      [[ -n "$llvm_bin" ]] && extra_path="${extra_path:+${extra_path}:}$llvm_bin"
      extra_path="${extra_path:+${extra_path}:}$(dirname -- "$PYTHON_BIN"):$SDK_ROOT/base_env/hgss/bin"
      export PATH="${extra_path}:${PATH}"
    fi

    # Preflight: ensure EvoFC tools and EVAS bindings are resolvable before pytest.
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRITON_KERNEL_DUMP=0 "$PYTHON_BIN" - <<'PY'
from triton.backends.evas import compiler
fc_opt, fc_translate = compiler.sdk_compiler_paths()
print(f"[evas-test] SDK compilers: {fc_opt}, {fc_translate}")
PY

    TORCH_DEVICE_BACKEND_AUTOLOAD=0 TRITON_KERNEL_DUMP=0 "$PYTHON_BIN" - "$ALLOW_SKIPS" "${pytest_args[@]}" <<'PY'
import sys
import pytest

allow_skips = sys.argv[1] == "1"
args = sys.argv[2:]

class SdkGuardPlugin:
    def __init__(self):
        self.passed = 0
        self.skipped = 0

    def pytest_runtest_logreport(self, report):
        if report.when == "call" and report.passed:
            self.passed += 1
        elif report.skipped:
            self.skipped += 1

plugin = SdkGuardPlugin()
rc = pytest.main(args, plugins=[plugin])
if rc != 0:
    sys.exit(rc)
if plugin.passed == 0:
    raise SystemExit("[evas-test] ERROR: No SDK tests passed.")
if not allow_skips and plugin.skipped > 0:
    raise SystemExit(
        f"[evas-test] ERROR: {plugin.skipped} SDK test(s) were skipped; "
        "refusing to treat skipped SDK compilation tests as green "
        "(pass --allow-skips to override)."
    )
print(f"[evas-test] SDK guard passed: {plugin.passed} passed, {plugin.skipped} skipped.")
PY
  )
}

resolve_python
log "FlagTree root: $FLAGTREE_ROOT"
log "Python: $PYTHON_BIN"
log "Mode: $MODE"

case "$MODE" in
  --standalone)
    run_standalone_suite
    ;;
  --lit)
    if [[ "$REBUILD" == 1 ]]; then
      run_rebuild
    fi
    run_lit_suite
    ;;
  --host)
    run_host_suite
    ;;
  --sdk)
    if [[ "$REBUILD" == 1 ]]; then
      run_rebuild
    fi
    run_sdk_suite
    ;;
  --all)
    run_host_suite
    run_sdk_suite
    ;;
esac

log "Completed mode $MODE successfully."
