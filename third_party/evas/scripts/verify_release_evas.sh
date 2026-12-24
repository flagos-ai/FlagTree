#!/usr/bin/env bash
# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: verify_release_evas.sh (--wheel FILE | --build-wheel) [options]

Guard FlagTree EVAS wheel packaging and release quality before publication.

Verification stages:
  Stage 1 (always)   Static wheel audit:
                     - Validates wheel archive & every SHA256 digest in RECORD.
                     - Verifies METADATA Name=flagtree (and --expected-version).
                     - Verifies FLAGTREE_BACKEND=evas, LICENSE.FLIR, libtriton.so,
                       EVAS backend modules, language/extra/evas, and LICENSE.
                     - Verifies libtriton.so (and all packaged .so) are ELF files
                       stripped of DWARF debug info (.debug_info/.debug_line).
                     - Rejects leaked diagnostic plugins (triton/instrumentation/),
                       triton/spec/, nvidia/amd backends, and triton-opt binaries.
  Stage 2 (default)  Clean isolated install & out-of-tree frontend smoke test:
                     - Installs the wheel into a fresh isolated venv (--no-index --no-deps).
                     - Imports triton outside the source tree and confirms it loads
                       from the isolated venv (no source checkout leakage).
                     - Compiles TTIR (add.ttir) through the EVAS frontend pipeline
                       (to_ttsharedir=True) and verifies linalg.add / memref.copy output.
  Stage 3 (optional) Real SDK ELF compilation & deployment check (when --sdk-root is set):
                     - Compiles a Triton kernel end-to-end to a real RISC-V ELF using
                       the wheel installed in the isolated venv (fc-opt -> fc-translate
                       -> C++ adapter -> evcc).
                     - If --sdk-venv is also given with --deploy-to-sdk-venv or
                       --check-sdk-venv, delegates full runtime/host-link verification
                       to deploy_evas.sh.

Input mode (choose exactly one):
  --wheel FILE            Verify an existing local FlagTree EVAS wheel.
  --build-wheel           Build a Release wheel via build_flagtree_evas.sh --wheel
                          and verify the resulting artifact.

Options:
  --python BIN            Python executable for audit & isolated venv (default:
                          PYTHON, $VIRTUAL_ENV/bin/python, or python3).
  --expected-version VER  Require wheel METADATA Version to exactly equal VER.
  --wheel-dir DIR         Output directory for --build-wheel (default: temp dir
                          cleaned on exit, or WHEEL_DIR if set).
  --skip-frontend-smoke   Run Stage 1 static audit only (e.g., cross-ABI check).
  --sdk-root DIR          Enable Stage 3 real SDK ELF smoke compilation.
  --fc-bin DIR            Explicit directory containing fc-opt and fc-translate.
  --gcc-install-dir DIR   Explicit host GCC install directory (sets EVAS_GCC_INSTALL_DIR).
  --sdk-venv DIR          Existing SDK venv (supplies jax_plugins/epu if --fc-bin unset,
                          and target for --deploy-to-sdk-venv / --check-sdk-venv).
  --deploy-to-sdk-venv    Install the verified wheel into --sdk-venv via deploy_evas.sh.
  --check-sdk-venv        Run deploy_evas.sh --check against --sdk-venv (read-only).
  --help, -h              Show this help.

Examples:
  # Verify an existing wheel offline (no SDK required)
  bash third_party/evas/scripts/verify_release_evas.sh \
    --wheel dist/flagtree-0.7.0+evas3.6-cp310-cp310-linux_x86_64.whl \
    --expected-version 0.7.0+evas3.6

  # Build a Release wheel in an isolated build dir and verify it end-to-end
  TRITON_BUILD_DIR="$PWD/build-release" MAX_JOBS=8 \
    bash third_party/evas/scripts/verify_release_evas.sh \
    --build-wheel --wheel-dir dist/

  # Verify wheel including real SDK ELF compilation (does not mutate --sdk-venv)
  bash third_party/evas/scripts/verify_release_evas.sh \
    --wheel dist/flagtree-*.whl \
    --sdk-root /path/to/evas-sdk \
    --sdk-venv /path/to/sdk-venv
EOF
}

die() {
  printf '[evas-release] ERROR: %s\n' "$*" >&2
  exit 1
}

log() {
  printf '[evas-release] %s\n' "$*"
}

require_value() {
  [[ "$#" -ge 2 && -n "$2" && "$2" != --* ]] || die "$1 requires a value"
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
FLAGTREE_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd -P)"

WHEEL_PATH=""
BUILD_WHEEL=0
WHEEL_DIR_OPT="${WHEEL_DIR:-}"
PYTHON_BIN="${PYTHON:-}"
EXPECTED_VERSION=""
SKIP_FRONTEND_SMOKE=0
SDK_ROOT=""
FC_BIN=""
GCC_INSTALL_DIR="${EVAS_GCC_INSTALL_DIR:-}"
SDK_VENV=""
DEPLOY_TO_SDK_VENV=0
CHECK_SDK_VENV=0

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --help|-h) usage; exit 0 ;;
    --build-wheel) BUILD_WHEEL=1; shift ;;
    --skip-frontend-smoke) SKIP_FRONTEND_SMOKE=1; shift ;;
    --deploy-to-sdk-venv) DEPLOY_TO_SDK_VENV=1; shift ;;
    --check-sdk-venv) CHECK_SDK_VENV=1; shift ;;
    --wheel|--python|--expected-version|--wheel-dir|--sdk-root|--fc-bin|--gcc-install-dir|--sdk-venv)
      require_value "$@"
      case "$1" in
        --wheel) WHEEL_PATH="$2" ;;
        --python) PYTHON_BIN="$2" ;;
        --expected-version) EXPECTED_VERSION="$2" ;;
        --wheel-dir) WHEEL_DIR_OPT="$2" ;;
        --sdk-root) SDK_ROOT="$2" ;;
        --fc-bin) FC_BIN="$2" ;;
        --gcc-install-dir) GCC_INSTALL_DIR="$2" ;;
        --sdk-venv) SDK_VENV="$2" ;;
      esac
      shift 2 ;;
    *)
      die "Unknown option: $1. Use --help for usage." ;;
  esac
done

if [[ "$BUILD_WHEEL" == 1 && -n "$WHEEL_PATH" ]]; then
  die "--wheel and --build-wheel cannot be combined."
fi
if [[ "$BUILD_WHEEL" == 0 && -z "$WHEEL_PATH" ]]; then
  die "Specify either --wheel FILE or --build-wheel. Use --help for usage."
fi
if [[ "$DEPLOY_TO_SDK_VENV" == 1 && "$CHECK_SDK_VENV" == 1 ]]; then
  die "--deploy-to-sdk-venv and --check-sdk-venv cannot be combined."
fi
if [[ ( "$DEPLOY_TO_SDK_VENV" == 1 || "$CHECK_SDK_VENV" == 1 ) && ( -z "$SDK_ROOT" || -z "$SDK_VENV" ) ]]; then
  die "--deploy-to-sdk-venv and --check-sdk-venv require both --sdk-root and --sdk-venv."
fi
if [[ -n "$SDK_ROOT" && "$SKIP_FRONTEND_SMOKE" == 1 ]]; then
  die "--sdk-root cannot be combined with --skip-frontend-smoke."
fi

if [[ -n "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v "$PYTHON_BIN")" || die "Python executable not found: $PYTHON_BIN"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
  PYTHON_BIN="${VIRTUAL_ENV}/bin/python"
else
  PYTHON_BIN="$(command -v python3)" || die "python3 not found on PATH; pass --python BIN."
fi

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/evas-release-verify-XXXXXXXX")"
trap 'rm -rf -- "$WORK_DIR"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ "$BUILD_WHEEL" == 1 ]]; then
  local_wheel_dir="${WHEEL_DIR_OPT:-$WORK_DIR/dist}"
  mkdir -p -- "$local_wheel_dir"
  local_wheel_dir="$(cd -- "$local_wheel_dir" && pwd -P)"
  log "Building Release wheel via build_flagtree_evas.sh --wheel into $local_wheel_dir ..."
  PYTHON="$PYTHON_BIN" WHEEL_DIR="$local_wheel_dir" \
    bash "$SCRIPT_DIR/build_flagtree_evas.sh" --wheel
  shopt -s nullglob
  built_wheels=("$local_wheel_dir"/*.whl)
  shopt -u nullglob
  [[ "${#built_wheels[@]}" == 1 ]] || \
    die "Expected exactly one wheel in $local_wheel_dir; found ${#built_wheels[@]}."
  WHEEL_PATH="${built_wheels[0]}"
else
  [[ -f "$WHEEL_PATH" && "$WHEEL_PATH" == *.whl ]] || \
    die "--wheel must point to an existing .whl file: $WHEEL_PATH"
  WHEEL_PATH="$(cd -- "$(dirname -- "$WHEEL_PATH")" && pwd -P)/$(basename -- "$WHEEL_PATH")"
fi

log "Verifying wheel: $WHEEL_PATH"

# Stage 1: Static wheel audit (RECORD hashes, metadata, layout, stripping, exclusions).
log "Stage 1: Running static wheel audit ..."
FLIR_LICENSE_PATH=""
if [[ -f "$FLAGTREE_ROOT/third_party/flir/LICENSE" ]]; then
  FLIR_LICENSE_PATH="$FLAGTREE_ROOT/third_party/flir/LICENSE"
fi

"$PYTHON_BIN" - "$WHEEL_PATH" "$EXPECTED_VERSION" "$FLIR_LICENSE_PATH" <<'PY'
from email.parser import Parser
import hashlib
import base64
import csv
import io
from pathlib import Path
import struct
import sys
import zipfile

wheel_path = Path(sys.argv[1])
expected_version = sys.argv[2]
flir_license_path = Path(sys.argv[3]) if sys.argv[3] else None

def fail(message):
    raise SystemExit(f"[evas-release] ERROR: {message}")

def _elf_section_names(data):
    """Parse ELF32/ELF64 section names from .shstrtab; return None for minimal test stubs."""
    if len(data) < 52 or data[4] not in (1, 2) or data[5] not in (1, 2):
        return None
    is_64 = data[4] == 2
    if is_64 and len(data) < 64:
        return None
    endian = "<" if data[5] == 1 else ">"
    if is_64:
        shoff = struct.unpack_from(endian + "Q", data, 40)[0]
        shentsize, shnum, shstrndx = struct.unpack_from(endian + "HHH", data, 58)
        min_sh_size, off_idx, size_idx, link_idx, sz_fmt = 64, 24, 32, 40, "Q"
    else:
        shoff = struct.unpack_from(endian + "I", data, 32)[0]
        shentsize, shnum, shstrndx = struct.unpack_from(endian + "HHH", data, 46)
        min_sh_size, off_idx, size_idx, link_idx, sz_fmt = 40, 16, 20, 24, "I"
    if shoff == 0:
        return []
    if shentsize < min_sh_size or shoff + shentsize > len(data):
        return None
    if shnum == 0:
        shnum = struct.unpack_from(endian + sz_fmt, data, shoff + size_idx)[0]
    if shstrndx == 0xFFFF:
        shstrndx = struct.unpack_from(endian + "I", data, shoff + link_idx)[0]
    if shnum == 0 or shstrndx >= shnum or shoff + shnum * shentsize > len(data):
        return None
    shstr_hdr = shoff + shstrndx * shentsize
    str_off = struct.unpack_from(endian + sz_fmt, data, shstr_hdr + off_idx)[0]
    str_size = struct.unpack_from(endian + sz_fmt, data, shstr_hdr + size_idx)[0]
    if str_off + str_size > len(data):
        return None
    shstrtab = data[str_off : str_off + str_size]
    sec_names = []
    for idx in range(shnum):
        name_off = struct.unpack_from(endian + "I", data, shoff + idx * shentsize)[0]
        if name_off < len(shstrtab):
            end = shstrtab.find(b"\x00", name_off)
            raw = shstrtab[name_off:] if end == -1 else shstrtab[name_off:end]
            sec_names.append(raw.decode("utf-8", errors="replace"))
    return sec_names

try:
    archive = zipfile.ZipFile(wheel_path, "r")
except (OSError, zipfile.BadZipFile) as exc:
    fail(f"Invalid wheel archive {wheel_path}: {exc}")

with archive:
    names = archive.namelist()
    name_set = set(names)
    if len(names) != len(name_set):
        fail("Wheel contains duplicate archive entries.")

    metadata_entries = [n for n in names if n.endswith(".dist-info/METADATA")]
    record_entries = [n for n in names if n.endswith(".dist-info/RECORD")]
    wheel_entries = [n for n in names if n.endswith(".dist-info/WHEEL")]
    if len(metadata_entries) != 1 or len(record_entries) != 1 or len(wheel_entries) != 1:
        fail("Wheel must contain exactly one .dist-info/{METADATA,WHEEL,RECORD}.")

    metadata = Parser().parsestr(archive.read(metadata_entries[0]).decode("utf-8"))
    pkg_name = metadata.get("Name", "").strip()
    pkg_version = metadata.get("Version", "").strip()
    if pkg_name.lower() != "flagtree":
        fail(f"Expected wheel Name 'flagtree', found {pkg_name!r}.")
    if expected_version and pkg_version != expected_version:
        fail(f"Expected wheel Version {expected_version!r}, found {pkg_version!r}.")

    # Verify RECORD integrity against every file in the archive.
    record_name = record_entries[0]
    record_rows = {}
    for row in csv.reader(io.StringIO(archive.read(record_name).decode("utf-8"))):
        if not row:
            continue
        if len(row) != 3:
            fail(f"Malformed RECORD row: {row!r}")
        entry, digest, size = row
        if entry in record_rows:
            fail(f"Duplicate RECORD entry: {entry}")
        record_rows[entry] = (digest, size)

    missing_from_record = sorted(name_set - set(record_rows))
    extra_in_record = sorted(set(record_rows) - name_set)
    if missing_from_record:
        fail(f"Archive entries missing from RECORD: {', '.join(missing_from_record[:5])}")
    if extra_in_record:
        fail(f"RECORD references absent entries: {', '.join(extra_in_record[:5])}")

    for entry, (digest, size) in record_rows.items():
        if entry == record_name:
            continue
        payload = archive.read(entry)
        if not size or int(size) != len(payload):
            fail(f"RECORD size mismatch for {entry}: expected {size!r}, got {len(payload)}")
        if not digest.startswith("sha256="):
            fail(f"RECORD missing sha256 digest for {entry}: {digest!r}")
        actual = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=").decode("ascii")
        if actual != digest:
            fail(f"RECORD sha256 mismatch for {entry}")

    # Required contents.
    required = (
        "triton/__init__.py",
        "triton/FLAGTREE_BACKEND",
        "triton/_C/libtriton.so",
        "triton/backends/evas/__init__.py",
        "triton/backends/evas/compiler.py",
        "triton/backends/evas/driver.py",
        "triton/backends/evas/launcher.py",
        "triton/backends/evas/arg_access.py",
        "triton/backends/evas/access_regions.py",
        "triton/backends/evas/buffer_bridge.py",
        "triton/backends/evas/local_shards.py",
        "triton/backends/evas/readonly_data.py",
        "triton/backends/evas/eager.py",
        "triton/backends/evas/hardware.py",
        "triton/backends/evas/utils.py",
        "triton/backends/evas/LICENSE.FLIR",
        "triton/language/extra/evas/__init__.py",
        "triton/language/extra/evas/libdevice.py",
    )
    missing = [req for req in required if req not in name_set]
    if missing:
        fail(f"Wheel is missing required EVAS entries: {', '.join(missing)}")

    marker = archive.read("triton/FLAGTREE_BACKEND").decode("utf-8").strip()
    if marker != "evas":
        fail(f"triton/FLAGTREE_BACKEND must be 'evas', found {marker!r}")

    flir_license = archive.read("triton/backends/evas/LICENSE.FLIR")
    if not flir_license.strip():
        fail("triton/backends/evas/LICENSE.FLIR is empty.")
    if flir_license_path is not None and flir_license != flir_license_path.read_bytes():
        fail("triton/backends/evas/LICENSE.FLIR does not match third_party/flir/LICENSE.")

    if not any(n.endswith("/LICENSE") or "/licenses/" in n for n in names if ".dist-info/" in n):
        fail("Wheel .dist-info is missing top-level LICENSE notice.")

    # Forbidden contents.
    forbidden_prefixes = (
        "triton/instrumentation/",
        "triton/spec/",
        "triton/backends/nvidia/",
        "triton/backends/amd/",
    )
    leaked = [n for n in names if n.startswith(forbidden_prefixes) or Path(n).name == "triton-opt"]
    if leaked:
        fail(f"Wheel contains forbidden files: {', '.join(leaked[:5])}")

    # Verify packaged shared libraries are ELF and stripped of DWARF debug sections.
    so_entries = [n for n in names if n.endswith(".so") or ".so." in Path(n).name]
    if "triton/_C/libtriton.so" not in so_entries:
        fail("triton/_C/libtriton.so missing from shared library list.")
    debug_section_names = (
        ".debug_info",
        ".debug_line",
        ".debug_abbrev",
        ".zdebug_info",
        ".zdebug_line",
        ".zdebug_abbrev",
    )
    for entry in so_entries:
        data = archive.read(entry)
        if not data.startswith(b"\x7fELF"):
            fail(f"Packaged shared library is not an ELF file: {entry}")
        section_names = _elf_section_names(data)
        if section_names is not None:
            section_set = set(section_names)
            for marker in debug_section_names:
                if marker in section_set:
                    fail(f"Packaged shared library was not stripped ({marker} section found): {entry}")
        else:
            for marker_bytes in (b".debug_info", b".debug_line", b".debug_abbrev"):
                if marker_bytes in data:
                    fail(f"Packaged shared library was not stripped ({marker_bytes.decode()} found): {entry}")

    print(
        f"[evas-release] Stage 1 passed: {pkg_name}=={pkg_version} "
        f"({len(names)} entries, {len(so_entries)} stripped ELF libraries, RECORD verified)."
    )
PY

if [[ "$SKIP_FRONTEND_SMOKE" == 1 ]]; then
  log "Skipping Stage 2/3 as requested (--skip-frontend-smoke)."
  log "Release verification completed successfully."
  exit 0
fi

# Stage 2: Clean isolated install + out-of-tree import & frontend lowering smoke test.
log "Stage 2: Installing wheel into clean isolated venv and running frontend smoke test ..."
ISOLATED_VENV="$WORK_DIR/venv"
OUT_OF_TREE_CWD="$WORK_DIR/cwd"
mkdir -p -- "$OUT_OF_TREE_CWD"

"$PYTHON_BIN" -m venv --without-pip "$ISOLATED_VENV"
VENV_PYTHON="$ISOLATED_VENV/bin/python"
VENV_SITE="$("$VENV_PYTHON" -I -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"

"$PYTHON_BIN" -m pip install --no-index --no-deps --quiet --target "$VENV_SITE" "$WHEEL_PATH"

ADD_TTIR="$WORK_DIR/add.ttir"
if [[ -f "$FLAGTREE_ROOT/third_party/evas/test/Inputs/add.ttir" ]]; then
  cp -- "$FLAGTREE_ROOT/third_party/evas/test/Inputs/add.ttir" "$ADD_TTIR"
else
  cat > "$ADD_TTIR" <<'MLIR'
module {
  tt.func public @add_kernel(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>, %arg3: i32) {
    %0 = tt.get_program_id x : i32
    %c128_i32 = arith.constant 128 : i32
    %1 = arith.muli %0, %c128_i32 : i32
    %2 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %3 = tt.splat %1 : i32 -> tensor<128xi32>
    %4 = arith.addi %3, %2 : tensor<128xi32>
    %5 = tt.splat %arg3 : i32 -> tensor<128xi32>
    %6 = arith.cmpi slt, %4, %5 : tensor<128xi32>
    %7 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %8 = tt.addptr %7, %4 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %9 = tt.load %8, %6 : tensor<128x!tt.ptr<f32>>
    %10 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %11 = tt.addptr %10, %4 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %12 = tt.load %11, %6 : tensor<128x!tt.ptr<f32>>
    %13 = arith.addf %9, %12 : tensor<128xf32>
    %14 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %15 = tt.addptr %14, %4 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %15, %13, %6 : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}
MLIR
fi

(
  cd "$OUT_OF_TREE_CWD"
  env -u EVAS_SDK_ROOT \
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    TRITON_KERNEL_DUMP=0 \
    TRITON_CACHE_DIR="$WORK_DIR/cache-frontend" \
    "$VENV_PYTHON" -I - "$VENV_SITE" "$ADD_TTIR" <<'PY'
from pathlib import Path
import sys

expected_site = Path(sys.argv[1]).resolve()
ttir_path = sys.argv[2]

import triton
from triton._C import libtriton
from triton._flagtree_backend import FLAGTREE_BACKEND
from triton.backends.compiler import GPUTarget
from triton.backends.evas import compiler as evas_compiler
import triton.language.extra.evas as evas_extra

triton_path = Path(triton.__file__).resolve()
if expected_site not in triton_path.parents:
    raise SystemExit(f"[evas-release] ERROR: triton imported from {triton_path}, expected under {expected_site}")
if FLAGTREE_BACKEND != "evas":
    raise SystemExit(f"[evas-release] ERROR: unexpected FLAGTREE_BACKEND={FLAGTREE_BACKEND!r}")
if not hasattr(libtriton, "evas") or not libtriton.evas.is_evas_available():
    raise SystemExit("[evas-release] ERROR: libtriton.evas is unavailable in installed wheel")
if not hasattr(evas_extra, "topk"):
    raise SystemExit("[evas-release] ERROR: triton.language.extra.evas.topk missing")

compiled = triton.compile(
    ttir_path,
    target=GPUTarget("evaca", "epoch100", 0),
    options={"to_ttsharedir": True},
)
lowered = compiled.asm["elf"].decode("utf-8")
for required in ("linalg.add", "memref.copy", "func.func"):
    if required not in lowered:
        raise SystemExit(f"[evas-release] ERROR: frontend smoke IR missing {required!r}")
for forbidden in ("tt.", "tts.", "tptr."):
    if forbidden in lowered:
        raise SystemExit(f"[evas-release] ERROR: frontend smoke IR contains residual {forbidden!r}")

print(f"[evas-release] Stage 2 passed: imported from {triton_path} and lowered TTIR cleanly.")
PY
)

# Stage 3 (optional): Real SDK end-to-end ELF compilation & deployment check.
if [[ -n "$SDK_ROOT" ]]; then
  [[ -d "$SDK_ROOT" ]] || die "EVAS SDK directory does not exist: $SDK_ROOT"
  SDK_ROOT="$(cd -- "$SDK_ROOT" && pwd -P)"
  [[ -x "$SDK_ROOT/base_env/hgss/bin/evcc" ]] || die "Missing executable evcc under $SDK_ROOT/base_env/hgss/bin/evcc"

  resolved_fc_bin="$FC_BIN"
  if [[ -z "$resolved_fc_bin" && -n "$SDK_VENV" && -x "$SDK_VENV/bin/python" ]]; then
    resolved_fc_bin="$("$SDK_VENV/bin/python" -I -c 'import importlib.util, pathlib; s = importlib.util.find_spec("jax_plugins.epu"); print(pathlib.Path(s.origin).resolve().parent if s and s.origin else "")')"
  fi
  if [[ -z "$resolved_fc_bin" ]]; then
    resolved_fc_bin="$("$PYTHON_BIN" -c 'import importlib.util, pathlib; s = importlib.util.find_spec("jax_plugins.epu"); print(pathlib.Path(s.origin).resolve().parent if s and s.origin else "")' 2>/dev/null || true)"
  fi
  if [[ -n "$resolved_fc_bin" ]]; then
    resolved_fc_bin="$(cd -- "$resolved_fc_bin" && pwd -P)"
  fi

  log "Stage 3: Running end-to-end EVAS SDK ELF smoke compilation with installed wheel ..."
  (
    cd "$OUT_OF_TREE_CWD"
    sdk_path="${resolved_fc_bin:+${resolved_fc_bin}:}$SDK_ROOT/base_env/hgss/bin:$PATH"
    export EVAS_SDK_ROOT="$SDK_ROOT"
    [[ -n "$GCC_INSTALL_DIR" ]] && export EVAS_GCC_INSTALL_DIR="$GCC_INSTALL_DIR"
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
      TRITON_KERNEL_DUMP=0 \
      TRITON_CACHE_DIR="$WORK_DIR/cache-sdk" \
      PATH="$sdk_path" \
      "$VENV_PYTHON" -I - "$ADD_TTIR" <<'PY'
import sys
import triton
from triton.backends.compiler import GPUTarget

compiled = triton.compile(
    sys.argv[1],
    target=GPUTarget("evaca", "epoch100", 0),
)
cc = compiled.asm["cc"]
elf = compiled.asm["elf"]
if "DieId()" not in cc:
    raise SystemExit("[evas-release] ERROR: SDK C++ output missing automatic dual-die DieId() scheduler")
if not isinstance(elf, (bytes, bytearray)) or not elf.startswith(b"\x7fELF"):
    raise SystemExit("[evas-release] ERROR: SDK compilation did not produce a valid ELF binary")
print(f"[evas-release] Stage 3a passed: compiled real SDK device ELF ({len(elf)} bytes).")
PY
  )

  if [[ "$DEPLOY_TO_SDK_VENV" == 1 || "$CHECK_SDK_VENV" == 1 ]]; then
    local_deploy_args=(--sdk-root "$SDK_ROOT" --venv "$SDK_VENV")
    [[ -n "$FC_BIN" ]] && local_deploy_args+=(--fc-bin "$FC_BIN")
    if [[ "$DEPLOY_TO_SDK_VENV" == 1 ]]; then
      log "Stage 3b: Installing and verifying wheel in SDK venv via deploy_evas.sh ..."
      local_deploy_args+=(--wheel "$WHEEL_PATH")
    else
      log "Stage 3b: Checking existing SDK venv via deploy_evas.sh --check ..."
      local_deploy_args+=(--check)
    fi
    if [[ -n "$GCC_INSTALL_DIR" ]]; then
      EVAS_GCC_INSTALL_DIR="$GCC_INSTALL_DIR" bash "$SCRIPT_DIR/deploy_evas.sh" "${local_deploy_args[@]}"
    else
      bash "$SCRIPT_DIR/deploy_evas.sh" "${local_deploy_args[@]}"
    fi
  fi
fi

log "Release verification completed successfully."
