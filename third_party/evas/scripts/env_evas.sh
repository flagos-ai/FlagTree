#!/usr/bin/env bash
# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT

# Source from Bash. Keep shell options and temporary variables local to setup.
if [ -z "${BASH_VERSION:-}" ]; then
  printf 'env_evas.sh must be sourced from Bash.\n' >&2
  return 1
fi
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  printf 'Source this script: source env_evas.sh SDK_ROOT [VENV_DIR] [FC_BIN_DIR]\n' >&2
  exit 1
fi

_evas_strip_path_entry() {
  local current="$1" target="$2" item result=""
  local -a entries
  [[ -n "$current" && -n "$target" ]] || { printf '%s' "$current"; return 0; }
  IFS=':' read -r -a entries <<< "$current"
  for item in "${entries[@]}"; do
    [[ "$item" == "$target" ]] && continue
    result="${result:+${result}:}${item}"
  done
  printf '%s' "$result"
}

_evas_sdk_environment() {
  if [[ "$#" == 1 && ( "$1" == --help || "$1" == -h ) ]]; then
    cat <<'EOF'
Usage: source env_evas.sh SDK_ROOT [VENV_DIR] [FC_BIN_DIR]

Activate an EVAS SDK virtual environment and configure PATH, LD_LIBRARY_PATH,
EVAS_SDK_ROOT, FLAGTREE_BACKEND=evas, TRITON_BUILD_PROTON=OFF, PYTHONNOUSERSITE=1,
and static TLS reserve (GLIBC_TUNABLES) for the current Bash session.

Arguments:
  SDK_ROOT              Extracted EVAS SDK root with base_env/ and application/.
  VENV_DIR              Existing Python virtual environment
                        (default: $PWD/.flagtree/sdk/venv).
  FC_BIN_DIR            Optional directory containing both fc-opt and fc-translate
                        (default: <venv>/.../jax_plugins/epu).

Environment:
  EVAS_GCC_INSTALL_DIR  Optional user-configured host GCC installation directory;
                        passed through unchanged without auto-detection.

Example:
  source third_party/evas/scripts/env_evas.sh /path/to/evas-sdk /path/to/sdk-venv
EOF
    return 0
  fi
  if [[ "$#" -lt 1 || "$#" -gt 3 ]]; then
    printf 'Usage: source env_evas.sh SDK_ROOT [VENV_DIR] [FC_BIN_DIR]\n' >&2
    return 1
  fi
  local sdk_root venv_dir fc_bin="${3:-}"
  local default_venv="${PWD}/.flagtree/sdk/venv" info site_dir default_fc_bin
  local prev_sdk="${EVAS_SDK_ROOT:-}" prev_fc_bin="${_EVAS_ENV_PREV_FC_BIN:-}"
  local prev_venv_bin="${_EVAS_ENV_PREV_VENV_BIN:-}" prev_torch_lpu_lib="${_EVAS_ENV_PREV_TORCH_LPU_LIB:-}"
  local clean_path clean_libs prefix libraries tunables
  sdk_root="$(cd -- "$1" && pwd -P)" || return 1
  venv_dir="$(cd -- "${2:-$default_venv}" && pwd -P)" || return 1
  if [[ ! -x "$sdk_root/base_env/hgss/bin/evcc" || ! -d "$sdk_root/application/visa/include" ||
        ! -d "$sdk_root/base_env/hgss/include" || ! -d "$sdk_root/base_env/hgss/dev/include/devrt" ||
        ! -d "$sdk_root/base_env/hgss/misc/include" ]]; then
    printf '[evas-env] SDK is missing evcc or VISA/HGSS headers: %s\n' "$sdk_root" >&2
    return 1
  fi
  if [[ ! -f "$venv_dir/bin/activate" || ! -x "$venv_dir/bin/python" ]]; then
    printf '[evas-env] Missing virtual environment: %s\n' "$venv_dir" >&2
    return 1
  fi
  # Isolate preflight from PYTHONPATH and the caller's source checkout.
  info="$("$venv_dir/bin/python" -I - "$venv_dir" <<'PY'
import importlib.util
from pathlib import Path
import sys
import sysconfig

if not ((3, 10) <= sys.version_info[:2] <= (3, 14)):
    raise SystemExit(f"[evas-env] Python 3.10-3.14 is required; found {sys.version.split()[0]}")
if sys.prefix == sys.base_prefix or Path(sys.prefix).resolve() != Path(sys.argv[1]).resolve():
    raise SystemExit("[evas-env] VENV_DIR must contain a Python virtual environment")
platlib = sysconfig.get_path("platlib")
try:
    epu_spec = importlib.util.find_spec("jax_plugins.epu")
except ModuleNotFoundError:
    epu_spec = None
if epu_spec is not None and epu_spec.origin:
    epu_dir = str(Path(epu_spec.origin).resolve().parent)
elif epu_spec is not None and epu_spec.submodule_search_locations:
    epu_dir = str(Path(next(iter(epu_spec.submodule_search_locations))).resolve())
else:
    epu_dir = str(Path(platlib) / "jax_plugins/epu")
print(platlib)
print(epu_dir)
PY
  )" || return 1
  site_dir="${info%%$'\n'*}"
  default_fc_bin="${info#*$'\n'}"
  if [[ -n "$fc_bin" ]]; then
    fc_bin="$(cd -- "$fc_bin" && pwd -P)" || return 1
  fi
  # Select the installed SDK tools ahead of unrelated fc binaries on PATH.
  fc_bin="${fc_bin:-$default_fc_bin}"
  "$venv_dir/bin/python" -I - "$fc_bin" <<'PY' || return 1
import os
from pathlib import Path
import sys

tools = [Path(sys.argv[1]) / name for name in ("fc-opt", "fc-translate")]
if not all(path.is_file() and os.access(path, os.X_OK) for path in tools):
    raise SystemExit(f"[evas-env] Expected both fc-opt and fc-translate in {sys.argv[1]}; "
                     "install the SDK EPU package or pass FC_BIN_DIR")
if tools[0].resolve().parent != tools[1].resolve().parent:
    raise SystemExit("[evas-env] fc-opt and fc-translate must resolve to the same installation directory")
PY
  # Allocate TLS before the next Python process starts; do not disable autoload.
  tunables="${GLIBC_TUNABLES:-}"
  case ":$tunables:" in
    *:glibc.rtld.optional_static_tls=*:*) ;;
    *) tunables="${tunables:+${tunables}:}glibc.rtld.optional_static_tls=262144" ;;
  esac
  if [[ "${VIRTUAL_ENV:-}" != "$venv_dir" ]]; then
    source "$venv_dir/bin/activate" || return 1
  fi
  export FLAGTREE_BACKEND=evas
  export TRITON_BUILD_PROTON=OFF
  export EVAS_SDK_ROOT="$sdk_root"
  prefix="${fc_bin}:${venv_dir}/bin:${sdk_root}/base_env/hgss/bin"
  clean_path="$PATH"
  if [[ -n "$prev_sdk" && "$prev_sdk" != "$sdk_root" ]]; then
    clean_path="$(_evas_strip_path_entry "$clean_path" "${prev_sdk}/base_env/hgss/bin")"
  fi
  if [[ -n "$prev_fc_bin" && "$prev_fc_bin" != "$fc_bin" ]]; then
    clean_path="$(_evas_strip_path_entry "$clean_path" "$prev_fc_bin")"
  fi
  if [[ -n "$prev_venv_bin" && "$prev_venv_bin" != "${venv_dir}/bin" ]]; then
    clean_path="$(_evas_strip_path_entry "$clean_path" "$prev_venv_bin")"
  fi
  case "$clean_path" in
    "$prefix"|"$prefix":*) export PATH="$clean_path" ;;
    *)
      clean_path="$(_evas_strip_path_entry "$clean_path" "$fc_bin")"
      clean_path="$(_evas_strip_path_entry "$clean_path" "${venv_dir}/bin")"
      clean_path="$(_evas_strip_path_entry "$clean_path" "${sdk_root}/base_env/hgss/bin")"
      export PATH="${prefix}${clean_path:+:${clean_path}}"
      ;;
  esac
  libraries="${site_dir}/torch_lpu/lib:${sdk_root}/base_env/hgss/lib"
  clean_libs="${LD_LIBRARY_PATH:-}"
  if [[ -n "$prev_sdk" && "$prev_sdk" != "$sdk_root" ]]; then
    clean_libs="$(_evas_strip_path_entry "$clean_libs" "${prev_sdk}/base_env/hgss/lib")"
  fi
  if [[ -n "$prev_torch_lpu_lib" && "$prev_torch_lpu_lib" != "${site_dir}/torch_lpu/lib" ]]; then
    clean_libs="$(_evas_strip_path_entry "$clean_libs" "$prev_torch_lpu_lib")"
  fi
  case "$clean_libs" in
    "$libraries"|"$libraries":*) export LD_LIBRARY_PATH="$clean_libs" ;;
    *)
      clean_libs="$(_evas_strip_path_entry "$clean_libs" "${site_dir}/torch_lpu/lib")"
      clean_libs="$(_evas_strip_path_entry "$clean_libs" "${sdk_root}/base_env/hgss/lib")"
      export LD_LIBRARY_PATH="${libraries}${clean_libs:+:${clean_libs}}"
      ;;
  esac
  _EVAS_ENV_PREV_FC_BIN="$fc_bin"
  _EVAS_ENV_PREV_VENV_BIN="${venv_dir}/bin"
  _EVAS_ENV_PREV_TORCH_LPU_LIB="${site_dir}/torch_lpu/lib"
  export GLIBC_TUNABLES="$tunables"
  export PYTHONNOUSERSITE=1
}

if _evas_sdk_environment "$@"; then
  unset -f _evas_sdk_environment _evas_strip_path_entry
else
  unset -f _evas_sdk_environment _evas_strip_path_entry
  return 1
fi
