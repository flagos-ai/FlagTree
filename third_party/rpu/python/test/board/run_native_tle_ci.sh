#!/usr/bin/env bash
set -eo pipefail

if [ "$(id -u)" -eq 0 ]; then
    echo "Run native TLE as the unprivileged board test user" >&2
    exit 1
fi

status=0
detail=$(sudo -n fuser /dev/rpu 2>&1) || status=$?
if [ "$status" -ne 1 ] || [ -n "$detail" ]; then
    echo "RPU device busy or occupancy check failed" >&2
    exit 75
fi

source "$HOME/env.sh"
hxcc="${1:?Expected the same Hxcc as the FlagTree build stage}"
board_env="${RPU_TLE_BOARD_ENV:-$HOME/.config/flagtree/rpu-tle-ci-env.sh}"
if [ ! -r "$board_env" ]; then
    echo "Missing RPU TLE CI runtime environment: $board_env" >&2
    exit 1
fi
source "$board_env"

export HXCC_ROOT="$(dirname "$(dirname "$hxcc")")"
export RPU_HXCC="$hxcc" FLAGTREE_BACKEND=rpu TRITON_RPU_ACTIVE=1 TRITON_RPU_NATIVE_TLE=1
unset TRITON_INTERPRET PYTHONOPTIMIZE
export TRITON_CACHE_DIR="$PWD/build/rpu-tle-cache"

cmake -S third_party/rpu/tools/launch_runner -B build/rpu-tle-launcher \
    -DCMAKE_BUILD_TYPE=Release -DRPU_BUILD_TLE_LAUNCHER=ON -DRPU_TLE_HXCC="$hxcc"
cmake --build build/rpu-tle-launcher --target rpu_tle_launcher --parallel 2
export RPU_TLE_LAUNCHER_SO="$PWD/build/rpu-tle-launcher/librpu_tle_launcher.so"

python3 - <<'PY'
import torch
import triton
from triton.backends.rpu import native_tle_runtime
from triton.runtime import driver

assert driver.active.get_current_target().backend == "rpu"
device = driver.active.get_active_torch_device()
assert device.type == "rpu" and torch.rpu.is_available()
native_tle_runtime._bridge()
native_tle_runtime._launcher()
print(f"Native RPU TLE with torch {torch.__version__} from {triton.__file__}")
PY

python3 -m pytest -q -ra --junitxml=build/rpu-tle.xml python/test/tle/unit/test_custom_types.py
python3 - <<'PY'
from xml.etree import ElementTree as ET

results = ET.parse("build/rpu-tle.xml")
if not results.findall(".//testcase") or results.findall(".//skipped"):
    raise SystemExit("Expected every native RPU TLE unit test to run")
PY
python3 python/tutorials/tle/11-struct-types.py
