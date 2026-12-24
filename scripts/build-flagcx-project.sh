#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FLAGTREE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
THIRD_PARTY_DIR="${FLAGTREE_ROOT}/third_party/tle/third_party"
REVISION="$(cat "${FLAGTREE_ROOT}/cmake/flagcx-hash.txt")"
if [[ -n "${FLAGCX_SRC_DIR:-}" ]]; then
    FLAGCX_DIR="$(cd "${FLAGCX_SRC_DIR}" && pwd)"
    CACHE_KEY=local
else
    CACHE_KEY="${REVISION:0:12}"
    FLAGCX_DIR="${THIRD_PARTY_DIR}/flagcx-nvidia-${CACHE_KEY}"
    if [[ ! -d "${FLAGCX_DIR}" ]]; then
        mkdir -p "${THIRD_PARTY_DIR}"
        git clone https://github.com/flagos-ai/FlagCX.git "${FLAGCX_DIR}"
        git -C "${FLAGCX_DIR}" checkout --detach "${REVISION}"
    fi
    if [[ "$(git -C "${FLAGCX_DIR}" rev-parse HEAD)" != "${REVISION}" ]]; then
        echo "Unexpected FlagCX checkout at ${FLAGCX_DIR}, expected ${REVISION}" >&2
        exit 1
    fi
fi

CACHE_DIR="${FLAGTREE_CACHE_DIR:-${HOME}/.flagtree}/flagcx/nvidia/${CACHE_KEY}"
LANGUAGE_DIR="${FLAGTREE_ROOT}/python/triton/experimental/tle/language"
BACKEND_DIR="${FLAGTREE_ROOT}/third_party/nvidia/backend"
cd "${FLAGCX_DIR}"
echo "[INFO] Building FlagCX in ${FLAGCX_DIR}"
make USE_NVIDIA=1 -j"${MAX_JOBS:-$(nproc)}"
make -C bindings/ir/nvidia

mkdir -p "${CACHE_DIR}/include" "${LANGUAGE_DIR}/include" "${BACKEND_DIR}/lib" "${FLAGTREE_ROOT}/python/triton/_C"
cp build/lib/libflagcx.so build/lib/libflagcx_device.bc "${CACHE_DIR}/"
cp build/lib/libflagcx.so "${FLAGTREE_ROOT}/python/triton/_C/"
cp build/lib/libflagcx_device.bc "${BACKEND_DIR}/lib/"
for dest in "${CACHE_DIR}" "${LANGUAGE_DIR}" "${BACKEND_DIR}"; do
    cp src/flagcx/api.py "${dest}/flagcx_wrapper.py"
done
cp -R flagcx/include/. "${CACHE_DIR}/include/"
cp -R flagcx/include/. "${LANGUAGE_DIR}/include/"
echo "[DONE] FlagCX artifacts staged from ${FLAGCX_DIR}"
