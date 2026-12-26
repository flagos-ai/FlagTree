#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FLAGTREE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
THIRD_PARTY_DIR="${FLAGTREE_ROOT}/third_party/tle/third_party"
REVISION="$(cat "${FLAGTREE_ROOT}/cmake/flagcx-hash.txt")"
if [[ -n "${FLAGCX_SRC_DIR:-}" ]]; then
    FLAGCX_DIR="$(cd "${FLAGCX_SRC_DIR}" && pwd)"
    REVISION=""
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

echo "[INFO] Building FlagCX in ${FLAGCX_DIR}"
"${PYTHON:-python3}" "${FLAGTREE_ROOT}/python/setup_tools/utils/default.py" \
    "${FLAGTREE_ROOT}" "${FLAGCX_DIR}" "${REVISION}" "${FLAGTREE_CACHE_DIR:-${HOME}/.flagtree}"
echo "[DONE] FlagCX artifacts staged from ${FLAGCX_DIR}"
