#!/bin/bash
# Shared torchrun launcher for single-node PPU TLE tests.
#
#   run_tle_distributed.sh <test.py>
#
# Environment knobs shared by every caller:
#   PYTHON_BIN, NPROC_PER_NODE (2), NNODES (1), NODE_RANK (0),
#   MASTER_ADDR (127.0.0.1), MASTER_PORT (29640), LOCAL_WORLD_SIZE.
#   RUN_TIMEOUT (seconds) adds a wall-clock guard when set.
#   FLAGCX_* / NCCL_SOCKET_IFNAME override the validated PPU defaults.
set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "usage: $0 <test.py>" >&2
    exit 2
fi
test_py="$1"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-python3}"
nproc_per_node="${NPROC_PER_NODE:-2}"
nnodes="${NNODES:-1}"
node_rank="${NODE_RANK:-0}"
master_addr="${MASTER_ADDR:-127.0.0.1}"
port="${MASTER_PORT:-29640}"

# Preserve the per-test wall-clock guards that used to live in the thin
# wrappers. RUN_TIMEOUT overrides the default. Tests without a deadlock-prone
# device loop (shard_id, intra-node remote) keep the old no-timeout behavior.
case "$(basename "${test_py}")" in
    test_tle_shard_id_distributed.py | test_tle_remote_intra_node.py)
        default_timeout=""
        ;;
    test_tle_signal_wait.py)
        default_timeout=600
        ;;
    test_tle_signal_pingpong.py)
        default_timeout=900
        ;;
    test_tle_barrier_space.py)
        default_timeout=1800
        ;;
    *)
        default_timeout=1800
        ;;
esac
run_timeout="${RUN_TIMEOUT:-${default_timeout}}"

export LOCAL_WORLD_SIZE="${LOCAL_WORLD_SIZE:-${nproc_per_node}}"
export FLAGCX_ADAPTOR="${FLAGCX_ADAPTOR:-ppu}"
export FLAGCX_USE_HETERO_COMM="${FLAGCX_USE_HETERO_COMM:-1}"
export FLAGCX_MEM_ENABLE="${FLAGCX_MEM_ENABLE:-1}"
export FLAGCX_VMM_ENABLE="${FLAGCX_VMM_ENABLE:-0}"
export FLAGCX_P2P_TRANSPORT="${FLAGCX_P2P_TRANSPORT:-accl}"
# FlagCX's 64 MB default fails in the PPU proxy thread; 1 MB is validated.
export FLAGCX_P2P_BUFFER_SIZE="${FLAGCX_P2P_BUFFER_SIZE:-1048576}"
export FLAGCX_P2P_CHUNK_SIZE="${FLAGCX_P2P_CHUNK_SIZE:-1048576}"
export FLAGCX_DEBUG="${FLAGCX_DEBUG:-WARN}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"

if [ "${nnodes}" -eq 1 ]; then
    while ss -ltn 2>/dev/null | grep -q ":${port} "; do
        port=$((port + 2))
    done
fi

if [ -n "${run_timeout}" ]; then
    exec timeout "${run_timeout}" "${python_bin}" -m torch.distributed.run \
        --nproc_per_node="${nproc_per_node}" \
        --nnodes="${nnodes}" \
        --node_rank="${node_rank}" \
        --master_addr="${master_addr}" \
        --master_port="${port}" \
        "${test_py}"
fi

exec "${python_bin}" -m torch.distributed.run \
    --nproc_per_node="${nproc_per_node}" \
    --nnodes="${nnodes}" \
    --node_rank="${node_rank}" \
    --master_addr="${master_addr}" \
    --master_port="${port}" \
    "${test_py}"
