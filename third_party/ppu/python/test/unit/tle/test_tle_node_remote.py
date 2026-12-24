"""Inter-node ``tle.remote(space="node")`` GET/PUT plumbing test for PPU.

Run through ``test_tle_node_remote.sh``.  The lowering enqueues plain FlagCX
proxy/FIFO GET/PUT transfers and does not insert a completion flush.  BAREX has
no remote atomic, so cross-node signal/notification stays gated; this test only
validates the single-host forced-net plumbing and host-polls for the expected
data to arrive.  A real two-node run requires two physical hosts and
caller-side synchronization following the TLE/FlagCX contract.
"""

import os
import sys
import time

WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "0"))
LOCAL_WORLD_SIZE = int(os.environ.get("LOCAL_WORLD_SIZE", "0"))
if WORLD_SIZE <= 0 or LOCAL_WORLD_SIZE <= 0 or WORLD_SIZE % LOCAL_WORLD_SIZE:
    import pytest
    pytest.skip("torchrun with WORLD_SIZE/LOCAL_WORLD_SIZE is required", allow_module_level=True)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

import triton.experimental.tle.language as tle  # noqa: E402

N = int(os.environ.get("NODE_REMOTE_N", "256"))
ROUNDS = int(os.environ.get("NODE_REMOTE_ROUNDS", "4"))
ALLOW_SINGLE_NODE = os.environ.get("TLE_NODE_ALLOW_SINGLE_NODE", "0").strip().lower() in ("1", "on", "true")

PUT_SRC = 0
PUT_DST = ROUNDS * N
GET_DST = 2 * ROUNDS * N
BUFFER_ELEMS = 3 * ROUNDS * N


@triton.jit
def _node_put_kernel(buf, ctx: tl.constexpr, peer: tl.constexpr, src_offset, dst_offset, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    remote = tle.remote(ctx, space="node", dtype=tl.float32, shard_id=peer)
    tl.store(remote + dst_offset + offs, tl.load(buf + src_offset + offs))


@triton.jit
def _node_get_kernel(buf, ctx: tl.constexpr, peer: tl.constexpr, src_offset, dst_offset, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    remote = tle.remote(ctx, space="node", dtype=tl.float32, shard_id=peer)
    tl.store(buf + dst_offset + offs, tl.load(remote + src_offset + offs))


def _expected(rank, rnd):
    idx = torch.arange(N, dtype=torch.float32, device="cuda")
    return idx + float(rank * 100000 + rnd * 1000)


def _wait_check(name, buf, start, expected, rank, peer, rnd, timeout=10.0):
    deadline = time.monotonic() + timeout
    while True:
        got = buf[start:start + expected.numel()]
        if torch.equal(got, expected):
            print(f"[rank {rank}] {name} peer={peer} round={rnd}: PASS", flush=True)
            return
        if time.monotonic() >= deadline:
            bad = (got != expected).nonzero()
            first = int(bad[0].item()) if bad.numel() else 0
            raise AssertionError(f"[rank {rank}] {name} peer={peer} round={rnd} mismatch at {first}: "
                                 f"got={got[first].item()} expected={expected[first].item()}")
        time.sleep(0.001)


def main():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    with torch.cuda.use_mem_pool(tle.get_mem_pool()):
        buf = torch.empty(BUFFER_ELEMS, dtype=torch.float32, device="cuda")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    num_nodes = world_size // LOCAL_WORLD_SIZE
    if num_nodes < 2 and not ALLOW_SINGLE_NODE:
        raise RuntimeError(f"node remote test requires at least 2 nodes, got {num_nodes}; "
                           "set TLE_NODE_ALLOW_SINGLE_NODE=1 for a single-host plumbing check")
    stride = 1 if num_nodes == 1 else LOCAL_WORLD_SIZE
    peer = (rank + stride) % world_size
    sender = (rank - stride) % world_size

    with torch.cuda.use_mem_pool(tle.get_mem_pool()):
        for rnd in range(ROUNDS):
            src = PUT_SRC + rnd * N
            buf[src:src + N] = _expected(rank, rnd)
        buf[PUT_DST:PUT_DST + ROUNDS * N].fill_(-1)
        buf[GET_DST:GET_DST + ROUNDS * N].fill_(-1)
    torch.cuda.synchronize()
    # BAREX has no remote atomic: a node-transfer-only context has no
    # barrier/signal slots, but one counter is needed for FlagCX PutValue
    # staging registration.
    ctx = tle.create_dist_tensor(
        buf,
        barrier_count=0,
        intra_barrier_count=0,
        inter_barrier_count=0,
        inter_signal_count=0,
        inter_counter_count=1,
    )
    dist.barrier()

    for rnd in range(ROUNDS):
        src, dst = PUT_SRC + rnd * N, PUT_DST + rnd * N
        _node_put_kernel[(1, )](buf, ctx, peer, src, dst, N, num_warps=4)
        torch.cuda.synchronize()
        dist.barrier()
        _wait_check("PUT", buf, dst, _expected(sender, rnd), rank, peer, rnd)
        dist.barrier()

        dst = GET_DST + rnd * N
        _node_get_kernel[(1, )](buf, ctx, peer, src, dst, N, num_warps=4)
        torch.cuda.synchronize()
        dist.barrier()
        _wait_check("GET", buf, dst, _expected(peer, rnd), rank, peer, rnd)
        dist.barrier()

    tle.cleanup_communicator()
    print(f"[rank {rank}] node remote GET/PUT: ALL PASS", flush=True)


if __name__ == "__main__":
    main()
