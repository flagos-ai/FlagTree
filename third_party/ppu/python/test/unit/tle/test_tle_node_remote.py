"""Inter-node ``tle.remote(space="node")`` GET/PUT correctness test for PPU.

Run this test through ``test_tle_node_remote.sh`` on **every node**.  The
script starts one torchrun process group per node; both nodes must use the
same ``NNODES``, ``NPROC_PER_NODE``, ``MASTER_ADDR`` and ``MASTER_PORT``.

Two-node example (run on both hosts, changing ``NODE_RANK``)::

    NNODES=2 NODE_RANK=0 MASTER_ADDR=10.0.0.1 NPROC_PER_NODE=1 \
        bash test_tle_node_remote.sh

The test uses one registered buffer per rank with three regions:

* ``[0, ROUNDS*N)``           -- local PUT source (also the peer's GET source)
* ``[ROUNDS*N, 2*ROUNDS*N)``  -- local PUT destination
* ``[2*ROUNDS*N, 3*ROUNDS*N)``-- local GET destination

Every round writes a payload derived from ``(rank, round, index)`` so a
mismatch identifies the direction, rank, round and first bad element.  Each
kernel calls ``tle.node_put`` / ``tle.node_get``, whose lowering drains the
FlagCX proxy FIFO via ``flagcxDevNetFlushS`` before returning.  The host
``cuda.synchronize()`` waits for that kernel; the following ``dist.barrier()``
only coordinates rank-side validation.  There is no extra device-wide fence
that could hide a missing transfer completion.
"""

import os
import sys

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
ROUNDS = int(os.environ.get("NODE_REMOTE_ROUNDS", "8"))
ALLOW_SINGLE_NODE = os.environ.get("TLE_NODE_ALLOW_SINGLE_NODE", "0").strip().lower() in ("1", "on", "true")

PUT_SRC = 0
PUT_DST = ROUNDS * N
GET_DST = 2 * ROUNDS * N
BUFFER_ELEMS = 3 * ROUNDS * N


@triton.jit
def _node_put_kernel(buf, ctx: tl.constexpr, peer: tl.constexpr, src_offset, dst_offset, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    remote = tle.remote(ctx, space="node", dtype=tl.float32, shard_id=peer)
    values = tl.load(buf + src_offset + offs)
    tl.store(remote + dst_offset + offs, values)


@triton.jit
def _node_get_kernel(buf, ctx: tl.constexpr, peer: tl.constexpr, src_offset, dst_offset, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    remote = tle.remote(ctx, space="node", dtype=tl.float32, shard_id=peer)
    values = tl.load(remote + src_offset + offs)
    tl.store(buf + dst_offset + offs, values)


def _expected(rank, rnd):
    idx = torch.arange(N, dtype=torch.float32, device="cuda")
    return idx + float(rank * 100000 + rnd * 1000)


def _check(name, got, expected, rank, peer, rnd):
    bad = (got != expected).nonzero()
    if bad.numel() == 0:
        print(f"[rank {rank}] {name} peer={peer} round={rnd}: PASS", flush=True)
        return True
    first = int(bad[0].item())
    print(
        f"[rank {rank}] {name} peer={peer} round={rnd}: FAILED at index {first}: "
        f"got={got[first].item()} expected={expected[first].item()}", flush=True)
    return False


def main():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)

    # get_mem_pool() initializes FlagCX and the torch process group.
    with torch.cuda.use_mem_pool(tle.get_mem_pool()):
        buf = torch.empty(BUFFER_ELEMS, dtype=torch.float32, device="cuda")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    num_nodes = world_size // LOCAL_WORLD_SIZE
    if num_nodes < 2 and not ALLOW_SINGLE_NODE:
        raise RuntimeError(f"node remote test requires at least 2 nodes, got {num_nodes}; "
                           "set TLE_NODE_ALLOW_SINGLE_NODE=1 only for a local plumbing check")
    if world_size % LOCAL_WORLD_SIZE != 0:
        raise ValueError(f"world_size={world_size} is not divisible by "
                         f"LOCAL_WORLD_SIZE={LOCAL_WORLD_SIZE}")

    # Ring over nodes: rank -> rank + LOCAL_WORLD_SIZE, so a rank on node A
    # targets the corresponding local rank on node B and receives from the
    # previous node.  With two nodes this is a bidirectional pair.  The
    # single-host plumbing check has no node stride, so ring over local ranks
    # instead; both ranks still go through the forced network route.
    stride = 1 if num_nodes == 1 else LOCAL_WORLD_SIZE
    peer = (rank + stride) % world_size
    sender = (rank - stride) % world_size
    node_rank = rank // LOCAL_WORLD_SIZE

    with torch.cuda.use_mem_pool(tle.get_mem_pool()):
        for rnd in range(ROUNDS):
            src = PUT_SRC + rnd * N
            buf[src:src + N] = _expected(rank, rnd)
        buf[PUT_DST:PUT_DST + ROUNDS * N].fill_(-1)
        buf[GET_DST:GET_DST + ROUNDS * N].fill_(-1)

    torch.cuda.synchronize()
    # The node-transfer-only context requests no inter barrier or signal
    # slots: BAREX cannot register network signal buffers (no remote atomic /
    # iputSignal).  It must keep at least one counter slot because FlagCX
    # allocates/registers the PutValue staging buffer in the same block and
    # flagcxDevMemCreate requires netPutValueReady whenever the window needs
    # the network fallback (true on every multi-node run, and force-net here).
    ctx = tle.create_dist_tensor(
        buf,
        barrier_count=0,
        intra_barrier_count=0,
        inter_barrier_count=0,
        inter_signal_count=0,
        inter_counter_count=1,
    )
    dist.barrier()

    print(
        f"[rank {rank}] topology: world={world_size} local={LOCAL_WORLD_SIZE} "
        f"nodes={num_nodes} node_rank={node_rank} peer={peer} sender={sender}", flush=True)

    ok = True
    for rnd in range(ROUNDS):
        src = PUT_SRC + rnd * N
        dst = PUT_DST + rnd * N
        _node_put_kernel[(1, )](buf, ctx, peer, src, dst, N, num_warps=4)
        # The kernel returned after the in-kernel FIFO flush, so every byte of
        # this round's PUT has retired.  synchronize() only waits for the
        # launch; the barrier only makes the peer's validation happen after
        # every rank has finished its own PUT.
        torch.cuda.synchronize()
        dist.barrier()
        ok &= _check("PUT", buf[dst:dst + N], _expected(sender, rnd), rank, peer, rnd)
        dist.barrier()

        src = PUT_SRC + rnd * N
        dst = GET_DST + rnd * N
        _node_get_kernel[(1, )](buf, ctx, peer, src, dst, N, num_warps=4)
        # GET's destination is readable when the kernel returns because the
        # lowering waits for the FIFO completion, not merely for enqueue.
        torch.cuda.synchronize()
        dist.barrier()
        ok &= _check("GET", buf[dst:dst + N], _expected(peer, rnd), rank, peer, rnd)
        dist.barrier()

    # The first buffer fixed the node-transfer-only dev_comm layout.  A second
    # buffer registered the default way (no counts repeated) must reuse that
    # same DevComm; one round through it proves the shared layout is usable.
    buf2 = tle.allocate_dist_tensor(BUFFER_ELEMS, dtype=torch.float32, device=torch.device("cuda", local_rank))
    ctx2 = tle.create_dist_tensor(buf2)
    dist.barrier()
    buf2[PUT_SRC:PUT_SRC + N] = _expected(rank, ROUNDS)
    buf2[PUT_DST:PUT_DST + N].fill_(-1)
    buf2[GET_DST:GET_DST + N].fill_(-1)
    torch.cuda.synchronize()

    _node_put_kernel[(1, )](buf2, ctx2, peer, PUT_SRC, PUT_DST, N, num_warps=4)
    torch.cuda.synchronize()
    dist.barrier()
    ok &= _check("PUT2", buf2[PUT_DST:PUT_DST + N], _expected(sender, ROUNDS), rank, peer, ROUNDS)
    dist.barrier()

    _node_get_kernel[(1, )](buf2, ctx2, peer, PUT_SRC, GET_DST, N, num_warps=4)
    torch.cuda.synchronize()
    dist.barrier()
    ok &= _check("GET2", buf2[GET_DST:GET_DST + N], _expected(peer, ROUNDS), rank, peer, ROUNDS)
    dist.barrier()

    result = torch.tensor([int(ok)], dtype=torch.int32, device="cuda")
    dist.all_reduce(result, op=dist.ReduceOp.MIN)
    tle.cleanup_communicator()
    if not bool(result.item()):
        sys.exit(1)
    print(f"[rank {rank}] node remote GET/PUT: ALL PASS", flush=True)


if __name__ == "__main__":
    main()
