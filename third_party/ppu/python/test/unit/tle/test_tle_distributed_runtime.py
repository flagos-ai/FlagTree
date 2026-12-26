"""Single-node multi-rank runtime test for PPU TLE distributed primitives.

Exercises ``tle.shard_id``, device-space ``tle.remote`` (direct pointer and
copy mode), ``tle.signal``/``tle.signal_wait`` and the FlagCX space barrier.
Run with ``run_tle_distributed.sh`` (torchrun); without ``WORLD_SIZE`` the
module is skipped.
"""

import os

import pytest

WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "0"))
LOCAL_WORLD_SIZE = int(os.environ.get("LOCAL_WORLD_SIZE", "0"))
if WORLD_SIZE <= 0 or LOCAL_WORLD_SIZE <= 0 or WORLD_SIZE % LOCAL_WORLD_SIZE:
    pytest.skip("torchrun with WORLD_SIZE/LOCAL_WORLD_SIZE is required", allow_module_level=True)
if WORLD_SIZE != LOCAL_WORLD_SIZE:
    pytest.skip("single-node runtime coverage; multi-node is UNVERIFIED", allow_module_level=True)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

import triton.experimental.tle.language as tle  # noqa: E402
from triton.experimental.tle.language.distributed import _get_world_rank, n_pes  # noqa: E402

BLOCK = 1024
ROUNDS = int(os.environ.get("DIST_ROUNDS", "16"))

DATA = 0
WB = BLOCK
GET = 2 * BLOCK
SIG = 3 * BLOCK
BAR = 4 * BLOCK
BUFFER_ELEMS = 5 * BLOCK


@triton.jit
def _rank_components(out, ctx: tl.constexpr):
    tl.store(out + 0, _get_world_rank(ctx))
    tl.store(out + 1, n_pes(ctx))


@triton.jit
def _shard_axes(out, ctx: tl.constexpr, mesh: tl.constexpr):
    tl.store(out + 0, tle.shard_id(mesh, "device", device_dptr=ctx))
    tl.store(out + 1, tle.shard_id(mesh, "node", device_dptr=ctx))


@triton.jit
def _read_remote(out, ctx: tl.constexpr, peer: tl.constexpr, offset: tl.constexpr, N: tl.constexpr):
    offs = tl.arange(0, N)
    remote = tle.remote(ctx, space="device", dtype=tl.float32, shard_id=peer, offset=offset)
    tl.store(out + offs, tl.load(remote + offs, volatile=True))


@triton.jit
def _write_remote(ctx: tl.constexpr, peer: tl.constexpr, rank: tl.constexpr, offset: tl.constexpr, N: tl.constexpr):
    offs = tl.arange(0, N)
    remote = tle.remote(ctx, space="device", dtype=tl.float32, shard_id=peer, offset=offset)
    tl.store(remote + offs, offs.to(tl.float32) + rank * 1000.0)


@triton.jit
def _copy_put(buf, ctx: tl.constexpr, peer: tl.constexpr, src: tl.constexpr, dst: tl.constexpr, N: tl.constexpr):
    offs = tl.arange(0, N)
    remote = tle.remote(ctx, shard_id=peer, space="device", dtype=tl.float32, mode="copy")
    tl.store(remote + dst + offs, tl.load(buf + src + offs))


@triton.jit
def _copy_get(buf, ctx: tl.constexpr, peer: tl.constexpr, src: tl.constexpr, dst: tl.constexpr, N: tl.constexpr):
    offs = tl.arange(0, N)
    remote = tle.remote(ctx, shard_id=peer, space="device", dtype=tl.float32, mode="copy")
    tl.store(buf + dst + offs, tl.load(remote + src + offs))


@triton.jit
def _signal_produce(buf, ctx: tl.constexpr, peer: tl.constexpr, slot: tl.constexpr, value, N: tl.constexpr):
    offs = tl.arange(0, N)
    tl.store(buf + N + offs, value + offs.to(tl.float32))
    tle.signal(ctx, peer, slot_id=slot, op="inc", space="intra_node", group_kind="block")


@triton.jit
def _signal_consume(out, ctx: tl.constexpr, sender: tl.constexpr, slot: tl.constexpr, target, N: tl.constexpr):
    tle.signal_wait(ctx, slot_id=slot, wait_kind="signal", target=target, group_kind="block", order="acquire")
    offs = tl.arange(0, N)
    remote = tle.remote(ctx, space="device", dtype=tl.float32, shard_id=sender, offset=N)
    tl.store(out + offs, tl.load(remote + offs, volatile=True))


@triton.jit
def _barrier_loop(buf, err, ctx: tl.constexpr, mesh: tl.constexpr, sender: tl.constexpr, rounds, N: tl.constexpr,
                  RANK: tl.constexpr, SPACE: tl.constexpr):
    offs = tl.arange(0, N)
    for r in range(rounds):
        round_f = r.to(tl.float32)
        values = offs.to(tl.float32) + RANK * 100000.0 + round_f * 1000.0
        tl.store(buf + offs, values)
        tle.distributed_barrier(mesh, device_dptr=ctx, space=SPACE, barrier_kind="sync", group_kind="block", index=0,
                                context_id=0, order="acqrel", memory_scope="system")
        remote = tle.remote(ctx, space="device", dtype=tl.float32, shard_id=sender, offset=0)
        got = tl.load(remote + offs, volatile=True)
        expected = offs.to(tl.float32) + sender * 100000.0 + round_f * 1000.0
        if tl.sum((got != expected).to(tl.int32)) != 0:
            tl.store(err, 1)
        tle.distributed_barrier(mesh, device_dptr=ctx, space=SPACE, barrier_kind="sync", group_kind="block", index=0,
                                context_id=0, order="acqrel", memory_scope="system")


def _check(name, got, expected, rank):
    if not torch.equal(got, expected):
        bad = (got != expected).nonzero()[:4].flatten().tolist()
        raise AssertionError(f"[rank {rank}] {name} mismatch at {bad}: "
                             f"got[:4]={got[:4].tolist()} expected[:4]={expected[:4].tolist()}")
    print(f"[rank {rank}] {name} PASS", flush=True)


def main():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)

    tle.init_communicator()
    with torch.cuda.use_mem_pool(tle.get_mem_pool()):
        buf = torch.full((BUFFER_ELEMS, ), -1.0, dtype=torch.float32, device="cuda")
    ctx = tle.create_dist_tensor(buf)
    peer = (rank + 1) % WORLD_SIZE
    sender = (rank - 1) % WORLD_SIZE
    arange = torch.arange(BLOCK, dtype=torch.float32, device="cuda")
    buf[DATA:DATA + BLOCK] = arange + rank * 1000
    torch.cuda.synchronize()

    # shard_id / rank queries
    components = torch.full((2, ), -1, dtype=torch.int32, device="cuda")
    _rank_components[(1, )](components, ctx, num_warps=4)
    world_rank, intra_size = components.cpu().tolist()
    assert world_rank == rank and intra_size == WORLD_SIZE, (rank, world_rank, intra_size)
    mesh = tle.device_mesh(tle.MeshConfig(node=1, device=WORLD_SIZE))
    axes = torch.full((2, ), -1, dtype=torch.int32, device="cuda")
    _shard_axes[(1, )](axes, ctx, mesh, num_warps=4)
    device_axis, node_axis = axes.cpu().tolist()
    assert device_axis == local_rank and node_axis == 0, (rank, device_axis, node_axis)
    dist.barrier()

    # device-space remote read / write
    out = torch.full((BLOCK, ), -3.0, dtype=torch.float32, device="cuda")
    dist.barrier()
    _read_remote[(1, )](out, ctx, peer, DATA, BLOCK, num_warps=4)
    torch.cuda.synchronize()
    _check("device_read", out, arange + peer * 1000, rank)

    dist.barrier()
    _write_remote[(1, )](ctx, peer, rank, WB, BLOCK, num_warps=4)
    torch.cuda.synchronize()
    dist.barrier()
    _check("device_write", buf[WB:WB + BLOCK], arange + sender * 1000, rank)

    # device-space copy mode (fused remote_put / remote_get; the P2P copy is
    # synchronous, completion is not forced by a compiler-inserted flush)
    buf[WB:WB + BLOCK] = -1
    dist.barrier()
    _copy_put[(1, )](buf, ctx, peer, DATA, WB, BLOCK, num_warps=4)
    torch.cuda.synchronize()
    dist.barrier()
    _check("copy_put", buf[WB:WB + BLOCK], arange + sender * 1000, rank)
    dist.barrier()
    _copy_get[(1, )](buf, ctx, peer, DATA, GET, BLOCK, num_warps=4)
    torch.cuda.synchronize()
    _check("copy_get", buf[GET:GET + BLOCK], arange + peer * 1000, rank)

    # signal / wait with device-side payload visibility
    for r in range(ROUNDS):
        dist.barrier()
        _signal_produce[(1, )](buf, ctx, peer, 0, float(rank * 1000 + r), BLOCK, num_warps=4)
        _signal_consume[(1, )](out, ctx, sender, 0, r + 1, BLOCK, num_warps=4)
        torch.cuda.synchronize()
        _check(f"signal_round_{r}", out, arange + sender * 1000 + r, rank)
        dist.barrier()

    # FlagCX space barrier (device and single-node world)
    err = torch.zeros(1, dtype=torch.int32, device="cuda")
    for name, mesh_arg, space in (
        ("barrier_device", tle.device_mesh(tle.MeshConfig(device=WORLD_SIZE)), "device"),
        ("barrier_world", tle.device_mesh(tle.MeshConfig(node=1, device=WORLD_SIZE)), "world"),
    ):
        dist.barrier()
        err.zero_()
        _barrier_loop[(1, )](buf, err, ctx, mesh_arg, sender, ROUNDS, BLOCK, rank, space, num_warps=4)
        torch.cuda.synchronize()
        assert err.item() == 0, f"[rank {rank}] {name} payload mismatch"
        print(f"[rank {rank}] {name} PASS", flush=True)
        dist.barrier()

    tle.cleanup_communicator()
    assert not dist.is_initialized()
    print(f"[rank {rank}] ALL PASS (world={WORLD_SIZE})", flush=True)


if __name__ == "__main__":
    main()
