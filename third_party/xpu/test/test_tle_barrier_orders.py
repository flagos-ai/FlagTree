"""Run with torchrun on a fully connected P800 group and matching FlagCX IR."""

import os
import re
import tempfile
from unittest.mock import patch

import torch
import torch.distributed as dist
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.backends.xpu import distributed


@triton.jit
def _orders(ctx, mesh: tl.constexpr, KIND: tl.constexpr, ORDER: tl.constexpr):
    for channel in tl.static_range(2):
        if tl.program_id(0) == channel:
            tle.distributed_barrier(mesh, device_dptr=ctx, space="device", barrier_kind=KIND, barrier_index=channel,
                                    order=ORDER)
            if KIND == "arrive" or KIND == "rendezvous_arrive":
                tle.distributed_barrier(mesh, device_dptr=ctx, space="device", barrier_kind="wait",
                                        barrier_index=channel, order="acquire")


@triton.jit
def _exchange(ctx, mesh: tl.constexpr, DISTANCE: tl.constexpr):
    tle.distributed_barrier(mesh, device_dptr=ctx, space="device", barrier_kind="peer_ready", peer_distance=DISTANCE)
    tle.distributed_barrier(mesh, device_dptr=ctx, space="device", barrier_kind="peer_done", peer_distance=DISTANCE)


@triton.jit
def _relay(src, buf, ctx, mesh: tl.constexpr, WORLD: tl.constexpr, COUNT: tl.constexpr):
    # Reusing the tile offsets can put both transfers into one slicing tree.
    # The first hop must complete before we read the predecessor's payload.
    rank = tle.shard_id(mesh, "device", device_dptr=ctx)
    peer = (rank + 1) % WORLD
    target = tle.remote(ctx, space="device", shard_id=peer, dtype=tl.float16, offset=0)
    tle.distributed_barrier(mesh, device_dptr=ctx, space="device")
    for tile in range(tl.cdiv(COUNT, 2048)):
        i = tile * 2048 + tl.arange(0, 2048)
        if COUNT % 2048 == 0:
            tl.store(target + i, tl.load(src + i))
        else:
            tl.store(target + i, tl.load(src + i, mask=i < COUNT, other=0.), mask=i < COUNT)
    tle.distributed_barrier(mesh, device_dptr=ctx, space="device")
    for tile in range(tl.cdiv(COUNT, 2048)):
        i = tile * 2048 + tl.arange(0, 2048)
        if COUNT % 2048 == 0:
            tl.store(target + COUNT + i, tl.load(buf + i))
        else:
            tl.store(target + COUNT + i, tl.load(buf + i, mask=i < COUNT, other=0.), mask=i < COUNT)
    tle.distributed_barrier(mesh, device_dptr=ctx, space="device")


def _check_relay(buf, ctx, mesh):
    rank, world = dist.get_rank(), dist.get_world_size()
    for count in (2048, 3 * 2048, 3 * 2048 - 32):
        src = torch.empty(count, dtype=buf.dtype, device=buf.device)
        results = []
        for epoch in range(16):
            buf.fill_(-1)
            src.fill_(epoch * world + rank)
            _relay[(1, )](src, buf, ctx, mesh, world, count, num_warps=4, buffer_size_limit=2048)
            results.append(buf[:2 * count + 32].clone())
        for epoch, result in enumerate(results):
            for hop in (1, 2):
                expected = epoch * world + (rank - hop) % world
                assert result[(hop - 1) * count:hop * count].eq(expected).all().item(), (count, epoch, hop)
            assert result[2 * count:].eq(-1).all().item()
        if rank == 0:
            print(f"PASS barrier between transfers, {count} elements, 16 snapshots", flush=True)


def run(pool):
    with torch.cuda.use_mem_pool(pool):
        buf = torch.empty(131072, device="cuda", dtype=torch.float16)
    ctx = tle.create_dist_tensor(buf)
    mesh = tle.device_mesh(tle.MeshConfig(device=dist.get_world_size()))
    names = {
        "sync": "BarrierSync", "sync_remote": "BarrierRemoteSync", "rendezvous": "Rendezvous", "arrive":
        "BarrierArrive", "rendezvous_arrive": "RendezvousArrive"
    }
    orders = {"relaxed": 1, "acquire": 2, "release": 3, "acq_rel": 4}
    cases = [(kind, order) for kind in names for order in orders if not kind.endswith("arrive") or order == "release"]
    # Check the actual device ABI before linking and inlining the calls.
    link = distributed.link_flagcx_device_ir
    seen = set()
    exchanges = set()

    def inspect(ir, path):
        calls = re.findall(r"call[^\n]*@flagcxIntra(\w+)S\([^\n]*?, i32 (\d+)\)", ir)
        seen.update((name, int(code)) for name, code in calls)
        pairs = re.findall(r"call[^\n]*@flagcxIntraPeerExchangeS\([^\n]*?, i32 (\d+), i32 (\d+)\)", ir)
        exchanges.update((int(distance), int(phase)) for distance, phase in pairs)
        return link(ir, path)

    with patch.object(distributed, "link_flagcx_device_ir", inspect):
        for i in range(101):
            for distance in range(1, dist.get_world_size()):
                if i == 0:
                    exchanges.clear()
                _exchange[(1, )](ctx, mesh, distance, num_warps=4)
                if i == 0:
                    torch.cuda.synchronize()
                    assert exchanges == {(distance, 0), (distance, 1)}, exchanges
            for kind, order in cases:
                if i == 0:
                    seen.clear()
                _orders[(2, )](ctx, mesh, kind, order, num_warps=4)
                if i == 0:
                    torch.cuda.synchronize()
                    expected = {(names[kind], orders[order])}
                    if kind.endswith("arrive"):
                        expected.add(("BarrierWait", 2))
                    assert seen == expected, (kind, order, seen, expected)
    _check_relay(buf, ctx, mesh)
    torch.cuda.synchronize()
    if dist.get_rank() == 0:
        print(f"PASS {len(cases)} order checks, {dist.get_world_size() - 1} distances, two channels, 101 repeats",
              flush=True)


if __name__ == "__main__":
    # Force a fresh link even when the caller already has a warm JIT cache.
    with tempfile.TemporaryDirectory() as cache, patch.dict(os.environ, TRITON_CACHE_DIR=cache):
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        run(tle.get_mem_pool(backend="kccl"))
        tle.cleanup_communicator()
