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
            tle.distributed_barrier(mesh, device_dptr=ctx, space="device",
                                    barrier_kind=KIND, barrier_index=channel, order=ORDER)
            if KIND == "arrive" or KIND == "rendezvous_arrive":
                tle.distributed_barrier(mesh, device_dptr=ctx, space="device",
                                        barrier_kind="wait", barrier_index=channel, order="acquire")


@triton.jit
def _exchange(ctx, mesh: tl.constexpr, DISTANCE: tl.constexpr):
    tle.distributed_barrier(mesh, device_dptr=ctx, space="device",
                            barrier_kind="peer_ready", peer_distance=DISTANCE)
    tle.distributed_barrier(mesh, device_dptr=ctx, space="device",
                            barrier_kind="peer_done", peer_distance=DISTANCE)


def run(pool):
    with torch.cuda.use_mem_pool(pool):
        buf = torch.empty(131072, device="cuda", dtype=torch.float16)
    ctx = tle.create_dist_tensor(buf)
    mesh = tle.device_mesh(tle.MeshConfig(device=dist.get_world_size()))
    names = {"sync": "BarrierSync", "sync_remote": "BarrierRemoteSync",
             "rendezvous": "Rendezvous", "arrive": "BarrierArrive",
             "rendezvous_arrive": "RendezvousArrive"}
    orders = {"relaxed": 1, "acquire": 2, "release": 3, "acq_rel": 4}
    cases = [(kind, order) for kind in names for order in orders
             if not kind.endswith("arrive") or order == "release"]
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
                _exchange[(1,)](ctx, mesh, distance, num_warps=4)
                if i == 0:
                    torch.cuda.synchronize()
                    assert exchanges == {(distance, 0), (distance, 1)}, exchanges
            for kind, order in cases:
                if i == 0:
                    seen.clear()
                _orders[(2,)](ctx, mesh, kind, order, num_warps=4)
                if i == 0:
                    torch.cuda.synchronize()
                    expected = {(names[kind], orders[order])}
                    if kind.endswith("arrive"):
                        expected.add(("BarrierWait", 2))
                    assert seen == expected, (kind, order, seen, expected)
    torch.cuda.synchronize()
    if dist.get_rank() == 0:
        print(f"PASS {len(cases)} order checks, {dist.get_world_size() - 1} distances, two channels, 101 repeats", flush=True)


if __name__ == "__main__":
    # Force a fresh link even when the caller already has a warm JIT cache.
    with tempfile.TemporaryDirectory() as cache, patch.dict(os.environ, TRITON_CACHE_DIR=cache):
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        run(tle.get_mem_pool(backend="kccl"))
        tle.cleanup_communicator()
