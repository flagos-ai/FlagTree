"""Enflame/GCU port of python/test/tle/unit/test_tle_d2d_barrier.py.

172 supports remote writes but not remote reads, so the test becomes:
put my rank value into the peer's buffer, run the FlagCX intra barrier, then
verify the peer's put landed in my local buffer.
"""

import sys

import pytest
import torch
import torch.distributed as dist
import triton
import triton.language as tl

import triton.experimental.tle.language as tle

from _common import DEVICE, DEVICE_MODULE, assert_asm, assert_ttir, synchronize

DEVICE_MESH = tle.device_mesh(tle.MeshConfig(device=2))
N = 8


@triton.jit()
def _barrier_d2d_kernel(device_dptr: tl.constexpr, mesh: tl.constexpr, peer: tl.constexpr,
                        slot: tl.constexpr):
    p = tle.remote(device_dptr, space="device", dtype=tl.float32, shard_id=peer,
                   offset=slot)  # type: ignore[arg-type]
    tl.store(p, tl.full((), 1.0, tl.float32) * slot)
    tle.distributed_barrier(mesh, device_dptr=device_dptr, space="device")  # type: ignore[arg-type]


def _ir_verify(device_dptr, peer, slot):
    compiled = _barrier_d2d_kernel.warmup(device_dptr=device_dptr, mesh=DEVICE_MESH, peer=peer,
                                          slot=slot, grid=(1,), num_ctas=1, num_warps=4)
    assert_ttir(compiled, "distributed_barrier")
    assert_ttir(compiled, "remote_pointers")
    assert_asm(compiled, "flagcxDevBarrierSync")
    assert_asm(compiled, "flagcxGetIntraPointerC")


def _runtime_verify(buf, device_dptr, peer, slot, rank):
    dist.barrier()
    _barrier_d2d_kernel[(1,)](device_dptr=device_dptr, mesh=DEVICE_MESH, peer=peer, slot=slot,
                              num_ctas=1, num_warps=4)
    synchronize()
    dist.barrier()

    values = buf.cpu()
    got = values[peer].item()
    expected = float(peer)
    if got == expected:
        print(f"[Rank {rank}] [PASSED] peer {peer} put visible after barrier "
              f"(buf[{peer}]={got})", flush=True)
    else:
        print(f"[Rank {rank}] [FAILED] expected buf[{peer}]={expected}, got {got}", flush=True)
        sys.exit(1)


class TestD2DBarrier:

    @pytest.mark.skip_if_tle_unsupported("shard_id", "remote", "distributed_barrier")
    def test_tle_d2d_barrier(self):
        mem_pool = tle.get_mem_pool()
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        local_rank = int(__import__("os").environ.get("LOCAL_RANK", rank))
        DEVICE_MODULE.set_device(local_rank)
        peer = (local_rank + 1) % world_size

        with DEVICE_MODULE.use_mem_pool(mem_pool):
            buf = torch.full((N,), -1.0, dtype=torch.float32, device=DEVICE).clone()
        device_dptr = tle.create_dist_tensor(buf)

        _ir_verify(device_dptr, peer, local_rank)
        _runtime_verify(buf, device_dptr, peer, local_rank, rank)
        tle.cleanup_communicator()


if __name__ == "__main__":
    TestD2DBarrier().test_tle_d2d_barrier()
