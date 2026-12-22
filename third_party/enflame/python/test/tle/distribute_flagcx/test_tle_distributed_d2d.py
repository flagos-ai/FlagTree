"""Enflame/GCU port of python/test/tle/unit/test_tle_distributed_d2d.py.

172 only supports the remote-WRITE direction through
flagcxGetIntraPointerC; remote reads fault on the device (SIP error). So this
port verifies a put: every rank stores its own rank value into the peer's
symmetric buffer, then reads its LOCAL buffer at the peer's slot.
"""

import os
import sys

import torch
import torch.distributed as dist
import triton
import triton.language as tl

import triton.experimental.tle.language as tle

from _common import DEVICE, DEVICE_MODULE, assert_asm, assert_ttir, synchronize

MESH = tle.device_mesh(tle.MeshConfig(device=2))
N = 64


@triton.jit
def put_kernel(device_dptr: tl.constexpr, mesh: tl.constexpr, peer: tl.constexpr,
               slot: tl.constexpr, N: tl.constexpr):
    p = tle.remote(device_dptr, space="device", dtype=tl.float32, shard_id=peer,
                   offset=slot)  # type: ignore[arg-type]
    tl.store(p, tl.full((), 1.0, tl.float32) * slot)


def _ir_verify(device_dptr, peer, slot):
    compiled = put_kernel.warmup(device_dptr=device_dptr, mesh=MESH, peer=peer, slot=slot,
                                 N=N, grid=(1,), num_ctas=1, num_warps=4)
    assert_ttir(compiled, "remote_pointers")
    assert_asm(compiled, "flagcxGetIntraPointerC")


def main():
    pool = tle.get_mem_pool()
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world_size = dist.get_world_size()
    DEVICE_MODULE.set_device(local_rank)

    print(f"[Rank {rank}] Starting D2D put test (world_size={world_size})", flush=True)
    with DEVICE_MODULE.use_mem_pool(pool):
        buf = torch.full((N,), -1.0, dtype=torch.float32, device=DEVICE).clone()
    print(f"[Rank {rank}] buf data_ptr={buf.data_ptr():#x}", flush=True)

    device_dptr = tle.create_dist_tensor(buf)
    peer = (local_rank + 1) % world_size

    _ir_verify(device_dptr, peer, local_rank)

    dist.barrier()
    put_kernel[(1,)](device_dptr=device_dptr, mesh=MESH, peer=peer, slot=local_rank, N=N,
                     num_ctas=1, num_warps=4)
    synchronize()
    dist.barrier()

    values = buf.cpu()
    got = values[peer].item()
    expected = float(peer)
    print(f"[Rank {rank}] peer={peer} buf[{peer}]={got} expected={expected} "
          f"buf[:4]={values[:4].tolist()}", flush=True)
    if got != expected:
        print(f"[Rank {rank}] FAILED", flush=True)
        sys.exit(1)
    print(f"[Rank {rank}] PASSED: remote put visible in local buffer", flush=True)

    tle.cleanup_communicator()
    print(f"[Rank {rank}] Done", flush=True)


if __name__ == "__main__":
    main()
