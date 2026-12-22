"""Confirm the supported direction on 172: remote write (put) via IntraPointerC.

Each rank stores its own rank value into the peer's symmetric buffer at slot
= its local rank, then every rank reads its LOCAL buffer at the peer's slot.
No remote read is performed.
"""

import os

import torch
import torch.distributed as dist
import triton
import triton.language as tl

import triton.experimental.tle.language as tle

from _common import DEVICE, DEVICE_MODULE, synchronize

MESH = tle.device_mesh(tle.MeshConfig(device=2))


@triton.jit
def put_kernel(device_dptr: tl.constexpr, mesh: tl.constexpr, peer: tl.constexpr, slot: tl.constexpr):
    p = tle.remote(device_dptr, space="device", dtype=tl.float32, shard_id=peer,
                   offset=slot)  # type: ignore[arg-type]
    tl.store(p, tl.full((), 1.0, tl.float32) * slot)


def main():
    pool = tle.get_mem_pool()
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world_size = dist.get_world_size()
    DEVICE_MODULE.set_device(local_rank)
    with DEVICE_MODULE.use_mem_pool(pool):
        buf = torch.full((64,), -1.0, dtype=torch.float32, device=DEVICE).clone()
    device_dptr = tle.create_dist_tensor(buf)
    peer = (local_rank + 1) % world_size
    dist.barrier()
    put_kernel[(1,)](device_dptr=device_dptr, mesh=MESH, peer=peer, slot=local_rank,
                     num_ctas=1, num_warps=4)
    synchronize()
    dist.barrier()
    values = buf.cpu()
    got = values[peer].item()
    expected = float(peer)
    print(f"[Rank {rank}] peer={peer} buf[{peer}]={got} expected={expected} "
          f"buf[:4]={values[:4].tolist()}", flush=True)
    if got == expected:
        print(f"[Rank {rank}] PUT PASSED", flush=True)
    else:
        print(f"[Rank {rank}] PUT FAILED", flush=True)
    tle.cleanup_communicator()


if __name__ == "__main__":
    main()
