"""Diagnose remote access: read through the FlagCX intra pointer.

READ_PEER=self reads the local rank's own buffer through the symmetric
mapping; READ_PEER=other reads the next rank. No int64 values are printed
(GCU int64 support is limited), only the loaded float.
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
def read_remote_kernel(out_ptr, device_dptr: tl.constexpr, mesh: tl.constexpr, peer: tl.constexpr):
    p = tle.remote(device_dptr, space="device", dtype=tl.float32, shard_id=peer, offset=0)
    value = tl.load(p)
    tl.store(out_ptr, value)


def main():
    pool = tle.get_mem_pool()
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    DEVICE_MODULE.set_device(local_rank)
    with DEVICE_MODULE.use_mem_pool(pool):
        buf = (torch.arange(64, dtype=torch.float32, device=DEVICE) + rank * 1000).clone()
    device_dptr = tle.create_dist_tensor(buf)
    out = torch.zeros(1, dtype=torch.float32, device=DEVICE)
    dist.barrier()

    mode = os.environ.get("READ_PEER", "self")
    peer = local_rank if mode == "self" else (local_rank + 1) % dist.get_world_size()
    print(f"[Rank {rank}] mode={mode} peer={peer} local={buf.data_ptr():#x}", flush=True)
    read_remote_kernel[(1, )](out, device_dptr=device_dptr, mesh=MESH, peer=peer, num_ctas=1, num_warps=4)
    synchronize()
    print(f"[Rank {rank}] loaded={out.item()}", flush=True)
    tle.cleanup_communicator()


if __name__ == "__main__":
    main()
