"""Retry the cross-rank LSA read after enabling peer access between the cards."""

import ctypes
import os

import torch
import torch.distributed as dist
import triton
import triton.language as tl

import triton.experimental.tle.language as tle
import triton.experimental.tle.language.communication as comm

from _common import DEVICE, DEVICE_MODULE, synchronize

MESH = tle.device_mesh(tle.MeshConfig(device=2))


@triton.jit
def read_remote_kernel(out_ptr, device_dptr: tl.constexpr, mesh: tl.constexpr, peer: tl.constexpr):
    p = tle.remote(device_dptr, space="device", dtype=tl.float32, shard_id=peer, offset=0)
    value = tl.load(p)
    tl.store(out_ptr, value)


def main():
    comm.init_communicator()
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    DEVICE_MODULE.set_device(local_rank)

    tops = ctypes.CDLL("/opt/tops/lib/libtopsrt.so.1")
    tops.topsDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
    tops.topsDeviceEnablePeerAccess.restype = ctypes.c_int
    peer_dev = (local_rank + 1) % DEVICE_MODULE.device_count()
    status = tops.topsDeviceEnablePeerAccess(peer_dev, 0)
    print(f"[Rank {rank}] topsDeviceEnablePeerAccess({peer_dev}) status={status}", flush=True)

    pool = comm.get_mem_pool()
    with DEVICE_MODULE.use_mem_pool(pool):
        buf = (torch.arange(64, dtype=torch.float32, device=DEVICE) + rank * 1000).clone()
    device_dptr = tle.create_dist_tensor(buf)
    peer = (local_rank + 1) % dist.get_world_size()
    out = torch.zeros(1, dtype=torch.float32, device=DEVICE)
    dist.barrier()
    read_remote_kernel[(1,)](out, device_dptr=device_dptr, mesh=MESH, peer=peer,
                             num_ctas=1, num_warps=4)
    synchronize()
    expected = peer * 1000
    print(f"[Rank {rank}] peer={peer} loaded={out.item()} expected={expected}", flush=True)
    comm.cleanup_communicator()


if __name__ == "__main__":
    main()
