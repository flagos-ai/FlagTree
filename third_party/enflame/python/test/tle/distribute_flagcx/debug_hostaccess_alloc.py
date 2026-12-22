"""Test cross-rank FlagCX LSA read with a topsMallocHostAccessable buffer.

The 172 IPC notes say plain topsMalloc memory cannot be attached across cards;
only topsExtMallocWithFlags(topsMallocHostAccessable) works. This script
allocates the symmetric buffer that way (instead of flagcxMemAlloc) and runs
the same remote-read kernel.
"""

import ctypes
import os

import torch
import torch.distributed as dist
import triton
import triton.language as tl

import triton.experimental.tle.language as tle
import triton.experimental.tle.language.communication as comm

from _common import DEVICE, DEVICE_MODULE, synchronize

TOPS_MALLOC_HOST_ACCESSIBLE = 0x20
MESH = tle.device_mesh(tle.MeshConfig(device=2))
N = 64


@triton.jit
def fill_kernel(ptr_i64, base, n: tl.constexpr):
    p = tl.cast(ptr_i64, tl.pointer_type(tl.float32))
    offs = tl.arange(0, n)
    tl.store(p + offs, base + offs.to(tl.float32))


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

    nbytes = N * 4
    tops = ctypes.CDLL("/opt/tops/lib/libtopsrt.so.1")
    tops.topsExtMallocWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                                            ctypes.c_uint]
    tops.topsExtMallocWithFlags.restype = ctypes.c_int
    buf = ctypes.c_void_p(0)
    status = tops.topsExtMallocWithFlags(ctypes.byref(buf), nbytes, TOPS_MALLOC_HOST_ACCESSIBLE)
    print(f"[Rank {rank}] topsExtMallocWithFlags status={status} ptr=0x{buf.value:x}", flush=True)
    if status != 0 or not buf.value:
        raise SystemExit("allocation failed")

    fill_kernel[(1,)](buf.value, float(rank * 1000), n=N, num_ctas=1, num_warps=1)
    synchronize()

    win = comm.flagcx.flagcxCommWindowRegister(comm.comm, buf.value, nbytes,
                                               comm.FLAGCX_WIN_COLL_SYMMETRIC)
    print(f"[Rank {rank}] window registered", flush=True)
    reqs = comm.flagcxDevCommRequirements()
    dev_comm = comm.flagcx.flagcxDevCommCreate(comm.comm, reqs)
    dev_mem = comm.flagcx.flagcxDevMemCreate(comm.comm, buf.value, nbytes, win)
    mem_dptr = comm.flagcx.flagcxDevMemGetDevicePtr(dev_mem).value
    comm_dptr = comm.flagcx.flagcxDevCommGetDevicePtr(dev_comm).value
    print(f"[Rank {rank}] dev pointers mem=0x{mem_dptr:x} comm=0x{comm_dptr:x}", flush=True)

    from triton.runtime import DistributedRtContext
    ctx = DistributedRtContext(mem_dptr, comm_dptr)
    peer = (local_rank + 1) % dist.get_world_size()
    out = torch.zeros(1, dtype=torch.float32, device=DEVICE)
    dist.barrier()
    read_remote_kernel[(1,)](out, device_dptr=ctx, mesh=MESH, peer=peer, num_ctas=1, num_warps=4)
    synchronize()
    expected = peer * 1000
    print(f"[Rank {rank}] peer={peer} loaded={out.item()} expected={expected}", flush=True)

    lib = comm.flagcx
    lib.flagcxDevMemFreeDevicePtr(dev_mem)
    lib.flagcxDevCommFreeDevicePtr(dev_comm)
    lib.flagcxDevMemDestroy(comm.comm, dev_mem)
    lib.flagcxDevCommDestroy(comm.comm, dev_comm)
    lib.flagcxCommWindowDeregister(comm.comm, win)
    tops.topsFree.argtypes = [ctypes.c_void_p]
    tops.topsFree(buf)
    comm.cleanup_communicator()


if __name__ == "__main__":
    main()
