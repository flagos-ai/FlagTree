"""Signal on 172 via the hetero-comm / Net path (no symmetric window).

Mirrors the FlagCX enflame inter tests: FLAGCX_USE_HETERO_COMM=1 +
FLAGCX_P2P_DISABLE=1, buffer registered with flagcxCommRegister (one-sided MR)
instead of flagcxCommWindowRegister, then DevMemCreate with a null window.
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

MESH = tle.device_mesh(tle.MeshConfig(device=2))


@triton.jit
def signal_kernel(result_ptr, device_dptr: tl.constexpr, peer: tl.constexpr,
                  space: tl.constexpr):
    tle.signal(device_dptr, peer, slot_id=0, op="inc", space=space,
               group_kind="block", context_id=0)
    tl.store(result_ptr, 7)


def main():
    comm.init_communicator()
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world_size = dist.get_world_size()
    DEVICE_MODULE.set_device(local_rank)

    pool = comm.get_mem_pool()
    with DEVICE_MODULE.use_mem_pool(pool):
        buf = (torch.arange(64, dtype=torch.float32, device=DEVICE) + rank * 1000).clone()
    nbytes = buf.numel() * 4

    handle = comm.flagcx.flagcxCommRegister(comm.comm, buf.data_ptr(), nbytes)
    print(f"[Rank {rank}] CommRegister handle={handle}", flush=True)

    reqs = comm.flagcxDevCommRequirements()
    reqs.intraMulticast = False
    reqs.barrierCount = 8
    reqs.intraBarrierCount = 8
    reqs.interBarrierCount = 8
    reqs.interForceEnable = False
    reqs.interContextCount = 4
    reqs.interSignalCount = 8
    reqs.interCounterCount = 8
    dev_comm = comm.flagcx.flagcxDevCommCreate(comm.comm, reqs)
    dev_mem = comm.flagcx.flagcxDevMemCreate(comm.comm, buf.data_ptr(), nbytes, None)
    mem_dptr = comm.flagcx.flagcxDevMemGetDevicePtr(dev_mem).value
    comm_dptr = comm.flagcx.flagcxDevCommGetDevicePtr(dev_comm).value
    print(f"[Rank {rank}] mem=0x{mem_dptr:x} comm=0x{comm_dptr:x}", flush=True)

    from triton.runtime import DistributedRtContext
    ctx = DistributedRtContext(mem_dptr, comm_dptr)
    peer = (local_rank + 1) % world_size
    space = os.environ.get("SIGNAL_SPACE", "world")
    out = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    dist.barrier()
    signal_kernel[(1,)](out, device_dptr=ctx, peer=peer, space=space, num_ctas=1, num_warps=4)
    synchronize()
    print(f"[Rank {rank}] space={space} peer={peer} result={out.item()}", flush=True)
    dist.barrier()

    comm.flagcx.flagcxDevMemFreeDevicePtr(dev_mem)
    comm.flagcx.flagcxDevCommFreeDevicePtr(dev_comm)
    comm.flagcx.flagcxDevMemDestroy(comm.comm, dev_mem)
    comm.flagcx.flagcxDevCommDestroy(comm.comm, dev_comm)
    comm.flagcx.flagcxCommDeregister(comm.comm, handle)
    comm.cleanup_communicator()


if __name__ == "__main__":
    main()
