"""Dump the linked IR of the TLE signal kernel (compile only, no launch).

Mirrors debug_signal_hetcomm.py's host setup (hetero comm + CommRegister), then
warmups the kernel and prints the stages that contain FlagCX/ECCL calls.
"""

import os

import torch
import torch.distributed as dist
import triton
import triton.language as tl

import triton.experimental.tle.language as tle
import triton.experimental.tle.language.communication as comm

from _common import DEVICE, DEVICE_MODULE

MESH = tle.device_mesh(tle.MeshConfig(device=2))


@triton.jit
def signal_kernel(result_ptr, device_dptr: tl.constexpr, peer: tl.constexpr,
                  space: tl.constexpr):
    tle.signal(device_dptr, peer, slot_id=0, op="inc", space=space,
               group_kind="block", context_id=0)
    tl.store(result_ptr, 7)


def dump(title, text, patterns):
    print(f"===== {title} =====", flush=True)
    for line in str(text).splitlines():
        if any(p in line for p in patterns):
            print(line.rstrip()[:240], flush=True)


def main():
    comm.init_communicator()
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    DEVICE_MODULE.set_device(local_rank)

    pool = comm.get_mem_pool()
    with DEVICE_MODULE.use_mem_pool(pool):
        buf = (torch.arange(64, dtype=torch.float32, device=DEVICE) + rank * 1000).clone()
    nbytes = buf.numel() * 4

    handle = comm.flagcx.flagcxCommRegister(comm.comm, buf.data_ptr(), nbytes)
    reqs = comm.flagcxDevCommRequirements()
    reqs.barrierCount = 8
    reqs.intraBarrierCount = 8
    reqs.interBarrierCount = 8
    reqs.interContextCount = 4
    reqs.interSignalCount = 8
    reqs.interCounterCount = 8
    dev_comm = comm.flagcx.flagcxDevCommCreate(comm.comm, reqs)
    dev_mem = comm.flagcx.flagcxDevMemCreate(comm.comm, buf.data_ptr(), nbytes, None)
    mem_dptr = comm.flagcx.flagcxDevMemGetDevicePtr(dev_mem).value
    comm_dptr = comm.flagcx.flagcxDevCommGetDevicePtr(dev_comm).value

    from triton.runtime import DistributedRtContext
    ctx = DistributedRtContext(mem_dptr, comm_dptr)
    out = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    space = os.environ.get("SIGNAL_SPACE", "world")

    compiled = signal_kernel.warmup(out, device_dptr=ctx, peer=1, space=space,
                                    grid=(1,), num_ctas=1, num_warps=4)
    print("keys:", sorted(compiled.asm.keys()), flush=True)
    if rank == 0:
        dump("ttir", compiled.asm.get("ttir", ""),
             ("tle.signal", "tt.func", "call", "flagcx"))
        for stage in ("ttgir", "gcuir", "llir"):
            text = compiled.asm.get(stage)
            if text is None:
                continue
            dump(stage, text, ("flagcx", "eccl", "tcle", "llvm.call",
                               "llvm.atomic", "llvm.load", "llvm.store",
                               "inttoptr", "getelementptr"))
    dist.barrier()
    comm.flagcx.flagcxDevMemFreeDevicePtr(dev_mem)
    comm.flagcx.flagcxDevCommFreeDevicePtr(dev_comm)
    comm.flagcx.flagcxDevMemDestroy(comm.comm, dev_mem)
    comm.flagcx.flagcxDevCommDestroy(comm.comm, dev_comm)
    comm.flagcx.flagcxCommDeregister(comm.comm, handle)
    comm.cleanup_communicator()


if __name__ == "__main__":
    main()
