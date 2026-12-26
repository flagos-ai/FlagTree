"""Read the host-side flagcxDevMemInternal / ecclWindow_vidmem fields.

Offsets follow flagcx/adaptor/include/device_api/flagcx_device_internal.h
(host struct) and the ECCL 4.1.2 device header layout:

  struct ecclWindow_vidmem {
    void*    winHost;        // +0
    char*    lsaFlatBase;    // +8
    int      lsaRank;        // +16
    int      worldRank;      // +20
    uint32_t stride4G;       // +24
  };
"""

import ctypes
import os

import torch
import torch.distributed as dist

import triton.experimental.tle.language as tle

from _common import DEVICE, DEVICE_MODULE

# flagcxDevMemInternal field offsets (x86_64)
WINDOW_OFF = 80
IPC_PEER_PTRS_OFF = 64


def u64(addr):
    return ctypes.c_uint64.from_address(addr).value


def u32(addr):
    return ctypes.c_uint32.from_address(addr).value


def main():
    pool = tle.get_mem_pool()
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    DEVICE_MODULE.set_device(local_rank)
    with DEVICE_MODULE.use_mem_pool(pool):
        buf = (torch.arange(64, dtype=torch.float32, device=DEVICE) + rank * 1000).clone()
    tle.create_dist_tensor(buf)

    import triton.experimental.tle.language.communication as comm
    dev_mem = comm.dev_mem
    base = dev_mem.value if hasattr(dev_mem, "value") else int(dev_mem)
    print(f"[Rank {rank}] dev_mem=0x{base:x} local_buf=0x{buf.data_ptr():x}", flush=True)

    ipc = u64(base + IPC_PEER_PTRS_OFF)
    window = u64(base + WINDOW_OFF)
    print(f"[Rank {rank}] ipcDevPeerPtrs=0x{ipc:x} window=0x{window:x}", flush=True)

    impl = u64(window)
    print(
        f"[Rank {rank}] ecclWindow=0x{impl:x} winHost=0x{u64(impl):x} "
        f"lsaFlatBase=0x{u64(impl + 8):x} lsaRank={u32(impl + 16)} "
        f"worldRank={u32(impl + 20)} stride4G=0x{u32(impl + 24):x}", flush=True)

    tle.cleanup_communicator()


if __name__ == "__main__":
    main()
