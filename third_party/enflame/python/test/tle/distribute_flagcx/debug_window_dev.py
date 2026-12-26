"""Read the ecclWindow_vidmem fields from the device side.

Writes only int32 values (GCU int64 stores are unreliable):

  field 0 : _winBase._impl          (ecclWindow_vidmem*)
  +8      : lsaFlatBase             (ptr, stored as hi/lo int32)
  +16     : lsaRank                 (int32)
  +20     : worldRank               (int32)
  +24     : stride4G                (uint32)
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
def window_probe(out32, mem_ptr):
    base = tl.cast(mem_ptr, tl.pointer_type(tl.int64))
    win = tl.load(base)  # _winBase._impl as an integer-ish pointer
    wp = tl.cast(win, tl.pointer_type(tl.int32))
    tl.store(out32 + 0, tl.load(wp + 2))  # lsaFlatBase low
    tl.store(out32 + 1, tl.load(wp + 3))  # lsaFlatBase high
    tl.store(out32 + 2, tl.load(wp + 4))  # lsaRank
    tl.store(out32 + 3, tl.load(wp + 5))  # worldRank
    tl.store(out32 + 4, tl.load(wp + 6))  # stride4G


def main():
    pool = tle.get_mem_pool()
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    DEVICE_MODULE.set_device(local_rank)
    with DEVICE_MODULE.use_mem_pool(pool):
        buf = (torch.arange(64, dtype=torch.float32, device=DEVICE) + rank * 1000).clone()
    device_dptr = tle.create_dist_tensor(buf)
    mem_ptr = int(device_dptr[0])
    out = torch.zeros(8, dtype=torch.int32, device=DEVICE)
    dist.barrier()
    window_probe[(1, )](out, mem_ptr, num_ctas=1, num_warps=1)
    synchronize()
    vals = [int(v) & 0xFFFFFFFF for v in out.cpu().tolist()]
    flat = (vals[1] << 32) | vals[0]
    stride = vals[4]
    peer = (local_rank + 1) % dist.get_world_size()
    self_alias = ((flat >> 32) << 32) | (flat & 0xFFFFFFFF)
    peer_alias = (((flat >> 32) + peer * stride) << 32) | (flat & 0xFFFFFFFF)
    print(
        f"[Rank {rank}] mem=0x{mem_ptr:x} local=0x{buf.data_ptr():x} "
        f"lsaFlatBase=0x{flat:x} lsaRank={vals[2]} worldRank={vals[3]} "
        f"stride4G=0x{vals[4]:x} self_alias=0x{self_alias:x} peer_alias=0x{peer_alias:x}", flush=True)

    import ctypes
    tops = ctypes.CDLL("/opt/tops/lib/libtopsrt.so.1")
    tops.topsPointerGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    tops.topsPointerGetAttribute.restype = ctypes.c_int
    for label, addr in (("self_alias", self_alias), ("peer_alias", peer_alias)):
        mt = ctypes.c_uint64(0)
        dp = ctypes.c_uint64(0)
        st_mt = tops.topsPointerGetAttribute(ctypes.byref(mt), 2, ctypes.c_void_p(addr))
        st_dp = tops.topsPointerGetAttribute(ctypes.byref(dp), 3, ctypes.c_void_p(addr))
        print(
            f"[Rank {rank}] {label}=0x{addr:x} memtype_status={st_mt} type={mt.value} "
            f"devptr_status={st_dp} devptr=0x{dp.value:x}", flush=True)
    tle.cleanup_communicator()


if __name__ == "__main__":
    main()
