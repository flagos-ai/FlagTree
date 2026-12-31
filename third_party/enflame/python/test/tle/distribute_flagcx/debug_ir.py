"""Dump the TTIR/LLIR of the d2d read kernel (compile only, no launch)."""

import os
import re

import torch
import torch.distributed as dist
import triton
import triton.language as tl

import triton.experimental.tle.language as tle

from _common import DEVICE, DEVICE_MODULE

MESH = tle.device_mesh(tle.MeshConfig(device=2))


@triton.jit
def read_remote_kernel(out_ptr, device_dptr: tl.constexpr, mesh: tl.constexpr, peer: tl.constexpr):
    p = tle.remote(device_dptr, space="device", dtype=tl.float32, shard_id=peer, offset=0)
    value = tl.load(p)
    tl.store(out_ptr, value)


def show(title, text, patterns=("remote_pointers", "flagcxGetIntraPointerC", "int2ptr", "ptr2int", "inttoptr",
                                "extern_device_call", "gcu.int2ptr", "call")):
    print(f"---- {title} ----", flush=True)
    for line in text.splitlines():
        if any(pat in line for pat in patterns):
            print(line.rstrip()[:220], flush=True)


def main():
    pool = tle.get_mem_pool()
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    DEVICE_MODULE.set_device(local_rank)
    with DEVICE_MODULE.use_mem_pool(pool):
        buf = (torch.arange(64, dtype=torch.float32, device=DEVICE) + rank * 1000).clone()
    device_dptr = tle.create_dist_tensor(buf)
    print(
        f"[Rank {rank}] ctx packed={[hex(v) for v in device_dptr.get_packed_data()]} "
        f"local_buf=0x{buf.data_ptr():x}", flush=True)
    out = torch.zeros(1, dtype=torch.float32, device=DEVICE)
    compiled = read_remote_kernel.warmup(out, device_dptr=device_dptr, mesh=MESH, peer=1, grid=(1, ), num_ctas=1,
                                         num_warps=4)
    print("---- ttir full ----", flush=True)
    print(str(compiled.asm["ttir"]), flush=True)
    print("---- llir head ----", flush=True)
    llir = str(compiled.asm["llir"]).splitlines()
    print("\n".join(llir[:80]), flush=True)
    print(f"[Rank {rank}] dumped", flush=True)
    dist.barrier()
    tle.cleanup_communicator()


if __name__ == "__main__":
    main()
