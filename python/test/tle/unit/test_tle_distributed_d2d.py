import os

import torch
import torch.distributed as dist
import triton
import triton.language as tl

import triton.experimental.tle.language as tle

DEVICE = tle.device_type
# MUSA rejects constexpr-folded absolute device addresses inside kernels.
# Lite mode injects device_comm/mem via runtime args instead of constexpr VA.
_LITE_DIST = os.getenv("FLAGTREE_LITE_DIST", "").strip().upper() in {"1", "ON", "TRUE"}
_USE_RUNTIME_DEVICE_DPTR = DEVICE in ("musa", "mtgpu") and not _LITE_DIST


@triton.jit
def lsa_read_kernel(
    output_ptr,
    device_dptr: tl.constexpr,
    N: tl.constexpr,
    MY_RANK: tl.constexpr,
    N_RANKS: tl.constexpr,
):
    pid = tl.program_id(0)
    peer = (MY_RANK + 1) % N_RANKS

    remote_mem = tle.remote(
        device_dptr,
        space="device",
        dtype=tl.float32,
        shard_id=peer,
        offset=pid,
    )
    val = tl.load(remote_mem)
    tl.store(output_ptr + pid, val)


@triton.jit(do_not_specialize=["mem_ptr", "comm_ptr"])
def lsa_read_kernel_runtime(
    output_ptr,
    mem_ptr,
    comm_ptr,
    N: tl.constexpr,
    MY_RANK: tl.constexpr,
    N_RANKS: tl.constexpr,
):
    device_dptr = (mem_ptr, comm_ptr)
    pid = tl.program_id(0)
    peer = (MY_RANK + 1) % N_RANKS

    remote_mem = tle.remote(
        device_dptr,
        space="device",
        dtype=tl.float32,
        shard_id=peer,
        offset=pid,
    )
    val = tl.load(remote_mem)
    tl.store(output_ptr + pid, val)


def main():
    mem_pool = tle.get_mem_pool()

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.get_device_module(DEVICE).set_device(local_rank)

    print(f"[Rank {rank}] Starting D2D test (world_size={world_size})")

    N = 64

    with torch.get_device_module(DEVICE).use_mem_pool(mem_pool):
        # torch.arange may return only 512-byte aligned memory, but FlagCX
        # symmetric window / flagcxGetIntraPointerC requires 4KB page aligned
        # buffers. Clone to force reallocation with proper alignment.
        buf_tensor = (torch.arange(N, dtype=torch.float32, device=DEVICE) + rank * 1000).clone()

    print(f"[Rank {rank}] buf_tensor info: "
          f"data_ptr={buf_tensor.data_ptr():#x}, "
          f"is_contiguous={buf_tensor.is_contiguous()}, "
          f"storage_offset={buf_tensor.storage_offset()}, "
          f"stride={buf_tensor.stride()}, "
          f"sample={buf_tensor[:4].tolist()}")

    device_dptr = tle.create_dist_tensor(buf_tensor)

    output = torch.zeros(N, dtype=torch.float32, device=DEVICE)

    dist.barrier()

    grid = (N, )
    if _USE_RUNTIME_DEVICE_DPTR:
        mem_ptr, comm_ptr = tle.runtime_device_dptr(device_dptr)
        lsa_read_kernel_runtime[grid](
            output,
            mem_ptr,
            comm_ptr,
            N=N,
            MY_RANK=rank,
            N_RANKS=world_size,
        )
    else:
        lsa_read_kernel[grid](
            output,
            device_dptr=device_dptr,
            N=N,
            MY_RANK=rank,
            N_RANKS=world_size,
        )
    torch.get_device_module(DEVICE).synchronize()

    import sys
    peer_rank = (rank + 1) % world_size
    expected = torch.arange(N, dtype=torch.float32, device=DEVICE) + peer_rank * 1000
    if torch.allclose(output, expected):
        print(f"[Rank {rank}] PASSED: read peer rank {peer_rank}")
        print(f"[Rank {rank}] sample output[:4] = {output[:4].tolist()}")
    else:
        print(f"[Rank {rank}] FAILED: read peer rank {peer_rank}")
        print(f"[Rank {rank}] expected[:4] = {expected[:4].tolist()}")
        print(f"[Rank {rank}] output[:4] = {output[:4].tolist()}")
        sys.exit(1)

    try:
        tle.cleanup_communicator()
    except RuntimeError as err:
        # FlagCX MUSA currently returns Not supported for CommDestroy.
        print(f"[Rank {rank}] cleanup ignored: {err}")
    print(f"[Rank {rank}] Done")


if __name__ == "__main__":
    main()
