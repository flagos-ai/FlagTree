"""TLE-Raw TOPS Backend: efshmem GEMM all-reduce -- inter-node variant (design A).

Algorithm
---------
1. every rank computes its GEMM partial into its own slice of a symmetric
   buffer: `slots[rank]` (`M x N`);
2. one block per peer pushes the whole partial with a device-side
   `efshmemx_putmem_signal_block` into the *same symmetric address* on that
   peer, setting that peer's `signals[rank] = epoch`;
3. every rank waits until `signals[i] >= epoch` for all i, then sums the
   `world_size` slots locally into `ar_out`.

Why this works across nodes: the only addressing used is symmetric (the source
pointer plus the `pe` argument), so `efshmem_ptr` -- which returns NULL across
nodes -- is never needed. Cost: `world_size x M x N` of symmetric memory per PE
and one full partial pushed to every PE per iteration.

Intra-node is the same code; keep using `03-gemm-ar.py` for the
peer-pointer/host-memcpy variant.
"""

import argparse
import ctypes
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language.raw as tle_raw
from triton.experimental.tle.raw import dialect

from triton.experimental.tle.raw.tops.efshmem.utils import (
    init_efshmem_by_torch_pg,
    init_torch_distributed,
    load_common_host,
    load_host,
    resolve_gcu_device,
    tensor_from_pointer,
)

_HERE = Path(__file__).parent


def _stream_handle(stream) -> int:
    for attr in ("gcu_stream", "cuda_stream"):
        handle = getattr(stream, attr, None)
        if handle is not None:
            return int(handle)
    raise AttributeError(f"cannot get a raw stream handle from {stream!r}")


@dialect(
    name="tops",
    library="efshmem",
    file=_HERE / "03-gemm-ar-inter-device.tops",
    extern_func_name="ar_inter_putmem_signal",
    deferred=True,
)
def ar_inter_putmem_signal(*args, **kwargs):
    ...


@triton.jit
def _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M):
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.jit
def gemm_partial_producer(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    GROUP_SIZE_M: tl.constexpr,
    NUM_GEMM_SMS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = num_pid_m * num_pid_n
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    offs_m = tl.arange(0, BLOCK_SIZE_M)
    offs_n = tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    dtype = c_ptr.dtype.element_ty

    for tile_id in range(start_pid, num_tiles, NUM_GEMM_SMS):
        pid_m, pid_n = _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M)
        offs_am = pid_m * BLOCK_SIZE_M
        offs_bn = pid_n * BLOCK_SIZE_N

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for ki in range(k_tiles):
            offs_kv = ki * BLOCK_SIZE_K
            a_ptrs = a_ptr + (offs_am + offs_m)[:, None] * stride_am + \
                (offs_kv + offs_k)[None, :] * stride_ak
            a = tl.load(a_ptrs, mask=(offs_am + offs_m)[:, None] < M, other=0.0)
            b_ptrs = b_ptr + (offs_kv + offs_k)[:, None] * stride_bk + \
                (offs_bn + offs_n)[None, :] * stride_bn
            b = tl.load(b_ptrs, mask=(offs_bn + offs_n)[None, :] < N, other=0.0)
            accumulator = tl.dot(a, b, accumulator)

        c = accumulator.to(dtype)
        c_ptrs = c_ptr + (offs_am + offs_m)[:, None] * stride_cm + \
            (offs_bn + offs_n)[None, :] * stride_cn
        tl.store(
            c_ptrs,
            c,
            mask=((offs_am + offs_m)[:, None] < M) & ((offs_bn + offs_n)[None, :] < N),
        )


@triton.jit(do_not_specialize=["nbytes", "epoch", "rank", "elems"])
def push_partial_kernel(
    slots,
    signals,
    nbytes,
    epoch,
    rank,
    elems,
):
    """Block `pid` pushes this rank's whole partial to peer `pid`."""
    peer = tl.program_id(axis=0)
    src = slots + rank * elems
    epoch_u64 = tl.cast(epoch, tl.uint64)
    tle_raw.call(
        ar_inter_putmem_signal,
        [src, src, nbytes, signals + rank, epoch_u64, peer],
        output_indices=[],
    )


@triton.jit(do_not_specialize=["elems", "world_size"])
def sum_slots_kernel(
    slots,
    ar_out,
    elems,
    world_size,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < elems
    accumulator = tl.zeros((BLOCK, ), dtype=tl.float32)
    for i in range(world_size):
        value = tl.load(slots + i * elems + offs, mask=mask, other=0.0)
        accumulator += value.to(tl.float32)
    tl.store(ar_out + offs, accumulator.to(ar_out.dtype.element_ty), mask=mask)


def configure_host_library(host):
    host.ar_inter_workspace_create.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    host.ar_inter_workspace_create.restype = ctypes.c_int
    host.ar_inter_workspace_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    host.ar_inter_workspace_destroy.restype = ctypes.c_int
    host.ar_inter_signal_wait_until_on_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ]
    host.ar_inter_signal_wait_until_on_stream.restype = None


def create_workspace(host, M, N, world_size, dtype, device):
    slots_ptr = ctypes.c_void_p()
    signals_ptr = ctypes.c_void_p()
    result = host.ar_inter_workspace_create(
        M * N,
        dtype.itemsize,
        world_size,
        ctypes.byref(slots_ptr),
        ctypes.byref(signals_ptr),
    )
    assert result == 0, f"workspace allocation failed: {result}"

    slots = tensor_from_pointer(slots_ptr, (world_size * M, N), dtype, device)
    signals = tensor_from_pointer(signals_ptr, (world_size, ), torch.uint64, device)
    return slots_ptr, signals_ptr, slots, signals


def parse_args():
    parser = argparse.ArgumentParser(description="efshmem GEMM allreduce, inter-node (TOPS)")
    parser.add_argument("--M", type=int, default=1024)
    parser.add_argument("--N", type=int, default=1024)
    parser.add_argument("--K-per-rank", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--case", choices=("check", "perf"), default="check")
    return parser.parse_args()


def main():
    args = parse_args()
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    for var, val in (("RANK", rank), ("LOCAL_RANK", local_rank), ("WORLD_SIZE", world_size)):
        os.environ.setdefault(var, str(val))

    M = args.M
    N = args.N
    K_per_rank = args.K_per_rank
    BLOCK_M = 128
    BLOCK_N = 256
    BLOCK_K = 64
    SUM_BLOCK = 8192

    assert world_size >= 2, "GEMM all-reduce requires at least two PEs"

    # Several PEs may share one GCU (efshmem MPG), so the device index is not
    # the local rank.
    device_index = resolve_gcu_device(local_rank)
    device = torch.device("gcu", device_index)
    torch.gcu.set_device(device_index)

    group = init_torch_distributed()
    host = load_host(_HERE / "03-gemm-ar-inter-host.cc")
    common = load_common_host()
    configure_host_library(host)
    init_efshmem_by_torch_pg(common, group)

    dtype = torch.float16
    torch.manual_seed(1234 + rank)
    a = torch.randn((M, K_per_rank), dtype=dtype, device=device) * 0.1
    b = torch.randn((K_per_rank, N), dtype=dtype, device=device) * 0.1

    slots_ptr, signals_ptr, slots, signals = create_workspace(host, M, N, world_size, dtype, device)
    local_partial = slots[rank * M:(rank + 1) * M]
    ar_out = torch.empty((M, N), dtype=dtype, device=device)
    elems = M * N
    nbytes = elems * dtype.itemsize
    signal_item = ctypes.sizeof(ctypes.c_uint64)

    compute_stream = torch.gcu.Stream(device=device)
    comm_stream = torch.gcu.Stream(device=device, priority=-1)

    device_sms = torch.gcu.get_device_properties(device).multi_processor_count
    num_tiles = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
    num_gemm_sms = min(num_tiles, device_sms)

    def run_once(epoch):
        current_stream = torch.gcu.current_stream(device)
        compute_stream.wait_stream(current_stream)
        comm_stream.wait_stream(current_stream)

        with torch.gcu.stream(compute_stream):
            gemm_partial_producer[(num_gemm_sms, )](
                a,
                b,
                local_partial,
                M,
                N,
                K_per_rank,
                a.stride(0),
                a.stride(1),
                b.stride(0),
                b.stride(1),
                local_partial.stride(0),
                local_partial.stride(1),
                GROUP_SIZE_M=8,
                NUM_GEMM_SMS=num_gemm_sms,
                BLOCK_SIZE_M=BLOCK_M,
                BLOCK_SIZE_N=BLOCK_N,
                BLOCK_SIZE_K=BLOCK_K,
                num_warps=4,
                num_stages=3,
            )

        comm_handle = ctypes.c_void_p(_stream_handle(comm_stream))
        with torch.gcu.stream(comm_stream):
            push_partial_kernel[(world_size, )](
                slots,
                signals,
                nbytes,
                epoch,
                rank,
                elems,
                num_warps=4,
            )
            # Every peer (including ourselves) has signalled its slot.
            for peer in range(world_size):
                host.ar_inter_signal_wait_until_on_stream(
                    ctypes.c_void_p(signals.data_ptr() + peer * signal_item),
                    ctypes.c_uint64(epoch),
                    comm_handle,
                )
            sum_slots_kernel[(triton.cdiv(elems, SUM_BLOCK), )](
                slots,
                ar_out,
                elems,
                world_size,
                BLOCK=SUM_BLOCK,
                num_warps=4,
            )

        current_stream.wait_stream(compute_stream)
        current_stream.wait_stream(comm_stream)

    def finish_iteration():
        # Slots are reused next epoch; everyone must be done reading first.
        torch.gcu.synchronize()
        torch.distributed.barrier(group=group)

    epoch = 1
    if args.case == "check":
        run_once(epoch)
        finish_iteration()

        # Reduce on the device when the group has a GCU backend (ECCL): that is
        # the fast path and it exercises the device collective. Host gloo cannot
        # all_reduce a gcu tensor, so fall back to host copies when the PG is
        # gloo-only (EFSHMEM_TORCH_DIST_BACKEND=cpu:gloo, or one-card MPG runs
        # where the backend is forced to gloo).
        expected = torch.matmul(a, b)
        use_device_reduce = "eccl" in torch.distributed.get_backend(group).lower()
        if not use_device_reduce:
            expected = expected.cpu()
        torch.distributed.all_reduce(expected, group=group)
        max_diff = (ar_out.cpu().float() - expected.cpu().float()).abs().max().item()
        if rank == 0:
            print(f"[check] reduce={'gcu:eccl' if use_device_reduce else 'cpu:gloo'} "
                  f"max_diff={max_diff}", flush=True)
        assert max_diff <= 1e-3, f"max_diff={max_diff} > 1e-3"
        if rank == 0:
            print("[check] Pass!", flush=True)
    else:
        torch.distributed.barrier(group=group)
        torch.gcu.synchronize()
        for _ in range(args.warmup):
            run_once(epoch)
            finish_iteration()
            epoch += 1
        torch.gcu.synchronize()
        torch.distributed.barrier(group=group)

        start = torch.gcu.Event(enable_timing=True)
        stop = torch.gcu.Event(enable_timing=True)
        start.record()
        for _ in range(args.iters):
            run_once(epoch)
            finish_iteration()
            epoch += 1
        stop.record()
        torch.gcu.synchronize()
        elapsed_ms = start.elapsed_time(stop) / args.iters

        max_elapsed = torch.tensor(elapsed_ms, dtype=torch.float64, device=device)
        sum_elapsed = max_elapsed.clone()
        torch.distributed.all_reduce(max_elapsed, op=torch.distributed.ReduceOp.MAX, group=group)
        torch.distributed.all_reduce(sum_elapsed, op=torch.distributed.ReduceOp.SUM, group=group)
        if rank == 0:
            print(f"GEMM all-reduce (inter) latency: max_ms={max_elapsed.item():.4f}, "
                  f"avg_ms={sum_elapsed.item() / world_size:.4f}")

    result = host.ar_inter_workspace_destroy(slots_ptr, signals_ptr)
    assert result == 0, f"workspace destroy failed: {result}"
    common.efshmem_finalize_from_torch_distributed()
    torch.gcu.synchronize()
    torch.distributed.barrier(group=group)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
