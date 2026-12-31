"""TLE-Raw TOPS Backend: efshmem GEMM all-reduce.

Port of tutorials/tle/raw/nvshmem/03-gemm-allreduce/gemm-ar.py.

GCU differences, all deliberate:

* the EDSL is a TOPS deferred dialect (`library="efshmem"`);
* the producer writes with plain masked `tl.load` / `tl.store` instead of
  `tl.make_tensor_descriptor` (the GCU kernels here do not use descriptors);
* the CUDA-only `multimem.*` path (`--use-multimem`) is not ported: there is no
  inline-asm multimem on GCU in this pipeline. Only the peer-pointer path runs.
* streams/events/synchronize -> torch.gcu;
* the CUDA-only pieces that remain are the release/acquire flag protocol, done
  on the device side with `efshmem_fence()` + volatile access (gcu400 has no
  `__threadfence_system()`; it asserts "not implemented").
"""

import argparse
import ctypes
import os
import tempfile
from pathlib import Path

# Two PEs on separate GCUs compile the same kernels at the same time. A shared
# Triton cache makes them contend on the cache lock, and one rank can stall in
# the first kernel launch. Give each rank its own cache directory.
# Use the platform temp dir rather than a hardcoded one, so per-user TMPDIR
# setups and the sandbox scanner are both happy.
_TMP_ROOT = tempfile.gettempdir()
os.environ.setdefault("TRITON_CACHE_DIR", f"{_TMP_ROOT}/triton_cache_rank{os.environ.get('RANK', '0')}")
# DUMP_ASM_DIR is read once per process; keep the two ranks' dumps apart.
os.environ.setdefault("DUMP_ASM_DIR", f"{_TMP_ROOT}/adump_rank{os.environ.get('RANK', '0')}")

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


def _device_dialect(function_name):
    return dialect(
        name="tops",
        library="efshmem",
        file=_HERE / "03-gemm-ar-device.tops",
        extern_func_name=function_name,
        deferred=True,
    )


@_device_dialect("ar_mark_tile_ready")
def mark_tile_ready(*args, **kwargs):
    ...


@_device_dialect("ar_wait_tile_ready")
def wait_tile_ready(*args, **kwargs):
    ...


@triton.jit
def _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M):
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.jit(do_not_specialize=["epoch"])
def gemm_ar_producer(
    a_ptr,
    b_ptr,
    c_ptr,
    ready,
    epoch,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    RANK: tl.constexpr,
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

    rank_i32 = tl.full((), RANK, tl.int32)
    num_tiles_i32 = tl.full((), num_tiles, tl.int32)
    epoch_u64 = tl.cast(epoch, tl.uint64)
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

        ready_tile_id = pid_m * num_pid_n + pid_n
        tle_raw.call(
            mark_tile_ready,
            [ready, ready_tile_id, rank_i32, num_tiles_i32, epoch_u64],
            output_indices=[],
        )


@triton.jit(do_not_specialize=["epoch"])
def consumer_all_reduce_kernel(
    peer_workspace_ptrs,
    peer_ready_ptrs,
    ar_out,
    epoch,
    M,
    N,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    NUM_COMM_SMS: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_tile_cols = tl.cdiv(N, BLOCK_SIZE_N)
    num_tiles = tl.cdiv(M, BLOCK_SIZE_M) * num_tile_cols

    world_size_i32 = tl.full((), WORLD_SIZE, tl.int32)
    epoch_u64 = tl.cast(epoch, tl.uint64)

    for tile_id in range(pid, num_tiles, NUM_COMM_SMS):
        tle_raw.call(
            wait_tile_ready,
            [peer_ready_ptrs, world_size_i32, tile_id, num_tiles, epoch_u64],
            output_indices=[],
        )
        tile_row = tile_id // num_tile_cols
        tile_col = tile_id % num_tile_cols
        col_offsets = tile_col * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        col_mask = col_offsets < N
        tile_rows = min(M - tile_row * BLOCK_SIZE_M, BLOCK_SIZE_M)
        out_dtype = ar_out.dtype.element_ty

        for row in range(tile_rows):
            row_offset = (tile_row * BLOCK_SIZE_M + row) * N
            accumulator = tl.zeros((BLOCK_SIZE_N, ), dtype=tl.float32)

            for i in tl.static_range(0, WORLD_SIZE):
                peer = (RANK + WORLD_SIZE - i) % WORLD_SIZE
                # The pointer table is packed as int32[2 * world_size] (lo, hi)
                # because GCU tensors cannot hold 64-bit values.
                lo = tl.load(peer_workspace_ptrs + 2 * peer).to(tl.uint32, bitcast=True)
                hi = tl.load(peer_workspace_ptrs + 2 * peer + 1).to(tl.uint32, bitcast=True)
                peer_addr = lo.to(tl.uint64) | (hi.to(tl.uint64) << 32)
                peer_ptr = peer_addr.to(tl.pointer_type(out_dtype))
                value = tl.load(peer_ptr + row_offset + col_offsets, mask=col_mask, other=0.0)
                accumulator += value.to(tl.float32)

            tl.store(
                ar_out + row_offset + col_offsets,
                accumulator.to(out_dtype),
                mask=col_mask,
            )


def configure_host_library(host):
    host.gemm_ar_workspace_create.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
    ]
    host.gemm_ar_workspace_create.restype = ctypes.c_int
    host.gemm_ar_workspace_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    host.gemm_ar_workspace_destroy.restype = ctypes.c_int
    host.gemm_ar_peer_workspace_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int]
    host.gemm_ar_peer_workspace_ptr.restype = ctypes.c_void_p


def create_workspace(host, M, N, BLOCK_SIZE_M, BLOCK_SIZE_N, world_size, dtype, device):
    workspace_ptr = ctypes.c_void_p()
    ready_ptr = ctypes.c_void_p()
    num_pid_m = triton.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = triton.cdiv(N, BLOCK_SIZE_N)
    num_tiles = num_pid_m * num_pid_n

    result = host.gemm_ar_workspace_create(
        M * N,
        dtype.itemsize,
        ctypes.byref(workspace_ptr),
        ctypes.byref(ready_ptr),
        num_tiles,
    )
    assert result == 0, f"workspace allocation failed: {result}"

    workspace = tensor_from_pointer(workspace_ptr, (M, N), dtype, device)
    ready = tensor_from_pointer(ready_ptr, (world_size, num_tiles), torch.uint64, device)
    return workspace_ptr, ready_ptr, workspace, ready, num_tiles


def _pack_pointer_table(pointers, device) -> torch.Tensor:
    """Pack 64-bit device pointers as an int32[2*n] tensor (lo, hi per pointer).

    GCU has no int64 tensor support: torch silently narrows an int64 tensor to
    int32, which truncates device addresses and makes the kernel fault. Build
    the int64 values on the host (exact), reinterpret the bit pattern as int32
    pairs, then copy to the device; the Triton consumer and the .tops wait
    helper both rebuild each 64-bit value.
    """
    cpu = torch.tensor([int(pointer) for pointer in pointers], dtype=torch.int64)
    return cpu.view(torch.int32).to(device)


def create_peer_pointer_table(host, symmetric_ptr, world_size, device):
    peer_addresses = []
    for peer in range(world_size):
        peer_ptr = host.gemm_ar_peer_workspace_ptr(symmetric_ptr, peer)
        assert peer_ptr, f"peer {peer} symmetric pointer is unavailable"
        peer_addresses.append(peer_ptr)
    return _pack_pointer_table(peer_addresses, device)


def parse_args():
    parser = argparse.ArgumentParser(description="efshmem GEMM allreduce (TOPS)")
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
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
    for var, val in (("RANK", rank), ("LOCAL_RANK", local_rank), ("WORLD_SIZE", world_size)):
        os.environ.setdefault(var, str(val))

    M = args.M
    N = args.N
    K_per_rank = args.K_per_rank
    BLOCK_M = 128
    BLOCK_N = 256
    BLOCK_K = 64

    assert world_size >= 2, "GEMM all-reduce requires at least two PEs"
    assert world_size == local_world_size, \
        "this port runs the single-node path only"

    # Several PEs may share one GCU (efshmem MPG), so the device index is not
    # the local rank.
    device_index = resolve_gcu_device(local_rank)
    device = torch.device("gcu", device_index)
    torch.gcu.set_device(device_index)

    group = init_torch_distributed()
    host = load_host(_HERE / "03-gemm-ar-host.cc")
    common = load_common_host()
    configure_host_library(host)
    init_efshmem_by_torch_pg(common, group)
    print(f"[dbg] rank={rank} init done", flush=True)

    dtype = torch.float16
    torch.manual_seed(1234 + rank)
    a = torch.randn((M, K_per_rank), dtype=dtype, device=device) * 0.1
    b = torch.randn((K_per_rank, N), dtype=dtype, device=device) * 0.1

    workspace_ptr, ready_ptr, workspace, ready, num_tiles = create_workspace(host, M, N, BLOCK_M, BLOCK_N, world_size,
                                                                             dtype, device)
    peer_workspace_ptrs = create_peer_pointer_table(host, workspace_ptr, world_size, device)
    # The consumer waits on each *peer's* ready flags, so it needs a table of
    # peer ready addresses -- the flag buffer itself is only what the producer
    # writes locally. Passing `ready` here would make the device treat flag
    # values (epoch numbers) as pointers and fault.
    peer_ready_ptrs = create_peer_pointer_table(host, ready_ptr, world_size, device)
    ar_out = torch.empty_like(workspace)
    print(f"[dbg] rank={rank} workspace done", flush=True)

    compute_stream = torch.gcu.Stream(device=device)
    comm_stream = torch.gcu.Stream(device=device, priority=-1)

    device_sms = torch.gcu.get_device_properties(device).multi_processor_count
    # The CUDA original splits 12 comm blocks off a 132-SM GPU. GCU400 reports
    # 4 SMs, so scale the split to the device and keep at least one GEMM block.
    num_comm_sms = int(os.environ.get("NUM_COMM_SMS", "0")) or max(1, device_sms // 2)
    assert num_comm_sms < device_sms, "NUM_COMM_SMS must be smaller than the device SM count"
    num_gemm_sms = min(num_tiles, device_sms - num_comm_sms)

    def run_once(epoch):
        current_stream = torch.gcu.current_stream(device)

        compute_stream.wait_stream(current_stream)
        comm_stream.wait_stream(current_stream)
        with torch.gcu.stream(compute_stream):
            print(f"[dbg] rank={rank} producer launch", flush=True)
            gemm_ar_producer[(num_gemm_sms, )](
                a,
                b,
                workspace,
                ready,
                epoch,
                M,
                N,
                K_per_rank,
                a.stride(0),
                a.stride(1),
                b.stride(0),
                b.stride(1),
                workspace.stride(0),
                workspace.stride(1),
                RANK=rank,
                GROUP_SIZE_M=8,
                NUM_GEMM_SMS=num_gemm_sms,
                BLOCK_SIZE_M=BLOCK_M,
                BLOCK_SIZE_N=BLOCK_N,
                BLOCK_SIZE_K=BLOCK_K,
                num_warps=4,
                num_stages=3,
            )
        print(f"[dbg] rank={rank} producer launched", flush=True)
        with torch.gcu.stream(comm_stream):
            print(f"[dbg] rank={rank} consumer launch", flush=True)
            consumer_all_reduce_kernel[(num_comm_sms, )](
                peer_workspace_ptrs,
                peer_ready_ptrs,
                ar_out,
                epoch,
                M,
                N,
                BLOCK_M,
                BLOCK_N,
                NUM_COMM_SMS=num_comm_sms,
                RANK=rank,
                WORLD_SIZE=world_size,
                num_warps=4,
            )
        print(f"[dbg] rank={rank} consumer launched", flush=True)
        current_stream.wait_stream(compute_stream)
        current_stream.wait_stream(comm_stream)

    def finish_iteration():
        # Epoch avoids resetting ready, but every rank must finish reading
        # workspace before it is reused.
        torch.gcu.synchronize()
        torch.distributed.barrier(group=group)

    epoch = 1

    def warmup_kernels():
        gemm_ar_producer.warmup(a, b, workspace, ready, epoch, M, N, K_per_rank, a.stride(0), a.stride(1), b.stride(0),
                                b.stride(1), workspace.stride(0), workspace.stride(1), RANK=rank, GROUP_SIZE_M=8,
                                NUM_GEMM_SMS=num_gemm_sms, BLOCK_SIZE_M=BLOCK_M, BLOCK_SIZE_N=BLOCK_N,
                                BLOCK_SIZE_K=BLOCK_K, num_warps=4, num_stages=3, grid=(num_gemm_sms, ))
        consumer_all_reduce_kernel.warmup(peer_workspace_ptrs, peer_ready_ptrs, ar_out, epoch, M, N, BLOCK_M, BLOCK_N,
                                          NUM_COMM_SMS=num_comm_sms, RANK=rank, WORLD_SIZE=world_size, num_warps=4,
                                          grid=(num_comm_sms, ))

    if args.case == "check":
        print(f"[dbg] rank={rank} run_once start (comm={num_comm_sms} gemm={num_gemm_sms})", flush=True)
        if os.environ.get("SERIALIZE_COMPILE", "0") == "1":
            # Diagnostic: serialize only the compilation (warmup, no launch),
            # then let both ranks launch together so the two grids can share
            # the device's SMs.
            if rank == 0:
                warmup_kernels()
            sync = [None] * world_size
            torch.distributed.all_gather_object(sync, rank, group=group)
            if rank == 1:
                warmup_kernels()
            sync = [None] * world_size
            torch.distributed.all_gather_object(sync, rank, group=group)
        run_once(epoch)
        print(f"[dbg] rank={rank} run_once returned", flush=True)
        finish_iteration()
        print(f"[dbg] rank={rank} iteration done", flush=True)

        # Several PEs may share one GCU (MPG), where ECCL is rejected and the
        # PG is host gloo -- it cannot reduce a gcu tensor. Reduce host copies.
        expected = torch.matmul(a, b).cpu()
        torch.distributed.all_reduce(expected, group=group)
        max_diff = (ar_out.cpu().float() - expected.float()).abs().max().item()
        if rank == 0:
            print(f"[check] max_diff={max_diff}", flush=True)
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
            avg_elapsed = sum_elapsed.item() / world_size
            print(f"GEMM all-reduce latency: max_ms={max_elapsed.item():.4f}, "
                  f"avg_ms={avg_elapsed:.4f}")

    result = host.gemm_ar_workspace_destroy(workspace_ptr, ready_ptr)
    assert result == 0, f"workspace destroy failed: {result}"
    common.efshmem_finalize_from_torch_distributed()
    torch.gcu.synchronize()
    torch.distributed.barrier(group=group)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
