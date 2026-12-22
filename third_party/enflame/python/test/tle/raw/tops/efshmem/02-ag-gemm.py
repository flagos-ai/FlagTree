"""TLE-Raw TOPS Backend: efshmem allgather-GEMM.

Port of tutorials/tle/raw/nvshmem/02-allgather-gemm/ag-gemm.py.

What changed for GCU / efshmem:

* the EDSL is a TOPS deferred dialect (`library="efshmem"`), so the device
  `.tops` is built by topscc and linked against `libefshmem_device.bc`;
* CUDA streams/events -> torch.gcu streams/events;
* the warp-shuffle threadblock swizzle (PTX `shfl`/`ballot`) is dropped: GCU
  has no lane-level warp intrinsics, and the swizzle only affects cache
  locality, not correctness. The row mapping is the simple rotation the CUDA
  example uses on a single node -- it is a bijection, so every tile is still
  computed exactly once, single node or multi-node;
* persistent tensor descriptors were replaced by plain masked loads/stores;
* multi-node is supported through the device-side RMA producer
  (`efshmemx_putmem_signal_block`): each rank pushes its segment to the other
  nodes, then fans out the received segment to its local peers. Everything that
  needs peer pointers (`efshmem_ptr`) stays within the node.
* `cudaMemcpyAsync` / `cuStreamWriteValue64` have no Python-side efshmem
  equivalent, so they live in the host shim as `ag_gemm_copy_on_stream` /
  `ag_gemm_set_signal_on_stream`.
"""

import argparse
import ctypes
import os
from pathlib import Path
from typing import Optional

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
    print_perf,
    resolve_gcu_device,
    tensor_from_pointer,
)

_HERE = Path(__file__).parent


def _stream_handle(stream) -> int:
    """Raw GCU stream handle for the ctypes calls."""
    for attr in ("gcu_stream", "cuda_stream"):
        handle = getattr(stream, attr, None)
        if handle is not None:
            return int(handle)
    raise AttributeError(f"cannot get a raw stream handle from {stream!r}")


def _device_dialect(function_name):
    return dialect(
        name="tops",
        library="efshmem",
        file=_HERE / "02-ag-gemm-device.tops",
        extern_func_name=function_name,
        deferred=True,
    )


@_device_dialect("ag_mark_local_ready")
def mark_local_ready(*args, **kwargs):
    ...


@_device_dialect("ag_wait_ready")
def wait_ready(*args, **kwargs):
    ...


@_device_dialect("ag_putmem_signal_block")
def putmem_signal_block(*args, **kwargs):
    ...


@triton.jit(do_not_specialize=["rank"])
def set_local_ready(ready, rank):
    tle_raw.call(mark_local_ready, [ready, rank], output_indices=[])


@triton.jit(do_not_specialize=["rank", "local_world_size", "world_size"])
def efshmem_device_producer_p2p_put_block(
    ag_buffer,
    signal_buffer,
    elements_per_rank,
    element_size,
    signal_target,
    rank,
    local_world_size,
    world_size,
):
    """Push this rank's segment to the other nodes with device-side RMA.

    One program per remote node. `putmem_signal_block` is a block-collective
    put followed by a signal set on the destination.
    """
    pid = tl.program_id(axis=0)
    num_pid = tl.num_programs(axis=0)
    num_nodes = world_size // local_world_size
    local_rank = rank % local_world_size
    node_rank = rank // local_world_size
    bytes_per_rank = tl.cast(elements_per_rank, tl.uint64) * tl.cast(element_size, tl.uint64)
    signal_value = tl.cast(signal_target, tl.uint64)

    for i in range(pid, num_nodes - 1, num_pid):
        peer = local_rank + ((node_rank + i + 1) % num_nodes) * local_world_size
        elements_per_rank_u64 = tl.cast(elements_per_rank, tl.uint64)
        segment = tl.cast(rank, tl.uint64) * elements_per_rank_u64
        tle_raw.call(
            putmem_signal_block,
            [
                ag_buffer + segment,
                ag_buffer + segment,
                bytes_per_rank,
                signal_buffer + rank,
                signal_value,
                peer,
            ],
            output_indices=[],
        )


def cp_engine_producer_all_gather_inter_node(
    host,
    local_tensor,
    ag_buffer,
    signal_buffer,
    rank,
    local_world_size,
    world_size,
    ag_intranode_stream,
    ag_internode_stream,
    signal_target=1,
):
    """AllGather via inter-node push and intra-node fanout.

    The inter-node leg is a device-side `putmem_signal_block` (efshmem RMA);
    `efshmem_ptr` is only valid between PEs on the same node, so everything
    that touches peer pointers stays inside the node.
    """
    assert world_size % local_world_size == 0
    local_rank = rank % local_world_size
    node_rank = rank // local_world_size
    num_nodes = world_size // local_world_size
    m_per_rank, k = local_tensor.shape
    elements_per_rank = m_per_rank * k
    nbytes = elements_per_rank * local_tensor.element_size()
    element_size = local_tensor.element_size()
    signal_item = ctypes.sizeof(ctypes.c_uint64)
    intranode_handle = ctypes.c_void_p(_stream_handle(ag_intranode_stream))

    with torch.gcu.stream(ag_internode_stream):
        efshmem_device_producer_p2p_put_block[(num_nodes - 1, )](
            ag_buffer,
            signal_buffer,
            elements_per_rank,
            element_size,
            signal_target,
            rank,
            local_world_size,
            world_size,
            num_warps=4,
        )

    # Pull segments from local peers (same node -> efshmem_ptr is valid).
    for i in range(1, local_world_size):
        src_local_rank = (local_rank + i) % local_world_size
        src_rank = node_rank * local_world_size + src_local_rank
        peer_workspace = host.ag_gemm_peer_workspace_ptr(
            ctypes.c_void_p(ag_buffer.data_ptr()),
            src_rank,
        )
        assert peer_workspace, f"failed to get peer workspace pointer for PE {src_rank}"
        segment = src_rank * elements_per_rank
        src_ptr = peer_workspace + segment * element_size
        dst_ptr = ag_buffer.data_ptr() + segment * element_size
        rc = host.ag_gemm_copy_on_stream(
            ctypes.c_void_p(dst_ptr), ctypes.c_void_p(src_ptr),
            ctypes.c_size_t(nbytes), intranode_handle)
        assert rc == 0, f"ag_gemm_copy_on_stream failed: {rc}"
        rc = host.ag_gemm_set_signal_on_stream(
            ctypes.c_void_p(signal_buffer.data_ptr() + src_rank * signal_item),
            ctypes.c_uint64(signal_target), intranode_handle)
        assert rc == 0, f"ag_gemm_set_signal_on_stream failed: {rc}"

    # Fan each inter-node receive out to local peers.
    for i in range(1, num_nodes):
        recv_node = (node_rank + num_nodes - i) % num_nodes
        recv_rank = recv_node * local_world_size + local_rank
        host.ag_gemm_signal_wait_until_on_stream(
            ctypes.c_void_p(signal_buffer.data_ptr() + recv_rank * signal_item),
            signal_target,
            intranode_handle,
        )
        segment = recv_rank * elements_per_rank
        src_ptr = ag_buffer.data_ptr() + segment * element_size
        for j in range(1, local_world_size):
            dst_local_rank = (local_rank + local_world_size - j) % local_world_size
            dst_rank = node_rank * local_world_size + dst_local_rank
            peer_workspace = host.ag_gemm_peer_workspace_ptr(
                ctypes.c_void_p(ag_buffer.data_ptr()),
                dst_rank,
            )
            peer_ready = host.ag_gemm_peer_ready_ptr(
                ctypes.c_void_p(signal_buffer.data_ptr()),
                dst_rank,
            )
            assert peer_workspace, f"failed to get peer workspace pointer for PE {dst_rank}"
            assert peer_ready, f"failed to get peer ready pointer for PE {dst_rank}"
            dst_ptr = peer_workspace + segment * element_size
            rc = host.ag_gemm_copy_on_stream(
                ctypes.c_void_p(dst_ptr), ctypes.c_void_p(src_ptr),
                ctypes.c_size_t(nbytes), intranode_handle)
            assert rc == 0, f"ag_gemm_copy_on_stream failed: {rc}"
            rc = host.ag_gemm_set_signal_on_stream(
                ctypes.c_void_p(peer_ready + recv_rank * signal_item),
                ctypes.c_uint64(signal_target), intranode_handle)
            assert rc == 0, f"ag_gemm_set_signal_on_stream failed: {rc}"


def cp_engine_producer_all_gather_intra_node(
    host,
    local_tensor,
    ag_buffer,
    signal_buffer,
    rank,
    local_world_size,
    ag_intranode_stream,
    signal_target=1,
):
    """Pull each local peer's segment into this rank's workspace."""
    m_per_rank, k = local_tensor.shape
    elements_per_rank = m_per_rank * k
    nbytes = elements_per_rank * local_tensor.element_size()
    signal_item = ctypes.sizeof(ctypes.c_uint64)
    stream_handle = ctypes.c_void_p(_stream_handle(ag_intranode_stream))

    for i in range(1, local_world_size):
        src_rank = (rank + i) % local_world_size
        peer_workspace = host.ag_gemm_peer_workspace_ptr(
            ctypes.c_void_p(ag_buffer.data_ptr()),
            src_rank,
        )
        assert peer_workspace, f"failed to get peer workspace pointer for PE {src_rank}"

        segment = src_rank * elements_per_rank
        src_ptr = peer_workspace + segment * local_tensor.element_size()
        dst_ptr = ag_buffer.data_ptr() + segment * local_tensor.element_size()
        rc = host.ag_gemm_copy_on_stream(
            ctypes.c_void_p(dst_ptr),
            ctypes.c_void_p(src_ptr),
            ctypes.c_size_t(nbytes),
            stream_handle,
        )
        assert rc == 0, f"ag_gemm_copy_on_stream failed: {rc}"
        rc = host.ag_gemm_set_signal_on_stream(
            ctypes.c_void_p(signal_buffer.data_ptr() + src_rank * signal_item),
            ctypes.c_uint64(signal_target),
            stream_handle,
        )
        assert rc == 0, f"ag_gemm_set_signal_on_stream failed: {rc}"


@triton.jit
def swizzle_2d(tile_id, num_pid_m, num_pid_n, GROUP_SIZE_M: tl.constexpr):
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.jit
def consumer_gemm_persistent(
    a_ptr,
    b_ptr,
    c_ptr,
    ready,
    M,
    N,
    K,
    RANK: tl.constexpr,
    NUM_RANKS: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    EPILOGUE_SUB_TILE: tl.constexpr,
    TRANS_B: tl.constexpr,
):
    dtype = c_ptr.dtype.element_ty
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = num_pid_m * num_pid_n

    offs_m = tl.arange(0, BLOCK_SIZE_M)
    offs_n = tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    M_per_rank = M // NUM_RANKS
    pid_ms_per_rank = tl.cdiv(M_per_rank, BLOCK_SIZE_M)

    tiles_per_SM = num_tiles // NUM_SMS
    if start_pid < num_tiles % NUM_SMS:
        tiles_per_SM += 1

    tile_id = start_pid - NUM_SMS
    ki = -1
    pid_m = 0
    pid_n = 0
    offs_am = 0
    offs_bn = 0

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for _ in range(0, k_tiles * tiles_per_SM):
        ki = tl.where(ki == k_tiles - 1, 0, ki + 1)
        if ki == 0:
            tile_id += NUM_SMS
            pid_m, pid_n = swizzle_2d(tile_id, num_pid_m, num_pid_n, GROUP_SIZE_M)
            # Single node: rotate so every rank owns its own row band.
            pid_m = (pid_m + (RANK % NUM_RANKS) * pid_ms_per_rank) % num_pid_m

            offs_am = pid_m * BLOCK_SIZE_M
            offs_bn = pid_n * BLOCK_SIZE_N

            source_rank_begin = offs_am // M_per_rank
            source_rank_end = (min(offs_am + BLOCK_SIZE_M, M) - 1) // M_per_rank
            for source_rank in range(source_rank_begin, source_rank_end + 1):
                tle_raw.call(wait_ready, [ready, source_rank], output_indices=[])

        k_offset = ki * BLOCK_SIZE_K
        a_ptrs = a_ptr + (offs_am + offs_m)[:, None] * K + (k_offset + offs_k)[None, :]
        a = tl.load(a_ptrs, mask=(offs_am + offs_m)[:, None] < M, other=0.0)

        if TRANS_B:
            # Logical [K, N], backed by contiguous [N, K].
            b_ptrs = b_ptr + (offs_bn + offs_n)[:, None] * K + (k_offset + offs_k)[None, :]
            b = tl.load(b_ptrs, mask=(offs_bn + offs_n)[:, None] < N, other=0.0)
            b = tl.trans(b)
        else:
            b_ptrs = b_ptr + (k_offset + offs_k)[:, None] * N + (offs_bn + offs_n)[None, :]
            b = tl.load(b_ptrs, mask=(offs_bn + offs_n)[None, :] < N, other=0.0)
        accumulator = tl.dot(a, b, accumulator)

        if ki == k_tiles - 1:
            if EPILOGUE_SUB_TILE:
                acc = tl.reshape(accumulator, (BLOCK_SIZE_M, 2, BLOCK_SIZE_N // 2))
                acc = tl.permute(acc, (0, 2, 1))
                acc0, acc1 = tl.split(acc)
                c0 = acc0.to(dtype)
                c1 = acc1.to(dtype)
                c_ptrs0 = c_ptr + (offs_am + offs_m)[:, None] * N + \
                    (offs_bn + tl.arange(0, BLOCK_SIZE_N // 2))[None, :]
                c_ptrs1 = c_ptr + (offs_am + offs_m)[:, None] * N + \
                    (offs_bn + BLOCK_SIZE_N // 2 + tl.arange(0, BLOCK_SIZE_N // 2))[None, :]
                mask_m = (offs_am + offs_m)[:, None] < M
                tl.store(c_ptrs0, c0, mask=mask_m & ((offs_bn + tl.arange(0, BLOCK_SIZE_N // 2))[None, :] < N))
                tl.store(
                    c_ptrs1, c1,
                    mask=mask_m & ((offs_bn + BLOCK_SIZE_N // 2 +
                                    tl.arange(0, BLOCK_SIZE_N // 2))[None, :] < N))
            else:
                c = accumulator.to(dtype)
                c_ptrs = c_ptr + (offs_am + offs_m)[:, None] * N + (offs_bn + offs_n)[None, :]
                tl.store(c_ptrs, c,
                         mask=((offs_am + offs_m)[:, None] < M) & ((offs_bn + offs_n)[None, :] < N))

            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)


def local_copy(a_local, workspace, ready, rank):
    ready.zero_()
    m_per_rank = a_local.shape[0]
    workspace[rank * m_per_rank:(rank + 1) * m_per_rank].copy_(a_local)
    set_local_ready[(1, )](ready, rank, num_warps=1)


def _device_properties(device):
    return torch.gcu.get_device_properties(device)


def ag_gemm_op(
    a,
    b,
    c,
    rank,
    num_ranks,
    workspace,
    ready,
    ag_intranode_stream,
    host,
    local_world_size,
    ag_internode_stream=None,
    trans_b=True,
    block_m=128,
    block_n=128,
    block_k=64,
    group_m=8,
    num_warps=4,
    num_stages=3,
    epilogue_sub_tile=True,
):
    assert a.shape[1] == b.shape[0], "incompatible GEMM dimensions"
    assert a.dtype == b.dtype == c.dtype, "incompatible GEMM dtypes"
    assert num_ranks % local_world_size == 0, "num_ranks must be divisible by local_world_size"

    num_nodes = num_ranks // local_world_size
    is_multinode = num_nodes > 1
    if is_multinode and ag_internode_stream is None:
        raise ValueError("ag_internode_stream is required for multi-node AllGather")

    current_stream = torch.gcu.current_stream(b.device)
    intranode_handle = ctypes.c_void_p(_stream_handle(current_stream))
    host.ag_gemm_barrier_all_on_stream(intranode_handle)
    if is_multinode:
        ag_internode_stream.wait_stream(current_stream)
    ag_intranode_stream.wait_stream(current_stream)

    if not is_multinode:
        cp_engine_producer_all_gather_intra_node(
            host=host,
            local_tensor=a,
            ag_buffer=workspace,
            signal_buffer=ready,
            rank=rank,
            local_world_size=local_world_size,
            ag_intranode_stream=ag_intranode_stream,
        )
    else:
        cp_engine_producer_all_gather_inter_node(
            host=host,
            local_tensor=a,
            ag_buffer=workspace,
            signal_buffer=ready,
            rank=rank,
            local_world_size=local_world_size,
            world_size=num_ranks,
            ag_intranode_stream=ag_intranode_stream,
            ag_internode_stream=ag_internode_stream,
        )

    M_per_rank, K = a.shape
    M = M_per_rank * num_ranks
    N_per_rank = b.shape[1]
    if trans_b:
        assert b.stride() == (1, K), "transposed B must be backed by contiguous [N, K] storage"
    else:
        assert b.is_contiguous(), "non-transposed B must be contiguous"
    assert K % block_k == 0, "K must be divisible by BLOCK_SIZE_K"

    total_tiles = triton.cdiv(M, block_m) * triton.cdiv(N_per_rank, block_n)
    num_gemm_sms = _device_properties(b.device).multi_processor_count
    grid = (min(total_tiles, num_gemm_sms), )

    def alloc_fn(size: int, alignment: int, stream: Optional[int]):
        return torch.empty(size, device=b.device, dtype=torch.int8)

    triton.set_allocator(alloc_fn)

    consumer_gemm_persistent[grid](
        workspace,
        b,
        c,
        ready,
        M,
        N_per_rank,
        K,
        rank,
        num_ranks,
        block_m,
        block_n,
        block_k,
        group_m,
        NUM_SMS=num_gemm_sms,
        EPILOGUE_SUB_TILE=epilogue_sub_tile,
        TRANS_B=trans_b,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    # The consumer is a persistent kernel that fills the SMs; drain it before
    # the caller runs the torch reference on the same device, otherwise the
    # two cannot co-reside on a 4-SM GCU400 and the reference can stall.
    torch.gcu.synchronize()

    current_stream.wait_stream(ag_intranode_stream)
    if is_multinode:
        current_stream.wait_stream(ag_internode_stream)
    return c


def torch_ag_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    tp_group: torch.distributed.ProcessGroup,
):
    M_per_rank, K = A.shape
    world = tp_group.size()
    # Several PEs may share one GCU (MPG); ECCL rejects that, so the PG here is
    # host gloo, which cannot all-gather into a gcu tensor. Gather host copies
    # over gloo and do the GEMM on the device.
    A_cpu = A.detach().cpu()
    parts = [torch.empty_like(A_cpu) for _ in range(world)]
    torch.distributed.all_gather(parts, A_cpu, group=tp_group)
    A_full = torch.cat(parts, dim=0).to(A.device)
    return torch.matmul(A_full, B)


def configure_host_library(host):
    host.ag_gemm_workspace_create.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    host.ag_gemm_workspace_create.restype = ctypes.c_int
    host.ag_gemm_workspace_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    host.ag_gemm_workspace_destroy.restype = ctypes.c_int

    # Preserve the full 64-bit device address.
    host.ag_gemm_peer_workspace_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int]
    host.ag_gemm_peer_workspace_ptr.restype = ctypes.c_void_p
    host.ag_gemm_peer_ready_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int]
    host.ag_gemm_peer_ready_ptr.restype = ctypes.c_void_p
    host.ag_gemm_barrier_all_on_stream.argtypes = [ctypes.c_void_p]
    host.ag_gemm_barrier_all_on_stream.restype = None
    host.ag_gemm_signal_wait_until_on_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ]
    host.ag_gemm_signal_wait_until_on_stream.restype = None
    host.ag_gemm_copy_on_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    host.ag_gemm_copy_on_stream.restype = ctypes.c_int
    host.ag_gemm_set_signal_on_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ]
    host.ag_gemm_set_signal_on_stream.restype = ctypes.c_int


def create_workspace(host, world_size, m_per_rank, k, dtype, device):
    workspace_ptr = ctypes.c_void_p()
    ready_ptr = ctypes.c_void_p()
    mype = ctypes.c_int()
    npes = ctypes.c_int()
    local_pe = ctypes.c_int()
    local_npes = ctypes.c_int()
    result = host.ag_gemm_workspace_create(
        m_per_rank * k,
        dtype.itemsize,
        ctypes.byref(workspace_ptr),
        ctypes.byref(ready_ptr),
        ctypes.byref(mype),
        ctypes.byref(npes),
        ctypes.byref(local_pe),
        ctypes.byref(local_npes),
    )
    assert result == 0, f"workspace allocation failed: {result}"
    assert npes.value == world_size
    workspace = tensor_from_pointer(
        workspace_ptr,
        (world_size * m_per_rank, k),
        dtype,
        device,
    )
    ready = tensor_from_pointer(
        ready_ptr,
        (world_size, ),
        torch.uint64,
        device,
    )
    return workspace_ptr, ready_ptr, workspace, ready, mype, local_pe, local_npes


def perf_func(func, iters, warmup_iters):
    start_event = torch.gcu.Event(enable_timing=True)
    stop_event = torch.gcu.Event(enable_timing=True)

    for _ in range(warmup_iters):
        func()
    torch.gcu.synchronize()

    start_event.record()
    for _ in range(iters):
        output = func()
    stop_event.record()
    torch.gcu.synchronize()

    duration_ms = start_event.elapsed_time(stop_event)
    return output, duration_ms / iters


def parse_args():
    parser = argparse.ArgumentParser(description="efshmem allgather GEMM (TOPS)")
    parser.add_argument("--M", type=int, default=8192, help="global M across all ranks")
    parser.add_argument("--N", type=int, default=8192, help="global N across all ranks")
    parser.add_argument("--K", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--case", choices=("check", "perf"), default="check")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument(
        "--mode",
        choices=("intra", "inter", "mix", "auto"),
        default="auto",
        help="intra: all PEs on one node; inter: one PE per node; "
        "mix: several PEs per node across nodes; auto: infer from the launch env",
    )
    return parser.parse_args()


def check_topology(mode, world_size, local_world_size):
    """Pin the Intra/Inter split so each variant is unambiguous."""
    num_nodes = world_size // local_world_size
    if mode == "auto":
        mode = "intra" if num_nodes == 1 else ("inter" if local_world_size == 1 else "mix")
    if mode == "intra":
        assert num_nodes == 1, (
            f"intra mode expects all PEs on one node, got world_size={world_size} "
            f"local_world_size={local_world_size}")
    elif mode == "inter":
        assert num_nodes > 1, f"inter mode expects >1 node, got num_nodes={num_nodes}"
        assert local_world_size == 1, (
            f"inter mode expects one PE per node, got local_world_size={local_world_size}")
    else:  # mix
        assert num_nodes > 1 and local_world_size > 1, (
            f"mix mode expects several nodes and several PEs per node, got "
            f"num_nodes={num_nodes} local_world_size={local_world_size}")
    return mode


def main():
    args = parse_args()
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
    for var, val in (("RANK", rank), ("LOCAL_RANK", local_rank), ("WORLD_SIZE", world_size)):
        os.environ.setdefault(var, str(val))
    # Several PEs may share one GCU (efshmem MPG), so the device index is not
    # the local rank.
    device_index = resolve_gcu_device(local_rank)
    device = torch.device("gcu", device_index)
    torch.gcu.set_device(device_index)

    assert world_size >= 2, "AG-GEMM requires at least two PEs"
    assert world_size % local_world_size == 0, "WORLD_SIZE must be divisible by LOCAL_WORLD_SIZE"
    assert args.M % world_size == 0, f"M={args.M} must be divisible by WORLD_SIZE={world_size}"
    assert args.N % world_size == 0, f"N={args.N} must be divisible by WORLD_SIZE={world_size}"

    mode = check_topology(args.mode, world_size, local_world_size)
    if rank == 0:
        print(f"[cfg] mode={mode} world_size={world_size} "
              f"local_world_size={local_world_size}", flush=True)

    m_per_rank = args.M // world_size
    n_per_rank = args.N // world_size

    group = init_torch_distributed()
    host = load_host(_HERE / "02-ag-gemm-host.cc")
    common = load_common_host()
    configure_host_library(host)
    init_efshmem_by_torch_pg(common, group)

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    a_local = torch.randn((m_per_rank, args.K), dtype=dtype, device=device)
    b = torch.randn((n_per_rank, args.K), dtype=dtype, device=device).T
    c = torch.empty((args.M, n_per_rank), dtype=dtype, device=device)
    workspace_ptr, ready_ptr, workspace, ready, mype, local_pe, local_npes = create_workspace(
        host,
        world_size,
        m_per_rank,
        args.K,
        dtype,
        device,
    )
    assert mype.value == rank
    assert local_pe.value == local_rank
    assert local_npes.value == local_world_size

    ag_intranode_stream = torch.gcu.Stream(device=device, priority=-1)
    ag_internode_stream = (torch.gcu.Stream(device=device, priority=-1)
                           if world_size > local_world_size else None)

    def triton_func():
        local_copy(a_local, workspace, ready, rank)
        return ag_gemm_op(
            a_local,
            b,
            c,
            rank,
            world_size,
            workspace,
            ready,
            ag_intranode_stream,
            host,
            local_world_size,
            ag_internode_stream=ag_internode_stream,
        )

    def torch_func():
        return torch_ag_gemm(a_local, b, group)

    def run_correctness():
        if rank == 0:
            print("[check] start correctness validation", flush=True)
        result = triton_func()
        golden = torch_func()
        # The GCU backend (torch.gcu) has no device reduce for this shape, and
        # assert_close hangs on gcu tensors; compare host copies instead.
        max_diff = (result.cpu().float() - golden.cpu().float()).abs().max().item()
        if rank == 0:
            print(f"[check] max_diff={max_diff}", flush=True)
        assert max_diff <= 1e-3, f"max_diff={max_diff} > 1e-3"
        if rank == 0:
            print("[check] Pass!", flush=True)

    def run_benchmark():
        if rank == 0:
            print(f"[bench] start benchmark: warmup={args.warmup}, iters={args.iters}", flush=True)
        _, duration_ms = perf_func(triton_func, iters=args.iters, warmup_iters=args.warmup)
        print_perf(
            "triton ag-gemm",
            duration_ms,
            group,
            rank,
            world_size,
        )

    try:
        if args.case == "check":
            run_correctness()
        else:
            run_benchmark()
    finally:
        result = host.ag_gemm_workspace_destroy(workspace_ptr, ready_ptr)
        assert result == 0
        common.efshmem_finalize_from_torch_distributed()
        torch.gcu.synchronize()
        torch.distributed.barrier(group=group)
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
