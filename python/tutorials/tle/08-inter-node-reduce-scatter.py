"""Hierarchical inter-node reduce-scatter.

Run once on each node from the repository root:

    # Node 0
    NNODES=2 NODE_RANK=0 MASTER_ADDR=10.0.0.1 NPROC_PER_NODE=4 \
        bash python/tutorials/tle/08-inter-node-reduce-scatter.sh
    # Node 1
    NNODES=2 NODE_RANK=1 MASTER_ADDR=10.0.0.1 NPROC_PER_NODE=4 \
        bash python/tutorials/tle/08-inter-node-reduce-scatter.sh

Use matching topology, dimensions, dtype, and tuning settings on every node.
MASTER_ADDR must be reachable from all nodes; MASTER_PORT defaults to 29501.

SHAPES accepts one MxN pair (default: 2048x4096); DTYPE defaults to bf16.
NPROC_PER_NODE defaults to gpu (one process per visible GPU).
Set CUDA_VISIBLE_DEVICES externally to select GPUs.
FLAGCX_IB_HCA is configured in the launch script.
Uses TMA on SM90+; devices without TMA (e.g., PPU) automatically fall back to a
regular load/store ring reduce (TLE_USE_TMA=0/1 overrides the choice).
Requires a matching FlagTree/FlagCX runtime and device bitcode.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
import triton
import triton.runtime
from triton import knobs
from triton.runtime import DistributedRtContext
import triton.language as tl
import triton.experimental.tle.language as tle


@functools.lru_cache(maxsize=16)
def _tma_available_for_override(override: str) -> bool:
    if override:
        return override in ("1", "true", "yes", "on")
    try:
        from triton._flagtree_backend import FLAGTREE_BACKEND
        if (FLAGTREE_BACKEND or "").lower() == "ppu":
            return False
    except Exception:
        pass
    if torch.version.hip:
        return False
    try:
        return torch.cuda.get_device_capability()[0] >= 9
    except Exception:
        return False


_tma_override_cache: dict = {}


def tma_available() -> bool:
    """Return whether the TMA reduce path can be used on this device.

    PPU reports an Ampere-class compute capability but has no TMA, so the
    regular load/store ring reduce is selected there.  Set TLE_USE_TMA=0/1 to
    force a path for experiments.
    """
    raw_override = os.environ.get("TLE_USE_TMA")
    try:
        return _tma_override_cache[raw_override]
    except KeyError:
        result = _tma_available_for_override((raw_override or "").strip().lower())
        _tma_override_cache[raw_override] = result
        return result


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def validate_node_transfer_shape(M: int, N: int, world_size: int, local_world_size: int) -> None:
    """Validate topology, shard dimensions, and node-transfer size."""
    if M <= 0 or N <= 0:
        raise ValueError("M and N must be positive")
    if world_size < 2 or local_world_size < 1 or world_size % local_world_size:
        raise ValueError("world_size must be >= 2 and divisible by positive local_world_size")
    if M % world_size:
        raise ValueError(f"M={M} must be divisible by world_size={world_size}")
    if world_size == local_world_size:
        return  # No node-space arange on the single-node path.
    shard_elements = (M // world_size) * N
    block_size = triton.next_power_of_2(shard_elements)
    limit = tl.TRITON_MAX_TENSOR_NUMEL
    if block_size > limit:
        raise ValueError(f"node transfer shape M={M}, N={N}, world_size={world_size} "
                         f"has {shard_elements} elements per rank; "
                         f"tl.arange BLOCK_SIZE=next_power_of_2((M/world_size)*N)={block_size} "
                         f"exceeds maxTensorNumElements={limit}. "
                         "Reduce M or N via SHAPES (RS) or --M/--N (GEMM+RS); "
                         "changing K does not reduce the transfer size.")


@dataclasses.dataclass
class TleReduceScatter2DContext:

    max_M: int
    N: int
    rank: int
    world_size: int
    local_world_size: int
    dtype: torch.dtype
    with_gemm_output: bool
    # Scatter, reduction, and P2P share one registered communication buffer.
    comm_buf: torch.Tensor
    gemm_out_buf: Optional[torch.Tensor]
    scatter_buf: torch.Tensor
    scatter_buf_alt: torch.Tensor
    rs_per_node_buf: torch.Tensor
    p2p_buf: torch.Tensor
    signal_buf: torch.Tensor
    dist_ctx: DistributedRtContext

    reduction_stream: torch.cuda.Stream
    num_sync_sms: int
    num_p2p_sms: int
    num_reduction_sms: int
    num_scatter_sms: int

    scatter_signal_buf: torch.Tensor = dataclasses.field(init=False)
    local_rank: int = dataclasses.field(init=False)
    node_id: int = dataclasses.field(init=False)
    nnodes: int = dataclasses.field(init=False)
    device_mesh: tle.device_mesh = dataclasses.field(init=False)
    world_mesh: tle.device_mesh = dataclasses.field(init=False)
    _finalized: bool = dataclasses.field(init=False, default=False)
    _scatter_parity: int = dataclasses.field(init=False, default=0)
    _launch_cache: dict = dataclasses.field(init=False, default_factory=dict, repr=False)
    _single_node_launch_cache: dict = dataclasses.field(init=False, default_factory=dict, repr=False)
    _single_node_repeat_cache: dict = dataclasses.field(init=False, default_factory=dict, repr=False)

    def __post_init__(self):
        if self.world_size < 2:
            raise ValueError("TLE reduce-scatter requires at least two GPUs")
        if self.local_world_size < 1 or self.world_size % self.local_world_size:
            raise ValueError("world_size must be divisible by positive local_world_size")
        if self.max_M % self.world_size:
            raise ValueError("max_M must be divisible by world_size")
        self.local_rank = self.rank % self.local_world_size
        self.node_id = self.rank // self.local_world_size
        self.nnodes = self.world_size // self.local_world_size
        self.device_mesh = tle.device_mesh(tle.MeshConfig(device=self.local_world_size))
        self.world_mesh = tle.device_mesh(tle.MeshConfig(node=self.nnodes, device=self.local_world_size))
        if self.signal_buf.numel() < self.world_size:
            raise ValueError("signal_buf must contain one GEMM-ready flag per rank")
        if self.num_scatter_sms < 1:
            raise ValueError("num_scatter_sms must be positive")

        # GEMM-ready flags; tile counters use a separate workspace.
        self.scatter_signal_buf = self.signal_buf[:self.world_size]

    @property
    def num_rs_sms(self) -> int:
        """Return the communication SM budget."""
        if self.nnodes == 1:
            return self.num_scatter_sms
        return (self.num_scatter_sms + self.num_sync_sms + self.num_p2p_sms + self.num_reduction_sms)

    def finalize(self):

        if self._finalized:
            return
        torch.cuda.synchronize()
        tle.cleanup_communicator()
        self._single_node_repeat_cache.clear()
        self._single_node_launch_cache.clear()
        self._launch_cache.clear()
        self._finalized = True

    @property
    def rs_per_node_offset_elems(self) -> int:
        scatter_slots = 2 if self.nnodes == 1 else 1
        return scatter_slots * self.max_M * self.N

    @property
    def p2p_offset_elems(self) -> int:
        per_node_elems = (self.max_M // self.local_world_size) * self.N
        return self.rs_per_node_offset_elems + per_node_elems

    def scatter_view(self, M: int, N: int) -> torch.Tensor:
        nelems = M * N
        scatter_elems = self.max_M * self.N
        if nelems > scatter_elems:
            raise ValueError("shape exceeds the registered scatter buffer")
        use_alt = self.nnodes == 1 and self._scatter_parity != 0
        if M == self.max_M and N == self.N:
            return self.scatter_buf_alt if use_alt else self.scatter_buf
        start = (scatter_elems if use_alt else 0)
        return self.comm_buf[start:start + nelems].view(M, N)

    def rs_per_node_view(self, M: int, N: int) -> torch.Tensor:
        rows = M // self.local_world_size
        nelems = rows * N
        start = self.rs_per_node_offset_elems
        if start + nelems > self.p2p_offset_elems:
            raise ValueError("shape exceeds the registered per-node buffer")
        return self.comm_buf[start:start + nelems].view(rows, N)

    def p2p_view(self, M: int, N: int) -> torch.Tensor:
        rows = M // self.local_world_size
        nelems = rows * N
        start = self.p2p_offset_elems
        if start + nelems > self.comm_buf.numel():
            raise ValueError("shape exceeds the registered p2p buffer")
        return self.comm_buf[start:start + nelems].view(rows, N)

    def reset_barriers(self):
        self.signal_buf.zero_()


@triton.jit
def _scatter_kernel(
    input_ptr,
    local_scatter_ptr,
    dist_ctx: tl.constexpr,
    ready_ptr,
    M_per_rank,
    N,
    scatter_slot_offset,
    LOCAL_RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    SCATTER_NODE_SLICE_OFFSET_ELEMS: tl.constexpr,
    WAIT_FOR_READY: tl.constexpr,
    VECTORIZE_REMOTE: tl.constexpr,
    UNMASKED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    VECTORIZE_INPUT: tl.constexpr = False,
):
    """Scatter ready shards to local GPUs."""

    pid = tl.program_id(0)
    num_pid = tl.num_programs(0)
    num_tiles_m = tl.cdiv(M_per_rank, BLOCK_M)
    num_tiles_n = tl.cdiv(N, BLOCK_N)
    tiles_per_peer = num_tiles_m * num_tiles_n
    row_offs = tl.arange(0, BLOCK_M)
    col_offs = tl.arange(0, BLOCK_N)

    source_slot_offset_elems = LOCAL_RANK * M_per_rank * N
    # Assign CTAs round-robin to destination ranks so different CTAs drive
    # different peer links concurrently instead of serializing all targets.
    my_step = pid % WORLD_SIZE
    # Resolve local/remote pointer selection at compile time for the HCU backend.
    for step in tl.static_range(WORLD_SIZE):
        target_rank = (LOCAL_RANK + step + 1) % WORLD_SIZE
        if my_step == step:
            # Wait for this GPU to finish the destination GEMM shard.
            if WAIT_FOR_READY:
                while tl.load(ready_ptr + target_rank, volatile=True) == 0:
                    pass

            if target_rank == LOCAL_RANK:
                remote_base = local_scatter_ptr + source_slot_offset_elems
            else:
                remote_base = tle.remote(
                    dist_ctx,
                    space="device",
                    dtype=input_ptr.dtype.element_ty,
                    shard_id=target_rank,
                    offset=SCATTER_NODE_SLICE_OFFSET_ELEMS + scatter_slot_offset + source_slot_offset_elems,
                )

            group_size = (num_pid + WORLD_SIZE - 1 - step) // WORLD_SIZE
            local_pid = (pid - step) // WORLD_SIZE
            for local_tile in range(local_pid, tiles_per_peer, group_size):
                tile_m = local_tile // num_tiles_n
                tile_n = local_tile % num_tiles_n
                input_row = target_rank * M_per_rank + tile_m * BLOCK_M
                input_col = tile_n * BLOCK_N
                input_ptrs = (input_ptr + (input_row + row_offs[:, None]) * N + input_col + col_offs[None, :])
                if VECTORIZE_INPUT:
                    input_ptrs = tl.max_contiguous(
                        tl.multiple_of(input_ptrs, [1, 16]),
                        [1, BLOCK_N],
                    )
                if UNMASKED:
                    values = tl.load(input_ptrs, cache_modifier=".cg")
                else:
                    row_mask = (input_row + row_offs[:, None]) < (target_rank + 1) * M_per_rank
                    col_mask = (input_col + col_offs[None, :]) < N
                    values = tl.load(input_ptrs, mask=row_mask & col_mask, other=0.0, cache_modifier=".cg")

                scatter_row = tile_m * BLOCK_M
                scatter_ptrs = (remote_base + (scatter_row + row_offs[:, None]) * N + input_col + col_offs[None, :])
                if VECTORIZE_REMOTE:
                    # remote_base comes from tle.remote with unknown alignment;
                    # rows, tile columns, and buffer offsets are 16-byte aligned.
                    scatter_ptrs = tl.max_contiguous(
                        tl.multiple_of(scatter_ptrs, [1, 16]),
                        [1, BLOCK_N],
                    )
                if UNMASKED:
                    tl.store(scatter_ptrs, values)
                else:
                    scatter_row_mask = (scatter_row + row_offs[:, None]) < M_per_rank
                    tl.store(scatter_ptrs, values, mask=scatter_row_mask & col_mask)


@triton.jit
def _device_barrier_kernel(dist_ctx: tl.constexpr, mesh: tl.constexpr):
    """Synchronize local GPUs before reduction."""

    tle.distributed_barrier(
        mesh=mesh,
        device_dptr=dist_ctx,
        space="device",
        group_kind="block",
        barrier_kind="sync",
        order="acqrel",
        index=0,
    )


@triton.jit
def _world_barrier_kernel(dist_ctx: tl.constexpr, mesh: tl.constexpr):
    tle.distributed_barrier(
        mesh=mesh,
        device_dptr=dist_ctx,
        space="world",
        group_kind="block",
        barrier_kind="sync",
        order="acqrel",
        index=0,
    )


@triton.jit
def _inter_node_p2p_kernel(
    comm_buf,
    offset,
    local_world_size,
    M_per_rank,
    N,
    ctx: tl.constexpr,
    DTYPE: tl.constexpr,
    NODE_ID: tl.constexpr,
    NNODES: tl.constexpr,
    LOCAL_RANK: tl.constexpr,
    RS_OFFSET: tl.constexpr,
    P2P_OFFSET: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Send a locally reduced shard to its destination node."""
    remote_node_id = (offset + 1 + NODE_ID) % NNODES
    remote_rank = LOCAL_RANK + remote_node_id * local_world_size
    nelems_per_rank = M_per_rank * N

    # Reduction slots are indexed by destination node; receive slots by source node.
    src_offset = RS_OFFSET + remote_node_id * nelems_per_rank
    dst_offset = P2P_OFFSET + NODE_ID * nelems_per_rank

    remote_dst = tle.remote(
        ctx,
        space="node",
        dtype=DTYPE,
        shard_id=remote_rank,
        coopkind=tle.GroupKind.BLOCK,
        context_id=0,
    )

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < nelems_per_rank
    values = tl.load(
        comm_buf + src_offset + offsets,
        mask=mask,
    )
    tl.store(
        remote_dst + dst_offset + offsets,
        values,
        mask=mask,
    )


def _tl_dtype(dtype: torch.dtype) -> tl.dtype:
    if dtype == torch.bfloat16:
        return tl.bfloat16
    if dtype == torch.float16:
        return tl.float16
    if dtype == torch.float32:
        return tl.float32
    raise ValueError(f"unsupported TLE node-put dtype: {dtype}")


# All ranks evaluate the same candidates and select from aggregated timings.
KERNEL_CONFIGS = [
    {"BLOCK_M": 256, "BLOCK_N": 64, "scatter_num_warps": 8, "reduce_num_warps": 8, "final_num_warps": 8},
    {"BLOCK_M": 128, "BLOCK_N": 64, "scatter_num_warps": 4, "reduce_num_warps": 4, "final_num_warps": 4},
    {"BLOCK_M": 128, "BLOCK_N": 128, "scatter_num_warps": 4, "reduce_num_warps": 4, "final_num_warps": 4},
    {"BLOCK_M": 256, "BLOCK_N": 64, "scatter_num_warps": 4, "reduce_num_warps": 4, "final_num_warps": 4},
    {"BLOCK_M": 256, "BLOCK_N": 128, "scatter_num_warps": 4, "reduce_num_warps": 4, "final_num_warps": 4},
    {"BLOCK_M": 256, "BLOCK_N": 128, "scatter_num_warps": 8, "reduce_num_warps": 8, "final_num_warps": 8},
]

# Use SHAPES=MxN to override the default two-node, eight-GPU shape.
DEFAULT_SHAPES = [(2048, 4096)]


def _get_shapes():
    """Parse SHAPES=MxN; default to 2048x4096."""
    value = os.environ.get("SHAPES", "").strip()
    if not value:
        return list(DEFAULT_SHAPES)
    if "," in value:
        raise ValueError("Run exactly one SHAPES=MxN entry per torchrun process. "
                         "The node-space communication window cannot safely switch packed "
                         "layouts between shapes; launch a separate process for each shape.")
    parts = value.lower().split("x")
    if len(parts) != 2:
        raise ValueError("SHAPES must use MxN, for example 2048x4096")
    try:
        M, N = map(int, parts)
    except ValueError as exc:
        raise ValueError("SHAPES must contain integer M and N, for example 2048x4096") from exc
    if M <= 0 or N <= 0:
        raise ValueError("all SHAPES dimensions must be positive")
    return [(M, N)]


def get_test_dtype() -> torch.dtype:
    """Parse the shared BF16/FP16 benchmark dtype."""
    value = os.environ.get("DTYPE", "bf16").strip().lower()
    options = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
    }
    if value not in options:
        raise ValueError(f"unsupported DTYPE={value!r}; use bf16 or fp16")
    return options[value]


def _env_positive_int(name: str, default: int) -> int:
    value = int(os.environ.get(name, str(default)))
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _get_sms_candidates(total_sms: int, fixed_comm_sms: int) -> list[tuple[int, int]]:
    """Generate scatter/reduction allocations using all available SMs."""
    raw = os.environ.get("TLE_AUTOTUNE_CANDIDATES", "").strip()
    if raw:
        candidates = []
        seen = set()
        for item in raw.split(","):
            fields = item.strip().split(":")
            if len(fields) != 2:
                raise ValueError(f"invalid SMS candidate {item!r}; expected scatter:reduction")
            pair = (int(fields[0]), int(fields[1]))
            if pair[0] < 1 or pair[1] < 1:
                raise ValueError("SMS candidates must be positive")
            if pair not in seen:
                candidates.append(pair)
                seen.add(pair)
        if not candidates:
            raise ValueError("TLE_AUTOTUNE_CANDIDATES must not be empty")
        return candidates

    allocatable_sms = total_sms - fixed_comm_sms
    if allocatable_sms < 2:
        raise ValueError("at least two SMs must remain for scatter and reduction")

    # Test both scatter/reduction splits within the available SM budget.
    sms_axis = {1, 2, 4, 8, 12, 16}
    sms_axis.update(range(8, allocatable_sms, 8))
    sms_axis.update({
        allocatable_sms // 3,
        allocatable_sms // 2,
        (3 * allocatable_sms) // 4,
        allocatable_sms - 2,
    })
    sms_axis = sorted(value for value in sms_axis if 0 < value < allocatable_sms)
    candidates = set()
    for value in sms_axis:
        complement = allocatable_sms - value
        candidates.add((value, complement))
        candidates.add((complement, value))
    return sorted(candidates)


def _configure_sms(
    ctx: TleReduceScatter2DContext,
    num_scatter_sms: int,
    num_reduction_sms: int,
) -> None:
    """Apply scatter and reduction SM budgets."""
    if num_scatter_sms < 1 or num_reduction_sms < 1:
        raise ValueError("scatter and reduction SMS counts must be positive")
    ctx.num_scatter_sms = num_scatter_sms
    ctx.num_reduction_sms = num_reduction_sms


def _save_autotune_result(
    *,
    M: int,
    N: int,
    world_size: int,
    local_world_size: int,
    dtype: torch.dtype,
    best_config: dict,
    tle_median_ms: float,
    torch_median_ms: float,
    rank: int,
) -> None:
    """Save the selected configuration and measurements on rank zero."""
    if rank != 0:
        return
    output_value = os.environ.get("TLE_AUTOTUNE_OUTPUT", "tle_rs_autotune_results.json").strip()
    if not output_value:
        return

    output_path = Path(output_value)
    if output_path.exists():
        data = json.loads(output_path.read_text(encoding="utf-8"))
    else:
        data = {"version": 1, "results": {}}
    if not isinstance(data, dict) or not isinstance(data.get("results"), dict):
        raise ValueError(f"invalid autotune result file: {output_path}")

    dtype_name = str(dtype).removeprefix("torch.")
    key = (f"shape={M}x{N}/world={world_size}/"
           f"local_world={local_world_size}/dtype={dtype_name}")
    data["results"][key] = {
        "shape": [M, N],
        "world_size": world_size,
        "local_world_size": local_world_size,
        "dtype": dtype_name,
        "best_config": best_config,
        "tle_median_ms": tle_median_ms,
        "torch_median_ms": torch_median_ms,
        "speedup": torch_median_ms / tle_median_ms,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    temporary_path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, output_path)
    print(f"Saved autotune result to {output_path}", flush=True)


@triton.jit
def _ring_reduce_tma_kernel(
    local_scatter_ptr,
    output_ptr,
    M_per_rank,
    N,
    LOCAL_RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Sum shard contributions using TMA loads."""

    pid = tl.program_id(0)
    num_pid = tl.num_programs(0)
    num_tiles_m = tl.cdiv(M_per_rank, BLOCK_M)
    num_tiles_n = tl.cdiv(N, BLOCK_N)
    total_tiles = num_tiles_m * num_tiles_n
    scatter_desc = tl.make_tensor_descriptor(
        local_scatter_ptr,
        shape=[M_per_rank * WORLD_SIZE, N],
        strides=[N, 1],
        block_shape=[BLOCK_M, BLOCK_N],
    )
    output_desc = tl.make_tensor_descriptor(
        output_ptr,
        shape=[M_per_rank, N],
        strides=[N, 1],
        block_shape=[BLOCK_M, BLOCK_N],
    )

    for tile_id in range(pid, total_tiles, num_pid):
        tile_m = tile_id // num_tiles_n
        tile_n = tile_id % num_tiles_n
        row = tile_m * BLOCK_M
        col = tile_n * BLOCK_N
        source_rank = (LOCAL_RANK + 1) % WORLD_SIZE
        accum = scatter_desc.load([row + source_rank * M_per_rank, col])

        for i in range(1, WORLD_SIZE):
            source_rank = (LOCAL_RANK + i + 1) % WORLD_SIZE
            accum += scatter_desc.load([row + source_rank * M_per_rank, col])
        output_desc.store([row, col], accum)


@triton.jit
def _ring_reduce_lds_kernel(
    local_scatter_ptr,
    output_ptr,
    M_per_rank,
    N,
    LOCAL_RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    UNMASKED: tl.constexpr = False,
    VECTORIZE: tl.constexpr = False,
):
    """Sum shard contributions with regular global loads/stores (no TMA)."""

    pid = tl.program_id(0)
    num_pid = tl.num_programs(0)
    num_tiles_m = tl.cdiv(M_per_rank, BLOCK_M)
    num_tiles_n = tl.cdiv(N, BLOCK_N)
    total_tiles = num_tiles_m * num_tiles_n
    row_offs = tl.arange(0, BLOCK_M)
    col_offs = tl.arange(0, BLOCK_N)

    for tile_id in range(pid, total_tiles, num_pid):
        tile_m = tile_id // num_tiles_n
        tile_n = tile_id % num_tiles_n
        row = tile_m * BLOCK_M
        col = tile_n * BLOCK_N

        if UNMASKED:
            accum = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for i in range(WORLD_SIZE):
                source_rank = (LOCAL_RANK + i + 1) % WORLD_SIZE
                src_ptrs = (local_scatter_ptr + (row + source_rank * M_per_rank + row_offs[:, None]) * N + col +
                            col_offs[None, :])
                if VECTORIZE:
                    src_ptrs = tl.max_contiguous(
                        tl.multiple_of(src_ptrs, [1, 16]),
                        [1, BLOCK_N],
                    )
                accum += tl.load(src_ptrs, cache_modifier=".cg").to(tl.float32)

            out_ptrs = output_ptr + (row + row_offs[:, None]) * N + col + col_offs[None, :]
            if VECTORIZE:
                out_ptrs = tl.max_contiguous(
                    tl.multiple_of(out_ptrs, [1, 16]),
                    [1, BLOCK_N],
                )
            tl.store(out_ptrs, accum.to(output_ptr.dtype.element_ty))
        else:
            mask = (row + row_offs[:, None] < M_per_rank) & (col + col_offs[None, :] < N)
            accum = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for i in range(WORLD_SIZE):
                source_rank = (LOCAL_RANK + i + 1) % WORLD_SIZE
                src_ptrs = (local_scatter_ptr + (row + source_rank * M_per_rank + row_offs[:, None]) * N + col +
                            col_offs[None, :])
                accum += tl.load(src_ptrs, mask=mask, other=0.0, cache_modifier=".cg").to(tl.float32)

            out_ptrs = output_ptr + (row + row_offs[:, None]) * N + col + col_offs[None, :]
            tl.store(out_ptrs, accum.to(output_ptr.dtype.element_ty), mask=mask)


def _grid3(grid):
    grid = tuple(grid)
    return (grid[0], grid[1] if len(grid) > 1 else 1, grid[2] if len(grid) > 2 else 1)


def _make_cached_runner(compiled, grid):
    """Return a low-overhead launcher for a compiled kernel.

    The PPU Triton launcher supports calling its C launch entry directly once
    the grid and scratch requirements are known.  This avoids rebuilding
    Python metadata on every launch while falling back to the generic
    ``CompiledKernel`` runner when hooks are active, scratch buffers are
    required, or another backend is in use.
    """
    grid3 = _grid3(grid)
    launcher = getattr(compiled, "_run", None)
    fast_ok = (launcher is not None and hasattr(launcher, "launch") and hasattr(launcher, "launch_cooperative_grid")
               and hasattr(launcher, "launch_pdl") and hasattr(launcher, "_check_cooperative_capacity")
               and hasattr(compiled, "packed_metadata") and getattr(launcher, "global_scratch_size", 0) == 0
               and getattr(launcher, "profile_scratch_size", 0) == 0)
    if not fast_ok:
        return compiled[grid3]
    launch = launcher.launch
    function = compiled.function
    metadata = compiled.packed_metadata
    gx, gy, gz = grid3
    if launcher.launch_cooperative_grid:
        launcher._check_cooperative_capacity(gx, gy, gz, function)
    coop = int(launcher.launch_cooperative_grid)
    pdl = int(launcher.launch_pdl)
    fallback = compiled[grid3]

    def runner(*args):
        if _launch_hooks_active():
            return fallback(*args)
        active = triton.runtime.driver.active
        stream = active.get_current_stream(active.get_current_device())
        launch(gx, gy, gz, stream, function, coop, pdl, None, None, metadata, None, None, None, *args)

    # Expose the fixed launch metadata so callers can cache a fully bound
    # launch plan without re-entering the generic runner wrapper.
    runner._raw_launch = (launch, function, metadata, gx, gy, gz, coop, pdl)
    return runner


def _launch_hooks_active() -> bool:
    enter_hook = knobs.runtime.launch_enter_hook
    exit_hook = knobs.runtime.launch_exit_hook
    return bool(getattr(enter_hook, "calls", None) or getattr(exit_hook, "calls", None))


def _raw_launch_kernel(raw, stream, *args):
    launch, function, metadata, gx, gy, gz, coop, pdl = raw
    launch(gx, gy, gz, stream, function, coop, pdl, None, None, metadata, None, None, None, *args)


def _launch_barrier(ctx: TleReduceScatter2DContext, kernel, mesh):
    cache = ctx._launch_cache
    key = ("barrier", id(kernel), id(mesh))
    runner = cache.get(key)
    if runner is not None:
        runner(ctx.dist_ctx, mesh)
        return runner
    compiled = kernel[(1, )](dist_ctx=ctx.dist_ctx, mesh=mesh)
    runner = _make_cached_runner(compiled, (1, ))
    cache[key] = runner
    return runner


def _launch_scatter(
    ctx: TleReduceScatter2DContext,
    grid,
    input_ptr,
    local_scatter_ptr,
    ready_ptr,
    M_per_rank,
    N,
    scatter_slot_offset,
    local_rank,
    world_size,
    scatter_node_slice_offset,
    wait_for_ready,
    vectorize_remote,
    vectorize_input,
    unmasked,
    BLOCK_M,
    BLOCK_N,
    scatter_num_warps,
):
    cache = ctx._launch_cache
    grid = tuple(grid)
    input_aligned = input_ptr.data_ptr() % 16 == 0
    local_aligned = local_scatter_ptr.data_ptr() % 16 == 0
    ready_aligned = ready_ptr.data_ptr() % 16 == 0
    key = ("scatter", input_ptr.dtype, local_scatter_ptr.dtype, ready_ptr.dtype, input_aligned, local_aligned,
           ready_aligned, grid[0], M_per_rank, N, scatter_slot_offset, local_rank, world_size,
           scatter_node_slice_offset, wait_for_ready, vectorize_remote, vectorize_input, unmasked, BLOCK_M, BLOCK_N,
           scatter_num_warps)
    runner = cache.get(key)
    if runner is not None:
        runner(input_ptr, local_scatter_ptr, ctx.dist_ctx, ready_ptr, M_per_rank, N, scatter_slot_offset, local_rank,
               world_size, scatter_node_slice_offset, wait_for_ready, vectorize_remote, unmasked, BLOCK_M, BLOCK_N,
               vectorize_input)
        return runner
    compiled = _scatter_kernel[grid](
        input_ptr,
        local_scatter_ptr,
        ready_ptr=ready_ptr,
        M_per_rank=M_per_rank,
        N=N,
        scatter_slot_offset=scatter_slot_offset,
        dist_ctx=ctx.dist_ctx,
        LOCAL_RANK=local_rank,
        WORLD_SIZE=world_size,
        SCATTER_NODE_SLICE_OFFSET_ELEMS=scatter_node_slice_offset,
        WAIT_FOR_READY=wait_for_ready,
        VECTORIZE_REMOTE=vectorize_remote,
        VECTORIZE_INPUT=vectorize_input,
        UNMASKED=unmasked,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_warps=scatter_num_warps,
    )
    runner = _make_cached_runner(compiled, grid)
    cache[key] = runner
    return runner


def _launch_ring_reduce(
    kernel,
    grid,
    scatter_ptr,
    output_ptr,
    M_per_rank,
    N,
    *,
    local_rank,
    world_size,
    BLOCK_M,
    BLOCK_N,
    num_warps,
    cache=None,
):
    """Launch the reduction kernel with the LDS fast-path settings when available."""
    if kernel is _ring_reduce_lds_kernel:
        grid = tuple(grid)
        vector_elems = max(1, 16 // scatter_ptr.element_size())
        vectorize = (N % vector_elems == 0 and BLOCK_N % vector_elems == 0 and scatter_ptr.data_ptr() % 16 == 0
                     and output_ptr.data_ptr() % 16 == 0)
        unmasked = (M_per_rank % BLOCK_M == 0 and N % BLOCK_N == 0)
        scatter_aligned = scatter_ptr.data_ptr() % 16 == 0
        output_aligned = output_ptr.data_ptr() % 16 == 0
        key = ("reduce", grid[0], M_per_rank, N, local_rank, world_size, scatter_ptr.dtype, output_ptr.dtype,
               scatter_aligned, output_aligned, BLOCK_M, BLOCK_N, num_warps, unmasked, vectorize)
        runner = cache.get(key) if cache is not None else None
        if runner is not None:
            runner(scatter_ptr, output_ptr, M_per_rank, N, local_rank, world_size, BLOCK_M, BLOCK_N, unmasked,
                   vectorize)
            return runner
        compiled = kernel[grid](
            scatter_ptr,
            output_ptr,
            M_per_rank,
            N,
            LOCAL_RANK=local_rank,
            WORLD_SIZE=world_size,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            UNMASKED=unmasked,
            VECTORIZE=vectorize,
            num_warps=num_warps,
        )
        runner = _make_cached_runner(compiled, grid)
        if cache is not None:
            cache[key] = runner
        return runner
    kernel[grid](
        scatter_ptr,
        output_ptr,
        M_per_rank,
        N,
        LOCAL_RANK=local_rank,
        WORLD_SIZE=world_size,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_warps=num_warps,
    )
    return None


def create_tle_reduce_scatter_2d_ctx(max_M: int, N: int, rank: int, world_size: int, local_world_size: int,
                                     dtype: torch.dtype, with_gemm_output: bool = False,
                                     reduction_stream: Optional[torch.cuda.Stream] = None, num_reduction_sms: int = 15,
                                     num_scatter_sms: int = 16) -> TleReduceScatter2DContext:
    """Allocate and register the hierarchical reduce-scatter buffers."""

    validate_node_transfer_shape(max_M, N, world_size, local_world_size)

    per_node_rows = max_M // local_world_size
    scatter_elems = max_M * N
    per_node_elems = per_node_rows * N
    nnodes = world_size // local_world_size
    scatter_slots = 2 if nnodes == 1 else 1
    rs_start = scatter_slots * scatter_elems
    comm_elems = rs_start + 2 * per_node_elems
    with torch.cuda.use_mem_pool(tle.get_mem_pool()):
        gemm_out_buf = (torch.empty((max_M, N), dtype=dtype, device="cuda") if with_gemm_output else None)
        comm_buf = torch.empty((comm_elems, ), dtype=dtype, device="cuda")
        scatter_buf = comm_buf[:scatter_elems].view(max_M, N)
        scatter_buf_alt = (comm_buf[scatter_elems:2 *
                                    scatter_elems].view(max_M, N) if scatter_slots == 2 else scatter_buf)
        rs_per_node_buf = comm_buf[rs_start:rs_start + per_node_elems].view(per_node_rows, N)
        p2p_start = rs_start + per_node_elems
        p2p_buf = comm_buf[p2p_start:p2p_start + per_node_elems].view(per_node_rows, N)
        signal_buf = torch.empty((world_size, ), dtype=torch.int32, device="cuda")
    signal_buf.zero_()

    dist_ctx = tle.create_dist_tensor(comm_buf)
    return TleReduceScatter2DContext(
        max_M=max_M,
        N=N,
        rank=rank,
        world_size=world_size,
        local_world_size=local_world_size,
        dtype=dtype,
        with_gemm_output=with_gemm_output,
        gemm_out_buf=gemm_out_buf,
        comm_buf=comm_buf,
        scatter_buf=scatter_buf,
        scatter_buf_alt=scatter_buf_alt,
        rs_per_node_buf=rs_per_node_buf,
        p2p_buf=p2p_buf,
        signal_buf=signal_buf,
        dist_ctx=dist_ctx,
        reduction_stream=(reduction_stream if reduction_stream is not None else torch.cuda.Stream(priority=-1)),
        num_sync_sms=0,
        num_p2p_sms=1,
        num_reduction_sms=num_reduction_sms,
        num_scatter_sms=num_scatter_sms,
    )


def _set_tma_allocator():
    """Set the allocator for TMA descriptor storage."""

    def alloc_fn(size: int, alignment: int, stream: Optional[int]):
        return torch.empty(size, device="cuda", dtype=torch.int8)

    triton.set_allocator(alloc_fn)


def reduce_scatter_for_each_node(input_tensor: torch.Tensor, stream: torch.cuda.Stream, ctx: TleReduceScatter2DContext,
                                 ready_flags: Optional[torch.Tensor] = None, config: Optional[dict] = None,
                                 output_override: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Reduce locally for each destination node and launch transfers."""

    if config is None:
        config = KERNEL_CONFIGS[0]

    world_size = ctx.world_size
    local_world_size = ctx.local_world_size
    local_rank = ctx.local_rank
    reduction_stream = ctx.reduction_stream
    num_reduction_sms = ctx.num_reduction_sms
    nnodes = ctx.nnodes
    node_id = ctx.node_id
    M, N = input_tensor.shape
    scatter_buf = ctx.scatter_view(M, N)
    rs_per_node_buf = ctx.rs_per_node_view(M, N)
    p2p_buf = ctx.p2p_view(M, N)
    M_per_rank = M // world_size
    M_per_node = M_per_rank * local_world_size

    BLOCK_M = config["BLOCK_M"]
    BLOCK_N = config["BLOCK_N"]
    scatter_num_warps = config["scatter_num_warps"]
    reduce_num_warps = config["reduce_num_warps"]
    vector_elems = max(1, 16 // input_tensor.element_size())
    vectorize_remote = (N % vector_elems == 0 and BLOCK_N % vector_elems == 0)
    if scatter_buf.data_ptr() % 16:
        vectorize_remote = False
    unmasked_tiles = (M_per_rank % BLOCK_M == 0 and N % BLOCK_N == 0)

    tiles_per_peer = _ceil_div(M_per_rank, BLOCK_M) * _ceil_div(N, BLOCK_N)
    # Interleaved targets need at least one CTA per local rank.
    scatter_grid = (max(local_world_size, min(ctx.num_scatter_sms, tiles_per_peer * local_world_size)), )

    def reduce_launch_config(num_sms: int):
        tiles = _ceil_div(M_per_rank, 256) * _ceil_div(N, BLOCK_N)
        if num_sms != -1:
            tiles = min(tiles, num_sms)
        return (tiles, ), BLOCK_N, reduce_num_warps

    reduce_kernel = _ring_reduce_tma_kernel if tma_available() else _ring_reduce_lds_kernel

    # Only fused GEMM waits for per-rank ready flags.
    single_node = nnodes == 1

    with torch.cuda.stream(stream):
        for n in range(nnodes):
            # Process remote destinations first and this node last.
            cur_node_id = (node_id + n + 1) % nnodes

            input_intra_node = input_tensor[cur_node_id * M_per_node:(cur_node_id + 1) * M_per_node]

            scatter_for_node = scatter_buf[cur_node_id * M_per_node:(cur_node_id + 1) * M_per_node]

            if nnodes == 1 and output_override is not None:
                rs_per_node_output = output_override
            else:
                rs_per_node_output = rs_per_node_buf[cur_node_id * M_per_rank:(cur_node_id + 1) * M_per_rank]

            # Ready flags use global-rank order.

            signal_start = cur_node_id * local_world_size

            if ready_flags is not None:
                ready_for_node = ready_flags[signal_start:signal_start + local_world_size]
            else:
                ready_for_node = input_tensor

            # Select the destination node within the registered window; offsets are in elements.
            scatter_node_slice_offset_elems = cur_node_id * M_per_node * N
            vectorize_input = (N % vector_elems == 0 and BLOCK_N % vector_elems == 0
                               and input_intra_node.data_ptr() % 16 == 0)

            _launch_scatter(
                ctx,
                scatter_grid,
                input_intra_node,
                scatter_for_node,
                ready_for_node,
                M_per_rank,
                N,
                (ctx._scatter_parity * ctx.max_M * ctx.N if single_node else 0),
                local_rank,
                local_world_size,
                scatter_node_slice_offset_elems,
                ready_flags is not None,
                vectorize_remote,
                vectorize_input,
                unmasked_tiles,
                BLOCK_M,
                BLOCK_N,
                scatter_num_warps,
            )

            # Complete local scatter writes before reduction.
            _launch_barrier(ctx, _device_barrier_kernel, ctx.device_mesh)

            # Use the full reduction grid for the final destination node.
            node_reduce_sms = (-1 if n == nnodes - 1 else num_reduction_sms)

            reduce_grid, reduce_block_n, reduce_warps = reduce_launch_config(node_reduce_sms)

            if single_node:
                # One node needs no concurrent node-level work; keep scatter
                # and reduction ordered on the same stream.
                _launch_ring_reduce(
                    reduce_kernel,
                    reduce_grid,
                    scatter_for_node,
                    rs_per_node_output,
                    M_per_rank,
                    N,
                    local_rank=local_rank,
                    world_size=local_world_size,
                    BLOCK_M=256,
                    BLOCK_N=reduce_block_n,
                    num_warps=reduce_warps,
                    cache=ctx._launch_cache,
                )
            else:
                reduction_stream.wait_stream(stream)
                with torch.cuda.stream(reduction_stream):
                    _launch_ring_reduce(
                        reduce_kernel,
                        reduce_grid,
                        scatter_for_node,
                        rs_per_node_output,
                        M_per_rank,
                        N,
                        local_rank=local_rank,
                        world_size=local_world_size,
                        BLOCK_M=256,
                        BLOCK_N=reduce_block_n,
                        num_warps=reduce_warps,
                        cache=ctx._launch_cache,
                    )
                    if n == nnodes - 1:
                        p2p_buf[node_id * M_per_rank:(node_id + 1) * M_per_rank].copy_(rs_per_node_output)
                    else:
                        _inter_node_p2p_kernel[(ctx.num_p2p_sms, )](
                            ctx.comm_buf,
                            n,
                            local_world_size,
                            M_per_rank,
                            N,
                            ctx=ctx.dist_ctx,
                            DTYPE=_tl_dtype(ctx.dtype),
                            NODE_ID=node_id,
                            NNODES=nnodes,
                            LOCAL_RANK=local_rank,
                            RS_OFFSET=ctx.rs_per_node_offset_elems,
                            P2P_OFFSET=ctx.p2p_offset_elems,
                            BLOCK_SIZE=triton.next_power_of_2(M_per_rank * N),
                            num_warps=16,
                        )

    if not single_node:
        stream.wait_stream(reduction_stream)
    if nnodes == 1:
        if output_override is not None:
            return output_override
        return rs_per_node_buf[:M_per_rank * nnodes]
    return p2p_buf[:M_per_rank * nnodes]


def _reduce_scatter_single_node(input_tensor: torch.Tensor, ctx: TleReduceScatter2DContext, output: torch.Tensor,
                                ready_flags: Optional[torch.Tensor], config: dict,
                                use_tma: Optional[bool] = None) -> torch.Tensor:
    """Fast single-node path: scatter, barrier and local reduction."""

    M, N = input_tensor.shape
    world_size = ctx.world_size
    local_rank = ctx.local_rank
    M_per_rank = M // world_size
    BLOCK_M = config["BLOCK_M"]
    BLOCK_N = config["BLOCK_N"]
    scatter_num_warps = config["scatter_num_warps"]
    reduce_num_warps = config["reduce_num_warps"]
    if use_tma is None:
        use_tma = tma_available()
    parity = ctx._scatter_parity
    ready_for_node = ready_flags if ready_flags is not None else input_tensor
    input_aligned = input_tensor.data_ptr() % 16 == 0
    output_aligned = output.data_ptr() % 16 == 0
    ready_aligned = ready_for_node.data_ptr() % 16 == 0
    # Cache the fully bound scatter/barrier/reduce launches per shape, config
    # and buffer parity so repeated host calls avoid rebuilding launch state.
    plan_key = (M, N, parity, ctx.num_scatter_sms, BLOCK_M, BLOCK_N, scatter_num_warps, reduce_num_warps, use_tma,
                input_tensor.dtype, output.dtype, ready_for_node.dtype, input_aligned, output_aligned, ready_aligned,
                ready_flags is not None)
    config_values = (BLOCK_M, BLOCK_N, scatter_num_warps, reduce_num_warps)
    plan = ctx._single_node_launch_cache.get(plan_key)
    if plan is not None:
        plan(input_tensor, output, ready_for_node)
        # Remember the exact call signature for the cheap identity fast path.
        ctx._single_node_repeat_cache[parity] = (input_tensor, output, ready_flags, config_values, use_tma,
                                                 ctx.num_scatter_sms, input_tensor.shape, output.shape,
                                                 input_tensor.dtype, output.dtype, ready_for_node.dtype,
                                                 input_tensor.data_ptr(), output.data_ptr(), ready_for_node.data_ptr(),
                                                 plan)
        return output

    scatter_buf = ctx.scatter_view(M, N)
    scatter_aligned = scatter_buf.data_ptr() % 16 == 0
    vector_elems = max(1, 16 // input_tensor.element_size())
    vectorize_remote = (N % vector_elems == 0 and BLOCK_N % vector_elems == 0 and scatter_aligned)
    vectorize_input = (N % vector_elems == 0 and BLOCK_N % vector_elems == 0 and input_aligned)
    unmasked_tiles = M_per_rank % BLOCK_M == 0 and N % BLOCK_N == 0
    tiles_per_peer = _ceil_div(M_per_rank, BLOCK_M) * _ceil_div(N, BLOCK_N)
    scatter_grid = (max(world_size, min(ctx.num_scatter_sms, tiles_per_peer * world_size)), )
    scatter_slot_offset = parity * ctx.max_M * ctx.N
    wait_for_ready = ready_flags is not None
    runner_sc = _launch_scatter(
        ctx,
        scatter_grid,
        input_tensor,
        scatter_buf,
        ready_for_node,
        M_per_rank,
        N,
        scatter_slot_offset,
        local_rank,
        world_size,
        0,
        wait_for_ready,
        vectorize_remote,
        vectorize_input,
        unmasked_tiles,
        BLOCK_M,
        BLOCK_N,
        scatter_num_warps,
    )
    runner_bar = _launch_barrier(ctx, _device_barrier_kernel, ctx.device_mesh)
    reduce_kernel = _ring_reduce_tma_kernel if use_tma else _ring_reduce_lds_kernel
    reduce_grid = (_ceil_div(M_per_rank, 256) * _ceil_div(N, BLOCK_N), )
    runner_red = _launch_ring_reduce(
        reduce_kernel,
        reduce_grid,
        scatter_buf,
        output,
        M_per_rank,
        N,
        local_rank=local_rank,
        world_size=world_size,
        BLOCK_M=256,
        BLOCK_N=BLOCK_N,
        num_warps=reduce_num_warps,
        cache=ctx._launch_cache,
    )
    if runner_sc is not None and runner_bar is not None and runner_red is not None:
        raw_sc = getattr(runner_sc, "_raw_launch", None)
        raw_bar = getattr(runner_bar, "_raw_launch", None)
        raw_red = getattr(runner_red, "_raw_launch", None)
        reduce_elems = max(1, 16 // scatter_buf.element_size())
        reduce_unmasked = M_per_rank % 256 == 0 and N % BLOCK_N == 0
        reduce_vectorize = (N % reduce_elems == 0 and BLOCK_N % reduce_elems == 0 and scatter_aligned
                            and output_aligned)
        dist_ctx = ctx.dist_ctx
        mesh = ctx.device_mesh

        def launch_plan(
            inp,
            out,
            ready_ptr,
            _raw_sc=raw_sc,
            _raw_bar=raw_bar,
            _raw_red=raw_red,
            _runner_sc=runner_sc,
            _runner_bar=runner_bar,
            _runner_red=runner_red,
        ):
            if (_raw_sc is not None and _raw_bar is not None and _raw_red is not None and not _launch_hooks_active()):
                active = triton.runtime.driver.active
                stream = active.get_current_stream(active.get_current_device())
                _raw_launch_kernel(_raw_sc, stream, inp, scatter_buf, dist_ctx, ready_ptr, M_per_rank, N,
                                   scatter_slot_offset, local_rank, world_size, 0, wait_for_ready, vectorize_remote,
                                   unmasked_tiles, BLOCK_M, BLOCK_N, vectorize_input)
                _raw_launch_kernel(_raw_bar, stream, dist_ctx, mesh)
                _raw_launch_kernel(_raw_red, stream, scatter_buf, out, M_per_rank, N, local_rank, world_size, 256,
                                   BLOCK_N, reduce_unmasked, reduce_vectorize)
            else:
                _runner_sc(inp, scatter_buf, dist_ctx, ready_ptr, M_per_rank, N, scatter_slot_offset, local_rank,
                           world_size, 0, wait_for_ready, vectorize_remote, unmasked_tiles, BLOCK_M, BLOCK_N,
                           vectorize_input)
                _runner_bar(dist_ctx, mesh)
                _runner_red(scatter_buf, out, M_per_rank, N, local_rank, world_size, 256, BLOCK_N, reduce_unmasked,
                            reduce_vectorize)

        ctx._single_node_launch_cache[plan_key] = launch_plan
        ctx._single_node_repeat_cache[parity] = (input_tensor, output, ready_flags, config_values, use_tma,
                                                 ctx.num_scatter_sms, input_tensor.shape, output.shape,
                                                 input_tensor.dtype, output.dtype, ready_for_node.dtype,
                                                 input_tensor.data_ptr(), output.data_ptr(), ready_for_node.data_ptr(),
                                                 launch_plan)
    return output


def reduce_scatter_multi_node(input_tensor: torch.Tensor, stream: torch.cuda.Stream, ctx: TleReduceScatter2DContext,
                              output: torch.Tensor, ready_flags: Optional[torch.Tensor] = None,
                              config: Optional[dict] = None) -> torch.Tensor:
    """Combine node contributions into the final output shard."""

    if config is None:
        config = KERNEL_CONFIGS[0]

    M, N = input_tensor.shape
    M_per_rank = M // ctx.world_size

    if ctx.nnodes == 1:
        return reduce_scatter_for_each_node(input_tensor, stream, ctx, ready_flags, config=config,
                                            output_override=output)
    rs_result_per_node = reduce_scatter_for_each_node(input_tensor, stream, ctx, ready_flags, config=config)

    final_grid = (_ceil_div(M_per_rank, config["BLOCK_M"]) * _ceil_div(N, config["BLOCK_N"]), )
    reduce_kernel = _ring_reduce_tma_kernel if tma_available() else _ring_reduce_lds_kernel

    # With one node, the final reduction copies the local result.
    with torch.cuda.stream(stream):
        if ctx.nnodes > 1:
            # Local reduction/P2P precede this barrier; one CTA owns index 0.
            _launch_barrier(ctx, _world_barrier_kernel, ctx.world_mesh)
        _launch_ring_reduce(
            reduce_kernel,
            final_grid,
            rs_result_per_node,
            output,
            M_per_rank,
            N,
            local_rank=ctx.node_id,
            world_size=ctx.nnodes,
            BLOCK_M=config["BLOCK_M"],
            BLOCK_N=config["BLOCK_N"],
            num_warps=config["final_num_warps"],
            cache=ctx._launch_cache,
        )
    return output


def reduce_scatter_2d_op(input_tensor: torch.Tensor, ctx: TleReduceScatter2DContext,
                         output: Optional[torch.Tensor] = None, ready_flags: Optional[torch.Tensor] = None,
                         config: Optional[dict] = None) -> torch.Tensor:
    """Validate inputs and run hierarchical reduce-scatter."""

    if config is None:
        config = KERNEL_CONFIGS[0]

    # Fast path for repeated calls with identical tensors, config and buffers.
    if output is not None and ctx.nnodes == 1:
        repeat = ctx._single_node_repeat_cache.get(ctx._scatter_parity)
        if repeat is not None:
            (repeat_input, repeat_output, repeat_ready, repeat_config, repeat_tma, repeat_sms, repeat_in_shape,
             repeat_out_shape, repeat_in_dtype, repeat_out_dtype, repeat_ready_dtype, repeat_in_ptr, repeat_out_ptr,
             repeat_ready_ptr, repeat_plan) = repeat
            if (input_tensor is repeat_input and output is repeat_output and ready_flags is repeat_ready
                    and input_tensor.data_ptr() == repeat_in_ptr and output.data_ptr() == repeat_out_ptr
                    and input_tensor.shape == repeat_in_shape and output.shape == repeat_out_shape
                    and input_tensor.dtype == repeat_in_dtype and output.dtype == repeat_out_dtype
                    and (ready_flags is None or
                         (ready_flags.data_ptr() == repeat_ready_ptr and ready_flags.dtype == repeat_ready_dtype
                          and ready_flags.numel() == ctx.world_size)) and ctx.num_scatter_sms == repeat_sms
                    and tma_available() == repeat_tma
                    and (config["BLOCK_M"], config["BLOCK_N"], config["scatter_num_warps"],
                         config["reduce_num_warps"]) == repeat_config):
                ready_for_node = ready_flags if ready_flags is not None else input_tensor
                repeat_plan(input_tensor, output, ready_for_node)
                ctx._scatter_parity ^= 1
                if ready_flags is not None:
                    ctx.reset_barriers()
                return output

    M, N = input_tensor.shape
    validate_node_transfer_shape(M, N, ctx.world_size, ctx.local_world_size)
    if input_tensor.dtype != ctx.dtype or N > ctx.N:
        raise ValueError("input shape/dtype exceeds reduce-scatter context")
    if M > ctx.max_M:
        raise ValueError("M exceeds reduce-scatter context capacity")
    M_per_rank = M // ctx.world_size
    use_tma = tma_available()
    if use_tma and M_per_rank < 256:
        raise ValueError("M_per_rank must be >= 256 for the TMA reduce kernel")
    if M_per_rank < config["BLOCK_M"]:
        raise ValueError(f"M_per_rank ({M_per_rank}) must be >= BLOCK_M ({config['BLOCK_M']})")
    if N < config["BLOCK_N"]:
        raise ValueError(f"N ({N}) must be >= BLOCK_N ({config['BLOCK_N']})")
    if output is None:
        output = torch.empty((M_per_rank, N), dtype=input_tensor.dtype, device=input_tensor.device)
    if output.shape != (M_per_rank, N):
        raise ValueError("output has an invalid reduce-scatter shape")
    if ready_flags is not None and ready_flags.numel() != ctx.world_size:
        raise ValueError("ready_flags must contain one entry per target rank")

    if use_tma:
        _set_tma_allocator()

    single_node = ctx.nnodes == 1
    if single_node:
        output = _reduce_scatter_single_node(input_tensor, ctx, output, ready_flags, config, use_tma=use_tma)
        # Double-buffered single-node scatter slots make the per-call start
        # barrier unnecessary: the post-scatter barrier already orders each
        # slot's reuse after every rank's previous reduction.
        ctx._scatter_parity ^= 1
        if ready_flags is not None:
            ctx.reset_barriers()
        return output

    reduction_stream = ctx.reduction_stream
    scatter_stream = torch.cuda.current_stream()
    if scatter_stream is reduction_stream:
        raise ValueError("scatter_stream and reduction_stream must be distinct")
    _launch_barrier(ctx, _device_barrier_kernel, ctx.device_mesh)

    output = reduce_scatter_multi_node(input_tensor, scatter_stream, ctx, output, ready_flags, config=config)

    if ready_flags is not None:
        ctx.reset_barriers()
    return output


def torch_rs(input_tensor: torch.Tensor, TP_GROUP) -> torch.Tensor:
    output = torch.empty((input_tensor.shape[0] // TP_GROUP.size(), input_tensor.shape[1]), dtype=input_tensor.dtype,
                         device=input_tensor.device)
    dist.reduce_scatter_tensor(output, input_tensor, group=TP_GROUP)
    return output


def _assert_close_on_all_ranks(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    shape,
    stage: str,
    atol: float = 6e-2,
    rtol: float = 6e-2,
):
    """Raise on all ranks if any result fails validation."""
    abs_diff = (actual.float() - expected.float()).abs()
    tolerance = atol + rtol * expected.float().abs()
    bad_mask = torch.isnan(abs_diff) | (abs_diff > tolerance)
    local_bad_count = bad_mask.sum(dtype=torch.int64)
    local_max_abs_diff = abs_diff.max()

    global_bad_count = local_bad_count.clone()
    global_max_abs_diff = local_max_abs_diff.clone()
    dist.all_reduce(global_bad_count, op=dist.ReduceOp.SUM)
    dist.all_reduce(global_max_abs_diff, op=dist.ReduceOp.MAX)

    if global_bad_count.item() != 0:
        if local_bad_count.item() != 0:
            print(
                f"[Rank {dist.get_rank()}] shape={shape} stage={stage} FAILED "
                f"bad_elements={local_bad_count.item()} "
                f"local_max_abs_diff={local_max_abs_diff.item():.6f}",
                flush=True,
            )
        if dist.get_rank() == 0:
            print(
                f"shape={shape} stage={stage} global FAILED "
                f"bad_elements={global_bad_count.item()} "
                f"global_max_abs_diff={global_max_abs_diff.item():.6f}",
                flush=True,
            )
        # Flush failure diagnostics before other ranks exit.
        dist.barrier()
        raise AssertionError(f"distributed correctness check failed for shape={shape}, stage={stage}")


def benchmark_reduce_scatter_2d(
    input_tensor: torch.Tensor,
    ctx: TleReduceScatter2DContext,
    output: torch.Tensor,
    config: dict,
    warmup: int,
    iters: int,
    benchmark_torch: bool = True,
):
    """Measure TLE and PyTorch reduce-scatter latency."""

    def run_tle():
        reduce_scatter_2d_op(input_tensor, ctx, output=output, config=config)

    def run_torch():
        dist.reduce_scatter_tensor(output, input_tensor, group=dist.group.WORLD)

    def _time_one(fn):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        dist.barrier()
        start.record(torch.cuda.current_stream())
        fn()
        end.record(torch.cuda.current_stream())
        torch.cuda.synchronize()
        return start.elapsed_time(end)

    for _ in range(warmup):
        dist.barrier()
        run_tle()
        if benchmark_torch:
            dist.barrier()
            run_torch()

    tle_times = [_time_one(run_tle) for _ in range(iters)]
    torch_times = ([_time_one(run_torch) for _ in range(iters)] if benchmark_torch else None)

    def _median(times_ms):
        return float(statistics.median(times_ms))

    results = {"tle": {"median_ms": _median(tle_times)}}
    if torch_times is not None:
        results["torch"] = {"median_ms": _median(torch_times)}
    return results


def _select_best_config(configs, benchmark, *, warmup, iters):
    """Select the same lowest-latency configuration on all ranks."""
    if not configs:
        raise ValueError("autotuning requires at least one candidate")
    scores = torch.tensor(
        [benchmark(config, warmup, iters)["tle"]["median_ms"] for config in configs],
        dtype=torch.float32,
        device="cuda",
    )
    # Score each configuration by the maximum rank-local median.
    dist.all_reduce(scores, op=dist.ReduceOp.MAX)
    return configs[int(scores.argmin().item())]


def main():
    (M, N), = _get_shapes()
    dtype = get_test_dtype()
    # Initialize NCCL and the FlagCX runtime.
    tle.get_mem_pool()
    rank = dist.get_rank()
    TP_GROUP = dist.group.WORLD
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
    torch.cuda.set_device(local_rank)

    if world_size < 2:
        print("This example needs at least two GPUs", file=sys.stderr)
        return
    use_tma = tma_available()
    if not use_tma and rank == 0:
        print("TMA unavailable; using regular load/store ring reduce", flush=True)

    validate_node_transfer_shape(M, N, world_size, local_world_size)
    if use_tma and N % 8:
        raise ValueError(f"N={N} must be divisible by 8 for {dtype} TMA row alignment")
    if use_tma and M // world_size < 256:
        if rank == 0:
            print(f"Skipping shape ({M}, {N}): M_per_rank must be >= 256")
        tle.cleanup_communicator()
        return
    if rank == 0:
        print(f"SHAPES={M}x{N} dtype={dtype}", flush=True)
    total_sms = torch.cuda.get_device_properties("cuda").multi_processor_count
    fixed_comm_sms = 1  # num_p2p_sms=1; num_sync_sms=0
    sms_candidates = [
        pair for pair in _get_sms_candidates(total_sms, fixed_comm_sms)
        if pair[0] + pair[1] + fixed_comm_sms == total_sms
    ]
    if not sms_candidates:
        raise ValueError("every standalone SMS candidate must satisfy scatter + reduction "
                         f"+ fixed_comm == total_sms ({total_sms})")
    initial_scatter_sms, initial_reduction_sms = sms_candidates[0]
    if rank == 0:
        print(
            f"SMS autotune candidates ({len(sms_candidates)}): "
            f"{sms_candidates}; total_sms={total_sms}; "
            f"fixed_comm_sms={fixed_comm_sms}; all_sms_allocated=True",
            flush=True,
        )

    ctx = create_tle_reduce_scatter_2d_ctx(M, N, rank, world_size, local_world_size, dtype,
                                           num_reduction_sms=initial_reduction_sms, num_scatter_sms=initial_scatter_sms)

    try:
        M_per_rank = M // world_size
        valid_configs = [c for c in KERNEL_CONFIGS if c["BLOCK_M"] <= M_per_rank and c["BLOCK_N"] <= N]
        if not valid_configs:
            if rank == 0:
                print(f"Skipping shape ({M}, {N}): no config fits")
            return

        sms_reference_config = valid_configs[0]
        max_scatter_ctas = (_ceil_div(M_per_rank, sms_reference_config["BLOCK_M"]) *
                            _ceil_div(N, sms_reference_config["BLOCK_N"]))
        # Local reduction uses BLOCK_M=256.
        max_reduction_ctas = (_ceil_div(M_per_rank, 256) * _ceil_div(N, sms_reference_config["BLOCK_N"]))
        shape_sms_candidates = [
            pair for pair in sms_candidates if pair[0] <= max_scatter_ctas and pair[1] <= max_reduction_ctas
        ]
        if not shape_sms_candidates:
            raise ValueError(f"no useful SMS candidate fits shape ({M}, {N})")
        if rank == 0:
            print(
                f"shape=({M}, {N}) useful SMS candidates "
                f"({len(shape_sms_candidates)}): {shape_sms_candidates}",
                flush=True,
            )

        if rank == 0:
            print(
                f"shape=({M}, {N}) starting correctness check",
                flush=True,
            )
        input_tensor = torch.rand((M, N), dtype=dtype, device="cuda")
        output = torch.empty((M_per_rank, N), dtype=dtype, device="cuda")
        torch_output = torch_rs(input_tensor, TP_GROUP)
        torch.cuda.synchronize()

        def check_config(config, stage):
            reduce_scatter_2d_op(input_tensor, ctx, output=output, config=config)
            torch.cuda.current_stream().wait_stream(ctx.reduction_stream)
            torch.cuda.synchronize()
            _assert_close_on_all_ranks(output, torch_output, shape=(M, N), stage=stage)

        check_config(valid_configs[0], stage="initial")

        sms_configs = [{
            "num_scatter_sms": scatter_sms,
            "num_reduction_sms": reduction_sms,
        } for scatter_sms, reduction_sms in shape_sms_candidates]
        sms_warmup = _env_positive_int("TLE_AUTOTUNE_WARMUP", 10)
        sms_iters = _env_positive_int("TLE_AUTOTUNE_ITERS", 30)

        def benchmark_config(config, warmup, iters, *, tune_sms=False):
            candidates = sms_configs if tune_sms else valid_configs
            label = "SMS" if tune_sms else "kernel"
            if tune_sms:
                _configure_sms(ctx, config["num_scatter_sms"], config["num_reduction_sms"])
                torch.cuda.synchronize()
                dist.barrier()
            index = candidates.index(config) + 1
            if rank == 0:
                print(f"shape=({M}, {N}) {label} autotune "
                      f"[{index}/{len(candidates)}] starting: {config}", flush=True)
            results = benchmark_reduce_scatter_2d(
                input_tensor,
                ctx,
                output,
                valid_configs[0] if tune_sms else config,
                warmup,
                iters,
                benchmark_torch=False,
            )
            if rank == 0:
                print(
                    f"shape=({M}, {N}) {label} autotune "
                    f"[{index}/{len(candidates)}] completed: "
                    f"TLE median={results['tle']['median_ms']:.3f}ms", flush=True)
            return results

        best_sms_cfg = _select_best_config(
            sms_configs,
            lambda config, warmup, iters: benchmark_config(config, warmup, iters, tune_sms=True),
            warmup=sms_warmup,
            iters=sms_iters,
        )
        _configure_sms(
            ctx,
            best_sms_cfg["num_scatter_sms"],
            best_sms_cfg["num_reduction_sms"],
        )
        torch.cuda.synchronize()
        dist.barrier()
        if rank == 0:
            print(
                f"shape=({M}, {N}) selected SMS config={best_sms_cfg}",
                flush=True,
            )

        best_kernel_cfg = _select_best_config(
            valid_configs,
            benchmark_config,
            warmup=10,
            iters=30,
        )
        best_cfg = {
            **best_kernel_cfg,
            **best_sms_cfg,
            "num_p2p_sms": ctx.num_p2p_sms,
            "num_sync_sms": ctx.num_sync_sms,
        }

        check_config(best_cfg, stage="selected")

        if rank == 0:
            print(
                f"shape=({M}, {N}) selected best_config={best_cfg}; "
                "final benchmark starting",
                flush=True,
            )
        best_results = benchmark_reduce_scatter_2d(input_tensor, ctx, output, best_cfg, 10, 200)
        global_medians = torch.tensor(
            [best_results["tle"]["median_ms"], best_results["torch"]["median_ms"]],
            dtype=torch.float64,
            device="cuda",
        )
        dist.all_reduce(global_medians, op=dist.ReduceOp.MAX)
        tle_median_ms, torch_median_ms = map(float, global_medians.tolist())

        # Validate communication state after benchmarking.
        check_config(best_cfg, stage="post_benchmark")

        if rank == 0:
            print(f"shape=({M}, {N}) correctness=PASSED "
                  f"best_config={best_cfg} "
                  f"TLE median={tle_median_ms:.3f}ms "
                  f"Torch median={torch_median_ms:.3f}ms "
                  f"speedup={torch_median_ms / tle_median_ms:.2f}x")

        _save_autotune_result(
            M=M,
            N=N,
            world_size=world_size,
            local_world_size=local_world_size,
            dtype=dtype,
            best_config=best_cfg,
            tle_median_ms=tle_median_ms,
            torch_median_ms=torch_median_ms,
            rank=rank,
        )

        torch.cuda.synchronize()
        dist.barrier()
    finally:
        ctx.finalize()


if __name__ == "__main__":
    main()
