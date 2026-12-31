import re

import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton._C import libtriton
from triton._C.libtriton import ir
from triton.compiler.errors import CompilationError

from test_tle_utils import compile_musa, compile_to_ttir, mthreads_backend, require_mthreads_libtriton

require_mthreads_libtriton()


@triton.jit
def _local_ptr_subview_kernel(out_ptr, BLOCK: tl.constexpr):
    init = tl.arange(0, 64).to(tl.float32) + 1.0
    smem = tle.gpu.alloc((64, ), dtype=tl.float32, init_value=init, nv_mma_shared_layout=False)
    offsets = tl.arange(0, BLOCK) * 2
    ptrs = tle.gpu.local_ptr(smem, (offsets, ))
    values = tl.load(ptrs)
    tl.store(out_ptr + tl.arange(0, BLOCK), values)


@triton.jit
def _local_ptr_scalar_kernel(out_ptr):
    init = tl.full((16, ), 0.0, tl.float32)
    smem = tle.gpu.alloc((16, ), dtype=tl.float32, init_value=init, nv_mma_shared_layout=False)
    ptr = tle.gpu.local_ptr(smem, (5, ))
    tl.store(ptr, 42.0)
    value = tl.load(ptr)
    tl.store(out_ptr, value)


@triton.jit
def _local_ptr_full_view_kernel(out_ptr):
    smem = tle.gpu.alloc((16, ), dtype=tl.float32, nv_mma_shared_layout=False)
    values = tl.arange(0, 16).to(tl.float32) + 7.0
    ptrs = tle.gpu.local_ptr(smem)
    tl.store(ptrs, values)
    loaded = tl.load(ptrs)
    tl.store(out_ptr + tl.arange(0, 16), loaded)


@triton.jit
def _local_ptr_reduction_round_trip_kernel(x_ptr, out_ptr, ROWS: tl.constexpr, COLS: tl.constexpr,
                                           FULL_INDICES: tl.constexpr):
    rows = tl.arange(0, ROWS)
    cols = tl.arange(0, COLS)
    values = tl.load(x_ptr + rows[:, None] * COLS + cols[None, :])
    reduced = tl.sum(values, axis=1)
    smem = tle.gpu.alloc((ROWS, ), dtype=tl.float32, nv_mma_shared_layout=False)
    if FULL_INDICES:
        ptr = tle.gpu.local_ptr(smem, (rows, ))
    else:
        ptr = tle.gpu.local_ptr(smem)
    tl.store(ptr, reduced)
    loaded = tl.load(ptr)
    tl.store(out_ptr + rows, loaded * 2.0 + rows.to(tl.float32))


@triton.jit
def _local_ptr_full_view_atomic_kernel(x_ptr, out_ptr, ROWS: tl.constexpr, COLS: tl.constexpr):
    rows = tl.arange(0, ROWS)
    cols = tl.arange(0, COLS)
    values = tl.load(x_ptr + rows[:, None] * COLS + cols[None, :])
    increments = tl.sum(values, axis=1)
    init = rows * 3 - 97
    smem = tle.gpu.alloc((ROWS, ), dtype=tl.int32, init_value=init, nv_mma_shared_layout=False)
    ptr = tle.gpu.local_ptr(smem)
    # The reduction supplies the atomic value and mask in a different layout
    # from the full-view loads and their pointwise users.
    active = increments > 0
    before = tl.load(ptr)
    old = tl.atomic_add(ptr, increments, mask=active, sem="relaxed", scope="cta")
    after = tl.load(ptr)
    tl.store(out_ptr + rows, before * 2 + rows)
    tl.store(out_ptr + ROWS + rows, tl.where(active, old, -100000))
    tl.store(out_ptr + 2 * ROWS + rows, after * 3 - rows)


@triton.jit
def _local_ptr_axpy_kernel(x_ptr, y_ptr, out_ptr, numel, alpha, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel

    smem = tle.gpu.alloc((BLOCK, ), dtype=tl.float32, nv_mma_shared_layout=False)
    ptrs = tle.gpu.local_ptr(smem, (tl.arange(0, BLOCK), ))

    x_vals = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    tl.store(ptrs, x_vals, mask=mask)

    shared_values = tl.load(ptrs, mask=mask, other=0.0)
    y_values = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    updated = shared_values * alpha + y_values

    tl.store(ptrs, updated, mask=mask)
    out_vals = tl.load(ptrs, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, out_vals, mask=mask)


@triton.jit
def _local_ptr_constant_store_kernel(out_ptr, numel, value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel

    smem = tle.gpu.alloc((BLOCK, ), dtype=tl.float32, nv_mma_shared_layout=False)
    ptrs = tle.gpu.local_ptr(smem, (tl.arange(0, BLOCK), ))

    init = tl.full((BLOCK, ), value, tl.float32)
    tl.store(ptrs, init, mask=mask)
    out_vals = tl.load(ptrs, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, out_vals, mask=mask)


@triton.jit
def _local_ptr_full_view_tail_mask_kernel(out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel

    smem = tle.gpu.alloc((BLOCK, ), dtype=tl.int32, nv_mma_shared_layout=False)
    ptrs = tle.gpu.local_ptr(smem)

    vals = tl.arange(0, BLOCK)
    tl.store(ptrs, vals)

    out_vals = tl.load(ptrs, mask=mask, other=-1)
    tl.store(out_ptr + offsets, out_vals, mask=mask)


@triton.jit
def _local_ptr_full_view_2d_copy_kernel(x_ptr, out_ptr, stride_xm, stride_xn, stride_om, stride_on, ROWS: tl.constexpr,
                                        COLS: tl.constexpr):
    smem = tle.gpu.alloc((ROWS, COLS), dtype=tl.float32, nv_mma_shared_layout=False)
    rows = tl.arange(0, ROWS)[:, None]
    cols = tl.arange(0, COLS)[None, :]
    x_tile = x_ptr + rows * stride_xm + cols * stride_xn
    tle.gpu.copy(x_tile, smem, (ROWS, COLS))

    full_ptrs = tle.gpu.local_ptr(smem)
    vals = tl.load(full_ptrs)

    out_tile = out_ptr + rows * stride_om + cols * stride_on
    tl.store(out_tile, vals)


@triton.jit
def _local_ptr_local_load_none_kernel(out_ptr, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    smem = tle.gpu.alloc((BLOCK, ), dtype=tl.int32, nv_mma_shared_layout=False)
    ptrs = tle.gpu.local_ptr(smem)
    tl.store(ptrs, idx + 3)
    vals = tl.load(ptrs)
    tl.store(out_ptr + idx, vals)


@triton.jit
def _local_ptr_local_load_full_indices_kernel(out_ptr, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    smem = tle.gpu.alloc((BLOCK, ), dtype=tl.int32, nv_mma_shared_layout=False)
    ptrs = tle.gpu.local_ptr(smem, (idx, ))
    tl.store(ptrs, idx + 5)
    vals = tl.load(ptrs)
    tl.store(out_ptr + idx, vals)


@triton.jit
def _local_ptr_conditional_mask_store_kernel(out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    mask = idx < numel

    smem = tle.gpu.alloc((BLOCK, ), dtype=tl.int32, nv_mma_shared_layout=False)
    ptrs = tle.gpu.local_ptr(smem, (idx, ))

    if pid == 0:
        tl.store(ptrs, idx, mask=mask)

    vals = tl.load(ptrs, mask=mask, other=-1)
    tl.store(out_ptr + idx, vals, mask=mask)


@triton.jit
def _local_ptr_looped_elementwise_kernel(x_ptr, y_ptr, out_ptr, numel, alpha, BLOCK: tl.constexpr, CHUNKS: tl.constexpr,
                                         SLICES: tl.constexpr, SLICE_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK * CHUNKS

    smem = tle.gpu.alloc((BLOCK, ), dtype=tl.float32, nv_mma_shared_layout=False)
    ptrs = tle.gpu.local_ptr(smem, (tl.arange(0, BLOCK), ))
    assert BLOCK % SLICE_SIZE == 0, "BLOCK must be divisible by SLICE_SIZE"
    slice_indices = tl.arange(0, SLICE_SIZE)

    for chunk in range(CHUNKS):
        offsets = base + chunk * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < numel
        x_vals = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        tl.store(ptrs, x_vals, mask=mask)

        for slice_idx in range(SLICES):
            block_offset = slice_idx * SLICE_SIZE
            slice_ptr = tle.gpu.local_ptr(smem, (block_offset + slice_indices, ))
            slice_offsets = base + chunk * BLOCK + block_offset + slice_indices
            slice_mask = slice_offsets < numel
            shared_vals = tl.load(slice_ptr, mask=slice_mask, other=0.0)
            y_vals = tl.load(y_ptr + slice_offsets, mask=slice_mask, other=0.0)
            updated = shared_vals * alpha + y_vals
            tl.store(slice_ptr, updated, mask=slice_mask)

        out_vals = tl.load(ptrs, mask=mask, other=0.0)
        tl.store(out_ptr + offsets, out_vals, mask=mask)


@triton.jit
def _local_ptr_axis_gather_kernel(x_ptr, out_ptr, stride_xm, stride_xn, stride_om, stride_on, ROWS: tl.constexpr,
                                  COLS: tl.constexpr, SLICE: tl.constexpr):
    smem = tle.gpu.alloc((ROWS, COLS), dtype=tl.float32, nv_mma_shared_layout=False)
    offs_m = tl.arange(0, ROWS)[:, None]
    offs_n = tl.arange(0, COLS)[None, :]
    x_tile = x_ptr + offs_m * stride_xm + offs_n * stride_xn
    tle.gpu.copy(x_tile, smem, (ROWS, COLS))

    row_ids = tl.broadcast_to(offs_m, (ROWS, SLICE))
    col_ids = tl.broadcast_to(1 + tl.arange(0, SLICE)[None, :], (ROWS, SLICE))
    slice_ptrs = tle.gpu.local_ptr(smem, (row_ids, col_ids))
    vals = tl.load(slice_ptrs)

    out_tile = out_ptr + offs_m * stride_om + tl.arange(0, SLICE)[None, :] * stride_on
    tl.store(out_tile, vals)


@triton.jit
def _local_ptr_dynamic_scalar_load_after_vector_store_kernel(out_ptr, BLOCK: tl.constexpr):
    smem = tle.gpu.alloc((BLOCK, ), dtype=tl.int32, nv_mma_shared_layout=False)
    vec_idx = tl.arange(0, BLOCK)
    vec_ptr = tle.gpu.local_ptr(smem, (vec_idx, ))
    tl.store(vec_ptr, vec_idx + 1)
    zero = tl.program_id(0) * 0

    for i in range(BLOCK):
        scalar_idx = zero + i
        scalar_ptr = tle.gpu.local_ptr(smem, (scalar_idx, ))
        scalar_val = tl.load(scalar_ptr)
        tl.store(out_ptr + i, scalar_val)


@triton.jit
def _local_ptr_tiled_matmul_kernel(a_ptr, b_ptr, c_ptr, stride_am, stride_ak, stride_bk, stride_bn, stride_cm,
                                   stride_cn, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                                   NUM_K_TILES: tl.constexpr, SLICE_PARTS: tl.constexpr, SLICE_WIDTH: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    smem_a = tle.gpu.alloc((BLOCK_M, BLOCK_K), dtype=tl.float16, nv_mma_shared_layout=False)
    smem_b = tle.gpu.alloc((BLOCK_K, BLOCK_N), dtype=tl.float16, nv_mma_shared_layout=False)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    slice_parts = int(SLICE_PARTS)
    slice_width = int(SLICE_WIDTH)
    assert BLOCK_K % slice_parts == 0, "BLOCK_K must divide slice_parts"

    for k_tile in range(NUM_K_TILES):
        k_offsets = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
        a_tile = a_ptr + offs_m[:, None] * stride_am + k_offsets[None, :] * stride_ak
        b_tile = b_ptr + k_offsets[:, None] * stride_bk + offs_n[None, :] * stride_bn
        tle.gpu.copy(a_tile, smem_a, (BLOCK_M, BLOCK_K))
        tle.gpu.copy(b_tile, smem_b, (BLOCK_K, BLOCK_N))

        for slice_idx in range(slice_parts):
            k_start = slice_idx * slice_width
            a_rows = tl.arange(0, BLOCK_M)[:, None]
            a_cols = tl.arange(0, SLICE_WIDTH)[None, :] + k_start
            a_rows = tl.broadcast_to(a_rows, (BLOCK_M, SLICE_WIDTH))
            a_cols = tl.broadcast_to(a_cols, (BLOCK_M, SLICE_WIDTH))
            a_slice = tle.gpu.local_ptr(smem_a, (a_rows, a_cols))

            b_rows = tl.arange(0, SLICE_WIDTH)[:, None] + k_start
            b_cols = tl.arange(0, BLOCK_N)[None, :]
            b_rows = tl.broadcast_to(b_rows, (SLICE_WIDTH, BLOCK_N))
            b_cols = tl.broadcast_to(b_cols, (SLICE_WIDTH, BLOCK_N))
            b_slice = tle.gpu.local_ptr(smem_b, (b_rows, b_cols))
            a_vals = tl.load(a_slice)
            b_vals = tl.load(b_slice)
            acc += tl.dot(a_vals, b_vals, out_dtype=tl.float32)

    c_tile = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_tile, acc)


@triton.jit
def _local_ptr_full_view_dot_kernel(a_ptr, out_ptr, stride_ai, stride_aj, stride_oi, stride_oj, BLOCK: tl.constexpr):
    offs_i = tl.arange(0, BLOCK)[:, None]
    offs_j = tl.arange(0, BLOCK)[None, :]

    a_tile_ptr = a_ptr + offs_i * stride_ai + offs_j * stride_aj
    a_tile = tl.load(a_tile_ptr)

    smem = tle.gpu.alloc((BLOCK, BLOCK), dtype=tl.float16, nv_mma_shared_layout=False)
    smem_ptr = tle.gpu.local_ptr(smem)
    tl.store(smem_ptr, a_tile)

    staged = tl.load(smem_ptr)
    acc = tl.dot(staged, tl.trans(staged), out_dtype=tl.float32)

    out_ptrs = out_ptr + offs_i * stride_oi + offs_j * stride_oj
    tl.store(out_ptrs, acc.to(tl.float16))


@triton.jit
def _local_ptr_atomic_add_kernel(out_ptr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    init = tl.full((BLOCK, ), 0, tl.int32)
    smem = tle.gpu.alloc((BLOCK, ), dtype=tl.int32, init_value=init, nv_mma_shared_layout=False)
    ptrs = tle.gpu.local_ptr(smem, (offsets, ))
    increments = offsets.to(tl.int32) + 1
    old = tl.atomic_add(ptrs, increments, sem="relaxed", scope="cta")
    after = tl.load(ptrs)
    tl.store(out_ptr + offsets, old)
    tl.store(out_ptr + BLOCK + offsets, after)


@triton.jit
def _local_ptr_atomic_cas_kernel(out_ptr):
    init = tl.full((1, ), 3, tl.int32)
    smem = tle.gpu.alloc((1, ), dtype=tl.int32, init_value=init, nv_mma_shared_layout=False)
    ptr = tle.gpu.local_ptr(smem, (0, ))
    old = tl.atomic_cas(ptr, 3, 9, sem="relaxed", scope="cta")
    after = tl.load(ptr)
    tl.store(out_ptr, old)
    tl.store(out_ptr + 1, after)


@triton.jit
def _local_ptr_atomic_cas_update_kernel(out_ptr):
    init = tl.full((1, ), 3, tl.int32)
    smem = tle.gpu.alloc((1, ), dtype=tl.int32, init_value=init, nv_mma_shared_layout=False)
    ptr = tle.gpu.local_ptr(smem, (0, ))
    tl.atomic_cas(ptr, 3, 9, sem="relaxed", scope="cta")
    after = tl.load(ptr)
    tl.store(out_ptr, after)


@triton.jit
def _local_ptr_non_integer_index_kernel(out_ptr):
    smem = tle.gpu.alloc((16, ), dtype=tl.float32, nv_mma_shared_layout=False)
    idx = tl.arange(0, 16).to(tl.float32)
    ptrs = tle.gpu.local_ptr(smem, (idx, ))
    values = tl.load(ptrs)
    tl.store(out_ptr + tl.arange(0, 16), values)


@triton.jit
def _local_ptr_mixed_scalar_tensor_index_kernel(out_ptr):
    smem = tle.gpu.alloc((4, 4), dtype=tl.float32, nv_mma_shared_layout=False)
    cols = tl.arange(0, 4)
    ptrs = tle.gpu.local_ptr(smem, (0, cols))
    values = tl.load(ptrs)
    tl.store(out_ptr + cols, values)


@triton.jit
def _local_ptr_wrong_rank_index_kernel(out_ptr):
    smem = tle.gpu.alloc((4, 4), dtype=tl.float32, nv_mma_shared_layout=False)
    rows = tl.arange(0, 4)
    ptrs = tle.gpu.local_ptr(smem, (rows, ))
    values = tl.load(ptrs)
    tl.store(out_ptr + rows, values)


@triton.jit
def _local_ptr_tmem_kernel(out_ptr):
    smem = tle.gpu.alloc((16, 16), dtype=tl.float32, scope=tle.gpu.tmem)
    idx = tl.arange(0, 16)
    ptrs = tle.gpu.local_ptr(smem, (idx, idx))
    values = tl.load(ptrs)
    tl.store(out_ptr + idx, values)


def test_tle_local_ptr_subview_lowers_through_mthreads_llvm():
    compiled = compile_musa(
        _local_ptr_subview_kernel,
        signature={"out_ptr": "*fp32", "BLOCK": "constexpr"},
        constexprs={"BLOCK": 16},
    )

    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "musa_tle.local_pointers" in ttgir, ttgir
    assert "tensor<16x!tt.ptr<f32, 3>" in ttgir, ttgir
    assert "musa_tle.local_pointers" not in llir, llir


def test_tle_local_ptr_scalar_lowers_through_mthreads_llvm():
    compiled = compile_musa(_local_ptr_scalar_kernel, signature={"out_ptr": "*fp32"})

    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "musa_tle.local_pointers" in ttgir, ttgir
    assert "-> !tt.ptr<f32, 3>" in ttgir, ttgir
    assert "musa_tle.local_pointers" not in llir, llir


def test_tle_local_ptr_full_view_store_load_rewrites_to_memdesc_ops():
    compiled = compile_musa(_local_ptr_full_view_kernel, signature={"out_ptr": "*fp32"})

    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "ttg.local_store" in ttgir, ttgir
    assert "ttg.local_load" in ttgir, ttgir
    assert "musa_tle.local_pointers" not in llir, llir


def test_tle_local_ptr_full_view_tail_mask_lowers_through_mthreads_llvm():
    compiled = compile_musa(
        _local_ptr_full_view_tail_mask_kernel,
        signature={"out_ptr": "*i32", "numel": "i32", "BLOCK": "constexpr"},
        constexprs={"BLOCK": 128},
    )

    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "ttg.local_store" in ttgir, ttgir
    assert "musa_tle.local_pointers" not in llir, llir


def test_tle_local_ptr_full_view_and_indices_load_rewrite_to_local_load():
    none_compiled = compile_musa(
        _local_ptr_local_load_none_kernel,
        signature={"out_ptr": "*i32", "BLOCK": "constexpr"},
        constexprs={"BLOCK": 64},
    )
    indices_compiled = compile_musa(
        _local_ptr_local_load_full_indices_kernel,
        signature={"out_ptr": "*i32", "BLOCK": "constexpr"},
        constexprs={"BLOCK": 64},
    )

    none_ttgir = none_compiled.asm["ttgir"]
    indices_ttgir = indices_compiled.asm["ttgir"]
    assert "ttg.local_load" in none_ttgir, none_ttgir
    assert "ttg.local_load" in indices_ttgir, indices_ttgir
    assert "musa_tle.local_pointers" not in none_compiled.asm["llir"], none_compiled.asm["llir"]
    assert "musa_tle.local_pointers" not in indices_compiled.asm["llir"], indices_compiled.asm["llir"]


def test_tle_local_ptr_2d_copy_and_axis_gather_lower_through_mthreads_llvm():
    copy_compiled = compile_musa(
        _local_ptr_full_view_2d_copy_kernel,
        signature={
            "x_ptr": "*fp32",
            "out_ptr": "*fp32",
            "stride_xm": "i32",
            "stride_xn": "i32",
            "stride_om": "i32",
            "stride_on": "i32",
            "ROWS": "constexpr",
            "COLS": "constexpr",
        },
        constexprs={"ROWS": 16, "COLS": 32},
    )
    gather_compiled = compile_musa(
        _local_ptr_axis_gather_kernel,
        signature={
            "x_ptr": "*fp32",
            "out_ptr": "*fp32",
            "stride_xm": "i32",
            "stride_xn": "i32",
            "stride_om": "i32",
            "stride_on": "i32",
            "ROWS": "constexpr",
            "COLS": "constexpr",
            "SLICE": "constexpr",
        },
        constexprs={"ROWS": 8, "COLS": 8, "SLICE": 4},
    )

    copy_ttgir = copy_compiled.asm["ttgir"]
    gather_ttgir = gather_compiled.asm["ttgir"]
    assert "ttg.async_copy_global_to_local" in copy_ttgir, copy_ttgir
    assert "ttg.local_load" in copy_ttgir, copy_ttgir
    assert "ttg.async_copy_global_to_local" in gather_ttgir, gather_ttgir
    assert "musa_tle.local_pointers" not in copy_compiled.asm["llir"], copy_compiled.asm["llir"]
    assert "musa_tle.local_pointers" not in gather_compiled.asm["llir"], gather_compiled.asm["llir"]


def test_tle_local_ptr_conditional_mask_store_compiles():
    compiled = compile_musa(
        _local_ptr_conditional_mask_store_kernel,
        signature={"out_ptr": "*i32", "numel": "i32", "BLOCK": "constexpr"},
        constexprs={"BLOCK": 512},
    )

    assert compiled.asm["llir"], compiled.asm
    assert "musa_tle.local_pointers" not in compiled.asm["llir"], compiled.asm["llir"]


def test_tle_local_ptr_dynamic_scalar_index_inserts_barrier():
    compiled = compile_musa(
        _local_ptr_dynamic_scalar_load_after_vector_store_kernel,
        signature={"out_ptr": "*i32", "BLOCK": "constexpr"},
        constexprs={"BLOCK": 64},
    )

    ttgir = compiled.asm["ttgir"]
    assert "ttg.barrier local" in ttgir, ttgir
    assert '"tt.reduce"' not in ttgir, ttgir
    assert "musa_tle.local_pointers" not in compiled.asm["llir"], compiled.asm["llir"]


def test_tle_local_ptr_tiled_matmul_matches_torch():
    block_m = 32
    block_n = 32
    block_k = 32
    num_k_tiles = 2
    m = block_m
    n = block_n
    k = block_k * num_k_tiles

    a = torch.randn((m, k), device="musa", dtype=torch.float16)
    b = torch.randn((k, n), device="musa", dtype=torch.float16)
    c = torch.empty((m, n), device="musa", dtype=torch.float32)

    slice_parts = 2
    slice_width = block_k // slice_parts
    grid = (m // block_m, n // block_n)
    _local_ptr_tiled_matmul_kernel[grid](
        a,
        b,
        c,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        NUM_K_TILES=num_k_tiles,
        SLICE_PARTS=slice_parts,
        SLICE_WIDTH=slice_width,
        num_warps=4,
    )

    expected = a.float() @ b.float()
    torch.testing.assert_close(c.cpu(), expected.cpu(), rtol=5e-3, atol=5e-3)


def test_tle_local_ptr_full_view_dot_avoids_pointer_convert_layout():
    block = 32
    a = torch.randn((block, block), device="musa", dtype=torch.float16)
    out = torch.empty_like(a)

    compiled = compile_musa(
        _local_ptr_full_view_dot_kernel,
        signature={
            "a_ptr": "*fp16",
            "out_ptr": "*fp16",
            "stride_ai": "i32",
            "stride_aj": "i32",
            "stride_oi": "i32",
            "stride_oj": "i32",
            "BLOCK": "constexpr",
        },
        constexprs={"BLOCK": block},
    )
    ttgir = compiled.asm["ttgir"]
    assert "ttg.local_load" in ttgir, ttgir
    assert re.search(r"ttg\.convert_layout .*-> tensor<.*!tt\.ptr", ttgir) is None

    _local_ptr_full_view_dot_kernel[(1, )](
        a,
        out,
        a.stride(0),
        a.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK=block,
        num_warps=4,
        num_stages=2,
    )
    expected = (a.float() @ a.float().T).to(torch.float16)
    torch.testing.assert_close(out.cpu(), expected.cpu(), rtol=2e-1, atol=2e-1)


def test_tle_local_ptr_atomic_ops_accept_addrspace3_ttir():
    add_ttir = compile_to_ttir(
        _local_ptr_atomic_add_kernel,
        signature={"out_ptr": "*i32", "BLOCK": "constexpr"},
        constexprs={"BLOCK": 16},
    )
    cas_ttir = compile_to_ttir(_local_ptr_atomic_cas_kernel, signature={"out_ptr": "*i32"})

    assert "tt.atomic_rmw add, relaxed, cta" in add_ttir, add_ttir
    assert ("(tensor<16x!tt.ptr<i32, 3>>, tensor<16xi32>, tensor<16xi1>) -> tensor<16xi32>" in add_ttir), add_ttir
    assert "tt.atomic_cas relaxed, cta" in cas_ttir, cas_ttir
    assert "(!tt.ptr<i32, 3>, i32, i32) -> i32" in cas_ttir, cas_ttir


def test_tle_local_ptr_atomic_add_lowers_through_mthreads_llvm():
    compiled = compile_musa(
        _local_ptr_atomic_add_kernel,
        signature={"out_ptr": "*i32", "BLOCK": "constexpr"},
        constexprs={"BLOCK": 16},
    )

    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "tt.atomic_rmw" in ttgir, ttgir
    assert "tensor<16x!tt.ptr<i32, 3>" in ttgir, ttgir
    assert "musa_tle.local_pointers" not in llir, llir


def test_tle_local_ptr_atomic_cas_lowers_through_mthreads_llvm():
    compiled = compile_musa(_local_ptr_atomic_cas_kernel, signature={"out_ptr": "*i32"})

    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "tt.atomic_cas" in ttgir, ttgir
    assert "-> !tt.ptr<i32, 3>" in ttgir, ttgir
    assert "musa_tle.local_pointers" not in llir, llir


def test_tle_local_ptr_rejects_non_integer_indices():
    with pytest.raises(CompilationError, match="local_ptr indices must use integer dtypes"):
        compile_musa(_local_ptr_non_integer_index_kernel, signature={"out_ptr": "*fp32"})


def test_tle_local_ptr_rejects_mixed_scalar_tensor_indices():
    with pytest.raises(CompilationError, match="local_ptr indices must be either all scalar or all tensors"):
        compile_musa(_local_ptr_mixed_scalar_tensor_index_kernel, signature={"out_ptr": "*fp32"})


def test_tle_local_ptr_rejects_wrong_index_rank():
    with pytest.raises(CompilationError, match="local_ptr indices must provide 2 tensors, got 1"):
        compile_musa(_local_ptr_wrong_rank_index_kernel, signature={"out_ptr": "*fp32"})


def test_tle_local_ptr_unsupported_storage_keeps_mthreads_error():
    with pytest.raises(CompilationError, match="mthreads TLE alloc does not support tmem storage"):
        compile_musa(_local_ptr_tmem_kernel, signature={"out_ptr": "*fp32"})


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
def test_tle_local_ptr_subview_runtime_loads_shared_values():
    block = 16
    out = torch.empty((block, ), device="musa", dtype=torch.float32)

    _local_ptr_subview_kernel[(1, )](out, BLOCK=block, num_warps=1)

    ref = torch.arange(0, block * 2, 2, dtype=torch.float32) + 1.0
    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
def test_tle_local_ptr_scalar_runtime_store_load():
    out = torch.empty((1, ), device="musa", dtype=torch.float32)

    _local_ptr_scalar_kernel[(1, )](out, num_warps=1)

    torch.testing.assert_close(out.cpu(), torch.tensor([42.0], dtype=torch.float32), rtol=0, atol=0)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
def test_tle_local_ptr_full_view_atomic_runtime_round_trip():
    rows, cols = 64, 32
    x = ((torch.arange(rows * cols, dtype=torch.int32) % 37) - 18).reshape(rows, cols)
    out = torch.empty((3, rows), device="musa", dtype=torch.int32)

    _local_ptr_full_view_atomic_kernel[(1, )](x.to("musa"), out, ROWS=rows, COLS=cols, num_warps=4)

    row_ids = torch.arange(rows, dtype=torch.int32)
    initial = row_ids * 3 - 97
    increments = x.sum(dim=1, dtype=torch.int32)
    active = increments > 0
    updated = initial + torch.where(active, increments, 0)
    old = torch.where(active, initial, -100000)
    expected = torch.stack((initial * 2 + row_ids, old, updated * 3 - row_ids))
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
@pytest.mark.parametrize("full_indices", [False, True])
def test_tle_local_ptr_full_view_runtime_round_trip(full_indices):
    rows, cols = 64, 32
    # Exactly representable, nonuniform values expose lane/row layout mistakes.
    x = ((torch.arange(rows * cols, dtype=torch.float32) % 37) - 18).reshape(rows, cols)
    out = torch.empty((rows, ), device="musa", dtype=torch.float32)

    _local_ptr_reduction_round_trip_kernel[(1, )](x.to("musa"), out, ROWS=rows, COLS=cols, FULL_INDICES=full_indices,
                                                  num_warps=4)

    ref = x.sum(dim=1) * 2.0 + torch.arange(rows, dtype=torch.float32)
    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
def test_tle_local_ptr_axpy_runtime_matches_torch():
    torch.manual_seed(0)
    block = 64
    numel = block * 4
    alpha = 1.5
    x = torch.randn((numel, ), device="musa", dtype=torch.float32)
    y = torch.randn_like(x)
    out = torch.empty_like(x)

    grid = (triton.cdiv(numel, block), )
    _local_ptr_axpy_kernel[grid](x, y, out, numel, alpha, BLOCK=block, num_warps=1)

    expected = (alpha * x + y).cpu()
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
def test_tle_local_ptr_constant_store_runtime_populates_value():
    block = 64
    numel = block * 4
    value = 2.25
    out = torch.empty((numel, ), device="musa", dtype=torch.float32)

    grid = (triton.cdiv(numel, block), )
    _local_ptr_constant_store_kernel[grid](out, numel, value, BLOCK=block, num_warps=1)

    expected = torch.full((numel, ), value, dtype=torch.float32)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=1e-7)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
def test_tle_local_ptr_full_view_tail_mask_runtime_preserves_tail():
    block = 128
    numel = block - 9
    out = torch.full((block, ), -1, device="musa", dtype=torch.int32)

    _local_ptr_full_view_tail_mask_kernel[(1, )](out, numel, BLOCK=block, num_warps=4)

    expected = torch.arange(0, block, dtype=torch.int32)
    expected[numel:] = -1
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
def test_tle_local_ptr_full_view_2d_copy_runtime_matches_input():
    rows = 16
    cols = 32
    x = torch.randn((rows, cols), device="musa", dtype=torch.float32)
    out = torch.empty_like(x)

    _local_ptr_full_view_2d_copy_kernel[(1, )](
        x,
        out,
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
        ROWS=rows,
        COLS=cols,
        num_warps=4,
    )

    torch.testing.assert_close(out.cpu(), x.cpu(), rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
def test_tle_local_ptr_full_view_load_runtime_uses_local_load():
    block = 64
    out = torch.empty((block, ), device="musa", dtype=torch.int32)

    _local_ptr_local_load_none_kernel[(1, )](out, BLOCK=block, num_warps=4)

    expected = torch.arange(0, block, dtype=torch.int32) + 3
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
def test_tle_local_ptr_full_indices_load_runtime_uses_local_load():
    block = 64
    out = torch.empty((block, ), device="musa", dtype=torch.int32)

    _local_ptr_local_load_full_indices_kernel[(1, )](out, BLOCK=block, num_warps=4)

    expected = torch.arange(0, block, dtype=torch.int32) + 5
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
def test_tle_local_ptr_conditional_mask_store_runtime_preserves_tail():
    block = 512
    numel = block - 7
    out = torch.full((block, ), -1, device="musa", dtype=torch.int32)

    _local_ptr_conditional_mask_store_kernel[(1, )](out, numel, BLOCK=block, num_warps=8)

    expected = torch.arange(0, block, dtype=torch.int32)
    expected[numel:] = -1
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
def test_tle_local_ptr_looped_elementwise_runtime_matches_torch():
    torch.manual_seed(0)
    block = 64
    chunks = 4
    numel = block * chunks * 3
    alpha = 0.75
    slices = 4
    slice_size = block // slices
    x = torch.randn((numel, ), device="musa", dtype=torch.float32)
    y = torch.randn_like(x)
    out = torch.empty_like(x)

    grid = (triton.cdiv(numel, block * chunks), )
    _local_ptr_looped_elementwise_kernel[grid](
        x,
        y,
        out,
        numel,
        alpha,
        BLOCK=block,
        CHUNKS=chunks,
        SLICES=slices,
        SLICE_SIZE=slice_size,
        num_warps=1,
    )

    expected = (alpha * x + y).cpu()
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
def test_tle_local_ptr_axis_gather_runtime_matches_slice():
    rows = 8
    cols = 8
    slice_width = 4
    x = torch.arange(0, rows * cols, device="musa", dtype=torch.float32).reshape(rows, cols)
    out = torch.empty((rows, slice_width), device="musa", dtype=torch.float32)

    _local_ptr_axis_gather_kernel[(1, )](
        x,
        out,
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
        ROWS=rows,
        COLS=cols,
        SLICE=slice_width,
        num_warps=4,
    )

    torch.testing.assert_close(out.cpu(), x[:, 1:1 + slice_width].cpu(), rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
def test_tle_local_ptr_dynamic_scalar_index_runtime_matches_vector_store():
    block = 64
    out = torch.empty((block, ), device="musa", dtype=torch.int32)

    _local_ptr_dynamic_scalar_load_after_vector_store_kernel[(1, )](out, BLOCK=block, num_warps=4)

    expected = torch.arange(1, block + 1, dtype=torch.int32)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
def test_tle_local_ptr_atomic_add_runtime_round_trip():
    block = 16
    out = torch.empty((block * 2, ), device="musa", dtype=torch.int32)

    _local_ptr_atomic_add_kernel[(1, )](out, BLOCK=block, num_warps=1)

    ref_old = torch.zeros((block, ), dtype=torch.int32)
    ref_after = torch.arange(1, block + 1, dtype=torch.int32)
    torch.testing.assert_close(out[:block].cpu(), ref_old, rtol=0, atol=0)
    torch.testing.assert_close(out[block:].cpu(), ref_after, rtol=0, atol=0)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
def test_tle_local_ptr_atomic_cas_runtime_round_trip():
    out = torch.empty((1, ), device="musa", dtype=torch.int32)

    _local_ptr_atomic_cas_update_kernel[(1, )](out, num_warps=1)

    torch.testing.assert_close(out.cpu(), torch.tensor([9], dtype=torch.int32), rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Shared-memory alias / lifetime regression tests
#
# These tests verify that a tle.gpu.alloc buffer accessed through
# tle.gpu.local_ptr + pointer arithmetic is NOT overwritten by scratch
# shared-memory allocations (e.g. layout conversions from tl.trans or
# tl.device_print) that occur between two loads from the same buffer.
#
# The scratch-triggering operation is placed *between* the two loads so
# that the shared-memory allocator must keep the histogram buffer live
# across the scratch allocation.  Without proper alias propagation the
# allocator reuses the histogram's smem region for the scratch buffer,
# corrupting the second load.
# ---------------------------------------------------------------------------


@triton.jit
def _local_ptr_smem_alias_trans_zero_init_kernel(
    logits_ptr,
    out_c1_ptr,
    out_c2_ptr,
    out_trans_ptr,
    stride0,
    BLOCK_SIZE: tl.constexpr,
    NUM_BINS: tl.constexpr,
    VEC: tl.constexpr,
):
    row_id = tl.program_id(0)
    logits_ptr += row_id * stride0

    s_histogram = tle.gpu.alloc(
        (NUM_BINS, ),
        dtype=tl.int32,
        nv_mma_shared_layout=False,
    )
    s_histogram_ptr = tle.gpu.local_ptr(s_histogram, (0, ))

    tl.debug_barrier()
    tl.store(s_histogram_ptr + tl.arange(0, NUM_BINS), 0)
    tl.debug_barrier()

    lane = tl.arange(0, BLOCK_SIZE)
    vec = tl.arange(0, VEC)
    base = BLOCK_SIZE * VEC + lane * VEC
    offs = base[:, None] + vec[None, :]
    x_vec = tl.load(logits_ptr + offs)

    tl.debug_barrier()
    my_counts1 = tl.load(s_histogram_ptr + tl.arange(0, NUM_BINS))
    tl.debug_barrier()

    # tl.trans + store placed BETWEEN the two histogram loads.
    # The store forces the convert_layout (scratch shared memory) to
    # execute here, while s_histogram is still live.  Without proper
    # alias propagation the scratch overlaps the histogram region and
    # corrupts the second load below.
    transposed = tl.trans(x_vec)
    trans_offs = vec[:, None] * BLOCK_SIZE + lane[None, :]
    tl.store(out_trans_ptr + trans_offs, transposed)
    tl.debug_barrier()

    my_counts2 = tl.load(s_histogram_ptr + tl.arange(0, NUM_BINS))
    tl.debug_barrier()

    tl.store(out_c1_ptr + tl.arange(0, NUM_BINS), my_counts1)
    tl.store(out_c2_ptr + tl.arange(0, NUM_BINS), my_counts2)


@triton.jit
def _local_ptr_smem_alias_trans_pattern_init_kernel(
    logits_ptr,
    out_c1_ptr,
    out_c2_ptr,
    out_trans_ptr,
    stride0,
    BLOCK_SIZE: tl.constexpr,
    NUM_BINS: tl.constexpr,
    VEC: tl.constexpr,
):
    row_id = tl.program_id(0)
    logits_ptr += row_id * stride0

    s_histogram = tle.gpu.alloc(
        (NUM_BINS, ),
        dtype=tl.int32,
        nv_mma_shared_layout=False,
    )
    s_histogram_ptr = tle.gpu.local_ptr(s_histogram, (0, ))

    pattern = tl.arange(0, NUM_BINS).to(tl.int32) * 7 + 3

    tl.debug_barrier()
    tl.store(s_histogram_ptr + tl.arange(0, NUM_BINS), pattern)
    tl.debug_barrier()

    lane = tl.arange(0, BLOCK_SIZE)
    vec = tl.arange(0, VEC)
    base = BLOCK_SIZE * VEC + lane * VEC
    offs = base[:, None] + vec[None, :]
    x_vec = tl.load(logits_ptr + offs)

    tl.debug_barrier()
    my_counts1 = tl.load(s_histogram_ptr + tl.arange(0, NUM_BINS))
    tl.debug_barrier()

    transposed = tl.trans(x_vec)
    trans_offs = vec[:, None] * BLOCK_SIZE + lane[None, :]
    tl.store(out_trans_ptr + trans_offs, transposed)
    tl.debug_barrier()

    my_counts2 = tl.load(s_histogram_ptr + tl.arange(0, NUM_BINS))
    tl.debug_barrier()

    tl.store(out_c1_ptr + tl.arange(0, NUM_BINS), my_counts1)
    tl.store(out_c2_ptr + tl.arange(0, NUM_BINS), my_counts2)


@triton.jit
def _local_ptr_smem_alias_trans_between_loads_control_kernel(
    logits_ptr,
    out_c1_ptr,
    out_c2_ptr,
    out_trans_ptr,
    stride0,
    BLOCK_SIZE: tl.constexpr,
    NUM_BINS: tl.constexpr,
    VEC: tl.constexpr,
):
    """Control: same trans+store between loads but histogram accessed via
    global-memory pointer (no tle.gpu.alloc), so alias propagation is not
    needed and the test should always pass."""
    row_id = tl.program_id(0)
    logits_ptr += row_id * stride0

    lane = tl.arange(0, BLOCK_SIZE)
    vec = tl.arange(0, VEC)
    base = BLOCK_SIZE * VEC + lane * VEC
    offs = base[:, None] + vec[None, :]
    x_vec = tl.load(logits_ptr + offs)

    hist_offs = tl.arange(0, NUM_BINS)
    my_counts1 = tl.load(out_c1_ptr + hist_offs)
    tl.debug_barrier()

    transposed = tl.trans(x_vec)
    trans_offs = vec[:, None] * BLOCK_SIZE + lane[None, :]
    tl.store(out_trans_ptr + trans_offs, transposed)
    tl.debug_barrier()

    my_counts2 = tl.load(out_c1_ptr + hist_offs)
    tl.debug_barrier()

    tl.store(out_c2_ptr + hist_offs, my_counts2)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
def test_tle_local_ptr_smem_alias_not_overwritten_by_trans_zero_init():
    """Regression: a tle.gpu.alloc buffer initialised to zero must stay
    zero when a tl.trans convert_layout (scratch shared memory) occurs
    between two loads from the same buffer."""
    torch.manual_seed(789)
    num_bins = 2048
    block_size = 512
    vec = 4
    vocab_size = 129280

    logits = torch.randn(1, vocab_size, device="musa", dtype=torch.float32)
    c1 = torch.full((num_bins, ), -1, device="musa", dtype=torch.int32)
    c2 = torch.full((num_bins, ), -1, device="musa", dtype=torch.int32)
    out_trans = torch.empty((1, vocab_size), device="musa", dtype=torch.float32)

    _local_ptr_smem_alias_trans_zero_init_kernel[(1, )](
        logits,
        c1,
        c2,
        out_trans,
        logits.stride(0),
        BLOCK_SIZE=block_size,
        NUM_BINS=num_bins,
        VEC=vec,
        num_warps=16,
    )

    expected = torch.zeros(num_bins, dtype=torch.int32)
    torch.testing.assert_close(c1.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(c2.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
def test_tle_local_ptr_smem_alias_not_overwritten_by_trans_pattern_init():
    torch.manual_seed(789)
    num_bins = 2048
    block_size = 512
    vec = 4
    vocab_size = 129280

    logits = torch.randn(1, vocab_size, device="musa", dtype=torch.float32)
    c1 = torch.full((num_bins, ), -1, device="musa", dtype=torch.int32)
    c2 = torch.full((num_bins, ), -1, device="musa", dtype=torch.int32)
    out_trans = torch.empty((1, vocab_size), device="musa", dtype=torch.float32)

    _local_ptr_smem_alias_trans_pattern_init_kernel[(1, )](
        logits,
        c1,
        c2,
        out_trans,
        logits.stride(0),
        BLOCK_SIZE=block_size,
        NUM_BINS=num_bins,
        VEC=vec,
        num_warps=16,
    )

    expected = torch.arange(num_bins, dtype=torch.int32) * 7 + 3
    torch.testing.assert_close(c1.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(c2.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device is not available")
def test_tle_local_ptr_smem_alias_trans_between_loads_control():
    torch.manual_seed(789)
    num_bins = 2048
    block_size = 512
    vec = 4
    vocab_size = 129280

    logits = torch.randn(1, vocab_size, device="musa", dtype=torch.float32)
    c1 = torch.zeros(num_bins, device="musa", dtype=torch.int32)
    c2 = torch.full((num_bins, ), -1, device="musa", dtype=torch.int32)
    out_trans = torch.empty((1, vocab_size), device="musa", dtype=torch.float32)

    _local_ptr_smem_alias_trans_between_loads_control_kernel[(1, )](
        logits,
        c1,
        c2,
        out_trans,
        logits.stride(0),
        BLOCK_SIZE=block_size,
        NUM_BINS=num_bins,
        VEC=vec,
        num_warps=16,
    )

    expected = torch.zeros(num_bins, dtype=torch.int32)
    torch.testing.assert_close(c2.cpu(), expected, rtol=0, atol=0)


# Indexed local_ptr accesses must match PH1 bulk shared-memory addressing.


@triton.jit
def _local_ptr_ph1_layout_kernel(x, out, COLS: tl.constexpr, WRITE: tl.constexpr):
    layout: tl.constexpr = tle.gpu.swizzled_shared_layout(16, 1, 8, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0])
    shared = tle.gpu.alloc((64, COLS), tl.bfloat16, layout=layout)
    sync = tle.gpu.alloc_barrier(arrive_count=8)
    rows = tl.broadcast_to(tl.arange(0, 64)[:, None], (64, COLS))
    cols = tl.broadcast_to(tl.arange(0, COLS)[None, :], (64, COLS))
    value = tl.load(x + rows * COLS + cols)
    if WRITE:
        # A bijection prevents write races while forcing indexed addressing.
        tl.store(tle.gpu.local_ptr(shared, (rows, cols ^ 16)), value)
    else:
        tl.store(tle.gpu.local_ptr(shared), value)
    tle.gpu.barrier_arrive(sync, phaseIdx=0)
    tle.gpu.barrier_wait(sync, phaseIdx=0)
    if WRITE:
        result = tl.load(tle.gpu.local_ptr(shared))
    else:
        # Non-bijective indices must not be rewritten to a full local_load.
        result = tl.load(tle.gpu.local_ptr(shared, (rows, cols // 2)))
    tl.store(out + rows * COLS + cols, result)


@pytest.mark.skipif(not torch.musa.is_available(), reason='MUSA device required')
@pytest.mark.parametrize('cols', [128, 256])
@pytest.mark.parametrize('write', [False, True])
def test_local_ptr_ph1_layout_runtime(cols, write):
    torch.manual_seed(731)
    x_cpu = torch.randn(64, cols).to(torch.bfloat16)
    x = x_cpu.to('musa')
    out = torch.empty_like(x)
    index = torch.arange(cols) ^ 16 if write else torch.arange(cols) // 2
    expected = x_cpu[:, index]
    for _ in range(3):
        out.fill_(float('nan'))
        _local_ptr_ph1_layout_kernel[(1, )](x, out, cols, write, num_warps=8)
        torch.musa.synchronize()
        torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


def _aligned_ptr_attrs(signature, alignment=16):
    return {(index, ): [["tt.divisibility", alignment]]
            for index, ty in enumerate(signature.values())
            if isinstance(ty, str) and ty.startswith("*")}


@triton.jit
def _local_ptr_masked_copy_other_kernel(
    x_ptr,
    out_ptr,
    valid_rows,
    dyn_other,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    MODE: tl.constexpr = "const",
    OTHER: tl.constexpr = 0.0,
    DTYPE: tl.constexpr = tl.float32,
):
    smem = tle.gpu.alloc((ROWS, COLS), dtype=DTYPE, nv_mma_shared_layout=False)
    rows = tl.arange(0, ROWS)[:, None]
    cols = tl.arange(0, COLS)[None, :]
    offsets = rows * COLS + cols
    if MODE == "neg_zero_bits":
        fill = tl.full((), 0x80000000, tl.uint32).to(tl.float32, bitcast=True).to(DTYPE)
    elif MODE == "dyn_scalar":
        fill = dyn_other
    elif MODE == "dyn_tensor":
        fill = -(rows * COLS + cols + 1).to(DTYPE)
    else:
        fill = OTHER
    loaded = tl.load(x_ptr + offsets, mask=rows < valid_rows, other=fill)
    tl.store(tle.gpu.local_ptr(smem), loaded)
    vals = tl.load(tle.gpu.local_ptr(smem))
    tl.store(out_ptr + offsets, vals)


@pytest.mark.parametrize(
    ("ptr_sig", "tl_dtype", "cols", "mode", "other", "expect_async"),
    [
        ("*fp32", tl.float32, 32, "const", 0.0, True),
        ("*fp32", tl.float32, 32, "const", -9.0, False),
        ("*fp32", tl.float32, 32, "const", float("-inf"), False),
        ("*fp32", tl.float32, 32, "neg_zero_bits", 0.0, False),
        ("*fp32", tl.float32, 32, "dyn_scalar", 0.0, False),
        ("*fp32", tl.float32, 32, "dyn_tensor", 0.0, False),
        ("*fp16", tl.float16, 64, "const", 0.0, True),
        ("*fp16", tl.float16, 64, "const", float("-inf"), False),
        ("*bf16", tl.bfloat16, 64, "const", 0.0, True),
        ("*bf16", tl.bfloat16, 64, "const", float("-inf"), False),
        ("*i32", tl.int32, 32, "const", 0, True),
        ("*i32", tl.int32, 32, "const", -7, False),
    ],
)
def test_tle_local_ptr_masked_nonzero_other_skips_async_copy(ptr_sig, tl_dtype, cols, mode, other, expect_async):
    scalar_sig = "i32" if ptr_sig == "*i32" else "fp32"
    sig = {
        "x_ptr": ptr_sig,
        "out_ptr": ptr_sig,
        "valid_rows": "i32",
        "dyn_other": scalar_sig,
        "ROWS": "constexpr",
        "COLS": "constexpr",
        "MODE": "constexpr",
        "OTHER": "constexpr",
        "DTYPE": "constexpr",
    }
    compiled = compile_musa(
        _local_ptr_masked_copy_other_kernel,
        signature=sig,
        constexprs={"ROWS": 16, "COLS": cols, "MODE": mode, "OTHER": other, "DTYPE": tl_dtype},
        attrs=_aligned_ptr_attrs(sig),
    )
    ttgir = compiled.asm["ttgir"]
    assert ("ttg.async_copy_global_to_local" in ttgir) is expect_async, ttgir
    if not expect_async:
        assert "ttg.local_store" in ttgir, ttgir


@pytest.mark.parametrize(
    ("other_const", "expect_async"),
    [
        ("0.000000e+00", True),
        ("-0.000000e+00", False),
        ("-9.000000e+00", False),
    ],
)
def test_tle_commonir_copy_local_store_masked_other_pass(tmp_path, other_const, expect_async):
    _, backend = mthreads_backend()
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    fixture = tmp_path / "commonir_copy_masked_other.ttgir"
    fixture.write_text(
        f"""
#blocked = #ttg.blocked<{{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}}>
#shared = #ttg.swizzled_shared<{{vec = 2, perPhase = 1, maxPhase = 1, order = [0]}}>
#smem = #ttg.shared_memory
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "musa:31", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func @commonir_copy_masked_other(%base: !tt.ptr<f32> {{tt.divisibility = 16 : i32}}, %limit: i32) {{
    %smem = ttg.local_alloc : () -> !ttg.memdesc<64xf32, #shared, #smem, mutable>
    %offs = tt.make_range {{end = 64 : i32, start = 0 : i32}} : tensor<64xi32, #blocked>
    %base_vec = tt.splat %base : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #blocked>
    %ptrs = tt.addptr %base_vec, %offs : tensor<64x!tt.ptr<f32>, #blocked>, tensor<64xi32, #blocked>
    %c8 = arith.constant 8 : i32
    %aligned = arith.muli %limit, %c8 : i32
    %lim_vec = tt.splat %aligned : i32 -> tensor<64xi32, #blocked>
    %mask = arith.cmpi slt, %offs, %lim_vec : tensor<64xi32, #blocked>
    %other = arith.constant dense<{other_const}> : tensor<64xf32, #blocked>
    %val = tt.load %ptrs, %mask, %other : tensor<64x!tt.ptr<f32>, #blocked>
    ttg.local_store %val, %smem {{musa_tle.commonir_copy}} : tensor<64xf32, #blocked> -> !ttg.memdesc<64xf32, #shared, #smem, mutable>
    tt.return
  }}
}}
""",
        encoding="utf-8",
    )
    module = ir.parse_mlir_module(str(fixture), context)
    pm = ir.pass_manager(context)
    libtriton.mthreads.passes.ttgpuir.add_tle_optimize_local_pointer_async_stores(pm)
    pm.run(module, "test_commonir_copy_masked_other")
    rewritten = module.str_nodebug()
    assert "musa_tle.commonir_copy" not in rewritten, rewritten
    assert ("ttg.async_copy_global_to_local" in rewritten) is expect_async, rewritten
    assert ("ttg.local_store" in rewritten) is (not expect_async), rewritten


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
@pytest.mark.parametrize(
    ("torch_dtype", "tl_dtype", "cols", "mode", "other"),
    [
        (torch.float32, tl.float32, 32, "const", 0.0),
        (torch.float32, tl.float32, 32, "const", -9.0),
        (torch.float32, tl.float32, 32, "const", float("-inf")),
        (torch.float32, tl.float32, 32, "neg_zero_bits", -0.0),
        (torch.float32, tl.float32, 32, "dyn_scalar", -0.0),
        (torch.float32, tl.float32, 32, "dyn_tensor", 0.0),
        (torch.float16, tl.float16, 64, "const", 0.0),
        (torch.float16, tl.float16, 64, "const", float("-inf")),
        (torch.bfloat16, tl.bfloat16, 64, "const", 0.0),
        (torch.bfloat16, tl.bfloat16, 64, "const", float("-inf")),
        (torch.int32, tl.int32, 32, "const", 0),
        (torch.int32, tl.int32, 32, "const", -12345),
    ],
)
@pytest.mark.parametrize("valid_rows", [0, 11, 16])
def test_tle_local_ptr_masked_other_runtime(torch_dtype, tl_dtype, cols, mode, other, valid_rows):
    rows = 16
    raw = torch.arange(rows * cols, dtype=torch.float32 if torch_dtype.is_floating_point else torch.int64)
    x_cpu = ((raw % 97) - 41).to(torch_dtype).reshape(rows, cols)
    # Tight backing allocation so masked-off rows address past the allocated buffer.
    x = torch.ones(
        (1, ), dtype=torch_dtype, device="musa") if valid_rows == 0 else x_cpu[:valid_rows].contiguous().to("musa")
    out = torch.zeros((rows, cols), dtype=torch_dtype, device="musa")
    dyn_arg = int(other) if torch_dtype == torch.int32 else float(other)

    _local_ptr_masked_copy_other_kernel[(1, )](
        x,
        out,
        valid_rows,
        dyn_arg,
        ROWS=rows,
        COLS=cols,
        MODE=mode,
        OTHER=0.0 if mode != "const" else other,
        DTYPE=tl_dtype,
    )
    torch.musa.synchronize()

    expected = x_cpu.clone()
    if mode == "dyn_tensor":
        fill_cpu = -(torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols) + 1.0).to(torch_dtype)
        expected[valid_rows:] = fill_cpu[valid_rows:]
    else:
        expected[valid_rows:] = torch.tensor(other, dtype=torch_dtype)
    assert torch.equal(out.cpu().contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
