"""非 2 幂次 TLE ``local_ptr`` 视图测试（GCU400）。

在 leading 维为非 2 幂的物理 arena 上覆盖 ``tle.gpu.local_ptr``：
  * rank-1 全量 / 分段视图与 mask 访问；
  * rank-2 显式 swizzled 视图、行广播视图、显式 ``shape=`` 关键字；
  * 行偏移 0/32/64/96/128 的对齐 subview；
  * 转置访问与 1D->2D reshape 视图；
  * 置换索引 scatter；
  * 前端参数校验错误诊断。

回归保护：GCU 的视图规范化不得在非 2 幂 memdesc 上生成
``ttg.memdesc_subslice`` / ``memdesc_trans`` / ``memdesc_reshape``，
因为 GCU memdesc verifier 会调用 Triton ``toLinearLayout`` 并断言 2 幂 shape。
"""

import importlib.util
import os

import pytest
import torch
import triton
import triton.language as tl

if importlib.util.find_spec("triton.backends.enflame") is None:
    import triton_gcu.triton  # noqa: F401  (register GCU backend)
from torch_gcu import transfer_to_gcu  # noqa: F401  (enables .gcu() on tensors)
import triton.experimental.tle.language as tle

# Recompile on every launch: IR assertions must inspect freshly lowered IR.
os.environ.setdefault("TRITON_ALWAYS_COMPILE", "1")

from _non_pow2_helpers import (  # noqa: E402
    L2,
    _device_guard,
    assert_exact as _assert_exact,
    count_local_allocs as _count_local_allocs,
    exception_text as _exception_text,
    shared_alloc_count as _shared_alloc_count,
    stage_ir as _stage_ir,
)


# ---------------------------------------------------------------------------
# Kernels.
# ---------------------------------------------------------------------------

@triton.jit
def _local_ptr_full_1d(inp, out, N: tl.constexpr, BLOCK: tl.constexpr):
    arena = tle.gpu.alloc([N], dtype=tl.float32, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    offs = tl.arange(0, BLOCK)
    for chunk in tl.range(0, (N + BLOCK - 1) // BLOCK):
        idx = chunk * BLOCK + offs
        mask = idx < N
        ptr = tle.gpu.local_ptr(arena, (idx,), shape=(BLOCK,))
        tl.store(ptr, tl.load(inp + idx, mask=mask, other=0.0), mask=mask)
    tl.debug_barrier()
    for chunk in tl.range(0, (N + BLOCK - 1) // BLOCK):
        idx = chunk * BLOCK + offs
        mask = idx < N
        ptr = tle.gpu.local_ptr(arena, (idx,), shape=(BLOCK,))
        tl.store(out + idx, tl.load(ptr, mask=mask, other=0.0), mask=mask)


@triton.jit
def _local_ptr_full_2d(inp, out, M: tl.constexpr, K: tl.constexpr, MT: tl.constexpr):
    arena = tle.gpu.alloc([M, K], dtype=tl.float32, layout=L2, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    mi = tl.arange(0, MT)
    ki = tl.arange(0, K)
    row = mi[:, None] + ki[None, :] * 0
    col = ki[None, :] + mi[:, None] * 0
    for chunk in tl.range(0, M // MT):
        rows = chunk * MT + row
        ptr = tle.gpu.local_ptr(arena, (rows, col))
        tl.store(ptr, tl.load(inp + rows * K + col))
    tl.debug_barrier()
    for chunk in tl.range(0, M // MT):
        rows = chunk * MT + row
        ptr = tle.gpu.local_ptr(arena, (rows, col))
        tl.store(out + rows * K + col, tl.load(ptr))


@triton.jit
def _local_ptr_row_broadcast(inp, out, M: tl.constexpr, K: tl.constexpr):
    arena = tle.gpu.alloc([M, K], dtype=tl.float32, layout=L2, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    ki = tl.arange(0, K)
    zeros = tl.zeros((K,), tl.int32)
    for row in tl.range(0, M):
        row_idx = zeros + row
        ptr = tle.gpu.local_ptr(arena, (row_idx, ki), shape=(K,))
        tl.store(ptr, tl.load(inp + row * K + ki))
    tl.debug_barrier()
    for row in tl.range(0, M):
        row_idx = zeros + row
        ptr = tle.gpu.local_ptr(arena, (row_idx, ki), shape=(K,))
        tl.store(out + row * K + ki, tl.load(ptr))


@triton.jit
def _local_ptr_subview(inp, out, M: tl.constexpr, K: tl.constexpr, MT: tl.constexpr,
                       SUB_OFF: tl.constexpr):
    arena = tle.gpu.alloc([M, K], dtype=tl.float32, layout=L2, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    mi = tl.arange(0, MT)
    ki = tl.arange(0, K)
    row = mi[:, None] + ki[None, :] * 0
    col = ki[None, :] + mi[:, None] * 0
    for chunk in tl.range(0, M // MT):
        rows = chunk * MT + row
        tl.store(tle.gpu.local_ptr(arena, (rows, col)),
                 tl.load(inp + rows * K + col))
    tl.debug_barrier()
    ptr = tle.gpu.local_ptr(arena, (SUB_OFF + row, col))
    tl.store(out + row * K + col, tl.load(ptr))


@triton.jit
def _local_ptr_transposed(inp, out, M: tl.constexpr, K: tl.constexpr, MT: tl.constexpr):
    arena = tle.gpu.alloc([M, K], dtype=tl.float32, layout=L2, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    mi = tl.arange(0, MT)
    ki = tl.arange(0, K)
    row = mi[:, None] + ki[None, :] * 0
    col = ki[None, :] + mi[:, None] * 0
    for chunk in tl.range(0, M // MT):
        rows = chunk * MT + row
        tl.store(tle.gpu.local_ptr(arena, (rows, col)),
                 tl.load(inp + rows * K + col))
    tl.debug_barrier()
    # Read the transpose of the first MT rows: result shape [K, MT].
    zeros = tl.zeros((K, MT), tl.int32)
    tr_row = tl.arange(0, MT)[None, :] + zeros
    tr_col = tl.arange(0, K)[:, None] + zeros
    ptr = tle.gpu.local_ptr(arena, (tr_row, tr_col))
    out_off = tl.arange(0, K)[:, None] * MT + tl.arange(0, MT)[None, :]
    tl.store(out + out_off, tl.load(ptr))


@triton.jit
def _local_ptr_flatten_1d_to_2d(inp, out, M: tl.constexpr, K: tl.constexpr, MT: tl.constexpr):
    N: tl.constexpr = M * K
    arena = tle.gpu.alloc([N], dtype=tl.float32, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    block: tl.constexpr = 64
    offs = tl.arange(0, block)
    for chunk in tl.range(0, N // block):
        idx = chunk * block + offs
        ptr = tle.gpu.local_ptr(arena, (idx,), shape=(block,))
        tl.store(ptr, tl.load(inp + idx))
    tl.debug_barrier()
    mi = tl.arange(0, MT)
    ki = tl.arange(0, K)
    flat = (mi[:, None] + ki[None, :] * 0) * K + (ki[None, :] + mi[:, None] * 0)
    ptr = tle.gpu.local_ptr(arena, (flat,), shape=(MT, K))
    out_off = tl.arange(0, MT)[:, None] * K + tl.arange(0, K)[None, :]
    tl.store(out + out_off, tl.load(ptr))


@triton.jit
def _local_ptr_scatter_perm(inp, out, N: tl.constexpr, BLOCK: tl.constexpr):
    arena = tle.gpu.alloc([N], dtype=tl.float32, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    i = tl.arange(0, BLOCK)
    perm = (i * 37) % BLOCK
    p_scatter = tle.gpu.local_ptr(arena, (perm,), shape=(BLOCK,))
    tl.store(p_scatter, tl.load(inp + i))
    tl.debug_barrier()
    p_linear = tle.gpu.local_ptr(arena, (i,), shape=(BLOCK,))
    tl.store(out + i, tl.load(p_linear))


@triton.jit
def _invalid_local_ptr_kernel(out, MODE: tl.constexpr):
    # out is a dummy tensor argument; invalid local_ptr forms fail in the
    # frontend before any store executes.
    if MODE == 0:
        arena = tle.gpu.alloc([160, 64], dtype=tl.float32, layout=L2,
                              scope=tle.gpu.smem, nv_mma_shared_layout=False)
        i = tl.arange(0, 16)
        tle.gpu.local_ptr(arena, (i,))
    elif MODE == 1:
        arena = tle.gpu.alloc([1000], dtype=tl.float32, scope=tle.gpu.smem,
                              nv_mma_shared_layout=False)
        i = tl.arange(0, 16) * 1.0
        tle.gpu.local_ptr(arena, (i,))
    elif MODE == 2:
        arena = tle.gpu.alloc([160, 64], dtype=tl.float32, layout=L2,
                              scope=tle.gpu.smem, nv_mma_shared_layout=False)
        a = tl.arange(0, 16)
        tle.gpu.local_ptr(arena, (a[:, None], a[None, :]))
    elif MODE == 3:
        arena = tle.gpu.alloc([160, 64], dtype=tl.float32, layout=L2,
                              scope=tle.gpu.smem, nv_mma_shared_layout=False)
        ki = tl.arange(0, 64)
        tle.gpu.local_ptr(arena, (0, ki))
    elif MODE == 4:
        arena = tle.gpu.alloc([1000], dtype=tl.float32, scope=tle.gpu.smem,
                              nv_mma_shared_layout=False)
        tle.gpu.local_ptr(arena, shape=(0,))
    elif MODE == 5:
        arena = tle.gpu.alloc([160, 64], dtype=tl.float32, layout=L2,
                              scope=tle.gpu.smem, nv_mma_shared_layout=False)
        tle.gpu.local_ptr(arena, shape=(32, 64))
    elif MODE == 6:
        arena = tle.gpu.alloc([1000], dtype=tl.float32, scope=tle.gpu.smem,
                              nv_mma_shared_layout=False)
        tle.gpu.local_ptr(arena, tl.arange(0, 16))
    elif MODE == 7:
        arena = tle.gpu.alloc([1000], dtype=tl.float32, scope=tle.gpu.smem,
                              nv_mma_shared_layout=False)
        tle.gpu.local_ptr(arena, shape=(-1,))
    else:
        tl.static_assert(False, "unknown local_ptr error mode")
    tl.store(out, tl.full((), 0, tl.int32))


# ---------------------------------------------------------------------------
# Tests.
# ---------------------------------------------------------------------------

def test_local_ptr_full_rank1():
    n = 1000
    src = torch.arange(n, device="cuda", dtype=torch.float32)
    dst = torch.zeros_like(src)
    compiled = _local_ptr_full_1d[(1,)](src, dst, N=n, BLOCK=256, num_warps=1)
    _assert_exact(dst, src)
    assert "memdesc<1000xf32" in _stage_ir(compiled, "ttgir")
    assert _count_local_allocs(compiled) == 1


def test_local_ptr_full_rank2():
    m, k, mt = 160, 64, 32
    src = torch.arange(m * k, device="cuda", dtype=torch.float32)
    dst = torch.zeros_like(src)
    compiled = _local_ptr_full_2d[(1,)](src, dst, M=m, K=k, MT=mt, num_warps=1)
    _assert_exact(dst, src)
    assert "memdesc<160x64xf32" in _stage_ir(compiled, "ttgir")
    assert _count_local_allocs(compiled) == 1
    assert _shared_alloc_count(compiled) == 1


def test_local_ptr_row_broadcast():
    m, k = 160, 64
    src = torch.arange(m * k, device="cuda", dtype=torch.float32)
    dst = torch.zeros_like(src)
    compiled = _local_ptr_row_broadcast[(1,)](src, dst, M=m, K=k, num_warps=1)
    _assert_exact(dst, src)
    assert "memdesc<160x64xf32" in _stage_ir(compiled, "ttgir")


@pytest.mark.parametrize("offset", [0, 32, 64, 96, 128], ids=lambda o: f"off{o}")
def test_local_ptr_aligned_subview(offset):
    m, k, mt = 160, 64, 32
    src = torch.arange(m * k, device="cuda", dtype=torch.float32).reshape(m, k)
    dst = torch.zeros(mt * k, device="cuda", dtype=torch.float32)
    compiled = _local_ptr_subview[(1,)](
        src, dst, M=m, K=k, MT=mt, SUB_OFF=offset, num_warps=1
    )
    expected = src[offset:offset + mt, :].reshape(-1)
    _assert_exact(dst, expected)
    ttgir = _stage_ir(compiled, "ttgir")
    assert "memdesc_subslice" not in ttgir
    assert "memdesc_trans" not in ttgir
    assert "ttg.local_alloc" in ttgir


def test_local_ptr_transposed():
    m, k, mt = 160, 64, 32
    src = torch.arange(m * k, device="cuda", dtype=torch.float32).reshape(m, k)
    dst = torch.zeros(k * mt, device="cuda", dtype=torch.float32)
    compiled = _local_ptr_transposed[(1,)](
        src, dst, M=m, K=k, MT=mt, num_warps=1
    )
    _assert_exact(dst.reshape(k, mt), src[:mt, :].T.contiguous())
    ttgir = _stage_ir(compiled, "ttgir")
    assert "memdesc_subslice" not in ttgir
    assert "memdesc_trans" not in ttgir


def test_local_ptr_flatten_1d_to_2d():
    m, k, mt = 160, 64, 32
    src = torch.arange(m * k, device="cuda", dtype=torch.float32)
    dst = torch.zeros(mt * k, device="cuda", dtype=torch.float32)
    compiled = _local_ptr_flatten_1d_to_2d[(1,)](
        src, dst, M=m, K=k, MT=mt, num_warps=1
    )
    expected = src[:mt * k].reshape(mt, k)
    _assert_exact(dst.reshape(mt, k), expected)
    ttgir = _stage_ir(compiled, "ttgir")
    assert "memdesc<10240xf32" in ttgir
    assert "memdesc_reshape" not in ttgir
    assert "memdesc_subslice" not in ttgir
    assert "memdesc_trans" not in ttgir


def test_local_ptr_scatter_permutation():
    n, block = 1000, 128
    src = torch.arange(block, device="cuda", dtype=torch.float32) + 3
    dst = torch.zeros(block, device="cuda", dtype=torch.float32)
    compiled = _local_ptr_scatter_perm[(1,)](
        src, dst, N=n, BLOCK=block, num_warps=1
    )
    i = torch.arange(block, dtype=torch.int64)
    perm = (i * 37) % block
    expected = torch.empty(block, dtype=torch.float32)
    expected[perm] = src.cpu()
    _assert_exact(dst.cpu(), expected)
    assert "memdesc<1000xf32" in _stage_ir(compiled, "ttgir")


@pytest.mark.parametrize(
    "mode, expected",
    [
        (0, "local_ptr indices must provide 2 tensors, got 1"),
        (1, "local_ptr indices must use integer dtypes"),
        (2, "local_ptr indices must have identical shapes"),
        (3, "local_ptr indices must be either all scalar or all tensors with identical shapes"),
        (4, "local_ptr shape dimensions must be positive"),
        (5, "does not match full buffer shape"),
        (6, "local_ptr indices must be a tuple/list of tensors or None"),
        (7, "local_ptr shape dimensions must be positive"),
    ],
    ids=["rank-mismatch", "float-indices", "shape-mismatch", "mixed-scalar",
         "shape-zero", "full-view-mismatch", "indices-not-tuple", "shape-neg"],
)
def test_local_ptr_frontend_errors(mode, expected):
    out = torch.zeros(1, device="cuda", dtype=torch.int32)
    with pytest.raises(Exception) as excinfo:
        _invalid_local_ptr_kernel[(1,)](out, MODE=mode, num_warps=1)
    assert expected in _exception_text(excinfo.value)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
