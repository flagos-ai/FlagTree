"""非 2 幂次 TLE arena 上的 tl.dot 测试（GCU400）。

覆盖场景：
  * 物理 arena 行维 M 为非 2 幂（48/80/96/160），tile 行 16/32；
  * dtype i8 / f16 / bf16 / f32（f16/bf16 用 fp32 累加，i8 用 i32 累加）；
  * M 不是 tile 行整数倍时的尾部 mask tile；
  * 转置 B 操作数从 [N, K] arena 读取（N = 80）；
  * 转置 A 操作数配合多轮 K 循环（K = 48）；
  * staged [5, 64, 64] slot 喂给 dot 归约循环。

所有用例使用小整数输入，保证参考结果可逐位精确比较。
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
    L3,
    _device_guard,
    assert_exact as _assert_exact,
    count_local_allocs as _count_local_allocs,
    shared_alloc_count as _shared_alloc_count,
    stage_ir as _stage_ir,
)


def _small_inputs(rows, cols, mod):
    return (torch.arange(rows * cols, device="cuda") % mod).reshape(rows, cols)


# ---------------------------------------------------------------------------
# Kernels.
# ---------------------------------------------------------------------------

@triton.jit
def _dot_m_kernel(a_ptr, b_ptr, c_ptr,
                  M: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                  BM: tl.constexpr, ACC: tl.constexpr, OUT_DTYPE: tl.constexpr):
    arena = tle.gpu.alloc([M, K], dtype=a_ptr.dtype.element_ty, layout=L2,
                          scope=tle.gpu.smem, nv_mma_shared_layout=False)
    mi = tl.arange(0, BM)
    ki = tl.arange(0, K)
    ni = tl.arange(0, N)
    row = mi[:, None] + ki[None, :] * 0
    col = ki[None, :] + mi[:, None] * 0
    for chunk in tl.range(0, M // BM):
        rows = chunk * BM + row
        tl.store(tle.gpu.local_ptr(arena, (rows, col)),
                 tl.load(a_ptr + rows * K + col))
    tl.debug_barrier()
    b = tl.load(b_ptr + ki[:, None] * N + ni[None, :])
    for chunk in tl.range(0, M // BM):
        rows = chunk * BM + row
        a = tl.load(tle.gpu.local_ptr(arena, (rows, col)))
        acc = tl.dot(a, b, acc=tl.zeros((BM, N), ACC))
        c_rows = chunk * BM + mi[:, None] + ni[None, :] * 0
        tl.store(c_ptr + c_rows * N + ni[None, :], acc.to(OUT_DTYPE))


@triton.jit
def _dot_tail_kernel(a_ptr, b_ptr, c_ptr,
                     M: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                     BM: tl.constexpr):
    arena = tle.gpu.alloc([M, K], dtype=tl.float32, layout=L2,
                          scope=tle.gpu.smem, nv_mma_shared_layout=False)
    mi = tl.arange(0, BM)
    ki = tl.arange(0, K)
    ni = tl.arange(0, N)
    row = mi[:, None] + ki[None, :] * 0
    col = ki[None, :] + mi[:, None] * 0
    for chunk in tl.range(0, (M + BM - 1) // BM):
        rows = chunk * BM + row
        m = rows < M
        tl.store(tle.gpu.local_ptr(arena, (rows, col)),
                 tl.load(a_ptr + rows * K + col, mask=m, other=0.0), mask=m)
    tl.debug_barrier()
    b = tl.load(b_ptr + ki[:, None] * N + ni[None, :])
    for chunk in tl.range(0, (M + BM - 1) // BM):
        rows = chunk * BM + row
        m = rows < M
        a = tl.load(tle.gpu.local_ptr(arena, (rows, col)), mask=m, other=0.0)
        acc = tl.dot(a, b, acc=tl.zeros((BM, N), tl.float32))
        rows2 = chunk * BM + mi[:, None] + ni[None, :] * 0
        m2 = rows2 < M
        tl.store(c_ptr + rows2 * N + ni[None, :], acc, mask=m2)


@triton.jit
def _dot_b_transposed_kernel(a_ptr, b_ptr, c_ptr,
                             K: tl.constexpr, N: tl.constexpr,
                             BM: tl.constexpr, BN: tl.constexpr,
                             ACC: tl.constexpr, OUT_DTYPE: tl.constexpr):
    arena_b = tle.gpu.alloc([N, K], dtype=b_ptr.dtype.element_ty, layout=L2,
                            scope=tle.gpu.smem, nv_mma_shared_layout=False)
    ni = tl.arange(0, BN)
    ki = tl.arange(0, K)
    row = ni[:, None] + ki[None, :] * 0
    col = ki[None, :] + ni[:, None] * 0
    for chunk in tl.range(0, N // BN):
        rows = chunk * BN + row
        tl.store(tle.gpu.local_ptr(arena_b, (rows, col)),
                 tl.load(b_ptr + rows * K + col))
    tl.debug_barrier()
    mi = tl.arange(0, BM)
    row_a = mi[:, None] + ki[None, :] * 0
    col_a = ki[None, :] + mi[:, None] * 0
    a = tl.load(a_ptr + row_a * K + col_a)
    for chunk in tl.range(0, N // BN):
        cols = chunk * BN + row
        bt = tl.load(tle.gpu.local_ptr(arena_b, (cols, col)))
        acc = tl.dot(a, tl.trans(bt), acc=tl.zeros((BM, BN), ACC))
        c_row = mi[:, None] + ni[None, :] * 0
        c_col = chunk * BN + ni[None, :]
        tl.store(c_ptr + c_row * N + c_col, acc.to(OUT_DTYPE))


@triton.jit
def _dot_k_transposed_kernel(a_ptr, b_ptr, c_ptr,
                             M: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                             BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
                             ACC: tl.constexpr):
    arena_a = tle.gpu.alloc([K, M], dtype=a_ptr.dtype.element_ty, layout=L2,
                            scope=tle.gpu.smem, nv_mma_shared_layout=False)
    arena_b = tle.gpu.alloc([K, N], dtype=b_ptr.dtype.element_ty, layout=L2,
                            scope=tle.gpu.smem, nv_mma_shared_layout=False)
    ki = tl.arange(0, BK)
    mi = tl.arange(0, BM)
    ni = tl.arange(0, BN)
    # Fill arena_a [K, M] transposed: arena_a[k, m] = A[m, k].
    ra = mi[:, None] + ki[None, :] * 0
    ca = ki[None, :] + mi[:, None] * 0
    for chunk in tl.range(0, K // BK):
        ks = chunk * BK + ca
        tl.store(tle.gpu.local_ptr(arena_a, (ks, ra)),
                 tl.load(a_ptr + ra * K + ks))
    rb = ki[:, None] + ni[None, :] * 0
    cb = ni[None, :] + ki[:, None] * 0
    for chunk in tl.range(0, K // BK):
        ks = chunk * BK + rb
        tl.store(tle.gpu.local_ptr(arena_b, (ks, cb)),
                 tl.load(b_ptr + ks * N + cb))
    tl.debug_barrier()
    acc = tl.zeros((BM, BN), ACC)
    for chunk in tl.range(0, K // BK):
        ks = chunk * BK + rb
        b_tile = tl.load(tle.gpu.local_ptr(arena_b, (ks, cb)))
        ks_a = chunk * BK + ca
        at_tile = tl.load(tle.gpu.local_ptr(arena_a, (ks_a, ra)))
        acc = tl.dot(at_tile, b_tile, acc=acc)
    tl.store(c_ptr + mi[:, None] * N + ni[None, :], acc)


@triton.jit
def _dot_staged_kernel(a_ptr, b_ptr, c_ptr,
                       STAGES: tl.constexpr, M: tl.constexpr, K: tl.constexpr,
                       N: tl.constexpr, BM: tl.constexpr):
    buf_a = tle.gpu.alloc([STAGES, M, K], dtype=tl.float32, layout=L3,
                          scope=tle.gpu.smem, nv_mma_shared_layout=False)
    buf_b = tle.gpu.alloc([STAGES, K, N], dtype=tl.float32, layout=L3,
                          scope=tle.gpu.smem, nv_mma_shared_layout=False)
    mi = tl.arange(0, BM)
    ki = tl.arange(0, K)
    ni = tl.arange(0, N)
    row = mi[:, None] + ki[None, :] * 0
    col = ki[None, :] + mi[:, None] * 0
    bk_row = ki[:, None] + ni[None, :] * 0
    bk_col = ni[None, :] + ki[:, None] * 0
    for s in tl.range(0, STAGES):
        sa = buf_a.slot(s)
        sb = buf_b.slot(s)
        for c in tl.range(0, M // BM):
            rows = c * BM + row
            src_off = s * (M * K) + rows * K + col
            tl.store(tle.gpu.local_ptr(sa, (rows, col)), tl.load(a_ptr + src_off))
        src_b = s * (K * N) + bk_row * N + bk_col
        tl.store(tle.gpu.local_ptr(sb, (bk_row, bk_col)), tl.load(b_ptr + src_b))
    tl.debug_barrier()
    for c in tl.range(0, M // BM):
        rows = c * BM + row
        acc = tl.zeros((BM, N), tl.float32)
        for s in tl.range(0, STAGES):
            sa = buf_a.slot(s)
            sb = buf_b.slot(s)
            a = tl.load(tle.gpu.local_ptr(sa, (rows, col)))
            b = tl.load(tle.gpu.local_ptr(sb, (bk_row, bk_col)))
            acc = tl.dot(a, b, acc=acc)
        tl.store(c_ptr + rows * N + ni[None, :], acc)


# ---------------------------------------------------------------------------
# Tests.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "m, bm",
    [(48, 16), (80, 16), (96, 32), (160, 32)],
    ids=lambda v: str(v),
)
def test_dot_nonpow2_m(m, bm):
    k, n = 64, 64
    a = _small_inputs(m, k, 5).to(torch.float32)
    b = _small_inputs(k, n, 3).to(torch.float32)
    c = torch.zeros((m, n), device="cuda", dtype=torch.float32)
    compiled = _dot_m_kernel[(1,)](
        a, b, c, M=m, K=k, N=n, BM=bm,
        ACC=tl.float32, OUT_DTYPE=tl.float32, num_warps=4,
    )
    _assert_exact(c, a @ b)
    ttgir = _stage_ir(compiled, "ttgir")
    assert f"memdesc<{m}x{k}xf32" in ttgir
    assert _count_local_allocs(compiled) == 1
    # Arena + B tile + A tile staging buffers live in DSM.
    assert _shared_alloc_count(compiled) == 3
    assert "gcu.matmul" in _stage_ir(compiled, "gcuir")


@pytest.mark.parametrize(
    "dtype_name",
    ["i8", "f16", "bf16", "f32"],
)
def test_dot_nonpow2_dtypes(dtype_name):
    m, k, n, bm = 48, 64, 64, 16
    if dtype_name == "i8":
        a = torch.randint(-3, 4, (m, k), device="cuda", dtype=torch.int8)
        b = torch.randint(-3, 4, (k, n), device="cuda", dtype=torch.int8)
        c = torch.zeros((m, n), device="cuda", dtype=torch.int32)
        acc_dt, out_dt = tl.int32, tl.int32
        expected = (a.cpu().to(torch.int32) @ b.cpu().to(torch.int32)).to(c.device)
    else:
        torch_dtype = {"f16": torch.float16, "bf16": torch.bfloat16,
                       "f32": torch.float32}[dtype_name]
        tl_dtype = {"f16": tl.float16, "bf16": tl.bfloat16,
                    "f32": tl.float32}[dtype_name]
        a = _small_inputs(m, k, 5).to(torch_dtype)
        b = _small_inputs(k, n, 3).to(torch_dtype)
        c = torch.zeros((m, n), device="cuda", dtype=torch_dtype)
        acc_dt, out_dt = tl.float32, tl_dtype
        expected = a.float() @ b.float()
    compiled = _dot_m_kernel[(1,)](
        a, b, c, M=m, K=k, N=n, BM=bm,
        ACC=acc_dt, OUT_DTYPE=out_dt, num_warps=4,
    )
    actual = c if dtype_name in ("i8", "f32") else c.float()
    _assert_exact(actual, expected)
    assert f"memdesc<{m}x{k}x{dtype_name}" in _stage_ir(compiled, "ttgir")


def test_dot_nonpow2_m_tail_tile():
    m, k, n, bm = 80, 64, 64, 32
    a = _small_inputs(m, k, 5).to(torch.float32)
    b = _small_inputs(k, n, 3).to(torch.float32)
    c = torch.zeros((m, n), device="cuda", dtype=torch.float32)
    compiled = _dot_tail_kernel[(1,)](
        a, b, c, M=m, K=k, N=n, BM=bm, num_warps=4,
    )
    _assert_exact(c, a @ b)
    assert "memdesc<80x64xf32" in _stage_ir(compiled, "ttgir")
    assert _shared_alloc_count(compiled) == 3
    assert "gcu.matmul" in _stage_ir(compiled, "gcuir")


def test_dot_nonpow2_n_transposed():
    m, k, n, bm, bn = 32, 64, 80, 32, 16
    a = _small_inputs(m, k, 5).to(torch.float32)
    b = _small_inputs(n, k, 3).to(torch.float32)
    c = torch.zeros((m, n), device="cuda", dtype=torch.float32)
    compiled = _dot_b_transposed_kernel[(1,)](
        a, b, c, K=k, N=n, BM=bm, BN=bn,
        ACC=tl.float32, OUT_DTYPE=tl.float32, num_warps=4,
    )
    _assert_exact(c, a @ b.T)
    ttgir = _stage_ir(compiled, "ttgir")
    assert f"memdesc<{n}x{k}xf32" in ttgir
    assert _shared_alloc_count(compiled) == 3
    gcuir = _stage_ir(compiled, "gcuir")
    assert "gcu.matmul" in gcuir


def test_dot_nonpow2_k_transposed():
    m, k, n, bm, bk, bn = 32, 48, 64, 32, 16, 64
    a = _small_inputs(m, k, 5).to(torch.float32)
    b = _small_inputs(k, n, 3).to(torch.float32)
    c = torch.zeros((m, n), device="cuda", dtype=torch.float32)
    compiled = _dot_k_transposed_kernel[(1,)](
        a, b, c, M=m, K=k, N=n, BM=bm, BK=bk, BN=bn,
        ACC=tl.float32, num_warps=4,
    )
    _assert_exact(c, a @ b)
    ttgir = _stage_ir(compiled, "ttgir")
    assert f"memdesc<{k}x{m}xf32" in ttgir
    assert f"memdesc<{k}x{n}xf32" in ttgir
    assert _count_local_allocs(compiled) == 2
    # Two arenas + A/B tile staging buffers.
    assert _shared_alloc_count(compiled) == 4
    assert "gcu.matmul" in _stage_ir(compiled, "gcuir")


def test_dot_staged_slot():
    stages, m, k, n, bm = 5, 64, 64, 64, 32
    a = _small_inputs(stages * m, k, 5).to(torch.float32).reshape(stages, m, k)
    b = _small_inputs(stages * k, n, 3).to(torch.float32).reshape(stages, k, n)
    c = torch.zeros((m, n), device="cuda", dtype=torch.float32)
    compiled = _dot_staged_kernel[(1,)](
        a, b, c, STAGES=stages, M=m, K=k, N=n, BM=bm, num_warps=4,
    )
    expected = sum(a[s] @ b[s] for s in range(stages))
    _assert_exact(c, expected)
    ttgir = _stage_ir(compiled, "ttgir")
    assert f"memdesc<{stages}x{m}x{k}xf32" in ttgir
    assert f"memdesc<{stages}x{k}x{n}xf32" in ttgir
    assert _count_local_allocs(compiled) == 2
    # Two staged arenas + the A tile staging buffer.
    assert _shared_alloc_count(compiled) == 3
    assert "gcu.matmul" in _stage_ir(compiled, "gcuir")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
