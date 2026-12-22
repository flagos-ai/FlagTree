"""非 2 幂次 TLE 端到端 kernel 测试（GCU400）。

全部基于物理 arena / 显式 layout 路径构建，覆盖：
  * GEMM：M=100、N=80 非 2 幂，含尾部 mask tile；
  * attention 风格 online softmax：KV 序列 SEQ=100、D=32 非 2 幂，
    暂存于两个显式 layout arena；
  * top-k：非 2 幂行长度（N=1000 / 1061）上的迭代 argmax 与 arena mask；
  * counting-rank 排序：非 2 幂行长度（N=300 / 1028）上的唯一 key 排序。

所有用例在 legacy 与 CommonIR 两种 lowering 路径下均需通过，并注册在
``infra/triton36/ctest_tle_ci.cmake`` 与 triton37 对应配置中。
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
    stage_ir as _stage_ir,
)


# ---------------------------------------------------------------------------
# GEMM: non-pow2 M/N, masked tail tile, explicit-layout arena.
# ---------------------------------------------------------------------------

@triton.jit
def _gemm_non_pow2_kernel(a_ptr, b_ptr, c_ptr,
                          M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                          BM: tl.constexpr, BN: tl.constexpr):
    arena_a = tle.gpu.alloc([M, K], tl.float32, layout=L2,
                            scope=tle.gpu.smem, nv_mma_shared_layout=False)
    mi = tl.arange(0, BM)
    ni = tl.arange(0, BN)
    ki = tl.arange(0, K)
    ar = mi[:, None] + ki[None, :] * 0
    ac = ki[None, :] + mi[:, None] * 0
    for mchunk in tl.range(0, (M + BM - 1) // BM):
        rows = mchunk * BM + ar
        m = rows < M
        tl.store(tle.gpu.local_ptr(arena_a, (rows, ac)),
                 tl.load(a_ptr + rows * K + ac, mask=m, other=0.0), mask=m)
    tl.debug_barrier()
    br = ki[:, None] + ni[None, :] * 0
    bc = ni[None, :] + ki[:, None] * 0
    # N must be a multiple of BN for the column loop; M uses a masked tail.
    for mchunk in tl.range(0, (M + BM - 1) // BM):
        rows = mchunk * BM + ar
        m = rows < M
        a = tl.load(tle.gpu.local_ptr(arena_a, (rows, ac)), mask=m, other=0.0)
        out_rows = mchunk * BM + mi[:, None] + ni[None, :] * 0
        om = out_rows < M
        for nchunk in tl.range(0, N // BN):
            b = tl.load(b_ptr + br * N + (nchunk * BN + bc))
            acc = tl.dot(a, b, acc=tl.zeros((BM, BN), tl.float32))
            out_cols = nchunk * BN + ni[None, :] + mi[:, None] * 0
            tl.store(c_ptr + out_rows * N + out_cols, acc, mask=om)


def test_e2e_gemm_non_pow2_mn():
    m, n, k, bm, bn = 100, 80, 32, 16, 16
    assert n % bn == 0
    a = (torch.arange(m * k, device="cuda", dtype=torch.float32) % 7).reshape(m, k)
    b = (torch.arange(k * n, device="cuda", dtype=torch.float32) % 5).reshape(k, n)
    c = torch.empty(m, n, device="cuda", dtype=torch.float32)
    compiled = _gemm_non_pow2_kernel[(1,)](
        a, b, c, M=m, N=n, K=k, BM=bm, BN=bn, num_warps=4,
    )
    expected = a.cpu() @ b.cpu()
    _assert_exact(c.cpu(), expected)
    ttgir = _stage_ir(compiled, "ttgir")
    gcuir = _stage_ir(compiled, "gcuir")
    assert f"memdesc<{m}x{k}xf32" in ttgir
    assert "gcu.matmul" in gcuir


# ---------------------------------------------------------------------------
# Attention: online softmax over non-pow2 KV sequence in explicit arenas.
# ---------------------------------------------------------------------------

@triton.jit
def _attention_non_pow2_kernel(q_ptr, k_ptr, v_ptr, out_ptr,
                               SEQ: tl.constexpr, D: tl.constexpr,
                               BM: tl.constexpr, BN: tl.constexpr):
    arena_k = tle.gpu.alloc([SEQ, D], tl.float32, layout=L2,
                            scope=tle.gpu.smem, nv_mma_shared_layout=False)
    arena_v = tle.gpu.alloc([SEQ, D], tl.float32, layout=L2,
                            scope=tle.gpu.smem, nv_mma_shared_layout=False)
    ki = tl.arange(0, BN)
    di = tl.arange(0, D)
    kr = ki[:, None] + di[None, :] * 0
    kc = di[None, :] + ki[:, None] * 0
    n_chunks: tl.constexpr = (SEQ + BN - 1) // BN
    for c in tl.range(0, n_chunks):
        rows = c * BN + kr
        m = rows < SEQ
        kv_off = rows * D + kc
        tl.store(tle.gpu.local_ptr(arena_k, (rows, kc)),
                 tl.load(k_ptr + kv_off, mask=m, other=0.0), mask=m)
        tl.store(tle.gpu.local_ptr(arena_v, (rows, kc)),
                 tl.load(v_ptr + kv_off, mask=m, other=0.0), mask=m)
    tl.debug_barrier()

    mi = tl.arange(0, BM)
    qi = mi[:, None] + di[None, :] * 0
    qd = di[None, :] + mi[:, None] * 0
    q = tl.load(q_ptr + qi * D + qd)

    m_i = tl.full((BM,), -float("inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    for c in tl.range(0, n_chunks):
        rows = c * BN + kr
        m = rows < SEQ
        kt = tl.load(tle.gpu.local_ptr(arena_k, (rows, kc)), mask=m, other=0.0)
        vt = tl.load(tle.gpu.local_ptr(arena_v, (rows, kc)), mask=m, other=0.0)
        scores = tl.dot(q, tl.trans(kt), acc=tl.zeros((BM, BN), tl.float32))
        key_valid = (c * BN + ki) < SEQ
        scores = tl.where(key_valid[None, :], scores * 0.125, -float("inf"))
        row_max = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, row_max)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = tl.dot(p, vt, acc=acc * alpha[:, None])
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(out_ptr + qi * D + qd, out)


def test_e2e_attention_non_pow2_seq():
    seq, d, bm, bn = 100, 32, 16, 16
    torch.manual_seed(0)
    q = torch.randn(bm, d, device="cuda", dtype=torch.float32)
    k = torch.randn(seq, d, device="cuda", dtype=torch.float32)
    v = torch.randn(seq, d, device="cuda", dtype=torch.float32)
    out = torch.empty(bm, d, device="cuda", dtype=torch.float32)
    compiled = _attention_non_pow2_kernel[(1,)](
        q, k, v, out, SEQ=seq, D=d, BM=bm, BN=bn, num_warps=4,
    )
    scores = (q.cpu() @ k.cpu().T) * 0.125
    ref = torch.softmax(scores, dim=-1) @ v.cpu()
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-4, atol=1e-4)
    ttgir = _stage_ir(compiled, "ttgir")
    assert f"memdesc<{seq}x{d}xf32" in ttgir
    assert _stage_ir(compiled, "gcuir").count("gcu.matmul") >= 2


# ---------------------------------------------------------------------------
# Top-k: iterative argmax with arena masking (non-pow2 N).
# ---------------------------------------------------------------------------

@triton.jit
def _topk_non_pow2_kernel(x_ptr, out_val_ptr, out_idx_ptr,
                          N: tl.constexpr, K: tl.constexpr, CT: tl.constexpr):
    arena = tle.gpu.alloc([N], tl.float32, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    offs = tl.arange(0, CT)
    n_chunks: tl.constexpr = (N + CT - 1) // CT
    for c in tl.range(0, n_chunks):
        idx = c * CT + offs
        m = idx < N
        tl.store(tle.gpu.local_ptr(arena, (idx,)),
                 tl.load(x_ptr + idx, mask=m, other=0.0), mask=m)
    tl.debug_barrier()
    for k in tl.range(0, K):
        best_val = tl.full((), -float("inf"), tl.float32)
        best_idx = 0
        for c in tl.range(0, n_chunks):
            idx = c * CT + offs
            m = idx < N
            v = tl.load(tle.gpu.local_ptr(arena, (idx,)), mask=m, other=-float("inf"))
            chunk_max = tl.max(v, axis=0)
            chunk_arg = tl.argmax(v, axis=0)
            better = chunk_max > best_val
            best_val = tl.where(better, chunk_max, best_val)
            best_idx = tl.where(better, c * CT + chunk_arg, best_idx)
        tl.store(out_val_ptr + k, best_val)
        tl.store(out_idx_ptr + k, best_idx)
        for c in tl.range(0, n_chunks):
            idx = c * CT + offs
            m = idx < N
            cur = tl.load(tle.gpu.local_ptr(arena, (idx,)), mask=m, other=-float("inf"))
            tl.store(tle.gpu.local_ptr(arena, (idx,)),
                     tl.where(idx == best_idx, -float("inf"), cur), mask=m)
        tl.debug_barrier()


@pytest.mark.parametrize("n", [1000, 1024 + 37], ids=lambda n: f"N{n}")
def test_e2e_topk_non_pow2(n):
    topk = 3
    x = torch.randperm(n, device="cuda", dtype=torch.int32).to(torch.float32)
    vals = torch.empty(topk, device="cuda", dtype=torch.float32)
    idxs = torch.empty(topk, device="cuda", dtype=torch.int32)
    compiled = _topk_non_pow2_kernel[(1,)](
        x, vals, idxs, N=n, K=topk, CT=128, num_warps=1,
    )
    ref_vals, ref_idx = torch.topk(x.cpu(), topk, largest=True, sorted=True)
    _assert_exact(vals.cpu(), ref_vals)
    _assert_exact(idxs.cpu().to(torch.int64), ref_idx)
    assert f"memdesc<{n}xf32" in _stage_ir(compiled, "ttgir")


# ---------------------------------------------------------------------------
# Sort: counting-rank scatter (non-pow2 N, distinct keys).
# ---------------------------------------------------------------------------

@triton.jit
def _sort_non_pow2_kernel(x_ptr, out_ptr,
                          N: tl.constexpr, CT: tl.constexpr):
    arena = tle.gpu.alloc([N], tl.float32, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    offs = tl.arange(0, CT)
    n_chunks: tl.constexpr = (N + CT - 1) // CT
    for c in tl.range(0, n_chunks):
        idx = c * CT + offs
        m = idx < N
        tl.store(tle.gpu.local_ptr(arena, (idx,)),
                 tl.load(x_ptr + idx, mask=m, other=0.0), mask=m)
    tl.debug_barrier()
    for ci in tl.range(0, n_chunks):
        ii = ci * CT + offs
        mi = ii < N
        vi = tl.load(tle.gpu.local_ptr(arena, (ii,)), mask=mi, other=0.0)
        rank = tl.zeros((CT,), tl.int32)
        for cj in tl.range(0, n_chunks):
            jj = cj * CT + offs
            mj = jj < N
            vj = tl.load(tle.gpu.local_ptr(arena, (jj,)), mask=mj, other=0.0)
            less = (vi[:, None] > vj[None, :]) & mi[:, None] & mj[None, :]
            rank += tl.sum(less.to(tl.int32), axis=1)
        tl.store(out_ptr + rank, vi, mask=mi)


@pytest.mark.parametrize("n", [300, 1024 + 4], ids=lambda n: f"N{n}")
def test_e2e_sort_non_pow2(n):
    x = torch.randperm(n, device="cuda", dtype=torch.int32).to(torch.float32)
    out = torch.empty_like(x)
    compiled = _sort_non_pow2_kernel[(1,)](
        x, out, N=n, CT=64, num_warps=1,
    )
    _assert_exact(out.cpu(), torch.sort(x.cpu()).values)
    assert f"memdesc<{n}xf32" in _stage_ir(compiled, "ttgir")
