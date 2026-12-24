# Copyright 2026 FlagOS Contributors
"""HCU CI auto-collects these wave64 (gfx938/gfx936) explicit layout tests.

Cover layout isolation and conversion boundaries, including load/store
operations and coexistence with tl.dot.
"""

import pytest
import torch

import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton._flagtree_backend import FLAGTREE_BACKEND

pytestmark = pytest.mark.skipif(FLAGTREE_BACKEND != "hcu", reason="requires the FlagTree HCU backend")

_WARP_SIZE = 64

_W64_LAYOUT_A = tl.constexpr(tle.gpu.BlockEncoding([1], [_WARP_SIZE], [4], [0]))
_W64_LAYOUT_B = tl.constexpr(tle.gpu.BlockEncoding([2], [_WARP_SIZE], [4], [0]))
_W64_MAT_A = tl.constexpr(tle.gpu.BlockEncoding([1, 4], [4, _WARP_SIZE // 4], [4, 1], [1, 0]))
_W64_SLICE0 = tl.constexpr(tle.gpu.SlicedEncoding(0, _W64_MAT_A.value))
_W64_SMALL_MAT = tl.constexpr(tle.gpu.BlockEncoding([1, 1], [4, _WARP_SIZE // 4], [1, 4], [1, 0]))
_W64_SLICE1 = tl.constexpr(tle.gpu.SlicedEncoding(1, _W64_SMALL_MAT.value))


@triton.jit
def _shared_sources_kernel(out_a, out_b, out_c):
    common = tl.arange(0, 64)
    idx_a = tle.gpu.set_layout(common, _W64_LAYOUT_A)
    idx_b = tle.gpu.set_layout(common, _W64_LAYOUT_B)
    # Shared dense constant (10) and shared scalar pointer splat (out_c)
    tl.store(out_a + idx_a, idx_a + 10)
    tl.store(out_b + idx_b, idx_b + 10)
    tl.store(out_c + idx_a, idx_a)
    tl.store(out_c + idx_b + 64, idx_b + 64)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an HCU GPU")
def test_hcu_set_layout_rematerializes_shared_sources():
    out_a = torch.empty((64, ), device="cuda", dtype=torch.int32)
    out_b = torch.empty((64, ), device="cuda", dtype=torch.int32)
    out_c = torch.empty((128, ), device="cuda", dtype=torch.int32)
    _shared_sources_kernel[(1, )](out_a, out_b, out_c, num_warps=4)
    expected = torch.arange(64, device="cuda", dtype=torch.int32)
    torch.testing.assert_close(out_a, expected + 10)
    torch.testing.assert_close(out_b, expected + 10)
    torch.testing.assert_close(out_c, torch.arange(128, device="cuda", dtype=torch.int32))


@triton.jit
def _load_store_boundary_kernel(src, dst, n: tl.constexpr):
    idx = tl.arange(0, 256)
    mask = idx < n
    loaded = tle.gpu.set_layout(tl.load(src + idx, mask=mask, other=0), _W64_LAYOUT_A)
    stored = tle.gpu.set_layout(loaded * 2 + 1, _W64_LAYOUT_B)
    tl.store(dst + idx, stored, mask=mask)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an HCU GPU")
def test_hcu_set_layout_load_store_boundary():
    src = torch.arange(256, device="cuda", dtype=torch.int32)
    dst = torch.full((256, ), -1, device="cuda", dtype=torch.int32)
    _load_store_boundary_kernel[(1, )](src, dst, n=197, num_warps=4)
    torch.testing.assert_close(dst[:197], src[:197] * 2 + 1)
    assert torch.all(dst[197:] == -1)


@triton.jit
def _scalar_reduction_kernel(src, dst, n: tl.constexpr, USE_SLICE: tl.constexpr):
    offs = tl.arange(0, 64)
    vals = tl.load(src + offs, mask=offs < n, other=0.0)
    if USE_SLICE:
        vals = tle.gpu.set_layout(vals, _W64_SLICE0)
    else:
        vals = tle.gpu.set_layout(vals, _W64_LAYOUT_A)
    total = tl.sum(vals, axis=0)
    res = tle.gpu.set_layout(tl.full((64, ), total, tl.float32), _W64_LAYOUT_B)
    tl.store(dst + offs, res)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an HCU GPU")
@pytest.mark.parametrize("use_slice", [False, True])
def test_hcu_set_layout_scalar_reduction(use_slice):
    src = torch.arange(64, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    _scalar_reduction_kernel[(1, )](src, dst, n=45, USE_SLICE=use_slice, num_warps=4)
    expected = torch.full_like(src, 45 * 44 / 2.0)
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)


@triton.jit
def _expand_dims_slice_axis_kernel(dst):
    idx = tle.gpu.set_layout(tl.arange(0, 4), _W64_SLICE1)
    expanded = tle.gpu.set_layout(idx[None, :], _W64_SMALL_MAT)
    tl.store(dst + expanded, expanded)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an HCU GPU")
def test_hcu_set_layout_expand_dims_other_axis():
    dst = torch.empty((1, 4), device="cuda", dtype=torch.int32)
    _expand_dims_slice_axis_kernel[(1, )](dst, num_warps=4)
    torch.testing.assert_close(dst, torch.arange(4, device="cuda", dtype=torch.int32)[None, :])


@triton.jit
def _dot_with_set_layout_kernel(a_ptr, b_ptr, c_ptr, idx_out_ptr):
    offs_m = tl.arange(0, 32)
    offs_n = tl.arange(0, 32)
    offs_k = tl.arange(0, 32)
    a = tl.load(a_ptr + offs_m[:, None] * 32 + offs_k[None, :])
    b = tl.load(b_ptr + offs_k[:, None] * 32 + offs_n[None, :])
    c = tl.dot(a, b)
    tl.store(c_ptr + offs_m[:, None] * 32 + offs_n[None, :], c)
    # Coexist with an explicit layout hint on an independent 1D index tensor.
    idx = tle.gpu.set_layout(tl.arange(0, 64), _W64_LAYOUT_A)
    tl.store(idx_out_ptr + idx, idx + 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an HCU GPU")
def test_hcu_set_layout_coexists_with_tl_dot():
    a = torch.randn((32, 32), device="cuda", dtype=torch.float16)
    b = torch.randn((32, 32), device="cuda", dtype=torch.float16)
    c = torch.empty((32, 32), device="cuda", dtype=torch.float32)
    idx_out = torch.empty((64, ), device="cuda", dtype=torch.int32)
    _dot_with_set_layout_kernel[(1, )](a, b, c, idx_out, num_warps=4)
    torch.testing.assert_close(c, a.float() @ b.float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(idx_out, torch.arange(64, device="cuda", dtype=torch.int32) + 3)


@triton.jit
def _tensor_reduction_to_matrix_kernel(src_ptr, out_ptr):
    rows = tl.arange(0, 16)[:, None]
    cols = tl.arange(0, 64)[None, :]
    vals = tl.load(src_ptr + rows * 64 + cols)
    vals = tl.reshape(vals, (4, 4, 64))
    total = tl.sum(vals, axis=2)
    total = tle.gpu.set_layout(total, _W64_SMALL_MAT)
    out_offs = tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :]
    tl.store(out_ptr + out_offs, total)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an HCU GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
def test_hcu_set_layout_tensor_reduction_to_matrix(dtype):
    src = torch.arange(16 * 64, device="cuda", dtype=dtype).reshape(16, 64)
    out = torch.empty((4, 4), device="cuda", dtype=dtype)
    _tensor_reduction_to_matrix_kernel[(1, )](src, out, num_warps=4)
    torch.testing.assert_close(out, src.sum(dim=1).reshape(4, 4).to(dtype), rtol=0, atol=0)


_W64_TRANS_DST = tl.constexpr(tle.gpu.BlockEncoding([1, 2], [8, _WARP_SIZE // 8], [4, 1], [1, 0]))


@triton.jit
def _transpose_and_reshape_layout_kernel(src_ptr, trans_out_ptr, reshape_out_ptr):
    r = tl.arange(0, 16)[:, None]
    c = tl.arange(0, 16)[None, :]
    mat = tle.gpu.set_layout(tl.load(src_ptr + r * 16 + c), _W64_MAT_A)
    tr = tle.gpu.set_layout(tl.trans(mat), _W64_TRANS_DST)
    tl.store(trans_out_ptr + r * 16 + c, tr)

    flat = tle.gpu.set_layout(tl.load(src_ptr + tl.arange(0, 256)), _W64_LAYOUT_A)
    rs = tle.gpu.set_layout(tl.reshape(flat, (16, 16)), _W64_TRANS_DST)
    tl.store(reshape_out_ptr + r * 16 + c, rs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an HCU GPU")
def test_hcu_set_layout_transpose_and_reshape():
    src = torch.arange(256, device="cuda", dtype=torch.int32).reshape(16, 16)
    trans_out = torch.empty_like(src)
    reshape_out = torch.empty_like(src)
    _transpose_and_reshape_layout_kernel[(1, )](src, trans_out, reshape_out, num_warps=4)
    torch.testing.assert_close(trans_out, src.t().contiguous())
    torch.testing.assert_close(reshape_out, src)
