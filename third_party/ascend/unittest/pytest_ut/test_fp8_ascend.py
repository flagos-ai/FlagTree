# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
import hashlib
import json
import math
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import warnings

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.ascend.utils import is_ascend_910b_arch
from triton.backends.compiler import DotSupport, GPUTarget

FP8_FORMATS = (
    tl.float8e4nv,
    tl.float8e5,
    tl.float8e4b8,
    tl.float8e5b16,
    tl.float8e4b15,
)

# (mantissa_bits, exponent_bias, special_kind, max_code)
_FP8_META = {
    tl.float8e4nv: (3, 7, "fn", 0x7E),
    tl.float8e5: (2, 15, "ieee", 0x7B),
    tl.float8e4b8: (3, 8, "fnuz", 0x7F),
    tl.float8e5b16: (2, 16, "fnuz", 0x7F),
    tl.float8e4b15: (3, 15, "none", 0x7E),
}


def _require_910b():
    arch = triton.runtime.driver.active.get_current_target().arch
    if not is_ascend_910b_arch(arch):
        pytest.skip(f"Ascend 910B/910C FP8 test skipped on {arch}")


def _ref_decode_fp8(code: int, fmt) -> float:
    m_bits, bias, kind, _ = _FP8_META[fmt]
    sign = -1.0 if (code & 0x80) else 1.0
    mag = code & 0x7F
    if kind == "none":
        mag = min(mag, 0x7E)
    elif kind == "fn" and mag == 0x7F:
        return math.copysign(math.nan, sign)
    elif kind == "ieee":
        if mag == 0x7C:
            return sign * math.inf
        if mag > 0x7C:
            return math.copysign(math.nan, sign)
    elif kind == "fnuz" and code == 0x80:
        return math.nan
    exp = mag >> m_bits
    mant = mag & ((1 << m_bits) - 1)
    if exp == 0:
        val = math.ldexp(mant / (1 << m_bits), 1 - bias)
    else:
        val = math.ldexp(1.0 + mant / (1 << m_bits), exp - bias)
    return math.copysign(val, sign)


def _ref_encode_fp8(val: float, fmt, rounding: str = "rtne") -> int:
    m_bits, bias, kind, max_code = _FP8_META[fmt]
    b64 = struct.unpack("<Q", struct.pack("<d", float(val)))[0]
    sign = (b64 >> 63) & 1
    e_in = (b64 >> 52) & 0x7FF
    m_in = b64 & ((1 << 52) - 1)
    if e_in == 0x7FF and m_in != 0:
        if kind == "fn":
            return (sign << 7) | 0x7F
        if kind == "ieee":
            return (sign << 7) | 0x7E
        if kind == "fnuz":
            return 0x80
        return 0x7E
    if e_in == 0x7FF and m_in == 0:
        return (sign << 7) | max_code
    denorm = e_in == 0
    sig = m_in if denorm else (m_in | (1 << 52))
    unbiased = -1022 if denorm else (e_in - 1023)
    exp_out = unbiased + bias
    shift = max(0, min(62, (52 - m_bits) + max(0, 1 - exp_out)))
    keep = sig >> shift
    rem = sig & ((1 << shift) - 1)
    if rounding == "rtne" and shift > 0:
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (keep & 1)):
            keep += 1
    expmant = ((exp_out << m_bits) + keep - (1 << m_bits)) if exp_out >= 1 else keep
    expmant = min(expmant, max_code)
    if kind == "fnuz" and expmant == 0:
        return 0
    return (sign << 7) | expmant


def _decode_tensor_fp32(codes_u8: torch.Tensor, fmt) -> torch.Tensor:
    flat = [_ref_decode_fp8(int(c), fmt) for c in codes_u8.reshape(-1).tolist()]
    return torch.tensor(flat, dtype=torch.float32).reshape(codes_u8.shape)


def _encode_tensor_fp8(values: torch.Tensor, fmt, rounding: str = "rtne") -> torch.Tensor:
    flat = [_ref_encode_fp8(float(v), fmt, rounding) for v in values.reshape(-1).tolist()]
    return torch.tensor(flat, dtype=torch.uint8).reshape(values.shape)


def _scale_factors_f64(scale: torch.Tensor, fast_math: bool) -> torch.Tensor:
    if scale.is_floating_point():
        return scale.double()
    if scale.dtype == torch.uint8:
        return torch.exp2(scale.double() - 127.0).masked_fill(scale == 255, float("nan"))
    values = torch.exp2(scale.double())
    return values if fast_math else values.masked_fill(scale == -1, float("nan"))


# ---------------------------------------------------------------------------
# 1. Capability Contract & Per-Arch Metadata
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ["Ascend910B4", "Ascend910_9391"])
def test_capability_contract_910b_910c(arch):
    backend = AscendBackend(GPUTarget("npu", arch, 0))
    opts = backend.parse_options({})
    expected_fp8 = ("fp8e4nv", "fp8e5", "fp8e4b8", "fp8e5b16", "fp8e4b15")
    assert opts.supported_fp8_dtypes == expected_fp8
    assert opts.supported_fp8_storage_dtypes == expected_fp8
    assert opts.supported_fp8_cast_dtypes == expected_fp8
    assert opts.custom_cast_fp8_dtypes == expected_fp8
    assert opts.deprecated_fp8_dot_operand_dtypes == ("fp8e4b8", "fp8e5b16", "fp8e4b15")
    assert all(dt in opts.descriptor_dtypes for dt in expected_fp8)

    for a_dt in ("fp8e4nv", "fp8e5"):
        for b_dt in ("fp8e4nv", "fp8e5"):
            cap_f32 = backend.resolve_dot(a_dt, b_dt, "fp32", 16, 16, 32)
            assert cap_f32.supported and not cap_f32.native
            assert cap_f32.support is DotSupport.NON_NATIVE
            assert "native=false" in (cap_f32.diag or "")
            cap_f16 = backend.resolve_dot(a_dt, b_dt, "fp16", 16, 16, 32)
            assert cap_f16.supported and not cap_f16.native
            cap_bf16 = backend.resolve_dot(a_dt, b_dt, "bf16", 16, 16, 32)
            assert not cap_bf16.supported and cap_bf16.support is DotSupport.UNSUPPORTED

    assert backend.resolve_dot("int8", "int8", "int32", 16, 16, 32).native
    bad_acc = backend.resolve_dot("int8", "int8", "fp32", 16, 16, 32)
    assert not bad_acc.supported and "int32" in bad_acc.diag
    assert backend.resolve_dot("fp16", "fp16", "fp32", 16, 16, 32).native
    assert not backend.resolve_dot("fp64", "fp64", "fp64", 16, 16, 32).supported
    assert not backend.resolve_dot("uint8", "uint8", "int32", 16, 16, 32).supported

    for lf in ("e4m3", "e5m2"):
        for rf in ("e4m3", "e5m2", "fp16", "bf16"):
            cap = backend.resolve_dot_scaled(lf, rf)
            assert cap.supported and not cap.native
            assert "native=false" in (cap.diag or "")
    assert backend.resolve_dot_scaled("fp16", "fp16").supported
    assert backend.resolve_dot_scaled("bf16", "bf16").supported
    assert not backend.resolve_dot_scaled("fp16", "bf16").supported
    assert not backend.resolve_dot_scaled("bf16", "fp16").supported
    cap_int4 = backend.resolve_dot_scaled("int4", "int4")
    assert not cap_int4.supported and "unpack packed INT4" in (cap_int4.diag or "")


def test_capability_contract_950():
    backend = AscendBackend(GPUTarget("npu", "Ascend910_9579", 0))
    opts = backend.parse_options({})
    assert opts.supported_fp8_dtypes == ("fp8e5", "fp8e4nv")
    assert opts.custom_cast_fp8_dtypes == ()
    assert opts.deprecated_fp8_dot_operand_dtypes == ()
    assert backend.resolve_dot("int8", "int8", "int32", 16, 16, 32).native
    assert backend.resolve_dot("fp8e4nv", "fp8e5", "fp32", 16, 16, 32).native
    assert backend.resolve_dot_scaled("e4m3", "e5m2").native
    for lhs, rhs in (("e2m1", "e4m3"), ("e5m2", "fp16"), ("bf16", "fp16")):
        assert not backend.resolve_dot_scaled(lhs, rhs).supported
        assert not backend.resolve_dot_scaled(rhs, lhs).supported


@pytest.mark.parametrize("arch", ["Ascend310B4", ""])
def test_unknown_target_rejects_int8_fp8_and_scaled_dot(arch):
    backend = AscendBackend(GPUTarget("npu", arch, 0))
    assert not backend.resolve_dot("int8", "int8", "int32", 16, 16, 32).supported
    assert not backend.resolve_dot("fp8e4nv", "fp8e5", "fp32", 16, 16, 32).supported
    for fmt in ("e4m3", "e5m2", "e2m1", "fp16", "bf16", "int8"):
        assert not backend.resolve_dot_scaled(fmt, fmt).supported


@pytest.mark.parametrize("arch", ["Ascend910B4", "Ascend910_9391", "Ascend950PR_9579"])
def test_int8_dot_dimensions(arch):
    backend = AscendBackend(GPUTarget("npu", arch, 0))
    assert backend.resolve_dot("int8", "int8", "int32", None, None, None).native
    for dims in ((0, -1, 0), (0, 16, 32), (16, -1, 32), (16, 16, 0)):
        assert backend.resolve_dot("int8", "int8", "int32", *dims).support is DotSupport.UNSUPPORTED


# ---------------------------------------------------------------------------
# 2. Storage, Tensor Descriptors & Structural Ops (All 5 FP8 Formats)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", FP8_FORMATS, ids=str)
def test_fp8_pointer_roundtrip(fmt):
    _require_910b()

    @triton.jit
    def copy(src, dst):
        p = src.to(tl.int64).to(src.dtype)
        i = tl.arange(0, 256)
        tl.store(dst + i, tl.load(p + i))

    codes = torch.arange(256).to(torch.uint8)
    out = torch.empty_like(codes, device="npu")
    copy[(1, )](triton.reinterpret(codes.npu(), fmt), triton.reinterpret(out, fmt))
    assert torch.equal(out.cpu(), codes)


@triton.jit
def _fp8_descriptor_copy_2d(src_ptr, dst_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr, PAD: tl.constexpr):
    in_desc = tl.make_tensor_descriptor(src_ptr, shape=[M, N], strides=[N, 1], block_shape=[BM, BN], padding_option=PAD)
    out_desc = tl.make_tensor_descriptor(dst_ptr, shape=[BM, BN], strides=[BN, 1], block_shape=[BM, BN],
                                         padding_option="zero")
    tile = in_desc.load([0, 0])
    out_desc.store([0, 0], tile)


@triton.jit
def _fp8_descriptor_copy_3d(src_ptr, dst_ptr, B, M, N, BB: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    in_desc = tl.make_tensor_descriptor(src_ptr, shape=[B, M, N], strides=[M * N, N, 1], block_shape=[BB, BM, BN],
                                        padding_option="zero")
    out_desc = tl.make_tensor_descriptor(dst_ptr, shape=[BB, BM, BN], strides=[BM * BN, BN, 1],
                                         block_shape=[BB, BM, BN], padding_option="zero")
    out_desc.store([0, 0, 0], in_desc.load([0, 0, 0]))


@pytest.mark.parametrize("fmt", FP8_FORMATS, ids=str)
@pytest.mark.parametrize("pad", ["zero", "nan"])
def test_fp8_tensor_descriptor_2d(fmt, pad):
    _require_910b()
    m, n, bm, bn = 10, 20, 16, 32
    raw = torch.arange(m * n, dtype=torch.int32).remainder(256).to(torch.uint8).reshape(m, n)
    out = torch.full((bm, bn), 0x55, dtype=torch.uint8, device="npu")
    src_arg = triton.reinterpret(raw.npu(), fmt)
    dst_arg = triton.reinterpret(out, fmt)
    if pad == "nan" and fmt == tl.float8e4b15:
        with pytest.raises(triton.CompilationError) as exc:
            _fp8_descriptor_copy_2d.warmup(src_arg, dst_arg, m, n, bm, bn, pad, grid=(1, ))
        assert "fp8e4b15 has no NaN encoding" in f"{exc.value} {exc.value.__cause__}"
        return
    _fp8_descriptor_copy_2d[(1, )](src_arg, dst_arg, m, n, bm, bn, pad)
    got = out.cpu()
    assert torch.equal(got[:m, :n], raw)
    expected_pad = 0 if pad == "zero" else {
        tl.float8e4nv: 0x7F,
        tl.float8e5: 0x7E,
        tl.float8e4b8: 0x80,
        tl.float8e5b16: 0x80,
    }[fmt]
    assert torch.all(got[m:, :] == expected_pad)
    assert torch.all(got[:, n:] == expected_pad)


def test_fp8_tensor_descriptor_3d():
    _require_910b()
    b, m, n = 2, 6, 20
    bb, bm, bn = 2, 8, 32
    raw = torch.arange(b * m * n, dtype=torch.int32).remainder(256).to(torch.uint8).reshape(b, m, n)
    out = torch.full((bb, bm, bn), 0x55, dtype=torch.uint8, device="npu")
    _fp8_descriptor_copy_3d[(1, )](triton.reinterpret(raw.npu(), tl.float8e4nv), triton.reinterpret(out, tl.float8e4nv),
                                   b, m, n, bb, bm, bn)
    got = out.cpu()
    assert torch.equal(got[:b, :m, :n], raw)
    assert torch.all(got[:, m:, :] == 0)
    assert torch.all(got[:, :, n:] == 0)


@triton.jit
def _fp8_block_ptr_copy_2d(src_ptr, dst_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr, PAD: tl.constexpr):
    in_bp = tl.make_block_ptr(src_ptr, shape=(M, N), strides=(N, 1), offsets=(0, 0), block_shape=(BM, BN), order=(1, 0))
    out_bp = tl.make_block_ptr(dst_ptr, shape=(BM, BN), strides=(BN, 1), offsets=(0, 0), block_shape=(BM, BN),
                               order=(1, 0))
    tile = tl.load(in_bp, boundary_check=(0, 1), padding_option=PAD)
    tl.store(out_bp, tile, boundary_check=(0, 1))


@pytest.mark.parametrize("fmt", [tl.float8e4nv, tl.float8e5, tl.float8e4b8], ids=str)
@pytest.mark.parametrize("pad", ["zero", "nan"])
def test_fp8_make_block_ptr_2d(fmt, pad):
    _require_910b()
    m, n, bm, bn = 9, 13, 16, 16
    raw = torch.arange(m * n, dtype=torch.int32).remainder(256).to(torch.uint8).reshape(m, n)
    out = torch.full((bm, bn), 0x55, dtype=torch.uint8, device="npu")
    _fp8_block_ptr_copy_2d[(1, )](triton.reinterpret(raw.npu(), fmt), triton.reinterpret(out, fmt), m, n, bm, bn, pad)
    got = out.cpu()
    assert torch.equal(got[:m, :n], raw)
    expected_pad = 0 if pad == "zero" else {tl.float8e4nv: 0x7F, tl.float8e5: 0x7E, tl.float8e4b8: 0x80}[fmt]
    assert torch.all(got[m:, :] == expected_pad)
    assert torch.all(got[:, n:] == expected_pad)


@triton.jit
def _fp8_structural_kernel(a_ptr, b_ptr, cond_ptr, out_trans_ptr, out_where_ptr, out_loop_ptr, out_cat_ptr,
                           out_split0_ptr, out_split1_ptr, out_full_ptr, steps):
    r = tl.arange(0, 8)
    c = tl.arange(0, 16)
    a = tl.load(a_ptr + r[:, None] * 16 + c[None, :])
    b = tl.load(b_ptr + r[:, None] * 16 + c[None, :])
    cond = tl.load(cond_ptr + r[:, None] * 16 + c[None, :]) != 0

    # trans + reshape
    t = tl.trans(a)
    tl.store(out_trans_ptr + c[:, None] * 8 + r[None, :], t)

    # where (arith.select)
    w = tl.where(cond, a, b)
    tl.store(out_where_ptr + r[:, None] * 16 + c[None, :], w)

    # scf.for loop-carried FP8 + tl.full
    acc = tl.full((8, 16), 1.0, a.dtype)
    for i in range(0, steps):
        step_mask = ((r[:, None] + c[None, :] + i) & 1) == 0
        acc = tl.where(step_mask, a, acc)
    tl.store(out_loop_ptr + r[:, None] * 16 + c[None, :], acc)

    # cat / join / split on 1D
    v0 = tl.load(a_ptr + tl.arange(0, 16))
    v1 = tl.load(b_ptr + tl.arange(0, 16))
    cat_v = tl.cat(v0, v1, can_reorder=True)
    tl.store(out_cat_ptr + tl.arange(0, 32), cat_v)
    j = tl.join(v0, v1)
    s0, s1 = tl.split(j)
    tl.store(out_split0_ptr + tl.arange(0, 16), s0)
    tl.store(out_split1_ptr + tl.arange(0, 16), s1)

    # tl.full constant
    tl.store(out_full_ptr + tl.arange(0, 16), tl.full((16, ), -0.5, a.dtype))


@triton.jit
def _fp8_gather_kernel(src_ptr, idx_ptr, out_ptr):
    i = tl.arange(0, 16)
    v = tl.load(src_ptr + i)
    idx = tl.load(idx_ptr + i)
    tl.store(out_ptr + i, tl.gather(v, idx, axis=0))


@pytest.mark.parametrize("fmt", FP8_FORMATS, ids=str)
def test_fp8_structural_and_scf_ops(fmt):
    _require_910b()
    a = torch.arange(128, dtype=torch.int32).to(torch.uint8).reshape(8, 16)
    b = (torch.arange(128, dtype=torch.int32) + 128).to(torch.uint8).reshape(8, 16)
    cond = ((torch.arange(128, dtype=torch.int32) % 3) == 0).to(torch.int8).reshape(8, 16)
    idx = torch.arange(15, -1, -1, dtype=torch.int32)

    out_trans = torch.empty((16, 8), dtype=torch.uint8, device="npu")
    out_where = torch.empty((8, 16), dtype=torch.uint8, device="npu")
    out_loop = torch.empty((8, 16), dtype=torch.uint8, device="npu")
    out_cat = torch.empty((32, ), dtype=torch.uint8, device="npu")
    out_split0 = torch.empty((16, ), dtype=torch.uint8, device="npu")
    out_split1 = torch.empty((16, ), dtype=torch.uint8, device="npu")
    out_gather = torch.empty((16, ), dtype=torch.uint8, device="npu")
    out_full = torch.empty((16, ), dtype=torch.uint8, device="npu")

    _fp8_structural_kernel[(1, )](
        triton.reinterpret(a.npu(), fmt),
        triton.reinterpret(b.npu(), fmt),
        cond.npu(),
        triton.reinterpret(out_trans, fmt),
        triton.reinterpret(out_where, fmt),
        triton.reinterpret(out_loop, fmt),
        triton.reinterpret(out_cat, fmt),
        triton.reinterpret(out_split0, fmt),
        triton.reinterpret(out_split1, fmt),
        triton.reinterpret(out_full, fmt),
        1,
    )
    _fp8_gather_kernel[(1, )](
        triton.reinterpret(a.npu(), fmt),
        idx.npu(),
        triton.reinterpret(out_gather, fmt),
    )
    assert torch.equal(out_trans.cpu(), a.T.contiguous())
    assert torch.equal(out_where.cpu(), torch.where(cond != 0, a, b))
    rr = torch.arange(8)[:, None]
    cc = torch.arange(16)[None, :]
    expected_loop_1 = torch.where(((rr + cc) & 1) == 0, a,
                                  torch.full((8, 16), _ref_encode_fp8(1.0, fmt), dtype=torch.uint8))
    assert torch.equal(out_loop.cpu(), expected_loop_1)
    assert torch.equal(out_cat.cpu(), torch.cat([a.reshape(-1)[:16], b.reshape(-1)[:16]]))
    assert torch.equal(out_split0.cpu(), a.reshape(-1)[:16])
    assert torch.equal(out_split1.cpu(), b.reshape(-1)[:16])
    assert torch.equal(out_gather.cpu(), a.reshape(-1)[:16].flip(0))
    assert out_full.cpu().tolist() == [_ref_encode_fp8(-0.5, fmt)] * 16

    # Re-launch the same compiled kernel with steps=2 to verify cross-iteration FP8 carry.
    _fp8_structural_kernel[(1, )](
        triton.reinterpret(a.npu(), fmt),
        triton.reinterpret(b.npu(), fmt),
        cond.npu(),
        triton.reinterpret(out_trans, fmt),
        triton.reinterpret(out_where, fmt),
        triton.reinterpret(out_loop, fmt),
        triton.reinterpret(out_cat, fmt),
        triton.reinterpret(out_split0, fmt),
        triton.reinterpret(out_split1, fmt),
        triton.reinterpret(out_full, fmt),
        2,
    )
    assert torch.equal(out_loop.cpu(), a)


@triton.jit
def _fp8_indexed_mem_ops(src_ptr, idx_ptr, out_gather_ptr, out_scatter_ptr, out_put_ptr):
    r = tl.arange(0, 4)[:, None]
    c = tl.arange(0, 4)[None, :]
    idx = tl.load(idx_ptr + r * 4 + c)
    gathered = al.gather_out_to_ub(src_ptr, idx, index_boundary=8, dim=0, src_stride=(4, 1), end_offset=(4, 4),
                                   start_offset=(0, 0), other=0.0)
    tl.store(out_gather_ptr + r * 4 + c, gathered)
    al.scatter_ub_to_out(out_scatter_ptr, gathered, idx, index_boundary=8, dim=0, dst_stride=(4, 1), end_offset=(4, 4),
                         start_offset=(0, 0))
    row_idx = tl.load(idx_ptr + tl.arange(0, 4) * 4)
    al.index_put(out_put_ptr, row_idx, gathered, dim=0, index_boundary=8, end_offset=(4, 4), start_offset=(0, 0),
                 dst_stride=(4, 1))


def test_fp8_extension_indexed_mem_ops():
    _require_910b()
    src = torch.arange(32, dtype=torch.int32).to(torch.uint8).reshape(8, 4)
    idx = torch.tensor([[7, 6, 5, 4], [3, 2, 1, 0], [1, 3, 5, 7], [0, 2, 4, 6]], dtype=torch.int32)
    out_gather = torch.zeros((4, 4), dtype=torch.uint8, device="npu")
    out_scatter = torch.zeros((8, 4), dtype=torch.uint8, device="npu")
    out_put = torch.zeros((8, 4), dtype=torch.uint8, device="npu")
    _fp8_indexed_mem_ops[(1, )](
        triton.reinterpret(src.npu(), tl.float8e4nv),
        idx.npu(),
        triton.reinterpret(out_gather, tl.float8e4nv),
        triton.reinterpret(out_scatter, tl.float8e4nv),
        triton.reinterpret(out_put, tl.float8e4nv),
    )
    expected_gather = torch.gather(src, 0, idx.long())
    assert torch.equal(out_gather.cpu(), expected_gather)
    expected_scatter = torch.zeros((8, 4), dtype=torch.uint8)
    expected_scatter.scatter_(0, idx.long(), expected_gather)
    assert torch.equal(out_scatter.cpu(), expected_scatter)
    expected_put = torch.zeros((8, 4), dtype=torch.uint8)
    for r_i, dst_row in enumerate(idx[:, 0].tolist()):
        expected_put[dst_row] = expected_gather[r_i]
    assert torch.equal(out_put.cpu(), expected_put)


# ---------------------------------------------------------------------------
# 3. Exhaustive Vectorized Software FP8 Casts & Vectorization Guardrail
# ---------------------------------------------------------------------------


@triton.jit
def _cast_kernel(src_ptr, dst_ptr, n, BLOCK: tl.constexpr, ROUNDING: tl.constexpr, USE_EXT: tl.constexpr,
                 SCALAR: tl.constexpr, SATURATE: tl.constexpr):
    i = tl.program_id(0) if SCALAR else tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    x = tl.load(src_ptr + i, mask=mask)
    dst_ty: tl.constexpr = dst_ptr.dtype.element_ty
    overflow: tl.constexpr = "saturate" if SATURATE else None
    if USE_EXT:
        y = al.cast(x, dst_ty, fp_downcast_rounding=ROUNDING, overflow_mode=overflow)
    else:
        y = x.to(dst_ty, fp_downcast_rounding=ROUNDING, overflow_mode=overflow)
    tl.store(dst_ptr + i, y, mask=mask)


@pytest.mark.parametrize("fmt", FP8_FORMATS, ids=str)
@pytest.mark.parametrize("dst_torch", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("use_ext", [False, True])
def test_fp8_upcast_exhaustive_256(fmt, dst_torch, use_ext):
    _require_910b()
    codes = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    out = torch.empty(256, dtype=dst_torch, device="npu")
    compiled = _cast_kernel[(1, )](triton.reinterpret(codes.npu(), fmt), out, 256, 256, None, use_ext, False, False)
    if not use_ext:
        ir = compiled.asm["ttir"]
        assert "tt.fp_to_fp" not in ir
        assert "scf.for" not in ir
    got = out.cpu()
    ref_f64 = torch.tensor([_ref_decode_fp8(c, fmt) for c in range(256)], dtype=torch.float64)
    ref = ref_f64.to(dst_torch)
    nan_mask = torch.isnan(ref)
    assert torch.equal(torch.isnan(got), nan_mask)
    valid = ~nan_mask
    assert torch.equal(got[valid], ref[valid])
    zero_mask = valid & (ref == 0)
    assert torch.equal(torch.signbit(got[zero_mask]), torch.signbit(ref[zero_mask]))


@pytest.mark.parametrize("fmt", FP8_FORMATS, ids=str)
@pytest.mark.parametrize("src_torch", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rounding", ["rtne", "rtz"])
def test_fp16_bf16_downcast_exhaustive_65536(fmt, src_torch, rounding):
    _require_910b()
    bits16 = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    src = bits16.view(src_torch)
    out = torch.empty(65536, dtype=torch.uint8, device="npu")
    compiled = _cast_kernel[(65536 // 256, )](src.npu(), triton.reinterpret(out, fmt), 65536, 256, rounding, False,
                                              False, False)
    assert "scf.for" not in compiled.asm["ttir"]
    expected = _encode_tensor_fp8(src.double(), fmt, rounding)
    assert torch.equal(out.cpu(), expected)


@pytest.mark.parametrize("fmt", FP8_FORMATS, ids=str)
@pytest.mark.parametrize("src_torch", [torch.float32, torch.float64])
@pytest.mark.parametrize("rounding", ["rtne", "rtz"])
@pytest.mark.parametrize("scalar", [False, True])
def test_fp32_fp64_downcast_rto_traps(fmt, src_torch, rounding, scalar):
    _require_910b()
    vals = sorted({abs(_ref_decode_fp8(c, fmt)) for c in range(128) if math.isfinite(_ref_decode_fp8(c, fmt))})
    pts = [0.0, -0.0, math.inf, -math.inf, math.nan, -math.nan, 1e38, -1e38, 2**-126, -2**-126]
    if src_torch == torch.float64:
        pts.extend([1e300, -1e300, 1e-300, -1e-300, 2**-1074, -2**-1074])
    for v in vals:
        for sgn in (1.0, -1.0):
            x = sgn * v
            pts.extend([x, math.nextafter(x, math.inf), math.nextafter(x, -math.inf)])
    for a, b in zip(vals, vals[1:]):
        mid = 0.5 * (a + b)
        for sgn in (1.0, -1.0):
            m = sgn * mid
            pts.extend([m, math.nextafter(m, math.inf), math.nextafter(m, -math.inf)])
    src = torch.tensor(pts, dtype=src_torch)
    expected = _encode_tensor_fp8(src.double(), fmt, rounding)
    out = torch.empty(src.numel(), dtype=torch.uint8, device="npu")
    block = 1 if scalar else 256
    _cast_kernel[(triton.cdiv(src.numel(), block), )](src.npu(), triton.reinterpret(out, fmt), src.numel(), block,
                                                      rounding, False, scalar, False)
    assert torch.equal(out.cpu(), expected)


@pytest.mark.parametrize("src_fmt", FP8_FORMATS, ids=str)
@pytest.mark.parametrize("dst_fmt", FP8_FORMATS, ids=str)
def test_fp8_cross_format_5x5(src_fmt, dst_fmt):
    _require_910b()
    codes = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    out = torch.empty(256, dtype=torch.uint8, device="npu")
    _cast_kernel[(1, )](triton.reinterpret(codes.npu(), src_fmt), triton.reinterpret(out, dst_fmt), 256, 256, None,
                        False, False, False)
    if src_fmt == dst_fmt:
        expected = codes
    else:
        expected = torch.tensor([_ref_encode_fp8(_ref_decode_fp8(c, src_fmt), dst_fmt, "rtne") for c in range(256)],
                                dtype=torch.uint8)
    assert torch.equal(out.cpu(), expected)


@pytest.mark.parametrize("fmt,max_finite", [(tl.float8e4nv, 448.0), (tl.float8e5, 57344.0)], ids=["e4nv", "e5"])
def test_fp8_quant_dequant_satfinite(fmt, max_finite):
    """Matches 01-fp8 tutorial quantize/dequantize satfinite clamping contract."""
    _require_910b()

    @triton.jit
    def _quant_dequant(x_ptr, y_ptr, n, BLOCK: tl.constexpr, FP8_TY: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        y = x.to(FP8_TY).to(tl.float32)
        tl.store(y_ptr + offs, y, mask=mask)

    src = torch.tensor([-1e6, -max_finite, -1.5, -0.0, 0.0, 1.5, max_finite, 1e6], dtype=torch.float32)
    out = torch.empty_like(src, device="npu")
    _quant_dequant[(1, )](src.npu(), out, src.numel(), 32, fmt)
    expected = torch.tensor([-max_finite, -max_finite, -1.5, -0.0, 0.0, 1.5, max_finite, max_finite],
                            dtype=torch.float32)
    got = out.cpu()
    assert torch.equal(got, expected)
    assert torch.equal(torch.signbit(got), torch.signbit(expected))


@pytest.mark.parametrize("fmt", [tl.float8e4nv, tl.float8e5, tl.float8e4b8], ids=str)
@pytest.mark.parametrize("int_name,tl_int,np_int,buf_torch,info_min,info_max", [
    ("bool", tl.int1, np.bool_, torch.bool, 0, 1),
    ("uint8", tl.uint8, np.uint8, torch.uint8, 0, 255),
    ("int8", tl.int8, np.int8, torch.int8, -128, 127),
    ("int16", tl.int16, np.int16, torch.int16, -32768, 32767),
    ("uint16", tl.uint16, np.uint16, torch.int16, 0, 65535),
    ("int32", tl.int32, np.int32, torch.int32, -(2**31), 2**31 - 1),
    ("uint32", tl.uint32, np.uint32, torch.int32, 0, 2**32 - 1),
    ("int64", tl.int64, np.int64, torch.int64, -(2**63), 2**63 - 1),
    ("uint64", tl.uint64, np.uint64, torch.int64, 0, 2**64 - 1),
])
def test_int_fp8_roundtrip(fmt, int_name, tl_int, np_int, buf_torch, info_min, info_max):
    _require_910b()
    if int_name == "bool":
        src_np = np.array([False, True] * 16, dtype=np.bool_)
    elif int_name == "uint8":
        src_np = np.arange(256, dtype=np.uint8)
    elif int_name == "int8":
        src_np = np.arange(-128, 128, dtype=np.int8)
    elif int_name == "uint16":
        src_np = np.array([0, 1, 2, 127, 128, 255, 448, 32767, 32768, 57344, 60000, 65535], dtype=np.uint16)
    elif int_name == "int16":
        src_np = np.array([-32768, -448, -128, -1, 0, 1, 127, 448, 32767], dtype=np.int16)
    elif int_name == "uint32":
        src_np = np.array([0, 1, 448, 57344, 65535, 65536, 2**31 - 1, 2**31, 2**32 - 1], dtype=np.uint32)
    elif int_name == "int32":
        src_np = np.array([-(2**31), -65536, -57344, -448, -1, 0, 1, 448, 57344, 65536, 2**31 - 1], dtype=np.int32)
    elif int_name == "uint64":
        src_np = np.array([0, 1, 448, 57344, 65536, 2**63, 2**64 - 1], dtype=np.uint64)
    else:
        src_np = np.array([-(2**63), -65536, -448, -1, 0, 1, 448, 65536, 2**63 - 1], dtype=np.int64)

    need_reinterpret = int_name in ("uint16", "uint32", "uint64")
    src_buf = torch.from_numpy(src_np.view(np.dtype(f"int{src_np.dtype.itemsize * 8}")) if need_reinterpret else src_np)
    src_arg = triton.reinterpret(src_buf.npu(), tl_int) if need_reinterpret else src_buf.npu()

    # int -> fp8
    fp8_out = torch.empty(src_np.size, dtype=torch.uint8, device="npu")
    compiled = _cast_kernel[(1, )](src_arg, triton.reinterpret(fp8_out, fmt), src_np.size, 256, None, False, False,
                                   False)
    assert "scf.for" not in compiled.asm["ttir"]
    expected_fp8 = torch.tensor([_ref_encode_fp8(float(v), fmt, "rtne") for v in src_np.tolist()], dtype=torch.uint8)
    assert torch.equal(fp8_out.cpu(), expected_fp8)

    # fp8 -> int (all 256 encodings, saturating for non-bool to test full range cleanly)
    codes = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    int_buf = torch.empty(256, dtype=buf_torch, device="npu")
    int_arg = triton.reinterpret(int_buf, tl_int) if need_reinterpret else int_buf
    sat = int_name != "bool"
    _cast_kernel[(1, )](triton.reinterpret(codes.npu(), fmt), int_arg, 256, 256, None, False, False, sat)
    got_np = int_buf.cpu().numpy()
    if need_reinterpret:
        got_np = got_np.view(np_int)
    if int_name == "bool":
        kind = _FP8_META[fmt][2]
        expected = [(c != 0) if kind == "fnuz" else ((c & 0x7F) != 0) for c in range(256)]
        assert got_np.tolist() == expected
    else:
        expected_vals = []
        for c in range(256):
            v = _ref_decode_fp8(c, fmt)
            if math.isnan(v):
                expected_vals.append(0)
            elif math.isinf(v):
                expected_vals.append(info_max if v > 0 else info_min)
            else:
                expected_vals.append(max(info_min, min(info_max, int(math.trunc(v)))))
        assert got_np.tolist() == expected_vals


# ---------------------------------------------------------------------------
# 4. Sign-Bit Ops & Clean Error Diagnostics
# ---------------------------------------------------------------------------


@triton.jit
def _fp8_abs_neg_kernel(src_ptr, abs_ptr, neg_ptr):
    i = tl.arange(0, 256)
    x = tl.load(src_ptr + i)
    tl.store(abs_ptr + i, tl.abs(x))
    tl.store(neg_ptr + i, -x)


@pytest.mark.parametrize("fmt", FP8_FORMATS, ids=str)
def test_fp8_abs_and_neg(fmt):
    _require_910b()
    codes = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    out_abs = torch.empty(256, dtype=torch.uint8, device="npu")
    out_neg = torch.empty(256, dtype=torch.uint8, device="npu")
    _fp8_abs_neg_kernel[(1, )](
        triton.reinterpret(codes.npu(), fmt),
        triton.reinterpret(out_abs, fmt),
        triton.reinterpret(out_neg, fmt),
    )
    fnuz = fmt in (tl.float8e4b8, tl.float8e5b16)
    expected_abs = [c if (fnuz and c == 0x80) else (c & 0x7F) for c in range(256)]
    expected_neg = [c if (fnuz and (c & 0x7F) == 0) else (c ^ 0x80) for c in range(256)]
    assert out_abs.cpu().tolist() == expected_abs
    assert out_neg.cpu().tolist() == expected_neg


@pytest.mark.parametrize("op_kind", ["add", "mul", "lt", "exp", "ceil", "fma", "sort"])
def test_fp8_unsupported_ops_clean_errors(op_kind):
    _require_910b()

    @triton.jit
    def _bad_op_kernel(x_ptr, y_ptr, OP: tl.constexpr):
        i = tl.arange(0, 32)
        x = tl.load(x_ptr + i)
        if OP == "add":
            r = x + x
        elif OP == "mul":
            r = x * x
        elif OP == "lt":
            r = x < x
        elif OP == "exp":
            r = tl.exp(x)
        elif OP == "ceil":
            r = tl.ceil(x)
        elif OP == "fma":
            r = tl.fma(x, x, x)
        else:
            r = al.sort(x)
        tl.store(y_ptr + i, r)

    x = torch.zeros(32, dtype=torch.uint8, device="npu")
    y = torch.zeros(32, dtype=torch.uint8, device="npu")
    with pytest.raises(triton.CompilationError) as exc:
        _bad_op_kernel.warmup(triton.reinterpret(x, tl.float8e4nv), triton.reinterpret(y, tl.float8e4nv), op_kind,
                              grid=(1, ))
    msg = f"{exc.value} {exc.value.__cause__}"
    assert ("not supported on Ascend" in msg) or ("only supports" in msg)


# ---------------------------------------------------------------------------
# 5. Matrix Ops: tl.dot & tl.dot_scaled (MXFP8)
# ---------------------------------------------------------------------------


@triton.jit
def _fp8_dot_2d(a_ptr, b_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, OUT_DTYPE: tl.constexpr):
    i, j, k = tl.arange(0, M), tl.arange(0, N), tl.arange(0, K)
    a = tl.load(a_ptr + i[:, None] * K + k[None, :])
    b = tl.load(b_ptr + k[:, None] * N + j[None, :])
    c = tl.dot(a, b, out_dtype=OUT_DTYPE)
    tl.store(c_ptr + i[:, None] * N + j[None, :], c)


@triton.jit
def _fp8_dot_3d(a_ptr, b_ptr, c_ptr, BS: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                OUT_DTYPE: tl.constexpr):
    bi, i, j, k = tl.arange(0, BS), tl.arange(0, M), tl.arange(0, N), tl.arange(0, K)
    a = tl.load(a_ptr + bi[:, None, None] * (M * K) + i[None, :, None] * K + k[None, None, :])
    b = tl.load(b_ptr + bi[:, None, None] * (K * N) + k[None, :, None] * N + j[None, None, :])
    c = tl.dot(a, b, out_dtype=OUT_DTYPE)
    tl.store(c_ptr + bi[:, None, None] * (M * N) + i[None, :, None] * N + j[None, None, :], c)


@pytest.mark.parametrize("lhs_fmt", [tl.float8e4nv, tl.float8e5], ids=str)
@pytest.mark.parametrize("rhs_fmt", [tl.float8e4nv, tl.float8e5], ids=str)
@pytest.mark.parametrize("out_dtype,out_torch", [(tl.float32, torch.float32), (tl.float16, torch.float16)])
@pytest.mark.parametrize("batched", [False, True])
def test_fp8_dot_ocp(tmp_path, monkeypatch, lhs_fmt, rhs_fmt, out_dtype, out_torch, batched):
    _require_910b()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    rng = torch.Generator().manual_seed(42)
    m, n, k = 32, 32, 64
    shape_a = (2, m, k) if batched else (m, k)
    shape_b = (2, k, n) if batched else (k, n)
    shape_c = (2, m, n) if batched else (m, n)
    a_f = (torch.randn(shape_a, generator=rng) * 0.5)
    b_f = (torch.randn(shape_b, generator=rng) * 0.5)
    a_u8 = _encode_tensor_fp8(a_f, lhs_fmt)
    b_u8 = _encode_tensor_fp8(b_f, rhs_fmt)
    # Inject E5M2 subnormals (0x01 = 2^-16) to confirm zero Cube FP16 DAZ.
    if lhs_fmt == tl.float8e5:
        a_u8[..., 0] = 0x01
    out = torch.empty(shape_c, dtype=out_torch, device="npu")
    kernel = _fp8_dot_3d if batched else _fp8_dot_2d
    kernel.device_caches.clear()
    with pytest.warns(UserWarning, match=r"tl\.dot:.*native=false"):
        if batched:
            kernel[(1, )](triton.reinterpret(a_u8.npu(), lhs_fmt), triton.reinterpret(b_u8.npu(), rhs_fmt), out, 2, m,
                          n, k, out_dtype)
        else:
            kernel[(1, )](triton.reinterpret(a_u8.npu(), lhs_fmt), triton.reinterpret(b_u8.npu(), rhs_fmt), out, m, n,
                          k, out_dtype)
    a_ref = _decode_tensor_fp32(a_u8, lhs_fmt)
    b_ref = _decode_tensor_fp32(b_u8, rhs_fmt)
    ref = (torch.bmm(a_ref, b_ref) if batched else (a_ref @ b_ref)).to(out_torch)
    tol = (1e-2, 1e-2) if out_torch == torch.float16 else (1e-3, 1e-3)
    torch.testing.assert_close(out.cpu(), ref, atol=tol[0], rtol=tol[1])


@pytest.mark.parametrize("bad_out,bad_torch", [(tl.bfloat16, torch.bfloat16), (tl.int32, torch.int32)])
def test_fp8_dot_invalid_out_dtype(bad_out, bad_torch):
    _require_910b()
    a = torch.zeros((16, 32), dtype=torch.uint8, device="npu")
    b = torch.zeros((32, 16), dtype=torch.uint8, device="npu")
    c = torch.zeros((16, 16), dtype=bad_torch, device="npu")
    with pytest.raises(triton.CompilationError):
        _fp8_dot_2d.warmup(triton.reinterpret(a, tl.float8e4nv), triton.reinterpret(b, tl.float8e4nv), c, 16, 16, 32,
                           bad_out, grid=(1, ))


@pytest.mark.parametrize("fmt", [tl.float8e4b8, tl.float8e5b16, tl.float8e4b15], ids=str)
def test_fp8_dot_deprecated_formats_warn(tmp_path, monkeypatch, fmt):
    _require_910b()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    a_u8 = _encode_tensor_fp8(torch.full((16, 32), 0.5), fmt)
    b_u8 = _encode_tensor_fp8(torch.full((32, 16), 0.5), fmt)
    out = torch.empty((16, 16), dtype=torch.float32, device="npu")
    _fp8_dot_2d.device_caches.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _fp8_dot_2d[(1, )](triton.reinterpret(a_u8.npu(), fmt), triton.reinterpret(b_u8.npu(), fmt), out, 16, 16, 32,
                           tl.float32)
    messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    assert len(messages) == 1 and "native=false" in messages[0]
    ref = _decode_tensor_fp32(a_u8, fmt) @ _decode_tensor_fp32(b_u8, fmt)
    torch.testing.assert_close(out.cpu(), ref, atol=1e-3, rtol=1e-3)


@triton.jit
def _mxfp8_dot_scaled(a_ptr, b_ptr, sa_ptr, sb_ptr, acc_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                      LFMT: tl.constexpr, RFMT: tl.constexpr, HAS_SA: tl.constexpr, HAS_SB: tl.constexpr,
                      HAS_ACC: tl.constexpr, FAST_MATH: tl.constexpr, GROUP_SIZE: tl.constexpr, SCALE_K: tl.constexpr,
                      OUT_DTYPE: tl.constexpr):
    i, j, k = tl.arange(0, M), tl.arange(0, N), tl.arange(0, K)
    a = tl.load(a_ptr + i[:, None] * K + k[None, :])
    b = tl.load(b_ptr + k[:, None] * N + j[None, :])
    sa = tl.load(sa_ptr + i[:, None] * SCALE_K + tl.arange(0, SCALE_K)[None, :]) if HAS_SA else None
    sb = tl.load(sb_ptr + j[:, None] * SCALE_K + tl.arange(0, SCALE_K)[None, :]) if HAS_SB else None
    acc = tl.load(acc_ptr + i[:, None] * N + j[None, :]) if HAS_ACC else None
    y = tl.dot_scaled(a, sa, LFMT, b, sb, RFMT, acc=acc, fast_math=FAST_MATH, out_dtype=OUT_DTYPE,
                      group_size=GROUP_SIZE)
    tl.store(out_ptr + i[:, None] * N + j[None, :], y)


def _make_scaled_operand(shape, fmt_str, as_typed_fp8, rng):
    raw_f = torch.randn(shape, generator=rng) * 0.5
    if fmt_str == "fp16":
        t = raw_f.to(torch.float16)
        return t.npu(), t.double()
    if fmt_str == "bf16":
        t = raw_f.to(torch.bfloat16)
        return t.npu(), t.double()
    tl_fmt = tl.float8e4nv if fmt_str == "e4m3" else tl.float8e5
    codes = _encode_tensor_fp8(raw_f, tl_fmt)
    ref = _decode_tensor_fp32(codes, tl_fmt).double()
    arg = triton.reinterpret(codes.npu(), tl_fmt) if as_typed_fp8 else codes.npu()
    return arg, ref


@pytest.mark.parametrize("lhs_fmt,rhs_fmt", [
    ("e4m3", "e4m3"),
    ("e4m3", "e5m2"),
    ("e5m2", "e4m3"),
    ("e5m2", "e5m2"),
    ("e4m3", "fp16"),
    ("fp16", "e5m2"),
    ("e4m3", "bf16"),
    ("bf16", "e5m2"),
])
@pytest.mark.parametrize("as_typed_fp8", [False, True])
def test_mxfp8_dot_scaled_pairs(tmp_path, monkeypatch, lhs_fmt, rhs_fmt, as_typed_fp8):
    _require_910b()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    rng = torch.Generator().manual_seed(123)
    m, n, k = 32, 32, 64
    scale_k = k // 32
    a_arg, a_ref = _make_scaled_operand((m, k), lhs_fmt, as_typed_fp8, rng)
    b_arg, b_ref = _make_scaled_operand((k, n), rhs_fmt, as_typed_fp8, rng)
    sa = torch.randint(124, 131, (m, scale_k), dtype=torch.int32, generator=rng).to(torch.uint8)
    sb = torch.randint(124, 131, (n, scale_k), dtype=torch.int32, generator=rng).to(torch.uint8)
    out = torch.empty((m, n), dtype=torch.float32, device="npu")
    _mxfp8_dot_scaled.device_caches.clear()
    with pytest.warns(UserWarning, match=r"tl\.dot_scaled:.*native=false"):
        _mxfp8_dot_scaled[(1, )](a_arg, b_arg, sa.npu(), sb.npu(), out, out, m, n, k, lhs_fmt, rhs_fmt, True, True,
                                 False, True, None, scale_k, tl.float32)
    ref = (a_ref * _scale_factors_f64(sa, True).repeat_interleave(32, dim=1)) @ (
        b_ref * _scale_factors_f64(sb, True).T.repeat_interleave(32, dim=0))
    torch.testing.assert_close(out.cpu(), ref.float(), atol=5e-2, rtol=2e-2)


def test_mxfp8_fp32_scale_product_underflow():
    _require_910b()
    # 0x78 is 2**15 in E5M2. The scale product alone rounds to zero.
    a = torch.full((32, 32), 0x78, dtype=torch.uint8, device="npu")
    scale = torch.full((32, 1), 2.**-80, dtype=torch.float32, device="npu")
    out = torch.empty((32, 32), dtype=torch.float32, device="npu")
    compiled = _mxfp8_dot_scaled[(1, )](a, a, scale, scale, out, out, 32, 32, 32, "e5m2", "e5m2", True, True, False,
                                        True, None, 1, tl.float32)
    for stage in ("ttir", "ttadapter"):
        assert "scf.for" not in compiled.asm[stage] and "tensor.extract " not in compiled.asm[stage]
    assert torch.equal(out.cpu(), torch.full((32, 32), 2.**-125))


@pytest.mark.parametrize("scale_mode", ["e8m0_nan", "int8_fast", "int8_nan", "fp16", "bf16", "fp32", "none"])
def test_mxfp8_dot_scaled_scales_and_acc(scale_mode):
    _require_910b()
    rng = torch.Generator().manual_seed(77)
    m, n, k = 32, 32, 64
    a_arg, a_ref = _make_scaled_operand((m, k), "e4m3", True, rng)
    b_arg, b_ref = _make_scaled_operand((k, n), "e5m2", True, rng)
    acc = torch.randn((m, n), dtype=torch.float32, generator=rng)
    fast_math = scale_mode != "int8_nan"
    group_size = 64 if scale_mode in ("fp16", "bf16", "fp32") else None
    scale_k = 1 if group_size == 64 else (k // 32)
    has_sa, has_sb = True, True
    if scale_mode == "e8m0_nan":
        sa = torch.full((m, scale_k), 127, dtype=torch.uint8)
        sb = torch.full((n, scale_k), 128, dtype=torch.uint8)
        sa[2, 0] = 255
    elif scale_mode in ("int8_fast", "int8_nan"):
        sa = torch.zeros((m, scale_k), dtype=torch.int8)
        sb = torch.ones((n, scale_k), dtype=torch.int8)
        sa[3, 0] = -1
    elif scale_mode in ("fp16", "bf16", "fp32"):
        dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[scale_mode]
        sa = (torch.randint(1, 5, (m, scale_k), generator=rng).float() * 0.25).to(dt)
        sb = (torch.randint(1, 5, (n, scale_k), generator=rng).float() * 0.5).to(dt)
    else:
        sa = torch.empty((m, scale_k), dtype=torch.uint8)
        sb = torch.empty((n, scale_k), dtype=torch.uint8)
        has_sa, has_sb = False, False

    out = torch.empty((m, n), dtype=torch.float32, device="npu")
    _mxfp8_dot_scaled[(1, )](a_arg, b_arg, sa.npu(), sb.npu(), acc.npu(), out, m, n, k, "e4m3", "e5m2", has_sa, has_sb,
                             True, fast_math, group_size, scale_k, tl.float32)
    width = k // scale_k
    a_scaled = a_ref * _scale_factors_f64(sa, fast_math).repeat_interleave(width, dim=1) if has_sa else a_ref
    b_scaled = b_ref * _scale_factors_f64(sb, fast_math).T.repeat_interleave(width, dim=0) if has_sb else b_ref
    ref = (a_scaled @ b_scaled).float() + acc
    torch.testing.assert_close(out.cpu(), ref, atol=5e-2, rtol=2e-2, equal_nan=True)


@pytest.mark.parametrize("k", [128, 256])
@pytest.mark.parametrize("as_typed_fp8", [False, True])
def test_mxfp8_dot_scaled_multigroup_ub_guardrail(k, as_typed_fp8):
    """Verify large multi-group 64x64xK width=32 stays within 192 KiB UB via runtime scf.for."""
    _require_910b()
    rng = torch.Generator().manual_seed(910)
    m, n = 64, 64
    scale_k = k // 32
    a_arg, a_ref = _make_scaled_operand((m, k), "e4m3", as_typed_fp8, rng)
    b_arg, b_ref = _make_scaled_operand((k, n), "e5m2", as_typed_fp8, rng)
    sa = torch.randint(125, 130, (m, scale_k), dtype=torch.int32, generator=rng).to(torch.uint8)
    sb = torch.randint(125, 130, (n, scale_k), dtype=torch.int32, generator=rng).to(torch.uint8)
    out = torch.empty((m, n), dtype=torch.float32, device="npu")
    compiled = _mxfp8_dot_scaled[(1, )](a_arg, b_arg, sa.npu(), sb.npu(), out, out, m, n, k, "e4m3", "e5m2", True, True,
                                        False, True, None, scale_k, tl.float32)
    assert "scf.for" in compiled.asm["ttir"]
    ref = (a_ref * _scale_factors_f64(sa, True).repeat_interleave(32, dim=1)) @ (
        b_ref * _scale_factors_f64(sb, True).T.repeat_interleave(32, dim=0))
    torch.testing.assert_close(out.cpu(), ref.float(), atol=1e-1, rtol=2e-2)


@pytest.mark.parametrize("lhs_fmt,rhs_fmt", [("e4m3", "bf16"), ("bf16", "e5m2")])
@pytest.mark.parametrize("as_typed_fp8", [False, True])
def test_mxfp8_dot_scaled_bf16_scf_for(lhs_fmt, rhs_fmt, as_typed_fp8):
    """Exercise the mixed FP8 x BF16 multi-group scf.for path on 64x64x128."""
    _require_910b()
    rng = torch.Generator().manual_seed(915)
    m, n, k = 64, 64, 128
    scale_k = k // 32
    a_arg, a_ref = _make_scaled_operand((m, k), lhs_fmt, as_typed_fp8, rng)
    b_arg, b_ref = _make_scaled_operand((k, n), rhs_fmt, as_typed_fp8, rng)
    sa = torch.randint(125, 130, (m, scale_k), dtype=torch.int32, generator=rng).to(torch.uint8)
    sb = torch.randint(125, 130, (n, scale_k), dtype=torch.int32, generator=rng).to(torch.uint8)
    out = torch.empty((m, n), dtype=torch.float32, device="npu")
    compiled = _mxfp8_dot_scaled[(1, )](a_arg, b_arg, sa.npu(), sb.npu(), out, out, m, n, k, lhs_fmt, rhs_fmt, True,
                                        True, False, True, None, scale_k, tl.float32)
    assert "scf.for" in compiled.asm["ttir"]
    ref = (a_ref * _scale_factors_f64(sa, True).repeat_interleave(32, dim=1)) @ (
        b_ref * _scale_factors_f64(sb, True).T.repeat_interleave(32, dim=0))
    torch.testing.assert_close(out.cpu(), ref.float(), atol=1e-1, rtol=2e-2)


@pytest.mark.parametrize("lhs_fmt,rhs_fmt", [("e4m3", "e5m2"), ("e4m3", "bf16")])
@pytest.mark.parametrize("scale_mode", ["int8", "fp16", "bf16", "fp32"])
def test_mxfp8_dot_scaled_scf_for_non_uint8_scales(lhs_fmt, rhs_fmt, scale_mode):
    """Verify non-32B-aligned scale slices in both FP8 scf.for paths across all non-uint8 scale dtypes."""
    _require_910b()
    rng = torch.Generator().manual_seed(918)
    m, n, k = 64, 64, 128
    scale_k = k // 32
    a_arg, a_ref = _make_scaled_operand((m, k), lhs_fmt, True, rng)
    b_arg, b_ref = _make_scaled_operand((k, n), rhs_fmt, True, rng)
    fast_math = scale_mode != "int8"
    if scale_mode == "int8":
        sa = torch.randint(-2, 3, (m, scale_k), dtype=torch.int32, generator=rng).to(torch.int8)
        sb = torch.randint(-2, 3, (n, scale_k), dtype=torch.int32, generator=rng).to(torch.int8)
        # Ensure non-fast-math NaN sentinel (-1) is exercised on a distinct row/group.
        sa[5, 2] = -1
    else:
        dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[scale_mode]
        sa = (torch.randint(1, 5, (m, scale_k), generator=rng).float() * 0.25).to(dt)
        sb = (torch.randint(1, 5, (n, scale_k), generator=rng).float() * 0.5).to(dt)
    out = torch.empty((m, n), dtype=torch.float32, device="npu")
    compiled = _mxfp8_dot_scaled[(1, )](a_arg, b_arg, sa.npu(), sb.npu(), out, out, m, n, k, lhs_fmt, rhs_fmt, True,
                                        True, False, fast_math, 32, scale_k, tl.float32)
    assert "scf.for" in compiled.asm["ttir"]
    ref = (a_ref * _scale_factors_f64(sa, fast_math).repeat_interleave(32, dim=1)) @ (
        b_ref * _scale_factors_f64(sb, fast_math).T.repeat_interleave(32, dim=0))
    torch.testing.assert_close(out.cpu(), ref.float(), atol=1e-1, rtol=2e-2, equal_nan=True)


def test_mxfp8_dot_scaled_out_fp16_and_3d():
    _require_910b()
    rng = torch.Generator().manual_seed(2026)
    m, n, k = 32, 32, 64
    scale_k = k // 32
    a_arg, a_ref = _make_scaled_operand((m, k), "e4m3", True, rng)
    b_arg, b_ref = _make_scaled_operand((k, n), "e5m2", True, rng)
    sa = torch.randint(126, 129, (m, scale_k), dtype=torch.int32, generator=rng).to(torch.uint8)
    sb = torch.randint(126, 129, (n, scale_k), dtype=torch.int32, generator=rng).to(torch.uint8)
    acc16 = (torch.randn((m, n), generator=rng) * 0.5).to(torch.float16)
    out16 = torch.empty((m, n), dtype=torch.float16, device="npu")
    _mxfp8_dot_scaled[(1, )](a_arg, b_arg, sa.npu(), sb.npu(), acc16.npu(), out16, m, n, k, "e4m3", "e5m2", True, True,
                             True, True, None, scale_k, tl.float16)
    ref16 = ((a_ref * _scale_factors_f64(sa, True).repeat_interleave(32, dim=1))
             @ (b_ref * _scale_factors_f64(sb, True).T.repeat_interleave(32, dim=0)) + acc16.double()).to(torch.float16)
    torch.testing.assert_close(out16.cpu(), ref16, atol=5e-2, rtol=2e-2)

    @triton.jit
    def _mxfp8_dot_scaled_3d(a_ptr, b_ptr, sa_ptr, sb_ptr, out_ptr, BS: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
                             K: tl.constexpr, SCALE_K: tl.constexpr):
        bi, i, j, kk = tl.arange(0, BS), tl.arange(0, M), tl.arange(0, N), tl.arange(0, K)
        sk = tl.arange(0, SCALE_K)
        a = tl.load(a_ptr + bi[:, None, None] * (M * K) + i[None, :, None] * K + kk[None, None, :])
        b = tl.load(b_ptr + bi[:, None, None] * (K * N) + kk[None, :, None] * N + j[None, None, :])
        sa = tl.load(sa_ptr + bi[:, None, None] * (M * SCALE_K) + i[None, :, None] * SCALE_K + sk[None, None, :])
        sb = tl.load(sb_ptr + bi[:, None, None] * (N * SCALE_K) + j[None, :, None] * SCALE_K + sk[None, None, :])
        y = tl.dot_scaled(a, sa, "e4m3", b, sb, "e5m2", out_dtype=tl.float32)
        tl.store(out_ptr + bi[:, None, None] * (M * N) + i[None, :, None] * N + j[None, None, :], y)

    bs = 2
    a3_arg, a3_ref = _make_scaled_operand((bs, m, k), "e4m3", False, rng)
    b3_arg, b3_ref = _make_scaled_operand((bs, k, n), "e5m2", False, rng)
    sa3 = torch.randint(126, 129, (bs, m, scale_k), dtype=torch.int32, generator=rng).to(torch.uint8)
    sb3 = torch.randint(126, 129, (bs, n, scale_k), dtype=torch.int32, generator=rng).to(torch.uint8)
    out3 = torch.empty((bs, m, n), dtype=torch.float32, device="npu")
    _mxfp8_dot_scaled_3d[(1, )](a3_arg, b3_arg, sa3.npu(), sb3.npu(), out3, bs, m, n, k, scale_k)
    ref3 = torch.bmm(
        a3_ref * _scale_factors_f64(sa3, True).repeat_interleave(32, dim=2),
        b3_ref * _scale_factors_f64(sb3, True).transpose(1, 2).repeat_interleave(32, dim=1),
    ).float()
    torch.testing.assert_close(out3.cpu(), ref3, atol=5e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# 6. 910C Cross-Compile, Ascend 950 IR Non-Regression & Interpreter Parity
# ---------------------------------------------------------------------------


def test_ascend_910c_cross_compile_smoke():
    _require_910b()
    src = triton.compiler.ASTSource(
        fn=_fp8_dot_2d,
        signature={"a_ptr": "*fp8e4nv", "b_ptr": "*fp8e5", "c_ptr": "*fp32"},
        constexprs={"M": 32, "N": 32, "K": 64, "OUT_DTYPE": tl.float32},
    )
    compiled = triton.compile(src, target=GPUTarget("npu", "Ascend910_9391", 0))
    assert compiled.asm["npubin"]
    assert "tt.fp_to_fp" not in compiled.asm["ttir"]


@pytest.mark.parametrize("out_ty", ["fp16", "fp32"])
def test_ascend_950_ir_non_regression(out_ty):

    @triton.jit
    def _cast_and_dot_950(a_ptr, b_ptr, sa_ptr, sb_ptr, c_ptr, d_ptr):
        i, j, k = tl.arange(0, 16), tl.arange(0, 16), tl.arange(0, 32)
        a = tl.load(a_ptr + i[:, None] * 32 + k[None, :])
        b = tl.load(b_ptr + k[:, None] * 16 + j[None, :])
        sa = tl.load(sa_ptr + i[:, None] + tl.arange(0, 1)[None, :])
        sb = tl.load(sb_ptr + j[:, None] + tl.arange(0, 1)[None, :])
        tl.store(c_ptr + i[:, None] * 32 + k[None, :], a.to(tl.float16))
        y = tl.dot_scaled(a, sa, "e4m3", b, sb, "e4m3", out_dtype=d_ptr.dtype.element_ty)
        tl.store(d_ptr + i[:, None] * 16 + j[None, :], y)

    src = triton.compiler.ASTSource(
        fn=_cast_and_dot_950,
        signature={
            "a_ptr": "*fp8e4nv",
            "b_ptr": "*fp8e4nv",
            "sa_ptr": "*u8",
            "sb_ptr": "*u8",
            "c_ptr": "*fp16",
            "d_ptr": "*" + out_ty,
        },
        constexprs={},
    )
    target = GPUTarget("npu", "Ascend910_9579", 0)
    backend = AscendBackend(target)
    options = backend.parse_options({})
    stages = {}
    backend.add_stages(stages, options, triton.backends.compiler.Language.TRITON)
    from triton._C.libtriton import ir
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    codegen_fns = backend.get_codegen_implementation(options)
    module = src.make_ir(target, options, codegen_fns, backend.get_module_map(), context)
    ttir = str(stages["ttir"](module, {"target": target}))
    assert "tt.fp_to_fp" in ttir
    assert any("tt.dot_scaled" in line and f"tensor<16x16x{out_ty.replace('fp', 'f')}>" in line
               for line in ttir.splitlines())


def test_interpreter_uint32_to_fp8_pointer():
    from triton.language.semantic import TritonSemantic
    from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

    semantic = TritonSemantic(InterpreterBuilder())
    addresses = np.array([0, 1, 2**31, 2**32 - 1], dtype=np.uint32)
    x = tl.tensor(TensorHandle(addresses, tl.uint32), tl.block_type(tl.uint32, [4]))
    ptr = semantic.cast(x, tl.pointer_type(tl.float8e4nv))
    np.testing.assert_array_equal(semantic.cast(ptr, tl.int64).handle.data, addresses.astype(np.int64))


@pytest.mark.parametrize("op", ["add", "sub", "mul", "truediv"])
def test_interpreter_rejects_fp8_arithmetic(op):
    from triton.language.semantic import TritonSemantic
    from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

    semantic = TritonSemantic(InterpreterBuilder())
    x = tl.tensor(TensorHandle(np.array([0x38], dtype=np.uint8), tl.float8e4nv), tl.float8e4nv)
    with pytest.raises(ValueError, match=f"FP8 elementwise {op}"):
        if op == "truediv":
            semantic.truediv(x, x)
        else:
            ops = {"add": semantic.add, "sub": semantic.sub, "mul": semantic.mul}
            ops[op](x, x, sanitize_overflow=False)


@pytest.mark.parametrize("op", ["exp", "floor", "ceil", "fma"])
def test_interpreter_rejects_fp8_math(op):
    from triton.language import math as tl_math
    from triton.language.semantic import TritonSemantic
    from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

    semantic = TritonSemantic(InterpreterBuilder())
    x = tl.tensor(TensorHandle(np.array([0x38], dtype=np.uint8), tl.float8e4nv), tl.float8e4nv)
    with pytest.raises(ValueError, match=f"FP8 math\\.{op}"):
        if op == "fma":
            tl_math.fma(x, x, x, _semantic=semantic)
        else:
            ops = {"exp": tl_math.exp, "floor": tl_math.floor, "ceil": tl_math.ceil}
            ops[op](x, _semantic=semantic)


@pytest.mark.parametrize("fmt", FP8_FORMATS, ids=str)
def test_interpreter_fp8_conversion_parity(fmt):
    from triton._C.libtriton import ir
    from triton.runtime.interpreter import _convert_float

    codes = np.arange(256, dtype=np.uint8)
    decoded_f32 = _convert_float(codes, fmt, tl.float32, None).view(np.float32)
    for c in range(256):
        ref = _ref_decode_fp8(c, fmt)
        if math.isnan(ref):
            assert math.isnan(float(decoded_f32[c]))
        else:
            assert float(decoded_f32[c]) == ref
            assert math.copysign(1.0, float(decoded_f32[c])) == math.copysign(1.0, ref)

    f16_vals = np.arange(65536, dtype=np.uint16).view(np.float16)
    for mode_name, mode_enum in (("rtne", ir.ROUNDING_MODE.RTNE), ("rtz", ir.ROUNDING_MODE.RTZ)):
        got = _convert_float(f16_vals, tl.float16, fmt, mode_enum)
        expected = np.array([_ref_encode_fp8(float(v), fmt, mode_name) for v in f16_vals], dtype=np.uint8)
        assert np.array_equal(got, expected)

    for dst_fmt in FP8_FORMATS:
        got_cross = _convert_float(codes, fmt, dst_fmt, None)
        expected_cross = np.array([_ref_encode_fp8(_ref_decode_fp8(c, fmt), dst_fmt, "rtne") for c in range(256)],
                                  dtype=np.uint8)
        assert np.array_equal(got_cross, expected_cross)


@triton.jit
def _fp8_scalar_overflow_paths(src_fp8, src_f32, out_store, out_full, out_other, out_tensor, VAL: tl.constexpr,
                               DST_FMT: tl.constexpr):
    i = tl.arange(0, 16)
    tl.store(out_store + i, VAL)
    tl.store(out_full + i, tl.full((16, ), VAL, DST_FMT))
    tl.store(out_other + i, tl.load(src_fp8 + i, mask=i < 0, other=VAL))
    tl.store(out_tensor + i, tl.load(src_f32 + i))


@pytest.mark.parametrize("fmt", FP8_FORMATS, ids=str)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_fp8_scalar_overflow_parity(fmt, sign):
    _require_910b()
    val = sign * (65536.0 if fmt in (tl.float8e5, tl.float8e5b16) else 512.0)
    expected = _ref_encode_fp8(val, fmt, "rtne")
    src_fp8 = torch.zeros(16, dtype=torch.uint8, device="npu")
    src_f32 = torch.full((16, ), val, dtype=torch.float32, device="npu")
    outs = [torch.empty(16, dtype=torch.uint8, device="npu") for _ in range(4)]
    _fp8_scalar_overflow_paths[(1, )](
        triton.reinterpret(src_fp8, fmt),
        src_f32,
        *[triton.reinterpret(o, fmt) for o in outs],
        val,
        fmt,
    )
    for out in outs:
        assert torch.equal(out.cpu(), torch.full((16, ), expected, dtype=torch.uint8))


def test_interpreter_fp8_scalar_overflow_parity(tmp_path):
    script = tmp_path / "interp_fp8_overflow.py"
    script.write_text('''import torch
import triton
import triton.language as tl

@triton.jit
def _overflow_paths(src_fp8, src_f32, out_store, out_full, out_other, out_tensor, VAL: tl.constexpr,
                    DST_FMT: tl.constexpr):
    i = tl.arange(0, 16)
    tl.store(out_store + i, VAL)
    tl.store(out_full + i, tl.full((16, ), VAL, DST_FMT))
    tl.store(out_other + i, tl.load(src_fp8 + i, mask=i < 0, other=VAL))
    tl.store(out_tensor + i, tl.load(src_f32 + i))

cases = [
    (tl.float8e4nv, 512.0, 0x7E, 0xFE),
    (tl.float8e5, 65536.0, 0x7B, 0xFB),
    (tl.float8e4b8, 512.0, 0x7F, 0xFF),
    (tl.float8e5b16, 65536.0, 0x7F, 0xFF),
    (tl.float8e4b15, 512.0, 0x7E, 0xFE),
]
for fmt, mag, pos_code, neg_code in cases:
    for val, expected in ((mag, pos_code), (-mag, neg_code)):
        src_fp8 = torch.zeros(16, dtype=torch.uint8)
        src_f32 = torch.full((16, ), val, dtype=torch.float32)
        outs = [torch.empty(16, dtype=torch.uint8) for _ in range(4)]
        _overflow_paths[(1, )](
            triton.reinterpret(src_fp8, fmt),
            src_f32,
            *[triton.reinterpret(o, fmt) for o in outs],
            val,
            fmt,
        )
        ref = torch.full((16, ), expected, dtype=torch.uint8)
        for idx, out in enumerate(outs):
            assert torch.equal(out, ref), f"{fmt} val={val} path={idx}: got {out[0].item()} != {expected}"
''')
    env = dict(os.environ, TRITON_INTERPRET="1")
    subprocess.run([sys.executable, str(script)], env=env, check=True)


@triton.jit
def _fp8_copy_only(src, dst):
    i = tl.arange(0, 16)
    tl.store(dst + i, tl.load(src + i))


@triton.jit
def _fp8_cast_to_dst(src, dst):
    i = tl.arange(0, 16)
    tl.store(dst + i, tl.load(src + i).to(dst.dtype.element_ty))


@pytest.mark.parametrize("arch", ["Ascend910B4", "Ascend910_9391"])
@pytest.mark.parametrize("cast_dtypes", [("fp8e5", ), ()])
def test_fp8_cast_options_enforcement(tmp_path, monkeypatch, arch, cast_dtypes):
    _require_910b()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    target = GPUTarget("npu", arch, 0)
    opts = {"supported_fp8_cast_dtypes": cast_dtypes}

    # Same-format byte copy stays supported when numeric casts are restricted.
    copy_src = triton.compiler.ASTSource(fn=_fp8_copy_only, signature={"src": "*fp8e4nv", "dst": "*fp8e4nv"},
                                         constexprs={})
    compiled_copy = triton.compile(copy_src, target=target, options=opts)
    assert compiled_copy.asm["npubin"]

    # Numeric casts involving disallowed fp8e4nv must be rejected.
    for sig in ({"src": "*fp8e4nv", "dst": "*fp16"}, {"src": "*fp16", "dst":
                                                      "*fp8e4nv"}, {"src": "*fp8e4nv", "dst": "*i32"}):
        cast_src = triton.compiler.ASTSource(fn=_fp8_cast_to_dst, signature=sig, constexprs={})
        with pytest.raises(triton.CompilationError) as exc:
            triton.compile(cast_src, target=target, options=opts)
        cause = str(exc.value.__cause__)
        assert "not supported in this architecture" in cause
        assert "supported fp8 cast dtypes" in cause

    # Allowed fp8e5 cast compiles when present in the whitelist.
    e5_src = triton.compiler.ASTSource(fn=_fp8_cast_to_dst, signature={"src": "*fp8e5", "dst": "*fp16"}, constexprs={})
    if "fp8e5" in cast_dtypes:
        assert triton.compile(e5_src, target=target, options=opts).asm["npubin"]
    else:
        with pytest.raises(triton.CompilationError) as exc:
            triton.compile(e5_src, target=target, options=opts)
        assert "supported fp8 cast dtypes" in str(exc.value.__cause__)


@triton.jit
def _cap_dot_kernel(a_ptr, b_ptr, c_ptr, OUT_DTYPE: tl.constexpr):
    i, j, k = tl.arange(0, 16), tl.arange(0, 16), tl.arange(0, 32)
    a = tl.load(a_ptr + i[:, None] * 32 + k[None, :])
    b = tl.load(b_ptr + k[:, None] * 16 + j[None, :])
    y = tl.dot(a, b, out_dtype=OUT_DTYPE)
    tl.store(c_ptr + i[:, None] * 16 + j[None, :], y)


@triton.jit
def _cap_dot_scaled_kernel(a_ptr, b_ptr, sa_ptr, sb_ptr, c_ptr, LFMT: tl.constexpr, RFMT: tl.constexpr,
                           K_A: tl.constexpr, K_B: tl.constexpr):
    i, j = tl.arange(0, 16), tl.arange(0, 16)
    a = tl.load(a_ptr + i[:, None] * K_A + tl.arange(0, K_A)[None, :])
    b = tl.load(b_ptr + tl.arange(0, K_B)[:, None] * 16 + j[None, :])
    sa = tl.load(sa_ptr + i[:, None] + tl.arange(0, 1)[None, :])
    sb = tl.load(sb_ptr + j[:, None] + tl.arange(0, 1)[None, :])
    y = tl.dot_scaled(a, sa, LFMT, b, sb, RFMT, out_dtype=tl.float32)
    tl.store(c_ptr + i[:, None] * 16 + j[None, :], y)


def _compile_capability_case(target, src, full_compile):
    if full_compile:
        return triton.compile(src, target=target)
    backend = AscendBackend(target)
    options = backend.parse_options({})
    stages = {}
    backend.add_stages(stages, options, triton.backends.compiler.Language.TRITON)
    from triton._C.libtriton import ir
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    codegen_fns = backend.get_codegen_implementation(options)
    module = src.make_ir(target, options, codegen_fns, backend.get_module_map(), context)
    return str(stages["ttir"](module, {"target": target}))


@pytest.mark.parametrize("arch,full_compile", [
    ("Ascend910B4", True),
    ("Ascend910_9391", True),
    ("Ascend910_9579", False),
])
@pytest.mark.parametrize("kind,spec", [
    ("dot", ("int8", "int8", "int32", "*i8", "*i8", "*i32", tl.int32)),
    ("dot", ("fp16", "fp16", "fp32", "*fp16", "*fp16", "*fp32", tl.float32)),
    ("dot", ("fp8e4nv", "fp8e5", "fp32", "*fp8e4nv", "*fp8e5", "*fp32", tl.float32)),
    ("dot", ("fp16", "fp16", "int32", "*fp16", "*fp16", "*i32", tl.int32)),
    ("dot", ("fp8e4nv", "fp8e5", "bf16", "*fp8e4nv", "*fp8e5", "*bf16", tl.bfloat16)),
    ("dot", ("fp64", "fp64", "fp64", "*fp64", "*fp64", "*fp64", tl.float64)),
    ("dot_scaled", ("e4m3", "e5m2", "*fp8e4nv", "*fp8e5", 32, 32)),
    ("dot_scaled", ("e2m1", "e2m1", "*u8", "*u8", 16, 16)),
    ("dot_scaled", ("e2m1", "e4m3", "*u8", "*fp8e4nv", 16, 32)),
    ("dot_scaled", ("int8", "int8", "*i8", "*i8", 32, 32)),
    ("dot_scaled", ("int4", "int4", "*u8", "*u8", 32, 32)),
])
def test_declared_capability_compiler_behavior(tmp_path, monkeypatch, arch, full_compile, kind, spec):
    if full_compile:
        _require_910b()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    target = GPUTarget("npu", arch, 0)
    backend = AscendBackend(target)
    if kind == "dot":
        a_dt, b_dt, acc_dt, a_sig, b_sig, c_sig, out_tl = spec
        cap = backend.resolve_dot(a_dt, b_dt, acc_dt, 16, 16, 32)
        src = triton.compiler.ASTSource(
            fn=_cap_dot_kernel,
            signature={"a_ptr": a_sig, "b_ptr": b_sig, "c_ptr": c_sig},
            constexprs={"OUT_DTYPE": out_tl},
        )
    else:
        lf, rf, a_sig, b_sig, ka, kb = spec
        cap = backend.resolve_dot_scaled(lf, rf)
        src = triton.compiler.ASTSource(
            fn=_cap_dot_scaled_kernel,
            signature={"a_ptr": a_sig, "b_ptr": b_sig, "sa_ptr": "*u8", "sb_ptr": "*u8", "c_ptr": "*fp32"},
            constexprs={"LFMT": lf, "RFMT": rf, "K_A": ka, "K_B": kb},
        )

    if cap.support is DotSupport.UNSUPPORTED:
        assert cap.diag
        with pytest.raises((triton.CompilationError, ValueError)) as exc:
            _compile_capability_case(target, src, full_compile)
        msg = str(exc.value.__cause__ or exc.value)
        assert cap.diag in msg or "not supported" in msg or "unsupported" in msg
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            compiled = _compile_capability_case(target, src, full_compile)
        assert compiled
        non_native = [
            str(w.message) for w in caught if issubclass(w.category, UserWarning) and "native=false" in str(w.message)
        ]
        if cap.support is DotSupport.NATIVE:
            assert non_native == [], non_native
        else:
            assert len(non_native) == 1, non_native


@triton.jit
def _mxfp8_dot_scaled_broadcast(a_ptr, b_ptr, sa_ptr, sb_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr,
                                K: tl.constexpr, LFMT: tl.constexpr, RFMT: tl.constexpr, SA_ROWS: tl.constexpr,
                                SB_ROWS: tl.constexpr, SCALE_K: tl.constexpr):
    i, j, k = tl.arange(0, M), tl.arange(0, N), tl.arange(0, K)
    a = tl.load(a_ptr + i[:, None] * K + k[None, :])
    b = tl.load(b_ptr + k[:, None] * N + j[None, :])
    sa = tl.load(sa_ptr + tl.arange(0, SA_ROWS)[:, None] * SCALE_K + tl.arange(0, SCALE_K)[None, :])
    sb = tl.load(sb_ptr + tl.arange(0, SB_ROWS)[:, None] * SCALE_K + tl.arange(0, SCALE_K)[None, :])
    y = tl.dot_scaled(a, sa, LFMT, b, sb, RFMT, out_dtype=tl.float32)
    tl.store(out_ptr + i[:, None] * N + j[None, :], y)


@pytest.mark.parametrize("lhs_fmt,rhs_fmt,k", [
    ("e4m3", "e4m3", 64),
    ("e4m3", "e4m3", 128),
    ("e4m3", "bf16", 64),
])
@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float32])
@pytest.mark.parametrize("bcast_lhs,bcast_rhs", [(True, False), (False, True), (True, True)])
def test_mxfp8_dot_scaled_broadcast_scales(lhs_fmt, rhs_fmt, k, scale_dtype, bcast_lhs, bcast_rhs):
    _require_910b()
    rng = torch.Generator().manual_seed(314)
    m, n = 32, 32
    scale_k = k // 32
    a_arg, a_ref = _make_scaled_operand((m, k), lhs_fmt, True, rng)
    b_arg, b_ref = _make_scaled_operand((k, n), rhs_fmt, True, rng)
    sa_rows = 1 if bcast_lhs else m
    sb_rows = 1 if bcast_rhs else n
    if scale_dtype == torch.uint8:
        sa = torch.randint(125, 130, (sa_rows, scale_k), dtype=torch.int32, generator=rng).to(torch.uint8)
        sb = torch.randint(125, 130, (sb_rows, scale_k), dtype=torch.int32, generator=rng).to(torch.uint8)
    else:
        sa = (torch.randint(1, 5, (sa_rows, scale_k), generator=rng).float() * 0.25)
        sb = (torch.randint(1, 5, (sb_rows, scale_k), generator=rng).float() * 0.5)
    out = torch.empty((m, n), dtype=torch.float32, device="npu")
    _mxfp8_dot_scaled_broadcast[(1, )](a_arg, b_arg, sa.npu(), sb.npu(), out, m, n, k, lhs_fmt, rhs_fmt, sa_rows,
                                       sb_rows, scale_k)
    sa_full = sa.expand(m, scale_k)
    sb_full = sb.expand(n, scale_k)
    ref = (a_ref * _scale_factors_f64(sa_full, True).repeat_interleave(32, dim=1)) @ (
        b_ref * _scale_factors_f64(sb_full, True).T.repeat_interleave(32, dim=0))
    torch.testing.assert_close(out.cpu(), ref.float(), atol=5e-2, rtol=2e-2)


def test_ascend_language_overlay_invalidates_cache(tmp_path):
    _require_910b()
    package = pathlib.Path(triton.__file__).parent
    runtime = tmp_path / "runtime" / "triton"
    shutil.copytree(package, runtime, ignore=shutil.ignore_patterns("_C", "__pycache__"), symlinks=False)
    (runtime / "_C").symlink_to(package / "_C", target_is_directory=True)
    semantic_file = runtime / "spec" / "ascend" / "language" / "semantic.py"
    original = semantic_file.read_text()
    old = "            tl.float8e4nv: 0x7E,"
    new = "            tl.float8e4nv: 0x7D,"
    assert original.count(old) == 1
    probe = tmp_path / "probe.py"
    probe.write_text('''import hashlib, json
import triton
import triton.language as tl
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

@triton.jit
def store_overflow(Y):
    tl.store(Y + tl.arange(0, 16), 512.0)

target = GPUTarget("npu", "Ascend910B4", 0)
kernel = triton.compile(ASTSource(store_overflow, {"Y": "*fp8e4nv"}), target=target)
ttir = kernel.asm["ttir"]
print(json.dumps([AscendBackend(target).hash(), kernel.hash, hashlib.sha256(ttir.encode()).hexdigest(), "126" in ttir, "125" in ttir]))
''')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(runtime.parent), os.environ.get("PYTHONPATH", ""))),
               PYTHONDONTWRITEBYTECODE="1", TRITON_CACHE_DIR=str(tmp_path / "cache"))
    before_out = subprocess.check_output([sys.executable, str(probe)], env=env, text=True)
    before = json.loads(before_out.strip().splitlines()[-1])
    semantic_file.write_text(original.replace(old, new, 1))
    after_out = subprocess.check_output([sys.executable, str(probe)], env=env, text=True)
    after = json.loads(after_out.strip().splitlines()[-1])
    assert before[0] != after[0]
    assert before[1] != after[1]
    assert before[2] != after[2]
    assert before[3] and not before[4]
    assert after[4] and not after[3]
