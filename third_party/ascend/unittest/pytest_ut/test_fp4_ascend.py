# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
import math
import os
import re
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
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.ascend.utils import is_ascend_910b_arch
from triton.backends.compiler import DotSupport, GPUTarget

_E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FP8_META = {
    tl.float8e4nv: (3, 7, "fn", 0x7E),
    tl.float8e5: (2, 15, "ieee", 0x7B),
}


def _require_910b():
    arch = triton.runtime.driver.active.get_current_target().arch
    if not is_ascend_910b_arch(arch):
        pytest.skip(f"Ascend 910B/910C FP4 test skipped on {arch}")


def _ref_decode_e2m1_nibble(nibble: int) -> float:
    mag = _E2M1_TABLE[nibble & 0x7]
    return math.copysign(mag, -1.0 if (nibble & 0x8) else 1.0)


def _ref_decode_e2m1_packed(packed_u8: torch.Tensor, axis: int = -1) -> torch.Tensor:
    packed = packed_u8.cpu().to(torch.int32)
    rank = packed.ndim
    axis = axis % rank
    lo = packed & 0xF
    hi = (packed >> 4) & 0xF
    nibs = torch.stack((lo, hi), dim=axis + 1)
    out_shape = list(packed.shape)
    out_shape[axis] *= 2
    nibs = nibs.reshape(out_shape)
    vals = [_ref_decode_e2m1_nibble(int(v)) for v in nibs.reshape(-1).tolist()]
    return torch.tensor(vals, dtype=torch.float32).reshape(out_shape)


def _ref_encode_e2m1_scalar(val: float, rounding: str = "rtne") -> int:
    b64 = struct.unpack("<Q", struct.pack("<d", float(val)))[0]
    sign = 8 if (b64 >> 63) else 0
    if math.isnan(val) or math.isinf(val):
        return sign | 7
    aval = abs(float(val))
    if aval >= 6.0:
        return sign | 7
    if rounding == "rtz":
        code = 0
        for idx, thresh in enumerate(_E2M1_TABLE):
            if aval >= thresh:
                code = idx
        return sign | code
    # RTNE: tie breaks to even code index (LSB == 0).
    thresholds = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
    code = 0
    for idx, t in enumerate(thresholds, 1):
        if aval > t or (aval == t and (idx % 2 == 0)):
            code = idx
    return sign | code


def _ref_encode_e2m1_packed(values: torch.Tensor, axis: int = -1, rounding: str = "rtne") -> torch.Tensor:
    vals = values.cpu().double()
    rank = vals.ndim
    axis = axis % rank
    assert vals.shape[axis] % 2 == 0
    codes = torch.tensor([_ref_encode_e2m1_scalar(v, rounding) for v in vals.reshape(-1).tolist()],
                         dtype=torch.uint8).reshape(vals.shape)
    paired_shape = list(vals.shape[:axis]) + [vals.shape[axis] // 2, 2] + list(vals.shape[axis + 1:])
    paired = codes.reshape(paired_shape)
    lo = paired.select(axis + 1, 0)
    hi = paired.select(axis + 1, 1)
    return (lo | (hi << 4)).contiguous()


def _ref_decode_fp8(code: int, fmt) -> float:
    m_bits, bias, kind, _ = _FP8_META[fmt]
    sign = -1.0 if (code & 0x80) else 1.0
    mag = code & 0x7F
    if kind == "fn" and mag == 0x7F:
        return math.copysign(math.nan, sign)
    if kind == "ieee":
        if mag == 0x7C:
            return sign * math.inf
        if mag > 0x7C:
            return math.copysign(math.nan, sign)
    exp = mag >> m_bits
    mant = mag & ((1 << m_bits) - 1)
    if exp == 0:
        val = math.ldexp(mant / (1 << m_bits), 1 - bias)
    else:
        val = math.ldexp(1.0 + mant / (1 << m_bits), exp - bias)
    return math.copysign(val, sign)


def _ref_encode_fp8(val: float, fmt) -> int:
    m_bits, bias, kind, max_code = _FP8_META[fmt]
    b64 = struct.unpack("<Q", struct.pack("<d", float(val)))[0]
    sign = (b64 >> 63) & 1
    e_in = (b64 >> 52) & 0x7FF
    m_in = b64 & ((1 << 52) - 1)
    if e_in == 0x7FF and m_in != 0:
        return (sign << 7) | (0x7F if kind == "fn" else 0x7E)
    if e_in == 0x7FF:
        return (sign << 7) | max_code
    denorm = e_in == 0
    sig = m_in if denorm else (m_in | (1 << 52))
    unbiased = -1022 if denorm else (e_in - 1023)
    exp_out = unbiased + bias
    shift = max(0, min(62, (52 - m_bits) + max(0, 1 - exp_out)))
    keep = sig >> shift
    rem = sig & ((1 << shift) - 1)
    if shift > 0:
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (keep & 1)):
            keep += 1
    expmant = ((exp_out << m_bits) + keep - (1 << m_bits)) if exp_out >= 1 else keep
    expmant = min(expmant, max_code)
    return (sign << 7) | expmant


def _scale_factors_f64(scale: torch.Tensor, fast_math: bool) -> torch.Tensor:
    if scale.is_floating_point():
        return scale.cpu().double()
    sc = scale.cpu()
    if sc.dtype == torch.uint8:
        return torch.exp2(sc.double() - 127.0).masked_fill(sc == 255, float("nan"))
    values = torch.exp2(sc.double())
    return values if fast_math else values.masked_fill(sc == -1, float("nan"))


def _scaled_dot_reference(a_ref: torch.Tensor, b_ref: torch.Tensor, sa: torch.Tensor | None, sb: torch.Tensor | None,
                          fast_math: bool = True, acc: torch.Tensor | None = None) -> torch.Tensor:
    a = a_ref.cpu().double()
    b = b_ref.cpu().double()
    k = a.shape[-1]
    if sa is not None:
        sf = _scale_factors_f64(sa, fast_math).repeat_interleave(k // sa.shape[-1], dim=-1)
        a = a * sf
    if sb is not None:
        sf = _scale_factors_f64(sb, fast_math).transpose(-2, -1).repeat_interleave(k // sb.shape[-1], dim=-2)
        b = b * sf
    out = torch.bmm(a, b) if a.ndim == 3 else (a @ b)
    if acc is not None:
        out = out.float() + acc.cpu().float()
        return out
    return out.float()


# ---------------------------------------------------------------------------
# 1. Capability Contract & Public Builtin Exports
# ---------------------------------------------------------------------------

_E2M1_PAIRS = (
    ("e2m1", "e2m1"),
    ("e2m1", "fp16"),
    ("fp16", "e2m1"),
    ("e2m1", "bf16"),
    ("bf16", "e2m1"),
    ("e2m1", "e4m3"),
    ("e4m3", "e2m1"),
    ("e2m1", "e5m2"),
    ("e5m2", "e2m1"),
)


@pytest.mark.parametrize("arch", ["Ascend910B4", "Ascend910_9391"])
def test_fp4_capability_contract_910b_910c(arch):
    assert tl.fp_to_fp4 is tl.core.fp_to_fp4
    assert tl.fp4_to_fp_scaled is tl.core.fp4_to_fp_scaled

    backend = AscendBackend(GPUTarget("npu", arch, 0))
    opts = backend.parse_options({})
    assert "uint8" in opts.descriptor_dtypes

    for lf, rf in _E2M1_PAIRS:
        cap = backend.resolve_dot_scaled(lf, rf)
        assert cap.supported and not cap.native
        assert cap.support is DotSupport.NON_NATIVE
        assert f"tl.dot_scaled: {lf} x {rf}" in (cap.diag or "")
        assert "native=false" in (cap.diag or "")

    for lf, rf in (("e2m1", "int8"), ("int8", "e2m1"), ("fp4", "fp4"), ("e2m1", "int32")):
        cap = backend.resolve_dot_scaled(lf, rf)
        assert not cap.supported and cap.support is DotSupport.UNSUPPORTED

    assert not backend.resolve_dot("uint8", "uint8", "int32", 16, 16, 32).supported


def test_fp4_capability_contract_950():
    backend = AscendBackend(GPUTarget("npu", "Ascend910_9579", 0))
    for lf, rf in _E2M1_PAIRS:
        cap = backend.resolve_dot_scaled(lf, rf)
        expected = DotSupport.NATIVE if lf == rf else DotSupport.UNSUPPORTED
        assert cap.support is expected


# ---------------------------------------------------------------------------
# 2. Packed uint8 Container Movement (Masked, Block Ptr, Tensor Descriptor)
# ---------------------------------------------------------------------------


@triton.jit
def _uint8_masked_copy_kernel(src_ptr, dst_ptr, n_bytes, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_bytes
    x = tl.load(src_ptr + offs, mask=mask, other=0)
    tl.store(dst_ptr + offs, x, mask=mask)


def test_uint8_packed_masked_load_store_odd_tail():
    _require_910b()
    # 37 logical E2M1 values -> 19 packed bytes (high nibble of byte 18 is 0x0).
    n_logical = 37
    n_bytes = (n_logical + 1) // 2
    vals = torch.tensor([_E2M1_TABLE[i % 8] * (-1.0 if (i % 3 == 0) else 1.0) for i in range(n_logical)] + [0.0],
                        dtype=torch.float32)
    packed = _ref_encode_e2m1_packed(vals)
    assert packed.numel() == n_bytes
    assert (int(packed[-1]) >> 4) == 0

    guard = torch.full((n_bytes + 32, ), 0xA5, dtype=torch.uint8, device="npu")
    _uint8_masked_copy_kernel[(1, )](packed.npu(), guard[16:-16], n_bytes, 32)
    got = guard.cpu()
    assert torch.equal(got[16:-16], packed)
    assert torch.all(got[:16] == 0xA5) and torch.all(got[-16:] == 0xA5)


@triton.jit
def _uint8_block_ptr_copy_2d(src_ptr, dst_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    in_bp = tl.make_block_ptr(src_ptr, shape=(M, N), strides=(N, 1), offsets=(0, 0), block_shape=(BM, BN), order=(1, 0))
    out_bp = tl.make_block_ptr(dst_ptr, shape=(BM, BN), strides=(BN, 1), offsets=(0, 0), block_shape=(BM, BN),
                               order=(1, 0))
    tile = tl.load(in_bp, boundary_check=(0, 1), padding_option="zero")
    tl.store(out_bp, tile, boundary_check=(0, 1))


@triton.jit
def _uint8_descriptor_copy_2d(src_ptr, dst_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
    in_desc = tl.make_tensor_descriptor(src_ptr, shape=[M, N], strides=[N, 1], block_shape=[BM, BN],
                                        padding_option="zero")
    out_desc = tl.make_tensor_descriptor(dst_ptr, shape=[BM, BN], strides=[BN, 1], block_shape=[BM, BN],
                                         padding_option="zero")
    out_desc.store([0, 0], in_desc.load([0, 0]))


@pytest.mark.parametrize("cols", [8, 16, 32])
@pytest.mark.parametrize("mode", ["block_ptr", "descriptor"])
def test_uint8_block_ptr_and_descriptor_partial_rows(cols, mode):
    _require_910b()
    rows, bm, bn = 10, 16, 32
    raw = torch.arange(rows * cols, dtype=torch.int32).remainder(256).to(torch.uint8).reshape(rows, cols)
    out = torch.full((bm, bn), 0x5A, dtype=torch.uint8, device="npu")
    kernel = _uint8_block_ptr_copy_2d if mode == "block_ptr" else _uint8_descriptor_copy_2d
    kernel[(1, )](raw.npu(), out, rows, cols, bm, bn)
    got = out.cpu()
    assert torch.equal(got[:rows, :cols], raw)
    assert torch.all(got[rows:, :] == 0)
    assert torch.all(got[:, cols:] == 0)


def test_uint8_descriptor_min_8_bytes():
    _require_910b()
    rows, cols, bm, bn = 10, 8, 16, 8
    raw = torch.arange(rows * cols, dtype=torch.int32).to(torch.uint8).reshape(rows, cols)
    out = torch.full((bm, bn), 0x77, dtype=torch.uint8, device="npu")
    _uint8_descriptor_copy_2d[(1, )](raw.npu(), out, rows, cols, bm, bn)
    got = out.cpu()
    assert torch.equal(got[:rows, :], raw)
    assert torch.all(got[rows:, :] == 0)


# ---------------------------------------------------------------------------
# 3. E2M1 Decode Exactness (fp4_to_fp_scaled: 1D/2D/3D, -0.0, all 256 E8M0)
# ---------------------------------------------------------------------------


@triton.jit
def _fp4_decode_1d_kernel(src_ptr, scale_ptr, dst_ptr, N_BYTES: tl.constexpr, HAS_SCALE: tl.constexpr,
                          SCALE_LEN: tl.constexpr):
    offs = tl.arange(0, N_BYTES)
    packed = tl.load(src_ptr + offs)
    scale = tl.load(scale_ptr + tl.arange(0, SCALE_LEN)) if HAS_SCALE else None
    out = tl.fp4_to_fp_scaled(packed, scale, dst_ptr.dtype.element_ty, axis=-1)
    tl.store(dst_ptr + tl.arange(0, N_BYTES * 2), out)


@triton.jit
def _fp4_decode_2d_kernel(src_ptr, scale_ptr, dst_ptr, M: tl.constexpr, N: tl.constexpr, AXIS: tl.constexpr,
                          HAS_SCALE: tl.constexpr, SM: tl.constexpr, SN: tl.constexpr):
    r, c = tl.arange(0, M), tl.arange(0, N)
    packed = tl.load(src_ptr + r[:, None] * N + c[None, :])
    scale = tl.load(scale_ptr + tl.arange(0, SM)[:, None] * SN + tl.arange(0, SN)[None, :]) if HAS_SCALE else None
    out = tl.fp4_to_fp_scaled(packed, scale, dst_ptr.dtype.element_ty, axis=AXIS)
    OM: tl.constexpr = M * 2 if (AXIS == 0 or AXIS == -2) else M
    ON: tl.constexpr = N * 2 if (AXIS == 1 or AXIS == -1) else N
    tl.store(dst_ptr + tl.arange(0, OM)[:, None] * ON + tl.arange(0, ON)[None, :], out)


@triton.jit
def _fp4_decode_3d_kernel(src_ptr, dst_ptr, B: tl.constexpr, M: tl.constexpr, N: tl.constexpr, AXIS: tl.constexpr):
    bi, r, c = tl.arange(0, B), tl.arange(0, M), tl.arange(0, N)
    packed = tl.load(src_ptr + bi[:, None, None] * (M * N) + r[None, :, None] * N + c[None, None, :])
    out = tl.fp4_to_fp_scaled(packed, None, dst_ptr.dtype.element_ty, axis=AXIS)
    OB: tl.constexpr = B * 2 if (AXIS == 0 or AXIS == -3) else B
    OM: tl.constexpr = M * 2 if (AXIS == 1 or AXIS == -2) else M
    ON: tl.constexpr = N * 2 if (AXIS == 2 or AXIS == -1) else N
    tl.store(
        dst_ptr + tl.arange(0, OB)[:, None, None] * (OM * ON) + tl.arange(0, OM)[None, :, None] * ON +
        tl.arange(0, ON)[None, None, :], out)


def _assert_bit_exact_float(got: torch.Tensor, ref: torch.Tensor):
    got_cpu, ref_cpu = got.cpu(), ref.cpu()
    nan_mask = torch.isnan(ref_cpu)
    assert torch.equal(torch.isnan(got_cpu), nan_mask)
    valid = ~nan_mask
    if got_cpu.dtype in (torch.float16, torch.bfloat16):
        assert torch.equal(got_cpu.view(torch.int16)[valid], ref_cpu.view(torch.int16)[valid])
    else:
        assert torch.equal(got_cpu.view(torch.int32)[valid], ref_cpu.view(torch.int32)[valid])


@pytest.mark.parametrize("dst_torch", [torch.float16, torch.bfloat16, torch.float32])
def test_fp4_decode_all_512_nibbles_and_neg_zero(tmp_path, monkeypatch, dst_torch):
    _require_910b()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    packed = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    out = torch.empty(512, dtype=dst_torch, device="npu")
    _fp4_decode_1d_kernel.device_caches.clear()
    with pytest.warns(UserWarning, match=r"tl\.fp4_to_fp_scaled.*native=false"):
        compiled = _fp4_decode_1d_kernel[(1, )](packed.npu(), packed.npu(), out, 256, False, 256)
    assert "scf.for" not in compiled.asm["ttir"]
    assert "scf.for" not in compiled.asm["ttadapter"]
    ref = _ref_decode_e2m1_packed(packed).to(dst_torch)
    _assert_bit_exact_float(out, ref)


@pytest.mark.parametrize("dst_torch", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("axis", [0, 1, -2, -1])
def test_fp4_decode_2d_all_axes(dst_torch, axis):
    _require_910b()
    m, n = 16, 16
    packed = torch.arange(256, dtype=torch.int32).to(torch.uint8).reshape(m, n)
    om = m * 2 if axis in (0, -2) else m
    on = n * 2 if axis in (1, -1) else n
    out = torch.empty((om, on), dtype=dst_torch, device="npu")
    _fp4_decode_2d_kernel[(1, )](packed.npu(), packed.npu(), out, m, n, axis, False, m, n)
    ref = _ref_decode_e2m1_packed(packed, axis=axis).to(dst_torch)
    _assert_bit_exact_float(out, ref)


@pytest.mark.parametrize("dst_torch", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_fp4_decode_3d_all_axes(dst_torch, axis):
    _require_910b()
    b, m, n = 2, 16, 32
    rng = torch.Generator().manual_seed(404)
    packed = torch.randint(0, 256, (b, m, n), dtype=torch.int32, generator=rng).to(torch.uint8)
    packed[0, :8, :] = torch.arange(256, dtype=torch.int32).to(torch.uint8).reshape(8, 32)
    out_shape = [b, m, n]
    out_shape[axis] *= 2
    out = torch.empty(out_shape, dtype=dst_torch, device="npu")
    compiled = _fp4_decode_3d_kernel[(1, )](packed.npu(), out, b, m, n, axis)
    assert "scf.for" not in compiled.asm["ttadapter"]
    ref = _ref_decode_e2m1_packed(packed, axis=axis).to(dst_torch)
    _assert_bit_exact_float(out, ref)


@pytest.mark.parametrize("dst_torch", [torch.float16, torch.bfloat16, torch.float32])
def test_fp4_to_fp_scaled_e8m0_all_256_codes(dst_torch):
    _require_910b()
    # Per-pair E8M0 covering all 256 codes (incl. 0 = 2^-127, 254 = 2^127, 255 = NaN)
    # against pairs spanning 0.0, -0.0, 0.5, 1.0, 6.0, -6.0.
    scales = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    for byte_pattern in (0x80, 0x10, 0x71, 0xF2):
        packed = torch.full((256, ), byte_pattern, dtype=torch.uint8)
        out = torch.empty(512, dtype=dst_torch, device="npu")
        _fp4_decode_1d_kernel[(1, )](packed.npu(), scales.npu(), out, 256, True, 256)
        raw_f64 = _ref_decode_e2m1_packed(packed).double()
        sf = _scale_factors_f64(scales, True).repeat_interleave(2)
        ref = (raw_f64 * sf).float().to(dst_torch)
        _assert_bit_exact_float(out, ref)

    # Per-32-value E8M0 (scale.shape[axis] * 16 == src.shape[axis]) on 2D axis=1 and axis=0.
    rng = torch.Generator().manual_seed(405)
    for axis in (1, 0):
        m, n = (16, 32) if axis == 1 else (32, 16)
        sm, sn = (16, 2) if axis == 1 else (2, 16)
        packed = torch.randint(0, 256, (m, n), dtype=torch.int32, generator=rng).to(torch.uint8)
        sc = torch.randint(120, 136, (sm, sn), dtype=torch.int32, generator=rng).to(torch.uint8)
        sc[0, 0] = 0
        sc[-1, -1] = 255
        om, on = (m, n * 2) if axis == 1 else (m * 2, n)
        out = torch.empty((om, on), dtype=dst_torch, device="npu")
        _fp4_decode_2d_kernel[(1, )](packed.npu(), sc.npu(), out, m, n, axis, True, sm, sn)
        raw_f64 = _ref_decode_e2m1_packed(packed, axis=axis).double()
        sf = _scale_factors_f64(sc, True).repeat_interleave(32, dim=axis)
        ref = (raw_f64 * sf).float().to(dst_torch)
        _assert_bit_exact_float(out, ref)


# ---------------------------------------------------------------------------
# 4. E2M1 Encode Exactness (fp_to_fp4: 65536 FP16/BF16, FP32, RTNE/RTZ, Roundtrip)
# ---------------------------------------------------------------------------


@triton.jit
def _fp4_encode_1d_kernel(src_ptr, dst_ptr, n_elems, BLOCK: tl.constexpr, ROUND: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src_ptr + offs, mask=offs < n_elems, other=0.0)
    packed = tl.fp_to_fp4(x, axis=-1, fp_downcast_rounding=ROUND)
    out_offs = tl.program_id(0) * (BLOCK // 2) + tl.arange(0, BLOCK // 2)
    tl.store(dst_ptr + out_offs, packed, mask=out_offs * 2 < n_elems)


@triton.jit
def _fp4_encode_2d_kernel(src_ptr, dst_ptr, M: tl.constexpr, N: tl.constexpr, AXIS: tl.constexpr, ROUND: tl.constexpr):
    r, c = tl.arange(0, M), tl.arange(0, N)
    x = tl.load(src_ptr + r[:, None] * N + c[None, :])
    packed = tl.fp_to_fp4(x, axis=AXIS, fp_downcast_rounding=ROUND)
    OM: tl.constexpr = M // 2 if (AXIS == 0 or AXIS == -2) else M
    ON: tl.constexpr = N // 2 if (AXIS == 1 or AXIS == -1) else N
    tl.store(dst_ptr + tl.arange(0, OM)[:, None] * ON + tl.arange(0, ON)[None, :], packed)


@pytest.mark.parametrize("src_torch", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rounding", ["rtne", "rtz"])
def test_fp_to_fp4_exhaustive_fp16_bf16(tmp_path, monkeypatch, src_torch, rounding):
    _require_910b()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    bits16 = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    src = bits16.view(src_torch)
    out = torch.empty(32768, dtype=torch.uint8, device="npu")
    _fp4_encode_1d_kernel.device_caches.clear()
    with pytest.warns(UserWarning, match=r"tl\.fp_to_fp4.*native=false"):
        compiled = _fp4_encode_1d_kernel[(65536 // 512, )](src.npu(), out, 65536, 512, rounding)
    assert "scf.for" not in compiled.asm["ttir"]
    assert "scf.for" not in compiled.asm["ttadapter"]
    expected = _ref_encode_e2m1_packed(src, axis=-1, rounding=rounding)
    assert torch.equal(out.cpu(), expected)


@pytest.mark.parametrize("rounding", ["rtne", "rtz"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fp_to_fp4_boundaries_and_specials(rounding, dtype):
    _require_910b()
    pts = [0.0, -0.0, math.inf, -math.inf, math.nan, -math.nan, 1e38, -1e38, 2**-126, -2**-126, 2**-149, -2**-149]
    if dtype == np.float64:
        pts.extend([2.**-1074, -2.**-1074, 2.**-1022, -2.**-1022, np.finfo(dtype).max, -np.finfo(dtype).max])
    critical = list(_E2M1_TABLE) + [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.5, 7.0]
    for v in critical:
        for sgn in (1.0, -1.0):
            x = dtype(sgn * v)
            pts.extend([x, np.nextafter(x, dtype(math.inf)), np.nextafter(x, dtype(-math.inf))])
    if len(pts) % 2:
        pts.append(0.0)
    src = torch.from_numpy(np.array(pts, dtype=dtype))
    out = torch.empty(src.numel() // 2, dtype=torch.uint8, device="npu")
    _fp4_encode_1d_kernel[(triton.cdiv(src.numel(), 256), )](src.npu(), out, src.numel(), 256, rounding)
    expected = _ref_encode_e2m1_packed(src, axis=-1, rounding=rounding)
    assert torch.equal(out.cpu(), expected)


@pytest.mark.parametrize("axis", [-1, 0])
@pytest.mark.parametrize("src_torch", [torch.float16, torch.bfloat16, torch.float32])
def test_fp_to_fp4_2d_axes_odd_tail_and_roundtrip(axis, src_torch):
    _require_910b()
    # All 16 E2M1 codes (including -0.0) roundtrip bit-exact across 2D axes.
    m, n = 16, 16
    vals16 = torch.tensor([_ref_decode_e2m1_nibble(i) for i in range(16)], dtype=src_torch)
    grid = vals16.repeat(16).reshape(m, n)
    om, on = (m // 2, n) if axis == 0 else (m, n // 2)
    packed = torch.empty((om, on), dtype=torch.uint8, device="npu")
    _fp4_encode_2d_kernel[(1, )](grid.npu(), packed, m, n, axis, "rtne")
    expected_packed = _ref_encode_e2m1_packed(grid, axis=axis, rounding="rtne")
    assert torch.equal(packed.cpu(), expected_packed)

    decoded = torch.empty((m, n), dtype=src_torch, device="npu")
    _fp4_decode_2d_kernel[(1, )](packed, packed, decoded, om, on, axis, False, om, on)
    _assert_bit_exact_float(decoded, grid)

    # Odd-tail zero-padding + guard sentinels on 1D encode.
    if axis == -1 and src_torch == torch.float32:
        n_odd = 37
        odd_src = torch.tensor([_ref_decode_e2m1_nibble(i % 16) for i in range(n_odd)], dtype=torch.float32)
        n_out = (n_odd + 1) // 2
        guard = torch.full((n_out + 32, ), 0xCC, dtype=torch.uint8, device="npu")
        _fp4_encode_1d_kernel[(1, )](odd_src.npu(), guard[16:-16], n_odd, 64, "rtne")
        got = guard.cpu()
        padded_ref = torch.cat([odd_src, torch.zeros(1, dtype=torch.float32)])
        assert torch.equal(got[16:-16], _ref_encode_e2m1_packed(padded_ref))
        assert torch.all(got[:16] == 0xCC) and torch.all(got[-16:] == 0xCC)


# ---------------------------------------------------------------------------
# 5. tl.dot_scaled with "e2m1" (9 Pairs, 4 k_pack, Scales, UB scf.for, IR)
# ---------------------------------------------------------------------------


@triton.jit
def _fp4_dot_scaled_2d(a_ptr, b_ptr, sa_ptr, sb_ptr, acc_ptr, out_ptr, MA: tl.constexpr, KA: tl.constexpr,
                       KB: tl.constexpr, NB: tl.constexpr, M: tl.constexpr, N: tl.constexpr, LFMT: tl.constexpr,
                       RFMT: tl.constexpr, LHS_K_PACK: tl.constexpr, RHS_K_PACK: tl.constexpr, HAS_SA: tl.constexpr,
                       HAS_SB: tl.constexpr, SA_M: tl.constexpr, SA_K: tl.constexpr, SB_N: tl.constexpr,
                       SB_K: tl.constexpr, HAS_ACC: tl.constexpr, FAST_MATH: tl.constexpr, GROUP_SIZE: tl.constexpr):
    a = tl.load(a_ptr + tl.arange(0, MA)[:, None] * KA + tl.arange(0, KA)[None, :])
    b = tl.load(b_ptr + tl.arange(0, KB)[:, None] * NB + tl.arange(0, NB)[None, :])
    sa = tl.load(sa_ptr + tl.arange(0, SA_M)[:, None] * SA_K + tl.arange(0, SA_K)[None, :]) if HAS_SA else None
    sb = tl.load(sb_ptr + tl.arange(0, SB_N)[:, None] * SB_K + tl.arange(0, SB_K)[None, :]) if HAS_SB else None
    acc = tl.load(acc_ptr + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]) if HAS_ACC else None
    y = tl.dot_scaled(a, sa, LFMT, b, sb, RFMT, acc=acc, fast_math=FAST_MATH, lhs_k_pack=LHS_K_PACK,
                      rhs_k_pack=RHS_K_PACK, out_dtype=tl.float32, group_size=GROUP_SIZE)
    tl.store(out_ptr + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :], y)


@triton.jit
def _fp4_dot_scaled_3d(a_ptr, b_ptr, sa_ptr, sb_ptr, out_ptr, BS: tl.constexpr, MA: tl.constexpr, KA: tl.constexpr,
                       KB: tl.constexpr, NB: tl.constexpr, M: tl.constexpr, N: tl.constexpr, LFMT: tl.constexpr,
                       RFMT: tl.constexpr, LHS_K_PACK: tl.constexpr, RHS_K_PACK: tl.constexpr, SCALE_K: tl.constexpr):
    bi = tl.arange(0, BS)
    a = tl.load(a_ptr + bi[:, None, None] * (MA * KA) + tl.arange(0, MA)[None, :, None] * KA +
                tl.arange(0, KA)[None, None, :])
    b = tl.load(b_ptr + bi[:, None, None] * (KB * NB) + tl.arange(0, KB)[None, :, None] * NB +
                tl.arange(0, NB)[None, None, :])
    sa = tl.load(sa_ptr + bi[:, None, None] * (M * SCALE_K) + tl.arange(0, M)[None, :, None] * SCALE_K +
                 tl.arange(0, SCALE_K)[None, None, :])
    sb = tl.load(sb_ptr + bi[:, None, None] * (N * SCALE_K) + tl.arange(0, N)[None, :, None] * SCALE_K +
                 tl.arange(0, SCALE_K)[None, None, :])
    y = tl.dot_scaled(a, sa, LFMT, b, sb, RFMT, lhs_k_pack=LHS_K_PACK, rhs_k_pack=RHS_K_PACK, out_dtype=tl.float32)
    tl.store(
        out_ptr + bi[:, None, None] * (M * N) + tl.arange(0, M)[None, :, None] * N + tl.arange(0, N)[None, None, :], y)


def _make_operand(logical_shape, fmt, is_lhs, k_pack, rng, as_typed_fp8=False, as_uint16=False):
    if fmt == "e2m1":
        pack_axis = (-1 if k_pack else -2) if is_lhs else (-2 if k_pack else -1)
        phys_shape = list(logical_shape)
        phys_shape[pack_axis] //= 2
        packed = torch.randint(0, 256, phys_shape, dtype=torch.int32, generator=rng).to(torch.uint8)
        ref = _ref_decode_e2m1_packed(packed, axis=pack_axis).double()
        return packed.npu(), ref
    raw = torch.randn(logical_shape, generator=rng) * 0.5
    if fmt in ("fp16", "bf16"):
        dt = torch.float16 if fmt == "fp16" else torch.bfloat16
        t = raw.to(dt)
        arg = triton.reinterpret(t.view(torch.int16).npu(), tl.uint16) if as_uint16 else t.npu()
        return arg, t.double()
    tl_fmt = tl.float8e4nv if fmt == "e4m3" else tl.float8e5
    codes = torch.tensor([_ref_encode_fp8(v, tl_fmt) for v in raw.reshape(-1).tolist()],
                         dtype=torch.uint8).reshape(logical_shape)
    ref = torch.tensor([_ref_decode_fp8(int(c), tl_fmt) for c in codes.reshape(-1).tolist()],
                       dtype=torch.float64).reshape(logical_shape)
    arg = triton.reinterpret(codes.npu(), tl_fmt) if as_typed_fp8 else codes.npu()
    return arg, ref


@pytest.mark.parametrize("lhs_fmt,rhs_fmt", _E2M1_PAIRS)
def test_dot_scaled_e2m1_all_9_format_pairs(lhs_fmt, rhs_fmt):
    _require_910b()
    rng = torch.Generator().manual_seed(2026)
    m, n, k = 32, 32, 64
    scale_k = k // 32
    ma, ka = m, (k // 2 if lhs_fmt == "e2m1" else k)
    kb, nb = (k // 2 if rhs_fmt == "e2m1" else k), n
    a_arg, a_ref = _make_operand((m, k), lhs_fmt, True, True, rng, as_typed_fp8=True)
    b_arg, b_ref = _make_operand((k, n), rhs_fmt, False, True, rng, as_typed_fp8=False)
    sa = torch.randint(125, 130, (m, scale_k), dtype=torch.int32, generator=rng).to(torch.uint8)
    sb = torch.randint(125, 130, (n, scale_k), dtype=torch.int32, generator=rng).to(torch.uint8)
    out = torch.empty((m, n), dtype=torch.float32, device="npu")
    _fp4_dot_scaled_2d[(1, )](a_arg, b_arg, sa.npu(), sb.npu(), out, out, ma, ka, kb, nb, m, n, lhs_fmt, rhs_fmt, True,
                              True, True, True, m, scale_k, n, scale_k, False, True, None)
    ref = _scaled_dot_reference(a_ref, b_ref, sa, sb)
    tol = (5e-2, 2e-2) if "bf16" in (lhs_fmt, rhs_fmt) else (1e-3, 1e-3)
    torch.testing.assert_close(out.cpu(), ref, atol=tol[0], rtol=tol[1])


@pytest.mark.parametrize("lhs_k_pack,rhs_k_pack", [(True, True), (False, True), (True, False), (False, False)])
@pytest.mark.parametrize("batched", [False, True])
def test_dot_scaled_e2m1_all_k_pack_2d_and_3d(lhs_k_pack, rhs_k_pack, batched):
    _require_910b()
    rng = torch.Generator().manual_seed(303)
    bs, m, n, k = 2, 32, 32, 64
    scale_k = k // 32
    ma = m if lhs_k_pack else m // 2
    ka = k // 2 if lhs_k_pack else k
    kb = k // 2 if rhs_k_pack else k
    nb = n if rhs_k_pack else n // 2
    shape_a = (bs, m, k) if batched else (m, k)
    shape_b = (bs, k, n) if batched else (k, n)
    shape_sa = (bs, m, scale_k) if batched else (m, scale_k)
    shape_sb = (bs, n, scale_k) if batched else (n, scale_k)
    shape_out = (bs, m, n) if batched else (m, n)

    a_arg, a_ref = _make_operand(shape_a, "e2m1", True, lhs_k_pack, rng)
    b_arg, b_ref = _make_operand(shape_b, "e2m1", False, rhs_k_pack, rng)
    sa = torch.randint(125, 130, shape_sa, dtype=torch.int32, generator=rng).to(torch.uint8)
    sb = torch.randint(125, 130, shape_sb, dtype=torch.int32, generator=rng).to(torch.uint8)
    out = torch.empty(shape_out, dtype=torch.float32, device="npu")
    if batched:
        _fp4_dot_scaled_3d[(1, )](a_arg, b_arg, sa.npu(), sb.npu(), out, bs, ma, ka, kb, nb, m, n, "e2m1", "e2m1",
                                  lhs_k_pack, rhs_k_pack, scale_k)
    else:
        _fp4_dot_scaled_2d[(1, )](a_arg, b_arg, sa.npu(), sb.npu(), out, out, ma, ka, kb, nb, m, n, "e2m1", "e2m1",
                                  lhs_k_pack, rhs_k_pack, True, True, m, scale_k, n, scale_k, False, True, None)
    ref = _scaled_dot_reference(a_ref, b_ref, sa, sb)
    torch.testing.assert_close(out.cpu(), ref, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("lhs_fmt,rhs_fmt,lhs_k_pack,rhs_k_pack", [
    ("e2m1", "bf16", False, True),
    ("e2m1", "fp16", False, True),
    ("bf16", "e2m1", True, False),
    ("fp16", "e2m1", True, False),
])
def test_dot_scaled_e2m1_non_k_pack_mixed(lhs_fmt, rhs_fmt, lhs_k_pack, rhs_k_pack):
    _require_910b()
    rng = torch.Generator().manual_seed(304)
    m, n, k = 32, 32, 64
    scale_k = k // 32
    ma = m // 2 if (lhs_fmt == "e2m1" and not lhs_k_pack) else m
    ka = k // 2 if (lhs_fmt == "e2m1" and lhs_k_pack) else k
    kb = k // 2 if (rhs_fmt == "e2m1" and rhs_k_pack) else k
    nb = n // 2 if (rhs_fmt == "e2m1" and not rhs_k_pack) else n
    a_arg, a_ref = _make_operand((m, k), lhs_fmt, True, lhs_k_pack, rng, as_uint16=(lhs_fmt == "fp16"))
    b_arg, b_ref = _make_operand((k, n), rhs_fmt, False, rhs_k_pack, rng, as_uint16=(rhs_fmt == "bf16"))
    sa = torch.randint(125, 130, (m, scale_k), dtype=torch.int32, generator=rng).to(torch.uint8)
    sb = torch.randint(125, 130, (n, scale_k), dtype=torch.int32, generator=rng).to(torch.uint8)
    out = torch.empty((m, n), dtype=torch.float32, device="npu")
    _fp4_dot_scaled_2d[(1, )](a_arg, b_arg, sa.npu(), sb.npu(), out, out, ma, ka, kb, nb, m, n, lhs_fmt, rhs_fmt,
                              lhs_k_pack, rhs_k_pack, True, True, m, scale_k, n, scale_k, False, True, None)
    ref = _scaled_dot_reference(a_ref, b_ref, sa, sb)
    tol = (5e-2, 2e-2) if "bf16" in (lhs_fmt, rhs_fmt) else (1e-3, 1e-3)
    torch.testing.assert_close(out.cpu(), ref, atol=tol[0], rtol=tol[1])


@pytest.mark.parametrize("mode", [
    "unscaled",
    "lhs_only",
    "rhs_only",
    "e8m0_cancel_0_254",
    "e8m0_nan_255",
    "e8m0_subnormal",
    "int8_fast_true",
    "int8_fast_false",
    "fp16_scale",
    "bf16_scale",
    "fp32_scale",
    "mixed_e8m0_fp32",
    "shared_broadcast",
    "group_size_64",
    "unequal_widths",
])
def test_dot_scaled_e2m1_scale_modes_and_extremes(mode):
    _require_910b()
    rng = torch.Generator().manual_seed(505)
    m, n, k = 32, 32, (128 if mode in ("group_size_64", "unequal_widths") else 64)
    if mode in ("e8m0_cancel_0_254", "e8m0_subnormal"):
        # Every E2M1 element is +0.5 (nibble 0x1 -> packed byte 0x11).
        a_u8 = torch.full((m, k // 2), 0x11, dtype=torch.uint8)
        b_u8 = torch.full((k // 2, n), 0x11, dtype=torch.uint8)
        a_arg, b_arg = a_u8.npu(), b_u8.npu()
        a_ref = _ref_decode_e2m1_packed(a_u8, axis=-1).double()
        b_ref = _ref_decode_e2m1_packed(b_u8, axis=-2).double()
    else:
        a_arg, a_ref = _make_operand((m, k), "e2m1", True, True, rng)
        b_arg, b_ref = _make_operand((k, n), "e2m1", False, True, rng)

    has_sa, has_sb = True, True
    fast_math = True
    group_size = None
    acc = None
    sa = sb = torch.ones((1, 1), dtype=torch.uint8)

    if mode == "unscaled":
        has_sa, has_sb = False, False
    elif mode == "lhs_only":
        sa = torch.randint(125, 130, (m, k // 32), dtype=torch.int32, generator=rng).to(torch.uint8)
        has_sb = False
    elif mode == "rhs_only":
        has_sa = False
        sb = torch.randint(125, 130, (n, k // 32), dtype=torch.int32, generator=rng).to(torch.uint8)
    elif mode == "e8m0_cancel_0_254":
        sa = torch.tensor([0, 254], dtype=torch.uint8).repeat(m, 1)
        sb = torch.tensor([254, 0], dtype=torch.uint8).repeat(n, 1)
    elif mode == "e8m0_nan_255":
        sa = torch.full((m, k // 32), 127, dtype=torch.uint8)
        sb = torch.full((n, k // 32), 128, dtype=torch.uint8)
        sa[3, 0] = 255
        sb[5, 1] = 255
    elif mode == "e8m0_subnormal":
        sa = torch.full((m, k // 32), 0, dtype=torch.uint8)
        sb = torch.full((n, k // 32), 127, dtype=torch.uint8)
    elif mode in ("int8_fast_true", "int8_fast_false"):
        fast_math = mode == "int8_fast_true"
        sa = torch.zeros((m, k // 32), dtype=torch.int8)
        sb = torch.ones((n, k // 32), dtype=torch.int8)
        sa[2, 0] = -1
    elif mode in ("fp16_scale", "bf16_scale", "fp32_scale"):
        dt = {"fp16_scale": torch.float16, "bf16_scale": torch.bfloat16, "fp32_scale": torch.float32}[mode]
        sa = (torch.randint(1, 5, (m, k // 32), generator=rng).float() * 0.25).to(dt)
        sb = (torch.randint(1, 5, (n, k // 32), generator=rng).float() * 0.5).to(dt)
        acc = torch.randn((m, n), dtype=torch.float32, generator=rng)
    elif mode == "mixed_e8m0_fp32":
        # Exercise E8M0 code 0 (2^-127) cancelling a large FP32 scale (2^100 -> 2^-24)
        # without subnormal DAZ flush, plus E8M0 code 255 (NaN sentinel).
        a_u8 = torch.randint(0, 256, (m, k // 2), dtype=torch.int32, generator=rng).to(torch.uint8)
        b_u8 = torch.randint(0, 256, (k // 2, n), dtype=torch.int32, generator=rng).to(torch.uint8)
        a_u8[0, :16] = 0x11
        b_u8[:16, 0] = 0x11
        a_arg, b_arg = a_u8.npu(), b_u8.npu()
        a_ref = _ref_decode_e2m1_packed(a_u8, axis=-1).double()
        b_ref = _ref_decode_e2m1_packed(b_u8, axis=-2).double()
        sa = torch.randint(125, 130, (m, k // 32), dtype=torch.int32, generator=rng).to(torch.uint8)
        sb = torch.randint(1, 5, (n, k // 32), generator=rng).float() * 0.25
        sa[0, 0] = 0
        sa[1, 0] = 255
        sb[0, 0] = float(2.0**100)
        sb[0, 1] = 0.0
    elif mode == "shared_broadcast":
        sa = torch.tensor([[126, 128]], dtype=torch.uint8)
        sb = torch.tensor([[127, 129]], dtype=torch.uint8)
    elif mode == "group_size_64":
        group_size = 64
        sa = torch.randint(125, 130, (m, 2), dtype=torch.int32, generator=rng).to(torch.uint8)
        sb = torch.randint(125, 130, (n, 2), dtype=torch.int32, generator=rng).to(torch.uint8)
    elif mode == "unequal_widths":
        sa = torch.randint(125, 130, (m, 4), dtype=torch.int32, generator=rng).to(torch.uint8)
        sb = torch.randint(1, 4, (n, 2), generator=rng).float() * 0.5

    out = torch.empty((m, n), dtype=torch.float32, device="npu")
    acc_arg = acc.npu() if acc is not None else out
    _fp4_dot_scaled_2d[(1, )](a_arg, b_arg, sa.npu(), sb.npu(), acc_arg, out, m, k // 2, k // 2, n, m, n, "e2m1",
                              "e2m1", True, True, has_sa, has_sb, sa.shape[0], sa.shape[1], sb.shape[0], sb.shape[1],
                              acc is not None, fast_math, group_size)
    ref = _scaled_dot_reference(a_ref, b_ref, sa if has_sa else None, sb if has_sb else None, fast_math=fast_math,
                                acc=acc)
    if mode == "e8m0_cancel_0_254":
        # Two groups of 32 products of 0.5*0.5 with cancelling scales = 8.0 + 8.0 = 16.0.
        assert torch.equal(out.cpu(), torch.full((m, n), 16.0, dtype=torch.float32))
    elif mode == "e8m0_subnormal":
        assert torch.equal(out.cpu(), ref)
    elif mode == "mixed_e8m0_fp32":
        got = out.cpu()
        assert torch.equal(got[0, 0], torch.tensor(2.0**-24, dtype=torch.float32))
        assert torch.isnan(got[1, :]).all()
        torch.testing.assert_close(got, ref, atol=1e-2, rtol=1e-2, equal_nan=True)
    else:
        torch.testing.assert_close(out.cpu(), ref, atol=1e-2, rtol=1e-2, equal_nan=True)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("packed,exponent,expected", [(0x11, 125, 2.), (0x22, 127, 32.)])
def test_dot_scaled_e2m1_mixed_exponents(packed, exponent, expected, reverse):
    _require_910b()
    # Two identical nibbles per byte, logical K=32. E8M0 code 0 means 2**-127.
    a = torch.full((16, 16), packed, dtype=torch.uint8, device="npu")
    sa = torch.zeros((16, 1), dtype=torch.uint8, device="npu")
    sb = torch.full((16, 1), 2.**exponent, dtype=torch.float32, device="npu")
    if reverse:
        sa, sb = sb, sa
    out = torch.empty((16, 16), dtype=torch.float32, device="npu")
    compiled = _fp4_dot_scaled_2d[(1, )](a, a, sa, sb, out, out, 16, 16, 16, 16, 16, 16, "e2m1", "e2m1", True, True,
                                         True, True, 16, 1, 16, 1, False, True, None)
    for stage in ("ttir", "ttadapter"):
        assert "scf.for" not in compiled.asm[stage] and "tensor.extract " not in compiled.asm[stage]
    assert torch.equal(out.cpu(), torch.full((16, 16), expected))


@pytest.mark.parametrize("k", [128, 256])
def test_dot_scaled_e2m1_multigroup_ub_guardrail(k):
    """Verify 64x64x128 (4 groups) and 64x64x256 (8 groups) width=32 fit in 192 KiB UB via runtime scf.for."""
    _require_910b()
    rng = torch.Generator().manual_seed(910)
    m, n = 64, 64
    scale_k = k // 32
    a_arg, a_ref = _make_operand((m, k), "e2m1", True, True, rng)
    b_arg, b_ref = _make_operand((k, n), "e2m1", False, True, rng)
    sa = torch.randint(125, 130, (m, scale_k), dtype=torch.int32, generator=rng).to(torch.uint8)
    sb = torch.randint(125, 130, (n, scale_k), dtype=torch.int32, generator=rng).to(torch.uint8)
    out = torch.empty((m, n), dtype=torch.float32, device="npu")
    compiled = _fp4_dot_scaled_2d[(1, )](a_arg, b_arg, sa.npu(), sb.npu(), out, out, m, k // 2, k // 2, n, m, n, "e2m1",
                                         "e2m1", True, True, True, True, m, scale_k, n, scale_k, False, True, None)
    assert "scf.for" in compiled.asm["ttir"]
    ref = _scaled_dot_reference(a_ref, b_ref, sa, sb)
    torch.testing.assert_close(out.cpu(), ref, atol=0.0, rtol=0.0)


def test_dot_scaled_e2m1_k_group_accumulation_order():
    _require_910b()
    m, n, k = 16, 32, 128
    # Only index 0 of each 32-element group is nonzero: [1, 1, -1, 1] encoded in low nibble.
    a_u8 = torch.zeros((m, k // 2), dtype=torch.uint8)
    for g, code in enumerate((0x02, 0x02, 0x0A, 0x02)):  # +1.0, +1.0, -1.0, +1.0
        a_u8[:, g * 16] = code
    b_u8 = torch.full((k // 2, n), 0x22, dtype=torch.uint8)  # all +1.0
    # In FP32, (((2**25 + 1) - 2**25) + 1) + acc(1) == 2.0.
    sa = torch.tensor([152, 127, 152, 127], dtype=torch.uint8).repeat(m, 1)
    acc = torch.ones((m, n), dtype=torch.float32)
    out = torch.full_like(acc, float("nan"), device="npu")
    _fp4_dot_scaled_2d[(1, )](a_u8.npu(), b_u8.npu(), sa.npu(), sa.npu(), acc.npu(), out, m, k // 2, k // 2, n, m, n,
                              "e2m1", "e2m1", True, True, True, False, m, 4, m, 4, True, False, None)
    assert torch.equal(out.cpu(), torch.full((m, n), 2.0, dtype=torch.float32))


@triton.jit
def _tutorial_02_fp4_matmul_kernel(a_ptr, as_ptr, b_ptr, c_ptr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    a = tl.load(a_ptr + offs_m[:, None] * (BK // 2) + tl.arange(0, BK // 2)[None, :])
    b = tl.load(b_ptr + offs_k[:, None] * BN + offs_n[None, :])
    a_scale = tl.load(as_ptr + offs_m[:, None] * (BK // 32) + tl.arange(0, BK // 32)[None, :])
    c = tl.dot_scaled(a, a_scale, "e2m1", b, None, "bf16")
    tl.store(c_ptr + offs_m[:, None] * BN + offs_n[None, :], c)


def test_dot_scaled_e2m1_02_fp4_tutorial_kernel(tmp_path, monkeypatch):
    _require_910b()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    rng = torch.Generator().manual_seed(204)
    bm = bn = bk = 64
    a_packed = torch.randint(0, 256, (bm, bk // 2), dtype=torch.int32, generator=rng).to(torch.uint8)
    b = (torch.rand(bk, bn, generator=rng) * 4 - 2).to(torch.bfloat16)
    ones = torch.full((bm, bk // 32), 127, dtype=torch.uint8)
    c = torch.empty((bm, bn), dtype=torch.float32, device="npu")
    _tutorial_02_fp4_matmul_kernel.device_caches.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compiled = _tutorial_02_fp4_matmul_kernel[(1, )](a_packed.npu(), ones.npu(), b.npu(), c, BM=bm, BN=bn, BK=bk)
    native_warns = [str(w.message) for w in caught if "native=false" in str(w.message)]
    assert len(native_warns) == 1
    assert "tl.dot_scaled: e2m1 x bf16" in native_warns[0]
    assert compiled.metadata.mix_mode in ("mix", "aic")
    assert re.search(r"linalg\.matmul\b.*xbf16.*xbf16.*xf32", compiled.asm["ttadapter"])
    ref = _ref_decode_e2m1_packed(a_packed, axis=-1) @ b.float()
    torch.testing.assert_close(c.cpu(), ref, rtol=2e-2, atol=1e-1)


@pytest.mark.parametrize("scaled", [True, False])
def test_dot_scaled_e2m1_single_warning_and_cube_ir(tmp_path, monkeypatch, scaled):
    _require_910b()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    m, n, k = 32, 32, 64
    rng = torch.Generator().manual_seed(707)
    a_arg, a_ref = _make_operand((m, k), "e2m1", True, True, rng)
    b_arg, b_ref = _make_operand((k, n), "e2m1", False, True, rng)
    sa = torch.full((m, k // 32), 127, dtype=torch.uint8)
    sb = torch.full((n, k // 32), 127, dtype=torch.uint8)
    out = torch.empty((m, n), dtype=torch.float32, device="npu")
    _fp4_dot_scaled_2d.device_caches.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compiled = _fp4_dot_scaled_2d[(1, )](a_arg, b_arg, sa.npu(), sb.npu(), out, out, m, k // 2, k // 2, n, m, n,
                                             "e2m1", "e2m1", True, True, scaled, scaled, m, k // 32, n, k // 32, False,
                                             True, None)
    native_warns = [str(w.message) for w in caught if "native=false" in str(w.message)]
    assert len(native_warns) == 1
    assert re.search(r"tl\.dot_scaled: e2m1 x e2m1.*native=false", native_warns[0])
    assert compiled.metadata.mix_mode in ("mix", "aic")
    assert re.search(r"linalg\.matmul\b.*xf16.*xf16.*xf32", compiled.asm["ttadapter"])
    ref = _scaled_dot_reference(a_ref, b_ref, sa if scaled else None, sb if scaled else None)
    torch.testing.assert_close(out.cpu(), ref, atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# 6. Diagnostics & Negative Tests (CompilationError)
# ---------------------------------------------------------------------------


@triton.jit
def _plain_dot_kernel(a_ptr, b_ptr, c_ptr):
    i, j, k = tl.arange(0, 16), tl.arange(0, 16), tl.arange(0, 32)
    a = tl.load(a_ptr + i[:, None] * 32 + k[None, :])
    b = tl.load(b_ptr + k[:, None] * 16 + j[None, :])
    tl.store(c_ptr + i[:, None] * 16 + j[None, :], tl.dot(a, b))


@pytest.mark.parametrize("lhs_dtype,rhs_dtype", [
    (torch.uint8, torch.uint8),
    (torch.uint8, torch.bfloat16),
    (torch.float16, torch.uint8),
    (torch.int8, torch.uint8),
])
def test_plain_dot_rejects_packed_uint8(lhs_dtype, rhs_dtype):
    _require_910b()
    a = torch.empty((16, 32), dtype=lhs_dtype, device="npu")
    b = torch.empty((32, 16), dtype=rhs_dtype, device="npu")
    c = torch.empty((16, 16), dtype=torch.float32, device="npu")
    with pytest.raises(triton.CompilationError) as exc:
        _plain_dot_kernel.warmup(a, b, c, grid=(1, ))
    assert "integer dot requires signed int8 x int8 -> int32" in f"{exc.value} {exc.value.__cause__}"


@triton.jit
def _neg_dot_scaled_kernel(a_ptr, b_ptr, sa_ptr, acc_ptr, out_ptr, MA: tl.constexpr, KA: tl.constexpr, KB: tl.constexpr,
                           NB: tl.constexpr, SM: tl.constexpr, SK: tl.constexpr, AM: tl.constexpr, AN: tl.constexpr,
                           LFMT: tl.constexpr, RFMT: tl.constexpr, LHS_K_PACK: tl.constexpr, RHS_K_PACK: tl.constexpr,
                           HAS_SA: tl.constexpr, HAS_ACC: tl.constexpr, OUT_DTYPE: tl.constexpr,
                           GROUP_SIZE: tl.constexpr, BOOL_SCALE: tl.constexpr = False):
    a = tl.load(a_ptr + tl.arange(0, MA)[:, None] * KA + tl.arange(0, KA)[None, :])
    b = tl.load(b_ptr + tl.arange(0, KB)[:, None] * NB + tl.arange(0, NB)[None, :])
    if HAS_SA:
        sa = tl.load(sa_ptr + tl.arange(0, SM)[:, None] * SK + tl.arange(0, SK)[None, :])
        if BOOL_SCALE:
            sa = sa != 0
    else:
        sa = None
    acc = tl.load(acc_ptr + tl.arange(0, AM)[:, None] * AN + tl.arange(0, AN)[None, :]) if HAS_ACC else None
    y = tl.dot_scaled(a, sa, LFMT, b, None, RFMT, acc=acc, lhs_k_pack=LHS_K_PACK, rhs_k_pack=RHS_K_PACK,
                      out_dtype=OUT_DTYPE, group_size=GROUP_SIZE)
    tl.store(out_ptr + tl.arange(0, 32)[:, None] * 32 + tl.arange(0, 32)[None, :], y)


@pytest.mark.parametrize("case,kwargs,substr", [
    ("e2m1_int8_storage", dict(a_dt=torch.int8, lfmt="e2m1", rfmt="e2m1"), "Unsupported lhs matrix dtype"),
    ("e2m1_fp16_storage", dict(a_dt=torch.float16, lfmt="e2m1", rfmt="e2m1"), "packed as uint8"),
    ("e2m1_int16_storage", dict(a_dt=torch.int16, lfmt="e2m1", rfmt="e2m1"), "Unsupported lhs matrix dtype"),
    ("non_e2m1_lhs_k_pack_false", dict(a_dt=torch.bfloat16, lfmt="bf16", rfmt="e2m1", lhs_k_pack=False,
                                       ka=64), "only mxfp4 inputs can be packed"),
    ("non_e2m1_rhs_k_pack_false", dict(b_dt=torch.bfloat16, lfmt="e2m1", rfmt="bf16", rhs_k_pack=False,
                                       kb=64), "only mxfp4 inputs can be packed"),
    ("logical_k_mismatch", dict(b_dt=torch.bfloat16, lfmt="e2m1", rfmt="bf16", ka=32, kb=32), "Reduction dimension"),
    ("odd_group_size_k_packed", dict(lfmt="e2m1", rfmt="e2m1", has_sa=False, group_size=1), "even scale group width"),
    ("non_divisor_group_size", dict(lfmt="e2m1", rfmt="e2m1", has_sa=False, group_size=48), "positive compile-time"),
    ("wrong_e8m0_count", dict(lfmt="e2m1", rfmt="e2m1", sk=1), "one scale per 32"),
    ("physical_m_scale_shape", dict(lfmt="e2m1", rfmt="e2m1", lhs_k_pack=False, ma=16, ka=64, sm=16,
                                    sk=2), "Invalid dot_scaled scale shape"),
    ("scale_int32", dict(lfmt="e2m1", rfmt="e2m1", sa_dt=torch.int32), "Invalid lhs_scale dtype"),
    ("scale_bool", dict(lfmt="e2m1", rfmt="e2m1", sa_dt=torch.bool, bool_scale=True), "Invalid lhs_scale dtype"),
    ("scale_fp64", dict(lfmt="e2m1", rfmt="e2m1", sa_dt=torch.float64), "Invalid lhs_scale dtype"),
    ("acc_wrong_shape", dict(lfmt="e2m1", rfmt="e2m1", has_acc=True, am=16, an=16), "expected accumulator shape"),
    ("acc_wrong_dtype", dict(lfmt="e2m1", rfmt="e2m1", has_acc=True,
                             acc_dt=torch.float16), "expected accumulator dtype"),
    ("out_dtype_int32", dict(lfmt="e2m1", rfmt="e2m1", out_dtype=tl.int32), "only supported for unscaled int8"),
    ("out_dtype_fp16_e2m1", dict(lfmt="e2m1", rfmt="e2m1", out_dtype=tl.float16), "Only float32 is supported"),
    ("out_dtype_fp16_e2m1_e4m3", dict(lfmt="e2m1", rfmt="e4m3", kb=64,
                                      out_dtype=tl.float16), "Only float32 is supported"),
    ("bad_tag_fp4", dict(lfmt="fp4", rfmt="e2m1"), "Invalid float format"),
    ("bad_tag_e4m3fn", dict(lfmt="e2m1", rfmt="e4m3fn"), "Invalid float format"),
    ("bad_tag_int4", dict(lfmt="int4", rfmt="e2m1"), 'dot_scaled does not support "int4" operands directly'),
])
def test_dot_scaled_e2m1_negative_diagnostics(case, kwargs, substr):
    _require_910b()
    ma = kwargs.get("ma", 32)
    ka = kwargs.get("ka", 32)
    kb = kwargs.get("kb", 32)
    nb = kwargs.get("nb", 32)
    sm = kwargs.get("sm", 32)
    sk = kwargs.get("sk", 2)
    am = kwargs.get("am", 32)
    an = kwargs.get("an", 32)
    a = torch.empty((ma, ka), dtype=kwargs.get("a_dt", torch.uint8), device="npu")
    b = torch.empty((kb, nb), dtype=kwargs.get("b_dt", torch.uint8), device="npu")
    sa = torch.empty((sm, sk), dtype=kwargs.get("sa_dt", torch.uint8), device="npu")
    acc = torch.empty((am, an), dtype=kwargs.get("acc_dt", torch.float32), device="npu")
    out = torch.empty((32, 32), dtype=torch.float32, device="npu")
    with pytest.raises(triton.CompilationError) as exc:
        _neg_dot_scaled_kernel.warmup(a, b, sa, acc, out, ma, ka, kb, nb, sm, sk, am, an, kwargs["lfmt"],
                                      kwargs["rfmt"], kwargs.get("lhs_k_pack", True), kwargs.get("rhs_k_pack", True),
                                      kwargs.get("has_sa", True), kwargs.get("has_acc", False),
                                      kwargs.get("out_dtype", tl.float32), kwargs.get("group_size", None),
                                      kwargs.get("bool_scale", False), grid=(1, ))
    assert substr in f"{exc.value} {exc.value.__cause__}", case


@pytest.mark.parametrize("case,fn,args,substr", [
    ("encode_odd_axis", "encode", (torch.float16, 15, -1, "rtne"), "must be even"),
    ("encode_bad_axis", "encode", (torch.float16, 16, 2, "rtne"), "axis 2 must be in"),
    ("encode_bool_axis", "encode", (torch.float16, 16, True, "rtne"), "axis True must be in"),
    ("encode_bad_rounding", "encode", (torch.float16, 16, -1, "rtn"), "rounding must be"),
    ("encode_int32", "encode", (torch.int32, 16, -1, "rtne"), "requires float16, bfloat16, float32, or float64"),
    ("decode_int8_src", "decode", (torch.int8, torch.uint8, 16, 16, tl.float16, -1), "requires uint8 packed input"),
    ("decode_fp64_out", "decode", (torch.uint8, torch.uint8, 16, 16, tl.float64, -1), "elem_type must be"),
    ("decode_bad_axis", "decode", (torch.uint8, torch.uint8, 16, 16, tl.float16, 2), "axis 2 must be in"),
    ("decode_bad_scale_dtype", "decode", (torch.uint8, torch.int8, 16, 16, tl.float16, -1), "scale must be uint8"),
    ("decode_bad_scale_shape", "decode", (torch.uint8, torch.uint8, 16, 4, tl.float16, -1), "scale.shape[0] must be"),
])
def test_fp_to_fp4_and_fp4_to_fp_scaled_negative_diagnostics(case, fn, args, substr):
    _require_910b()
    if fn == "encode":
        src_dt, n, axis, rounding = args

        @triton.jit
        def _bad_enc(x_ptr, y_ptr, N: tl.constexpr, AXIS: tl.constexpr, ROUND: tl.constexpr):
            x = tl.load(x_ptr + tl.arange(0, N))
            y = tl.fp_to_fp4(x, axis=AXIS, fp_downcast_rounding=ROUND)
            tl.store(y_ptr + tl.arange(0, 8), y)

        x = torch.empty(n, dtype=src_dt, device="npu")
        y = torch.empty(16, dtype=torch.uint8, device="npu")
        with pytest.raises(triton.CompilationError) as exc:
            _bad_enc.warmup(x, y, n, axis, rounding, grid=(1, ))
    else:
        src_dt, sc_dt, n, sn, elem_ty, axis = args

        @triton.jit
        def _bad_dec(x_ptr, s_ptr, y_ptr, N: tl.constexpr, SN: tl.constexpr, ELEM_TY: tl.constexpr, AXIS: tl.constexpr):
            x = tl.load(x_ptr + tl.arange(0, N))
            s = tl.load(s_ptr + tl.arange(0, SN))
            y = tl.fp4_to_fp_scaled(x, s, ELEM_TY, axis=AXIS)
            tl.store(y_ptr + tl.arange(0, N * 2), y)

        x = torch.empty(n, dtype=src_dt, device="npu")
        s = torch.empty(sn, dtype=sc_dt, device="npu")
        y = torch.empty(n * 2, dtype=torch.float32, device="npu")
        with pytest.raises(triton.CompilationError) as exc:
            _bad_dec.warmup(x, s, y, n, sn, elem_ty, axis, grid=(1, ))
    assert substr in f"{exc.value} {exc.value.__cause__}", case


# ---------------------------------------------------------------------------
# 7. 910C Cross-Compile, TRITON_INTERPRET=1 Smoke, & Ascend 950 Non-Regression
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_name",
                         ["decode_3d", "decode_3d_axis0", "encode_1d", "dot_k_packed", "dot_non_k_packed", "dot_3d"])
def test_ascend_910c_cross_compile_fp4(case_name):
    _require_910b()
    target = GPUTarget("npu", "Ascend910_9391", 0)
    if case_name in ("decode_3d", "decode_3d_axis0"):
        fn = _fp4_decode_3d_kernel
        signature = {"src_ptr": "*u8", "dst_ptr": "*fp16"}
        constants = dict(B=2, M=16, N=32, AXIS=0 if case_name == "decode_3d_axis0" else 1)
    elif case_name == "encode_1d":
        fn = _fp4_encode_1d_kernel
        signature = {"src_ptr": "*bf16", "dst_ptr": "*u8", "n_elems": "i32"}
        constants = dict(BLOCK=256, ROUND="rtz")
    else:
        k_packed = case_name == "dot_k_packed"
        size, groups = (64, 4) if k_packed else (32, 2)
        signature = dict(a_ptr="*u8", b_ptr="*u8", sa_ptr="*u8", sb_ptr="*u8")
        constants = dict(MA=size if k_packed else size // 2, KA=64, KB=size, NB=size, M=size, N=size, LFMT="e2m1",
                         RFMT="e2m1", LHS_K_PACK=k_packed, RHS_K_PACK=True)
        if case_name == "dot_3d":
            fn = _fp4_dot_scaled_3d
            constants.update(BS=2, SCALE_K=groups)
        else:
            fn = _fp4_dot_scaled_2d
            signature["acc_ptr"] = "*fp32"
            constants.update(HAS_SA=True, HAS_SB=True, SA_M=size, SA_K=groups, SB_N=size, SB_K=groups, HAS_ACC=False,
                             FAST_MATH=True, GROUP_SIZE=None)
        signature["out_ptr"] = "*fp32"
    src = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs=constants)
    compiled = triton.compile(src, target=target)
    assert compiled.asm["npubin"]


@pytest.mark.parametrize("fmt,code,packed_k", [("e2m1", 0x22, 16), ("e5m2", 0x3C, 32)])
@pytest.mark.parametrize("reverse", [False, True])
def test_interpreter_rebalances_extreme_bf16(fmt, code, packed_k, reverse):
    from triton.language.semantic import TritonSemantic
    from triton.runtime.ascend_interpreter import AscendInterpreterBuilder
    from triton.runtime.interpreter import TensorHandle

    def tile(data, dtype):
        return tl.tensor(TensorHandle(data, dtype), tl.block_type(dtype, list(data.shape)))

    semantic = TritonSemantic(AscendInterpreterBuilder())
    # BF16 0x7f00 is 2**127. Each product becomes 1 after scaling by 0.5 * 2**-126.
    a = np.full((16, 32), 0x7F00, dtype=np.uint16)
    b = np.full((packed_k, 16), code, dtype=np.uint8)
    sa = tile(np.full((16, 1), 0.5, dtype=np.float32), tl.float32)
    sb = tile(np.ones((16, 1), dtype=np.uint8), tl.uint8)
    lhs = (tile(a.T if reverse else a, tl.bfloat16), sa, "bf16")
    rhs = (tile(b.T if reverse else b, tl.uint8), sb, fmt)
    if reverse:
        lhs, rhs = rhs, lhs
    with pytest.warns(UserWarning, match="native=false"):
        out = semantic.dot_scaled(*lhs, *rhs, None, True, True, True, tl.float32)
    np.testing.assert_array_equal(out.handle.data, np.full((16, 16), 32., dtype=np.float32))


def test_interpreter_fp4_smoke():
    script = """
import torch
import triton
import triton.language as tl

@triton.jit
def _enc_dec_kernel(x_ptr, s_ptr, p_ptr, y_ptr):
    x = tl.load(x_ptr + tl.arange(0, 32))
    p = tl.fp_to_fp4(x, axis=-1, fp_downcast_rounding="rtne")
    tl.store(p_ptr + tl.arange(0, 16), p)
    s = tl.load(s_ptr + tl.arange(0, 1))
    y = tl.fp4_to_fp_scaled(p, s, tl.float32, axis=-1)
    tl.store(y_ptr + tl.arange(0, 32), y)

@triton.jit
def _decode_3d_kernel(src_ptr, dst_ptr, AXIS: tl.constexpr):
    p = tl.reshape(tl.load(src_ptr + tl.arange(0, 1024)), (2, 16, 32))
    y = tl.fp4_to_fp_scaled(p, None, tl.float32, axis=AXIS)
    tl.store(dst_ptr + tl.arange(0, 2048), tl.reshape(y, (2048,)))

@triton.jit
def _desc_8b_kernel(src_ptr, dst_ptr):
    in_d = tl.make_tensor_descriptor(src_ptr, shape=[4, 8], strides=[8, 1], block_shape=[8, 8], padding_option="zero")
    out_d = tl.make_tensor_descriptor(dst_ptr, shape=[8, 8], strides=[8, 1], block_shape=[8, 8], padding_option="zero")
    out_d.store([0, 0], in_d.load([0, 0]))

@triton.jit
def _dot_kernel(a_ptr, b_ptr, sa_ptr, sb_ptr, c_ptr, LHS_K_PACK: tl.constexpr, MA: tl.constexpr, KA: tl.constexpr):
    a = tl.load(a_ptr + tl.arange(0, MA)[:, None] * KA + tl.arange(0, KA)[None, :])
    b = tl.load(b_ptr + tl.arange(0, 32)[:, None] * 16 + tl.arange(0, 16)[None, :])
    sa = tl.load(sa_ptr + tl.arange(0, 16)[:, None] * 2 + tl.arange(0, 2)[None, :])
    sb = tl.load(sb_ptr + tl.arange(0, 16)[:, None] * 2 + tl.arange(0, 2)[None, :])
    c = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", lhs_k_pack=LHS_K_PACK, rhs_k_pack=True)
    tl.store(c_ptr + tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :], c)

@triton.jit
def _dot_mixed_kernel(a_ptr, b_ptr, sa_ptr, c_ptr, RFMT: tl.constexpr):
    a = tl.load(a_ptr + tl.arange(0, 16)[:, None] * 32 + tl.arange(0, 32)[None, :])
    b = tl.load(b_ptr + tl.arange(0, 64)[:, None] * 16 + tl.arange(0, 16)[None, :])
    sa = tl.load(sa_ptr + tl.arange(0, 16)[:, None] * 2 + tl.arange(0, 2)[None, :])
    c = tl.dot_scaled(a, sa, "e2m1", b, None, RFMT)
    tl.store(c_ptr + tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :], c)

x = torch.tensor([0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5,
                  2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 6.0, -6.0] * 2, dtype=torch.float16)
s = torch.tensor([128], dtype=torch.uint8)
p = torch.empty(16, dtype=torch.uint8)
y = torch.empty(32, dtype=torch.float32)
_enc_dec_kernel[(1, )](x, s, p, y)
assert torch.equal(y, x.float() * 2.0)
assert torch.signbit(y[1]).item()

codes = torch.arange(1024).to(torch.uint8).reshape(2, 16, 32)
lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])
for axis in (0, 1):
    decoded = torch.empty(2048, dtype=torch.float32)
    _decode_3d_kernel[(1, )](codes, decoded, axis)
    ref = lut[torch.stack((codes & 15, codes >> 4), dim=axis + 1).long()].flatten()
    assert torch.equal(decoded.view(torch.int32), ref.view(torch.int32))

src8 = torch.arange(32, dtype=torch.uint8).reshape(4, 8)
dst8 = torch.full((8, 8), 0x55, dtype=torch.uint8)
_desc_8b_kernel[(1, )](src8, dst8)
assert torch.equal(dst8[:4], src8) and torch.all(dst8[4:] == 0)

a_k = torch.full((16, 32), 0x22, dtype=torch.uint8)  # all 1.0
b_k = torch.full((32, 16), 0x11, dtype=torch.uint8)  # all 0.5
sa = torch.tensor([127, 128], dtype=torch.uint8).repeat(16, 1)
sb = torch.tensor([128, 127], dtype=torch.uint8).repeat(16, 1)
c = torch.empty((16, 16), dtype=torch.float32)
_dot_kernel[(1, )](a_k, b_k, sa, sb, c, True, 16, 32)
assert torch.equal(c, torch.full((16, 16), 64.0, dtype=torch.float32))

a_m = torch.full((8, 64), 0x22, dtype=torch.uint8)  # lhs_k_pack=False
c2 = torch.empty((16, 16), dtype=torch.float32)
_dot_kernel[(1, )](a_m, b_k, sa, sb, c2, False, 8, 64)
assert torch.equal(c2, torch.full((16, 16), 64.0, dtype=torch.float32))

b_bf16 = torch.full((64, 16), 0.5, dtype=torch.bfloat16)
c3 = torch.empty((16, 16), dtype=torch.float32)
_dot_mixed_kernel[(1, )](a_k, b_bf16, sa, c3, "bf16")
assert torch.equal(c3, torch.full((16, 16), 48.0, dtype=torch.float32))

b_e4m3 = torch.full((64, 16), 0x38, dtype=torch.uint8)  # 1.0 in E4M3FN
c4 = torch.empty((16, 16), dtype=torch.float32)
_dot_mixed_kernel[(1, )](a_k, b_e4m3, sa, c4, "e4m3")
assert torch.equal(c4, torch.full((16, 16), 96.0, dtype=torch.float32))
"""
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"Interpreter smoke failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


@pytest.mark.parametrize("batched", [False, True])
def test_ascend_950_fp4_ir_non_regression(batched):

    @triton.jit
    def _dot_scaled_950_e2m1(a_ptr, b_ptr, sa_ptr, sb_ptr, d_ptr):
        i, j, k = tl.arange(0, 16), tl.arange(0, 16), tl.arange(0, 16)
        a = tl.load(a_ptr + i[:, None] * 16 + k[None, :])
        b = tl.load(b_ptr + k[:, None] * 16 + j[None, :])
        sa = tl.load(sa_ptr + i[:, None] + tl.arange(0, 1)[None, :])
        sb = tl.load(sb_ptr + j[:, None] + tl.arange(0, 1)[None, :])
        y = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", out_dtype=tl.float32)
        tl.store(d_ptr + i[:, None] * 16 + j[None, :], y)

    signature = dict(a_ptr="*u8", b_ptr="*u8", sa_ptr="*u8", sb_ptr="*u8")
    if batched:
        constants = dict(BS=2, MA=8, KA=32, KB=32, NB=8, M=16, N=16, LFMT="e2m1", RFMT="e2m1", LHS_K_PACK=False,
                         RHS_K_PACK=False, SCALE_K=1)
        src = triton.compiler.ASTSource(fn=_fp4_dot_scaled_3d, signature=dict(signature, out_ptr="*fp32"),
                                        constexprs=constants)
    else:
        src = triton.compiler.ASTSource(fn=_dot_scaled_950_e2m1, signature=dict(signature, d_ptr="*fp32"),
                                        constexprs={})
    target = GPUTarget("npu", "Ascend910_9599", 0)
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
    assert "tt.dot_scaled" in ttir
    if batched:
        assert "tensor<2x16x16xf32>" in ttir
