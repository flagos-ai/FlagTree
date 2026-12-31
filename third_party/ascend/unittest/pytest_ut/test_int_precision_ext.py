# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
import math
import re
import struct

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.ascend.runtime.utils import get_byte_per_numel
from triton.backends.ascend.utils import (
    convert_dtype_to_numpy,
    convert_sigtype_to_int,
    is_ascend_910b_arch,
)
from triton.backends.compiler import DotSupport, GPUTarget
from triton.language.extra.cann import libdevice


def _require_910b(reason: str):
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip(reason)


def _npu_from_numpy(arr: np.ndarray) -> torch.Tensor:
    # Allocate unsigned tensors on CPU first (aclnnZero does not support u32/u64 on NPU).
    return torch.from_numpy(np.ascontiguousarray(arr)).npu()


def _empty_npu_like(shape, dtype: torch.dtype) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype).npu()


# ---------------------------------------------------------------------------
# Backend metadata & interpreter regression tests
# ---------------------------------------------------------------------------


def test_backend_unsigned_dtype_metadata():
    assert convert_sigtype_to_int("u1") == 30
    with pytest.raises(ValueError, match="Unsupported data type: i4"):
        convert_sigtype_to_int("i4")

    for torch_dtype, np_dtype, nbytes in (
        (torch.uint16, np.uint16, 2),
        (torch.uint32, np.uint32, 4),
        (torch.uint64, np.uint64, 8),
    ):
        assert get_byte_per_numel(torch_dtype) == nbytes
        assert convert_dtype_to_numpy(torch_dtype) is np_dtype


def test_interpreter_create_lshr_unsigned():
    from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

    builder = InterpreterBuilder()
    for np_dtype, tl_dtype, shift, expected in (
        (np.int8, tl.int8, 4, 0x0F),
        (np.int16, tl.int16, 8, 0x00FF),
        (np.int32, tl.int32, 16, 0x0000FFFF),
        (np.int64, tl.int64, 32, 0x00000000FFFFFFFF),
    ):
        lhs = TensorHandle(np.array([-1], dtype=np_dtype), tl_dtype)
        rhs = TensorHandle(np.array([shift], dtype=np_dtype), tl_dtype)
        out = builder.create_lshr(lhs, rhs)
        assert out.data.dtype == np_dtype
        assert int(out.data[0]) == expected
        assert int(lhs.data[0]) == -1


@pytest.mark.parametrize("dtype", [tl.int8, tl.uint8, tl.int16, tl.uint16, tl.int64], ids=str)
def test_interpreter_integer_to_bf16(dtype):
    from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

    values = np.array([0, 1, 127, dtype.get_int_max_value(), dtype.get_int_min_value()], dtype=dtype.name)
    got = InterpreterBuilder().cast_impl(TensorHandle(values, dtype), tl.bfloat16)
    expected = torch.from_numpy(values.astype(np.float32)).bfloat16().view(torch.uint16).numpy()
    assert got.data.dtype == np.uint16 and got.data[1] == 0x3f80
    np.testing.assert_array_equal(got.data, expected)


def test_interpreter_fp16_rtz_overflow():
    from triton._C.libtriton import ir
    from triton.runtime.interpreter import _convert_float

    values = np.array([65504., 65535., 65536., 70000., -65536., -70000.], dtype=np.float32)
    bits = _convert_float(values, tl.float32, tl.float16, ir.ROUNDING_MODE.RTZ)
    np.testing.assert_array_equal(bits, [0x7bff, 0x7bff, 0x7c00, 0x7c00, 0xfc00, 0xfc00])


# ---------------------------------------------------------------------------
# Unsigned integer widening (uint16 / uint32 -> wider int)
# ---------------------------------------------------------------------------


@triton.jit
def _cast_kernel(src, dst, n, BLOCK: tl.constexpr, SCALAR: tl.constexpr, USE_EXTENSION: tl.constexpr):
    i = tl.program_id(0) if SCALAR else tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    x = tl.load(src + i, mask=mask, other=0)
    dst_ty: tl.constexpr = dst.dtype.element_ty
    y = al.cast(x, dst_ty) if USE_EXTENSION else x.to(dst_ty)
    tl.store(dst + i, y, mask=mask)


@pytest.mark.parametrize("use_extension", [False, True])
@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("src_np,dst_np,dst_torch,values", [
    (np.uint16, np.int32, torch.int32, [0, 1, 255, 32767, 32768, 40000, 60000, 65535]),
    (np.uint16, np.uint32, torch.uint32, [0, 1, 255, 32767, 32768, 40000, 60000, 65535]),
    (np.uint16, np.int64, torch.int64, [0, 1, 255, 32767, 32768, 40000, 60000, 65535]),
    (np.uint16, np.uint64, torch.uint64, [0, 1, 255, 32767, 32768, 40000, 60000, 65535]),
    (np.uint32, np.int64, torch.int64, [0, 1, 65535, 2**31 - 1, 2**31, 3_000_000_000, 2**32 - 2, 2**32 - 1]),
    (np.uint32, np.uint64, torch.uint64, [0, 1, 65535, 2**31 - 1, 2**31, 3_000_000_000, 2**32 - 2, 2**32 - 1]),
])
def test_unsigned_integer_widening_zero_extends(src_np, dst_np, dst_torch, values, scalar, use_extension):
    _require_910b("910B/910C unsigned widening zero-extension")
    src_arr = np.array(values, dtype=src_np)
    expected = src_arr.astype(dst_np)
    src = _npu_from_numpy(src_arr)
    dst = _empty_npu_like(src.shape, dst_torch)
    block = 1 if scalar else 16
    _cast_kernel[(triton.cdiv(src.numel(), block), )](src, dst, src.numel(), block, scalar, use_extension)
    assert np.array_equal(dst.cpu().numpy(), expected)


@pytest.mark.parametrize("scalar", [True, False])
@pytest.mark.parametrize("dtype", [np.uint16, np.uint32])
def test_pointer_subtract_unsigned_offset(dtype, scalar):
    _require_910b("910B/910C unsigned pointer subtraction")

    @triton.jit
    def subtract(end_ptr, offsets, dst, SCALAR: tl.constexpr):
        i = tl.program_id(0) if SCALAR else tl.arange(0, 4)
        offset = tl.load(offsets + i)
        val = tl.load(end_ptr - offset)
        tl.store(dst + i, val)

    offsets = np.array([1, 100, 32768, 65535], dtype=dtype)
    buf = torch.arange(70000, dtype=torch.int32).npu()
    end_ptr = buf[65536:]
    dst = torch.empty(4, dtype=torch.int32, device="npu")
    h = subtract[(4 if scalar else 1, )](end_ptr, _npu_from_numpy(offsets), dst, scalar)
    assert np.array_equal(dst.cpu().numpy(), 65536 - offsets.astype(np.int64))

    ttir = h.asm["ttir"]
    offset_ty = "i64" if scalar else "tensor<4xi64>"
    neg = re.search(rf"(%\S+) = arith\.subi .* : {offset_ty}", ttir)
    assert neg, ttir
    assert re.search(rf"tt\.addptr %\S+, {re.escape(neg[1])} .*: .*, {offset_ty}", ttir), ttir


def test_interpreter_pointer_subtract_uint32_msb():
    from triton.language.semantic import TritonSemantic
    from triton.runtime.interpreter import InterpreterBuilder, InterpreterOptions

    builder = InterpreterBuilder()
    builder.options = InterpreterOptions(arch="Ascend910B")
    semantic = TritonSemantic(builder)
    # Use a synthetic byte address so neither offset requires a multi-GiB allocation.
    base = 1 << 32
    ptr = semantic.cast(semantic.to_tensor(base), tl.pointer_type(tl.uint8))
    for offset in (0x80000000, 0xFFFFFFFF):
        result = semantic.sub(ptr, semantic.scalar_constant(offset, tl.uint32), sanitize_overflow=False)
        assert result.handle.data.item() == base - offset


# ---------------------------------------------------------------------------
# Unsigned integer <-> floating-point software casts on 910B/910C
# ---------------------------------------------------------------------------


def _ref_uint_to_bf16_bits(v: int) -> int:
    if v == 0:
        return 0
    step = 1 << max(0, v.bit_length() - 8)
    q, r = divmod(v, step)
    if 2 * r > step or (2 * r == step and (q & 1)):
        q += 1
    exact = q * step
    return int(np.float32(exact).view(np.uint32) >> 16)


@pytest.mark.parametrize("use_extension", [False, True])
@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("dst_torch", [torch.float16, torch.bfloat16, torch.float32])
def test_uint16_to_float(dst_torch, scalar, use_extension):
    _require_910b("910B/910C uint16 to float cast")
    if scalar:
        vals = np.array([0, 1, 255, 2048, 2049, 32767, 32768, 65504, 65519, 65520, 65535], dtype=np.uint16)
    else:
        vals = np.arange(65536, dtype=np.uint16)
    src = _npu_from_numpy(vals)
    dst = _empty_npu_like(src.shape, dst_torch)
    block = 1 if scalar else 256
    _cast_kernel[(triton.cdiv(src.numel(), block), )](src, dst, src.numel(), block, scalar, use_extension)
    expected = torch.from_numpy(vals.astype(np.float32)).to(dst_torch)
    if dst_torch == torch.float32:
        assert torch.equal(dst.cpu().view(torch.int32), expected.view(torch.int32))
    else:
        assert torch.equal(dst.cpu().view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("use_extension", [False, True])
@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("dst_torch", [torch.float16, torch.bfloat16, torch.float32])
def test_uint32_to_float(dst_torch, scalar, use_extension):
    _require_910b("910B/910C uint32 to float cast")
    values = {
        0,
        1,
        2,
        65503,
        65504,
        65519,
        65520,
        65535,
        65536,
        (1 << 24) - 1,
        1 << 24,
        (1 << 24) + 1,
        (1 << 24) + 2,
        (1 << 24) + 3,
        (1 << 31) - 1,
        1 << 31,
        (1 << 31) + 1,
        3_000_000_000,
        (1 << 32) - 257,
        (1 << 32) - 256,
        (1 << 32) - 129,
        (1 << 32) - 128,
        (1 << 32) - 1,
    }
    if not scalar:
        for exp in range(8, 32):
            step = 1 << (exp - 7)
            for m in (128, 129, 192, 254, 255):
                mid = m * step + step // 2
                for delta in (-1, 0, 1):
                    v = mid + delta
                    if 0 <= v < (1 << 32):
                        values.add(v)
        for exp in range(24, 32):
            ulp = 1 << (exp - 23)
            half = ulp >> 1
            for m in (0, 1, (1 << 23) - 1):
                mid = (1 << exp) + m * ulp + half
                for delta in (-1, 0, 1):
                    v = mid + delta
                    if 0 <= v < (1 << 32):
                        values.add(v)
    vals = np.array(sorted(values), dtype=np.uint32)
    src = _npu_from_numpy(vals)
    dst = _empty_npu_like(src.shape, dst_torch)
    block = 1 if scalar else 256
    _cast_kernel[(triton.cdiv(src.numel(), block), )](src, dst, src.numel(), block, scalar, use_extension)
    actual = dst.cpu()
    if dst_torch == torch.float32:
        expected = vals.astype(np.float32)
        assert np.array_equal(actual.numpy().view(np.uint32), expected.view(np.uint32))
    elif dst_torch == torch.float16:
        expected = vals.astype(np.float32).astype(np.float16)
        assert np.array_equal(actual.numpy().view(np.uint16), expected.view(np.uint16))
    else:
        expected_bits = np.array([_ref_uint_to_bf16_bits(int(v)) for v in vals], dtype=np.uint16)
        assert np.array_equal(actual.view(torch.uint16).numpy(), expected_bits)


@pytest.mark.parametrize("use_extension", [False, True])
@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("dst_torch", [torch.float16, torch.bfloat16, torch.float32])
def test_uint64_to_float(dst_torch, scalar, use_extension):
    _require_910b("910B/910C uint64 to float cast")
    values = {
        0,
        1,
        65504,
        65519,
        65520,
        65535,
        0x102ffff,
        (1 << 32) - 1,
        1 << 32,
        (1 << 53) - 1,
        1 << 53,
        (1 << 63) - 1,
        1 << 63,
        0x8080000000000001,
        0x817fffffffffffff,
        (1 << 64) - 1,
    }
    for m in (0, 1, 2, 3, (1 << 23) - 2, (1 << 23) - 1):
        base = (1 << 63) + m * (1 << 40)
        for off in (0, 1 << 39):
            for delta in (-1, 0, 1):
                v = base + off + delta
                if 0 <= v < (1 << 64):
                    values.add(v)
    if dst_torch == torch.bfloat16 and not scalar:
        for exp in range(8, 64):
            step = 1 << (exp - 7)
            for m in (128, 129, 192, 254, 255):
                mid = m * step + step // 2
                for delta in (-1, 0, 1):
                    v = mid + delta
                    if 0 <= v < (1 << 64):
                        values.add(v)
    vals = np.array(sorted(values), dtype=np.uint64)
    src = _npu_from_numpy(vals)
    dst = _empty_npu_like(src.shape, dst_torch)
    block = 1 if scalar else 64
    _cast_kernel[(triton.cdiv(src.numel(), block), )](src, dst, src.numel(), block, scalar, use_extension)
    actual = dst.cpu()
    ref_f32 = vals.astype(np.float32)
    if dst_torch == torch.float32:
        assert np.array_equal(actual.numpy().view(np.uint32), ref_f32.view(np.uint32))
    elif dst_torch == torch.float16:
        assert np.array_equal(actual.numpy().view(np.uint16), ref_f32.astype(np.float16).view(np.uint16))
    else:
        expected_bits = np.array([_ref_uint_to_bf16_bits(int(v)) for v in vals], dtype=np.uint16)
        assert np.array_equal(actual.view(torch.uint16).numpy(), expected_bits)


@pytest.mark.parametrize("use_extension", [False, True])
@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("src_torch", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dst_torch,dst_np", [
    (torch.uint16, np.uint16),
    (torch.uint32, np.uint32),
    (torch.uint64, np.uint64),
])
def test_float_to_unsigned_int(src_torch, dst_torch, dst_np, scalar, use_extension):
    _require_910b("910B/910C float to unsigned int cast")
    base = [0.0, 0.25, 0.99, 1.0, 1.9, 255.5, 32767.0, 32768.0, 60000.0]
    if src_torch == torch.float16:
        vals = base + [65504.0]
    elif src_torch == torch.bfloat16:
        vals = base + [65280.0]
        if dst_torch in (torch.uint32, torch.uint64):
            vals += [2.**31 - 2.**24, 2.**31, 3.0 * 2.**30, 2.**32 - 2.**24]
        if dst_torch == torch.uint64:
            vals += [2.**63 - 2.**56, 2.**63, 2.**63 + 2.**56, 2.**64 - 2.**56]
    else:
        vals = base + [65535.0, 65535.996]
        if dst_torch in (torch.uint32, torch.uint64):
            vals += [2.**31 - 128.0, 2.**31, 3_000_000_000.0, 2.**32 - 256.0]
        if dst_torch == torch.uint64:
            vals += [2.**63 - 2.**39, 2.**63, 2.**63 + 2.**40, 2.**64 - 2.**40]
    src_cpu = torch.tensor(vals, dtype=src_torch)
    # Truncate exact float32 values in Python to avoid float->uint platform quirks.
    expected = np.array([int(math.trunc(v)) for v in src_cpu.float().tolist()], dtype=dst_np)
    src = src_cpu.npu()
    dst = _empty_npu_like(src.shape, dst_torch)
    block = 1 if scalar else 32
    _cast_kernel[(triton.cdiv(src.numel(), block), )](src, dst, src.numel(), block, scalar, use_extension)
    assert np.array_equal(dst.cpu().numpy(), expected)


# ---------------------------------------------------------------------------
# uint16 tl.max / tl.min reductions
# ---------------------------------------------------------------------------


@triton.jit
def _uint16_reduce_1d(src, out_max, out_min, N: tl.constexpr):
    x = tl.load(src + tl.arange(0, N))
    tl.store(out_max, tl.max(x, axis=0))
    tl.store(out_min, tl.min(x, axis=0))


@triton.jit
def _uint16_reduce_2d(src, out_max, out_min, M: tl.constexpr, N: tl.constexpr, AXIS: tl.constexpr,
                      KEEP_DIMS: tl.constexpr):
    i, j = tl.arange(0, M), tl.arange(0, N)
    x = tl.load(src + i[:, None] * N + j[None, :])
    mx = tl.max(x, axis=AXIS, keep_dims=KEEP_DIMS)
    mn = tl.min(x, axis=AXIS, keep_dims=KEEP_DIMS)
    if AXIS == 1:
        offs = i[:, None] if KEEP_DIMS else i
    else:
        offs = j[None, :] if KEEP_DIMS else j
    tl.store(out_max + offs, mx)
    tl.store(out_min + offs, mn)


@pytest.mark.parametrize("values", [
    [0, 1, 100, 32767, 32768, 45000, 60000, 65535],
    [0, 5, 17, 1024, 32766, 32767, 12345, 9],
    [32768, 32769, 40000, 50000, 65534, 65535, 33000, 60000],
])
def test_uint16_max_min_1d(values):
    _require_910b("910B/910C uint16 max/min reduction")
    arr = np.array(values, dtype=np.uint16)
    src = _npu_from_numpy(arr)
    out_max = _empty_npu_like((1, ), torch.uint16)
    out_min = _empty_npu_like((1, ), torch.uint16)
    _uint16_reduce_1d[(1, )](src, out_max, out_min, arr.size)
    assert int(out_max.cpu().numpy()[0]) == int(arr.max())
    assert int(out_min.cpu().numpy()[0]) == int(arr.min())


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("keep_dims", [False, True])
def test_uint16_max_min_2d(axis, keep_dims):
    _require_910b("910B/910C uint16 2D max/min reduction")
    rng = np.random.default_rng(921)
    arr = rng.integers(0, 65536, size=(8, 16), dtype=np.uint16)
    arr[0, 0] = 0
    arr[0, 1] = 65535
    arr[1, :] = np.arange(32760, 32776, dtype=np.uint16)
    src = _npu_from_numpy(arr)
    out_len = arr.shape[1 - axis]
    out_max = _empty_npu_like((out_len, ), torch.uint16)
    out_min = _empty_npu_like((out_len, ), torch.uint16)
    _uint16_reduce_2d[(1, )](src, out_max, out_min, arr.shape[0], arr.shape[1], axis, keep_dims)
    assert np.array_equal(out_max.cpu().numpy(), arr.max(axis=axis))
    assert np.array_equal(out_min.cpu().numpy(), arr.min(axis=axis))


# ---------------------------------------------------------------------------
# fp32 -> fp16 / bf16 RTZ (tensor & scalar, tl.cast & al.cast)
# ---------------------------------------------------------------------------


@triton.jit
def _fp32_rtz_kernel(src, dst, n, BLOCK: tl.constexpr, SCALAR: tl.constexpr, USE_EXTENSION: tl.constexpr):
    i = tl.program_id(0) if SCALAR else tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    x = tl.load(src + i, mask=mask, other=0.0)
    dst_ty: tl.constexpr = dst.dtype.element_ty
    if USE_EXTENSION:
        y = al.cast(x, dst_ty, fp_downcast_rounding="rtz")
    else:
        y = x.to(dst_ty, fp_downcast_rounding="rtz")
    tl.store(dst + i, y, mask=mask)


def _ref_f32_to_bf16_rtz_bits(x: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        return ((bits >> 16) & 0xFFFF) | 0x0040
    return (bits >> 16) & 0xFFFF


def _ref_f32_to_fp16_rtz_bits(x: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    abs_bits = bits & 0x7FFFFFFF
    sign16 = (bits >> 16) & 0x8000
    if abs_bits > 0x7F800000:
        return sign16 | 0x7E00 | ((bits >> 13) & 0x01FF)
    if abs_bits >= 0x47800000:
        return sign16 | 0x7C00
    if abs_bits < 0x33800000:
        return sign16
    if abs_bits < 0x38800000:
        exp = abs_bits >> 23
        sig = (abs_bits & 0x007FFFFF) | 0x00800000
        return sign16 | (sig >> (126 - exp))
    return sign16 | ((abs_bits - 0x38000000) >> 13)


@pytest.mark.parametrize("use_extension", [False, True])
@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("dst_torch", [torch.float16, torch.bfloat16])
def test_fp32_downcast_rtz_exact_bits(dst_torch, scalar, use_extension):
    _require_910b("910B/910C fp32 -> fp16/bf16 RTZ lowering")
    snan = struct.unpack("<f", struct.pack("<I", 0x7F800001))[0]
    f32_max = struct.unpack("<f", struct.pack("<I", 0x7F7FFFFF))[0]
    bf16_rtne_ovf = struct.unpack("<f", struct.pack("<I", 0x7F7F8000))[0]
    vals = [
        0.0,
        -0.0,
        1e-8,
        -1e-8,
        2**-24,
        -(2**-24),
        2**-24 * 1.999,
        -(2**-24 * 1.999),
        2**-14 - 2**-25,
        -(2**-14 - 2**-25),
        2**-14,
        -(2**-14),
        1.00146484375,
        -1.00146484375,
        1.01171875,
        -1.01171875,
        65504.0,
        -65504.0,
        65520.0,
        -65520.0,
        65535.99609375,
        -65535.99609375,
        70000.0,
        -70000.0,
        bf16_rtne_ovf,
        -bf16_rtne_ovf,
        f32_max,
        -f32_max,
        float("inf"),
        float("-inf"),
        float("nan"),
        snan,
    ]
    src = torch.tensor(vals, dtype=torch.float32, device="npu")
    dst = _empty_npu_like(src.shape, dst_torch)
    block = 1 if scalar else 32
    compiled = _fp32_rtz_kernel[(triton.cdiv(src.numel(), block), )](src, dst, src.numel(), block, scalar,
                                                                     use_extension)
    if not scalar:
        ir = compiled.asm["ttadapter"]
        assert "round_mode = #hfusion.round_mode<trunc>" in ir, ir
        assert not re.search(r"(?<!round_)mode\s*=\s*#hfusion\.round_mode", ir), ir
    actual_bits = dst.cpu().view(torch.uint16).numpy()
    ref_fn = _ref_f32_to_fp16_rtz_bits if dst_torch == torch.float16 else _ref_f32_to_bf16_rtz_bits
    for idx, val in enumerate(vals):
        got = int(actual_bits[idx])
        if math.isnan(val):
            exp_mask = 0x7C00 if dst_torch == torch.float16 else 0x7F80
            assert (got & 0x7FFF) > exp_mask, f"NaN turned non-NaN at idx={idx}: {hex(got)}"
        else:
            expected = ref_fn(val)
            assert got == expected, f"RTZ mismatch for {val} ({dst_torch}, scalar={scalar}): got {hex(got)}, want {hex(expected)}"


# ---------------------------------------------------------------------------
# INT4 recipes: W4A16 (int32 8x4-bit), W4A8 odd-tail, quantize/pack roundtrip
# ---------------------------------------------------------------------------


@triton.jit
def _int4_w4a16_dot(A, WP, S, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    offs_m = tl.arange(0, M)
    offs_k = tl.arange(0, K)
    offs_n = tl.arange(0, N)
    offs_n8 = tl.arange(0, N // 8)
    a = tl.load(A + offs_m[:, None] * K + offs_k[None, :])
    p = tl.load(WP + offs_k[:, None] * (N // 8) + offs_n8[None, :])
    scale = tl.load(S + offs_n)
    dst_ty: tl.constexpr = a.dtype
    w0 = ((p << 28) >> 28).to(dst_ty)
    w1 = ((p << 24) >> 28).to(dst_ty)
    w2 = ((p << 20) >> 28).to(dst_ty)
    w3 = ((p << 16) >> 28).to(dst_ty)
    w4 = ((p << 12) >> 28).to(dst_ty)
    w5 = ((p << 8) >> 28).to(dst_ty)
    w6 = ((p << 4) >> 28).to(dst_ty)
    w7 = (p >> 28).to(dst_ty)
    evens = tl.interleave(tl.interleave(w0, w4), tl.interleave(w2, w6))
    odds = tl.interleave(tl.interleave(w1, w5), tl.interleave(w3, w7))
    w = tl.interleave(evens, odds) * scale[None, :]
    c = tl.dot(a, w, out_dtype=tl.float32)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], c)


@pytest.mark.parametrize("act_dtype", [torch.float16, torch.bfloat16])
def test_int4_w4a16_int32_unpack_dot(act_dtype):
    _require_910b("910B/910C W4A16 int32 8x4-bit unpack dot")
    m, n, k = 32, 64, 32
    rng = torch.Generator().manual_seed(921)
    a = torch.randn((m, k), generator=rng, dtype=torch.float32).to(act_dtype)
    q = torch.randint(-8, 8, (k, n), generator=rng, dtype=torch.int32)
    packed = torch.zeros((k, n // 8), dtype=torch.int32)
    for idx in range(8):
        packed |= (q[:, idx::8] & 0xF) << (4 * idx)
    scale = (torch.rand((n, ), generator=rng, dtype=torch.float32) * 0.5 + 0.25).to(act_dtype)
    out = _empty_npu_like((m, n), torch.float32)
    _int4_w4a16_dot[(1, )](a.npu(), packed.npu(), scale.npu(), out, m, n, k, num_warps=1)
    w_ref = q.to(act_dtype) * scale[None, :]
    ref = a.float() @ w_ref.float()
    atol = 2e-2 if act_dtype == torch.float16 else 1e-1
    torch.testing.assert_close(out.cpu(), ref, atol=atol, rtol=1e-2)


@triton.jit
def _int4_w4a8_odd_tail(A, WP, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr):
    offs_m = tl.arange(0, M)
    offs_k = tl.arange(0, K)
    offs_n = tl.arange(0, BN)
    offs_n2 = tl.arange(0, BN // 2)
    n_bytes: tl.constexpr = (N + 1) // 2
    a = tl.load(A + offs_m[:, None] * K + offs_k[None, :])
    packed = tl.load(WP + offs_k[:, None] * n_bytes + offs_n2[None, :], mask=offs_n2[None, :] < n_bytes, other=0)
    lo = (packed << 4).to(tl.int8, bitcast=True) >> 4
    hi = packed.to(tl.int8, bitcast=True) >> 4
    w = tl.interleave(lo, hi)
    # Zero unused high nibble when N is odd and any padded columns past N.
    w = tl.where(offs_n[None, :] < N, w, tl.cast(0, tl.int8))
    c = tl.dot(a, w)
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], c, mask=offs_n[None, :] < N)


def test_int4_w4a8_odd_tail():
    _require_910b("910B/910C W4A8 odd-length INT4 tail")
    m, n, k, bn = 16, 19, 32, 32
    rng = torch.Generator().manual_seed(921)
    a = torch.randint(-128, 128, (m, k), generator=rng, dtype=torch.int8)
    w = torch.randint(-8, 8, (k, n), generator=rng, dtype=torch.int8)
    n_bytes = (n + 1) // 2
    packed = torch.zeros((k, n_bytes), dtype=torch.uint8)
    for col in range(n_bytes):
        lo = w[:, 2 * col].to(torch.uint8) & 0xF
        # Deliberately put a non-zero sentinel in the unused high nibble of the odd tail byte.
        hi = (w[:, 2 * col + 1].to(torch.uint8) & 0xF) if (2 * col + 1) < n else torch.full(
            (k, ), 0x7, dtype=torch.uint8)
        packed[:, col] = lo | (hi << 4)
    guard = torch.full((m * n + 32, ), -55555, dtype=torch.int32, device="npu")
    _int4_w4a8_odd_tail[(1, )](a.npu(), packed.npu(), guard[16:-16], m, n, k, bn, num_warps=1)
    res = guard.cpu()
    assert torch.equal(res[16:-16].reshape(m, n).long(), a.long() @ w.long())
    assert torch.all(res[:16] == -55555) and torch.all(res[-16:] == -55555)


@triton.jit
def _int4_quant_pack_roundtrip(X, SCALE, PACKED, UNPACKED, DEQUANT, N: tl.constexpr):
    offs = tl.arange(0, N)
    offs2 = tl.arange(0, N // 2)
    x = tl.load(X + offs)
    s = tl.load(SCALE)
    q = tl.clamp(libdevice.rint(x / s), -8.0, 7.0).to(tl.int8)
    even, odd = tl.split(tl.reshape(q, (N // 2, 2)))
    packed = (((odd & 0xF) << 4) | (even & 0xF)).to(tl.uint8)
    tl.store(PACKED + offs2, packed)
    lo = (packed << 4).to(tl.int8, bitcast=True) >> 4
    hi = packed.to(tl.int8, bitcast=True) >> 4
    unpacked = tl.interleave(lo, hi)
    tl.store(UNPACKED + offs, unpacked)
    tl.store(DEQUANT + offs, unpacked.to(tl.float32) * s)


def test_int4_quantize_pack_roundtrip():
    _require_910b("910B/910C INT4 quantize/pack roundtrip")
    n = 64
    rng = torch.Generator().manual_seed(921)
    x = torch.randn((n, ), generator=rng, dtype=torch.float32) * 3.5
    scale = (x.abs().max() / 7.0).reshape(1)
    packed = _empty_npu_like((n // 2, ), torch.uint8)
    unpacked = _empty_npu_like((n, ), torch.int8)
    dequant = _empty_npu_like((n, ), torch.float32)
    _int4_quant_pack_roundtrip[(1, )](x.npu(), scale.npu(), packed, unpacked, dequant, n)
    q_ref = torch.round(x / scale).clamp(-8.0, 7.0).to(torch.int8)
    p_ref = (((q_ref[1::2].to(torch.uint8) & 0xF) << 4) | (q_ref[0::2].to(torch.uint8) & 0xF)).to(torch.uint8)
    assert torch.equal(packed.cpu(), p_ref)
    assert torch.equal(unpacked.cpu(), q_ref)
    torch.testing.assert_close(dequant.cpu(), q_ref.float() * scale, atol=1e-6, rtol=0)


# ---------------------------------------------------------------------------
# uint8 8-byte tensor descriptor relaxation
# ---------------------------------------------------------------------------


@triton.jit
def _uint8_desc_copy(src_ptr, dst_ptr, IM, IN, YM, YN, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    src_desc = tl.make_tensor_descriptor(src_ptr, shape=[IM, IN], strides=[IN, 1], block_shape=[BM, BN],
                                         padding_option="zero")
    dst_desc = tl.make_tensor_descriptor(dst_ptr, shape=[YM, YN], strides=[YN, 1], block_shape=[BM, BN])
    tile = src_desc.load([pid_m * BM, pid_n * BN])
    dst_desc.store([pid_m * BM, pid_n * BN], tile)


def test_uint8_8byte_tensor_descriptor():
    _require_910b("910B/910C uint8 8-byte tensor descriptor")
    rows, cols, tile_rows = 33, 8, 8
    grid = (triton.cdiv(rows, tile_rows), 1)
    padded_rows = grid[0] * tile_rows
    src = torch.full((padded_rows, cols), 0x25, dtype=torch.uint8)
    src[:rows] = torch.arange(rows * cols, dtype=torch.int32).to(torch.uint8).reshape(rows, cols)
    src_npu = src.npu()

    loaded = torch.full_like(src, 0xA5).npu()
    _uint8_desc_copy[grid](src_npu, loaded, rows, cols, padded_rows, cols, tile_rows, cols)
    expected_load = torch.zeros_like(src)
    expected_load[:rows] = src[:rows]
    assert torch.equal(loaded.cpu(), expected_load)

    expected_store = torch.full((padded_rows + 2, cols), 0x55, dtype=torch.uint8)
    stored = expected_store.npu()
    expected_store[1:1 + rows] = src[:rows]
    _uint8_desc_copy[grid](src_npu, stored[1:], padded_rows, cols, rows, cols, tile_rows, cols)
    assert torch.equal(stored.cpu(), expected_store)


# ---------------------------------------------------------------------------
# tl.dot & tl.dot_scaled frontend diagnostics
# ---------------------------------------------------------------------------


@triton.jit
def _dot_with_out_dtype(A, B, C, OUT_DTYPE: tl.constexpr):
    i, j, k = tl.arange(0, 16), tl.arange(0, 16), tl.arange(0, 16)
    a = tl.load(A + i[:, None] * 16 + k[None, :])
    b = tl.load(B + k[:, None] * 16 + j[None, :])
    c = tl.dot(a, b, out_dtype=OUT_DTYPE)
    tl.store(C + i[:, None] * 16 + j[None, :], c)


def test_dot_fp64_frontend_diagnostic():
    _require_910b("910B/910C fp64 tl.dot rejection")
    a = _empty_npu_like((16, 16), torch.float64)
    b = _empty_npu_like((16, 16), torch.float64)
    c = _empty_npu_like((16, 16), torch.float64)
    with pytest.raises(triton.CompilationError) as exc:
        _dot_with_out_dtype.warmup(a, b, c, tl.float64, grid=(1, ), num_warps=1)
    assert "floating-point dot supports fp16, bf16, and fp32" in str(exc.value.__cause__)


@pytest.mark.parametrize("in_dtype,in_name", [
    (torch.float16, "fp16"),
    (torch.bfloat16, "bf16"),
    (torch.float32, "fp32"),
])
@pytest.mark.parametrize("out_dtype,out_torch,out_name,expected_substr", [
    (tl.int32, torch.int32, "int32", "supported out_dtype values are float32 and float16"),
    (tl.float64, torch.float64, "fp64", "supported out_dtype values are float32 and float16"),
    (tl.bfloat16, torch.bfloat16, "bf16", "out_dtype=bfloat16 is unsupported"),
])
def test_dot_invalid_out_dtype_diagnostic(in_dtype, in_name, out_dtype, out_torch, out_name, expected_substr):
    for arch in ("Ascend910B4", "Ascend910_9391", "Ascend910_9579"):
        cap = AscendBackend(GPUTarget("npu", arch, 0)).resolve_dot(in_name, in_name, out_name, 16, 16, 16)
        assert cap.support is DotSupport.UNSUPPORTED
        assert expected_substr in (cap.diag or "")
    a = _empty_npu_like((16, 16), in_dtype)
    b = _empty_npu_like((16, 16), in_dtype)
    c = _empty_npu_like((16, 16), out_torch)
    with pytest.raises(triton.CompilationError) as exc:
        _dot_with_out_dtype.warmup(a, b, c, out_dtype, grid=(1, ), num_warps=1)
    assert expected_substr in str(exc.value.__cause__)


@triton.jit
def _dot_scaled_int4(A, B, C, FMT_A: tl.constexpr, FMT_B: tl.constexpr):
    i, j, k = tl.arange(0, 16), tl.arange(0, 16), tl.arange(0, 32)
    a = tl.load(A + i[:, None] * 32 + k[None, :])
    b = tl.load(B + k[:, None] * 16 + j[None, :])
    c = tl.dot_scaled(a, None, FMT_A, b, None, FMT_B)
    tl.store(C + i[:, None] * 16 + j[None, :], c)


@pytest.mark.parametrize("fmt_a,fmt_b", [("int4", "int4"), ("int8", "int4"), ("int4", "int8")])
def test_dot_scaled_int4_diagnostic(fmt_a, fmt_b):
    a = _empty_npu_like((16, 32), torch.uint8 if fmt_a == "int4" else torch.int8)
    b = _empty_npu_like((32, 16), torch.uint8 if fmt_b == "int4" else torch.int8)
    c = _empty_npu_like((16, 16), torch.float32)
    with pytest.raises(triton.CompilationError) as exc:
        _dot_scaled_int4.warmup(a, b, c, fmt_a, fmt_b, grid=(1, ), num_warps=1)
    assert 'dot_scaled does not support "int4" operands directly' in str(exc.value.__cause__)
    assert "signed int8" in str(exc.value.__cause__)
