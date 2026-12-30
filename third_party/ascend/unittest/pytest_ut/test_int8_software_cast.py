# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
import math

import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.backends.ascend.utils import is_ascend_910b_arch
from triton.language.extra.cann import libdevice


@triton.jit
def _convert(src, dst, n, MODE: tl.constexpr, BLOCK: tl.constexpr, SCALAR: tl.constexpr = False):
    i = tl.program_id(0) if SCALAR else tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(src + i, i < n, other=0)
    dtype: tl.constexpr = dst.dtype.element_ty
    if MODE == "bits":
        result = value.to(dtype, bitcast=True)
    elif MODE == "saturate":
        result = value.to(dtype, overflow_mode="saturate")
    elif MODE == "floor":
        result = tl.floor(value).to(dtype, overflow_mode="saturate")
    elif MODE == "ceil":
        result = tl.ceil(value).to(dtype, overflow_mode="saturate")
    elif MODE == "round":
        result = libdevice.round(value.to(tl.float32)).to(dtype, overflow_mode="saturate")
    else:
        result = value.to(dtype)
    tl.store(dst + i, result, i <= n)


def _check(values, expected, mode, src_format=None, dst_format=None, scalar=False):
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B INT8 cast lowering")
    # One repeated element makes the last block partial. Write one padded
    # element, leaving two destination guards untouched.
    values = torch.cat((values, values[:1]))
    expected = torch.cat((expected, expected[:1], torch.tensor([0, 85, 85], dtype=expected.dtype)))
    x = values.npu()
    y = torch.full(expected.shape, 85, dtype=expected.dtype, device="npu")
    src = triton.reinterpret(x, src_format) if src_format is not None else x
    dst = triton.reinterpret(y, dst_format) if dst_format is not None else y
    block = 1 if scalar else 256
    _convert[(triton.cdiv(values.numel() + 1, block), )](src, dst, values.numel(), mode, block, scalar)
    assert torch.equal(y.cpu().view(torch.uint8), expected.view(torch.uint8))


# (fraction bits, exponent bias) for the independent numerical reference.
FP8_FORMATS = {
    tl.float8e4nv: (3, 7),
    tl.float8e5: (2, 15),
    tl.float8e4b8: (3, 8),
    tl.float8e5b16: (2, 16),
    tl.float8e4b15: (3, 15),
}


def _fp8_value(code, fmt):
    m, bias = FP8_FORMATS[fmt]
    mag = code & 127
    if fmt == tl.float8e4b15:
        mag = min(mag, 126)
    elif (fmt == tl.float8e4nv and mag == 127 or fmt == tl.float8e5 and mag > 124
          or fmt in (tl.float8e4b8, tl.float8e5b16) and code == 128):
        return math.nan
    if fmt == tl.float8e5 and mag == 124:
        return -math.inf if code & 128 else math.inf
    exponent, fraction = divmod(mag, 1 << m)
    significand = (1 if exponent else 0) + fraction / (1 << m)
    absolute = math.ldexp(significand, max(exponent, 1) - bias)
    return -absolute if code & 128 else absolute


def _integer(value, saturate):
    if math.isnan(value):
        return 0
    if math.isinf(value):
        return (127 if value > 0 else -128) if saturate else 0
    integer = math.trunc(value)
    return max(-128, min(127, integer)) if saturate else (integer + 128) % 256 - 128


@pytest.mark.parametrize("fmt", list(FP8_FORMATS), ids=str)
@pytest.mark.parametrize("op", ["encode", "decode", "saturate", "bits_in", "bits_out"])
def test_fp8_int8(fmt, op):
    raw = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    signed = raw.view(torch.int8)
    if op == "bits_in":
        _check(raw, signed, "bits", src_format=fmt)
    elif op == "bits_out":
        _check(signed, raw, "bits", dst_format=fmt)
    elif op == "encode":
        positive = [(c, _fp8_value(c, fmt)) for c in range(128) if math.isfinite(_fp8_value(c, fmt))]
        # Search the representable values; at a midpoint choose the even code.
        expected = []
        for v in signed.tolist():
            c, _ = min(positive, key=lambda cv: (abs(cv[1] - abs(v)), cv[0] % 2, cv[0]))
            expected.append(c | (128 if v < 0 else 0))
        _check(signed, torch.tensor(expected, dtype=torch.uint8), "default", dst_format=fmt)
    else:
        expected = [_integer(_fp8_value(c, fmt), op == "saturate") for c in range(256)]
        _check(raw, torch.tensor(expected, dtype=torch.int8), op, src_format=fmt)


@pytest.mark.parametrize("mode", ["encode", "default", "saturate"])
def test_fp64_int8(mode):
    if mode == "encode":
        src = torch.arange(-128, 128, dtype=torch.int32).to(torch.int8)
        _check(src, src.double(), "default")
        return
    integers = torch.arange(-260, 261, dtype=torch.float64)
    # Exercise both significand words at all exponents, including subnormals,
    # infinities and NaNs; integer neighbours detect double rounding via FP32.
    exp = torch.arange(2048, dtype=torch.int64) << 52
    fraction = torch.tensor([0, 1, 0xabcde12345678, 2**52 - 1], dtype=torch.int64)
    positive = (exp[:, None] | fraction).reshape(-1).view(torch.float64)
    rng = torch.Generator().manual_seed(0)
    words = torch.randint(0, 2**32, (2, 32768), dtype=torch.int64, generator=rng)
    arbitrary = ((words[0] << 32) | words[1]).view(torch.float64)
    src = torch.cat((integers, torch.nextafter(integers, torch.full_like(integers, -math.inf)),
                     torch.nextafter(integers, torch.full_like(integers, math.inf)), positive, -positive, arbitrary))
    expected = [_integer(v, mode == "saturate") for v in src.tolist()]
    _check(src, torch.tensor(expected, dtype=torch.int8), mode)


@pytest.mark.parametrize("mode", ["floor", "ceil", "round"])
def test_fp16_rounded_int8(mode):
    src = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.float16)
    wide = src.float()
    if mode == "round":
        expected = torch.copysign(torch.floor(wide.abs() + 0.5), wide)
    else:
        expected = wide.floor() if mode == "floor" else wide.ceil()
    _check(src, expected.nan_to_num(nan=0.).clamp(-128, 127).to(torch.int8), mode)


@triton.jit
def _block_copy(src, dst, N: tl.constexpr, B: tl.constexpr, PAD: tl.constexpr, RAW: tl.constexpr = False):
    x = tl.make_block_ptr(src, (N, ), (1, ), (0, ), (B, ), (0, ))
    y = tl.make_block_ptr(dst, (N + 1 if RAW else N, ), (1, ), (0, ), (B, ), (0, ))
    for _ in range(2):
        v = tl.load(x, boundary_check=(0, ), padding_option=PAD)
        tl.store(y, v.to(dst.dtype.element_ty, bitcast=RAW), boundary_check=(0, ))
        x = tl.advance(x, (B, ))
        y = tl.advance(y, (B, ))


@pytest.mark.parametrize("fmt", [tl.float8e4nv, tl.float64], ids=str)
def test_block_pointer_cast(fmt):
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B INT8 cast lowering")
    src = torch.arange(257, dtype=torch.int32).to(torch.int8)
    encoded = torch.zeros(260, dtype=torch.float64 if fmt == tl.float64 else torch.uint8, device="npu")
    arg = encoded if fmt == tl.float64 else triton.reinterpret(encoded, fmt)
    out = torch.full((260, ), -91, dtype=torch.int8, device="npu")
    _block_copy[(1, )](src.npu(), arg, 257, 256, "zero")
    _block_copy[(1, )](arg, out, 257, 256, "nan")
    if fmt == tl.float64:
        expected = src
    else:
        values = [_fp8_value(i, fmt) for i in range(127)]
        codes = [
            min(range(127), key=lambda i: (abs(values[i] - abs(v)), i % 2)) | (128 if v < 0 else 0)
            for v in src.tolist()
        ]
        expected = torch.tensor([_integer(_fp8_value(c, fmt), False) for c in codes], dtype=torch.int8)
    assert torch.equal(out.cpu()[:257], expected)
    assert out.cpu()[257:].tolist() == [-91] * 3
    raw_dtype = torch.uint64 if fmt == tl.float64 else torch.uint8
    raw = torch.zeros(260, dtype=raw_dtype).npu()
    _block_copy[(1, )](arg, raw, 257, 256, "nan", True)
    payload = raw.cpu()
    assert torch.equal(payload[:257], encoded.cpu().view(raw_dtype)[:257])
    padded = payload.view(torch.float64)[257].item() if fmt == tl.float64 else _fp8_value(payload[257].item(), fmt)
    assert math.isnan(padded)
    assert payload[258:].tolist() == [0, 0]


def test_scalar_fp64_int8():
    src = torch.arange(-128, 128, dtype=torch.int32).to(torch.int8)
    _check(src, src.double(), "default", scalar=True)
    x = torch.tensor([-math.inf, math.inf, math.nan, -128.999999, -0., 0., 127.999999, 2.**60], dtype=torch.float64)
    for mode in ("default", "saturate"):
        expected = torch.tensor([_integer(v, mode == "saturate") for v in x.tolist()], dtype=torch.int8)
        _check(x, expected, mode, scalar=True)


@triton.jit
def _uniform_fp64(src, dst, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x = tl.broadcast_to(tl.expand_dims(tl.load(src + row), 0), (BLOCK, ))
    tl.store(dst + row * BLOCK + tl.arange(0, BLOCK), x.to(tl.float64))


def test_uniform_int8_to_fp64():
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B INT8 cast lowering")
    x = torch.arange(-128, 128, dtype=torch.int32).to(torch.int8)
    result = torch.empty((256, 32), dtype=torch.float64, device="npu")
    _uniform_fp64[(256, )](x.npu(), result, 32)
    assert torch.equal(result.cpu(), x.double()[:, None].expand_as(result))


@triton.jit
def _mixed_fp8_fp16(src, native, dst, BLOCK: tl.constexpr):
    fp8_ptr = tl.make_block_ptr(src, (BLOCK, ), (1, ), (0, ), (BLOCK, ), (0, ))
    fp16_ptr = tl.make_block_ptr(native, (BLOCK, ), (1, ), (0, ), (BLOCK, ), (0, ))
    decoded = tl.load(fp8_ptr).to(tl.int8).to(tl.float16)
    tl.store(dst + tl.arange(0, BLOCK), decoded + tl.load(fp16_ptr))


def test_mixed_fp8_fp16_block_pointers():
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B software FP8 storage")
    raw = torch.arange(256, dtype=torch.uint8)
    native = torch.arange(256, dtype=torch.float16)
    out = torch.empty_like(native, device="npu")
    _mixed_fp8_fp16[(1, )](triton.reinterpret(raw.npu(), tl.float8e5), native.npu(), out, 256)
    decoded = [_integer(_fp8_value(code, tl.float8e5), False) for code in raw.tolist()]
    assert torch.equal(out.cpu(), torch.tensor(decoded) + native)


@triton.jit
def _fp8_literal(src, dst, OTHER: tl.constexpr):
    lanes = tl.arange(0, 32)
    value = tl.load(src + lanes, lanes == 0, other=OTHER)
    tl.store(dst + lanes, value.to(tl.uint8, bitcast=True))


@pytest.mark.parametrize("fmt, codes", [(tl.float8e4nv, (48, 127, 255, 127)), (tl.float8e5, (56, 124, 252, 126)),
                                        (tl.float8e4b8, (56, 128, 128, 128)), (tl.float8e5b16, (60, 128, 128, 128)),
                                        (tl.float8e4b15, (112, 126, 254, None))], ids=lambda x: str(x))
def test_fp8_memory_literals(fmt, codes):
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B software FP8 storage")
    raw = torch.ones(32, dtype=torch.uint8, device="npu")
    out = torch.empty_like(raw)
    for value, code in zip((0.5, math.inf, -math.inf, math.nan), codes):
        src = triton.reinterpret(raw, fmt)
        if code is None:
            with pytest.raises(triton.CompilationError) as exc:
                _fp8_literal[(1, )](src, out, value)
            assert "fp8e4b15 has no NaN encoding" in str(exc.value.__cause__)
        else:
            _fp8_literal[(1, )](src, out, value)
            assert out.cpu().tolist() == [1] + [code] * 31


@triton.jit
def _masked_fp8_literals(src, out, VALUES: tl.constexpr):
    i = tl.arange(0, 32)
    for row in tl.static_range(len(VALUES)):
        x = tl.load(src + i, i < 16, other=VALUES[row])
        tl.store(out + row * 32 + i, x.to(tl.uint8, bitcast=True))


@pytest.mark.parametrize("fmt", list(FP8_FORMATS), ids=str)
def test_masked_fp8_literals(fmt):
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B FP8 storage")
    values = (1., 1.5, -1.5, 128., 1.0625, 1.1875, 2.**-16, -2.**-30, -0.)
    finite = [(i, _fp8_value(i, fmt)) for i in range(128) if math.isfinite(_fp8_value(i, fmt))]
    unsigned_zero = fmt in (tl.float8e4b8, tl.float8e5b16)
    expected = []
    for value in values:
        code, _ = min(finite, key=lambda item: (abs(item[1] - abs(value)), item[0] % 2, item[0]))
        if (code or not unsigned_zero) and math.copysign(1., value) < 0:
            code |= 128
        expected.append([0] * 16 + [code] * 16)
    src = triton.reinterpret(torch.zeros(32, dtype=torch.uint8, device="npu"), fmt)
    out = torch.empty((len(values), 32), dtype=torch.uint8, device="npu")
    _masked_fp8_literals[(1, )](src, out, values)
    assert torch.equal(out.cpu(), torch.tensor(expected, dtype=torch.uint8))


@triton.jit
def _int8_bf16_dequant_direct(q_ptr, s_ptr, out_ptr, ROWS: tl.constexpr, COLS: tl.constexpr, COMMUTE: tl.constexpr):
    r = tl.arange(0, ROWS)[:, None]
    c = tl.arange(0, COLS)[None, :]
    q = tl.load(q_ptr + r * COLS + c)
    s = tl.load(s_ptr + r)
    out = (s * q.to(tl.bfloat16)) if COMMUTE else (q.to(tl.bfloat16) * s)
    tl.store(out_ptr + r * COLS + c, out)


@triton.jit
def _int8_bf16_dequant_wide(q_ptr, s_ptr, out_ptr, ROWS: tl.constexpr, COLS: tl.constexpr):
    r = tl.arange(0, ROWS)[:, None]
    c = tl.arange(0, COLS)[None, :]
    q = tl.load(q_ptr + r * COLS + c)
    s = tl.load(s_ptr + r)
    out = (q.to(tl.float32) * s.to(tl.float32)).to(tl.bfloat16)
    tl.store(out_ptr + r * COLS + c, out)


@triton.jit
def _int8_bf16_dequant_f32_consumer(q_ptr, s_ptr, out_ptr, ROWS: tl.constexpr, COLS: tl.constexpr):
    r = tl.arange(0, ROWS)[:, None]
    c = tl.arange(0, COLS)[None, :]
    q = tl.load(q_ptr + r * COLS + c)
    s = tl.load(s_ptr + r)
    # Final BF16 rounding of the product must be preserved before widening.
    out = (q.to(tl.bfloat16) * s).to(tl.float32)
    tl.store(out_ptr + r * COLS + c, out)


@pytest.mark.parametrize("commute", [False, True])
@pytest.mark.parametrize("unsigned", [False, True])
def test_int8_bf16_dequant_mul_promoted(commute, unsigned):
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B/910C exact-byte BF16 multiply promotion")
    rows, cols = 32, 256
    codes = (torch.arange(256, dtype=torch.uint8)
             if unsigned else torch.arange(-128, 128, dtype=torch.int32).to(torch.int8))
    q = codes[None, :].expand(rows, cols).contiguous().npu()
    # Cover normals, powers of two, rounding midpoints, subnormals, +-0, +-Inf, NaN, and overflow.
    scale_vals = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        1.0 / 3.0,
        -1.0 / 7.0,
        math.ldexp(1.0, -133),
        math.ldexp(-1.0, -133),
        math.ldexp(127.0, -133),
        math.ldexp(1.0, -126),
        math.ldexp(1.0, -125),
        1.0078125,
        -1.0078125,
        1.9921875,
        3.140625,
        -2.71875,
        0.00390625,
        -0.00390625,
        127.0,
        -128.0,
        256.0,
        -256.0,
        math.ldexp(1.0, 120),
        math.ldexp(255.0, 120),
        math.ldexp(-255.0, 120),
        math.ldexp(1.0, 126),
        math.ldexp(-1.0, 126),
        math.inf,
        -math.inf,
        math.nan,
    ]
    assert len(scale_vals) == rows
    s = torch.tensor(scale_vals, dtype=torch.bfloat16, device="npu")
    direct_out = torch.empty((rows, cols), dtype=torch.bfloat16, device="npu")
    wide_out = torch.empty((rows, cols), dtype=torch.bfloat16, device="npu")

    compiled = _int8_bf16_dequant_direct[(1, )](q, s, direct_out, rows, cols, commute)
    _int8_bf16_dequant_wide[(1, )](q, s, wide_out, rows, cols)

    got = direct_out.cpu()
    expected = wide_out.cpu()
    assert torch.equal(torch.isnan(got), torch.isnan(expected))
    finite_or_inf = ~torch.isnan(expected)
    assert torch.equal(got.view(torch.uint16)[finite_or_inf], expected.view(torch.uint16)[finite_or_inf])

    # Verify the lowered IR widens the byte operand directly to FP32 without an intermediate BF16 roundtrip.
    ttadapter = compiled.asm["ttadapter"]
    cast_op = "arith.uitofp" if unsigned else "arith.sitofp"
    assert f"{cast_op}" in ttadapter and "to tensor<32x256xf32>" in ttadapter
    assert "to tensor<32x256xbf16>" not in "\n".join(line for line in ttadapter.splitlines() if cast_op in line)
    assert "arith.mulf" in ttadapter and ": tensor<32x256xf32>" in ttadapter
    assert "arith.truncf" in ttadapter and "to tensor<32x256xbf16>" in ttadapter

    if not commute and not unsigned:
        # Confirm the product's BF16 rounding is preserved even when immediately widened to FP32.
        f32_out = torch.empty((rows, cols), dtype=torch.float32, device="npu")
        _int8_bf16_dequant_f32_consumer[(1, )](q, s, f32_out, rows, cols)
        got_f32 = f32_out.cpu()
        expected_f32 = expected.float()
        assert torch.equal(torch.isnan(got_f32), torch.isnan(expected_f32))
        assert torch.equal(got_f32.view(torch.uint32)[finite_or_inf], expected_f32.view(torch.uint32)[finite_or_inf])
