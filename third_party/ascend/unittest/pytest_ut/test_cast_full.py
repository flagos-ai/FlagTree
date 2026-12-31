# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import re

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
from triton.backends.ascend.utils import is_ascend_910b_arch
from triton.language.extra.cann import libdevice


@triton.jit
def _cast_modes(src, saturated, truncated, BLOCK: tl.constexpr, USE_EXTENSION: tl.constexpr,
                SHAPE: tl.constexpr = None):
    offsets = tl.arange(0, BLOCK)
    if SHAPE is not None:
        offsets = tl.reshape(offsets, SHAPE)
    x = tl.load(src + offsets)
    dtype: tl.constexpr = saturated.dtype.element_ty
    if USE_EXTENSION:
        clipped = al.cast(x, dtype, overflow_mode="saturate")
        wrapped = al.cast(x, dtype, overflow_mode="trunc")
    else:
        clipped = tl.cast(x, dtype, overflow_mode="saturate")
        wrapped = x.to(dtype, overflow_mode="trunc")
    tl.store(saturated + offsets, clipped)
    tl.store(truncated + offsets, wrapped)


@pytest.mark.parametrize("use_extension", [False, True])
@pytest.mark.parametrize("src_dtype, dst_dtype, values", [
    (torch.int16, torch.int8, [-32768, -129, -128, -1, 0, 127, 128, 32767]),
    (torch.int32, torch.int8, [-2**31, -129, -128, -1, 0, 127, 128, 2**31 - 1]),
    (torch.int8, torch.uint8, [-128, -127, -1, 0, 1, 64, 126, 127]),
    (torch.int8, torch.uint64, [-128, -127, -1, 0, 1, 64, 126, 127]),
    (torch.uint8, torch.int8, [0, 1, 126, 127, 128, 129, 254, 255]),
    (torch.uint16, torch.int8, [0, 127, 128, 255, 32767, 32768, 65534, 65535]),
    (torch.uint32, torch.int8, [0, 127, 128, 256, 2**31 - 1, 2**31, 2**32 - 2, 2**32 - 1]),
    (torch.uint64, torch.int8, [0, 127, 128, 256, 2**63 - 1, 2**63, 2**64 - 2, 2**64 - 1]),
    (torch.uint16, torch.uint8, [0, 1, 2**8 - 1, 2**8, 2**15 - 1, 2**15, 2**16 - 2, 2**16 - 1]),
    (torch.uint16, torch.int16, [0, 1, 2**15 - 2, 2**15 - 1, 2**15, 2**15 + 1, 2**16 - 2, 2**16 - 1]),
    (torch.uint32, torch.uint8, [0, 1, 2**8 - 1, 2**8, 2**31 - 1, 2**31, 2**32 - 2, 2**32 - 1]),
    (torch.uint32, torch.int16, [0, 1, 2**15 - 1, 2**15, 2**31 - 1, 2**31, 2**32 - 2, 2**32 - 1]),
    (torch.uint32, torch.uint16, [0, 1, 2**16 - 1, 2**16, 2**31 - 1, 2**31, 2**32 - 2, 2**32 - 1]),
    (torch.uint32, torch.int32, [0, 1, 2**31 - 2, 2**31 - 1, 2**31, 2**31 + 1, 2**32 - 2, 2**32 - 1]),
    (torch.uint64, torch.uint8, [0, 1, 2**8 - 1, 2**8, 2**63 - 1, 2**63, 2**64 - 2, 2**64 - 1]),
    (torch.uint64, torch.int16, [0, 1, 2**15 - 1, 2**15, 2**63 - 1, 2**63, 2**64 - 2, 2**64 - 1]),
    (torch.uint64, torch.uint16, [0, 1, 2**16 - 1, 2**16, 2**63 - 1, 2**63, 2**64 - 2, 2**64 - 1]),
    (torch.uint64, torch.int32, [0, 1, 2**31 - 1, 2**31, 2**63 - 1, 2**63, 2**64 - 2, 2**64 - 1]),
    (torch.uint64, torch.uint32, [0, 1, 2**32 - 1, 2**32, 2**63 - 1, 2**63, 2**64 - 2, 2**64 - 1]),
    (torch.uint64, torch.int64, [0, 1, 2**63 - 2, 2**63 - 1, 2**63, 2**63 + 1, 2**64 - 2, 2**64 - 1]),
    (torch.int64, torch.int8, [-2**63, -129, -128, -1, 0, 127, 128, 2**63 - 1]),
    (torch.int32, torch.uint8, [-2**31, -1, 0, 1, 254, 255, 256, 2**31 - 1]),
    (torch.int64, torch.int32, [-2**31 - 1, -2**31, -16777217, 0, 16777217, 2**31 - 2, 2**31 - 1, 2**31]),
])
def test_integer_cast_overflow_modes(src_dtype, dst_dtype, values, use_extension):
    src = torch.tensor(values, dtype=src_dtype)
    saturated = torch.empty(src.shape, dtype=dst_dtype, device="npu")
    truncated = torch.empty_like(saturated)
    _cast_modes[(1, )](src.npu(), saturated, truncated, src.numel(), use_extension)

    limits = torch.iinfo(dst_dtype)
    expected = torch.tensor([min(max(x, limits.min), limits.max) for x in values], dtype=dst_dtype)
    assert torch.equal(saturated.cpu(), expected)
    assert torch.equal(truncated.cpu(), src.to(dst_dtype))


@pytest.mark.parametrize("use_extension", [False, True])
@pytest.mark.parametrize("src_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_float_to_int8_overflow_modes(src_dtype, use_extension):
    src = torch.tensor([
        -float("inf"),
        -256.,
        -129.,
        -128.,
        -127.99,
        -1.99,
        -0.,
        0.,
        1.99,
        126.99,
        127.,
        128.,
        255.,
        256.,
        float("inf"),
        float("nan"),
    ], dtype=src_dtype)
    if src_dtype != torch.float16:
        limit = torch.tensor(2.**31, dtype=src_dtype)
        below = torch.nextafter(limit, torch.zeros_like(limit))
        above = torch.nextafter(limit, torch.full_like(limit, torch.inf))
        src = torch.cat((src, torch.stack((below, limit, above, -below, -limit, -above, limit * 2, -limit * 2)),
                         torch.tensor([x * sign for x in (2.**30 + 128, 2.**33, 2.**40, 2.**50) for sign in (-1., 1.)],
                                      dtype=src_dtype)))
    saturated = torch.empty(src.shape, dtype=torch.int8, device="npu")
    truncated = torch.empty_like(saturated)
    _cast_modes[(1, )](src.npu(), saturated, truncated, src.numel(), use_extension)
    f32 = src.float()
    expected = f32.nan_to_num(nan=0.).clamp(-128, 127).trunc().to(torch.int8)
    assert torch.equal(saturated.cpu(), expected)
    wrapped = [((int(x) + 128) % 256 - 128) if np.isfinite(x) else 0 for x in f32.tolist()]
    assert torch.equal(truncated.cpu(), torch.tensor(wrapped, dtype=torch.int8))


@triton.jit
def _uniform_byte_cast(src, dst, BLOCK: tl.constexpr, CONSTANT: tl.constexpr):
    i = tl.arange(0, BLOCK)
    if CONSTANT:
        x = tl.full((BLOCK, ), -129, src.dtype.element_ty)
    else:
        x = tl.broadcast_to(tl.load(src + tl.program_id(0)), (BLOCK, ))
    tl.store(dst + tl.program_id(0) * BLOCK + i, x.to(dst.dtype.element_ty, overflow_mode="saturate"))


@pytest.mark.parametrize(
    "src_dtype,dst_dtype,values",
    [(torch.int32, torch.int8, [-129, 128]),
     (torch.float16, torch.int8, [-129., 128., -float("inf"), float("inf"),
                                  float("nan")]), (torch.int8, torch.uint8, [-128, 127])])
def test_saturating_uniform_byte(src_dtype, dst_dtype, values):
    src = torch.tensor(values, dtype=src_dtype)
    out = torch.empty((src.numel(), 32), dtype=dst_dtype, device="npu")
    bounds = torch.iinfo(dst_dtype)
    _uniform_byte_cast[(src.numel(), )](src.npu(), out, 32, False)
    expected = src.float().nan_to_num(nan=0.).clamp(bounds.min, bounds.max).to(dst_dtype)
    assert torch.equal(out.cpu(), expected[:, None].expand_as(out))
    if dst_dtype == torch.int8:
        _uniform_byte_cast[(src.numel(), )](src.npu(), out, 32, True)
        assert torch.equal(out.cpu(), torch.full(out.shape, -128, dtype=torch.int8))


def test_float_to_int32_saturation_diagnostic():
    src = torch.empty(8, dtype=torch.float32, device="npu")
    dst = torch.empty_like(src, dtype=torch.int32)
    with pytest.raises(triton.CompilationError) as exc:
        _cast_modes.warmup(src, dst, dst, 8, False, grid=(1, ))
    assert "Saturating fp32 to int32 is unsupported" in str(exc.value.__cause__)


@triton.jit
def _ext_saturate_cast(src, dst, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    x = tl.load(src + i)
    tl.store(dst + i, al.cast(x, dst.dtype.element_ty, overflow_mode="saturate"))


@pytest.mark.parametrize("src_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dst_dtype,values,expected", [
    (torch.uint8, [-float("inf"), -10.5, -1.0, 0.0, 1.9, 255.0, 256.0,
                   float("inf"), float("nan")], [0, 0, 0, 0, 1, 255, 255, 255, 0]),
    (torch.int16, [-float("inf"), -40000.0, -32768.0, -1.9, 0.0, 32767.0, 40000.0,
                   float("inf"),
                   float("nan")], [-32768, -32768, -32768, -1, 0, 32767, 32767, 32767, 0]),
    (torch.int32, [-float("inf"), -3e9, -2147483648.0, -1.9, 0.0, 2147483520.0, 3e9,
                   float("inf"),
                   float("nan")], [-2147483648, -2147483648, -2147483648, -1, 0, 2147483520, 2147483647, 2147483647, 0
                                   ]),
])
def test_extension_float_to_int_saturate(src_dtype, dst_dtype, values, expected):
    if src_dtype == torch.float16 and dst_dtype == torch.int32:
        values = [-float("inf"), -40000.0, -1.5, 0.0, 1.5, 40000.0, float("inf"), float("nan")]
        expected = [-2147483648, -40000, -1, 0, 1, 40000, 2147483647, 0]
    elif src_dtype == torch.bfloat16 and dst_dtype == torch.int32:
        values = [-float("inf"), -3e9, -1.5, 0.0, 1.5, 3e9, float("inf"), float("nan")]
        expected = [-2147483648, -2147483648, -1, 0, 1, 2147483647, 2147483647, 0]
    pad = 16 - len(values)
    src = torch.tensor(values + [0.0] * pad, dtype=src_dtype)
    if src_dtype != torch.float32:
        f32 = src.float().cpu()
        info = torch.iinfo(dst_dtype)
        ref = []
        for v in f32[:len(values)].tolist():
            if np.isnan(v):
                ref.append(0)
            elif v <= info.min:
                ref.append(info.min)
            elif v >= info.max:
                ref.append(info.max)
            else:
                ref.append(int(np.trunc(v)))
        expected = ref
    out = torch.empty(16, dtype=dst_dtype, device="npu")
    _ext_saturate_cast[(1, )](src.npu(), out, 16)
    assert out.cpu().tolist()[:len(values)] == expected


@triton.jit
def _rint_int8_kernel(src, quantized, rounded, wrapped, BLOCK: tl.constexpr, SCALAR: tl.constexpr = False):
    i = tl.program_id(0) if SCALAR else tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src + i)
    rounded_value = libdevice.rint(x)
    tl.store(quantized + i, rounded_value.to(tl.int8, overflow_mode="saturate"))
    tl.store(rounded + i, rounded_value)
    tl.store(wrapped + i, rounded_value.to(tl.int8))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scalar", [False, True])
def test_910b_rint_int8(dtype, scalar):
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B nearest-even rounding")
    if scalar:
        x = torch.tensor(
            [-2.5, -1.5, -0.5, -0., 0., 0.5, 1.5, 2.5, 127.5, -129., 512., torch.inf, -torch.inf, torch.nan],
            dtype=dtype)
        tiny = torch.nextafter(torch.zeros(1, dtype=dtype), torch.ones(1, dtype=dtype))
        x = torch.cat((x, tiny, -tiny))
    elif dtype in (torch.float16, torch.bfloat16):
        x = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(dtype)
    else:
        ties = torch.arange(-130, 131, dtype=dtype) + 0.5
        values = torch.cat((ties, torch.nextafter(ties, -torch.inf * torch.ones_like(ties)),
                            torch.nextafter(ties, torch.inf * torch.ones_like(ties)),
                            torch.tensor([-0., -0.25, 2.**31, -2.**31, torch.inf, -torch.inf, torch.nan])))
        x = values.repeat(triton.cdiv(1024, values.numel()))[:1024]
    quantized = torch.empty(x.shape, dtype=torch.int8, device="npu")
    rounded = torch.empty(x.shape, dtype=dtype, device="npu")
    wrapped = torch.empty_like(quantized)
    block = 1 if scalar else 256
    _rint_int8_kernel[(x.numel() // block, )](x.npu(), quantized, rounded, wrapped, block, scalar)
    expected = torch.round(x)
    actual = rounded.cpu()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
    assert torch.equal(torch.signbit(actual[expected == 0]), torch.signbit(expected[expected == 0]))
    assert torch.equal(quantized.cpu(), expected.nan_to_num(nan=0.).clamp(-128, 127).to(torch.int8))
    in_i32 = torch.isfinite(expected) & (expected.float() >= -2.**31) & (expected.float() < 2.**31)
    assert torch.equal(wrapped.cpu()[in_i32], expected[in_i32].to(torch.int32).to(torch.int8))


@triton.jit
def _clamped_rint_int8(src, dst, BLOCK: tl.constexpr, CLAMP_FIRST: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src + offsets)
    if CLAMP_FIRST:
        rounded = libdevice.rint(tl.clamp(x, -128.0, 127.0))
    else:
        rounded = tl.minimum(tl.maximum(libdevice.rint(x.to(tl.float32)), -128.0), 127.0)
    tl.store(dst + offsets, rounded.to(tl.int8))


@pytest.mark.parametrize("dtype,clamp_first", [(torch.float16, True), (torch.bfloat16, True), (torch.float16, False)])
def test_910b_clamped_rint_int8_fusion(dtype, clamp_first):
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B clamped rounding fusion")
    values = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(dtype)
    src = values.npu()
    out = torch.empty_like(src, dtype=torch.int8)
    kernel = _clamped_rint_int8[(values.numel() // 64, )](src, out, 64, clamp_first)
    ir = kernel.asm["ttadapter"]
    assert re.search(r"hfusion\.cast .*round_mode<rint>.*tensor<64xf16>.* -> tensor<64xi8>", ir), ir
    for op in ("math.roundeven", "arith.fptosi", "arith.select"):
        assert op not in ir, ir
    # Ascend clamp applies minnum first; the explicit maxnum applies the lower bound first.
    nan_bound = 127. if clamp_first else -128.
    expected = values.float().nan_to_num(nan=nan_bound).clamp(-128, 127).round().to(torch.int8)
    assert torch.equal(out.cpu(), expected)


@pytest.mark.parametrize("src_dtype,dst_dtype", [(src, dst)
                                                 for src in (torch.int8, torch.float16, torch.float32)
                                                 for dst in (torch.int8, torch.float16, torch.float32)
                                                 if src != dst])
def test_cast_high_priority_dtype(src_dtype, dst_dtype):
    shape = (8, 32, 32)
    lanes = torch.arange(int(np.prod(shape)), dtype=torch.int32).reshape(shape)
    src = lanes.to(torch.int8) if src_dtype == torch.int8 else ((lanes - 4096) / 8).to(src_dtype)
    sat = torch.empty(shape, dtype=dst_dtype, device="npu")
    trunc = torch.empty_like(sat)
    _cast_modes[(1, )](src.npu(), sat, trunc, src.numel(), False, shape)
    if dst_dtype == torch.int8:
        ref = src.trunc().to(torch.int32)
        assert torch.equal(sat.cpu(), ref.clamp(-128, 127).to(dst_dtype))
        assert torch.equal(trunc.cpu(), ref.to(dst_dtype))
    else:
        expected = src.to(dst_dtype)
        assert torch.equal(sat.cpu(), expected)
        assert torch.equal(trunc.cpu(), expected)


@triton.jit
def _int32_to_bf16(src, dst, n, BLOCK: tl.constexpr, MODE: tl.constexpr):
    i = tl.program_id(0) if MODE == "scalar" else tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src + i, i < n, other=0)
    y = al.cast(x, tl.bfloat16) if MODE == "extension" else x.to(tl.bfloat16)
    tl.store(dst + i, y, i < n)


@pytest.mark.parametrize("mode", ["tensor", "extension", "scalar"])
def test_int32_to_bf16_rtne(mode):
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B signed INT32 conversion")
    # Every integral BF16 midpoint and both neighbors, including binade boundaries.
    values = {0, 1, -1, -(2**31), 2**31 - 1}
    for exponent in range(8, 31):
        step = 1 << (exponent - 7)
        for mantissa in range(128, 256):
            midpoint = mantissa * step + step // 2
            for delta in (-1, 0, 1):
                values.update((midpoint + delta, -midpoint - delta))

    def reference(x):
        # Keep eight significant bits. A reference through FP32 would hide double rounding.
        step = 1 << max(0, abs(x).bit_length() - 8)
        q, r = divmod(abs(x), step)
        if 2 * r > step or (2 * r == step and q % 2):
            q += 1
        return (-q if x < 0 else q) * step

    src = torch.tensor(sorted(values), dtype=torch.int32)
    expected = torch.tensor([reference(x) for x in src.tolist()], dtype=torch.int64)
    dst = torch.full((src.numel() + 32, ), 85, dtype=torch.bfloat16, device="npu")
    block = 1 if mode == "scalar" else 256
    _int32_to_bf16[(triton.cdiv(src.numel(), block), )](src.npu(), dst[16:-16], src.numel(), block, mode)
    actual = dst.cpu()
    assert torch.equal(actual[16:-16].double(), expected.double())
    assert torch.all(actual[:16] == 85) and torch.all(actual[-16:] == 85)


@pytest.mark.parametrize("dst_dtype",
                         [torch.int16, torch.int32, torch.int64, torch.float16, torch.bfloat16, torch.float32])
def test_int8_all_encodings_widening(dst_dtype):
    src = torch.arange(-128, 128, dtype=torch.int32).to(torch.int8)
    sat = torch.empty(src.shape, dtype=dst_dtype, device="npu")
    trunc = torch.empty_like(sat)
    _cast_modes[(1, )](src.npu(), sat, trunc, src.numel(), False)
    expected = src.to(dst_dtype)
    assert torch.equal(sat.cpu(), expected)
    assert torch.equal(trunc.cpu(), expected)


def test_int8_to_uint8_3d_saturate():
    shape = (8, 32, 32)
    src = (torch.arange(int(np.prod(shape)), dtype=torch.int32) - 128).to(torch.int8).reshape(shape)
    sat = torch.empty(shape, dtype=torch.uint8, device="npu")
    trunc = torch.empty_like(sat)
    _cast_modes[(1, )](src.npu(), sat, trunc, src.numel(), False, shape)
    assert torch.equal(sat.cpu(), src.int().clamp(0, 255).to(torch.uint8))
    assert torch.equal(trunc.cpu(), src.to(torch.uint8))
