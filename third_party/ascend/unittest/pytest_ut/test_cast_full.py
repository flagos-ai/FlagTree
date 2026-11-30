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

import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
from triton.language.extra.cann import libdevice

import torch
import torch_npu
import pytest
import test_common

Dimensions = tuple[int, int, int]


@triton.jit
def cast_to_bool(output_ptr, x_ptr, dims: Dimensions, overflow_mode: tl.constexpr):
    xidx = tl.arange(0, dims.XB)
    yidx = tl.arange(0, dims.YB)
    zidx = tl.arange(0, dims.ZB)
    idx = xidx[:, None, None] * YB * ZB + yidx[None, :, None] * ZB + zidx[None, None, :]

    X = tl.load(x_ptr + idx)
    overflow_mode = "trunc" if overflow_mode == 0 else "saturate"
    ret = tl.cast(X, dtype=tl.int1, overflow_mode=overflow_mode)

    tl.store(output_ptr + idx, ret)


@triton.jit
def cast_to_i8(output_ptr, x_ptr, dims: Dimensions, overflow_mode: tl.constexpr):
    xidx = tl.arange(0, dims.XB)
    yidx = tl.arange(0, dims.YB)
    zidx = tl.arange(0, dims.ZB)
    idx = xidx[:, None, None] * YB * ZB + yidx[None, :, None] * ZB + zidx[None, None, :]

    X = tl.load(x_ptr + idx)
    overflow_mode = "trunc" if overflow_mode == 0 else "saturate"
    ret = tl.cast(X, dtype=tl.int8, overflow_mode=overflow_mode)

    tl.store(output_ptr + idx, ret)


def cast_to_i16(output_ptr, x_ptr, dims: Dimensions, overflow_mode: tl.constexpr):
    xidx = tl.arange(0, dims.XB)
    yidx = tl.arange(0, dims.YB)
    zidx = tl.arange(0, dims.ZB)
    idx = xidx[:, None, None] * YB * ZB + yidx[None, :, None] * ZB + zidx[None, None, :]

    X = tl.load(x_ptr + idx)
    overflow_mode = "trunc" if overflow_mode == 0 else "saturate"
    ret = tl.cast(X, dtype=tl.int16, overflow_mode=overflow_mode)

    tl.store(output_ptr + idx, ret)


@triton.jit
def cast_to_i32(output_ptr, x_ptr, dims: Dimensions, overflow_mode: tl.constexpr):
    xidx = tl.arange(0, dims.XB)
    yidx = tl.arange(0, dims.YB)
    zidx = tl.arange(0, dims.ZB)
    idx = xidx[:, None, None] * YB * ZB + yidx[None, :, None] * ZB + zidx[None, None, :]

    X = tl.load(x_ptr + idx)
    overflow_mode = "trunc" if overflow_mode == 0 else "saturate"
    ret = tl.cast(X, dtype=tl.int32, overflow_mode=overflow_mode)

    tl.store(output_ptr + idx, ret)


@triton.jit
def cast_to_i64(output_ptr, x_ptr, dims: Dimensions, overflow_mode: tl.constexpr):
    xidx = tl.arange(0, dims.XB)
    yidx = tl.arange(0, dims.YB)
    zidx = tl.arange(0, dims.ZB)
    idx = xidx[:, None, None] * YB * ZB + yidx[None, :, None] * ZB + zidx[None, None, :]

    X = tl.load(x_ptr + idx)
    overflow_mode = "trunc" if overflow_mode == 0 else "saturate"
    ret = tl.cast(X, dtype=tl.int64, overflow_mode=overflow_mode)

    tl.store(output_ptr + idx, ret)


@triton.jit
def cast_to_fp32(output_ptr, x_ptr, dims: Dimensions, overflow_mode: tl.constexpr):
    xidx = tl.arange(0, dims.XB)
    yidx = tl.arange(0, dims.YB)
    zidx = tl.arange(0, dims.ZB)
    idx = xidx[:, None, None] * YB * ZB + yidx[None, :, None] * ZB + zidx[None, None, :]

    X = tl.load(x_ptr + idx)
    overflow_mode = "trunc" if overflow_mode == 0 else "saturate"
    ret = tl.cast(X, dtype=tl.float32, overflow_mode=overflow_mode)

    tl.store(output_ptr + idx, ret)


@triton.jit
def cast_to_fp16(output_ptr, x_ptr, dims: Dimensions, overflow_mode: tl.constexpr):
    xidx = tl.arange(0, dims.XB)
    yidx = tl.arange(0, dims.YB)
    zidx = tl.arange(0, dims.ZB)
    idx = xidx[:, None, None] * YB * ZB + yidx[None, :, None] * ZB + zidx[None, None, :]

    X = tl.load(x_ptr + idx)
    overflow_mode = "trunc" if overflow_mode == 0 else "saturate"
    ret = tl.cast(X, dtype=tl.float16, overflow_mode=overflow_mode)

    tl.store(output_ptr + idx, ret)


@triton.jit
def cast_to_bf16(output_ptr, x_ptr, dims: Dimensions, overflow_mode: tl.constexpr):
    xidx = tl.arange(0, dims.XB)
    yidx = tl.arange(0, dims.YB)
    zidx = tl.arange(0, dims.ZB)
    idx = xidx[:, None, None] * YB * ZB + yidx[None, :, None] * ZB + zidx[None, None, :]

    X = tl.load(x_ptr + idx)
    overflow_mode = "trunc" if overflow_mode == 0 else "saturate"
    ret = tl.cast(X, dtype=tl.bfloat16, overflow_mode=overflow_mode)

    tl.store(output_ptr + idx, ret)


import numpy as np


@triton.jit
def _cast_integer_modes(src, saturated, truncated, BLOCK: tl.constexpr, USE_EXTENSION: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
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
    (torch.int32, torch.int8, [-2**31, -129, -128, -1, 0, 127, 128, 2**31 - 1]),
    (torch.int8, torch.uint8, [-128, -127, -1, 0, 1, 64, 126, 127]),
    (torch.int8, torch.uint64, [-128, -127, -1, 0, 1, 64, 126, 127]),
    (torch.uint8, torch.int8, [0, 1, 126, 127, 128, 129, 254, 255]),
    (torch.uint16, torch.int8, [0, 127, 128, 255, 32767, 32768, 65534, 65535]),
    (torch.uint32, torch.int8, [0, 127, 128, 256, 2**31 - 1, 2**31, 2**32 - 2, 2**32 - 1]),
    (torch.uint64, torch.int8, [0, 127, 128, 256, 2**63 - 1, 2**63, 2**64 - 2, 2**64 - 1]),
    (torch.int64, torch.int8, [-2**63, -129, -128, -1, 0, 127, 128, 2**63 - 1]),
    (torch.int32, torch.uint8, [-2**31, -1, 0, 1, 254, 255, 256, 2**31 - 1]),
    (torch.int64, torch.int32, [-2**31 - 1, -2**31, -16777217, 0, 16777217, 2**31 - 2, 2**31 - 1, 2**31]),
])
def test_integer_cast_overflow_modes(src_dtype, dst_dtype, values, use_extension):
    src = torch.tensor(values, dtype=src_dtype)
    saturated = torch.empty(src.shape, dtype=dst_dtype, device="npu")
    truncated = torch.empty_like(saturated)
    _cast_integer_modes[(1, )](src.npu(), saturated, truncated, src.numel(), use_extension)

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
    saturated = torch.empty(src.shape, dtype=torch.int8, device="npu")
    truncated = torch.empty_like(saturated)
    _cast_integer_modes[(1, )](src.npu(), saturated, truncated, src.numel(), use_extension)
    f32 = src.float()
    expected = f32.nan_to_num(nan=0.).clamp(-128, 127).trunc().to(torch.int8)
    assert torch.equal(saturated.cpu(), expected)
    finite = torch.isfinite(f32)
    assert torch.equal(truncated.cpu()[finite], f32[finite].trunc().to(torch.int32).to(torch.int8))


@pytest.mark.parametrize("other_dtype", [tl.float8e4nv, tl.float64])
@pytest.mark.parametrize("to_int8", [False, True])
def test_910b_unsupported_numeric_int8_cast(other_dtype, to_int8):
    if not triton.runtime.driver.active.get_current_target().arch.startswith("Ascend910B"):
        pytest.skip("910B cast diagnostic")
    buf = torch.empty(8, dtype=torch.int8, device="npu")
    other = triton.reinterpret(buf, other_dtype)
    src, dst = (other, buf) if to_int8 else (buf, other)
    with pytest.raises(triton.compiler.errors.CompilationError, match="Ascend 910B does not support numeric cast"):
        _cast_integer_modes.warmup(src, dst, dst, 8, False, grid=(1, ))


@triton.jit
def _rint_int8_kernel(src, quantized, rounded, wrapped, BLOCK: tl.constexpr, SCALAR: tl.constexpr = False):
    i = tl.program_id(0) if SCALAR else tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src + i)
    r = libdevice.rint(x)
    tl.store(quantized + i, r.to(tl.int8, overflow_mode="saturate"))
    tl.store(rounded + i, r)
    tl.store(wrapped + i, r.to(tl.int8))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scalar", [False, True])
def test_910b_rint_int8(dtype, scalar):
    if not triton.runtime.driver.active.get_current_target().arch.startswith("Ascend910B"):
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
    q = torch.empty(x.shape, dtype=torch.int8, device="npu")
    r = torch.empty(x.shape, dtype=dtype, device="npu")
    wrapped = torch.empty_like(q)
    block = 1 if scalar else 256
    _rint_int8_kernel[(x.numel() // block, )](x.npu(), q, r, wrapped, block, scalar)
    expected = torch.round(x)
    actual = r.cpu()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
    assert torch.equal(torch.signbit(actual[expected == 0]), torch.signbit(expected[expected == 0]))
    assert torch.equal(q.cpu(), expected.nan_to_num(nan=0.).clamp(-128, 127).to(torch.int8))
    in_i32 = torch.isfinite(expected) & (expected.float() >= -2.**31) & (expected.float() < 2.**31)
    assert torch.equal(wrapped.cpu()[in_i32], expected[in_i32].to(torch.int32).to(torch.int8))


def cast_npu(para_type, data_type, to_para, to_dtype, XB, YB, ZB, overflow_mode):

    print(f"TESTING: cast from {para_type} to {to_para} in shape ({XB}, {YB}, {ZB})")

    if para_type == "*i1":
        x = torch.randint(low=0, high=2, size=(XB, YB, ZB), dtype=data_type).npu()
    elif (para_type == "*i8" or para_type == "*i16" or para_type == "*i32" or para_type == "*64"):
        x = torch.randint(low=-128, high=128, size=(XB, YB, ZB), dtype=data_type).npu()
    elif para_type == "*i16":
        x = torch.randint(low=-32768, high=32768, size=(XB, YB, ZB), dtype=data_type).npu()
    elif para_type == "*i32":
        x = torch.randint(low=-65536, high=65536, size=(XB, YB, ZB), dtype=data_type).npu()
    elif para_type == "*i64":
        x = torch.randint(low=-65536, high=65536, size=(XB, YB, ZB), dtype=data_type).npu()
    else:  # float
        x = torch.randn((XB, YB, ZB), dtype=data_type).npu()

    if to_para == "*i1":
        triton_func = cast_to_bool
        cmp_type = "bool"
    elif to_para == "*i8":
        triton_func = cast_to_i8
        cmp_type = "int8"
    elif to_para == "*i16":
        triton_func = cast_to_i16
        cmp_type = "int16"
    elif to_para == "*i32":
        triton_func = cast_to_i32
        cmp_type = "int32"
    elif to_para == "*i64":
        triton_func = cast_to_i64
        cmp_type = "int64"
    elif to_para == "*fp16":
        triton_func = cast_to_fp16
        cmp_type = "float16"
    elif to_para == "*fp32":
        triton_func = cast_to_fp32
        cmp_type = "float32"
    elif to_para == "*bf16":
        triton_func = cast_to_bf16
        cmp_type = "bfloat16"

    output = torch.randint(1, (XB, YB, ZB), dtype=to_dtype).npu()

    a = x.to(to_dtype)
    dims = Dimensions(XB=XB, YB=YB, ZB=ZB)

    triton_func[1, 1, 1](output, x, dims, overflow_mode)

    test_common.validate_cmp(cmp_type, a, output, overflow_mode)


def test_cast_high_priority_dtype():

    typelist = [
        (torch.int8, "*i8"),
        (torch.float32, "*fp32"),
        (torch.float16, "*fp16"),
    ]

    overflow_mode = [
        0,  # "trunc",
        1,  # "saturate",
    ]

    shapes = [(8, 32, 32)]
    ContinueList = []
    for src in typelist:
        for dst in typelist:
            if src != dst and (src[1], dst[1]) not in ContinueList:
                for shape in shapes:
                    for mode in overflow_mode:
                        (
                            src[1],
                            src[0],
                            dst[1],
                            dst[0],
                            shape[0],
                            shape[1],
                            shape[2],
                            mode,
                        )

    print("test_cast_full passed")
