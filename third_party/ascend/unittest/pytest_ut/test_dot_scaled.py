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

import contextlib
import itertools
import re
import math
import textwrap
import os
import inspect
import pathlib
import warnings

import numpy as np
import pytest
import torch
import torch_npu
import triton
import triton.language as tl

from numpy.random import RandomState
from triton.backends.ascend.utils import is_ascend_910b_arch
from triton.language.extra import libdevice


def _scale_factors(scale, fast):
    if scale.is_floating_point():
        return scale.double()
    if scale.dtype == torch.uint8:
        return torch.exp2(scale.double() - 127).masked_fill(scale == 255, float("nan"))
    values = torch.exp2(scale.double())
    return values if fast else values.masked_fill(scale == -1, float("nan"))


def _scaled_reference(a, b, left, right, fast):
    a, b = a.cpu().double(), b.cpu().double()
    if left is not None:
        a = a * _scale_factors(left.cpu(), fast).repeat_interleave(a.shape[1] // left.shape[-1], dim=-1)
    if right is not None:
        b = b * _scale_factors(right.cpu(), fast).T.repeat_interleave(b.shape[0] // right.shape[-1], dim=0)
    return a @ b


@pytest.mark.parametrize("M, N, K, rhs_scale, normal_type, acc_num, num_warps",
                         [(M, N, K, rhs_scale, normal_type, acc_num, 4)
                          for M, N, K in itertools.product([32, 64], [32, 64], [32])
                          for rhs_scale in [False, True]
                          for normal_type in ["bf16", "fp16"]
                          for acc_num in [None, 1, 2]])
def test_scaled_dot(M, N, K, rhs_scale, normal_type, num_warps, acc_num):
    device = "npu"

    @triton.jit
    def dot_scale_kernel(a_base, stride_a0, stride_a1, a_scale, b_base, stride_b0, stride_b1, b_scale, out,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, type_a: tl.constexpr,
                         type_b: tl.constexpr, acc_num: tl.constexpr):

        PACKED_BLOCK_K_A: tl.constexpr = BLOCK_K
        PACKED_BLOCK_K_B: tl.constexpr = BLOCK_K
        a_ptr = a_base + tl.arange(0, BLOCK_M)[:, None] * stride_a0 + tl.arange(0,
                                                                                PACKED_BLOCK_K_A)[None, :] * stride_a1
        b_ptr = b_base + tl.arange(0, PACKED_BLOCK_K_B)[:, None] * stride_b0 + tl.arange(0,
                                                                                         BLOCK_N)[None, :] * stride_b1

        a = tl.load(a_ptr)
        b = tl.load(b_ptr)
        SCALE_BLOCK_K: tl.constexpr = BLOCK_K // 32
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        if a_scale is not None:
            scale_a_ptr = a_scale + tl.arange(0, BLOCK_M)[:, None] * SCALE_BLOCK_K + tl.arange(0,
                                                                                               SCALE_BLOCK_K)[None, :]
            a_scale = tl.load(scale_a_ptr)
        if b_scale is not None:
            scale_b_ptr = b_scale + tl.arange(0, BLOCK_N)[:, None] * SCALE_BLOCK_K + tl.arange(0,
                                                                                               SCALE_BLOCK_K)[None, :]
            b_scale = tl.load(scale_b_ptr)
        accumulator = tl.dot_scaled(a, a_scale, type_a, b, b_scale, type_b, acc=accumulator, out_dtype=tl.float32)
        if acc_num is not None:
            for _ in range(acc_num):
                accumulator = tl.dot_scaled(a, a_scale, type_a, b, b_scale, type_b, acc=accumulator,
                                            out_dtype=tl.float32)

        out_ptr = out + tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
        tl.store(out_ptr, accumulator.to(a.dtype))

    # The max exponent we use to initialize data in the x/y and associated scale tensor to avoid
    # overflow when scaling.
    comp_dtype_max_exp = 6 if normal_type == "fp16" else 15

    torch.manual_seed(0)

    def make_arg(shape, ty):
        if ty == "bf16" or ty == "fp16":
            comp_dtype = torch.float16 if ty == "fp16" else torch.bfloat16
            ret = torch.randn(shape, dtype=comp_dtype, device=device)
            # Clamp to avoid relative error issues
            ret.clamp_(-2**comp_dtype_max_exp, 2**comp_dtype_max_exp - 1)
        else:
            ret = torch.randint(256, shape, dtype=torch.int8, device=device)
        return ret

    type_a = normal_type
    type_b = type_a

    x = make_arg((M, K), type_a)
    y = make_arg((K, N), type_b)

    min_scale, max_scale = (0, 142) if type_a == torch.bfloat16 else (124, 131)
    scale_x = torch.randint(min_scale - 128, max_scale - 127, (M, K // 32), dtype=torch.int8, device=device)
    min_scale, max_scale = (0, 142) if type_b == torch.bfloat16 else (124, 131)
    scale_y = torch.randint(min_scale - 128, max_scale - 127, (N, K // 32), dtype=torch.int8, device=device)

    if not rhs_scale:
        scale_y = None

    def golden_ref(x, scale_x, y, scale_y):
        shape_expand_x = x.shape[-1] // scale_x.shape[-1]
        if x.dtype == torch.bfloat16:
            upscale_x = scale_x.repeat_interleave(shape_expand_x, dim=1).to(torch.int16)
            upscale_x = (upscale_x + 127 << 7).view(torch.bfloat16)
        else:
            scale_fp32 = scale_x.repeat_interleave(shape_expand_x, dim=1).to(torch.int32)
            scale_fp32 = (scale_fp32 + 127 << 23).view(torch.float32)
            upscale_x = scale_fp32.to(torch.float16)
        upscale_y = None
        if scale_y is None:
            upscale_y = torch.ones_like(y)
        else:
            scale_y = scale_y.T
            shape_expand_y = y.shape[0] // scale_y.shape[0]
            if y.dtype == torch.bfloat16:
                upscale_y = scale_y.repeat_interleave(shape_expand_y, dim=0).to(torch.int16)
                upscale_y = (upscale_y + 127 << 7).view(torch.bfloat16)
            else:
                scale_fp32 = scale_y.repeat_interleave(shape_expand_y, dim=0).to(torch.int32)
                scale_fp32 = (scale_fp32 + 127 << 23).view(torch.float32)
                upscale_y = scale_fp32.to(torch.float16)
        ret = torch.matmul(x * upscale_x, y * upscale_y)
        return ret

    kernel_kwargs = {"num_warps": num_warps}
    z = x.new_empty((M, N), dtype=x.dtype)
    pgm = dot_scale_kernel[(1, )](x, *x.stride(), scale_x, y, *y.stride(), scale_y, z, M, N, K, type_a, type_b, acc_num,
                                  **kernel_kwargs)
    if is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        ref = _scaled_reference(x, y, scale_x, scale_y, fast=True)
        z_ref = (ref * (1 + (acc_num or 0))).to(z)
    else:
        z_ref = golden_ref(x, scale_x, y, scale_y)
        if acc_num is not None:
            z_ref = z_ref * (acc_num + 1)

    atol = 1e-5
    rtol = 1e-2
    torch.testing.assert_close(z, z_ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("normal_type", ["bf16", "fp16"])
def test_scaled_dot_fast_math(normal_type):
    device = "npu"
    m = n = k = 32

    @triton.jit
    def dot_scale_kernel(a_base, stride_a0, stride_a1, a_scale, b_base, stride_b0, stride_b1, b_scale, out,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, type_a: tl.constexpr,
                         type_b: tl.constexpr, fast_math: tl.constexpr):

        a_ptr = a_base + tl.arange(0, BLOCK_M)[:, None] * stride_a0 + tl.arange(0, BLOCK_K)[None, :] * stride_a1
        b_ptr = b_base + tl.arange(0, BLOCK_K)[:, None] * stride_b0 + tl.arange(0, BLOCK_N)[None, :] * stride_b1
        a = tl.load(a_ptr)
        b = tl.load(b_ptr)

        scale_block_k: tl.constexpr = BLOCK_K // 32
        scale_a_ptr = a_scale + tl.arange(0, BLOCK_M)[:, None] * scale_block_k + tl.arange(0, scale_block_k)[None, :]
        scale_b_ptr = b_scale + tl.arange(0, BLOCK_N)[:, None] * scale_block_k + tl.arange(0, scale_block_k)[None, :]
        a_scale = tl.load(scale_a_ptr)
        b_scale = tl.load(scale_b_ptr)

        out_tensor = tl.dot_scaled(a, a_scale, type_a, b, b_scale, type_b, fast_math=fast_math, out_dtype=tl.float32)
        out_ptr = out + tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
        tl.store(out_ptr, out_tensor.to(a.dtype))

    def make_scale_tensor(scale, data_dtype):
        if data_dtype == torch.bfloat16:
            scale_i16 = scale.to(torch.int16)
            return ((scale_i16 + 127) << 7).view(torch.bfloat16)
        scale_fp32 = ((scale.to(torch.int32) + 127) << 23).view(torch.float32)
        return scale_fp32.to(torch.float16)

    def golden_ref(x, scale_x, y, scale_y, fast_math):
        upscale_x = make_scale_tensor(scale_x.repeat_interleave(x.shape[1] // scale_x.shape[1], dim=1), x.dtype)
        scale_y_t = scale_y.T
        upscale_y = make_scale_tensor(scale_y_t.repeat_interleave(y.shape[0] // scale_y_t.shape[0], dim=0), y.dtype)
        scaled_x = x * upscale_x
        scaled_y = y * upscale_y

        if not fast_math:
            lhs_nan_mask = scale_x.eq(-1).repeat_interleave(x.shape[1] // scale_x.shape[1], dim=1)
            rhs_nan_mask = scale_y_t.eq(-1).repeat_interleave(y.shape[0] // scale_y_t.shape[0], dim=0)
            scaled_x = torch.where(lhs_nan_mask, torch.full_like(scaled_x, float("nan")), scaled_x)
            scaled_y = torch.where(rhs_nan_mask, torch.full_like(scaled_y, float("nan")), scaled_y)

        return torch.matmul(scaled_x, scaled_y)

    dtype = torch.float16 if normal_type == "fp16" else torch.bfloat16
    x = torch.full((m, k), 2.0, dtype=dtype, device=device)
    y = torch.full((k, n), 3.0, dtype=dtype, device=device)
    scale_x = torch.zeros((m, k // 32), dtype=torch.int8, device=device)
    scale_y = torch.zeros((n, k // 32), dtype=torch.int8, device=device)
    scale_x[3, 0] = -1
    scale_y[5, 0] = -1

    def run_kernel(fast_math):
        out = torch.empty((m, n), dtype=dtype, device=device)
        dot_scale_kernel[(1, )](x, *x.stride(), scale_x, y, *y.stride(), scale_y, out, m, n, k, normal_type,
                                normal_type, fast_math, num_warps=4)
        return out

    out_fast_math = run_kernel(True)
    out_precise = run_kernel(False)

    ref_fast_math = golden_ref(x, scale_x, y, scale_y, fast_math=True)
    ref_precise = golden_ref(x, scale_x, y, scale_y, fast_math=False)

    assert not torch.isnan(out_fast_math).any()
    assert torch.isnan(out_precise[3, :]).all()
    assert torch.isnan(out_precise[:, 5]).all()
    assert not torch.isnan(out_precise[:3, :5]).any()

    torch.testing.assert_close(out_fast_math, ref_fast_math, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(out_precise, ref_precise, atol=1e-3, rtol=1e-2, equal_nan=True)


@triton.jit
def _dot_scaled_910b(a_ptr, b_ptr, s_ptr, t_ptr, init_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                     FMT: tl.constexpr, LEFT: tl.constexpr, RIGHT: tl.constexpr, ADD_ACC: tl.constexpr,
                     FAST: tl.constexpr, WIDTH: tl.constexpr = 32, GROUP_SIZE: tl.constexpr = None,
                     SHARED_RIGHT: tl.constexpr = False, BATCH_GRID: tl.constexpr = False):
    i, j, k = tl.arange(0, M), tl.arange(0, N), tl.arange(0, K)
    groups = tl.arange(0, K // WIDTH)
    rows = tl.arange(0, 1) if SHARED_RIGHT else j
    if BATCH_GRID:
        batch = tl.program_id(0)
        a_ptr += batch * M * K
        b_ptr += batch * K * N
        out_ptr += batch * M * N
        if LEFT:
            s_ptr += batch * M * (K // WIDTH)
        if RIGHT:
            t_ptr += batch * (1 if SHARED_RIGHT else N) * (K // WIDTH)
        if ADD_ACC:
            init_ptr += batch * M * N
    a = tl.load(a_ptr + i[:, None] * K + k[None, :])
    b = tl.load(b_ptr + k[:, None] * N + j[None, :])
    s = tl.load(s_ptr + i[:, None] * (K // WIDTH) + groups[None, :]) if LEFT else None
    t = tl.load(t_ptr + rows[:, None] * (K // WIDTH) + groups[None, :]) if RIGHT else None
    idx = i[:, None] * N + j[None, :]
    acc = tl.load(init_ptr + idx) if ADD_ACC else None
    tl.store(out_ptr + idx, tl.dot_scaled(a, s, FMT, b, t, FMT, acc=acc, fast_math=FAST, group_size=GROUP_SIZE))


def _check_910b_scaled(a, b, left, right, init=None, fast=False):
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("Ascend 910B scale decoding")
    m, k = a.shape
    n = b.shape[1]

    expected = _scaled_reference(a, b, left, right, fast)
    if init is not None:
        expected += init.double()
    out = torch.empty((m, n), dtype=torch.float32, device="npu")
    _dot_scaled_910b[(1, )](a.npu(), b.npu(),
                            left.npu() if left is not None else None, right.npu() if right is not None else None,
                            init.npu() if init is not None else None, out, m, n, k,
                            "fp16" if a.dtype == torch.float16 else "bf16", left is not None, right is not None, init
                            is not None, fast, num_warps=1)
    torch.testing.assert_close(out.cpu(), expected.float(), rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("on_right", [False, True])
def test_dot_scaled_e8m0_codes(dtype, on_right):
    # Keep even the smallest/largest finite scale observable in the FP32 result.
    for start in range(0, 256, 32):
        codes = torch.arange(start, start + 32, dtype=torch.int32).to(torch.uint8).reshape(32, 1)
        x = torch.ones((32, 32), dtype=dtype)
        # Leave one term at high exponents to avoid overflow in the reference.
        x[codes.flatten() >= 250, 1:] = 0
        ones = torch.ones_like(x)
        if on_right:
            _check_910b_scaled(ones, x.T.contiguous(), None, codes)
        else:
            _check_910b_scaled(x, ones, codes, None)


@pytest.mark.parametrize("left_kind,right_kind", [("raw", "raw"), ("signed", "raw"), ("raw", "signed"),
                                                  (None, "signed"), (None, None)])
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_dot_scaled_scale_pairs(left_kind, right_kind, fast, dtype):
    m, n, k = 16, 32, 64
    gen = torch.Generator().manual_seed(1805)
    a = torch.randint(-8, 9, (m, k), generator=gen).to(dtype)
    b = torch.randint(-8, 9, (k, n), generator=gen).to(dtype)
    init = torch.arange(m * n, dtype=torch.float32).reshape(m, n) / 4

    def make_scale(kind, rows):
        if kind is None:
            return None
        exp = torch.randint(-3, 4, (rows, k // 32), generator=gen)
        if kind == "signed":
            exp[0, 0] = -1
            return exp.to(torch.int8)
        return (exp + 127).to(torch.uint8)

    _check_910b_scaled(a, b, make_scale(left_kind, m), make_scale(right_kind, n), init, fast)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_dot_scaled_opposite_e8m0_exponents(dtype):
    # Both scale tensors are outside the FP16 normal range. The products are finite.
    a = torch.full((16, 64), 0.75, dtype=dtype)
    b = torch.full((64, 32), 0.5, dtype=dtype)
    left = torch.tensor([0, 254], dtype=torch.uint8).repeat(16, 1)
    right = torch.tensor([254, 0], dtype=torch.uint8).repeat(32, 1)
    _check_910b_scaled(a, b, left, right)


@pytest.mark.parametrize("dtype,a_value,b_value,left_dtype,left_codes,right_codes", [
    (torch.float16, 2., 0.5, torch.uint8, [254, 0], [0, 254]),
    (torch.float16, 2.**-24, 1., torch.uint8, [0], [254]),
    (torch.float16, 2.**-24, 2.**-24, torch.uint8, [207], [207]),
    (torch.float16, 2.**15, 2.**15, torch.uint8, [37], [37]),
    (torch.bfloat16, 2.**-133, 1., torch.uint8, [127], None),
    (torch.bfloat16, 2.**64, 1., torch.int8, [-128, -127], None),
    (torch.bfloat16, 2.**64, 1., torch.int8, [-128, -127], [127, 127]),
    (torch.float16, 2.**-10, 1., torch.int8, [16], None),
    (torch.bfloat16, 1., 1., torch.int8, [-127], [254]),
    (torch.bfloat16, 1., 1., torch.int8, [-128], [254]),
    (torch.float16, 1., 1., torch.int8, [16], [111]),
    (torch.bfloat16, 2.**90, 2.**90, torch.uint8, [37], [37]),
    (torch.bfloat16, 2.**-90, 2.**-90, torch.uint8, [217], [217]),
])
def test_dot_scaled_exponent_range(dtype, a_value, b_value, left_dtype, left_codes, right_codes):
    k = 32 * len(left_codes)
    a = torch.full((16, k), a_value, dtype=dtype)
    b = torch.full((k, 32), b_value, dtype=dtype)
    left = torch.tensor(left_codes, dtype=left_dtype).repeat(16, 1)
    right = None if right_codes is None else torch.tensor(right_codes, dtype=torch.uint8).repeat(32, 1)
    _check_910b_scaled(a, b, left, right)


def test_dot_scaled_bf16_mixed_magnitudes():
    a = torch.zeros((16, 32), dtype=torch.bfloat16)
    a[:, 0], a[:, 1] = 2.**100, 2.**-100
    b = torch.zeros((32, 32), dtype=torch.bfloat16)
    b[1] = 1
    left = torch.full((16, 1), 127, dtype=torch.uint8)
    _check_910b_scaled(a, b, left, None)


def test_dot_scaled_fp16_four_k_groups():
    gen = torch.Generator().manual_seed(1805)
    a = torch.randint(-4, 5, (32, 128), generator=gen).half()
    b = torch.randint(-4, 5, (128, 64), generator=gen).half()
    left = torch.randint(124, 131, (32, 4), generator=gen).to(torch.uint8)
    right = torch.randint(124, 131, (64, 4), generator=gen).to(torch.uint8)
    _check_910b_scaled(a, b, left, right)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_dot_scaled_k_group_accumulation_order(dtype):
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B K-group accumulation")
    m, n, k = 16, 32, 128
    a = torch.zeros((m, k), dtype=dtype)
    a[:, ::32] = torch.tensor([1, 1, -1, 1], dtype=dtype)
    b = torch.ones((k, n), dtype=dtype)
    # In FP32 (((2**25 + 1) - 2**25) + 1) == 1.
    # A balanced reduction gives 0. Adding the accumulator first also loses it.
    scales = torch.tensor([152, 127, 152, 127], dtype=torch.uint8).repeat(m, 1)
    acc = torch.ones((m, n), dtype=torch.float32)
    out = torch.full_like(acc, float("nan"), device="npu")
    fmt = "fp16" if dtype == torch.float16 else "bf16"
    _dot_scaled_910b[(1, )](a.npu(), b.npu(), scales.npu(), None, acc.npu(), out, m, n, k, fmt, True, False, True,
                            False, num_warps=1)
    assert torch.equal(out.cpu(), torch.full_like(acc, 2))


def test_dot_scaled_batched_bf16_subnormal():
    a = torch.zeros((16, 128), dtype=torch.bfloat16)
    a[:, ::32] = 2.**-133
    b = torch.ones((128, 32), dtype=torch.bfloat16)
    right = torch.tensor([227, 228, 229, 230], dtype=torch.uint8).repeat(32, 1)
    _check_910b_scaled(a, b, None, right)


@pytest.mark.parametrize("m,n,k", [(16, 32, 32), (16, 32, 128), (32, 64, 128)])
def test_dot_scaled_bf16_wide_exponent_group(m, n, k):
    a = torch.zeros((m, k), dtype=torch.bfloat16)
    b = torch.zeros((k, n), dtype=torch.bfloat16)
    # Include both overlapping and disjoint large lanes. Losing the small
    # lane, or overflowing the raw product before applying the scale, is visible.
    a[:, 0], a[:, 1] = 2.**90, 2.**-126
    b[0, :n // 2], b[1, :n // 2] = 2.**90, 2.**-126
    b[1, n // 2:] = 2.**90
    left = torch.full((m, k // 32), 37, dtype=torch.uint8)
    right = torch.full((n, k // 32), 37, dtype=torch.uint8)
    right[n // 2:] = 217
    _check_910b_scaled(a, b, left, right)

    # A tiny-by-tiny product can underflow even if unrelated lanes keep the
    # group maximum near one. The final scaled result is exactly one.
    a.zero_()
    b.zero_()
    a[:, 0], b[2, :] = 1., 1.
    a[:, 1], b[1, :] = 2.**-100, 2.**-100
    left.fill_(227)
    right.fill_(227)
    _check_910b_scaled(a, b, left, right)


@pytest.mark.parametrize("k,width,group_size,left_dtype,right_dtype,shared,init,fast", [
    (128, 128, 128, torch.float32, torch.float32, True, False, False),
    (512, 128, None, torch.float32, torch.float32, True, True, False),
    (256, 128, 128, torch.float16, torch.bfloat16, False, True, False),
    (128, 64, 64, None, torch.float32, False, False, False),
    (256, 128, 128, torch.uint8, torch.uint8, False, True, False),
    (64, 32, None, torch.int8, torch.uint8, False, False, False),
    (64, 32, 32, torch.int8, None, False, False, True),
    (256, 128, 128, None, None, False, True, False),
])
def test_w8a8_dot_scaled(k, width, group_size, left_dtype, right_dtype, shared, init, fast):
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B W8A8")
    batches, m, n = 2, 32, 64
    gen = torch.Generator().manual_seed(1805)
    a = torch.randint(-128, 128, (batches, m, k), generator=gen, dtype=torch.int8)
    b = torch.randint(-128, 128, (batches, k, n), generator=gen, dtype=torch.int8)

    def factors(dtype, rows):
        if dtype is None:
            return None
        vals = torch.randint(-4, 5, (batches, rows, k // width), generator=gen)
        if dtype == torch.uint8:
            vals = vals + 127
            vals[0, 0, 0] = 255
        elif dtype == torch.int8:
            vals[0, 0, 0] = -1
        else:
            vals = vals * 0.375
        return vals.to(dtype)

    left, right = factors(left_dtype, m), factors(right_dtype, 1 if shared else n)
    acc = torch.rand((batches, m, n), generator=gen) if init else None
    expected = acc.clone() if init else torch.zeros((batches, m, n))
    for g in range(k // width):
        span = slice(g * width, (g + 1) * width)
        partial = a[:, :, span].long() @ b[:, span, :].long()
        sx = 1. if left is None else _scale_factors(left[:, :, g], fast).float().unsqueeze(-1)
        sy = 1. if right is None else _scale_factors(right[:, :, g], fast).float().unsqueeze(-2)
        expected = expected + partial.float() * (sx * sy)
    out = torch.full(expected.shape, float("nan"), device="npu")
    _dot_scaled_910b[(batches, )](a.npu(), b.npu(), None if left is None else left.npu(),
                                  None if right is None else right.npu(), None if acc is None else acc.npu(), out, m, n,
                                  k, "int8", left is not None, right is not None, init, fast, width, group_size, shared,
                                  True, num_warps=1)
    torch.testing.assert_close(out.cpu(), expected, atol=0., rtol=0., equal_nan=True)


@pytest.mark.parametrize("partial,sx,sy,initial,expected_bits", [
    (3, 0.1, 1.3, None, 0x3EC7AE14),
    (3, 0.1, 1.3, -0.39, 0),
    # Rounding the scale product first would overflow the final multiply.
    (262143, 1.8111442, 7.167177e32, None, 0x7F7FFFFF),
])
def test_interpreter_w8a8_scale_rounding(partial, sx, sy, initial, expected_bits):
    from triton.language.semantic import TritonSemantic
    from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

    def tile(data, dtype):
        return tl.tensor(TensorHandle(data, dtype), tl.block_type(dtype, list(data.shape)))

    semantic = TritonSemantic(InterpreterBuilder())
    a = np.zeros((16, 32), dtype=np.int8)
    b = np.ones((32, 16), dtype=np.int8)
    if partial == 262143:
        a[:, :16] = b[:16, :] = -128
        a[:, 16] = -1
    else:
        a[:, 0] = partial
    sa = tile(np.full((16, 1), sx, dtype=np.float32), tl.float32)
    sb = tile(np.full((16, 1), sy, dtype=np.float32), tl.float32)
    acc = None if initial is None else tile(np.full((16, 16), initial, dtype=np.float32), tl.float32)
    with pytest.warns(UserWarning, match="native=false"):
        out = semantic.dot_scaled(tile(a, tl.int8), sa, "int8", tile(b, tl.int8), sb, "int8", acc, True, True, True,
                                  tl.float32)
    np.testing.assert_array_equal(out.handle.data.view(np.uint32), expected_bits)


@pytest.mark.parametrize("a_value,sx,sy,sy_type,expected", [
    (0, 2.**100, 2.**40, torch.float32, 0.),
    (1, -2.**-149, 127, torch.int8, -2.**-17),
])
def test_w8a8_extreme_scales(a_value, sx, sy, sy_type, expected):
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B W8A8")
    a = torch.full((32, 32), a_value, dtype=torch.int8, device="npu")
    b = torch.ones_like(a)
    s = torch.full((32, 1), sx, dtype=torch.float32).npu()
    t = torch.full((32, 1), sy, dtype=sy_type).npu()
    out = torch.empty((32, 32), dtype=torch.float32, device="npu")
    compiled = _dot_scaled_910b[(1, )](a, b, s, t, None, out, 32, 32, 32, "int8", True, True, False, True)
    for stage in ("ttir", "ttadapter"):
        assert "scf.for" not in compiled.asm[stage] and "tensor.extract " not in compiled.asm[stage]
    assert torch.equal(out.cpu(), torch.full((32, 32), expected))


@pytest.mark.parametrize("group_size,format_name,scale_type,operand_dtype,out_dtype,diagnostic", [
    (96, "int8", torch.float32, torch.int8, tl.float32, "positive compile-time divisor"),
    (0, "int8", torch.float32, torch.int8, tl.float32, "positive compile-time divisor"),
    (32, "int8", torch.float32, torch.int8, tl.float32, "requires 4 scales"),
    (None, "int8", torch.uint8, torch.int8, tl.float32, "one scale per 32"),
    (128, "bf16", torch.float32, torch.int8, tl.float32, "signed INT8 operands"),
    (128, "int8", torch.int32, torch.int8, tl.float32, "W8A8 scales"),
    (128, "int8", torch.float32, torch.uint8, tl.float32, "signed INT8 operands"),
    (128, "int32", torch.float32, torch.int32, tl.float32, 'does not support "int32" operands'),
    (128, "int8", torch.float32, torch.int8, tl.int32, "INT32 output requires both integer scales to be None"),
])
def test_w8a8_diagnostics(group_size, format_name, scale_type, operand_dtype, out_dtype, diagnostic):
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B W8A8")

    @triton.jit
    def _diag_kernel(a_ptr, b_ptr, s_ptr, out_ptr, FMT: tl.constexpr, GROUP_SIZE: tl.constexpr,
                     OUT_DTYPE: tl.constexpr):
        i, j, k = tl.arange(0, 16), tl.arange(0, 32), tl.arange(0, 128)
        a = tl.load(a_ptr + i[:, None] * 128 + k[None, :])
        b = tl.load(b_ptr + k[:, None] * 32 + j[None, :])
        s = tl.load(s_ptr + i[:, None] + tl.arange(0, 1)[None, :])
        y = tl.dot_scaled(a, s, FMT, b, None, FMT, out_dtype=OUT_DTYPE, group_size=GROUP_SIZE)
        tl.store(out_ptr + i[:, None] * 32 + j[None, :], y)

    a = torch.empty((16, 128), dtype=operand_dtype, device="npu")
    b = torch.empty((128, 32), dtype=operand_dtype, device="npu")
    s = torch.ones((16, 1), dtype=scale_type, device="npu")
    out = torch.empty((16, 32), dtype=torch.int32 if out_dtype == tl.int32 else torch.float32, device="npu")
    with pytest.raises(triton.CompilationError) as error:
        _diag_kernel.warmup(a, b, s, out, format_name, group_size, out_dtype, grid=(1, ), num_warps=1)
    assert diagnostic in str(error.value.__cause__)


@pytest.mark.parametrize("dtype,fmt", [(torch.bfloat16, "bf16"), (torch.float16, "fp16")])
def test_dot_scaled_e8m0_group_size_128(dtype, fmt):
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B E8M0")
    m, n, k = 16, 32, 256
    a, b = torch.ones((m, k), dtype=dtype), torch.ones((k, n), dtype=dtype)
    left = torch.tensor([128, 126], dtype=torch.uint8).repeat(m, 1)
    right = torch.tensor([127, 129], dtype=torch.uint8).repeat(n, 1)
    out = torch.empty((m, n), device="npu")
    _dot_scaled_910b[(1, )](a.npu(), b.npu(), left.npu(), right.npu(), None, out, m, n, k, fmt, True, True, False,
                            False, 128, 128, num_warps=1)
    assert torch.equal(out.cpu(), _scaled_reference(a, b, left, right, False).float())


@triton.jit
def _w8a8_einsum(X, W, SX, SW, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                 WIDTH: tl.constexpr):
    # x[m,h,k], w[h,n,k]; each output-column block shares one weight scale.
    h, pm, pn = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i, j = pm * BM + tl.arange(0, BM), pn * BN + tl.arange(0, BN)
    groups: tl.constexpr = triton.cdiv(K, WIDTH)
    acc = tl.full((BM, BN), 0., tl.float32)
    for g in range(groups):
        k = g * WIDTH + tl.arange(0, WIDTH)
        x = tl.load(X + (i[:, None] * tl.num_programs(0) + h) * K + k[None, :], (i[:, None] < M) & (k[None, :] < K), 0)
        w = tl.load(W + (h * N + j[:, None]) * K + k[None, :], (j[:, None] < N) & (k[None, :] < K), 0)
        sx = tl.load(SX + (i * tl.num_programs(0) + h) * groups + g, i < M, 0.)
        sw = tl.load(SW + (h * triton.cdiv(N, BN) + pn) * groups + g)
        acc = tl.dot_scaled(x, sx[:, None], "int8", tl.trans(w), sw, "int8", acc=acc, group_size=WIDTH)
    tl.store(Y + (i[:, None] * tl.num_programs(0) + h) * N + j[None, :], acc, (i[:, None] < M) & (j[None, :] < N))


def test_w8a8_einsum_k128():
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B W8A8")
    m, h, n, k = 19, 2, 151, 385
    width, bn = 128, 128
    groups = triton.cdiv(k, width)
    gen = torch.Generator().manual_seed(1805)
    x = torch.randint(-128, 128, (m, h, k), dtype=torch.int8, generator=gen)
    w = torch.randint(-128, 128, (h, n, k), dtype=torch.int8, generator=gen)
    sx = torch.randint(-8, 9, (m, h, groups), generator=gen).float() / 8
    sw = torch.randint(-8, 9, (h, triton.cdiv(n, bn), groups), generator=gen).float() / 16
    ref = torch.zeros((m, h, n))
    for g in range(groups):
        span = slice(g * width, (g + 1) * width)
        partial = torch.einsum("mhk,hnk->mhn", x[..., span].long(), w[..., span].long())
        scale = sx[:, :, g, None] * sw[:, :, g].repeat_interleave(bn, dim=1)[None, :, :n]
        ref += partial.float() * scale
    y = torch.full(ref.shape, float("nan"), device="npu")
    _w8a8_einsum[(h, triton.cdiv(m, 16), triton.cdiv(n, bn))](x.npu(), w.npu(), sx.npu(), sw.npu(), y, m, n, k, 16, bn,
                                                              width, num_warps=1)
    assert torch.equal(y.cpu(), ref)


@triton.jit
def _w8a8_shared_scales(A, B, S, T, Y):
    i, k = tl.arange(0, 16), tl.arange(0, 128)
    a = tl.load(A + i[:, None] * 128 + k[None, :])
    b = tl.load(B + k[:, None] * 16 + i[None, :])
    s, t = tl.load(S + tl.arange(0, 1)), tl.load(T)
    value = tl.dot_scaled(a, s, "int8", b, t, "int8", group_size=128)
    tl.store(Y + i[:, None] * 16 + i[None, :], value)


def test_w8a8_encoded_shared_scales():
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B W8A8")
    a = torch.ones((16, 128), dtype=torch.int8, device="npu")
    b = torch.ones((128, 16), dtype=torch.int8, device="npu")
    y = torch.empty((16, 16), device="npu")
    for left, right in [(0, 254), (0, 103), (127, 255)]:
        s, t = (torch.tensor([v], device="npu", dtype=torch.uint8) for v in (left, right))
        _w8a8_shared_scales[(1, )](a, b, s, t, y, num_warps=1)
        expected = float("nan") if right == 255 else 128. * 2.**(left + right - 254)
        torch.testing.assert_close(y.cpu(), torch.full((16, 16), expected), atol=0., rtol=0., equal_nan=True)


def test_w8a8_accumulates_from_initial_value():
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B W8A8")
    m, n, k = 16, 32, 256
    a = torch.zeros((m, k), dtype=torch.int8)
    a[:, 0], a[:, 128] = 1, -1
    b = torch.ones((k, n), dtype=torch.int8)
    s = torch.full((m, 2), 2.**25)
    init = torch.ones((m, n), device="npu")
    out = torch.empty_like(init)
    _dot_scaled_910b[(1, )](a.npu(), b.npu(), s.npu(), None, init, out, m, n, k, "int8", True, False, True, False, 128,
                            128, num_warps=1)
    # In FP32, (1 + 2**25) - 2**25 is zero; adding the accumulator last gives one.
    assert torch.equal(out.cpu(), torch.zeros((m, n)))


@triton.jit
def _w8a8_unscaled_int32(A, B, ACC, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    i, j, k = tl.arange(0, M), tl.arange(0, N), tl.arange(0, K)
    a = tl.load(A + i[:, None] * K + k[None, :])
    b = tl.load(B + k[:, None] * N + j[None, :])
    acc = tl.load(ACC + i[:, None] * N + j[None, :])
    y = tl.dot_scaled(a, None, "int8", b, None, "int8", acc=acc, out_dtype=tl.int32)
    tl.store(Y + i[:, None] * N + j[None, :], y)


def test_w8a8_warning_native_ir_and_unscaled_int32(tmp_path, monkeypatch):
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B/910C W8A8")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    m, n, k = 16, 32, 128
    gen = torch.Generator().manual_seed(1805)
    a = torch.randint(-128, 128, (m, k), dtype=torch.int8, generator=gen)
    b = torch.randint(-128, 128, (k, n), dtype=torch.int8, generator=gen)
    s = torch.ones((m, 1), dtype=torch.float32)
    out_f32 = torch.empty((m, n), dtype=torch.float32, device="npu")
    _dot_scaled_910b.device_caches.clear()
    with pytest.warns(UserWarning, match=r"tl\.dot_scaled: int8 x int8.*native=false"):
        compiled_scaled = _dot_scaled_910b[(1, )](a.npu(), b.npu(), s.npu(), None, None, out_f32, m, n, k, "int8", True,
                                                  False, False, False, 128, 128, num_warps=1)
    assert compiled_scaled.metadata.mix_mode in ("mix", "aic")
    assert re.search(rf"linalg\.matmul\b.*tensor<{m}x{k}xi8>,\s*tensor<{k}x{n}xi8>.*tensor<{m}x{n}xi32>",
                     compiled_scaled.asm["ttadapter"])
    assert torch.equal(out_f32.cpu(), (a.long() @ b.long()).float())

    acc = torch.randint(-100, 100, (m, n), dtype=torch.int32, generator=gen)
    out_i32 = torch.empty((m, n), dtype=torch.int32, device="npu")
    _w8a8_unscaled_int32.device_caches.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compiled_i32 = _w8a8_unscaled_int32[(1, )](a.npu(), b.npu(), acc.npu(), out_i32, m, n, k, num_warps=1)
    assert not any("native=false" in str(w.message) for w in caught)
    assert compiled_i32.metadata.mix_mode in ("mix", "aic")
    ir_i32 = compiled_i32.asm["ttadapter"]
    assert re.search(rf"linalg\.matmul\b.*tensor<{m}x{k}xi8>,\s*tensor<{k}x{n}xi8>.*tensor<{m}x{n}xi32>", ir_i32)
    assert "arith.sitofp" not in ir_i32 and "arith.uitofp" not in ir_i32
    assert torch.equal(out_i32.cpu().long(), a.long() @ b.long() + acc.long())
