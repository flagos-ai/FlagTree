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

import numpy as np
import pytest
import torch
import torch_npu
import triton
import triton.language as tl

from numpy.random import RandomState
from triton.language.extra import libdevice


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
def _dot_scaled_910b(a_ptr, b_ptr, lhs_scale_ptr, rhs_scale_ptr, init_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr,
                     K: tl.constexpr, FMT: tl.constexpr, LEFT: tl.constexpr, RIGHT: tl.constexpr, ADD_ACC: tl.constexpr,
                     FAST: tl.constexpr):
    i, j, k = tl.arange(0, M), tl.arange(0, N), tl.arange(0, K)
    groups = tl.arange(0, K // 32)
    a = tl.load(a_ptr + i[:, None] * K + k[None, :])
    b = tl.load(b_ptr + k[:, None] * N + j[None, :])
    lhs_scale = tl.load(lhs_scale_ptr + i[:, None] * (K // 32) + groups[None, :]) if LEFT else None
    rhs_scale = tl.load(rhs_scale_ptr + j[:, None] * (K // 32) + groups[None, :]) if RIGHT else None
    idx = i[:, None] * N + j[None, :]
    acc = tl.load(init_ptr + idx) if ADD_ACC else None
    tl.store(out_ptr + idx, tl.dot_scaled(a, lhs_scale, FMT, b, rhs_scale, FMT, acc=acc, fast_math=FAST))


def _check_910b_scaled(a, b, left, right, init=None, fast=False):
    if not triton.runtime.driver.active.get_current_target().arch.startswith("Ascend910B"):
        pytest.skip("Ascend 910B scale decoding")
    m, k = a.shape
    n = b.shape[1]

    def decode(scale):
        if scale.dtype == torch.uint8:
            decoded = torch.exp2(scale.double() - 127)
            return decoded.masked_fill(scale == 255, float("nan"))
        decoded = torch.exp2(scale.double())
        return decoded if fast else decoded.masked_fill(scale == -1, float("nan"))

    x = a.double() if left is None else a.double() * decode(left).repeat_interleave(32, dim=1)
    y = b.double() if right is None else b.double() * decode(right).T.repeat_interleave(32, dim=0)
    expected = x @ y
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
