# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Compile affine i64 grid-offset division/remainder kernels with the real SDK."""
import os
import re
import struct

import pytest
import triton
import triton.language as tl
from evas_test_support.frontend import compile_frontend
from triton.backends.evas import compiler


@triton.jit(do_not_specialize=['n_elements', 'n_cols'])
def mul_broadcast_2d_i64_kernel(a_ptr, b_ptr, out_ptr, n_elements, n_cols, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    row = offsets // n_cols
    col = offsets - row * n_cols
    a = tl.load(a_ptr + row, mask=mask)
    b = tl.load(b_ptr + col, mask=mask)
    tl.store(out_ptr + row * n_cols + col, a * b, mask=mask)


@triton.jit(do_not_specialize=['n_elements', 'n_cols'])
def strided_scatter_i64_kernel(a_ptr, out_ptr, n_elements, n_cols, A_STRIDE: tl.constexpr, OUT_STRIDE: tl.constexpr,
                               BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    row = offsets // n_cols
    a = tl.load(a_ptr + row * A_STRIDE, mask=mask)
    tl.store(out_ptr + row * OUT_STRIDE, a, mask=mask)


@triton.jit(do_not_specialize=['n_elements', 'n_cols'])
def affine_div_trunc_i32_kernel(out_q, out_r, n_elements, n_cols, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    row = offsets // n_cols
    col = offsets % n_cols
    tl.store(out_q + offsets, row.to(tl.int32), mask=mask)
    tl.store(out_r + offsets, col.to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=['n_elements', 'n_cols', 'a_s0', 'a_s1', 'b_s0', 'b_s1', 'out_s0', 'out_s1'])
def mul_broadcast_2d_runtime_strides_kernel(a_ptr, b_ptr, out_ptr, n_elements, n_cols, a_s0, a_s1, b_s0, b_s1, out_s0,
                                            out_s1, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    row = offsets // n_cols
    col = offsets - row * n_cols
    a = tl.load(a_ptr + row * a_s0 + col * a_s1, mask=mask)
    b = tl.load(b_ptr + row * b_s0 + col * b_s1, mask=mask)
    tl.store(out_ptr + row * out_s0 + col * out_s1, a * b, mask=mask)


@triton.jit(do_not_specialize=['n_elements', 'stride'])
def masked_gather_wide_i64_kernel(src_ptr, idx_ptr, out_ptr, n_elements, stride, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    idx = tl.load(idx_ptr + offsets, mask=mask, other=0).to(tl.int64) * stride
    idx_safe = tl.where(mask, idx, tl.zeros((BLOCK, ), dtype=tl.int64))
    val = tl.load(src_ptr + idx_safe, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, val, mask=mask)


def test_affine_i64_broadcast_frontend_emits_no_i64_tensors(tmp_path):
    _, lowered, _ = compile_frontend(
        mul_broadcast_2d_i64_kernel,
        {'a_ptr': '*fp32', 'b_ptr': '*fp32', 'out_ptr': '*fp32', 'n_elements': 'i32', 'n_cols': 'i32'},
        {'BLOCK': 256},
        tmp_path,
        attrs={(i, ): [['tt.divisibility', 16]]
               for i in range(3)},
    )
    assert not re.search(r'tensor<[^>]*xi64>', lowered), lowered
    assert 'linalg.generic' not in lowered, lowered
    assert 'kernel.truncdiv' in lowered, lowered


def test_runtime_stride_broadcast_frontend_hoists_base_and_bridges_where(tmp_path):
    _, lowered, _ = compile_frontend(
        mul_broadcast_2d_runtime_strides_kernel,
        {
            'a_ptr': '*fp32',
            'b_ptr': '*fp32',
            'out_ptr': '*fp32',
            'n_elements': 'i32',
            'n_cols': 'i32',
            'a_s0': 'i32',
            'a_s1': 'i32',
            'b_s0': 'i32',
            'b_s1': 'i32',
            'out_s0': 'i32',
            'out_s1': 'i32',
        },
        {'BLOCK': 256},
        tmp_path,
        attrs={(i, ): [['tt.divisibility', 16]]
               for i in range(3)},
    )
    assert 'linalg.generic' not in lowered, lowered
    assert not re.search(r'\(tensor<256xi1>, tensor<256xi64>,', lowered), lowered
    for ptr in ('%arg0', '%arg1', '%arg2'):
        assert re.search(rf'memref\.reinterpret_cast {ptr} to offset: \[%', lowered), lowered


@pytest.mark.skipif(not os.environ.get('EVAS_SDK_ROOT'), reason='requires an explicitly configured EVAS SDK')
def test_mul_broadcast_2d_i64_compiles_to_sdk_elf(tmp_path):
    _, lowered, metadata = compile_frontend(
        mul_broadcast_2d_i64_kernel,
        {'a_ptr': '*fp32', 'b_ptr': '*fp32', 'out_ptr': '*fp32', 'n_elements': 'i32', 'n_cols': 'i32'},
        {'BLOCK': 256},
        tmp_path,
        attrs={(i, ): [['tt.divisibility', 16]]
               for i in range(3)},
    )
    cpp = compiler._compile_linalg_to_cpp(lowered, metadata)
    elf = compiler._compile_cpp_to_elf(cpp, metadata)
    assert elf[:6] == b'\x7fELF\x02\x01'
    assert struct.unpack_from('<H', elf, 18)[0] == 243


@pytest.mark.skipif(not os.environ.get('EVAS_SDK_ROOT'), reason='requires an explicitly configured EVAS SDK')
def test_runtime_strides_and_wide_i64_gather_compile_to_sdk_elf(tmp_path):
    for kernel, sig, constexprs, n_ptrs in (
        (
            mul_broadcast_2d_runtime_strides_kernel,
            {
                'a_ptr': '*fp32',
                'b_ptr': '*fp32',
                'out_ptr': '*fp32',
                'n_elements': 'i32',
                'n_cols': 'i32',
                'a_s0': 'i32',
                'a_s1': 'i32',
                'b_s0': 'i32',
                'b_s1': 'i32',
                'out_s0': 'i32',
                'out_s1': 'i32',
            },
            {'BLOCK': 256},
            3,
        ),
        (
            masked_gather_wide_i64_kernel,
            {'src_ptr': '*fp32', 'idx_ptr': '*i32', 'out_ptr': '*fp32', 'n_elements': 'i32', 'stride': 'i32'},
            {'BLOCK': 64},
            3,
        ),
    ):
        _, lowered, metadata = compile_frontend(
            kernel,
            sig,
            constexprs,
            tmp_path,
            attrs={(i, ): [['tt.divisibility', 16]]
                   for i in range(n_ptrs)},
        )
        cpp = compiler._compile_linalg_to_cpp(lowered, metadata)
        elf = compiler._compile_cpp_to_elf(cpp, metadata)
        assert elf[:6] == b'\x7fELF\x02\x01'
        assert struct.unpack_from('<H', elf, 18)[0] == 243


@pytest.mark.skipif(not os.environ.get('EVAS_SDK_ROOT'), reason='requires an explicitly configured EVAS SDK')
def test_strided_scatter_and_trunc_i64_compile_to_sdk_elf(tmp_path):
    for kernel, sig, constexprs, n_ptrs in (
        (
            strided_scatter_i64_kernel,
            {'a_ptr': '*fp32', 'out_ptr': '*fp32', 'n_elements': 'i32', 'n_cols': 'i32'},
            {'A_STRIDE': 16, 'OUT_STRIDE': 32, 'BLOCK': 64},
            2,
        ),
        (
            affine_div_trunc_i32_kernel,
            {'out_q': '*i32', 'out_r': '*i32', 'n_elements': 'i32', 'n_cols': 'i32'},
            {'BLOCK': 256},
            2,
        ),
    ):
        _, lowered, metadata = compile_frontend(
            kernel,
            sig,
            constexprs,
            tmp_path,
            attrs={(i, ): [['tt.divisibility', 16]]
                   for i in range(n_ptrs)},
        )
        assert not re.search(r'tensor<[^>]*xi64>', lowered), lowered
        cpp = compiler._compile_linalg_to_cpp(lowered, metadata)
        elf = compiler._compile_cpp_to_elf(cpp, metadata)
        assert elf[:6] == b'\x7fELF\x02\x01'
        assert struct.unpack_from('<H', elf, 18)[0] == 243


@triton.jit(do_not_specialize=['n', 's'])
def i64_bitwise_shift_kernel(x_ptr, y_ptr, out_ptr, n, s, BLOCK: tl.constexpr):
    off = tl.arange(0, BLOCK)
    m = off < n
    a = tl.load(x_ptr + off, mask=m, other=0).to(tl.int64) * s
    b = tl.load(y_ptr + off, mask=m, other=0).to(tl.int64) * s
    r = ((a & b) | (a ^ b)) << 2
    r = r >> 1
    tl.store(out_ptr + off, r.to(tl.int32), mask=m)


@triton.jit(do_not_specialize=['n', 's', 'd'])
def i64_non_affine_div_mod_kernel(x_ptr, out_ptr, n, s, d, BLOCK: tl.constexpr):
    off = tl.arange(0, BLOCK)
    m = off < n
    a = tl.load(x_ptr + off, mask=m, other=0).to(tl.int64) * s
    q = a // d
    r = a % d
    tl.store(out_ptr + off, (q + r).to(tl.int32), mask=m)


@triton.jit(do_not_specialize=['M'])
def tiled_2d_affine_linear_kernel(a_ptr, out_ptr, M, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    rm = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)[:, None]
    rn = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN)[None, :]
    lin = rm * N + rn
    mask = lin < M.to(tl.int64) * N
    val = tl.load(a_ptr + lin, mask=mask, other=0.0)
    tl.store(out_ptr + lin, val * 2.0, mask=mask)


@triton.jit(do_not_specialize=['n_elements', 'n_cols', 's0', 's1'])
def runtime_stride_subi_kernel(a_ptr, out_ptr, n_elements, n_cols, s0, s1, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    row = offsets // n_cols
    lane = tl.arange(0, BLOCK).to(tl.int64)
    a = tl.load(a_ptr + row * s0 - lane * s1, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, a, mask=mask)


@triton.jit(do_not_specialize=['n_elements', 'reduction_elements'])
def while_reduce_accumulator_kernel(a_ptr, b_ptr, out_ptr, n_elements, reduction_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    if pid < n_elements:
        total = 0.0
        start = 0
        while start < reduction_elements:
            idx = start + tl.arange(0, BLOCK)
            mask = idx < reduction_elements
            off = pid * reduction_elements + idx
            a = tl.load(a_ptr + off, mask=mask, other=0.0)
            b = tl.load(b_ptr + off, mask=mask, other=0.0)
            total += tl.sum(a * b, axis=0)
            start += BLOCK
        tl.store(out_ptr + pid, total)


def test_2d_affine_linear_and_subi_frontend(tmp_path):
    _, lowered_2d, _ = compile_frontend(
        tiled_2d_affine_linear_kernel,
        {'a_ptr': '*fp32', 'out_ptr': '*fp32', 'M': 'i32'},
        {'N': 64, 'BM': 8, 'BN': 8},
        tmp_path,
        attrs={(i, ): [['tt.divisibility', 16]]
               for i in range(2)},
    )
    assert not re.search(r'tensor<[^>]*xi64>', lowered_2d), lowered_2d
    assert 'linalg.generic' not in lowered_2d, lowered_2d

    _, lowered_subi, _ = compile_frontend(
        runtime_stride_subi_kernel,
        {'a_ptr': '*fp32', 'out_ptr': '*fp32', 'n_elements': 'i32', 'n_cols': 'i32', 's0': 'i32', 's1': 'i32'},
        {'BLOCK': 64},
        tmp_path,
        attrs={(i, ): [['tt.divisibility', 16]]
               for i in range(2)},
    )
    assert re.search(r'memref\.reinterpret_cast %arg0 to offset: \[%', lowered_subi), lowered_subi


@pytest.mark.skipif(not os.environ.get('EVAS_SDK_ROOT'), reason='requires an explicitly configured EVAS SDK')
def test_wide_kernel_ops_2d_affine_and_while_reduce_compile_to_sdk_elf(tmp_path):
    for kernel, sig, constexprs, n_ptrs in (
        (
            i64_bitwise_shift_kernel,
            {'x_ptr': '*i32', 'y_ptr': '*i32', 'out_ptr': '*i32', 'n': 'i32', 's': 'i32'},
            {'BLOCK': 64},
            3,
        ),
        (
            i64_non_affine_div_mod_kernel,
            {'x_ptr': '*i32', 'out_ptr': '*i32', 'n': 'i32', 's': 'i32', 'd': 'i32'},
            {'BLOCK': 64},
            2,
        ),
        (
            tiled_2d_affine_linear_kernel,
            {'a_ptr': '*fp32', 'out_ptr': '*fp32', 'M': 'i32'},
            {'N': 64, 'BM': 8, 'BN': 8},
            2,
        ),
        (
            runtime_stride_subi_kernel,
            {'a_ptr': '*fp32', 'out_ptr': '*fp32', 'n_elements': 'i32', 'n_cols': 'i32', 's0': 'i32', 's1': 'i32'},
            {'BLOCK': 64},
            2,
        ),
        (
            while_reduce_accumulator_kernel,
            {'a_ptr': '*fp32', 'b_ptr': '*fp32', 'out_ptr': '*fp32', 'n_elements': 'i32', 'reduction_elements': 'i32'},
            {'BLOCK': 64},
            3,
        ),
    ):
        _, lowered, metadata = compile_frontend(
            kernel,
            sig,
            constexprs,
            tmp_path,
            attrs={(i, ): [['tt.divisibility', 16]]
                   for i in range(n_ptrs)},
        )
        cpp = compiler._compile_linalg_to_cpp(lowered, metadata)
        elf = compiler._compile_cpp_to_elf(cpp, metadata)
        assert elf[:6] == b'\x7fELF\x02\x01'
        assert struct.unpack_from('<H', elf, 18)[0] == 243
