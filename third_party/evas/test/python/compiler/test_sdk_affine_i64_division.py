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
