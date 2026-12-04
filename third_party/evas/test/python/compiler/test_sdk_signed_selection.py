# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Real SDK checks for lossless selection of sign-extended i32 indices."""
import os
import struct

import pytest
import triton
import triton.language as tl
from evas_test_support.frontend import compile_frontend
from triton.backends.evas import compiler


@triton.jit
def signed_selection_kernel(x, y, out, N: tl.constexpr, KIND: tl.constexpr):
    lane = tl.program_id(0) * 16 + tl.arange(0, 16)
    a = tl.load(x + lane, lane < N, other=0).to(tl.int64)
    b = tl.load(y + lane, lane < N, other=0).to(tl.int64)
    if KIND == 'select':
        value = tl.where(lane % 3 != 0, a, b)
    elif KIND == 'minsi':
        value = tl.minimum(a, b)
    elif KIND == 'maxsi':
        value = tl.maximum(a, b)
    elif KIND == 'minui':
        value = tl.minimum(a.to(tl.uint64), b.to(tl.uint64))
    elif KIND == 'maxui':
        value = tl.maximum(a.to(tl.uint64), b.to(tl.uint64))
    elif KIND == 'cmpui':
        value = a.to(tl.uint64) < b.to(tl.uint64)
    elif KIND == 'bounded-add':
        safe = tl.where((a >= 0) & (a < N), a, 0)
        value = (safe * 128 + lane % 16) // 128
    else:
        selected = tl.where(lane % 3 != 0, a, 0)[:, None]
        quotient = selected // 128
        value = quotient.reshape((16, ))
    tl.store(out + lane, value.to(tl.int32), lane < N)


@pytest.mark.skipif(not os.environ.get('EVAS_SDK_ROOT'), reason='requires an explicitly configured EVAS SDK')
@pytest.mark.parametrize('kind', ['select', 'minsi', 'maxsi', 'minui', 'maxui', 'cmpui', 'select-div', 'bounded-add'])
def test_signed_index_selection_compiles_to_sdk_elf(tmp_path, kind):
    _, lowered, metadata = compile_frontend(signed_selection_kernel, {'x': '*i32', 'y': '*i32', 'out': '*i32'},
                                            {'N': 35, 'KIND': kind}, tmp_path, attrs={(i, ): [['tt.divisibility', 16]]
                                                                                      for i in range(3)})
    cpp = compiler._compile_linalg_to_cpp(lowered, metadata)
    elf = compiler._compile_cpp_to_elf(cpp, metadata)
    assert elf[:6] == b'\x7fELF\x02\x01'
    assert struct.unpack_from('<H', elf, 18)[0] == 243


@triton.jit
def scalar_expert_index_kernel(ids, table, out, N: tl.constexpr):
    lane = tl.program_id(0)
    if lane < N:
        expert = tl.load(ids + lane).to(tl.int64)
        safe_expert = tl.where(expert >= 0, expert, 0)
        value = tl.load(table + safe_expert)
        tl.store(out + lane, value)


@pytest.mark.skipif(not os.environ.get('EVAS_SDK_ROOT'), reason='requires an explicitly configured EVAS SDK')
def test_scalar_expert_index_compiles_to_sdk_elf(tmp_path):
    _, lowered, metadata = compile_frontend(scalar_expert_index_kernel,
                                            {'ids': '*i32', 'table': '*fp32', 'out': '*fp32'}, {'N': 17}, tmp_path,
                                            attrs={(i, ): [['tt.divisibility', 16]]
                                                   for i in range(3)})
    cpp = compiler._compile_linalg_to_cpp(lowered, metadata)
    elf = compiler._compile_cpp_to_elf(cpp, metadata)
    assert elf[:6] == b'\x7fELF\x02\x01'
    assert struct.unpack_from('<H', elf, 18)[0] == 243


@triton.jit
def bounded_masked_gather_kernel(ids, source, out, N: tl.constexpr):
    lane = tl.program_id(0) * 16 + tl.arange(0, 16)
    raw = tl.load(ids + lane, lane < N, other=-1).to(tl.int64)
    valid = (raw >= 0) & (raw < 64) & (lane < N)
    safe = tl.where((raw >= 0) & (raw < 64), raw, 0)
    offsets = safe * 2 + 7
    values = tl.load(source + offsets, valid, other=0.)
    tl.store(out + lane, values, lane < N)


@pytest.mark.skipif(not os.environ.get('EVAS_SDK_ROOT'), reason='requires an explicitly configured EVAS SDK')
def test_bounded_masked_gather_compiles_to_sdk_elf(tmp_path):
    _, lowered, metadata = compile_frontend(bounded_masked_gather_kernel,
                                            {'ids': '*i32', 'source': '*fp32', 'out': '*fp32'}, {'N': 35}, tmp_path,
                                            attrs={(i, ): [['tt.divisibility', 16]]
                                                   for i in range(3)})
    cpp = compiler._compile_linalg_to_cpp(lowered, metadata)
    elf = compiler._compile_cpp_to_elf(cpp, metadata)
    assert elf[:6] == b'\x7fELF\x02\x01'
    assert struct.unpack_from('<H', elf, 18)[0] == 243
