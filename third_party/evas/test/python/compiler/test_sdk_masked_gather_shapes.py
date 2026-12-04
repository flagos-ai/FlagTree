# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""SDK compilation of bounded multidimensional masked gathers."""
import os
import struct

import pytest
import triton
import triton.language as tl
from evas_test_support.frontend import compile_frontend
from triton.backends.evas import compiler


@triton.jit
def shaped_gather_kernel(ids, source, out, N: tl.constexpr, VIEW: tl.constexpr = False):
    if VIEW:
        source = source.to(tl.pointer_type(tl.bfloat16), bitcast=True)
    row = tl.program_id(0) * 4 + tl.arange(0, 4)
    column = tl.arange(0, 32)
    raw = tl.load(ids + row, row < N, other=-1).to(tl.int64)
    valid = (raw >= 0) & (raw < 5)
    safe = tl.where(valid, raw, 0)
    if VIEW:
        # Separate addptr offsets are combined by unstructured lowering,
        # after the initial normalization pass.
        pointers = source + safe[None, :] * 64
        pointers = pointers + column[:, None]
    else:
        offsets = safe[None, :] * 64 + column[:, None]
        pointers = source + offsets
    values = tl.load(
        pointers,
        valid[None, :] & (row[None, :] < N) & (column[:, None] < 29),
        other=0,
    )
    tl.store(out + row[None, :] * 32 + column[:, None], values, row[None, :] < N)


@pytest.mark.skipif(not os.environ.get('EVAS_SDK_ROOT'), reason='requires an explicitly configured EVAS SDK')
@pytest.mark.parametrize('source_type,view', [('*fp32', False), ('*i8', False), ('*u8', False), ('*i8', True)])
def test_shaped_masked_gather_compiles_to_sdk_elf(tmp_path, source_type, view):
    _, lowered, metadata = compile_frontend(shaped_gather_kernel,
                                            {'ids': '*i32', 'source': source_type, 'out': '*fp32'},
                                            {'N': 11, 'VIEW': view}, tmp_path, attrs={(i, ): [['tt.divisibility', 16]]
                                                                                      for i in range(3)})
    cpp = compiler._compile_linalg_to_cpp(lowered, metadata)
    elf = compiler._compile_cpp_to_elf(cpp, metadata)
    assert elf[:6] == b'\x7fELF\x02\x01'
    assert struct.unpack_from('<H', elf, 18)[0] == 243


@triton.jit
def masked_scatter_kernel(values_ptr, indices_ptr, mask_ptr, out_ptr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    indices = tl.load(indices_ptr + offsets)
    mask = tl.load(mask_ptr + offsets) > 0
    values = tl.load(values_ptr + offsets)
    tl.store(out_ptr + indices, values, mask=mask)


@pytest.mark.skipif(not os.environ.get('EVAS_SDK_ROOT'), reason='requires an explicitly configured EVAS SDK')
@pytest.mark.parametrize('value_type,block', [('*i8', 4), ('*bf16', 16), ('*fp32', 4), ('*fp32', 16)])
def test_masked_scatter_compiles_to_sdk_elf(tmp_path, value_type, block):
    _, lowered, metadata = compile_frontend(
        masked_scatter_kernel,
        {'values_ptr': value_type, 'indices_ptr': '*i32', 'mask_ptr': '*i32', 'out_ptr': value_type},
        {'BLOCK': block},
        tmp_path,
        attrs={(i, ): [['tt.divisibility', 16]]
               for i in range(4)},
    )
    cpp = compiler._compile_linalg_to_cpp(lowered, metadata)
    assert 'gather_scatter_pingpong_masked' in cpp
    elf = compiler._compile_cpp_to_elf(cpp, metadata)
    assert elf[:6] == b'\x7fELF\x02\x01'
    assert struct.unpack_from('<H', elf, 18)[0] == 243
