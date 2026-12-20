# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Compile sign-extended index division with the real SDK, without a launch."""
import os
import struct

import pytest
import triton
import triton.language as tl
from evas_test_support.frontend import compile_frontend
from triton.backends.evas import compiler


@triton.jit
def signed_division_kernel(x, out, N: tl.constexpr, DIVISOR: tl.constexpr):
    lane = tl.program_id(0) * 16 + tl.arange(0, 16)
    value = tl.load(x + lane, lane < N, other=0).to(tl.int64)
    quotient = value // DIVISOR
    tl.store(out + lane, quotient.to(tl.int32), lane < N)


@pytest.mark.skipif(not os.environ.get('EVAS_SDK_ROOT'), reason='requires an explicitly configured EVAS SDK')
@pytest.mark.parametrize('divisor', [3, 128, 256, 2147483647])
def test_sign_extended_index_division_compiles_to_sdk_elf(tmp_path, divisor):
    _, lowered, metadata = compile_frontend(signed_division_kernel, {'x': '*i32', 'out': '*i32'},
                                            {'N': 53, 'DIVISOR': divisor}, tmp_path, attrs={(i, ):
                                                                                            [['tt.divisibility', 16]]
                                                                                            for i in range(2)})
    cpp = compiler._compile_linalg_to_cpp(lowered, metadata)
    elf = compiler._compile_cpp_to_elf(cpp, metadata)
    assert elf[:6] == b'\x7fELF\x02\x01'
    assert struct.unpack_from('<H', elf, 18)[0] == 243
