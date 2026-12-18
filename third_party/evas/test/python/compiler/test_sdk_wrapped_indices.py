# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Retain signed wrap bounds across pointer legalization and real SDK lowering."""
import os
import struct

import pytest
import triton
import triton.language as tl
from evas_test_support.frontend import compile_frontend
from triton.backends.evas import compiler


@triton.jit
def wrapped_index_gather(source, ids, out, N: tl.constexpr):
    lane = tl.program_id(0) * 32 + tl.arange(0, 32)
    position = tl.load(ids + lane, lane < N, other=0)
    row = position // 8 % 2
    col = position % 8
    offset = row.to(tl.int64) * 8 + col.to(tl.int64) + 16
    offset = tl.where(lane < N, offset, 0)
    value = tl.load(source + offset, lane < N, other=0)
    tl.store(out + lane, value, lane < N)


@pytest.mark.skipif(not os.environ.get("EVAS_SDK_ROOT"), reason="requires an explicitly configured EVAS SDK")
@pytest.mark.parametrize("signature", ["i32", "fp32"])
def test_wrapped_word_indices_compile_to_sdk_elf(tmp_path, signature):
    _, lowered, metadata = compile_frontend(wrapped_index_gather,
                                            {"source": "*" + signature, "ids": "*i32", "out": "*" + signature},
                                            {"N": 17}, tmp_path, attrs={(i, ): [["tt.divisibility", 16]]
                                                                        for i in range(3)})
    cpp = compiler._compile_linalg_to_cpp(lowered, metadata)
    elf = compiler._compile_cpp_to_elf(cpp, metadata)
    assert elf[:6] == b"\x7fELF\x02\x01"
    assert struct.unpack_from("<H", elf, 18)[0] == 243
