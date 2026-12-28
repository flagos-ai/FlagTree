# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Partial 16-bit matrix K groups are initialized before SDK compilation."""
import os
import re
import struct

import pytest
import triton
import triton.language as tl
from evas_test_support.frontend import compile_frontend
from triton.backends.evas import compiler


@triton.jit
def accumulated_matmul(a, b, initial, out, K: tl.constexpr):
    rows = tl.arange(0, 16)
    columns = tl.arange(0, 64)
    contracting = tl.arange(0, K)
    lhs = tl.load(a + rows[:, None] * K + contracting[None, :])
    rhs = tl.load(b + contracting[:, None] * 64 + columns[None, :])
    offsets = rows[:, None] * 64 + columns[None, :]
    accumulator = tl.load(initial + offsets)
    result = tl.dot(lhs, rhs, accumulator, allow_tf32=False)
    tl.store(out + offsets, result)


@pytest.mark.skipif(not os.environ.get("EVAS_SDK_ROOT"), reason="requires an explicitly configured EVAS SDK")
@pytest.mark.parametrize("dtype", ["fp16", "bf16", "fp32"])
@pytest.mark.parametrize("k", [32, 64])
def test_partial_matmul_group_compiles_to_sdk_elf(tmp_path, dtype, k):
    _, lowered, metadata = compile_frontend(
        accumulated_matmul,
        {"a": "*" + dtype, "b": "*" + dtype, "initial": "*fp32", "out": "*fp32"},
        {"K": k},
        tmp_path,
        attrs={(i, ): [["tt.divisibility", 16]]
               for i in range(4)},
    )
    # The public output and its nonzero initial accumulator retain FP32 shape.
    assert "tensor<16x64xf32>" in lowered
    if dtype in ("fp16", "bf16") and k == 32:
        element = "f16" if dtype == "fp16" else "bf16"
        assert f"tensor<16x64x{element}>" in lowered
        assert f"tensor<64x64x{element}>" in lowered
        assert "tensor.insert_slice" in lowered and "linalg.fill" in lowered
    cpp = compiler._compile_linalg_to_cpp(lowered, metadata)
    sdk_k = 64 if dtype in ("fp16", "bf16") else k
    assert re.search(r"/\*K\*/\s*" + str(sdk_k) + r"\b", cpp)
    elf = compiler._compile_cpp_to_elf(cpp, metadata)
    assert elf[:6] == b"\x7fELF\x02\x01"
    assert struct.unpack_from("<H", elf, 18)[0] == 243
