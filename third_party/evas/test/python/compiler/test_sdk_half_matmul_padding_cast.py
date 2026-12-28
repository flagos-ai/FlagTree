# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Keep FP32 narrowing numeric when partial half matrix groups are padded."""
import os
import re
import struct

import pytest
import triton
import triton.language as tl
from evas_test_support.frontend import compile_frontend
from triton.backends.evas import compiler


@triton.jit
def cast_matmul(a, b, initial, out, K: tl.constexpr, BF16: tl.constexpr):
    rows = tl.arange(0, 16)
    columns = tl.arange(0, 64)
    contracting = tl.arange(0, K)
    lhs = tl.load(a + rows[:, None] * K + contracting[None, :])
    rhs = tl.load(b + contracting[:, None] * 64 + columns[None, :])
    if BF16:
        lhs, rhs = lhs.to(tl.bfloat16), rhs.to(tl.bfloat16)
    else:
        lhs, rhs = lhs.to(tl.float16), rhs.to(tl.float16)
    offsets = rows[:, None] * 64 + columns[None, :]
    result = tl.dot(lhs, rhs, tl.load(initial + offsets), allow_tf32=False)
    tl.store(out + offsets, result)


@pytest.mark.skipif(not os.environ.get("EVAS_SDK_ROOT"), reason="requires an explicitly configured EVAS SDK")
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("k", [32, 64])
def test_cast_before_partial_matmul_preserves_numeric_conversion(tmp_path, dtype, side, k):
    signature = {
        "a": "*fp32" if side == "left" else "*" + dtype,
        "b": "*fp32" if side == "right" else "*" + dtype,
        "initial": "*fp32",
        "out": "*fp32",
    }
    _, lowered, metadata = compile_frontend(
        cast_matmul,
        signature,
        {"K": k, "BF16": dtype == "bf16"},
        tmp_path,
        attrs={(i, ): [["tt.divisibility", 16]]
               for i in range(4)},
    )
    element = "f16" if dtype == "fp16" else "bf16"
    padded_shape = "16x64" if side == "left" else "64x64"
    unpadded_shape = "16x32" if side == "left" else "32x64"
    assert re.search(rf"kernel\.cast\s+ins\([^)]*tensor<{padded_shape}xf32>\)", lowered)
    assert f"tensor<{padded_shape}x{element}>" in lowered
    if k == 32:
        assert f"tensor<{unpadded_shape}xf32> into tensor<{padded_shape}xf32>" in lowered
        assert not re.search(rf"kernel\.cast\s+ins\([^)]*tensor<{unpadded_shape}xf32>\)", lowered)
    else:
        assert "tensor.insert_slice" not in lowered
    cpp = compiler._compile_linalg_to_cpp(lowered, metadata)
    # A narrowing conversion folded into the strided padding copy produces
    # all-zero FP16 Attention output on the EVAS SDK.
    cast_match = re.search(r"cast_m<[^;]*?/\*DIM0\*/\s*(\d+)U,\s*/\*DIM1\*/\s*(\d+)U,[^;]*__RISCV_FRM_RNE", cpp)
    assert cast_match is not None
    expected_elems = 16 * 64 if side == "left" else 64 * 64
    assert int(cast_match.group(1)) * int(cast_match.group(2)) == expected_elems
    assert re.search(r"/\*K\*/\s*64\b", cpp)
    elf = compiler._compile_cpp_to_elf(cpp, metadata)
    assert elf[:6] == b"\x7fELF\x02\x01"
    assert struct.unpack_from("<H", elf, 18)[0] == 243
