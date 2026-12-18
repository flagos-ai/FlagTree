# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Compile byte-buffer views through the real SDK without a device launch."""

import os
import struct

import pytest
import triton
import triton.language as tl
from evas_test_support.frontend import compile_frontend
from triton.backends.evas import compiler


@triton.jit
def byte_view_kernel(raw, ids, out, ELEMENT: tl.constexpr, WIDTH: tl.constexpr):
    lane = tl.arange(0, 8)
    index = tl.load(ids + lane)
    valid = (index >= 0) & (index < 64)
    pointer = (raw + index * WIDTH).to(tl.pointer_type(ELEMENT), bitcast=True)
    value = tl.load(pointer, valid, other=0)
    tl.store(out + lane, value)


@pytest.mark.skipif(not os.environ.get("EVAS_SDK_ROOT"), reason="requires an explicitly configured EVAS SDK")
@pytest.mark.parametrize("element,width,signature", [
    (tl.float16, 2, "fp16"),
    (tl.bfloat16, 2, "bf16"),
    (tl.float32, 4, "fp32"),
    (tl.int32, 4, "i32"),
])
def test_single_i32_byte_offset_compiles_to_sdk_elf(tmp_path, element, width, signature):
    _, lowered, metadata = compile_frontend(byte_view_kernel, {"raw": "*i8", "ids": "*i32", "out": "*" + signature},
                                            {"ELEMENT": element, "WIDTH": width}, tmp_path,
                                            attrs={(i, ): [["tt.divisibility", 16]]
                                                   for i in range(3)})
    cpp = compiler._compile_linalg_to_cpp(lowered, metadata)
    elf = compiler._compile_cpp_to_elf(cpp, metadata)
    assert elf[:6] == b"\x7fELF\x02\x01"
    assert struct.unpack_from("<H", elf, 18)[0] == 243  # RISC-V


@triton.jit
def typed_byte_copy_kernel(source, out, N: tl.constexpr):
    lane = tl.program_id(0) * 32 + tl.arange(0, 32)
    source_bytes = source.to(tl.pointer_type(tl.uint8), bitcast=True)
    out_bytes = out.to(tl.pointer_type(tl.uint8), bitcast=True)
    value = tl.load(source_bytes + lane, lane < N, other=0)
    tl.store(out_bytes + lane, value ^ 90, lane < N)


@pytest.mark.skipif(not os.environ.get("EVAS_SDK_ROOT"), reason="requires an explicitly configured EVAS SDK")
@pytest.mark.parametrize("signature", ["fp16", "bf16", "fp32", "i16", "i32"])
def test_typed_byte_reads_and_writes_compile_to_sdk_elf(tmp_path, signature):
    _, lowered, metadata = compile_frontend(typed_byte_copy_kernel, {"source": "*" + signature, "out": "*" + signature},
                                            {"N": 61}, tmp_path, attrs={(i, ): [["tt.divisibility", 16]]
                                                                        for i in range(2)})
    cpp = compiler._compile_linalg_to_cpp(lowered, metadata)
    elf = compiler._compile_cpp_to_elf(cpp, metadata)
    assert elf[:6] == b"\x7fELF\x02\x01"
    assert struct.unpack_from("<H", elf, 18)[0] == 243
