# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Explicit FP32 FMA stays fused through the EVAS named-op boundary."""
import re

import pytest
import triton
import triton.language as tl
from evas_test_support.frontend import compile_frontend


@triton.jit
def fma_kernel(a, b, c, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(a + offsets, offsets < n, other=0).to(tl.float32)
    y = tl.load(b + offsets, offsets < n, other=0).to(tl.float32)
    z = tl.load(c + offsets, offsets < n, other=0).to(tl.float32)
    tl.store(out + offsets, tl.fma(x, y, z), offsets < n)


@pytest.mark.parametrize("dtype", ["fp16", "fp32", "bf16"])
def test_fma_uses_fused_macc_payload(tmp_path, dtype):
    signature = {name: "*" + dtype for name in ("a", "b", "c")}
    signature.update(out="*fp32", n="i32")
    ttir, lowered, _ = compile_frontend(fma_kernel, signature, {"BLOCK": 32}, tmp_path)
    assert "math.fma" in ttir
    match = re.search(r'"kernel\.macc"\([^\n]*.*?\^bb0\((.*?)\):\s*(.*?)linalg\.yield', lowered, re.S)
    assert match, lowered
    names = [item.split(":", 1)[0].strip() for item in match.group(1).split(",")]
    assert len(names) == 4
    # The SDK has accumulator-first operands. Its executable scalar region
    # must still express a single rounding of lhs * rhs + accumulator.
    assert f"math.fma {names[1]}, {names[2]}, {names[0]} : f32" in match.group(2)
    assert "arith.mulf" not in match.group(2) and "arith.addf" not in match.group(2)


@triton.jit
def scalar_fma_kernel(a, b, c, out):
    x, y, z = tl.load(a), tl.load(b), tl.load(c)
    tl.store(out, tl.fma(x, y, z))


@triton.jit
def low_precision_fma_kernel(a, b, c, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(a + offsets, offsets < n, other=0)
    y = tl.load(b + offsets, offsets < n, other=0)
    z = tl.load(c + offsets, offsets < n, other=0)
    tl.store(out + offsets, tl.fma(x, y, z), offsets < n)


@pytest.mark.parametrize("dtype", ["fp16", "fp32", "bf16"])
def test_scalar_fma_uses_fused_macc(tmp_path, dtype):
    signature = {name: "*" + dtype for name in ("a", "b", "c", "out")}
    ttir, lowered, _ = compile_frontend(scalar_fma_kernel, signature, {}, tmp_path)
    assert "math.fma" in ttir
    assert '"kernel.macc"' in lowered
    assert "tensor.extract" not in lowered
    assert lowered.count('"__evas_read_local_scalar"') == 4
    assert "bufferization.materialize_in_destination" in lowered
    # Only the operation's executable scalar payload may retain math.fma.
    assert len(re.findall(r"= math\.fma ", lowered)) == 1
    assert lowered.index('"kernel.macc"') < lowered.index("= math.fma ")


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_low_precision_fma_uses_fused_macc(tmp_path, dtype):
    signature = {name: "*" + dtype for name in ("a", "b", "c", "out")}
    signature["n"] = "i32"
    ttir, lowered, _ = compile_frontend(low_precision_fma_kernel, signature, {"BLOCK": 32}, tmp_path)
    assert "math.fma" in ttir
    assert '"kernel.macc"' in lowered


@triton.jit
def promoted_scalar_fma_kernel(a, b, c, out):
    offset = tl.program_id(0)
    x = tl.load(a + offset).to(tl.float32)
    y = tl.load(b + offset).to(tl.float32)
    z = tl.load(c + offset).to(tl.float32)
    tl.store(out + offset, tl.fma(x, y, z))


@pytest.mark.parametrize("dtype", ["fp16", "fp32", "bf16"])
def test_promoted_scalar_fma_uses_fused_fp32(tmp_path, dtype):
    signature = {name: "*" + dtype for name in ("a", "b", "c")}
    signature["out"] = "*fp32"
    ttir, lowered, _ = compile_frontend(promoted_scalar_fma_kernel, signature, {}, tmp_path)
    assert "math.fma" in ttir
    assert '"kernel.macc"' in lowered
    assert re.search(r"math.fma .* : f32", lowered)
    assert "tensor<1xf32>" in lowered
