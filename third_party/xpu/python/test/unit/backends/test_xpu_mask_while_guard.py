"""Compile-only regressions for masked XPU3 cluster while loops."""

import os
import re

import pytest
import triton
import triton.language as tl
from triton import knobs
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

_ELFCONV = os.path.join(os.path.dirname(triton.__file__), "backends", "xpu", "xpu3", "bin", "xpu3-elfconv-triton")
pytestmark = pytest.mark.skipif("xpu" not in backends or not os.access(_ELFCONV, os.X_OK),
                                reason="Requires the XPU3 backend and toolchain")

XPU3 = GPUTarget("xpu", 3, 1)
F32_SIG = {"x_ptr": "*fp32", "y_ptr": "*fp32", "n": "i32"}


@triton.jit
def _grid_stride_while_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    bs = 0
    while bs < n:
        offs = bs + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        tl.store(y_ptr + offs, x + 1.0, mask=mask)
        bs += BLOCK


@triton.jit
def _while_accumulator_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    bs = 0
    acc = 0.0
    while bs < n:
        offs = bs + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        acc += tl.sum(x)
        bs += BLOCK
    tl.store(out_ptr, acc)


def _compile(fn, signature, tmp_path):
    source = ASTSource(fn=fn, signature=signature, constexprs={"BLOCK": 128})
    # Use an isolated cache: a binary-only cache hit has no ttxir. Request
    # the stage snapshot even when ordinary IR stringification is disabled.
    with knobs.cache.scope(), knobs.compilation.scope():
        knobs.cache.dir = str(tmp_path)
        knobs.compilation.store_binary_only = False
        knobs.compilation.use_ir_loc = "ttxir"
        # The tail guard only runs outside mask-zero mode.
        return triton.compile(source, target=XPU3, options={"is_use_mask_zero": 0})


def test_masked_access_in_grid_stride_while_is_guarded(tmp_path):
    compiled = _compile(_grid_stride_while_kernel, F32_SIG, tmp_path)
    ir = compiled.asm["ttxir"]

    assert "scf.while" in ir
    assert "scf.condition" in ir
    assert ir.count("scf.if") == 1, ir
    guard = ir.index("scf.if")
    assert ir.index("triton_xpu.gm2lm") > guard, ir
    assert ir.index("triton_xpu.lm2gm") > guard, ir

    extract = re.search(r"(%\w+) = \"triton_xpu\.extract\"\(%\w+\)", ir)
    if_op = re.search(r"scf\.if (%\w+) \{", ir)
    assert extract and if_op and extract.group(1) == if_op.group(1), ir

    length = re.search(r"(%\w+) = arith\.subi %\w+, %\w+ : tensor<\d+xi32", ir)
    gm2lm = re.search(r"\"triton_xpu\.gm2lm\"\(([^)]*)\)", ir)
    assert length and gm2lm and length.group(1) in gm2lm.group(1).split(", "), ir

    update = re.search(r"(%\w+) = arith\.addi %\w+, %c128_i32 : i32", ir)
    yielded = re.search(r"scf\.yield (%\w+) : i32", ir)
    assert update and yielded and update.group(1) == yielded.group(1), ir
    assert update.start() < guard, ir


def test_while_yield_feeding_off_the_mask_stays_predicated(tmp_path):
    compiled = _compile(_while_accumulator_kernel, {"x_ptr": "*fp32", "out_ptr": "*fp32", "n": "i32"}, tmp_path)
    ir = compiled.asm["ttxir"]

    assert "scf.while" in ir
    assert "triton_xpu.reduce" in ir

    length = re.search(r"(%\w+) = arith\.subi %\w+, %\w+ : tensor<\d+xi32", ir)
    gm2lm = re.search(r"\"triton_xpu\.gm2lm\"\(([^)]*)\)", ir)
    assert length and gm2lm and length.group(1) in gm2lm.group(1).split(", "), ir
    assert re.search(r"scf\.yield %\w+, %\w+ : i32, f32", ir), ir
