# explicit warp specialize
"""Explicit warp domains retain CTA scope and distinct rendezvous phases."""

import pytest
import triton
from triton._C import libtriton
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon._runtime import GluonASTSource

if not hasattr(libtriton, "hcu"):
    pytest.skip("HCU compiler required", allow_module_level=True)

from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl


def _memory_boundaries_compile(fn, constants, warps):
    signature = dict(O="*i32", **{k: "constexpr" for k in constants})
    return triton.compile(GluonASTSource(fn, signature, constants), target=GPUTarget("hip", "gfx936", 64),
                          options=dict(num_warps=warps, num_stages=1))


@g.jit
def _memory_boundaries_void_asm(O):
    gl.inline_asm_elementwise("s_nop 0", "", [], dtype=(), is_pure=False, pack=1)
    gl.store(O, 1)


def test_unsupported_resultless_asm_diagnosed_before_result_index(capfd):
    with pytest.raises(Exception):
        _memory_boundaries_compile(_memory_boundaries_void_asm, {}, 1)
    assert "HCU elementwise inline asm requires at least one result" in capfd.readouterr().err


@g.jit
def _memory_boundaries_ordinary_asm(O):
    value = gl.inline_asm_elementwise("v_mov_b32 $0, $1", "=v,v", [7], dtype=gl.int32, is_pure=False, pack=1)
    gl.store(O, value)


def test_result_asm_still_compiles():
    kernel = _memory_boundaries_compile(_memory_boundaries_ordinary_asm, {}, 1)
    assert "v_mov_b32" in kernel.asm["amdgcn"]
