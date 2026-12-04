# buffer store pairing
"""HCU scalar buffer stores combine only when both halfwords can be written."""

import re

import pytest
import triton
from triton._C import libtriton

from . import hcu_test_utils as memory_rules
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon.language.amd.cdna3 import buffer_store

from triton._C.libtriton import llvm

_factor_buffer_store_offsets_INTRINSIC = "llvm.amdgcn.raw.ptr.buffer.store.i32"


from triton.backends.hcu import compiler_hcu
from triton.runtime.errors import HSACOError

_buffer_resource_native_abi_INTRINSIC = "@llvm.amdgcn.make.buffer.rsrc.p8.p1"


def _buffer_resource_native_abi_resource_module(count):
    return f"""
declare ptr addrspace(8) {_buffer_resource_native_abi_INTRINSIC}(ptr addrspace(1), i16, i64, i32)

define ptr addrspace(8) @resource(ptr addrspace(1) %base, i32 %count) {{
  %wide = zext i32 %count to i64
  %resource = call ptr addrspace(8) {_buffer_resource_native_abi_INTRINSIC}(ptr addrspace(1) %base, i16 0, i64 {count}, i32 0)
  ret ptr addrspace(8) %resource
}}
"""


@pytest.mark.parametrize("count", ["%wide", "4294967295"])
def test_clang18_buffer_resource_count_is_narrowed_when_proved(count):
    source = _buffer_resource_native_abi_resource_module(count)
    converted = llvm.adapt_hcu_buffer_resources_for_clang18(source)
    declaration = next(line for line in converted.splitlines()
                       if line.startswith("declare") and _buffer_resource_native_abi_INTRINSIC in line)
    assert ", i16, i32, i32)" in declaration
    call = next(line for line in converted.splitlines()
                if f"call ptr addrspace(8) {_buffer_resource_native_abi_INTRINSIC}" in line)
    assert ", i64 " not in call


def test_clang18_buffer_resource_count_cannot_drop_nonzero_bits():
    with pytest.raises(ValueError, match="32-bit buffer resource count"):
        llvm.adapt_hcu_buffer_resources_for_clang18(_buffer_resource_native_abi_resource_module("4294967296"))


def test_clang18_buffer_resource_rejection_is_backend_compile_failure(monkeypatch):
    monkeypatch.setattr(compiler_hcu, "_hcu_clang_version", lambda: "clang version 18.0.0")
    backend = compiler_hcu.HIPBackend(GPUTarget("hip", "gfx936", 64))
    source = _buffer_resource_native_abi_resource_module("4294967296") + """
define amdgpu_kernel void @kernel() {
  ret void
}
"""
    with pytest.raises(HSACOError, match="32-bit buffer resource count"):
        backend.make_amdgcn(source, {}, backend.parse_options({}))


# range analysis

if not hasattr(libtriton, "hcu"):
    pytest.skip("HCU compiler bindings are required", allow_module_level=True)

_range_analysis_compiler = pytest.importorskip("triton.backends.hcu.compiler")
