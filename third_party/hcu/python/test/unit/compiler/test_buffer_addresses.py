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

from importlib import import_module
if not hasattr(libtriton, "hcu"):
    pytest.skip("HCU backend is not built", allow_module_level=True)
_uniform_resource_indices_HIPBackend = import_module("triton.backends.hcu.compiler").HIPBackend


def _uniform_resource_indices_lower(tmp_path, mode='uniform', bits=64, arch='gfx936', kernel=True):
    input_value = 'workgroup'
    count = '    %count = llvm.mlir.constant(1024 : i64) : i64'
    prepare = '    %wide = llvm.zext %id : i32 to i64'
    index = '%wide'
    if mode == 'varying': input_value = 'workitem'
    if bits == 32:
        prepare = ''
        index = '%id'
    elif bits < 32:
        prepare = f'    %narrow = llvm.trunc %id : i32 to i{bits}'
        index = '%narrow'
    elif bits > 64:
        prepare = f'    %wide = llvm.zext %id : i32 to i{bits}'
    if mode == 'undef':
        prepare = f'    %wide = llvm.mlir.undef : i{bits}'
        index = '%wide'
    if mode == 'freeze':
        prepare = f'    %unknown = llvm.mlir.undef : i{bits}\n    %wide = llvm.freeze %unknown : i{bits}'
        index = '%wide'
    if mode == 'arg':
        prepare = ''
        index = '%arg'
        bits = 64
    if mode == 'wide_count': count = '    %count = llvm.mlir.constant(4294967296 : i64) : i64'
    if mode == 'varying_count':
        count = '    %count32 = llvm.call @llvm.amdgcn.workitem.id.x() : () -> i32\n    %count = llvm.zext %count32 : i32 to i64'
    if mode == 'arg_count': count = '    %count = llvm.and %arg, %mask : i64'
    if mode == 'constant':
        prepare = f'    %wide = llvm.mlir.constant(8 : i{bits}) : i{bits}'
        index = '%wide'
    text = f'''module {{
  llvm.func @llvm.amdgcn.workgroup.id.x() -> i32
  llvm.func @llvm.amdgcn.workitem.id.x() -> i32
  llvm.func @llvm.amdgcn.make.buffer.rsrc.p8.p1(!llvm.ptr<1>, i16, i64, i32) -> !llvm.ptr<8>
  llvm.func @fixture(%base: !llvm.ptr<1>, %arg: i64) {{
    %id = llvm.call @llvm.amdgcn.{input_value}.id.x() : () -> i32
    %stride = llvm.mlir.constant(16448 : i16) : i16
    %flags = llvm.mlir.constant(131072 : i32) : i32
    %mask = llvm.mlir.constant(4294967295 : i64) : i64
{prepare}
{count}
    %address = llvm.getelementptr %base[{index}] : (!llvm.ptr<1>, i{bits}) -> !llvm.ptr<1>, i8
    %resource = llvm.call @llvm.amdgcn.make.buffer.rsrc.p8.p1(%address, %stride, %count, %flags)
      : (!llvm.ptr<1>, i16, i64, i32) -> !llvm.ptr<8>
    llvm.return
  }}
}}'''
    path = tmp_path / 'resource.mlir'
    path.write_text(text)
    ctx = libtriton.ir.context()
    libtriton.ir.load_dialects(ctx)
    _uniform_resource_indices_HIPBackend(GPUTarget('hip', 'gfx936', 64)).load_dialects(ctx)
    mod = libtriton.ir.parse_mlir_module(str(path), ctx)
    libtriton.llvm.init_targets()
    llctx = libtriton.llvm.context()
    ll = libtriton.llvm.to_module(mod, llctx)
    libtriton.hcu.attach_target_triple(ll)
    libtriton.llvm.attach_datalayout(ll, libtriton.hcu.TARGET_TRIPLE, 'gfx936', '')
    for function in ll.get_functions():
        if function.name == 'fixture' and kernel: function.set_calling_conv(libtriton.hcu.CALLING_CONV_AMDGPU_KERNEL)
    before = str(ll)
    changed = libtriton.hcu.preserve_uniform_resource_indices(ll, arch)
    after = str(ll)
    again = libtriton.hcu.preserve_uniform_resource_indices(ll, arch)
    assert again == 0
    return changed, before, after


from ._helpers import load_fixture
from triton._C.libtriton import hcu

from triton.backends.hcu import buffer_resource_abi, compiler_hcu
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


def test_clang18_buffer_resource_rejection_is_backend_compile_failure(monkeypatch, tmp_path):
    clang = tmp_path / "clang"
    clang.touch()
    monkeypatch.setattr(compiler_hcu.HIPBackend, "path_to_rocm_clang", staticmethod(lambda: clang))
    monkeypatch.setattr(buffer_resource_abi, "_count_width", lambda *args: 32)
    backend = compiler_hcu.HIPBackend(GPUTarget("hip", "gfx936", 64))
    source = _buffer_resource_native_abi_resource_module("4294967296") + """
define amdgpu_kernel void @kernel() {
  ret void
}
"""
    with pytest.raises(HSACOError, match="32-bit buffer resource count"):
        backend.make_amdgcn(source, {}, backend.parse_options({}))


@pytest.mark.parametrize(("clang_widths", "linker_widths", "expected"), [
    ((32, ), None, 32),
    ((64, ), None, 64),
    ((64, 32), (32, ), 32),
    ((64, ), (32, ), None),
])
def test_buffer_resource_abi_checks_the_selected_tools(monkeypatch, clang_widths, linker_widths, expected):
    from types import SimpleNamespace

    def run(command, *, input, capture_output, text):
        assert input.lstrip().startswith('target triple = "amdgcn-amd-amdhsa"')
        widths = clang_widths if command[0] == "/clang" else linker_widths
        width = 64 if "(ptr addrspace(1), i16, i64, i32)" in input else 32
        return SimpleNamespace(returncode=0 if width in widths else 1, stderr="incorrect argument type")

    monkeypatch.setattr(buffer_resource_abi.subprocess, "run", run)
    # Bypass the cache so each test supplies independent tool behavior.
    count_width = buffer_resource_abi._count_width.__wrapped__
    linker = ("/llvm-link", ()) if linker_widths is not None else None
    if expected is None:
        with pytest.raises(HSACOError, match="No compatible HCU buffer-resource count width"):
            count_width(("/clang", ()), "gfx936", linker)
    else:
        assert count_width(("/clang", ()), "gfx936", linker) == expected


# range analysis

if not hasattr(libtriton, "hcu"):
    pytest.skip("HCU compiler bindings are required", allow_module_level=True)

_range_analysis_compiler = pytest.importorskip("triton.backends.hcu.compiler")


@pytest.mark.parametrize("lower,other,upper,step,limit", [
    (0, 8, 16, 2, 4),
    (1, 10, 19, 3, 3),
    (-8, 0, 8, 2, 4),
])
def test_dynamic_lower_bound_keeps_variable_trip_count(tmp_path, lower, other, upper, step, limit):
    # One input runs more iterations than limit; the other does not. Using
    # the maximum lower bound to bound tripcount incorrectly proves true.
    assert (upper - lower + step - 1) // step > limit
    assert (upper - other + step - 1) // step <= limit
    source = tmp_path / "dynamic_lower.mlir"
    source.write_text(f'''module attributes {{"ttg.num-warps" = 4 : i32}} {{
  tt.func @dynamic_lower(%choose_lower: i1) -> i1 {{
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %low = arith.constant {lower} : i32
    %other = arith.constant {other} : i32
    %upper = arith.constant {upper} : i32
    %step = arith.constant {step} : i32
    %limit = arith.constant {limit} : i32
    %begin = arith.select %choose_lower, %low, %other : i32
    %count = scf.for %iv = %begin to %upper step %step iter_args(%acc = %zero) -> (i32) : i32 {{
      %next = arith.addi %acc, %one : i32
      scf.yield %next : i32
    }}
    %result = arith.cmpi sle, %count, %limit : i32
    tt.return %result : i1
  }}
}}
''')
    ir, passes, hcu = libtriton.ir, libtriton.passes, libtriton.hcu
    context = ir.context()
    ir.load_dialects(context)
    _range_analysis_compiler.HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)
    module = ir.parse_mlir_module(str(source), context)
    pm = ir.pass_manager(context)
    hcu.passes.ttgpuir.add_fold_true_cmpi(pm)
    passes.common.add_canonicalizer(pm)
    pm.run(module, "test_dynamic_lower_range")
    result = str(module)
    assert "scf.for" in result
    assert "arith.cmpi sle" in result


# structured register vectors
