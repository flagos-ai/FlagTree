"""Check the HCU buffer-resource ABI and conservative range analysis."""

import pytest

from triton._C import libtriton
from triton.backends.compiler import GPUTarget
from triton.runtime.errors import HSACOError

if not hasattr(libtriton, "hcu"):
    pytest.skip("HCU backend is not built", allow_module_level=True)

from triton.backends.hcu import buffer_resource_abi, compiler_hcu

BUFFER_RESOURCE_INTRINSIC = "@llvm.amdgcn.make.buffer.rsrc.p8.p1"


def _buffer_resource_module(count):
    return f"""
declare ptr addrspace(8) {BUFFER_RESOURCE_INTRINSIC}(ptr addrspace(1), i16, i64, i32)

define ptr addrspace(8) @resource(ptr addrspace(1) %base, i32 %count) {{
  %wide = zext i32 %count to i64
  %resource = call ptr addrspace(8) {BUFFER_RESOURCE_INTRINSIC}(ptr addrspace(1) %base, i16 0, i64 {count}, i32 0)
  ret ptr addrspace(8) %resource
}}
"""


@pytest.mark.parametrize("count", ["%wide", "4294967295"])
def test_clang18_buffer_resource_count_is_narrowed_when_proved(count):
    source = _buffer_resource_module(count)
    converted = libtriton.hcu.adapt_buffer_resources_for_clang18(source)
    declaration = next(line for line in converted.splitlines()
                       if line.startswith("declare") and BUFFER_RESOURCE_INTRINSIC in line)
    assert ", i16, i32, i32)" in declaration
    call = next(line for line in converted.splitlines() if f"call ptr addrspace(8) {BUFFER_RESOURCE_INTRINSIC}" in line)
    assert ", i64 " not in call


def test_clang18_buffer_resource_count_cannot_drop_nonzero_bits():
    with pytest.raises(ValueError, match="32-bit buffer resource count"):
        libtriton.hcu.adapt_buffer_resources_for_clang18(_buffer_resource_module("4294967296"))


@pytest.mark.parametrize("source", [
    f"; mentions {BUFFER_RESOURCE_INTRINSIC} without a declaration",
    _buffer_resource_module("0").replace(", i64", ", i32"),
])
def test_buffer_resource_abi_skips_modules_without_wide_declarations(source, tmp_path):
    # A missing executable would cause the ABI probe to fail.
    assert buffer_resource_abi.adapt_buffer_resources(source, tmp_path / "missing-clang", "gfx936") == source


def test_buffer_resource_abi_accepts_multiline_declarations(monkeypatch, tmp_path):
    clang = tmp_path / "clang"
    clang.touch()
    monkeypatch.setattr(buffer_resource_abi, "_count_width", lambda *args: 32)
    source = _buffer_resource_module("%wide").replace(
        f"declare ptr addrspace(8) {BUFFER_RESOURCE_INTRINSIC}(ptr addrspace(1), i16, i64, i32)",
        f'declare ptr addrspace(8) ; comment before the name\n {BUFFER_RESOURCE_INTRINSIC}(\n'
        ' ptr addrspace(1), i16,\n i64, i32)')
    converted = buffer_resource_abi.adapt_buffer_resources(source, clang, "gfx936")
    assert ", i16, i32, i32)" in converted


def test_clang18_buffer_resource_rejection_is_backend_compile_failure(monkeypatch, tmp_path):
    clang = tmp_path / "clang"
    clang.touch()
    monkeypatch.setattr(compiler_hcu.HIPBackend, "path_to_rocm_clang", staticmethod(lambda: clang))
    monkeypatch.setattr(buffer_resource_abi, "_count_width", lambda *args: 32)
    backend = compiler_hcu.HIPBackend(GPUTarget("hip", "gfx936", 64))
    source = _buffer_resource_module("4294967296") + """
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
    compiler_hcu.HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)
    module = ir.parse_mlir_module(str(source), context)
    pm = ir.pass_manager(context)
    hcu.passes.ttgpuir.add_fold_true_cmpi(pm)
    passes.common.add_canonicalizer(pm)
    pm.run(module, "test_dynamic_lower_range")
    result = str(module)
    assert "scf.for" in result
    assert "arith.cmpi sle" in result
