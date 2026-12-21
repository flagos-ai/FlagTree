# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Argument-effect contracts from real TTIR; requires an EVAS libtriton build.

No SDK, device, NumPy, torch tensors or external compiler tools are needed.
These tests analyze IR directly so inlining and canonicalization cannot hide
unsupported operations or simplify the pointer-flow cycles under test.
"""

import pytest
from triton._C import libtriton
from triton._C.libtriton import ir
from triton.backends.evas.arg_access import argument_access


@pytest.fixture(scope="module")
def analyze():
    context = ir.context()
    ir.load_dialects(context)
    libtriton.evas.load_dialects(context)

    def run(signature, body, declarations=""):
        module = libtriton.evas.parse_module(
            f"module {{\n{declarations}\ntt.func public @kernel({signature}) {{\n{body}\ntt.return\n}}\n}}", context)
        return argument_access(module)

    return run


def assert_access(access, roles, reasons=()):
    assert access == {
        "supported": not reasons,
        "roles": roles,
        "reasons": sorted(set(reasons)),
    }


def test_empty_entry_has_no_effects(analyze):
    assert_access(analyze("", ""), [])


def test_argument_order_and_roles_ignore_parameter_names(analyze):
    access = analyze(
        "%out: !tt.ptr<f32>, %input: !tt.ptr<f32>, %n: i32, %unused: !tt.ptr<f32>", """
        %value = tt.load %out : !tt.ptr<f32>
        tt.store %input, %value : !tt.ptr<f32>
    """)
    assert_access(access, ["r", "w", "none", "none"])


def test_masked_tensor_pointer_arithmetic_preserves_roots(analyze):
    access = analyze(
        "%input: !tt.ptr<f32>, %output: !tt.ptr<f32>, %n: i32", """
        %offsets = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
        %limit = tt.splat %n : i32 -> tensor<4xi32>
        %mask = arith.cmpi slt, %offsets, %limit : tensor<4xi32>
        %base = tt.splat %input : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
        %src = tt.addptr %base, %offsets : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
        %value = tt.load %src, %mask : tensor<4x!tt.ptr<f32>>
        %out = tt.splat %output : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
        %dst = tt.addptr %out, %offsets : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
        tt.store %dst, %value, %mask : tensor<4x!tt.ptr<f32>>
    """)
    assert_access(access, ["r", "w", "none"])


def test_selected_pointer_merges_read_write_effects(analyze):
    access = analyze(
        "%a: !tt.ptr<f32>, %b: !tt.ptr<f32>, %cond: i1", """
        %p = arith.select %cond, %a, %b : !tt.ptr<f32>
        %value = tt.load %p : !tt.ptr<f32>
        tt.store %p, %value : !tt.ptr<f32>
    """)
    assert_access(access, ["rw", "rw", "none"])


def test_zero_trip_loop_preserves_initial_pointer(analyze):
    access = analyze(
        "%input: !tt.ptr<f32>, %out: !tt.ptr<f32>", """
        %zero = arith.constant 0 : i32
        %one = arith.constant 1 : i32
        %p = scf.for %i = %zero to %zero step %one iter_args(%x = %input) -> (!tt.ptr<f32>) : i32 {
            %next = tt.addptr %x, %one : !tt.ptr<f32>, i32
            scf.yield %next : !tt.ptr<f32>
        }
        %value = tt.load %p : !tt.ptr<f32>
        tt.store %out, %value : !tt.ptr<f32>
    """)
    assert_access(access, ["r", "w"])


@pytest.mark.parametrize("count", [2, 16])
def test_loop_pointer_rotation_reaches_fixed_point(analyze, count):
    # All inputs can reach the first result as the unknown trip count varies.
    # Many iter_args require more propagation rounds than there are operations.
    inputs = ", ".join(f"%p{i}: !tt.ptr<f32>" for i in range(count))
    initial = ", ".join(f"%x{i} = %p{i}" for i in range(count))
    yielded = ", ".join(f"%x{(i + 1) % count}" for i in range(count))
    types = ", ".join(["!tt.ptr<f32>"] * count)
    access = analyze(
        f"{inputs}, %out: !tt.ptr<f32>, %n: i32", f"""
        %zero = arith.constant 0 : i32
        %one = arith.constant 1 : i32
        %result:{count} = scf.for %i = %zero to %n step %one iter_args({initial}) -> ({types}) : i32 {{
            scf.yield {yielded} : {types}
        }}
        %value = tt.load %result#0 : !tt.ptr<f32>
        tt.store %out, %value : !tt.ptr<f32>
    """)
    assert_access(access, ["r"] * count + ["w", "none"])


def test_loop_with_branch_merges_yielded_pointer_roots(analyze):
    access = analyze(
        "%a: !tt.ptr<f32>, %b: !tt.ptr<f32>, %out: !tt.ptr<f32>, %n: i32, %cond: i1", """
        %zero = arith.constant 0 : i32
        %one = arith.constant 1 : i32
        %p = scf.for %i = %zero to %n step %one iter_args(%x = %a) -> (!tt.ptr<f32>) : i32 {
            %q = scf.if %cond -> (!tt.ptr<f32>) {
                scf.yield %x : !tt.ptr<f32>
            } else {
                scf.yield %b : !tt.ptr<f32>
            }
            scf.yield %q : !tt.ptr<f32>
        }
        %value = tt.load %p : !tt.ptr<f32>
        tt.store %out, %value : !tt.ptr<f32>
    """)
    assert_access(access, ["r", "r", "w", "none", "none"])


def test_unstructured_branch_without_pointer_arguments_is_supported(analyze):
    access = analyze(
        "%input: !tt.ptr<f32>, %out: !tt.ptr<f32>, %cond: i1", """
        cf.cond_br %cond, ^read, ^exit
      ^read:
        %value = tt.load %input : !tt.ptr<f32>
        tt.store %out, %value : !tt.ptr<f32>
        cf.br ^exit
      ^exit:
    """)
    assert_access(access, ["r", "w", "none"])


def test_branch_carried_pointer_effects_remain_rejected(analyze):
    access = analyze(
        "%input: !tt.ptr<f32>, %out: !tt.ptr<f32>, %cond: i1", """
        cf.cond_br %cond, ^read(%input : !tt.ptr<f32>), ^exit
      ^read(%pointer: !tt.ptr<f32>):
        %value = tt.load %pointer : !tt.ptr<f32>
        tt.store %out, %value : !tt.ptr<f32>
        cf.br ^exit
      ^exit:
    """)
    assert_access(access, ["none", "w", "none"], ["cf.cond_br", "unresolved memory pointer"])


def test_pointer_loaded_from_memory_is_rejected(analyze):
    access = analyze(
        "%table: !tt.ptr<!tt.ptr<f32>>, %out: !tt.ptr<f32>", """
        %p = tt.load %table : !tt.ptr<!tt.ptr<f32>>
        %value = tt.load %p : !tt.ptr<f32>
        tt.store %out, %value : !tt.ptr<f32>
    """)
    assert_access(access, ["r", "w"], ["pointer-valued memory", "unresolved memory pointer"])


def test_pointer_stored_to_memory_is_rejected(analyze):
    access = analyze("%table: !tt.ptr<!tt.ptr<f32>>, %value: !tt.ptr<f32>", """
        tt.store %table, %value : !tt.ptr<!tt.ptr<f32>>
    """)
    assert_access(access, ["w", "none"], ["pointer-valued memory"])


def test_integer_to_pointer_provenance_is_rejected(analyze):
    access = analyze(
        "%address: i64, %out: !tt.ptr<f32>", """
        %p = tt.int_to_ptr %address : i64 -> !tt.ptr<f32>
        %value = tt.load %p : !tt.ptr<f32>
        tt.store %out, %value : !tt.ptr<f32>
    """)
    assert_access(access, ["none", "w"], ["tt.int_to_ptr", "unresolved memory pointer"])


@pytest.mark.parametrize("operation", [
    "tt.atomic_rmw add, acq_rel, gpu, %ptr, %value : (!tt.ptr<i32>, i32) -> i32",
    "tt.atomic_cas acq_rel, gpu, %ptr, %value, %value : (!tt.ptr<i32>, i32, i32) -> i32",
], ids=["rmw", "cas"])
def test_atomic_effects_are_rejected_and_reasons_deduplicated(analyze, operation):
    access = analyze("%ptr: !tt.ptr<i32>, %value: i32", f"%a = {operation}\n%b = {operation}")
    assert_access(access, ["none", "none"], ["atomic memory operation"])


@pytest.mark.parametrize("dialect", ["tt", "func"])
def test_uninlined_calls_are_rejected(analyze, dialect):
    access = analyze("%x: i32", f"%result = {dialect}.call @callee(%x) : (i32) -> i32",
                     f"{dialect}.func private @callee(i32) -> i32")
    assert_access(access, ["none"], [f"{dialect}.call"])


def test_pure_inline_assembly_is_still_rejected(analyze):
    access = analyze(
        "%x: i32", """
        %result = tt.elementwise_inline_asm "mov.b32 $0, $1;"
            {constraints = "=r,r", packed_element = 1 : i32, pure = true} %x : i32 -> i32
    """)
    assert_access(access, ["none"], ["tt.elementwise_inline_asm"])


@pytest.mark.parametrize("pure", [True, False])
def test_external_elementwise_requires_pure_contract(analyze, pure):
    access = analyze(
        "%input: !tt.ptr<f32>, %out: !tt.ptr<f32>", f"""
        %value = tt.load %input : !tt.ptr<f32>
        %result = tt.extern_elementwise %value
            {{libname = "math", libpath = "", symbol = "fabsf", pure = {str(pure).lower()}}} : (f32) -> f32
        tt.store %out, %result : !tt.ptr<f32>
    """)
    reasons = [] if pure else ["external operation without a pure contract"]
    assert_access(access, ["r", "w"], reasons)


@pytest.mark.parametrize("load", [False, True], ids=["unused", "load"])
def test_descriptor_argument_requires_pointer_lowering(analyze, load):
    body = """
        %zero = arith.constant 0 : i32
        %values = tt.descriptor_load %input[%zero] : !tt.tensordesc<tensor<16xf32>> -> tensor<16xf32>
        tt.store %out, %values : tensor<16x!tt.ptr<f32>>
    """ if load else ""
    access = analyze("%input: !tt.tensordesc<tensor<16xf32>>, %out: tensor<16x!tt.ptr<f32>>", body)
    assert_access(access, ["none", "none"], ["tensor descriptor must be lowered to pointers"])


def test_descriptor_construction_requires_pointer_lowering(analyze):
    access = analyze(
        "%base: !tt.ptr<f32>, %size: i32, %stride: i64", """
        %desc = tt.make_tensor_descriptor %base, [%size], [%stride] : <f32>, <tensor<16xf32>>
    """)
    assert_access(access, ["none", "none", "none"], ["tensor descriptor must be lowered to pointers"])
