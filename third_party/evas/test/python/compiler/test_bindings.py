# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Native libtriton.evas contracts; requires its rebuilt extension, no SDK/device."""

import gc
import json
import weakref

import pytest
from triton._C import libtriton
from triton._C.libtriton import ir

native = libtriton.evas


@pytest.fixture
def context():
    result = ir.context()
    ir.load_dialects(result)
    native.load_dialects(result)
    return result


def test_parsed_modules_own_context_until_the_last_module_is_released():
    context = ir.context()
    ir.load_dialects(context)
    native.load_dialects(context)
    reference = weakref.ref(context)
    first = native.parse_module("module {}", context)
    second = native.parse_module("module {}", context)
    assert first.context is second.context is context
    del context, first.context, second.context
    gc.collect()
    assert reference() is not None
    assert first.verify() and second.verify()
    del first
    gc.collect()
    assert reference() is not None and second.verify()
    del second
    gc.collect()
    assert reference() is None


def test_parse_failure_allows_later_parsing_in_same_context(context):
    with pytest.raises(RuntimeError, match="Parse EVAS MLIR source failed"):
        native.parse_module("module { definitely-invalid", context)
    module = native.parse_module("module {}", context)
    assert module.context is context and module.verify()


@pytest.mark.parametrize("context", [None, object()])
def test_parse_requires_an_actual_mlir_context(context):
    with pytest.raises(TypeError):
        native.parse_module("module {}", context)


def test_ir_roundtrip_uses_sdk_printer_without_debug_locations(context):
    module = native.parse_module("module { func.func @entry() { return } }", context)
    text = native.module_to_string(module)
    assert "loc(" not in text
    assert native.module_to_string(native.parse_module(text, context)) == text


def test_entry_rename_updates_calls_and_is_idempotent(context):
    module = native.parse_module(
        """module {
      func.func @writer() { func.call @writer() : () -> ()
        func.call @writer_extra() : () -> ()
        return }
      func.func private @writer_extra() { return }
    }""", context)
    native.rename_kernel_entry(module, "writer")
    text = native.module_to_string(module)
    assert "func.func @kernel()" in text and "call @kernel()" in text
    assert "call @writer_extra()" in text and module.verify()
    native.rename_kernel_entry(module, "kernel")
    assert native.module_to_string(module) == text


@pytest.mark.parametrize("source,name,message", [
    ("func.func @other() { return }", "missing", "not found"),
    ("func.func private @declared()", "declared", "function definition"),
    ("func.func @writer() { return } func.func @kernel() { return }", "writer", "already exists"),
])
def test_failed_entry_rename_preserves_input(context, source, name, message):
    module = native.parse_module("module {" + source + "}", context)
    before = native.module_to_string(module)
    with pytest.raises(ValueError, match=message):
        native.rename_kernel_entry(module, name)
    assert native.module_to_string(module) == before and module.verify()


@pytest.fixture
def operations(context):
    module = native.parse_module(
        """module {
      tt.func public @kernel(%x: tensor<2x4x8xf32>, %i: i32) {
        tt.return
      }
    }""", context)
    function = module.get_function("kernel")
    terminators = []
    module.walk(lambda op: terminators.append(op) if op.get_name() == "tt.return" else None)
    builder = ir.builder(context)
    builder.set_insertion_point_to_start(terminators[0].get_block())
    return module, builder, [function.args(i) for i in range(2)]


def test_native_builders_create_verified_operations(operations):
    module, builder, (x, index) = operations
    topk = native.create_topk(builder, x, 4, 2, True, builder.get_int32_ty())
    assert str(topk.get_result(0).get_type()) == "tensor<2x4x4xf32>"
    assert str(topk.get_result(1).get_type()) == "tensor<2x4x4xi32>"
    assert module.verify()


@pytest.mark.parametrize("case", [
    "topk_scalar", "topk_negative_axis", "topk_axis_outside_rank", "topk_zero", "topk_too_large", "topk_non_power_two",
    "topk_wrong_index_type"
])
def test_invalid_native_builders_raise_without_leaving_invalid_ir(operations, case):
    module, builder, (x, index) = operations
    before = native.module_to_string(module)
    calls = {
        "topk_scalar": lambda: native.create_topk(builder, index, 1, 0, True, builder.get_int32_ty()),
        "topk_negative_axis": lambda: native.create_topk(builder, x, 4, -1, True, builder.get_int32_ty()),
        "topk_axis_outside_rank": lambda: native.create_topk(builder, x, 4, 3, True, builder.get_int32_ty()),
        "topk_zero": lambda: native.create_topk(builder, x, 0, 2, True, builder.get_int32_ty()),
        "topk_too_large": lambda: native.create_topk(builder, x, 16, 2, True, builder.get_int32_ty()),
        "topk_non_power_two": lambda: native.create_topk(builder, x, 3, 2, True, builder.get_int32_ty()),
        "topk_wrong_index_type": lambda: native.create_topk(builder, x, 4, 2, True, builder.get_int64_ty()),
    }
    with pytest.raises(ValueError):
        calls[case]()
    assert native.module_to_string(module) == before and module.verify()


def test_builder_without_an_insertion_block_fails_cleanly(operations, context):
    module, _, (x, _) = operations
    with pytest.raises(ValueError, match="insertion block"):
        native.create_topk(ir.builder(context), x, 4, 2, True, ir.builder(context).get_int32_ty())
    assert module.verify()


def test_access_export_is_readonly_and_pipeline_dumps_ir(context, tmp_path):
    module = native.parse_module(
        """module {
      tt.func public @kernel(%out: !tt.ptr<f32>) {
        %value = arith.constant 1.0 : f32
        tt.store %out, %value : !tt.ptr<f32>
        tt.return
      }
    }""", context)
    before = native.module_to_string(module)
    graph = json.loads(native.export_local_access(module))
    assert isinstance(graph["supported"], bool)
    assert native.module_to_string(module) == before
    manager = ir.pass_manager(context)
    directory = tmp_path / "pass dumps"
    native.enable_ir_dump(manager, str(directory))
    native.add_triton_to_evas_pipeline(manager)
    manager.run(module, "native_bindings")
    dumps = list(directory.rglob("*.mlir"))
    assert len(dumps) > 1 and module.verify()
    assert any("tt.func" in path.read_text() for path in dumps)


def test_empty_dump_directory_is_rejected(context):
    with pytest.raises(ValueError, match="non-empty directory"):
        native.enable_ir_dump(ir.pass_manager(context), "")


@pytest.mark.parametrize("elements", [65536, 131072])
def test_address_analysis_budget_does_not_reject_compilation(context, elements):
    module = native.parse_module(
        f"""module {{
      tt.func public @kernel(%out: !tt.ptr<i32>) {{
        %offsets = tt.make_range {{start = 0 : i32, end = {elements} : i32}} : tensor<{elements}xi32>
        %base = tt.splat %out : !tt.ptr<i32> -> tensor<{elements}x!tt.ptr<i32>>
        %ptrs = tt.addptr %base, %offsets : tensor<{elements}x!tt.ptr<i32>>, tensor<{elements}xi32>
        tt.store %ptrs, %offsets : tensor<{elements}x!tt.ptr<i32>>
        tt.return
      }}
    }}""", context)
    graph = json.loads(native.export_local_access(module))
    assert graph["supported"] == (elements <= 65536)
    if not graph["supported"]:
        assert "analysis limit" in graph["reason"]
    manager = ir.pass_manager(context)
    native.add_triton_to_evas_pipeline(manager)
    manager.run(module, "address_analysis_budget")
    assert module.verify() and "tt.store" not in native.module_to_string(module)


@pytest.mark.parametrize("source", [
    """func.func @entry(%bits: i32) -> f32 {
      %value = emitc.call_opaque "__evas_bitcast_i32_f32"(%bits) : (i32) -> f32
      return %value : f32
    }""",
    """func.func @entry(%value: memref<1xi32, 3>) -> i32 {
      %descriptor = builtin.unrealized_conversion_cast %value : memref<1xi32, 3> to !emitc.array<3xi64>
      %scalar = emitc.call_opaque "__evas_read_scalar_i32"(%descriptor) : (!emitc.array<3xi64>) -> i32
      return %scalar : i32
    }""",
    """func.func @entry(%flag: memref<1xf32, 3>) -> i1 {
      %descriptor = builtin.unrealized_conversion_cast %flag : memref<1xf32, 3> to !emitc.array<3xi64>
      %active = emitc.call_opaque "__evas_read_mask_predicate"(%descriptor) : (!emitc.array<3xi64>) -> i1
      return %active : i1
    }""",
])
def test_sdk_control_and_bitcast_bridges_roundtrip(context, source):
    module = native.parse_module("module {" + source + "}", context)
    text = native.module_to_string(module)
    native.rename_kernel_entry(module, "entry")
    assert "func.func @kernel" in native.module_to_string(module)
    assert native.parse_module(text, context).verify()
