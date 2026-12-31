# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Language contracts and native frontend integration; no SDK/device needed."""

import pytest
import triton
import triton.language as tl
from evas_test_support.frontend import compile_frontend
from triton._C import libtriton
from triton._C.libtriton import ir
from triton.language.extra.evas import libdevice, ops
from triton.language.semantic import TritonSemantic


@pytest.fixture
def inputs():
    context = ir.context()
    ir.load_dialects(context)
    libtriton.evas.load_dialects(context)
    types = [
        tl.block_type(tl.float32, [2, 4, 8]),
        tl.block_type(tl.float32, [4, 8]),
        tl.block_type(tl.float32, [4, 2, 8]),
        tl.block_type(tl.float32, [2, 4, 1]),
        tl.block_type(tl.float32, [4, 1]),
        tl.int32,
        tl.int64,
    ]
    signature = ", ".join(f"%arg{i}: {ty.to_ir(ir.builder(context))}" for i, ty in enumerate(types))
    module = libtriton.evas.parse_module(f"module {{ tt.func @test({signature}) {{ tt.return }} }}", context)
    terminators = []
    module.walk(lambda op: terminators.append(op) if op.get_name() == "tt.return" else None)
    builder = ir.builder(context)
    builder.set_insertion_point_to_start(terminators[0].get_block())
    function = module.get_function("test")
    tensors = [tl.tensor(function.args(i), ty) for i, ty in enumerate(types)]
    return module, TritonSemantic(builder), tensors


@pytest.mark.parametrize("axis", [2, -1, tl.constexpr(-1)])
def test_topk_normalizes_axis_and_infers_types(inputs, axis):
    module, semantic, (x, *_) = inputs
    values, indices = ops.topk(x, tl.constexpr(4), axis=axis, largest=False, _semantic=semantic)
    assert values.type == tl.block_type(tl.float32, [2, 4, 4])
    assert indices.type == tl.block_type(tl.int32, [2, 4, 4])
    text = libtriton.evas.module_to_string(module)
    assert "dimension = 2" in text and "largest = false" in text
    assert module.verify()


@pytest.mark.parametrize("options,error", [
    ({"k": 2.5}, TypeError),
    ({"k": "4"}, TypeError),
    ({"k": True}, TypeError),
    ({"axis": 1.5}, TypeError),
    ({"axis": "2"}, TypeError),
    ({"axis": True}, TypeError),
    ({"largest": 1}, TypeError),
    ({"largest": "false"}, TypeError),
    ({"axis": 3}, ValueError),
    ({"axis": -4}, ValueError),
    ({"k": 0}, ValueError),
    ({"k": 3}, ValueError),
    ({"k": 16}, ValueError),
])
def test_invalid_topk_attributes_do_not_insert_ops(inputs, options, error):
    module, semantic, (x, *_) = inputs
    before = libtriton.evas.module_to_string(module)
    arguments = {"k": 4, "axis": 2, **options}
    with pytest.raises(error):
        ops.topk(x, _semantic=semantic, **arguments)
    assert libtriton.evas.module_to_string(module) == before


def test_runtime_boolean_attribute_is_rejected(inputs):
    module, semantic, (x, _, _, _, _, scalar, _) = inputs
    with pytest.raises(TypeError, match="compile-time bool"):
        ops.topk(x, 4, largest=scalar, _semantic=semantic)
    assert "evas." not in libtriton.evas.module_to_string(module)


@triton.jit
def arg_index_kernel(x, out, AXIS: tl.constexpr, KEEP: tl.constexpr, MINIMUM: tl.constexpr):
    values = tl.load(x + tl.arange(0, 4)[:, None] * 8 + tl.arange(0, 8)[None, :])
    if MINIMUM:
        result = libdevice.argmin(values, AXIS, keep_dims=KEEP)
    else:
        result = libdevice.argmax(values, AXIS, keep_dims=KEEP)
    if KEEP:
        tl.static_assert(len(result.shape) == 2)
        if AXIS is None:
            tl.static_assert(result.shape[0] == 1 and result.shape[1] == 1)
        elif AXIS == 0:
            tl.static_assert(result.shape[0] == 1 and result.shape[1] == 8)
        else:
            tl.static_assert(result.shape[0] == 4 and result.shape[1] == 1)
    elif AXIS is None:
        tl.static_assert(len(result.shape) == 0)
    if AXIS is None and not KEEP:
        tl.store(out, result)
    else:
        tl.store(out + tl.arange(0, result.numel), tl.reshape(result, (result.numel, )))


@pytest.mark.parametrize("axis", [None, -1, 0, 1])
@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("minimum", [False, True])
def test_arg_index_axes_and_keep_dims_lower_to_native_ops(tmp_path, axis, keep, minimum):
    kind = "argmin" if minimum else "argmax"
    ttir, lowered, _ = compile_frontend(arg_index_kernel, {"x": "*fp32", "out": "*i32"},
                                        {"AXIS": axis, "KEEP": keep, "MINIMUM": minimum}, tmp_path)
    assert f'evas.reduce_kind = "{kind}"' in ttir
    assert f"kernel.{kind}" in lowered


@pytest.mark.parametrize("reduction", [libdevice.argmax, libdevice.argmin])
def test_arg_index_rejects_scalar_input_and_nonconstant_flags(inputs, reduction):
    module, semantic, (x, _, _, _, _, scalar, _) = inputs
    with pytest.raises(ValueError, match="block tensor"):
        reduction(scalar, _semantic=semantic)
    with pytest.raises(TypeError, match="compile-time bool"):
        reduction(x, axis=0, keep_dims=scalar, _semantic=semantic)
    assert "tt.reduce" not in libtriton.evas.module_to_string(module)


@triton.jit
def unary_constant_kernel(out, FN: tl.constexpr):
    tl.store(out, FN(0.25))


@triton.jit
def binary_constant_kernel(out, FN: tl.constexpr):
    tl.store(out, FN(1.0, 4.0))


@pytest.mark.parametrize("name", ["rint", "sin", "cos", "tan", "atan", "acos", "trunc"])
def test_math_accepts_constexpr_scalars(tmp_path, name):
    _, lowered, _ = compile_frontend(unary_constant_kernel, {"out": "*fp32"}, {"FN": getattr(libdevice, name)},
                                     tmp_path)
    assert "tt.store" not in lowered


@pytest.mark.parametrize("name", ["div_rz", "div_rn", "fmod", "atan2"])
def test_binary_math_accepts_constexpr_scalars(tmp_path, name):
    _, lowered, _ = compile_frontend(binary_constant_kernel, {"out": "*fp32"}, {"FN": getattr(libdevice, name)},
                                     tmp_path)
    assert "tt.store" not in lowered


@pytest.mark.parametrize("name,symbol", [
    ("tanh", "linalg.tanh"),
    ("asin", "kernel.arc_sin"),
    ("log10", "kernel.log10"),
    ("sigmoid", "kernel.sigmoid"),
    ("gelu_none", "kernel.gelu"),
    ("gelu_tanh", "kernel.gelu"),
    ("relu", "linalg.max"),
])
def test_shared_extern_helper_preserves_symbols(tmp_path, name, symbol):
    _, lowered, _ = compile_frontend(unary_vector_kernel, {"x": "*fp32", "out": "*fp32"},
                                     {"FN": getattr(libdevice, name)}, tmp_path)
    assert symbol in lowered


@triton.jit
def unary_vector_kernel(x, out, FN: tl.constexpr):
    indices = tl.arange(0, 16)
    tl.store(out + indices, FN(tl.load(x + indices)))


def test_fallback_uses_math_builtins_and_rejects_interface_stubs():
    assert libdevice.exp is tl.math.exp
    assert libdevice.sqrt is tl.math.sqrt
    with pytest.raises(AttributeError, match="byte_perm"):
        _ = libdevice.byte_perm


@triton.jit
def singleton_arg_index_kernel(x, out, ROWS: tl.constexpr, COLS: tl.constexpr, AXIS: tl.constexpr, KEEP: tl.constexpr,
                               MINIMUM: tl.constexpr):
    values = tl.load(x + tl.arange(0, ROWS)[:, None] * COLS + tl.arange(0, COLS)[None, :])
    if MINIMUM:
        result = libdevice.argmin(values, AXIS, keep_dims=KEEP)
    else:
        result = libdevice.argmax(values, AXIS, keep_dims=KEEP)
    if AXIS is None and not KEEP:
        tl.store(out, result)
    else:
        tl.store(out + tl.arange(0, result.numel), tl.reshape(result, (result.numel, )))


@pytest.mark.parametrize("shape,axis", [((4, 1), 1), ((4, 1), -1), ((1, 8), 0), ((1, 1), None)])
@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("minimum", [False, True])
def test_arg_index_singleton_axis_after_constant_folding(tmp_path, shape, axis, keep, minimum):
    _, lowered, _ = compile_frontend(
        singleton_arg_index_kernel, {"x": "*fp32", "out": "*i32"},
        {"ROWS": shape[0], "COLS": shape[1], "AXIS": axis, "KEEP": keep, "MINIMUM": minimum}, tmp_path)
    assert "tt.reduce" not in lowered
    kind = "argmin" if minimum else "argmax"
    assert f"kernel.{kind}" in lowered or "dense<0>" in lowered or "arith.constant 0 : i32" in lowered


@triton.jit
def sparse_row_mask_kernel(keys, values, out, ROWS: tl.constexpr, COLUMNS: tl.constexpr):
    c = tl.program_id(0) * 16 + tl.arange(0, 16)
    total = tl.zeros((16, ), tl.float32)
    for block in range(0, tl.cdiv(ROWS, 512)):
        r = block * 512 + tl.arange(0, 512)
        key = tl.load(keys + r, r < ROWS, other=0)
        mask = (r[:, None] < ROWS) & (c[None, :] < COLUMNS) & (key[:, None] != 0)
        offsets = r[:, None] * COLUMNS + c[None, :]
        value = tl.load(values + offsets, mask=mask, other=0)
        total += tl.sum(key[:, None].to(tl.float32) * value.to(tl.float32), axis=0)
    tl.store(out + c, total, mask=c < COLUMNS)


@pytest.mark.parametrize("dtype", ["fp16", "bf16", "fp32"])
def test_sparse_row_mask_in_reduction_loop(tmp_path, dtype):
    _, lowered, _ = compile_frontend(sparse_row_mask_kernel,
                                     {"keys": "*" + dtype, "values": "*" + dtype, "out": "*" + dtype},
                                     {"ROWS": 16384, "COLUMNS": 4096}, tmp_path, attrs={(i, ): [["tt.divisibility", 16]]
                                                                                        for i in range(3)})
    assert "kernel.take" in lowered
    assert "tts." not in lowered


@triton.jit
def special_predicate_tensor_kernel(x, out, KIND: tl.constexpr):
    offsets = tl.arange(0, 16)
    values = tl.load(x + offsets)
    if KIND == "finitef":
        flag = libdevice.finitef(values)
    elif KIND == "isinf":
        flag = libdevice.isinf(values)
    else:
        flag = libdevice.isnan(values)
    tl.store(out + offsets, flag.to(tl.int32))


@triton.jit
def special_predicate_scalar_kernel(x, out, KIND: tl.constexpr):
    value = tl.load(x)
    if KIND == "finitef":
        flag = libdevice.finitef(value)
    elif KIND == "isinf":
        flag = libdevice.isinf(value)
    else:
        flag = libdevice.isnan(value)
    tl.store(out, tl.where(flag, 1, 0))


@pytest.mark.parametrize("kind", ["finitef", "isinf", "isnan"])
@pytest.mark.parametrize("scalar", [False, True])
def test_special_value_predicates_use_integer_bitcasts_not_cmpf(tmp_path, kind, scalar):
    kernel = special_predicate_scalar_kernel if scalar else special_predicate_tensor_kernel
    ttir, lowered, _ = compile_frontend(kernel, {"x": "*fp32", "out": "*i32"}, {"KIND": kind}, tmp_path)
    # Must classify via integer bit patterns so device -ffast-math cannot fold
    # NaN/Inf predicates away on either tensors or scalars.
    assert "arith.cmpf" not in ttir
    assert "tt.bitcast" in ttir or "arith.bitcast" in ttir
    if scalar:
        assert "__evas_bitcast_f32_i32" in lowered
    else:
        assert "kernel.bitcast" in lowered
