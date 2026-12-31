# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Kernel schema contracts and executable Linalg payloads, without an SDK.

The host execution probes additionally need mlir-opt, mlir-translate, llc and cc
on PATH. They execute generalized payloads, not device code or SDK approximations.
"""

import ctypes
import math
import shutil
import subprocess

import pytest


@pytest.fixture
def optimize():
    tool = shutil.which("triton-opt")
    if tool is None:
        pytest.skip("put the EVAS build's bin directory on PATH")

    def run(source, *passes, error=None):
        result = subprocess.run([tool, *passes], input=source, text=True, capture_output=True, timeout=15)
        if error is None:
            assert result.returncode == 0, result.stderr
            return result.stdout
        assert result.returncode == 1, result.stderr
        assert error in result.stderr
        return result.stderr

    return run


def take(source="4xf32", indices="2xi32", output="2xf32", axis=0):
    return f"""module {{func.func @probe(%a: tensor<{source}>, %i: tensor<{indices}>, %out: tensor<{output}>) -> tensor<{output}> {{
    %r = kernel.take ins(%a, %i : tensor<{source}>, tensor<{indices}>) outs(%out : tensor<{output}>) {{dimension : {axis}}} -> tensor<{output}>
    return %r : tensor<{output}>
    }}}}"""


@pytest.mark.parametrize("kwargs,error", [
    ({}, None),
    ({"source": "1xf32"}, None),  # Unstructured base views are not allocation bounds.
    ({"indices": "2xf32"}, "indices must be a rank-one integer"),
    ({"indices": "1x2xi32"}, "indices must be a rank-one integer"),
    ({"output": "3xf32"}, "selected axis by the index count"),
    ({"output": "2xi32"}, "element types must match"),
    ({"axis": -1}, "dimension must be within"),
])
def test_take_contract(optimize, kwargs, error):
    optimize(take(**kwargs), error=error)


def arg_reduce(op, source="2x4xf32", output="2xui32", axes="1"):
    return f"""module {{func.func @probe(%a: tensor<{source}>, %out: tensor<{output}>) -> tensor<{output}> {{
    %r = kernel.{op} ins(%a : tensor<{source}>) outs(%out : tensor<{output}>) {{dimensions : [{axes}]}} -> tensor<{output}>
    return %r : tensor<{output}>
    }}}}"""


@pytest.mark.parametrize("op", ["argmax", "argmin"])
@pytest.mark.parametrize("kwargs,error", [
    ({}, None),
    ({"output": "2x1xui32"}, None),
    ({"output": "1xui32", "axes": "0, 1"}, None),
    ({"axes": "1, 1"}, "dimensions must be unique"),
    ({"axes": ""}, "at least one reduction dimension"),
    ({"axes": "-1"}, "dimension must be within"),
    ({"output": "3xui32"}, "output shape must preserve"),
    ({"output": "2xi32"}, "output needs unsigned indices"),
    ({"source": "2x257xf32", "output": "2xui8"}, "output needs unsigned indices"),
    ({"source": "2x256xf32", "output": "2xui8"}, None),
])
def test_arg_reduction_contract(optimize, op, kwargs, error):
    optimize(arg_reduce(op, **kwargs), error=error)


def elementwise(name="bitwise_xor", inputs=("tensor<4xi32>", "tensor<4xi32>"), output="tensor<4xi32>", outputs=1):
    types = [*inputs, *([output] * outputs)]
    args = ", ".join(f"%a{i}: {t}" for i, t in enumerate(types))
    operands = ", ".join(f"%a{i}" for i in range(len(types)))
    scalar_types = [t.split("x")[-1].rstrip(">") if "<" in t else t for t in types]
    region_args = ", ".join(f"%v{i}: {t}" for i, t in enumerate(scalar_types))
    result = f" -> {output}" if outputs else ""
    result_name = "%r = " if outputs else ""
    returned = f"return %r : {output}" if outputs else "return"
    yield_op = f"linalg.yield %v{len(types) - 1} : {scalar_types[-1]}" if outputs else "linalg.yield"
    return f"""module {{func.func @probe({args}){result} {{
    {result_name}"kernel.{name}"({operands}) ({{^bb0({region_args}): {yield_op}
    }}) {{operandSegmentSizes = array<i32: {len(inputs)}, {outputs}>}} : ({', '.join(types)}) -> ({output if outputs else ''})
    {returned}
    }}}}"""


@pytest.mark.parametrize("kwargs,error", [
    ({"outputs": 0}, "exactly one DPS output"),
    ({"inputs": ("tensor<4xi32>", )}, "declared input arity"),
    ({"inputs": ("tensor<3xi32>", "tensor<4xi32>")}, "broadcast dimensions must match"),
    ({"inputs": ("tensor<1xi32>", "tensor<4xi32>")}, None),
    ({"inputs": ("tensor<*xi32>", "tensor<4xi32>")}, "input must be ranked"),
    ({"output": "tensor<*xi32>"}, "DPS output must be a ranked tensor or memref"),
    ({"inputs": ("tensor<4xf32>", "tensor<4xf32>"), "output": "tensor<4xf32>"}, "requires integer elements"),
    ({"name": "bitcast", "inputs": ("tensor<4xi8>", ), "output": "tensor<4xf32>"}, "bitcast element widths must match"),
    ({"name": "range", "inputs": ("i32", "i32")}, None),
    ({"name": "range", "inputs": ("tensor<4xi32>", "tensor<4xi32>")}, "range requires scalar"),
])
def test_elementwise_contract_before_linalg_verification(optimize, kwargs, error):
    optimize(elementwise(**kwargs), error=error)


@pytest.mark.parametrize("extent,success", [(65536, True), (131072, False)])
def test_topk_sdk_index_capacity(optimize, extent, success):
    source = f"""module {{tt.func @probe(%a: tensor<{extent}xf16>) -> (tensor<2xf16>, tensor<2xi32>) {{
    %v, %i = evas.topk %a {{k = 2 : i64, dimension = 0 : i64, largest = true}} : tensor<{extent}xf16> -> tensor<2xf16>, tensor<2xi32>
    tt.return %v, %i : tensor<2xf16>, tensor<2xi32>
    }}}}"""
    result = optimize(source, "--triton-to-evas", error=None if success else "SDK TopK index width 16 cannot represent")
    if success:
        assert "tensor<2xui16>" in result and "kernel.topk" in result and "kernel.cast" in result


@pytest.mark.parametrize("op,payload", [
    ("xori", "arith.xori"),
    ("andi", "arith.andi"),
    ("ori", "arith.ori"),
    ("shli", "arith.shli"),
    ("shrui", "arith.shrui"),
    ("shrsi", "arith.shrsi"),
    ("divsi", "arith.divsi"),
    ("divui", "arith.divui"),
    ("remsi", "arith.remsi"),
    ("remui", "arith.remui"),
])
def test_generalized_integer_payload(optimize, op, payload):
    source = f"""module {{tt.func @probe(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {{
    %r = arith.{op} %a, %b : tensor<4xi32>
    tt.return %r : tensor<4xi32>
    }}}}"""
    result = optimize(source, "--evas-triton-arith-to-linalg", "--linalg-generalize-named-ops")
    assert payload in result
    assert "kernel." not in result


class MemRef(ctypes.Structure):
    _fields_ = [("allocated", ctypes.c_void_p), ("aligned", ctypes.c_void_p), ("offset", ctypes.c_int64),
                ("size", ctypes.c_int64), ("stride", ctypes.c_int64)]


@pytest.fixture
def host_library(tmp_path, optimize):
    tools = [shutil.which(name) for name in ("mlir-opt", "mlir-translate", "llc", "cc")]
    if not all(tools):
        pytest.skip("host payload execution needs mlir-opt, mlir-translate, llc and cc on PATH")

    def compile_payload(expression, element="i32", output=None):
        output = output or element
        source = f"""module {{
        func.func @probe(%a: memref<4x{element}>, %b: memref<4x{element}>, %out: memref<4x{output}>) attributes {{llvm.emit_c_interface}} {{
          %av = bufferization.to_tensor %a restrict : memref<4x{element}> to tensor<4x{element}>
          %bv = bufferization.to_tensor %b restrict : memref<4x{element}> to tensor<4x{element}>
          {expression}
          bufferization.materialize_in_destination %r in writable %out : (tensor<4x{output}>, memref<4x{output}>) -> ()
          return
        }} }}"""
        lowered = optimize(source, "--evas-triton-arith-to-linalg", "--linalg-generalize-named-ops")
        command = [
            tools[0], "--one-shot-bufferize", "--convert-linalg-to-loops", "--lower-affine", "--convert-scf-to-cf",
            "--expand-strided-metadata", "--convert-math-to-llvm", "--convert-math-to-libm", "--convert-arith-to-llvm",
            "--finalize-memref-to-llvm", "--convert-cf-to-llvm", "--convert-func-to-llvm",
            "--reconcile-unrealized-casts"
        ]
        result = subprocess.run(command, input=lowered, text=True, capture_output=True, timeout=30)
        assert result.returncode == 0, result.stderr
        result = subprocess.run([tools[1], "--mlir-to-llvmir"], input=result.stdout, text=True, capture_output=True,
                                timeout=30)
        assert result.returncode == 0, result.stderr
        ir = tmp_path / "payload.ll"
        ir.write_text(result.stdout)
        obj = tmp_path / "payload.o"
        result = subprocess.run(
            [tools[2], "-filetype=obj", "-relocation-model=pic",
             str(ir), "-o", str(obj)], text=True, capture_output=True, timeout=30)
        assert result.returncode == 0, result.stderr
        library = tmp_path / "payload.so"
        result = subprocess.run(
            [tools[3], "-shared", str(obj), "-o", str(library), "-lm"], text=True, capture_output=True, timeout=30)
        assert result.returncode == 0, result.stderr
        loaded = ctypes.CDLL(str(library))
        function = loaded._mlir_ciface_probe
        function.argtypes = [ctypes.POINTER(MemRef)] * 3
        function.restype = None

        def run(a, b):
            ctype = ctypes.c_float if element == "f32" else ctypes.c_uint32
            out_type = ctypes.c_float if output == "f32" else ctypes.c_uint32
            arrays = [(ctype * 4)(*a), (ctype * 4)(*b), (out_type * 4)()]
            descriptors = [MemRef(ctypes.addressof(array), ctypes.addressof(array), 0, 4, 1) for array in arrays]
            function(*(ctypes.byref(descriptor) for descriptor in descriptors))
            return list(arrays[-1])

        return run

    return compile_payload


@pytest.mark.parametrize("operation", ["xori", "divui", "remui", "shrui"])
def test_execute_generalized_integer_payload(host_library, operation):
    run = host_library(f"%r = arith.{operation} %av, %bv : tensor<4xi32>")
    a, b = [0xffffffff, 0x80000000, 16777217, 7], [3, 1, 2, 2]
    expected = {
        "xori": lambda x, y: x ^ y, "divui": lambda x, y: x // y, "remui": lambda x, y: x % y, "shrui":
        lambda x, y: x >> y
    }
    assert run(a, b) == [expected[operation](x, y) for x, y in zip(a, b)]


def test_execute_generalized_select_with_nan(host_library):
    run = host_library(
        "%cond = arith.cmpf olt, %av, %bv : tensor<4xf32>\n"
        "%r = arith.select %cond, %av, %bv : tensor<4xi1>, tensor<4xf32>", "f32")
    actual = run([float("nan"), -0.0, 2.0, -1.0], [5.0, 0.0, float("nan"), 1.0])
    assert actual[:2] == [5.0, 0.0] and math.copysign(1, actual[1]) == 1
    assert math.isnan(actual[2]) and actual[3] == -1.0


def test_execute_generalized_bitcast(host_library):
    run = host_library("%r = arith.bitcast %av : tensor<4xi32> to tensor<4xf32>", output="f32")
    bits = [0x3f800000, 0x80000000, 0x7f800000, 0x7fc00000]
    actual = run(bits, [0] * 4)
    assert actual[:3] == [1.0, -0.0, float("inf")]
    assert math.copysign(1, actual[1]) == -1 and math.isnan(actual[3])


@pytest.mark.parametrize("operation,reference", [("sin", math.sin), ("cos", math.cos), ("tan", math.tan),
                                                 ("exp2", lambda x: 2**x), ("log2", math.log2)])
def test_execute_generalized_math(host_library, operation, reference):
    run = host_library(f"%r = math.{operation} %av : tensor<4xf32>", "f32")
    values = [0.25, 0.5, 1.0, 1.5]
    assert run(values, [0] * 4) == pytest.approx([reference(value) for value in values], rel=2e-6)


def test_execute_generalized_range(host_library):
    run = host_library("%r = tt.make_range {start = 8 : i32, end = 12 : i32} : tensor<4xi32>")
    assert run([0] * 4, [0] * 4) == [8, 9, 10, 11]


def test_tensor_payloads_allow_cse(optimize):
    source = """module {tt.func @probe(%a: tensor<4xi32>, %b: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
      %x = arith.xori %a, %b : tensor<4xi32>
      %y = arith.xori %a, %b : tensor<4xi32>
      tt.return %x, %y : tensor<4xi32>, tensor<4xi32>
    }}"""
    result = optimize(source, "--evas-triton-arith-to-linalg", "--cse")
    assert result.count('"kernel.bitwise_xor"') == 1


def test_memref_writes_survive_cse(optimize):
    operation = """"kernel.bitwise_xor"(%a, %b, %out) ({
      ^bb0(%x: i32, %y: i32, %init: i32):
        %v = arith.xori %x, %y : i32
        linalg.yield %v : i32
    }) {operandSegmentSizes = array<i32: 2, 1>} : (memref<4xi32>, memref<4xi32>, memref<4xi32>) -> ()"""
    source = f"""module {{func.func @probe(%a: memref<4xi32>, %b: memref<4xi32>, %out: memref<4xi32>) {{
      {operation}
      {operation}
      return
    }}}}"""
    result = optimize(source, "--cse")
    assert result.count('"kernel.bitwise_xor"') == 2


def test_recursive_region_effects_survive_cse(optimize):
    source = """module {
      func.func private @observe()
      func.func @probe(%a: tensor<4xi32>, %b: tensor<4xi32>, %out: tensor<4xi32>) {
        %r = "kernel.bitwise_xor"(%a, %b, %out) ({
        ^bb0(%x: i32, %y: i32, %init: i32):
          func.call @observe() : () -> ()
          %v = arith.xori %x, %y : i32
          linalg.yield %v : i32
        }) {operandSegmentSizes = array<i32: 2, 1>} : (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
        return
      }
    }"""
    result = optimize(source, "--cse")
    assert '"kernel.bitwise_xor"' in result and "call @observe" in result


def test_execute_generalized_sigmoid(host_library):
    expression = ('%r = tt.extern_elementwise %av {libname = "evas", libpath = "", pure = true, '
                  'symbol = "__evas_sigmoid_f32"} : (tensor<4xf32>) -> tensor<4xf32>')
    run = host_library(expression, "f32")
    values = [-8.0, -0.5, 0.0, 2.0]
    assert run(values, [0] * 4) == pytest.approx([1 / (1 + math.exp(-x)) for x in values], abs=2e-7)


@pytest.mark.parametrize("approximation", ["none", "tanh"])
def test_execute_generalized_gelu(host_library, approximation):
    expression = (f'%r = tt.extern_elementwise %av {{libname = "evas", libpath = "", pure = true, '
                  f'symbol = "__evas_gelu_{approximation}_f32"}} : (tensor<4xf32>) -> tensor<4xf32>')
    run = host_library(expression, "f32")
    values = [-2.0, -0.5, 0.0, 1.5]
    if approximation == "none":
        expected = [0.5 * x * (1 + math.erf(x / math.sqrt(2))) for x in values]
    else:
        expected = [0.5 * x * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3))) for x in values]
    assert run(values, [0] * 4) == pytest.approx(expected, abs=2e-7)
