# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Evaluate emitted elementwise expressions, including SDK fp32 comparisons.

These probes validate lowering semantics without NumPy or a device. They do
not emulate SDK code generation or establish hardware numerical accuracy.
"""

import math
import operator
import random
import re
import shutil
import struct
import subprocess

import pytest

FLOAT_PREDICATES = ("oeq", "one", "olt", "ole", "ogt", "oge", "ord", "ueq", "une", "ult", "ule", "ugt", "uge", "uno",
                    "false", "true")


def float_condition(predicate, lhs, rhs):
    unordered = math.isnan(lhs) or math.isnan(rhs)
    if predicate in ("true", "false"):
        return predicate == "true"
    if predicate in ("ord", "uno"):
        return unordered if predicate == "uno" else not unordered
    relation = {
        "eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge
    }
    comparison = relation[predicate[1:]](lhs, rhs)
    return (unordered or comparison) if predicate[0] == "u" else (not unordered and comparison)


def compile_expression(tmp_path, expression, element="i32", result=None):
    tool = shutil.which("triton-opt")
    if tool is None:
        pytest.skip("put the EVAS build's bin directory on PATH")
    result = result or element
    source = tmp_path / "expression.mlir"
    source.write_text(f"""module {{
  tt.func @probe(%a: tensor<16x{element}>, %b: tensor<16x{element}>) -> tensor<16x{result}> {{
    {expression}
    tt.return %r : tensor<16x{result}>
  }}
}}""")
    process = subprocess.run([tool, str(source), "--evas-triton-arith-to-linalg", "--mlir-print-op-generic"],
                             capture_output=True, text=True, timeout=30)
    assert process.returncode == 0, process.stderr
    return process.stdout


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def integer(value, element):
    width = int(element.lstrip("sui"))
    value = int(value) & ((1 << width) - 1)
    if width > 1 and not element.startswith("ui") and value & (1 << (width - 1)):
        value -= 1 << width
    return value


def evaluate(text, lhs, rhs):
    values = {"%arg0": lhs, "%arg1": rhs}
    types = {}
    compares = {"equal": operator.eq, "not_equal": operator.ne, "less": operator.lt, "less_equal": operator.le}
    bitwise = {"bitwise_and": operator.and_, "bitwise_or": operator.or_, "bitwise_xor": operator.xor}
    returned = re.search(r'"func.return"\((%\w+)\)', text)[1]
    # Evaluate the function-level named-op DAG. Scalar payloads are tested
    # separately; their nested SSA arguments are local to each region.
    for chunk in re.split(r'(?=^    %\w+ = ")', text, flags=re.MULTILINE):
        line = chunk.splitlines()[0] if chunk.splitlines() else ""
        match = re.match(r'    (%\w+) = "([\w.]+)"\(([^)]*)\)', line)
        if not match:
            continue
        name, op, operands = match.groups()
        arguments = re.findall(r"%\w+", operands)
        inputs = [values[arg] for arg in arguments]
        element = re.findall(r"-> (?:tensor<16x)?((?:[su]?i|f)\d+)>?", chunk)[-1]
        types[name] = element
        if op == "arith.constant":
            value = re.search(r"value = ([^ :}>]+)", line)[1]
            result = float(value) if element == "f32" else {"true": 1, "false": 0}.get(value, value)
            result = int(result) if element != "f32" else result
        elif op == "tensor.empty":
            result = None
        elif op in ("linalg.fill", "builtin.unrealized_conversion_cast"):
            result = inputs[0]
        elif op == "kernel.bitcast":
            source_type = types.get(arguments[0], "f32" if isinstance(inputs[0], float) else "i32")
            if source_type == "f32":
                result = struct.unpack("I", struct.pack("f", inputs[0]))[0]
            elif element == "f32":
                result = struct.unpack("f", struct.pack("I", inputs[0] & 0xffffffff))[0]
            else:
                result = inputs[0]
        elif op == "kernel.cast":
            if element == "f32":
                result = f32(inputs[0])
            elif isinstance(inputs[0], float):
                rounding = re.search(r"rounding_mode = (\d+)", chunk)
                # SDK enum: RTZ=1, RMM=4 (the default). Respect the actual IR;
                # assuming truncation here would hide a missing RTZ attribute.
                mode = int(rounding[1]) if rounding else 4
                if mode == 1:
                    result = math.trunc(inputs[0])
                elif mode == 4:
                    result = int(math.copysign(math.floor(abs(inputs[0]) + 0.5), inputs[0]))
                else:
                    pytest.fail(f"unexpected cast rounding mode: {mode}")
            else:
                result = inputs[0]
        elif op == "kernel.where":
            result = inputs[1] if inputs[0] else inputs[2]
        elif op == "kernel.shift_right_logical":
            result = (inputs[0] & 0xffffffff) >> inputs[1]
        elif op == "kernel.truncdiv":
            # Test the operation's integer contract, not a float approximation.
            quotient = abs(inputs[0]) // abs(inputs[1])
            result = -quotient if (inputs[0] < 0) != (inputs[1] < 0) else quotient
        elif op.removeprefix("kernel.") in compares:
            result = int(compares[op.removeprefix("kernel.")](f32(inputs[0]), f32(inputs[1])))
        elif op.removeprefix("kernel.") in bitwise:
            result = bitwise[op.removeprefix("kernel.")](inputs[0], inputs[1])
        else:
            pytest.fail(f"unexpected emitted operation: {op}")
        values[name] = integer(result, element) if result is not None and "i" in element else result
    return values[returned]


@pytest.mark.parametrize("operation,maximum,unsigned", [("maxsi", True, False), ("maxui", True, True),
                                                        ("minsi", False, False), ("minui", False, True)])
@pytest.mark.parametrize("width", [1, 8, 16, 32])
def test_integer_extrema_preserve_bits(tmp_path, operation, maximum, unsigned, width):
    element = f"i{width}"
    text = compile_expression(tmp_path, f"%r = arith.{operation} %a, %b : tensor<16x{element}>", element)
    mask = (1 << width) - 1
    values = [0, 1, mask, mask >> 1, 1 << (width - 1), (1 << 24) & mask, ((1 << 24) + 1) & mask]
    rng = random.Random(0)
    pairs = [(a, b) for a in values for b in values]
    pairs += [(rng.getrandbits(width), rng.getrandbits(width)) for _ in range(128)]
    order = (lambda x: x) if unsigned else lambda x: x - (1 << width) if x & (1 << (width - 1)) else x
    for a, b in pairs:
        expected = (max if maximum else min)((a, b), key=order)
        assert evaluate(text, integer(a, element), integer(b, element)) & mask == expected


@pytest.mark.parametrize("element", ["i8", "i16", "i32"])
def test_unsigned_division_preserves_interpretation(tmp_path, element):
    text = compile_expression(tmp_path, f"%r = arith.divui %a, %b : tensor<16x{element}>", element)
    width = int(element[1:])
    mask = (1 << width) - 1
    assert f"tensor<16xui{width}>" in text
    assert "kernel.truncdiv" in text
    for a in [0, 1, mask, mask >> 1, 1 << (width - 1)]:
        for b in [1, 2, 3, mask, 1 << (width - 1)]:
            assert evaluate(text, integer(a, element), integer(b, element)) & mask == a // b


@pytest.mark.parametrize("operation,maximum,ignore_nan", [("maximumf", True, False), ("minimumf", False, False),
                                                          ("maxnumf", True, True), ("minnumf", False, True)])
def test_float_extrema_nan_and_signed_zero(tmp_path, operation, maximum, ignore_nan):
    text = compile_expression(tmp_path, f"%r = arith.{operation} %a, %b : tensor<16xf32>", "f32")
    cases = [float("nan"), float("inf"), -float("inf"), -1.0, -0.0, 0.0, 1.0, f32(1e-40)]
    for a in cases:
        for b in cases:
            actual = evaluate(text, a, b)
            if math.isnan(a) or math.isnan(b):
                expected = (b if math.isnan(a) else a) if ignore_nan else float("nan")
            elif a == b == 0:
                signs = [math.copysign(1, a), math.copysign(1, b)]
                expected = math.copysign(0.0, (max if maximum else min)(signs))
            else:
                expected = (max if maximum else min)(a, b)
            assert math.isnan(actual) if math.isnan(expected) else actual == expected
            if expected == 0:
                assert math.copysign(1, actual) == math.copysign(1, expected)


@pytest.mark.parametrize("predicate", ["sge", "sle", "uge", "ule", "eq", "ne", "sgt", "slt", "ugt", "ult"])
def test_compare_select_keeps_predicate(tmp_path, predicate):
    text = compile_expression(
        tmp_path, f"""%c = arith.cmpi {predicate}, %a, %b : tensor<16xi32>
    %r = arith.select %c, %a, %b : tensor<16xi1>, tensor<16xi32>""")
    relation = {
        "ge": operator.ge, "le": operator.le, "eq": operator.eq, "ne": operator.ne, "gt": operator.gt, "lt": operator.lt
    }
    for a, b in [(-1, 1), (1, -1), (0, 0), (16777217, 16777216), (-2147483648, 2147483647)]:
        x, y = (a & 0xffffffff, b & 0xffffffff) if predicate.startswith("u") else (a, b)
        condition = relation[predicate[1:] if predicate[0] in "su" else predicate](x, y)
        assert evaluate(text, a, b) == (a if condition else b)


@pytest.mark.parametrize("predicate", FLOAT_PREDICATES)
def test_float_compare_select_preserves_nan_choice(tmp_path, predicate):
    text = compile_expression(
        tmp_path, f"""%c = arith.cmpf {predicate}, %a, %b : tensor<16xf32>
    %r = arith.select %c, %a, %b : tensor<16xi1>, tensor<16xf32>""", "f32")
    for a in [float("nan"), -0.0, 0.0, -1.0, 1.0]:
        for b in [float("nan"), -0.0, 0.0, -1.0, 1.0]:
            expected = a if float_condition(predicate, a, b) else b
            actual = evaluate(text, a, b)
            assert math.isnan(actual) if math.isnan(expected) else actual == expected
            if expected == 0:
                assert math.copysign(1, actual) == math.copysign(1, expected)


@pytest.mark.parametrize("operation,result", [("sitofp", "f32"), ("uitofp", "f32"), ("extsi", "i8"), ("extsi", "i32"),
                                              ("extui", "i8"), ("extui", "i32")])
def test_signed_i1_is_negative_one(tmp_path, operation, result):
    text = compile_expression(tmp_path, f"%r = arith.{operation} %a : tensor<16xi1> to tensor<16x{result}>", "i1",
                              result)
    assert evaluate(text, 0, 0) == 0
    assert evaluate(text, 1, 0) == (-1 if operation in ("sitofp", "extsi") else 1)


@pytest.mark.parametrize("operation", ["fptosi", "fptoui"])
def test_float_to_integer_truncates_toward_zero(tmp_path, operation):
    text = compile_expression(tmp_path, f"%r = arith.{operation} %a : tensor<16xf32> to tensor<16xi32>", "f32", "i32")
    values = [0.0, 0.5, 0.75, 1.5, 1.75, 123.875, 16777216.0]
    if operation == "fptosi":
        values += [-value for value in values]
    for value in values:
        assert evaluate(text, value, 0.0) == math.trunc(value)


@pytest.mark.parametrize("width", [1, 8, 16, 32])
@pytest.mark.parametrize("predicate", ["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"])
def test_integer_comparison_bits(tmp_path, width, predicate):
    element = f"i{width}"
    program = compile_expression(tmp_path, f"%r = arith.cmpi {predicate}, %a, %b : tensor<16x{element}>", element, "i1")
    bits = (1 << width) - 1
    sign = 1 << (width - 1)

    def signed(value):
        return value - (1 << width) if value & sign else value

    boundaries = [0, 1, bits, sign, sign - 1, (1 << 24) & bits, ((1 << 24) + 1) & bits]
    pairs = [(a, b) for a in boundaries for b in boundaries]
    rng = random.Random(0)
    pairs += [(rng.getrandbits(width), rng.getrandbits(width)) for _ in range(256)]
    relation = {
        "eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge
    }
    for a, b in pairs:
        left, right = (signed(a), signed(b)) if predicate.startswith("s") else (a, b)
        expected = relation[predicate[1:] if predicate[0] in "su" else predicate](left, right)
        # Hardware bool buffers contain 0/1; other signless integers use the
        # SDK's default signed interpretation until explicitly reinterpreted.
        actual = evaluate(program, a if width == 1 else signed(a), b if width == 1 else signed(b))
        assert actual == expected, (predicate, width, hex(a), hex(b))


@pytest.mark.parametrize(
    "predicate",
    ["oeq", "one", "olt", "ole", "ogt", "oge", "ord", "ueq", "une", "ult", "ule", "ugt", "uge", "uno", "false", "true"])
def test_float_comparison_nan_predicates(tmp_path, predicate):
    program = compile_expression(tmp_path, f"%r = arith.cmpf {predicate}, %a, %b : tensor<16xf32>", "f32", "i1")
    cases = [float("nan"), float("inf"), -float("inf"), -1.0, -0.0, 0.0, 1.0, f32(1e-40)]
    for a in cases:
        for b in cases:
            assert evaluate(program, a, b) == float_condition(predicate, a, b), (predicate, a, b)


@pytest.mark.parametrize("predicate,rhs", [("slt", 0), ("sle", -1), ("sge", 0), ("sgt", -1)])
def test_sign_bit_fast_path_matches_full_i32_domain(tmp_path, predicate, rhs):
    program = compile_expression(
        tmp_path, f"""%c = arith.constant dense<{rhs}> : tensor<16xi32>
    %r = arith.cmpi {predicate}, %a, %c : tensor<16xi32>""", "i32", "i1")
    assert "kernel.shift_right_logical" in program
    assert "kernel.less" not in program
    relation = {"slt": operator.lt, "sle": operator.le, "sge": operator.ge, "sgt": operator.gt}[predicate]
    for a in [-(1 << 31), -(1 << 24) - 1, -(1 << 24), -2, -1, 0, 1, (1 << 24), (1 << 24) + 1, (1 << 31) - 1]:
        assert evaluate(program, a, 0) == int(relation(a, rhs)), (predicate, rhs, a)


@pytest.mark.parametrize("operation,divisor", [("divui", 2), ("divui", 8), ("divui", 1 << 31), ("remui", 2),
                                               ("remui", 8), ("remui", 1 << 31)])
def test_pow2_unsigned_div_rem_fast_path_semantics(tmp_path, operation, divisor):
    signed_const = divisor - (1 << 32) if divisor >= (1 << 31) else divisor
    program = compile_expression(
        tmp_path, f"""%c = arith.constant dense<{signed_const}> : tensor<16xi32>
    %r = arith.{operation} %a, %c : tensor<16xi32>""", "i32", "i32")
    assert "kernel.truncdiv" not in program and "kernel.mod" not in program
    for a in [0, 1, 7, 8, 9, (1 << 24) + 3, (1 << 31) - 1, -(1 << 31), -1]:
        u = a & 0xffffffff
        expected = (u // divisor) if operation == "divui" else (u % divisor)
        assert (evaluate(program, a, 0) & 0xffffffff) == expected, (operation, divisor, hex(u))


@pytest.mark.parametrize("operation,maximum,ignore_nan", [("maximumf", True, False), ("minimumf", False, False),
                                                          ("maxnumf", True, True), ("minnumf", False, True)])
@pytest.mark.parametrize("const_str,const_val", [("0.0", 0.0), ("-0.0", -0.0), ("1.0", 1.0), ("-1.0", -1.0)])
@pytest.mark.parametrize("const_on_lhs", [False, True])
def test_float_extrema_constant_fast_path_preserves_nan_and_signed_zero(tmp_path, operation, maximum, ignore_nan,
                                                                        const_str, const_val, const_on_lhs):
    operands = "%c, %a" if const_on_lhs else "%a, %c"
    program = compile_expression(
        tmp_path, f"""%c = arith.constant dense<{const_str}> : tensor<16xf32>
    %r = arith.{operation} {operands} : tensor<16xf32>""", "f32", "f32")
    for x in [float("nan"), float("inf"), -float("inf"), -2.0, -1.0, -0.0, 0.0, 1.0, 2.0]:
        a, b = (const_val, x) if const_on_lhs else (x, const_val)
        actual = evaluate(program, x, 0.0)
        if math.isnan(a) or math.isnan(b):
            expected = (b if math.isnan(a) else a) if ignore_nan else float("nan")
        elif a == b == 0:
            signs = [math.copysign(1, a), math.copysign(1, b)]
            expected = math.copysign(0.0, (max if maximum else min)(signs))
        else:
            expected = (max if maximum else min)(a, b)
        assert math.isnan(actual) if math.isnan(expected) else actual == expected, (operation, const_str, const_on_lhs,
                                                                                    x)
        if expected == 0:
            assert math.copysign(1, actual) == math.copysign(1, expected), (operation, const_str, const_on_lhs, x)


@pytest.mark.parametrize("predicate,lhs", [("sgt", 0), ("sge", -1), ("sle", 0), ("slt", -1)])
def test_sign_bit_fast_path_const_on_lhs_matches_full_i32_domain(tmp_path, predicate, lhs):
    program = compile_expression(
        tmp_path, f"""%c = arith.constant dense<{lhs}> : tensor<16xi32>
    %r = arith.cmpi {predicate}, %c, %a : tensor<16xi32>""", "i32", "i1")
    assert "kernel.shift_right_logical" in program
    assert "kernel.less" not in program
    relation = {"sgt": operator.gt, "sge": operator.ge, "sle": operator.le, "slt": operator.lt}[predicate]
    for a in [-(1 << 31), -(1 << 24) - 1, -(1 << 24), -2, -1, 0, 1, (1 << 24), (1 << 24) + 1, (1 << 31) - 1]:
        assert evaluate(program, a, 0) == int(relation(lhs, a)), (predicate, lhs, a)


@pytest.mark.parametrize("predicate", ["slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"])
def test_bounded_i32_compare_fast_path_semantics(tmp_path, predicate):
    program = compile_expression(
        tmp_path, f"""%mask = arith.constant dense<255> : tensor<16xi32>
    %x = arith.andi %a, %mask : tensor<16xi32>
    %y = arith.andi %b, %mask : tensor<16xi32>
    %r = arith.cmpi {predicate}, %x, %y : tensor<16xi32>""", "i32", "i1")
    assert "kernel.bitwise_or" not in program
    assert "kernel.shift_right_logical" not in program
    relation = {"lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge}[predicate[1:]]
    for a in [0, 1, 127, 128, 255, -1, -(1 << 31)]:
        for b in [0, 1, 127, 128, 255, -1, (1 << 24) + 5]:
            assert evaluate(program, a, b) == int(relation(a & 255, b & 255)), (predicate, a, b)


@pytest.mark.parametrize("operation", ["divsi", "remsi"])
@pytest.mark.parametrize("divisor", [2, 4, 16, 1024])
def test_pow2_signed_nonneg_div_rem_fast_path_semantics(tmp_path, operation, divisor):
    program = compile_expression(
        tmp_path, f"""%mask = arith.constant dense<65535> : tensor<16xi32>
    %x = arith.andi %a, %mask : tensor<16xi32>
    %d = arith.constant dense<{divisor}> : tensor<16xi32>
    %r = arith.{operation} %x, %d : tensor<16xi32>""", "i32", "i32")
    assert "kernel.truncdiv" not in program and "kernel.mod" not in program
    for a in [0, 1, 2, 3, 15, 16, 17, 1023, 1024, 1025, 65535, -1, -(1 << 31)]:
        x = a & 65535
        expected = (x // divisor) if operation == "divsi" else (x % divisor)
        assert evaluate(program, a, 0) == expected, (operation, divisor, a)
