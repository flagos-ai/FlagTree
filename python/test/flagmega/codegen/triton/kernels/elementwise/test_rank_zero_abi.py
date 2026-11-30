# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Rank-zero elementwise operations read the by-value entry ABI."""

from dataclasses import replace

import pytest

from flagtree.flagmega import ir as fm
from flagtree.flagmega.codegen.triton import describe_tir_package, render_tir_package
from flagtree.flagmega.compiler import Compiler
from flagtree.flagmega.targets import NvidiaSm90Target
from flagtree.flagmega.targets.portable_triton_implementations import portable_triton_implementation_model


@pytest.mark.parametrize("variant,tile", (("add", 256), ("mul", 1), ("silu", 1), ("cast", 256)))
def test_rank_zero_arithmetic_reads_by_value_parameters(tile, variant):

    class Graph(fm.Module):

        def forward(self):
            value = self.input("value", fm.tensor_type("bfloat16", ()), id="value")
            if variant == "cast":
                output = fm.F.tensors.cast(value, fm.DType.FLOAT32, name="output")
            elif variant == "silu":
                output = fm.F.math.silu(value, name="output")
            else:
                output = getattr(fm.F.math, variant)(value, value, name="output")
            self.function("main", (value, ), (output, ))

    model = portable_triton_implementation_model()
    implementations = tuple(
        replace(value, parameters={"elements_per_program": tile}) if value.id ==
        f"tir.elementwise.{variant}.scalar" else value for value in model.implementations)
    compiler = Compiler()
    compiler.target = NvidiaSm90Target(triton_implementation_model=replace(model, implementations=implementations))
    final = compiler.compile(Graph(dialect="nn", stage="frozen_constants", entry="main").build()).module
    package = describe_tir_package(final)
    call, = (value for value in package["render_calls"] if value["family"] == "elementwise")
    assert call["lhs"] == "value"
    assert call["lhs_scalar_type"] == "tl.bfloat16"
    if variant in {"add", "mul"}:
        assert call["rhs"] == "value"
        assert call["rhs_scalar_type"] == "tl.bfloat16"
    assert call["tile"] == tile and call["local_capacity"] == 1
    source = render_tir_package(package, "rank_zero")
    compile(source, "rank_zero.py", "exec")
    assert "tl.cast(value, tl.bfloat16)" in source
