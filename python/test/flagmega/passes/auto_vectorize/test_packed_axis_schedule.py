# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT

import pytest

from flagtree.flagmega import ir as fm
from flagtree.flagmega.artifacts import write_artifact
from flagtree.flagmega.compiler import Compiler
from flagtree.flagmega.runtime import load
from flagtree.flagmega.selection import override_plan


def _module() -> fm.IRModule:
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    value_type = fm.tensor_type("bfloat16", (3, 17))
    lhs = builder.var("lhs", value_type, id="lhs")
    rhs = builder.var("rhs", value_type, id="rhs")
    output = builder.call("math.add", (lhs, rhs), value_type, id="output")
    builder.function("main", (lhs, rhs), (output, ))
    return builder.build(entry="main")


def _compile_axis_zero():
    compiler = Compiler()
    proposed = compiler.compile(_module(), stop_after="propose-vectorization").module
    plan = override_plan(proposed, (("vectorization.output", "vectorization.axes_0"), ))
    applied = compiler.run_stage(proposed, "apply-vectorization", plan=plan).module
    return compiler.compile(applied).module


def test_noncontiguous_axis_selection_survives_in_executable_tir():
    module = _compile_axis_zero()
    dispatch = next(value for node in module.nodes if (value := fm.kernel_dispatch_for_call(module, node)) is not None
                    and value.semantic_op == "math.vectorized_binary")
    schedule = dispatch.parameters["vector_schedule"]
    assert schedule["contract"]["kind"] == "axes"
    assert schedule["contract"]["axes"] == (0, )
    assert schedule["lowering"] == "packed_axes"

    output, = module.function_map[module.entry].outputs
    assert fm.logical_type(module.node_map[output].type) == fm.tensor_type("bfloat16", (3, 17))


@pytest.mark.gpu
def test_noncontiguous_axis_selection_executes_on_h800(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("SM90 CUDA is required")
    artifact = write_artifact(
        _compile_axis_zero(),
        tmp_path / "axis-zero",
        target="nvidia-sm90",
        emit_executable=True,
    )
    runtime = load(artifact, device="cuda:0")
    lhs = torch.randn((3, 17), dtype=torch.bfloat16, device="cuda:0")
    rhs = torch.randn_like(lhs)
    runtime.prepare(lhs, rhs)
    actual = runtime.run(lhs, rhs)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, lhs + rhs)
