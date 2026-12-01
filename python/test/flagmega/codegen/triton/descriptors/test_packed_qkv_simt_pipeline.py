# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""SIMT and MMA are separate implementations of the same packed QKV ABI."""

import pytest

from flagtree.flagmega.artifacts import write_artifact
from flagtree.flagmega.codegen.triton import describe_tir_package, render_tir_package
from flagtree.flagmega.importer import MemoryCheckpoint, TensorInfo
from flagtree.flagmega.ir import DType
from flagtree.flagmega.runtime import load

IMPLEMENTATION = "tir.qkv_parallel_linear.packed_gemv_smem_pipeline"


def test_simt_qkv_keeps_typed_pipe_and_inline_helpers(packed_qkv_simt_pipeline_module):
    package = describe_tir_package(packed_qkv_simt_pipeline_module)
    call = next(call for call in package["render_calls"] if call["family"] == "qkv_parallel_linear")
    assert call["variant"] == "packed_gemv_smem_pipeline"
    assert call["reduction_group"] == 128
    source = render_tir_package(package, "unit")
    assert f"@triton.jit\ndef {call['symbol']}__consumer_stage" in source
    assert "qkv_partial += qkv_weight * qkv_source[None, :]" in source
    assert "tl.dot(" not in source


def test_masked_tile_keeps_real_rhs_shape_in_the_tensor_map(packed_qkv_simt_pipeline_module, monkeypatch):
    from flagtree.flagmega.codegen.triton.kernel_call_renderers import _qkv_parallel_linear_call, _FAMILY_ENCODERS
    from flagtree.flagmega.errors import CodegenError
    captured = []

    def capture(raw):
        captured.append(dict(raw))
        return _qkv_parallel_linear_call(raw)

    monkeypatch.setitem(_FAMILY_ENCODERS, "qkv_parallel_linear", capture)
    describe_tir_package(packed_qkv_simt_pipeline_module)
    raw, = captured
    raw = {
        **raw, "parameters": {**raw["parameters"], "block_n": 64, "block_k": 256, "masked_n_tail": True},
        "shared_workspaces": ({**raw["shared_workspaces"][0], "shape":
                               (2, 1, 8, 16, 2, 64)}, raw["shared_workspaces"][1])
    }
    call = _qkv_parallel_linear_call(raw)
    request = call["host_tensor_descriptor_requests"][0]
    assert call["block_n"] == 64
    assert sum(output["local_n_capacity"] for output in call["outputs"]) == 32
    assert request["shape"][1] == 4  # Real RHS N/8, not the tile's eight groups.
    assert call["descriptor_block_shape"] == (1, 8, 16, 2, 64)
    with pytest.raises(CodegenError, match="full owner-local"):
        _qkv_parallel_linear_call({**raw, "parameters": {**raw["parameters"], "masked_n_tail": False}})
    with pytest.raises(CodegenError, match="full owner-local"):
        _qkv_parallel_linear_call({**raw, "parameters": {**raw["parameters"], "block_n": 16}})
    with pytest.raises(CodegenError, match="full owner-local"):
        _qkv_parallel_linear_call({**raw, "parameters": {**raw["parameters"], "block_k": 0}})
    with pytest.raises(CodegenError, match="boolean"):
        _qkv_parallel_linear_call({**raw, "parameters": {**raw["parameters"], "masked_n_tail": 1}})


@pytest.mark.gpu
def test_simt_qkv_matches_three_independent_matmuls(tmp_path, packed_qkv_simt_pipeline_module):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("SM90 is required")
    generator = torch.Generator().manual_seed(280)
    weights = {
        name: torch.randn((2048, n), generator=generator, dtype=torch.bfloat16) / 32
        for name, n in (("q_weight", 2048), ("k_weight", 1024), ("v_weight", 1024))
    }
    checkpoint = MemoryCheckpoint(
        {}, {name: TensorInfo(name, DType.BFLOAT16, tuple(value.shape), "memory")
             for name, value in weights.items()}, weights)
    artifact = write_artifact(packed_qkv_simt_pipeline_module, tmp_path / "qkv", target="nvidia-sm90",
                              checkpoint=checkpoint, emit_executable=True)
    runtime = load(artifact, device="cuda:0")
    value = torch.randn((1, 2048), generator=generator, dtype=torch.bfloat16).cuda() / 8
    outputs = tuple(torch.empty((1, n), dtype=torch.bfloat16, device="cuda") for n in (2048, 1024, 1024))
    runtime.prepare(value, *outputs)
    for _ in range(3):
        for output in outputs:
            output.fill_(float("nan"))
        runtime.run_into(value, *outputs)
        torch.cuda.synchronize()
        for output, weight in zip(outputs, weights.values()):
            torch.testing.assert_close(output, value @ weight.cuda(), atol=.03, rtol=.03)
    assert runtime.resource_report["spill_bytes"] == 0
