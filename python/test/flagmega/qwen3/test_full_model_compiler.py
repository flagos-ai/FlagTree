# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT

from flagtree.flagmega.compiler import Compiler
from flagtree.flagmega.artifacts import write_artifact
from flagtree.flagmega.codegen.triton import describe_tir_package
from flagtree.flagmega.importer import import_qwen3_model
from flagtree.flagmega import ir as fm
from flagtree.flagmega.runtime import (
    GeneratedTirPagedAttentionModelModule,
    load,
)

from .helpers import full_checkpoint


def test_two_layer_model_compiles_to_shared_decode_and_preserves_state_abi(tmp_path):
    checkpoint = full_checkpoint(num_hidden_layers=2)
    model = import_qwen3_model(checkpoint)
    result = Compiler().compile(model).module
    assert result.stage == "bufferized_tir"

    descriptor = describe_tir_package(result)
    assert result.metadata["codegen_package_plan"]["kind"] == "tir_call_graph"
    assert descriptor["grid"] == [128, 1, 1]
    calls = [event for event in descriptor["entry_events"] if event["kind"] == "function_call"]
    first, second = (event for event in calls if event["callee"] == "decode_layer")
    assert first["symbol"] == second["symbol"]
    assert first["arguments"] != second["arguments"]
    assert result.function_map["decode_layer"].attrs["noinline"]

    artifact = write_artifact(result, tmp_path / "model", target="nvidia-sm90", checkpoint=checkpoint,
                              emit_executable=True)
    runtime = load(artifact)
    assert isinstance(runtime, GeneratedTirPagedAttentionModelModule)
    assert runtime.state_config.num_layers == 2
    plan = fm.verify_buffer_plan(result)
    state, = (node for node in result.function_map[result.entry].parameters
              if isinstance(result.node_map[node].type, fm.RefType))
    assert dict(plan.entry_outputs)["updated_state"] == dict(plan.entry_inputs)[state]


def test_vectorization_optimizes_the_reusable_decode_body_once():
    module = import_qwen3_model(full_checkpoint(num_hidden_layers=3))

    compiler = Compiler()
    decomposed = compiler.run_stage(module, "decompose-gdn").module
    candidates = compiler.run_stage(decomposed, "propose-vectorization").module
    vectorized = compiler.run_stage(candidates, "apply-vectorization").module

    compute = vectorized.node_map["decode_layer_after_attention.vectorized.compute"]
    assert compute.metadata["vectorization_inputs"] == (
        "decode_layer_hidden",
        "decode_layer_attention_output",
    )
    assert sum(node.op == "builtin.call" for node in vectorized.nodes) == 3


def test_qkv_offline_transpose_and_pack_are_lifted_to_each_call_actual():
    compiler = Compiler()
    current = import_qwen3_model(full_checkpoint(num_hidden_layers=2))
    for stage in (
            "decompose-gdn",
            "propose-vectorization",
            "apply-vectorization",
            "propose-packing",
            "apply-packing",
    ):
        current = compiler.run_stage(current, stage).module

    decode_layer = current.function_map["decode_layer"]
    packed_formals = tuple(value for value in decode_layer.parameters
                           if "qkv_projection" in value and value.endswith(".parameter"))
    assert len(packed_formals) == 3
    for layer in range(2):
        call = current.node_map[f"layer_{layer}_decode_layer_call"]
        call_inputs = set(call.inputs)
        lifted_roots = tuple(
            node for node in current.nodes
            if node.id.startswith(f"layer_{layer}_decode_layer_call.") and "qkv_projection" in node.id and node.
            metadata.get("lifted_from_function") == "decode_layer" and node.metadata.get("packed_layout") == "k_major")
        assert len(lifted_roots) == 3
        assert {node.id for node in lifted_roots} <= call_inputs
