# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Gate/up projection and SwiGLU over an owner's intermediate features."""

from flagtree.flagmega.codegen.triton.physical_access import emit_local_scalar_offset
from flagtree.flagmega.codegen.triton.sparse_experts.common import last_axis_offset, stage_context
from flagtree.flagmega.codegen.triton.sparse_experts.pipeline import pipeline_context
from flagtree.flagmega.ir.ops.nn.sparse_experts_gate_up import SparseExpertsGateUp
from flagtree.flagmega.ir.ops.ftt.sparse_experts import DispatchedExpertsGateUp


def sparse_experts_gate_up_call(raw):
    fused = raw["semantic_op"] == DispatchedExpertsGateUp.op_name
    definition = DispatchedExpertsGateUp if fused else SparseExpertsGateUp
    context, operands, result = stage_context(raw, definition, "gate_weight")
    name = "q" if fused else "dispatched"
    call = {
        **context,
        **pipeline_context(raw, context, operands, ("gate", "up")),
        "input_pointer":
        context["pointers"][name],
        "q_offset":
        last_axis_offset(operands[name]["abi"], ("_fm_token", ) if fused else ("_fm_token", "_fm_route"), "_fm_k"),
        "gate_offset":
        emit_local_scalar_offset(operands["gate_weight"]["abi"], ("_fm_expert", "_fm_n[:, None]", "_fm_k[None, :]")),
        "up_offset":
        emit_local_scalar_offset(operands["up_weight"]["abi"], ("_fm_expert", "_fm_n[:, None]", "_fm_k[None, :]")),
        "result_offset":
        last_axis_offset(result["abi"], ("_fm_token", "_fm_route"), "_fm_n"),
    }
    if raw.get("variant") == "cooperative_wgmma":
        from flagtree.flagmega.codegen.triton.sparse_experts.cooperative_gate_up import cooperative_gate_up_context
        return cooperative_gate_up_context(raw, call, operands, result)
    if raw.get("variant") == "complete_k_wgmma":
        from flagtree.flagmega.codegen.triton.sparse_experts.complete_k_gate_up import complete_k_gate_up_context
        return complete_k_gate_up_context(raw, call, operands, result)
    return call
