# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Sparse SwiGLU experts with explicit dispatch, projections and combine."""

from math import isfinite

from flagtree.flagmega.errors import IRSchemaError
from flagtree.flagmega.ir.distributed_inference import tensor_of
from flagtree.flagmega.ir.model import Node
from flagtree.flagmega.ir.ops.core import (
    OpCost,
    OpCostFactors,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
)
from flagtree.flagmega.ir.ops.nn._sparse_experts import (
    EXPERT_SCALE,
    ROUTER_IDS,
    expert_weight_tensor,
    floating_tensor,
    normalize_numerics,
    normalize_projection_order,
    normalize_sparse_quantization,
    python_dtype_call,
)
from flagtree.flagmega.ir.ops.nn.sparse_experts_combine import SparseExpertsCombine
from flagtree.flagmega.ir.ops.nn.sparse_experts_dispatch import SparseExpertsDispatch
from flagtree.flagmega.ir.ops.nn.sparse_experts_down import SparseExpertsDown, evaluate_down
from flagtree.flagmega.ir.ops.nn.sparse_experts_gate_up import SparseExpertsGateUp, evaluate_gate_up


@op_definition("nn.sparse_experts", namespace="nn", functional_name="sparse_experts", display_name="NN.SparseExperts")
class SparseExperts(OpDefinition):
    supports_broadcast_lifting = False
    q = input_parameter(floating_tensor(2, packed=True))
    router_expert_ids = input_parameter(ROUTER_IDS)
    router_expert_weights = input_parameter(floating_tensor(2))
    gate_input_scale = input_parameter(EXPERT_SCALE)
    gate_weight = input_parameter(expert_weight_tensor())
    gate_proj_scale = input_parameter(EXPERT_SCALE)
    down_input_scale = input_parameter(EXPERT_SCALE)
    down_weight = input_parameter(expert_weight_tensor())
    down_proj_scale = input_parameter(EXPERT_SCALE)
    up_input_scale = input_parameter(EXPERT_SCALE)
    up_weight = input_parameter(expert_weight_tensor())
    up_proj_scale = input_parameter(EXPERT_SCALE)
    output_dtype = attribute_parameter(default=None)
    intermediate_dtype = attribute_parameter(default=None)
    round_projections = attribute_parameter(default=False)
    round_activation = attribute_parameter(default=False)
    round_down_projection = attribute_parameter(default=False)
    round_weighted_output = attribute_parameter(default=False)
    gate_clamp_max = attribute_parameter(default=None)
    up_clamp = attribute_parameter(default=None)
    weight_block_n = attribute_parameter(default=128)
    weight_block_k = attribute_parameter(default=128)
    activation_quantization = attribute_parameter(default="dynamic_fp8")
    reduction_order = attribute_parameter(default="relaxed")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = normalize_numerics(super().normalize_attrs(attributes), "round_projections", "round_activation",
                                   "round_down_projection", "round_weighted_output")
        for name in ("gate_clamp_max", "up_clamp"):
            value = attrs[name]
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not isfinite(value) or not value > 0):
                raise IRSchemaError(f"SparseExperts {name} must be a finite positive number or None.")
        attrs["intermediate_dtype"] = normalize_numerics({"output_dtype": attrs["intermediate_dtype"]})["output_dtype"]
        return normalize_projection_order(normalize_sparse_quantization(attrs))

    @classmethod
    def python_call(cls, node):
        return python_dtype_call(super().python_call(node), "output_dtype", "intermediate_dtype")

    @classmethod
    def stage_calls(cls, inputs, attrs, *, name="sparse_experts", metadata=None):
        """One source of truth for stage binding in inference and rewriting."""
        operands = {parameter.name: parameter.read(inputs) for parameter in cls.input_parameters}
        dispatch_inputs = (operands["q"], operands["router_expert_ids"])
        dispatch = SparseExpertsDispatch.prepare(dispatch_inputs, {})
        dispatch_node = Node(f"{name}.dispatch", SparseExpertsDispatch.op_name, tuple(n.id for n in dispatch_inputs),
                             dispatch.result_type, dispatch.effect, dispatch.attrs, metadata or {})
        operands["dispatched"] = dispatch_node
        gate_inputs = tuple(operands[parameter.name] for parameter in SparseExpertsGateUp.input_parameters)
        gate = SparseExpertsGateUp.prepare(
            gate_inputs, {
                "output_dtype": attrs["intermediate_dtype"],
                "round_projections": attrs["round_projections"],
                "round_activation": attrs["round_activation"],
                "gate_clamp_max": attrs["gate_clamp_max"],
                "up_clamp": attrs["up_clamp"],
                "weight_block_n": attrs["weight_block_n"],
                "weight_block_k": attrs["weight_block_k"],
                "activation_quantization": attrs.get("activation_quantization", "dynamic_fp8"),
                "reduction_order": attrs.get("reduction_order", "relaxed"),
            })
        gate_node = Node(f"{name}.gate_up", SparseExpertsGateUp.op_name, tuple(value.id for value in gate.inputs),
                         gate.result_type, gate.effect, gate.attrs, metadata or {})
        operands["activations"] = gate_node
        down_inputs = tuple(operands[parameter.name] for parameter in SparseExpertsDown.input_parameters)
        down = SparseExpertsDown.prepare(
            down_inputs, {
                "round_projection": attrs["round_down_projection"],
                "weight_block_n": attrs["weight_block_n"],
                "weight_block_k": attrs["weight_block_k"],
                "activation_quantization": attrs.get("activation_quantization", "dynamic_fp8"),
                "reduction_order": attrs.get("reduction_order", "relaxed"),
            })
        down_node = Node(f"{name}.down", SparseExpertsDown.op_name, tuple(value.id for value in down.inputs),
                         down.result_type, down.effect, down.attrs, metadata or {})
        combine_inputs = (down_node, operands["router_expert_weights"])
        combine = SparseExpertsCombine.prepare(
            combine_inputs, {
                "output_dtype":
                tensor_of(cls.q.type_of(inputs)).dtype if attrs["output_dtype"] is None else attrs["output_dtype"],
                "round_weighted_output":
                attrs["round_weighted_output"],
            })
        combine_node = Node(name, SparseExpertsCombine.op_name, tuple(n.id for n in combine_inputs),
                            combine.result_type, combine.effect, combine.attrs, metadata or {})
        return dispatch_node, gate_node, down_node, combine_node

    @classmethod
    def infer_type(cls, inputs, attrs):
        return cls.stage_calls(inputs, attrs)[-1].type

    @classmethod
    def evaluate(cls, node, arguments, context):
        values = {parameter.name: parameter.read(arguments) for parameter in cls.input_parameters}
        operands = tuple(Node(name, "builtin.var", (), context.types[name]) for name in node.inputs)
        dispatch, gate, down, combine = cls.stage_calls(operands, node.attrs, name=node.id)
        values["dispatched"] = values["q"].unsqueeze(1).expand(-1, values["router_expert_ids"].shape[1],
                                                               *values["q"].shape[1:])
        values["activations"] = evaluate_gate_up(values, dispatch.type, gate.type, gate.attrs, context)
        projected = evaluate_down(values, gate.type, down.type, down.attrs, context)
        from flagtree.flagmega.ir.ops.nn.sparse_experts_combine import evaluate_combine
        return evaluate_combine(projected, values["router_expert_weights"], down.type, combine.type, combine.attrs,
                                context)

    @classmethod
    def cost(cls, node):
        return OpCost(bytes_written=tensor_nbytes(tensor_of(node.type)),
                      notes=("sparse-experts", "dispatch-gate-up-down-combine"))

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        calls = cls.stage_calls(inputs, attrs)
        nodes = {value.id: value for value in (*inputs, *calls)}
        factors = tuple(
            definition.cost_factors(tuple(nodes[name]
                                          for name in call.inputs), call.attrs, call.type)
            for definition, call in zip((SparseExpertsDispatch, SparseExpertsGateUp, SparseExpertsDown,
                                         SparseExpertsCombine), calls))
        if any(value is None for value in factors):
            return None
        return OpCostFactors(
            **{name: sum(getattr(value, name)
                         for value in factors)
               for name in OpCostFactors.__dataclass_fields__})


__all__ = ["SparseExperts"]
