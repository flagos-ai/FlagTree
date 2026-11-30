# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Explicit local expert stages with preserved per-route numerical boundaries."""

from flagtree.flagmega.errors import CodegenError
from itertools import product

from flagtree.flagmega.ir import DistributedType, VectorType, local_tensor_type, local_shard_descriptor, logical_type
from flagtree.flagmega.ir.ops.core import get_definition
from flagtree.flagmega.codegen.triton.sparse_experts.mma import supports_block_fp8_wgmma
from flagtree.flagmega.codegen.triton.sparse_experts.cooperative_geometry import cooperative_gate_geometry

from .core import TritonCandidateProposal
from .dense_matmul import _supports_reduction_order


class SparseExpertsCandidateProvider:
    op_names = frozenset({
        "nn.sparse_experts_gate_up", "nn.sparse_experts_down", "nn.partitioned_sparse_experts_down",
        "ftt.dispatched_experts_gate_up", "ftt.sparse_experts_down_combine", "nn.sparse_experts_dispatch",
        "nn.sparse_experts_weighted_sum"
    })

    def propose(self, node, context):
        family = {
            "ftt.dispatched_experts_gate_up": "sparse_experts_gate_up", "ftt.sparse_experts_down_combine":
            "sparse_experts_down"
        }.get(node.op, node.op.removeprefix("nn."))
        candidates = tuple(
            context.configure_implementation(implementation)
            for implementation in context.implementations(family, indexing="local", rounding="explicit")
            if _supports_local_n(implementation, node.type) and _supports_reduction_order(implementation, node.attrs)
            and _supports_bf16(implementation, node, context) and _supports_weight_tiles(implementation, node, context)
            and (not implementation.contract.get("requires_chip_scale_blocks", False)
                 or node.op == "nn.sparse_experts_gate_up" and cooperative_gate_geometry(
                     {
                         parameter.name: context.module.node_map[node.inputs[index]].type
                         for index, parameter in enumerate(get_definition(node.op).input_parameters)
                     }, node.type) is not None) and (
                         not implementation.contract.get("requires_block_fp8_wgmma", False) or supports_block_fp8_wgmma(
                             node.op, {
                                 parameter.name: context.module.node_map[node.inputs[index]].type
                                 for index, parameter in enumerate(get_definition(node.op).input_parameters)
                             }, node.attrs)))
        if not candidates:
            return None
        return TritonCandidateProposal(
            candidates, context.choose_default(family, candidates, portable_fallback=f"tir.{family}.simt"))


def _supports_bf16(implementation, node, context):
    if not implementation.contract.get("requires_bf16", False):
        return True
    from flagtree.flagmega.ir.ops.nn._sparse_experts import element_type
    from flagtree.flagmega.ir import DType
    definition = get_definition(node.op)
    parameters = tuple(p for p in definition.input_parameters
                       if p.name in {"q", "dispatched", "activations", "gate_weight", "up_weight", "down_weight"})
    return all(
        element_type(logical_type(context.module.node_map[p.read(node.inputs)].type).dtype) == DType.BFLOAT16
        for p in parameters)


def _supports_local_n(implementation, result_type):
    minimum = implementation.contract.get("min_local_n", 0)
    if type(minimum) is not int or minimum < 0:
        raise CodegenError("Expert min_local_n must be a non-negative integer.")
    if minimum == 0:
        return True
    tensor = local_tensor_type(result_type) if isinstance(result_type, DistributedType) else result_type
    extent = tensor.shape[-1].maximum
    lanes = tensor.dtype.lane_count if isinstance(tensor.dtype, VectorType) else 1
    return extent is not None and extent * lanes >= minimum


def _supports_weight_tiles(implementation, node, context):
    if not implementation.contract.get("requires_affine_weight_tiles", False):
        return True
    alignment = implementation.contract["weight_alignment_bytes"]
    definition = get_definition(node.op)
    for index, parameter in enumerate(definition.input_parameters):
        if parameter.name not in {"gate_weight", "up_weight", "down_weight"}:
            continue
        value = context.module.node_map[node.inputs[index]].type
        weight = logical_type(value)
        if (weight.dtype.value != implementation.contract["required_weight_dtype"]
                or any(not extent.is_fixed for extent in weight.shape) or weight.layout.strides or weight.layout.order):
            return False
        shape = tuple(extent.fixed_value for extent in weight.shape)
        if (max(shape) > implementation.contract["max_weight_axis_extent"]
                or shape[-1] * weight.dtype.itemsize % alignment):
            return False
        if isinstance(value, DistributedType):
            for owner in product(*(range(extent) for extent in value.placement.hierarchy)):
                descriptor = local_shard_descriptor(value, owner)
                if any(axis.affine_stride is None
                       for axis in descriptor.axes) or descriptor.axes[-1].affine_stride != 1:
                    return False
                # Expert and row strides are already aligned by the dense K extent.
                if descriptor.axes[-1].map_local_to_global(0).fixed_value * weight.dtype.itemsize % alignment:
                    return False
    return True
