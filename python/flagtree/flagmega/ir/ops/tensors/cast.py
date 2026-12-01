# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Tensor element type conversion."""

from typing import Mapping, Sequence

from flagtree.flagmega.errors import IRSchemaError
from flagtree.flagmega.ir.distributed_inference import tensor_of
from flagtree.flagmega.ir.model import DistributedType, IRType, Node, tensor_type
from flagtree.flagmega.ir.ops.core import OpCost, OpDefinition, attribute_parameter, input_parameter, op_definition, tensor_nbytes
from flagtree.flagmega.ir.type_pattern import is_tensor
from flagtree.flagmega.ir.types import data_type, data_type_from_data, data_type_to_data


@op_definition("tensors.cast", namespace="tensors", functional_name="cast", display_name="Tensors.Cast")
class Cast(OpDefinition):
    const_evaluable = True
    value = input_parameter(is_tensor())
    dtype = attribute_parameter()
    rounding_contract = attribute_parameter(default="relaxed")

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        dtype = attrs["dtype"]
        if isinstance(dtype, dict):
            dtype = data_type_from_data(dtype)
        return {"dtype": data_type_to_data(data_type(dtype)), **rounding_attrs(attrs)}

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        value = cls.value.type_of(inputs)
        tensor = tensor_of(value)
        dtype = data_type_from_data(attrs["dtype"])
        if tuple(getattr(tensor.dtype, "lanes", ())) != tuple(getattr(dtype, "lanes", ())):
            raise IRSchemaError("Cast must preserve vector lanes; use an explicit vectorized_cast for repacking.")
        output = tensor_type(dtype, tensor.shape, layout=tensor.layout)
        if not isinstance(value, DistributedType):
            return output
        return DistributedType(
            output,
            value.axis_policies,
            value.placement,
            partial=value.partial,
            exclusive=value.exclusive,
        )

    @classmethod
    def evaluate(cls, node, arguments, context):
        return cls.value.read(arguments).to(dtype=context.torch_dtype(tensor_of(node.type).dtype))

    @classmethod
    def python_attrs(cls, node: Node):
        # Public Python constructor accepts DataType, while stored attrs use its
        # deterministic serialization form.
        return {"dtype": data_type_from_data(node.attrs["dtype"]), **rounding_attrs(node.attrs)}

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        return OpCost(flops=0, bytes_read=None, bytes_written=tensor_nbytes(node.type), notes=("cast", ))


def rounding_attrs(attrs):
    """Explicit stores survive relaxed round-trip elimination and repacking.

    Omit the historical default from serialization to preserve old IR hashes.
    ``preserve`` constrains arithmetic rewrites, without requiring a separate
    kernel or memory store for the conversion.
    """
    contract = attrs.get("rounding_contract", "relaxed")
    if contract not in {"relaxed", "preserve"}:
        raise IRSchemaError("Cast rounding_contract must be 'relaxed' or 'preserve'.")
    return {"rounding_contract": contract} if contract == "preserve" else {}


__all__ = ["Cast"]
