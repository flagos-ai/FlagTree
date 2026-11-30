# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""reference Gather packing: feature Pack belongs on the embedding table.

Rebuild at the producer so shared scalar consumers do not duplicate the
lookup. Restoring the old result type keeps function outputs and other users
valid; ordinary equalities remove Pack(Unpack(...)) at packed consumers.
"""

from flagtree.flagmega.ir import Fusion, VectorType
from flagtree.flagmega.ir.distributed_inference import tensor_of
from flagtree.flagmega.ir.op_fusion import split_ops
from flagtree.flagmega.ir.ops.tensors.cast import rounding_attrs
from flagtree.flagmega.rules import RewriteResult, RewriteRule
from flagtree.flagmega.rules.neutral._utility import make_node
from flagtree.flagmega.rules.ftt.vectorize.propagation.producer_demand import final_axis_pack_demand


def embedding_producer_rule():

    def rewrite(node, module):
        lanes = final_axis_pack_demand(module, {node.id})
        if lanes is None:
            return None
        post = node.attrs.get("post_ops", ())
        if node.attrs.get("pre_ops") or (post and (len(post) != 1 or post[0] is None)):
            return None
        body = post[0] if post else None
        if body is not None:
            # Packing commutes with a lane-preserving element conversion.
            before, after = tensor_of(body.input_type), tensor_of(body.output_type)
            if (len(body.nodes) != 2 or body.nodes[1].op not in {"tensors.cast", "ftt.vectorized_cast"}
                    or before.shape != after.shape or before.layout != after.layout
                    or getattr(before.dtype, "lanes", ()) != getattr(after.dtype, "lanes", ())):
                return None
        indices, weight = (module.node_map[name] for name in node.inputs)
        metadata = {"rewritten_by": "VectorizeEmbeddingPropagation"}
        attrs = split_ops(node.attrs)
        operands = (indices, weight)
        helpers = ()
        if attrs.get("weight_encoding") is not None:
            attrs["output_lanes"] = (*lanes, *attrs.get("output_lanes", ()))
        else:
            packed_weight = make_node("tensors.pack", f"{node.id}.packed_weight", (weight, ),
                                      {"axes": (1, ) * len(lanes), "lanes": lanes}, metadata)
            operands = (indices, packed_weight)
            helpers = (packed_weight, )
        packed = make_node(node.op, f"{node.id}.packed", operands, attrs, {**dict(node.metadata), **metadata})
        if body is not None:
            dtype = tensor_of(body.output_type).dtype
            element = dtype.elem_type if isinstance(dtype, VectorType) else dtype
            cast = make_node("tensors.cast", f"{node.id}.packed_cast", (packed, ), {
                "dtype": VectorType(element,
                                    tensor_of(packed.type).dtype.lanes), **rounding_attrs(body.nodes[1].attrs)
            }, {})
            attrs["post_ops"] = (Fusion.from_call(cast, packed), )
            packed = make_node(node.op, packed.id, operands, attrs, packed.metadata)
        rank = tensor_of(node.type).rank
        restored = make_node("tensors.unpack", node.id, (packed, ), {"axes": (rank - 1, ) * len(lanes)}, metadata)
        assert restored.type == node.type
        return RewriteResult(restored, (*helpers, packed))

    # Native rows stay compressed; only decoded activation features gain lanes.
    return RewriteRule(
        "VectorizeEmbeddingPropagation",
        lambda node, _: node.op == "nn.embedding",
        rewrite,
        root_ops=("nn.embedding", ),
        supports_fusion=True,
    )


__all__ = ["embedding_producer_rule"]
