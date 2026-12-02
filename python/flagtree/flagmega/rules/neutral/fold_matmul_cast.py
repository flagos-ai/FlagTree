# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Select an FP32 MatMul result at a private widening boundary.

This is a relaxed numerical rewrite for inferred output precision: F16/BF16
rounding is removed, not hidden inside an epilogue. An explicit output dtype
is a requested numerical boundary and must survive a later widening cast.
Run before vectorization/distribution so the new output dtype participates in
layout and collective planning.
"""

from dataclasses import replace

from flagtree.flagmega.ir import DType, TensorType
from flagtree.flagmega.ir.ops.math.matmul import MatMul
from flagtree.flagmega.pattern_match import F
from flagtree.flagmega.rules import RewriteResult, RewriteRule


def fold_matmul_cast_rule():
    producer = F.math.is_matmul(call_name="matmul").with_user_count(1)
    pattern = F.tensors.is_cast(producer, dtype="float32", call_name="root")

    def rewrite(match, module):
        root, matmul = match["root"], match["matmul"]
        if (module.metadata.get("floating_point_contract") == "strict"
                or root.attrs.get("rounding_contract") == "preserve" or not isinstance(matmul.type, TensorType)
                or matmul.type.dtype not in {DType.FLOAT16, DType.BFLOAT16}
                or matmul.attrs.get("output_data_type") is not None or any(matmul.id in function.outputs
                                                                           for function in module.functions)):
            return root
        prepared = MatMul.prepare(tuple(module.node_map[value] for value in matmul.inputs),
                                  {**matmul.attrs, "output_data_type": DType.FLOAT32})
        if prepared.result_type != root.type:
            return root
        return RewriteResult(
            replace(
                matmul, id=root.id, type=prepared.result_type, attrs=prepared.attrs, metadata={
                    **matmul.metadata, **root.metadata, "formed_by": "FoldMatMulCast",
                    # Keep the producer identity for later vector and
                    # packing selection after the private cast node
                    # becomes the public MatMul result.
                    "vectorization_root": matmul.id
                }))

    return RewriteRule("FoldMatMulCast", pattern, rewrite)


__all__ = ["fold_matmul_cast_rule"]
