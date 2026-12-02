# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Target-independent FTT representation operations."""

from flagtree.flagmega.ir.ops.ftt.add_norm_stats import (
    AddNormStats,
    can_materialize_sum_partial,
)
from flagtree.flagmega.ir.ops.ftt.gather_reduce_norm_apply import (
    GatherReduceNormApply, )
from flagtree.flagmega.ir.ops.ftt.gather_reduce_qkv_rope_with_cache import GatherReduceQKVRoPEWithCache
from flagtree.flagmega.ir.ops.ftt.gather_reduce_add_norm_apply import (
    GatherReduceAddNormApply, )
from flagtree.flagmega.ir.ops.ftt.matmul_norm_stats import MatMulNormStats
from flagtree.flagmega.ir.ops.ftt.packed_matmul import PackedMatMul
from flagtree.flagmega.ir.ops.ftt.packed_qkv_parallel_linear import PackedQKVParallelLinear
from flagtree.flagmega.ir.ops.ftt.packed_qkv_parallel_linear_combine import (
    PackedQKVParallelLinearCombine,
    can_materialize_packed_qkv,
)
from flagtree.flagmega.ir.ops.ftt.paged_attention_combine import PagedAttentionCombine
from flagtree.flagmega.ir.ops.ftt.paged_attention_gated_combine import PagedAttentionGatedCombine
from flagtree.flagmega.ir.ops.ftt.paged_attention_partial import PagedAttentionPartial
from flagtree.flagmega.ir.ops.ftt.vectorized_cast import VectorizedCast
from flagtree.flagmega.ir.ops.ftt.vectorized_add_norm_stats import VectorizedAddNormStats
from flagtree.flagmega.ir.ops.ftt.vectorized_rope import VectorizedRoPE
from flagtree.flagmega.ir.ops.ftt.rms_packed_dense_matmul_glu import RmsPackedDenseMatMulGlu
from flagtree.flagmega.ir.ops.ftt.partial_rms_packed_dense_matmul_glu import PartialRmsPackedDenseMatMulGlu
from flagtree.flagmega.ir.ops.ftt.sparse_experts import DispatchedExpertsGateUp, SparseExpertsDownCombine
from flagtree.flagmega.ir.ops.ftt.split_k_dense_glu import SplitKDenseGluProjection, SplitKDenseGluEpilogue

__all__ = [
    "SplitKDenseGluProjection",
    "SplitKDenseGluEpilogue",
    "RmsPackedDenseMatMulGlu",
    "PartialRmsPackedDenseMatMulGlu",
    "DispatchedExpertsGateUp",
    "SparseExpertsDownCombine",
    "GatherReduceAddNormApply",
    "GatherReduceNormApply",
    "GatherReduceQKVRoPEWithCache",
    "AddNormStats",
    "MatMulNormStats",
    "PackedMatMul",
    "PackedQKVParallelLinear",
    "PackedQKVParallelLinearCombine",
    "PagedAttentionCombine",
    "PagedAttentionGatedCombine",
    "PagedAttentionPartial",
    "VectorizedCast",
    "VectorizedAddNormStats",
    "VectorizedRoPE",
    "can_materialize_sum_partial",
    "can_materialize_packed_qkv",
]
