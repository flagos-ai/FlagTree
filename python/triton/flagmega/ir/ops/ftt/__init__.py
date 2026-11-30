# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Target-independent FTT representation operations."""

from triton.flagmega.ir.ops.ftt.add_norm_stats import (
    AddNormStats,
    can_materialize_sum_partial,
)
from triton.flagmega.ir.ops.ftt.gather_reduce_norm_apply import (
    GatherReduceNormApply, )
from triton.flagmega.ir.ops.ftt.gather_reduce_qkv_rope_with_cache import GatherReduceQKVRoPEWithCache
from triton.flagmega.ir.ops.ftt.gather_reduce_add_norm_apply import (
    GatherReduceAddNormApply, )
from triton.flagmega.ir.ops.ftt.matmul_norm_stats import MatMulNormStats
from triton.flagmega.ir.ops.ftt.packed_matmul import PackedMatMul
from triton.flagmega.ir.ops.ftt.packed_qkv_parallel_linear import PackedQKVParallelLinear
from triton.flagmega.ir.ops.ftt.packed_qkv_parallel_linear_combine import (
    PackedQKVParallelLinearCombine,
    can_materialize_packed_qkv,
)
from triton.flagmega.ir.ops.ftt.paged_attention_combine import PagedAttentionCombine
from triton.flagmega.ir.ops.ftt.paged_attention_gated_combine import PagedAttentionGatedCombine
from triton.flagmega.ir.ops.ftt.paged_attention_partial import PagedAttentionPartial
from triton.flagmega.ir.ops.ftt.vectorized_cast import VectorizedCast
from triton.flagmega.ir.ops.ftt.vectorized_add_norm_stats import VectorizedAddNormStats
from triton.flagmega.ir.ops.ftt.vectorized_rope import VectorizedRoPE
from triton.flagmega.ir.ops.ftt.rms_packed_dense_matmul_glu import RmsPackedDenseMatMulGlu
from triton.flagmega.ir.ops.ftt.partial_rms_packed_dense_matmul_glu import PartialRmsPackedDenseMatMulGlu
from triton.flagmega.ir.ops.ftt.sparse_experts import DispatchedExpertsGateUp, SparseExpertsDownCombine
from triton.flagmega.ir.ops.ftt.split_k_dense_glu import SplitKDenseGluProjection, SplitKDenseGluEpilogue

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
