# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT

from flagtree.flagmega.ir.ops.nn.bind_norm_stats import BindNormStats
from flagtree.flagmega.ir.ops.nn.delta_rule_block_update import DeltaRuleBlockUpdate
from flagtree.flagmega.ir.ops.nn.delta_rule_chunk_transfer import DeltaRuleChunkTransfer, DeltaRuleChunkFixup, DeltaRuleChunkedBlockUpdate
from flagtree.flagmega.ir.ops.nn.delta_rule_coefficients import DeltaRuleCoefficients
from flagtree.flagmega.ir.ops.nn.delta_rule_gates import DeltaRuleGates
from flagtree.flagmega.ir.ops.nn.delta_rule_log_prefix import DeltaRuleLogPrefix
from flagtree.flagmega.ir.ops.nn.dense_matmul_glu import DenseMatMulGlu
from flagtree.flagmega.ir.ops.nn._dsa_indexer_state import DsaIndexerState, DsaIndexerStateConfig
from flagtree.flagmega.ir.ops.nn.dsa_indexer import DsaIndexer
from flagtree.flagmega.ir.ops.nn.dsa_paged_attention import DsaPagedAttention
from flagtree.flagmega.ir.ops.nn.embedding import Embedding
from flagtree.flagmega.ir.ops.nn.interleaved_projection import InterleavedProjection
from flagtree.flagmega.ir.ops.nn.gated_delta_net import GatedDeltaNet
from flagtree.flagmega.ir.ops.nn.gated_norm_apply import GatedNormApply
from flagtree.flagmega.ir.ops.nn.gdn_convolution import GatedDeltaNetConvolution
from flagtree.flagmega.ir.ops.nn.gdn_recurrent_core import GatedDeltaNetRecurrentCore
from flagtree.flagmega.ir.ops.nn.gdn_state_slice import GatedDeltaNetStateSlice
from flagtree.flagmega.ir.ops.nn.greedy_sample import GreedySample
from flagtree.flagmega.ir.ops.nn.kda import KdaConvolution, KdaRecurrentCore
from flagtree.flagmega.ir.ops.nn.kda_gated_recurrent_core import KdaGatedRecurrentCore
from flagtree.flagmega.ir.ops.nn.kda_gated_step import KdaGatedStep
from flagtree.flagmega.ir.ops.nn.kda_input_projection import KdaInputProjection
from flagtree.flagmega.ir.ops.nn.partitioned_linear import PartitionedLinear
from flagtree.flagmega.ir.ops.nn.partitioned_block_scaled_linear import PartitionedBlockScaledLinear
from flagtree.flagmega.ir.ops.nn.l2_normalization import L2Normalization
from flagtree.flagmega.ir.ops.nn.layer_norm import LayerNorm
from flagtree.flagmega.ir.ops.nn.matmul_glu import MatMulGlu
from flagtree.flagmega.ir.ops.nn.mhc_post import MhcPost
from flagtree.flagmega.ir.ops.nn.mhc_pre import MhcPre
from flagtree.flagmega.ir.ops.nn.mla_projection import MlaProjection
from flagtree.flagmega.ir.ops.nn.norm_apply import NormApply
from flagtree.flagmega.ir.ops.nn.norm_stats import NormStats
from flagtree.flagmega.ir.ops.nn.packed_dense_matmul_glu import PackedDenseMatMulGlu
from flagtree.flagmega.ir.ops.nn.packed_matmul_glu import PackedMatMulGlu
from flagtree.flagmega.ir.ops.nn.packed_qwen3_paged_attention import PackedQwen3PagedAttention
from flagtree.flagmega.ir.ops.nn.paged_attention import PagedAttention
from flagtree.flagmega.ir.ops.nn.partitioned_sparse_experts_down import PartitionedSparseExpertsDown
from flagtree.flagmega.ir.ops.nn.qkv_parallel_linear import QKVParallelLinear
from flagtree.flagmega.ir.ops.nn.qkv_rope_with_cache import QKVRoPEWithCache
from flagtree.flagmega.ir.ops.nn.qwen3_paged_attention import Qwen3PagedAttention
from flagtree.flagmega.ir.ops.nn.requantize_block_scaled_fp8 import RequantizeBlockScaledFP8
from flagtree.flagmega.ir.ops.nn.rms_norm import RMSNorm
from flagtree.flagmega.ir.ops.nn.rope import RoPE
from flagtree.flagmega.ir.ops.nn.rotary_embedding import RotaryEmbedding
from flagtree.flagmega.ir.ops.nn.rotary_cache_table import RotaryCacheTable
from flagtree.flagmega.ir.ops.nn.softmax import Softmax
from flagtree.flagmega.ir.ops.nn.sparse_experts import SparseExperts
from flagtree.flagmega.ir.ops.nn.sparse_experts_combine import SparseExpertsCombine, SparseExpertsWeightedSum
from flagtree.flagmega.ir.ops.nn.sparse_experts_dispatch import SparseExpertsDispatch
from flagtree.flagmega.ir.ops.nn.sparse_experts_down import SparseExpertsDown
from flagtree.flagmega.ir.ops.nn.sparse_experts_gate_up import SparseExpertsGateUp
from flagtree.flagmega.ir.ops.nn.staged_routing import StagedRouting
from flagtree.flagmega.ir.ops.nn.update_paged_attention_kv_cache import (
    UpdatePagedAttentionKVCache, )
from flagtree.flagmega.ir.ops.nn.update_paged_attention_kv_cache_pair import UpdatePagedAttentionKVCachePair
from flagtree.flagmega.ir.ops.nn.vectorized_rms_norm import VectorizedRMSNorm

__all__ = [
    "DeltaRuleGates",
    "L2Normalization",
    "DeltaRuleBlockUpdate",
    "DeltaRuleLogPrefix",
    "DeltaRuleCoefficients",
    "Softmax",
    "KdaConvolution",
    "KdaRecurrentCore",
    "KdaGatedRecurrentCore",
    "KdaGatedStep",
    "StagedRouting",
    "MhcPre",
    "MhcPost",
    "MlaProjection",
    "KdaInputProjection",
    "PartitionedLinear",
    "PartitionedBlockScaledLinear",
    "RequantizeBlockScaledFP8",
    "Embedding",
    "InterleavedProjection",
    "DenseMatMulGlu",
    "DsaIndexer",
    "DsaIndexerState",
    "DsaIndexerStateConfig",
    "DsaPagedAttention",
    "GatedDeltaNet",
    "GatedDeltaNetConvolution",
    "GatedDeltaNetRecurrentCore",
    "GatedDeltaNetStateSlice",
    "GreedySample",
    "SparseExperts",
    "SparseExpertsGateUp",
    "SparseExpertsDown",
    "PartitionedSparseExpertsDown",
    "SparseExpertsDispatch",
    "SparseExpertsCombine",
    "SparseExpertsWeightedSum",
    "MatMulGlu",
    "PackedMatMulGlu",
    "PackedDenseMatMulGlu",
    "PackedQwen3PagedAttention",
    "PagedAttention",
    "RoPE",
    "RotaryEmbedding",
    "UpdatePagedAttentionKVCache",
    "UpdatePagedAttentionKVCachePair",
    "BindNormStats",
    "LayerNorm",
    "GatedNormApply",
    "NormApply",
    "NormStats",
    "QKVParallelLinear",
    "QKVRoPEWithCache",
    "RMSNorm",
    "Qwen3PagedAttention",
    "VectorizedRMSNorm",
]
