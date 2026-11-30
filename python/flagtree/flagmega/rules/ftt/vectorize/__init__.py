# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""FTT rules for automatic vectorization."""

from flagtree.flagmega.rules.ftt.vectorize.base import VectorizeCandidate, VectorizeRule, VectorizeRuleRegistry
from flagtree.flagmega.rules.ftt.vectorize.binary import VectorizeBinary
from flagtree.flagmega.rules.ftt.vectorize.matmul import VectorizeMatMul
from flagtree.flagmega.rules.ftt.vectorize.norm import VectorizeRMSNorm
from flagtree.flagmega.rules.ftt.vectorize.norm_apply import VectorizeNormApply
from flagtree.flagmega.rules.ftt.vectorize.norm_stats import VectorizeNormStats
from flagtree.flagmega.rules.ftt.vectorize.policy import FttVectorizationPolicy
from flagtree.flagmega.rules.ftt.vectorize.propagation import propagation_rules
from flagtree.flagmega.rules.ftt.vectorize.qkv_rope_with_cache import VectorizeQKVRoPEWithCache
from flagtree.flagmega.rules.ftt.vectorize.unary import VectorizeUnary

__all__ = [
    "FttVectorizationPolicy",
    "VectorizeBinary",
    "VectorizeCandidate",
    "VectorizeMatMul",
    "VectorizeNormApply",
    "VectorizeNormStats",
    "VectorizeQKVRoPEWithCache",
    "VectorizeRule",
    "VectorizeRMSNorm",
    "VectorizeRuleRegistry",
    "VectorizeUnary",
    "propagation_rules",
]
