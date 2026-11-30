# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT

from flagtree.flagmega import ir as fm
from flagtree.flagmega.codegen.triton.candidates import (
    PagedAttentionSplitSemanticTIRCandidateProvider,
    default_triton_candidate_registry,
)


def test_split_attention_ops_have_target_neutral_semantic_tir_candidates():
    provider = PagedAttentionSplitSemanticTIRCandidateProvider()

    assert provider.op_names == frozenset({
        "ftt.paged_attention_partial",
        "ftt.paged_attention_combine",
        "ftt.paged_attention_gated_combine",
    })
    assert provider.propose(
        fm.Node(
            "partial",
            "ftt.paged_attention_partial",
            (),
            fm.TupleType((fm.tensor_type("float32", (1, 1, 1)), )),
        ),
        None,
    ).selection_kind == "semantic_tir"
    assert provider.propose(
        fm.Node(
            "combine",
            "ftt.paged_attention_combine",
            (),
            fm.tensor_type("bfloat16", (1, 1, 1)),
        ),
        None,
    ).selection_kind == "semantic_tir"


def test_default_semantic_tir_catalog_owns_split_attention_ops():
    registry = default_triton_candidate_registry()

    assert isinstance(
        registry.provider_for("ftt.paged_attention_partial"),
        PagedAttentionSplitSemanticTIRCandidateProvider,
    )
    assert isinstance(
        registry.provider_for("ftt.paged_attention_combine"),
        PagedAttentionSplitSemanticTIRCandidateProvider,
    )
