# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT

import pytest

from flagtree.flagmega.codegen.triton.microkernels import (
    PackedQKVMicroKernelProvider,
    TIRMicroKernelProviderRegistry,
)
from flagtree.flagmega.errors import CodegenError


def test_registry_has_one_reviewed_owner_per_semantic_tir_op():
    registry = TIRMicroKernelProviderRegistry()
    registry.add(PackedQKVMicroKernelProvider())

    assert registry.op_names == frozenset({"ftt.packed_qkv_parallel_linear_fused_rhs"})
    assert isinstance(
        registry.provider_for("ftt.packed_qkv_parallel_linear_fused_rhs"),
        PackedQKVMicroKernelProvider,
    )

    with pytest.raises(CodegenError, match="duplicates semantic op ownership"):
        registry.add(PackedQKVMicroKernelProvider())
