# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT

from flagtree.flagmega import ir as fm
from flagtree.flagmega.passes.auto_distributed import (
    CanonicalStorageReshardRealizationPolicy,
    DistributedReshardRealization,
    DistributedReshardRealizationContext,
    DistributedReshardSourceKind,
    DistributedReshardUsageKind,
    FttDistributedReshardRealizationPolicy,
    PyFttDistributedReshardRealizationPolicy,
)


def test_pyftt_policy_distinguishes_alias_copy_and_unsupported():
    policy = PyFttDistributedReshardRealizationPolicy()
    tensor = fm.tensor_type("bfloat16", [1, 128])
    other = fm.tensor_type("bfloat16", [1, 64])
    placement = fm.Placement((8, ), "b", "b")
    split = fm.DistributedType(
        tensor,
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, ), 16)),
        placement,
    )
    broadcast = fm.DistributedType(
        tensor,
        (fm.SBP.broadcast(), fm.SBP.broadcast()),
        placement,
    )

    assert policy.uses_sharded_views_for_constants()
    assert policy.classify(
        DistributedReshardRealizationContext(
            tensor,
            split,
            DistributedReshardSourceKind.CONSTANT,
            DistributedReshardUsageKind.INTERNAL,
        )) == DistributedReshardRealization.SHARDED_VIEW
    assert policy.classify(
        DistributedReshardRealizationContext(
            broadcast,
            split,
            DistributedReshardSourceKind.CONSTANT,
            DistributedReshardUsageKind.FUNCTION_BOUNDARY,
        )) == DistributedReshardRealization.SHARDED_VIEW
    assert policy.classify(
        DistributedReshardRealizationContext(
            broadcast,
            split,
            DistributedReshardSourceKind.INTERNAL,
            DistributedReshardUsageKind.INTERNAL,
        )) == DistributedReshardRealization.SHARDED_VIEW
    assert policy.classify(
        DistributedReshardRealizationContext(
            split,
            broadcast,
            DistributedReshardSourceKind.INTERNAL,
            DistributedReshardUsageKind.INTERNAL,
        )) == DistributedReshardRealization.SHARDED_VIEW
    assert policy.classify(
        DistributedReshardRealizationContext(
            split,
            tensor,
            DistributedReshardSourceKind.INTERNAL,
            DistributedReshardUsageKind.PROGRAM_OUTPUT,
        )) == DistributedReshardRealization.BOXING
    assert policy.classify(
        DistributedReshardRealizationContext(
            other,
            split,
            DistributedReshardSourceKind.INTERNAL,
            DistributedReshardUsageKind.INTERNAL,
        )) == DistributedReshardRealization.UNSUPPORTED


def test_ftt_base_policy_only_aliases_constants_with_unified_storage():
    tensor = fm.tensor_type("bfloat16", [4, 128])
    placement = fm.Placement((8, ), "b", "b")
    split = fm.DistributedType(
        tensor,
        (fm.SBP.broadcast(), fm.SBP.split_contiguous((0, ), 16)),
        placement,
    )
    context = DistributedReshardRealizationContext(
        tensor,
        split,
        DistributedReshardSourceKind.CONSTANT,
        DistributedReshardUsageKind.INTERNAL,
    )

    assert (FttDistributedReshardRealizationPolicy().classify(context) == DistributedReshardRealization.BOXING)
    assert (FttDistributedReshardRealizationPolicy(
        unified_shared_storage=True).classify(context) == DistributedReshardRealization.SHARDED_VIEW)


def test_pyftt_complete_canonical_parameter_is_a_proven_local_read_view():
    tensor = fm.tensor_type('float32', (4096, ))
    for placement in (fm.Placement((1, 1), 'yx', 'bb'), fm.Placement((4, 16), 'yx', 'bb')):
        target = fm.DistributedType(tensor, (fm.SBP.split_contiguous((0, 1), 1), ), placement)
        context = DistributedReshardRealizationContext(tensor, target, DistributedReshardSourceKind.FUNCTION_PARAMETER,
                                                       DistributedReshardUsageKind.INTERNAL)
        assert PyFttDistributedReshardRealizationPolicy().classify(
            context) == DistributedReshardRealization.SHARDED_VIEW
        assert FttDistributedReshardRealizationPolicy().classify(context) == DistributedReshardRealization.BOXING


def test_pyftt_canonical_chip_view_can_reassign_physical_block_axes():
    tensor = fm.tensor_type("bfloat16", [128, 128])
    placement = fm.Placement((8, 16), "yx", "bb")
    source = fm.DistributedType(
        tensor,
        (fm.SBP.broadcast(), fm.SBP.split_block_cyclic((0, 1), 1)),
        placement,
    )
    target = fm.DistributedType(
        tensor,
        (
            fm.SBP.split_block_cyclic((0, ), 1),
            fm.SBP.split_block_cyclic((1, ), 1),
        ),
        placement,
    )

    result = PyFttDistributedReshardRealizationPolicy().classify(
        DistributedReshardRealizationContext(
            source,
            target,
            DistributedReshardSourceKind.INTERNAL,
            DistributedReshardUsageKind.INTERNAL,
        ))

    assert result == DistributedReshardRealization.SHARDED_VIEW


def test_pyftt_canonical_chip_view_preserves_non_block_axis_owner():
    tensor = fm.tensor_type("bfloat16", [128, 128])
    placement = fm.Placement((8, 16), "dc", "bd")
    source = fm.DistributedType(
        tensor,
        (fm.SBP.broadcast(), fm.SBP.split_block_cyclic((0, 1), 1)),
        placement,
    )
    target = fm.DistributedType(
        tensor,
        (
            fm.SBP.split_block_cyclic((1, ), 1),
            fm.SBP.split_block_cyclic((0, ), 1),
        ),
        placement,
    )

    result = PyFttDistributedReshardRealizationPolicy().classify(
        DistributedReshardRealizationContext(
            source,
            target,
            DistributedReshardSourceKind.INTERNAL,
            DistributedReshardUsageKind.INTERNAL,
        ))

    assert result == DistributedReshardRealization.BOXING


def test_pyftt_does_not_promote_function_parameter_to_canonical_chip_storage():
    tensor = fm.tensor_type("bfloat16", [128, 128])
    placement = fm.Placement((8, 16), "yx", "bb")
    source = fm.DistributedType(
        tensor,
        (fm.SBP.broadcast(), fm.SBP.split_block_cyclic((0, 1), 1)),
        placement,
    )
    target = fm.DistributedType(
        tensor,
        (
            fm.SBP.split_block_cyclic((0, ), 1),
            fm.SBP.split_block_cyclic((1, ), 1),
        ),
        placement,
    )

    result = PyFttDistributedReshardRealizationPolicy().classify(
        DistributedReshardRealizationContext(
            source,
            target,
            DistributedReshardSourceKind.FUNCTION_PARAMETER,
            DistributedReshardUsageKind.INTERNAL,
        ))

    assert result == DistributedReshardRealization.BOXING


def test_legacy_policy_name_remains_a_pyftt_compatibility_alias():
    assert isinstance(
        CanonicalStorageReshardRealizationPolicy(),
        PyFttDistributedReshardRealizationPolicy,
    )
