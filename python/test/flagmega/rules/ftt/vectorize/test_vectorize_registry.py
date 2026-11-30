# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT

import pytest

from flagtree.flagmega.rules.ftt.vectorize import VectorizeBinary, VectorizeRuleRegistry
from flagtree.flagmega.rules.ftt.vectorize.propagation import propagation_rules


def test_registry_preserves_target_registration_order_and_exposes_immutable_views():
    registry = VectorizeRuleRegistry()
    binary = VectorizeBinary()
    propagation = propagation_rules()[0]
    registry.add(binary)
    registry.add_propagation(propagation)
    assert registry.rules == (binary, )
    assert registry.propagation_rules == (propagation, )


def test_registry_rejects_duplicate_seed_and_propagation_names():
    registry = VectorizeRuleRegistry()
    registry.add(VectorizeBinary())
    with pytest.raises(ValueError, match="already registered"):
        registry.add(VectorizeBinary())

    first = propagation_rules()[0]
    registry.add_propagation(first)
    with pytest.raises(ValueError, match="already registered"):
        registry.add_propagation(first)
