# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Compatibility facade for PyFTT configured with an SM90 machine."""

from __future__ import annotations

from dataclasses import replace

from flagtree.flagmega.targets.pyftt import PyFttTarget
from flagtree.flagmega.targets.ftt_options import FttTargetOptions
from flagtree.flagmega.ir import Placement
from flagtree.flagmega.targets.nvidia import Sm90Capability
from flagtree.flagmega.targets.nvidia.machine import NvidiaSm90Machine


class NvidiaSm90Target(PyFttTarget):
    """Legacy target spelling; graph policies are owned by :class:`PyFttTarget`."""

    name = "nvidia-sm90"
    policy_version = "pyftt-nvidia-sm90/v31"
    codegen_platform = "nvidia"
    codegen_architecture = "sm90"

    def __init__(
        self,
        capability: Sm90Capability | None = None,
        *,
        options: FttTargetOptions | None = None,
        vectorization_policy=None,
        distribution_policy=None,
        selection_policy=None,
        bufferization_policy=None,
        packing_policy=None,
        tir_selection_policy=None,
        tir_lowering_policy=None,
        microkernel_selection_policy=None,
        triton_implementation_model=None,
    ) -> None:
        machine = NvidiaSm90Machine(
            capability,
            implementation_model=triton_implementation_model,
        )
        active_options = options or machine.default_ftt_options()
        super().__init__(
            machine,
            target_name=self.name,
            policy_version=self.policy_version,
            options=active_options,
            vectorization_policy=vectorization_policy,
            distribution_policy=distribution_policy,
            selection_policy=selection_policy,
            bufferization_policy=bufferization_policy,
            packing_policy=packing_policy,
            tir_selection_policy=tir_selection_policy,
            tir_lowering_policy=tir_lowering_policy,
            microkernel_selection_policy=microkernel_selection_policy,
            triton_implementation_model=triton_implementation_model,
        )

    def with_placement(self, placement: Placement) -> "NvidiaSm90Target":
        """Return the same SM90 policy with one explicit physical placement.

        Placement is a target configuration, so it is applied before
        distribution proposal and participates in candidate identities.  The
        target is rebuilt instead of mutating its distribution policy after
        the pipeline has started.
        """
        if not isinstance(placement, Placement):
            raise TypeError("placement must be a Placement")
        options = replace(self.options, placements=(placement, ))
        return type(self)(
            self.machine.capability,
            options=options,
            triton_implementation_model=self.triton_implementation_model,
        )
