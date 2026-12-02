# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""PyFTT facade for an NVIDIA Ada (sm_89, e.g. RTX 4090) machine.

Reuses every SM90 graph/codegen service with an Ada capability (no TMA/wgmma),
so the selection filter picks the portable packed_k_major_gemv kernels -- the
same portable path RDNA uses. Demonstrates that the FlagMega distribution recipe
is architecture-agnostic across Hopper / Ada / RDNA."""

from __future__ import annotations

from flagtree.flagmega.targets.pyftt import PyFttTarget
from flagtree.flagmega.targets.ftt_options import FttTargetOptions
from flagtree.flagmega.targets.nvidia import Sm89Capability
from flagtree.flagmega.targets.nvidia.machine import NvidiaSm89Machine


class NvidiaSm89Target(PyFttTarget):
    name = "nvidia-sm89"
    policy_version = "pyftt-nvidia-sm89/v31"
    codegen_platform = "nvidia"
    codegen_architecture = "sm89"

    def __init__(
        self,
        capability: Sm89Capability | None = None,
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
        machine = NvidiaSm89Machine(capability, implementation_model=triton_implementation_model)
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
