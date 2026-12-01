# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""PyFTT target facade for an AMD RDNA4 (gfx1201 / R9700) machine."""

from __future__ import annotations

from flagtree.flagmega.targets.pyftt import PyFttTarget
from flagtree.flagmega.targets.ftt_options import FttTargetOptions
from flagtree.flagmega.targets.amd.machine import AmdGfx1201Machine


class AmdGfx1201Target(PyFttTarget):
    name = "amd-gfx1201"
    policy_version = "pyftt-amd-gfx1201/v0"
    codegen_platform = "amd"
    codegen_architecture = "gfx1201"

    def __init__(self, capability=None, *, options: FttTargetOptions | None = None, triton_implementation_model=None,
                 **policies) -> None:
        machine = AmdGfx1201Machine(capability, implementation_model=triton_implementation_model)
        active_options = options or machine.default_ftt_options()
        super().__init__(
            machine,
            target_name=self.name,
            policy_version=self.policy_version,
            options=active_options,
            triton_implementation_model=triton_implementation_model,
            **policies,
        )
