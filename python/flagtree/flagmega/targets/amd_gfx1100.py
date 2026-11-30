# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""PyFTT target facade for an AMD RDNA3 (gfx1100 / W7900) machine."""

from __future__ import annotations

from flagtree.flagmega.targets.pyftt import PyFttTarget
from flagtree.flagmega.targets.ftt_options import FttTargetOptions
from flagtree.flagmega.targets.amd.machine import AmdGfx1100Machine


class AmdGfx1100Target(PyFttTarget):
    name = "amd-gfx1100"
    policy_version = "pyftt-amd-gfx1100/v0"
    codegen_platform = "amd"
    codegen_architecture = "gfx1100"

    def __init__(self, capability=None, *, options: FttTargetOptions | None = None, triton_implementation_model=None,
                 **policies) -> None:
        machine = AmdGfx1100Machine(capability, implementation_model=triton_implementation_model)
        active_options = options or machine.default_ftt_options()
        super().__init__(
            machine,
            target_name=self.name,
            policy_version=self.policy_version,
            options=active_options,
            triton_implementation_model=triton_implementation_model,
            **policies,
        )
