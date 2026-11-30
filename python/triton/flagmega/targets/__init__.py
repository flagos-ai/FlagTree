# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""FlagMega target registry."""

from triton.flagmega.targets.base import Target, get_target, register_target, target_names
from triton.flagmega.targets.nvidia_sm90 import NvidiaSm90Target, Sm90Capability
from triton.flagmega.targets.nvidia_sm120 import NvidiaSm120Target, NvidiaSm120Machine, Sm120Capability
from triton.flagmega.targets.ftt import FttTarget
from triton.flagmega.targets.ftt_options import FttTargetOptions, PyFttTargetOptions
from triton.flagmega.targets.pyftt import PyFttTarget
from triton.flagmega.targets.machine import FttTargetMachine
from triton.flagmega.targets.nvidia.machine import NvidiaSm90Machine
from triton.flagmega.targets.iluvatar_bi_v150 import (
    IluvatarBiV150Capability,
    IluvatarBiV150Machine,
    IluvatarBiV150Target,
)
from triton.flagmega.targets.nvidia_sm89 import NvidiaSm89Target
from triton.flagmega.targets.amd_gfx1100 import AmdGfx1100Target
from triton.flagmega.targets.amd_gfx1201 import AmdGfx1201Target

register_target(NvidiaSm90Target())
register_target(NvidiaSm120Target())
register_target(IluvatarBiV150Target())
register_target(NvidiaSm89Target())
register_target(AmdGfx1100Target())
register_target(AmdGfx1201Target())

__all__ = [
    "IluvatarBiV150Capability",
    "IluvatarBiV150Machine",
    "IluvatarBiV150Target",
    "FttTargetOptions",
    "PyFttTargetOptions",
    "FttTargetMachine",
    "FttTarget",
    "PyFttTarget",
    "NvidiaSm90Target",
    "NvidiaSm90Machine",
    "NvidiaSm120Target",
    "NvidiaSm120Machine",
    "Sm120Capability",
    "Sm90Capability",
    "Target",
    "get_target",
    "register_target",
    "target_names",
]
