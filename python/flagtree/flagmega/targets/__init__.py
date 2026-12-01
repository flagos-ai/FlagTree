# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""FlagMega target registry."""

from flagtree.flagmega.targets.base import Target, get_target, register_target, target_names
from flagtree.flagmega.targets.nvidia_sm90 import NvidiaSm90Target, Sm90Capability
from flagtree.flagmega.targets.nvidia_sm120 import NvidiaSm120Target, NvidiaSm120Machine, Sm120Capability
from flagtree.flagmega.targets.ftt import FttTarget
from flagtree.flagmega.targets.ftt_options import FttTargetOptions, PyFttTargetOptions
from flagtree.flagmega.targets.pyftt import PyFttTarget
from flagtree.flagmega.targets.machine import FttTargetMachine
from flagtree.flagmega.targets.nvidia.machine import NvidiaSm90Machine
from flagtree.flagmega.targets.iluvatar_bi_v150 import (
    IluvatarBiV150Capability,
    IluvatarBiV150Machine,
    IluvatarBiV150Target,
)
from flagtree.flagmega.targets.nvidia_sm89 import NvidiaSm89Target
from flagtree.flagmega.targets.amd_gfx1100 import AmdGfx1100Target
from flagtree.flagmega.targets.amd_gfx1201 import AmdGfx1201Target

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
