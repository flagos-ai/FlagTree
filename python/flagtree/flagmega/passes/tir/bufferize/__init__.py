# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Physical bufferization analyses and transformations."""

from flagtree.flagmega.passes.tir.bufferize.sat_allocator import (
    SATAllocationResult,
    SATBufferAllocator,
)
from flagtree.flagmega.passes.tir.bufferize.planner import (
    BufferPlanner,
    BufferizationOptions,
    plan_buffers,
)
from flagtree.flagmega.passes.tir.bufferize.alias_analysis import (
    AliasAnalysis,
    AliasKind,
    PhysicalView,
)
from flagtree.flagmega.passes.tir.bufferize.synchronization import plan_memory_synchronization
from flagtree.flagmega.passes.tir.bufferize.policy import FttBufferizationPolicy
from flagtree.flagmega.passes.tir.bufferize.first_fit_allocator import FirstFitBufferAllocator
from flagtree.flagmega.passes.tir.bufferize.allocation import AllocationResult, BufferAllocator, BufferLifetime

__all__ = [
    "BufferLifetime",
    "BufferAllocator",
    "AllocationResult",
    "FirstFitBufferAllocator",
    "BufferPlanner",
    "BufferizationOptions",
    "AliasAnalysis",
    "AliasKind",
    "PhysicalView",
    "FttBufferizationPolicy",
    "SATAllocationResult",
    "SATBufferAllocator",
    "plan_buffers",
    "plan_memory_synchronization",
]
