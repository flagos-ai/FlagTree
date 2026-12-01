# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""PyFTT/Triton backend composition over a replaceable target machine."""

from __future__ import annotations

from dataclasses import replace

from flagtree.flagmega.codegen.triton.lowering import TritonTirLoweringPolicy
from flagtree.flagmega.codegen.triton.selection import TritonTirSelectionPolicy
from flagtree.flagmega.codegen.triton.microkernels import (
    TritonMicroKernelSelectionPolicy,
    default_triton_microkernel_registry,
)
from flagtree.flagmega.passes.auto_distributed.policy import FttDistributionPolicy
from flagtree.flagmega.passes.auto_distributed.realization import (
    PyFttDistributedReshardRealizationPolicy, )
from flagtree.flagmega.passes.tir.bufferize import FttBufferizationPolicy
from flagtree.flagmega.rules.ftt.packing import FttPackingPolicy
from flagtree.flagmega.rules.ftt.vectorize.policy import FttVectorizationPolicy
from flagtree.flagmega.targets.machine import FttTargetMachine
from flagtree.flagmega.targets.ftt import FttTarget
from flagtree.flagmega.targets.ftt_options import FttTargetOptions, PyFttTargetOptions
from flagtree.flagmega.targets.pyftt_split import PyFttDistributedSplitCandidateProvider
from flagtree.flagmega.rules.ftt.decompose_paged_attention import (
    PagedAttentionWork,
    paged_attention_split_plan,
    paged_attention_work,
)


class PyFttTarget(FttTarget):

    def pre_post_ops_rules(self):
        from flagtree.flagmega.codegen.triton.fusion import fusion_rules
        return fusion_rules()

    """FTT graph stages plus Triton codegen, parameterized by a machine.

    This target registers semantic rules. The injected machine contributes
    physical implementation and legality services.
    """

    backend_name = "pyftt"

    def __init__(
        self,
        machine: FttTargetMachine,
        *,
        target_name: str | None = None,
        policy_version: str | None = None,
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
        self.machine = machine
        self.machine_name = machine.name
        self.machine_policy_version = machine.policy_version
        self.name = target_name or f"{self.backend_name}:{machine.name}"
        self.policy_version = policy_version or (f"{self.backend_name}/v1+{machine.policy_version}")
        self.codegen_platform = machine.codegen_platform
        self.codegen_architecture = machine.codegen_architecture
        options = PyFttTargetOptions.from_ftt_options(options or machine.default_ftt_options())
        packing_policy = packing_policy or FttPackingPolicy(
            vector_bytes=options.packing_vector_bytes,
            k_pack=options.packing_k_pack,
        )
        # Resolve the implementation model through the machine so backend
        # invariants (e.g. the RDNA cooperative compute_num_warps cap) apply --
        # but hand the machine any caller-supplied model so explicit injection is
        # preserved (the machine applies its constraints to it) rather than
        # silently replaced by the machine default.
        implementation_model = machine.triton_implementation_model(triton_implementation_model)
        split_candidate_provider = PyFttDistributedSplitCandidateProvider(options.block_cyclic_block_bytes)
        split_provider_factory = getattr(machine, "distributed_split_candidate_provider", None)
        if split_provider_factory is not None:
            split_candidate_provider = split_provider_factory(options, split_candidate_provider)
        bufferization_options = machine.bufferization_options()
        chip_sharded_rdata = any(extent > 1 and level in {"c", "d"}
                                 for placement in options.placements
                                 for extent, level in zip(placement.hierarchy, placement.hierarchy_levels, strict=True))
        bufferization_options = replace(
            bufferization_options,
            rdata_chip_sharding=chip_sharded_rdata,
        )
        super().__init__(
            machine.capability,
            options,
            launch_planner=machine.plan_launch,
            package_planner=lambda module, kernels, _capability, active_options:
            (machine.plan_codegen_package(module, kernels, active_options)),
            vectorization_policy=(vectorization_policy or FttVectorizationPolicy(
                lane_bytes=options.vector_lane_bytes,
                max_axes=options.vector_max_axes,
            )),
            distribution_policy=(distribution_policy or FttDistributionPolicy(
                options.placements,
                split_candidate_provider,
                PyFttDistributedReshardRealizationPolicy(),
            )),
            reshard_cost_model=machine.distributed_reshard_cost_model(),
            operation_cost_model=machine.distributed_operation_cost_model(),
            selection_policy=selection_policy or machine.selection_policy(options),
            bufferization_policy=(bufferization_policy or FttBufferizationPolicy(
                bufferization_options, synchronization_protocol_provider=getattr(
                    machine, "memory_synchronization_protocol", lambda module: None))),
            packing_policy=packing_policy,
            tir_selection_policy=(tir_selection_policy or TritonTirSelectionPolicy(machine.annotate_workspaces)),
            tir_lowering_policy=tir_lowering_policy or TritonTirLoweringPolicy(),
            microkernel_selection_policy=(microkernel_selection_policy
                                          or TritonMicroKernelSelectionPolicy(default_triton_microkernel_registry())),
            triton_implementation_model=implementation_model,
        )

    def verify(self, module) -> None:
        self.machine.verify(
            module,
            target_name=self.name,
            target_backend=self.backend_name,
            policy_version=self.policy_version,
            target_options=self.options,
            implementation_model=self.triton_implementation_model,
        )

    def register_post_auto_packing_passes(self, registry) -> None:
        super().register_post_auto_packing_passes(registry)
        registry.add("DecomposePagedAttention", "decompose-paged-attention")


__all__ = [
    "PagedAttentionWork",
    "PyFttTarget",
    "paged_attention_split_plan",
    "paged_attention_work",
]
