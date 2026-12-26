"""
GCU400 MLIR passes with typed Python API.

This module provides type-safe wrapper functions for GCU400 passes,
avoiding string-based pass names and enabling compile-time checks.
"""

__all__ = [
    'add_gcu64_type_verifier',
    'add_gcu_convert_triton_to_tritongpu',
    'add_tle_to_triton_gcu',
    'add_triton_gpu_to_triton_gcu',
    'add_gcu_tle_assign_memory_space',
    'add_convert_tensor_pointer',
    'add_convert_triton_load_store_to_gcu_dma',
    'add_tritongcu_accelerate_matmul',
    'add_gcu_warp_specialization',
    'add_triton_gcu_allocate_warp_groups',
    'add_triton_wgdot_to_gcu',
    'add_triton_gcu_remove_layout_conversions',
    'add_triton_gcu_remove_layout_conversions38',
    'add_tritongpu_remove_layout_conversions',
    'add_triton_gcu_data_layout_optimize',
    'add_gcu_combine_ops',
    'add_triton_gcu_optimize_dot_operands',
    'add_gcu_triton_fusion',
    'add_gcu_normalize_local_store',
    'add_flatten_triton_func',
    'add_annotate_dot_acc_reuse',
    'add_triton_gcu_local_mem_optimize',
    'add_triton_gcu_insert_producer_fences',
    'add_convert_triton_to_gcu',
    'add_annotate_gcu_matmul_sched',
]


def add_gcu64_type_verifier(pipeline):
    """Add GCU64 type verifier pass."""
    pipeline.add_pass('gcu64-type-verifier')


def add_gcu_convert_triton_to_tritongpu(pipeline, num_warps: int, threads_per_warp: int, num_ctas: int, target: str):
    """Convert Triton IR to TritonGPU IR with GCU-aware layout.

    Args:
        pipeline: MLIR pass pipeline
        num_warps: Number of warps
        threads_per_warp: Number of threads per warp
        num_ctas: Number of CTAs in a CGA
        target: Target triple, e.g. gcu:gcu400
    """
    options = f'num-warps={num_warps} threads-per-warp={threads_per_warp} num-ctas={num_ctas} target={target}'
    pipeline.add_pass('gcu-convert-triton-to-tritongpu', options)


def add_tle_to_triton_gcu(pipeline, cluster_dims=(1, 1, 1)):
    """Convert TLE dialect to TritonGCU dialect."""
    options = (f'cluster-dim-x={cluster_dims[0]} '
               f'cluster-dim-y={cluster_dims[1]} '
               f'cluster-dim-z={cluster_dims[2]}')
    pipeline.add_pass('tle-to-triton-gcu', options)


def add_triton_gpu_to_triton_gcu(pipeline):
    """Convert TritonGPU dialect to TritonGCU dialect."""
    pipeline.add_pass('triton-gpu-to-triton-gcu')


def add_convert_tensor_pointer(pipeline):
    """Convert tensor pointer operations."""
    pipeline.add_pass('convert-tensor-pointer')


def add_convert_triton_load_store_to_gcu_dma(pipeline, support_stride0: bool = False, redundant_sip: bool = False):
    """Convert Triton load/store operations to GCU DMA operations.

    Args:
        pipeline: MLIR pass pipeline
        support_stride0: Enable stride-0 broadcast support
        redundant_sip: Enable redundant SIP optimization
    """
    parts = []
    if support_stride0:
        parts.append('support_stride0=true')
    if redundant_sip:
        parts.append('skip_dma=true')
    options = ' '.join(parts)
    pipeline.add_pass('convert-triton-load-store-to-gcu-dma', options)


def add_gcu_tle_lower_async_load(pipeline):
    """Lower GCU TLE async load operations."""
    pipeline.add_pass('gcu-tle-lower-async-load')


def add_gcu_tle_assign_memory_space(pipeline):
    """Materialize tle.gpu.memory_space hints into GCU IR.

    Must be added once, after 'gcu-triton-fusion' and before
    'triton-gcu-local-mem-optimize'.
    """
    pipeline.add_pass('gcu-tle-assign-memory-space')


def add_tle_lower_pipe_to_gcuws(pipeline):
    """Lower TLE pipe ops to GCUWS ops."""
    pipeline.add_pass('tle-lower-pipe-to-gcuws')


def add_tle_convert_arg_to_memdesc(pipeline):
    """Convert TLE arguments to memory descriptors."""
    pipeline.add_pass('tle-convert-arg-to-memdesc')


def add_tle_remove_redundant_copy(pipeline):
    """Remove redundant copy operations in TLE."""
    pipeline.add_pass('tle-remove-redundant-copy')


def add_tle_dslregion_inline(pipeline):
    """Inline TLE DSL region operations."""
    pipeline.add_pass('tle-dslregion-inline')


def add_tritongcu_accelerate_matmul(pipeline):
    """Accelerate matrix multiplication operations for GCU."""
    pipeline.add_pass('tritongcu-accelerate-matmul')


def add_gcu_warp_specialization(pipeline, num_stages: int, dump_enabled: bool, ws_inner_barrier_enabled: bool):
    """Warp specialization for GCU.

    Args:
        pipeline: MLIR pass pipeline
        num_stages: Number of stages
        dump_enabled: Dump intermediate steps
        ws_inner_barrier_enabled: Insert inner barrier
    """
    options = f'num-stages={num_stages} dump-intermediate-steps={dump_enabled} inner-barrier={ws_inner_barrier_enabled}'
    pipeline.add_pass('gcu-warp-specialization', options)


def add_triton_gcu_allocate_warp_groups(pipeline):
    """Allocate warp groups for GCU."""
    pipeline.add_pass('triton-gcu-allocate-warp-groups')


def add_triton_wgdot_to_gcu(pipeline):
    """Convert workgroup dot operations to GCU operations."""
    pipeline.add_pass('triton-wgdot-to-gcu')


def add_triton_gcu_remove_layout_conversions(pipeline):
    """Remove unnecessary layout conversions in TritonGPU (GCU)."""
    pipeline.add_pass('triton-gcu-remove-layout-conversions')


def add_triton_gcu_remove_layout_conversions38(pipeline):
    """Remove unnecessary layout conversions (GCU, Triton 3.8 implementation)."""
    pipeline.add_pass('triton-gcu-remove-layout-conversions-38')


def add_tritongpu_remove_layout_conversions(pipeline):
    """使用 Triton 原生 remove-layout-conversions pass。"""
    pipeline.add_pass('tritongpu-remove-layout-conversions')


def add_triton_gcu_data_layout_optimize(pipeline):
    """Optimize data layouts for GCU."""
    pipeline.add_pass('triton-gcu-data-layout-optimize')


def add_gcu_combine_ops(pipeline):
    """Combine adjacent GCU operations."""
    pipeline.add_pass('gcu-combine-ops')


def add_triton_gcu_optimize_dot_operands(pipeline):
    """Fuse transpose on dot's right-hand operand into dot encoding."""
    pipeline.add_pass('triton-gcu-optimize-dot-operands')


def add_gcu_triton_fusion(pipeline, arch: str):
    """Fuse Triton operations for GCU.

    Args:
        pipeline: MLIR pass pipeline
        arch: Target architecture (e.g., "gcu400", "gcu410")
    """
    options = f'arch={arch}'
    pipeline.add_pass('gcu-triton-fusion', options)


def add_gcu_normalize_local_store(pipeline):
    """Move a TLE tile producer next to the L1 smem-tile store publishing it."""
    pipeline.add_pass('gcu-normalize-local-store')


def add_flatten_triton_func(pipeline):
    """Flatten Triton function operations."""
    pipeline.add_pass('flatten-triton-func')


def add_annotate_dot_acc_reuse(pipeline):
    """Annotate dot accumulator reuse opportunities."""
    pipeline.add_pass('annotate-dot-acc-reuse')


def add_annotate_dot_fusion(pipeline):
    """Annotate dot+fusion to pass OACC directly."""
    pipeline.add_pass('annotate-dot-fusion')


def add_annotate_dot_alloca_reuse(pipeline):
    """Analyse dot dependencies and annotate dot ops to reuse alloca buffers."""
    pipeline.add_pass('annotate-dot-alloca-reuse')


def add_triton_gcu_local_mem_optimize(pipeline):
    """Optimize local memory usage for GCU."""
    pipeline.add_pass('triton-gcu-local-mem-optimize')


def add_triton_gcu_insert_producer_fences(pipeline):
    """Insert memory fences before producer commits for non-DTE transport."""
    pipeline.add_pass('triton-gcu-insert-producer-fences')


def add_convert_triton_to_gcu(pipeline, single_kernel_slot: bool = False):
    """Convert Triton operations to GCU operations.

    Args:
        pipeline: MLIR pass pipeline
        single_kernel_slot: Force the full private/shared tag pool so that a
            kernel occupying a single hardware slot gets a deterministic tag
            allocation
    """
    options = 'single_kernel_slot=true' if single_kernel_slot else ''
    pipeline.add_pass('convert-triton-to-gcu', options)


def add_annotate_gcu_matmul_sched(pipeline):
    """Annotate gcu.matmul with the HW MLI scheduler / L0.5 slot plan."""
    pipeline.add_pass('annotate-gcu-matmul-sched')
