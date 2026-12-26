/*
 * Copyright 2025-     FlagOS Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

// flagtree tle
#ifndef TRITON_TLE_PASSES
#define TRITON_TLE_PASSES

include "mlir/Pass/PassBase.td"

def TritonTleFuseRemoteTransfers
    : Pass<"triton-tle-fuse-remote-transfers", "mlir::ModuleOp"> {
  let summary = "fuse remote pointer copies into TLE transfers";

  let description = [{
    At the TTIR-to-TTGIR boundary, matches direct one-dimensional contiguous
    copies between an entry-function global pointer argument and a
    device or node ``tle.remote_pointers`` transfer marker. Tensor accesses must
    reuse the same ``tt.make_range(0, N)`` and may be unmasked or use the same
    contiguous prefix mask on both sides. Prefix lengths must satisfy
    ``1 <= valid_n <= N``; constant violations are rejected during compilation
    and dynamic violations trigger a device assertion. Without a range, the copy
    transfers one element; scalar masks are rejected. The
    load/store/address chain
    is replaced with ``tle.remote_put`` or ``tle.remote_get``, and local
    pointer argument ordinals are recorded as module metadata for host-side
    registered-buffer validation.
    After fusion and dead-address cleanup, all surviving ranked tensors,
    including those in functions without remote transfers, are limited to 2^20
    elements. Larger remote transfer descriptions (up to the IR construction
    limit of 2^25) are legal only if they are eliminated before this check.
  }];

  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::tle::TleDialect"];
}

def TritonTleEarlyAssignMemorySpace
    : Pass<"triton-tle-early-assign-memory-space", "mlir::ModuleOp"> {
  let summary = "early assign memory space";

  let description = [{
    This pass assigns memory spaces to tensor pointers according to `tt.memory_space` attribute on tensors.
    This is done early to enable subsequent passes to make better optimization decisions based on memory spaces.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::tle::TleDialect"];
}

def TritonTleSelectEncodings
    : Pass<"triton-tle-select-encodings", "mlir::ModuleOp"> {
  let summary = "select shared encodings for local pointer and related users";

  let description = [{
    This pass performs shared-memory pointer canonicalization and encoding
    selection for `tle.local_pointers` and dependent users so downstream
    conversion sees stable, cost-aware layouts.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonTleInsertLocalPointerBarriers
    : Pass<"triton-tle-insert-local-pointer-barriers", "mlir::ModuleOp"> {
  let summary =
      "insert CTA barriers between tle.local_pointers stores and loads";

  let description = [{
    This pass ensures data staged through ``tle.local_pointers`` backed shared
    memory buffers is globally visible before the program re-reads the same
    buffer. It looks for sequences of ``tl.store`` operations targeting
    ``tle.local_pointers`` tensors followed by ``tl.load`` reads and inserts a
    ``gpu.barrier`` between the two when needed.
  }];

  let dependentDialects = ["mlir::gpu::GPUDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonTleOptimizeLocalPointerLoads
    : Pass<"triton-tle-optimize-local-pointer-loads", "mlir::ModuleOp"> {
  let summary = "rewrite full-view tle.local_pointers loads into ttg.local_load";

  let description = [{
    This pass matches ``tl.load`` operations whose pointer operand is produced
    by ``tle.local_pointers`` with full-view indexing (including zero-indices
    form) and rewrites them into ``ttg.local_load`` directly from the backing
    memdesc. The transform is conservative and only fires when the load has no
    mask/other operands.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::tle::TleDialect"];

  let options = [
    Option<"keepSmemReadOrder", "keep-smem-read-order",
           "bool", /*default*/"false",
           "Re-issue a load within its block and with no write in between: at "
           "the layout conversion that uses it, or just before the shared "
           "barrier that stops it (FLAGTREE_KEEP_SMEM_READ_ORDER)">
  ];
}

def TritonTleOptimizeLocalPointerStores
    : Pass<"triton-tle-optimize-local-pointer-stores", "mlir::ModuleOp"> {
  let summary = "rewrite tle.local_pointers stores into ttg.local_store";

  let description = [{
    This pass rewrites ``tl.store`` operations that target pointers produced by
    ``tle.local_pointers`` into ``ttg.local_store`` to avoid pointer-based
    shared-memory stores in the backend.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::tle::TleDialect"];
}

def TritonTleOptimizeLocalPointerAsyncStores
    : Pass<"triton-tle-optimize-local-pointer-async-stores", "mlir::ModuleOp"> {
  let summary =
      "rewrite gmem load -> tle.local_pointers subview store into async_copy";

  let description = [{
    This pass matches conservative staging patterns of the form:

      %v = tt.load %gptr ...
      tt.store %local_ptr_subview, %v ...

    where ``%local_ptr_subview`` is produced by ``tle.local_pointers`` and
    denotes a static full subview of a backing shared memdesc. The pass
    rewrites the pair into:

      %sub = ttg.memdesc_subslice %base[...]
      %tok = ttg.async_copy_global_to_local %gptr, %sub ...
      %grp = ttg.async_commit_group %tok
      ttg.async_wait %grp {num = 0}

    The transform is conservative and only fires when the store value is
    produced by a single-use global load and the subview offsets are static.
  }];

  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::tle::TleDialect"];
}

def TritonTlePromoteLocalStoreStaging
    : Pass<"triton-tle-promote-local-store-staging", "mlir::ModuleOp"> {
  let summary =
      "promote transient TLE local_store staging to pipelineable local_alloc";

  let description = [{
    This pass rewrites safe loop-local staging patterns of the form:

      %v = tt.load ...
      ttg.local_store %v, %smem
      ... users of %smem ...

    into:

      %stage = ttg.local_alloc %v
      ... users of %stage ...

    for buffers that are overwritten every loop iteration and only read after
    the store. The rewrite exposes the standard TritonGPU load -> local_alloc
    pattern so the existing software pipeliner can expand it into double
    buffered async copies when the loop has ``tt.num_stages > 1``.
  }];

  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::gpu::GPUDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::tle::TleDialect"];
}

def TritonTleTileStylePipelineSchedule
    : Pass<"triton-tle-tile-style-pipeline-schedule", "mlir::ModuleOp"> {
  let summary =
      "rewrite eligible Triton schedules into a TileLang-style preload-2 pipeline";

  let description = [{
    This pass runs after Triton loop scheduling and before software pipeline
    expansion. For carefully selected loops, it rewrites the scheduled stages
    from a standard ``stage0(load) + stage1(consume)`` layout into a
    TileLang-style layout with an empty lead stage:

      stage0(load) + stage2(consume)

    together with ``tt.scheduled_max_stage = 2`` and a TLE marker attribute.
    The resulting pipeline shape creates a two-iteration prologue while keeping
    the original Triton software pipeliner as the fallback path when the loop
    is not eligible.
  }];

  let dependentDialects = ["mlir::scf::SCFDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonTleMaterializeTileStylePipeline
    : Pass<"triton-tle-materialize-tile-style-pipeline", "mlir::ModuleOp"> {
  let summary =
      "materialize eligible TLE tile-style loops into explicit prologue/steady/epilogue form";

  let description = [{
    This pass is the TLE-owned entry point for replacing the native Triton
    software pipeliner on selected Hopper tile-style loops. The intended final
    form is an explicitly materialized pipeline:

      prologue(issue 0, issue 1)
      steady(consume i, issue i + 2)
      epilogue(drain)

    Initial integration keeps the pass disabled by default and preserves
    fallback to the native Triton software pipeliner when the loop is not
    handled.
  }];

  let dependentDialects = ["mlir::scf::SCFDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonTleDowngradeInvalidAsyncCopy
    : Pass<"triton-tle-downgrade-invalid-async-copy", "mlir::ModuleOp"> {
  let summary =
      "downgrade TLE async copies that cannot be lowered to cp.async";

  let description = [{
    This pass is TLE-owned because it repairs async copies created or exposed
    by TLE staging/pipeline transforms. For ``ttg.async_copy_global_to_local``
    operations whose final vector width is not a legal cp.async transaction
    size, it replaces the async copy and its simple token chain with a
    synchronous ``tt.load`` plus ``ttg.local_store`` before software
    pipelining.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonTleOptimizeExclusiveCumsumLayouts
    : Pass<"triton-tle-optimize-exclusive-cumsum-layouts", "mlir::ModuleOp"> {
  let summary = "fold convert_layout around tle.exclusive_cumsum";

  let description = [{
    This pass folds patterns of the form:
      ttg.convert_layout -> tle.exclusive_cumsum -> ttg.convert_layout
    when the source and sink layouts can be made identical, so the cumsum
    runs directly on the canonical layout and redundant converts are removed.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::tle::TleDialect"];
}

def TritonTleLowerExclusiveCumsum
    : Pass<"triton-tle-lower-exclusive-cumsum", "mlir::ModuleOp"> {
  let summary = "lower tle.exclusive_cumsum with a specialized Triton IR pattern";

  let description = [{
    This pass lowers ``tle.exclusive_cumsum`` into Triton IR with a
    cumsum-specialized pattern: one ``tt.scan`` for prefix accumulation and an
    index-select ``tt.reduce`` to extract the tail value used as total sum.
    This avoids a second add-reduction over the original input.
  }];

  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::tle::TleDialect"];
}

def TritonTleLowerAsyncLoad
    : Pass<"triton-tle-lower-async-load", "mlir::ModuleOp"> {
  let summary = "Lower TLE async load operations";

  let description = [{
    This pass lowers tl::LoadOp with tt.load.async to target-specific GPU operations by converting
    high-level asynchronous load operations into appropriate TritonGPU primitives.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonTleLowerWGMMA
    : Pass<"triton-tle-lower-wgmma", "mlir::ModuleOp"> {
  let summary = "lower TLE dialect-level WGMMA ops to native TritonGPU WGMMA";

  let description = [{
    This pass rewrites `tle.wgmma` and `tle.wgmma_wait` to native
    `ttng.warp_group_dot` and `ttng.warp_group_dot_wait` operations after
    TritonGPU encodings are available. It materializes accumulator layout
    conversions at the last responsible point so the frontend does not inject
    TTG layout ops into the TTIR pipeline.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::tle::TleDialect"];
}

def TritonTleFuseExtractTileStore
    : Pass<"triton-tle-fuse-extract-tile-store", "mlir::ModuleOp"> {
  let summary =
      "fuse MMA extract_tile stores that can lower to NVIDIA stmatrix";

  let description = [{
    Rewrites a single-use `MMA -> convert_layout -> extract_tile ->
    local_store` chain into `tle.extract_tile_store` only when the target,
    source ownership, destination layout, index, and control flow can lower
    directly to NVIDIA `stmatrix`. Chains requiring scalar fallback remain
    unchanged. The destination-style operation prevents shared-memory
    allocation for the intermediate layout conversion.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::tle::TleDialect"];
}

def TritonTleLowerTmaCopy
    : Pass</*cli-arg*/ "triton-tle-lower-tma-copy", /*Op*/ "mlir::ModuleOp"> {

  let summary = "Lower TLE TMA copy operations";

  let description = [{
    This pass lowers tle::TmaCopyOp to target-specific GPU operations by converting
    high-level TMA (Tensor Memory Accelerator) copy operations into appropriate
    TritonGPU primitives. It handles the transformation of abstract copy operations
    into concrete GPU memory transfer instructions.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::tle::TleDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::arith::ArithDialect"];
}

def TritonTleLowerBarriers
    : Pass<"triton-tle-lower-barriers", "mlir::ModuleOp"> {
  let summary = "lower TLE GPU barrier operations to NVIDIA barrier ops";

  let description = [{
    This pass lowers the public ``tle.gpu`` barrier API IR.  Mbarrier-backed
    barriers become region-owned shared i64 allocations plus ttng init/wait/arrive
    ops. Initialization is published to the participating threads. When control
    leaves the initialized scope, owned barriers are invalidated between
    rendezvous before their shared storage can be reused. Caller-provided
    barriers remain borrowed.
    Named barriers become statically numbered ttng named barrier ops.
  }];

  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::cf::ControlFlowDialect",
                           "mlir::gpu::GPUDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::tle::TleDialect"];
}

def TritonTleAllocateNamedBarriers
    : Pass<"triton-tle-allocate-named-barriers", "mlir::ModuleOp"> {
  let summary = "allocate physical NVIDIA named barrier ids for TLE virtual ids";

  let description = [{
    This pass rewrites TLE virtual named barrier ids into physical NVIDIA
    hardware named barrier ids. TLE frontend ids start at 16 and are unique
    within a codegen module, so each user barrier remains distinguishable
    across outlined helper calls before this late pass. The pass reserves the
    barrier ids used by warp-specialization lowering across the module,
    preserves existing physical ids in the 0..15 range, and assigns virtual
    ids to free physical ids with one module-wide map.
  }];

  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonTleScheduleTmaStoreSync
    : Pass<"triton-tle-schedule-tma-store-sync", "mlir::ModuleOp"> {
  let summary = "schedule explicit TLE TMA store commit and wait operations";

  let description = [{
    This pass owns synchronization for TLE shared-to-global TMA stores lowered
    by ``triton-tle-lower-tma-copy``. It groups adjacent TLE TMA stores behind a
    single explicit ``tle.tma_store.commit_group`` and sinks
    ``ttng.async_tma_store_wait`` to the first operation that can reuse or
    release the source shared-memory buffer. Native Triton TMA stores keep their
    standard implicit commit behavior.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::nvws::NVWSDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::tle::TleDialect"];
}

def TritonTleLowerPipeToNvws
    : Pass<"triton-tle-lower-pipe-to-nvws", "mlir::ModuleOp"> {
  let summary = "lower CTA SMEM TLE pipe operations to NVWS token operations";

  let description = [{
    This pass lowers the strict CTA-scoped SMEM SPSC pipe IR produced by
    tle.pipe to NVWS token operations. Close-aware waits are backed by a
    per-pipe SMEM close-tag ring, separate from the NVWS full/empty token.
  }];

  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::gpu::GPUDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::nvws::NVWSDialect"];
}

#ifdef __TLE_TILED_SMEM__
def TritonTlePlanLogicalDomains
    : Pass<"triton-tle-plan-logical-domains", "mlir::ModuleOp"> {
  let summary =
      "plan and materialize exact storage for logical non-power-of-two domains";

  let description = [{
    Validates complete memdesc and tensor def-use domains rooted at padded
    candidate allocations, then atomically rewrites them to descriptor-driven
    exact tiled SMEM
    storage.  The pass runs after TTIR inlining/unrolling and before TTGPU
    conversion, so unsupported escapes fail before layout selection or shared
    memory allocation observes an unresolved carrier.
  }];

  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::math::MathDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::tle::TleDialect"];
}
#endif // __TLE_TILED_SMEM__
def TritonTleLowerPipeToRDNA
    : Pass<"triton-tle-lower-pipe-to-rdna", "mlir::ModuleOp"> {
  let summary = "lower CTA SMEM TLE pipe operations to AMD/RDNA mbarrier ops";

  let description = [{
    RDNA analogue of triton-tle-lower-pipe-to-nvws. Lowers the CTA-scoped SMEM
    pipe IR produced by tle.pipe to the AMD hardware mbarrier ops
    (triton::amdgpu::{Init,Arrive,Wait}BarrierOp): a per-stage full/empty
    mbarrier pair with whole-CTA participant counts, correctness-first (no warp
    specialization or async transport). The amd dialect is loaded at run time, so
    it is not declared as a dependent dialect here (the pass is a no-op on builds
    without the amd backend).
  }];

  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::gpu::GPUDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect"];
}

def TritonTleRestorePipeFunctionCalls
    : Pass<"triton-tle-restore-pipe-function-calls", "mlir::ModuleOp"> {
  let summary = "restore noinline pipe helper calls after NVWS state materialization";

  let description = [{
    Pipe analysis temporarily inlines private helpers so each pipe lifecycle
    operation can be associated with its concrete NVWS control state. After
    NVWS token lowering has materialized barriers and task metadata, this pass
    outlines the marked call scopes again. Repeated calls to one specialized
    helper share one private function and pass the concrete control state as
    ordinary TTGIR operands.
  }];

  let dependentDialects = ["mlir::triton::tle::TleDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect"];
}

def TritonTleSharedOffsetFunctionABI
    : Pass<"triton-tle-shared-offset-function-abi", "mlir::ModuleOp"> {
  let summary = "Pass Shared device-function arguments as arena-relative offsets";
  let description = [{
    After NVIDIA LLVM lowering, convert Shared pointer leaves of internal
    device-function arguments to 32-bit offsets from global_smem. Callers
    encode and callees decode, including nested memdesc structures. Constant
    call-site offsets no longer keep absolute Shared addresses live from pipe
    initialization through an entire persistent entry. Returns and external
    function interfaces retain their existing representation.
  }];
  let dependentDialects = ["mlir::LLVM::LLVMDialect"];
}

def TritonTleLowerExtractTile
    : Pass<"triton-tle-lower-extract-tile", "mlir::ModuleOp"> {
  let summary = "Lower TLE extract_tile operations";

  let description = [{
    This pass lowers tle.extract_tile operations to target-specific GPU
    operations or equivalent Triton/TritonGPU IR patterns.
  }];

  let dependentDialects = ["mlir::triton::tle::TleDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect"];
}

def TritonTleLowerInsertTile
    : Pass<"triton-tle-lower-insert-tile", "mlir::ModuleOp"> {
  let summary = "Lower TLE insert_tile operations";

  let description = [{
    This pass lowers tle.insert_tile operations to target-specific GPU
    operations or equivalent Triton/TritonGPU IR patterns.
  }];

  let dependentDialects = ["mlir::triton::tle::TleDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect"];
}
def TleConvertArgToMemDesc
    : Pass<"tle-convert-arg-to-memdesc", "mlir::ModuleOp"> {}

def TleRemoveRedundantCopy
    : Pass<"tle-remove-redundant-copy", "mlir::ModuleOp"> {}

def TleDSLRegionInline : Pass<"tle-dslregion-inline", "mlir::ModuleOp"> {}

def TritonTleAddDistributedParams
    : Pass<"triton-tle-add-distributed-params", "mlir::ModuleOp"> {

  let summary = "Add distributed runtime parameters to Triton kernel functions";

  let description = [{
    This pass updates Triton kernel function signatures by inserting two
    runtime parameters at the beginning of each kernel function:

      * device_comm_ptr
      * device_mem_ptr

    These parameters provide device-side communication and runtime state
    required by distributed TLE operations.

    All call sites and function argument uses are updated accordingly.
  }];

  let dependentDialects = [
    "mlir::triton::TritonDialect"
  ];
}


#endif // TRITON_TLE_PASSES
