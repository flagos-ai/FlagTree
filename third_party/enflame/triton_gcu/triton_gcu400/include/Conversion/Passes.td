/**
 * Copyright 2024-2026 Enflame. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *  http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef GCU_CONVERSION_PASSES
#define GCU_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

//===----------------------------------------------------------------------===//
// TritonToGCU
//===----------------------------------------------------------------------===//
def ConvertTritonToGCUPass: Pass<"convert-triton-to-gcu", "gpu::GPUModuleOp"> {
  let summary = "Convert triton ir to gcu operations.";
  let description = [{
    This pass converts triton ir to gcu operations.
  }];
  let options = [
    Option<"arch", "arch", "std::string",
           /*default=*/"\"gcu400\"",
           "Architecture that these operations will run on">,
    Option<"vectorLength", "vector-length", "unsigned", /*default=*/"512u",
           "Length of vector in byte">,
    Option<"vectorizationMaxLength", "vectorization-max-length", "unsigned", /*default=*/"16384u",
            "Maximum vector length in byte for vectorization">,
    Option<"single_kernel_slot", "single_kernel_slot", "bool", /*default=*/"false",
           "Force the full private/shared tag pool so that a kernel occupying a "
           "single hardware slot gets a deterministic tag allocation">,
  ];
}

//===----------------------------------------------------------------------===//
// Plan hardware MLI scheduler / L0.5 slot usage
//===----------------------------------------------------------------------===//
def AnnotateGCUMatmulSchedPass: Pass<"annotate-gcu-matmul-sched", "gpu::GPUModuleOp"> {
  let summary = "Attach the hardware MLI scheduler / L0.5 slot plan to "
                "shared-fast_pipeline GEMMs.";
  let description = [{
    Runs after convert-triton-to-gcu, while scf.for is still present.

    For every warp-specialized kernel that uses a shared (workgroup)
    fast_pipeline and contains one schedulable OACC matmul (fp16->fp32,
    128x128 tile, no bias, row-major rhs), derives:
      * the L0.5 slot pair for every execution (from the enclosing loop IVs),
      * the MLI footprint-order batch ordinal (t * numWarps + subThreadId),
    stores them as operands on gcu.matmul, and emits gcu.l0p5_inv before each
    matmul plus gcu.l0p5_clear / gcu.enable_hw_sched after the pipeline init
    and gcu.reset_hw_sched before every return.

    The later -convert-gpu-to-gcu lowers these ops to the GCU builtins.
  }];
  let dependentDialects = [
    "::mlir::gcu::GCUDialect",
    "::mlir::arith::ArithDialect",
    "::mlir::scf::SCFDialect",
    "::mlir::gpu::GPUDialect",
    "::mlir::func::FuncDialect",
  ];
}

//===----------------------------------------------------------------------===//
// TrtionFunsion
//===----------------------------------------------------------------------===//
def GCUTritonFusionPass: Pass<"gcu-triton-fusion", "gpu::GPUModuleOp"> {
  let summary = "Fuse triton ir to gcu operations.";
  let description = [{
    This pass fuse triton ir to gcu operations.
  }];
  let options = [
     Option<"arch", "arch", "std::string",
           /*default=*/"\"gcu400\"",
           "Architecture that these operations will run on">
  ];
}

//===----------------------------------------------------------------------===//
// GCUNormalizeLocalStore
//===----------------------------------------------------------------------===//
def GCUNormalizeLocalStorePass:
    Pass<"gcu-normalize-local-store", "gpu::GPUModuleOp"> {
  let summary = "Prepare the L1 local stores of a TLE kernel for a copy-free "
                "lowering.";
  let description = [{
    Background: a TLE kernel publishes a computed block into an L1 smem tile
    with `tl.store(tle.gpu.local_ptr(tile, offs), value)`, which reaches the
    backend as a `ttg.local_store`. The generic lowering stages `value` in a
    private buffer and copies it into the tile (with a barrier). When `value`
    has no other consumer and the tile can be addressed with per-warp views, the
    producer can write the tile directly instead, removing the buffer, the copy
    and the barrier.

    The conversion makes that decision (it needs the converted destination), but
    only when the producer is lowered at the store's program point. This pass
    normalizes the IR for it:

     * single-result producer with no side effect between it and its store: the
       producer is moved down to the store;
     * multi-result producer (a scan also yields its carry): the pure
       `memdesc_index` / `memdesc_reinterpret` chain that builds the store's
       destination is hoisted above it, all-or-nothing;
     * destination view already above the producer (including in an enclosing
       block): left alone;
     * producer outside the store's block while the store runs inside a loop
       (a lane-index seed hoisted out of the row loop by LICM): the value is
       pure and this store is its only consumer, so it is sunk into the store's
       block. It then has the shape of the first case, and the tile is written
       per iteration instead of being staged once and copied every iteration.

    Not normalized, so the conversion stages the result: a side-effecting op
    between producer and store, a store in another block whose value has another
    consumer or is not pure, a view chain whose operands are defined below the
    producer, or a result that cannot be written through per-warp views (dynamic
    slot, unwarpable layout, i1).

    No marker attribute is added: the `ttg.local_store` already names the
    destination and stays in the IR as the fallback, and the conversion
    re-derives it from the store.
  }];
  let dependentDialects = [
    "mlir::triton::TritonDialect",
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::gcu::TritonGCUDialect",
  ];
}

//===----------------------------------------------------------------------===//
// TritonLoadStoreToGCUDma
//===----------------------------------------------------------------------===//
def ConvertTritonLoadStoreToGCUDmaPass: Pass<"convert-triton-load-store-to-gcu-dma", "gpu::GPUModuleOp"> {
  let summary = "Convert triton load/store ir to gcu dma operations.";
  let description = [{
    This pass converts triton load/store ir to gcu dma operations.
  }];
  let options = [
    Option<"arch", "arch", "std::string",
           /*default=*/"\"gcu400\"",
           "Architecture that these operations will run on">,
    Option<"support_stride0", "support_stride0", "bool", /*default=*/"false",
          "support broadcast for stride = 0 ">,
    Option<"skip_dma", "skip_dma", "bool", /*default=*/"false",
          "skip DMA conversion, keep contiguity analysis for downstream mask-load/store">
  ];
}


//===----------------------------------------------------------------------===//
// TritonGCURemoveLayoutConversions
//===----------------------------------------------------------------------===//
def TritonGCURemoveLayoutConversionsPass : Pass<"triton-gcu-remove-layout-conversions", "mlir::ModuleOp"> {
  let summary = "remove superfluous layout conversions (GCU)";
  let description = [{
    This pass removes superfluous layout conversions by delegating to
    the upstream TritonGPU RemoveLayoutConversions pass. Placing this
    here puts it at the same level as other GCU layout optimization passes.
  }];
}

//===----------------------------------------------------------------------===//
// TritonGCURemoveLayoutConversions38
//===----------------------------------------------------------------------===//
def TritonGCURemoveLayoutConversions38Pass : Pass<"triton-gcu-remove-layout-conversions-38", "mlir::ModuleOp"> {
  let summary = "remove superfluous layout conversions (GCU, Triton 3.8 implementation)";
  let description = [{
    Triton 3.8's in-place rewrite of remove-layout-conversions with the GCU
    customizations: the blocked-encoding frequency tie-break, GCU op anchors,
    and the 3.6 backward-slice semantics that keep the 3.8 pipeline consistent
    with the 3.6 GCU build.
  }];
}

//===----------------------------------------------------------------------===//
// TritonGCULayoutOptimize
//===----------------------------------------------------------------------===//
 def TritonGCULayoutOptimizePass: Pass<"triton-gcu-data-layout-optimize", "gpu::GPUModuleOp"> {
   let summary = "optimize data layout for gcu target";
   let description = [{
    This pass gerneric optimize triton  layout for gcu target.
   }];
   let options = [
     Option<"arch", "arch", "std::string",
           /*default=*/"\"gcu400\"",
           "Architecture that these operations will run on">
   ];
}

//===----------------------------------------------------------------------===//
// FlattenTritonFunc
//===----------------------------------------------------------------------===//
def GCUFlattenTritonFuncPass: Pass<"flatten-triton-func", "gpu::GPUModuleOp"> {
  let summary = "flatten func op for triton.";
  let description = [{
    This pass flatten func op which is called multiple times.
  }];
  let options = [
  ];
}

//===----------------------------------------------------------------------===//
// ConvertTensorPointer
//===----------------------------------------------------------------------===//
def ConvertTensorPointerPass: Pass<"convert-tensor-pointer", "gpu::GPUModuleOp"> {
  let summary = "Convert triton make_tensor_ptr ir to make_range operations.";
  let description = [{
    This pass converts triton make_tensor_ptr ir to make_range operations.
  }];
  let options = [
  ];
}

//===----------------------------------------------------------------------===//
// TritonGPUtoTritonGCU
//===----------------------------------------------------------------------===//
def TritonGPUToTritonGCUPass: Pass<"triton-gpu-to-triton-gcu", "gpu::GPUModuleOp"> {
  let summary = "change some special triton GPU op to gcu ";
  let description = [{
    This pass change some special triton GPU op to gcu .
  }];
  let options = [
  ];
}

//===----------------------------------------------------------------------===//
// TritonGCUOptimizeDotOperands
//===----------------------------------------------------------------------===//
def TritonGCUOptimizeDotOperands : Pass<"triton-gcu-optimize-dot-operands", "gpu::GPUModuleOp"> {
  let summary = "Fuse transpose into dot operands";
  let description = [{
    This pass fuses a trans op on the right-hand operand into the dot
    operation by adjusting the dot operand encoding and eliminating the
    explicit transpose, so the hardware can handle the transposition
    natively without an explicit data-movement operation.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::TritonDialect"
  ];
}

//===----------------------------------------------------------------------===//
// TritonGCUAccelerateMatmul
//===----------------------------------------------------------------------===//
def TritonGCUAccelerateMatmul : Pass<"tritongcu-accelerate-matmul", "gpu::GPUModuleOp"> {
  let summary = "accelerate matmul";

  let description = [{
    Optimize the input/output layout of `dot` instruction to make them compatible hardware accelerators
    (e.g., Nvidia tensor cores)
  }];

  let dependentDialects = ["mlir::triton::gcu::TritonGCUDialect"];
}

//===----------------------------------------------------------------------===//
// TritonWGDotToGCU
//===----------------------------------------------------------------------===//
def TritonWGDotToGCU: Pass<"triton-wgdot-to-gcu", "gpu::GPUModuleOp"> {
  let summary = "Convert warp_group_dot and related ops for GCU execution.";
  let description = [{
    This pass converts warp_group_dot and related operations for GCU:
    1. Converts warp_group_dot to tt.dot with blocked layout.
    2. Fuses load + local_alloc into load_global_to_share DMA operations
       for dot operands.
    3. Folds redundant convert_layout round-trips around dot.
  }];
  let options = [
  ];

  let dependentDialects = ["mlir::triton::gcu::TritonGCUDialect"];
}

//===----------------------------------------------------------------------===//
// TritonGCUAllocateWarpGroups
//===----------------------------------------------------------------------===//
def TritonGCUAllocateWarpGroups : Pass<"triton-gcu-allocate-warp-groups", "gpu::GPUModuleOp"> {
  let summary = "Allocate warp groups";

  let description = [{
    The `triton-gcu-allocate-warp-groups` pass performs warpgroup allocation for
    a GCU program. When a GCU program contains warp specialization, additional
    warps are launched in addition to the "default" warp group. The "default"
    warpgroup executes top-level code in a `tt.func` and its size is specified
    by the user via the `num_warps` argument.

    This pass analyzes `ttg.warp_specialize` ops in the program and determines
    the total number of needed warps, then attaches the range of warp IDs to
    each warpgroup function.
  }];
}

//===----------------------------------------------------------------------===//
// TleToTritonGCU
//===----------------------------------------------------------------------===//
def TleToTritonGCUPass
    : Pass<"tle-to-triton-gcu", "gpu::GPUModuleOp"> {
  let summary = "Unified FlagTree TLE op lowering for enflame GCU backend.";
  let description = [{
    This pass handles all TLE-related op lowering for the enflame backend.
    All patterns use string-based RewritePattern matching.
  }];
  let options = [
    Option<"clusterDimX", "cluster-dim-x", "unsigned", /*default=*/"1",
           "Cluster dimension X">,
    Option<"clusterDimY", "cluster-dim-y", "unsigned", /*default=*/"1",
           "Cluster dimension Y">,
    Option<"clusterDimZ", "cluster-dim-z", "unsigned", /*default=*/"1",
           "Cluster dimension Z">,
  ];
  let dependentDialects = ["mlir::triton::gcu::TritonGCUDialect"];
}

//===----------------------------------------------------------------------===//
// TlePipeToGCUWS
//===----------------------------------------------------------------------===//
def TleLowerPipeToGcuws
    : Pass<"tle-lower-pipe-to-gcuws", "mlir::ModuleOp"> {
  let summary = "Lower TLE pipe operations to GCUWS ops";

  let description = [{
    This pass lowers tle.pipe.* operations to gcuws.* operations for the GCU
    backend.  It implements SPSC (single-producer, single-consumer) pipe
    semantics by mapping TLE pipe create/acquire/commit/wait/release to
    GCUWS init_pipeline/producer_acquire/producer_commit/consumer_wait/
    consumer_release.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::gcuws::GCUWSDialect"];
}

//===----------------------------------------------------------------------===//
// TritonGCUInsertProducerFences
//===----------------------------------------------------------------------===//
def TritonGCUInsertProducerFencesPass
    : Pass<"triton-gcu-insert-producer-fences", "gpu::GPUModuleOp"> {
  let summary = "Fence non-DTE producer commits; mark cluster DTE producers.";
  let description = [{
    For TLE warp-specialized kernels using local store (non-DTE) transport,
    an explicit local memory fence is needed before producer_commit to ensure
    store visibility to the consumer. This is analogous to NVIDIA Hopper's
    releaseFence for LocalStoreOp transport.

    Currently this pass inserts fences unconditionally for TLE WS producers.
    A more principled approach would inspect the actual transport type
    (DTE vs local store) determined by LocalMemOptimize.

    DTE producers (copy_global_to_local / gather_global_to_local) of a shared
    (cluster-scoped) fast pipeline notify that pipeline via hardware, so no
    fence is emitted for them, and such a DTE copy carries the pipe it feeds as
    an optional `pipeline` operand. The lowering resolves the per-rank pipes
    from the producer_commit if/else chain and gives each pipeline stage its own
    DTE, so no explicit completion wait is needed for a cluster-scoped pipe.

    A local (single-CTA) pipe is advanced by producer_commit itself only, so its
    DTE copy keeps the classic transport (the copy is waited on explicitly) and
    the commit still gets an mfence when a non-DTE store feeds it.
  }];
  let options = [];
  let dependentDialects = ["mlir::triton::gcuws::GCUWSDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "gcu::GCUDialect"];
}

//===----------------------------------------------------------------------===//
// TritonGCULocalMemOptimize
//===----------------------------------------------------------------------===//
def TritonGCULocalMemOptimizePass
    : Pass<"triton-gcu-local-mem-optimize", "gpu::GPUModuleOp"> {
  let summary = "Eliminate private memory transit for local (shared) memory ops.";
  let description = [{
    Fuses global memory load/store operations with local (shared) memory
    operations to eliminate private register/memory intermediaries:
      - triton_gcu.load + ttg.local_store      -> triton_gcu.copy_global_to_local
      - triton_gcu.load + ttg.local_alloc(src) -> triton_gcu.copy_global_to_local
      - triton_gcu.load + tt.store(smem_ptr)   -> triton_gcu.copy_global_to_local
      - triton_gcu.load + triton_gcu.store(smem via int2ptr) -> triton_gcu.copy_global_to_local
      - tt.load(smem_ptr)                      -> ttg.local_load
  }];
  let options = [];
  let dependentDialects = ["mlir::triton::gcu::TritonGCUDialect"];
}

//===----------------------------------------------------------------------===//
// AnnotateDotAccReuse
//===----------------------------------------------------------------------===//
def AnnotateDotAccReusePass
    : Pass<"annotate-dot-acc-reuse", "gpu::GPUModuleOp"> {
  let summary = "Annotate tt.dot ops eligible for in-place accumulator reuse.";
  let description = [{
    Pre-conversion analysis pass that identifies tt.dot ops where the
    accumulator buffer (C) can be reused as the output buffer (D) to avoid
    allocating a separate buffer (in-place MMA pattern: D = A * B + C).

    Qualifying ops are annotated with the "acc_reuse_candidate" attribute.
    The downstream convert-triton-to-gcu pass checks this attribute and
    performs the remaining type-compatibility verification at conversion time.
  }];
  let options = [];
  let dependentDialects = [];
}

//===----------------------------------------------------------------------===//
// AnnotateDotFusion
//===----------------------------------------------------------------------===//
def AnnotateDotFusionPass
    : Pass<"annotate-dot-fusion", "gpu::GPUModuleOp"> {
  let summary = "Annotate tt.dot ops followed by fusion regions to use OACC directly.";
  let description = [{
    Post-fusion pass that detects tt.dot ops whose result is consumed by a
    triton_gcu.elementwise_fusion_region. For qualifying dots that are
    eligible for OACC caching, acc_store is set to "elementwise" so the
    conversion skips the OACC-to-local matrix_store and passes the OACC
    buffer directly to the fusion region lowering.
  }];
  let options = [];
  let dependentDialects = [];
}

//===----------------------------------------------------------------------===//
// AnnotateDotAllocaReuse
//===----------------------------------------------------------------------===//
def AnnotateDotAllocaReusePass
    : Pass<"annotate-dot-alloca-reuse", "gpu::GPUModuleOp"> {
  let summary = "Annotate tt.dot ops to reuse alloca buffers from prior dots.";
  let description = [{
    Analyses tt.dot ops in program order. For each dot, searches backwards
    through preceding dots. If a previous dot's accumulator (C operand) is
    not reachable via use-def chains from the current dot's C operand, the
    current dot is annotated with the same alloca group ID so the downstream
    ConvertTritonToGCU pass can reuse the same stack-allocated OACC buffer.
  }];
  let options = [];
  let dependentDialects = [];
}

//===----------------------------------------------------------------------===//
// ConvertTritonToTritonGPU (GCU variant)
//===----------------------------------------------------------------------===//
def GCUConvertTritonToTritonGPUPass
    : Pass<"gcu-convert-triton-to-tritongpu", "mlir::ModuleOp"> {
  let summary = "Convert Triton IR to TritonGPU IR with GCU-aware layout.";
  let description = [{
    This pass annotates ranked tensors with TritonGPU layout encodings.
    Unlike the upstream pass, it analyses reduce ops in the module to
    determine the reduce axis, then constructs an order that gives the
    reduce axis the lowest priority (most-strided position). This keeps
    threads contiguous along non-reduce dimensions, which is beneficial
    for GCU targets where cross-thread reduction is expensive.
  }];
  let options = [
    Option<"numWarps", "num-warps", "unsigned", /*default=*/"4",
           "Number of warps">,
    Option<"threadsPerWarp", "threads-per-warp", "unsigned", /*default=*/"1",
           "Number of threads per warp">,
    Option<"numCTAs", "num-ctas", "unsigned", /*default=*/"1",
           "Number of CTAs in a CGA">,
    Option<"target", "target", "std::string", /*default=*/"\"\"",
           "Target triple, e.g. gcu:400">
  ];
  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::TritonDialect",
    "mlir::arith::ArithDialect",
    "mlir::math::MathDialect",
    "mlir::ub::UBDialect"
  ];
}

#endif // GCU_CONVERSION_PASSES
