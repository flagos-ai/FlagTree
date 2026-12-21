/*
 * Copyright 2018-2020 Philippe Tillet
 * Copyright 2020-2022 OpenAI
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

#ifndef TRITONGPU_PASSES
#define TRITONGPU_PASSES

include "mlir/Pass/PassBase.td"

def TritonGPUPipeline : Pass<"tritongpu-pipeline", "mlir::ModuleOp"> {
  let summary = "pipeline";

  let description = [{
    Applies software pipelining to loops in the module based on number of stages.
    This may convert some load into asynchronous loads, and multi-buffer the data.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::arith::ArithDialect"];

  let options = [
    Option<"numStages", "num-stages",
           "int32_t", /*default*/"3",
           "number of pipeline stages">,
    Option<"dumpIntermediateSteps", "dump-intermediate-steps",
           "bool", /*default*/"false",
           "Dump intermediate steps">
#ifdef USE_MACA
    , Option<"registerPrefetch", "register-prefetch",
             "bool", /*default*/"false",
             "Expand the scheduled loop with prefetched values in registers "
             "instead of async copies (MetaX has no async group/wait lowering)">
#endif // USE_MACA
#ifdef __FLAGTREE_PIPELINE_ENHANCE__
    , Option<"enablePipelineEnhance", "enable-pipeline-enhance",
             "bool", /*default*/"false",
             "Enable the FlagTree pipelining fixes (FLAGTREE_PIPELINE_ENHANCE)">,
    Option<"hoistAsyncCopy", "hoist-async-copy",
           "bool", /*default*/"false",
           "Issue the prefetch of the next block before the in-loop "
           "warp_group_dot_wait {pendings = 0} it does not depend on "
           "(requires enable-pipeline-enhance)">,
    Option<"wgmmaCarry", "wgmma-carry",
           "bool", /*default*/"false",
           "Keep the loop-carried wgmma accumulator groups in flight across "
           "the back-edge instead of waiting for them at the end of every "
           "iteration; tiles with N < 64 or K < 64 bytes are left alone "
           "(requires enable-pipeline-enhance)">
#endif // __FLAGTREE_PIPELINE_ENHANCE__
  ];
}

def TritonGPUAssignLatencies : Pass<"tritongpu-assign-latencies", "mlir::ModuleOp"> {
  let summary = "assign latencies to interesting ops ahead of pipelining";

  let description = [{
    The `tritongpu-assign-latencies` pass assigns latencies to latency ops based
    on the number of stages.
  }];

  let options = [
    Option<"numStages", "num-stages", "int32_t", /*default*/"3",
           "number of pipeline stages">
#ifdef __FLAGTREE_PIPELINE_ENHANCE__
    , Option<"prefetchIndexLoads", "prefetch-index-loads",
             "bool", /*default*/"true",
             "Prefetch the index loads of indirect loads too (the upstream "
             "rule). When false the index loads stay synchronous and the "
             "data loads get the whole prefetch depth (num-stages - 1)">
#endif // __FLAGTREE_PIPELINE_ENHANCE__
  ];
}

#ifdef __FLAGTREE_PIPELINE_ENHANCE__
def TritonGPUMergeDuplicateLoads : Pass<"tritongpu-merge-duplicate-loads", "mlir::ModuleOp"> {
  let summary = "merge loads of a loop that differ only in their layout";

  let description = [{
    RemoveLayoutConversions re-materializes cheap loads in every layout they
    are used with, so the same global memory is read several times per
    iteration and the pipeliner multi-buffers, copies and waits for each copy
    separately. This FlagTree pass runs after `tritongpu-assign-latencies`
    and, in every loop body, replaces loads that have equivalent pointers,
    masks, other values and attributes (and no global store in between) with
    one load plus layout conversions. The kept load is a pipelined copy when
    there is one, so the latencies assigned before are preserved.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect"];

  let options = [
    Option<"mode", "mode", "std::string", /*default*/"\"all\"",
           "all: only merge groups whose copies are all pipelined; "
           "any: also merge groups that mix pipelined and synchronous copies">
  ];
}
#endif // __FLAGTREE_PIPELINE_ENHANCE__

def TritonGPUScheduleLoops : Pass<"tritongpu-schedule-loops", "mlir::ModuleOp"> {
  let summary = "software pipeline loop scheduling";

  let description = [{
    The `tritongpu-schedule-loops` pass performs scheduling for loop pipelining
    for loops with latency ops.
  }];
}

def TritonGPUHoistTMEMAlloc : Pass<"tritongpu-hoist-tmem-alloc", "mlir::ModuleOp"> {
  let summary = "Hoist TMEM allocations out of the loop. This is a preparation for the loop lowering.";

  let description = [{
    Hoist TMEM allocations out of the loop. Keep the values in the TMEM as much as possible.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::arith::ArithDialect"];
  let options = [
    Option<"hoistOutOfIf", "hoist-out-of-if",
           "bool", /*default*/"false",
           "Hoist TMEM allocations out of if statements">
  ];
}

def TritonGPUTestPipelineLowerLoop : Pass<"tritongpu-test-pipeline-lower-loop", "mlir::ModuleOp"> {
  let summary = "test lowering a loop for software pipelining";

  let description = [{
    This is a test pass that tests `lowerLoop` method of `TritonGPUPipeline`.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::arith::ArithDialect"];
}

def TritonGPUFuseNestedLoops : Pass<"tritongpu-fuse-nested-loops", "mlir::ModuleOp"> {
  let summary = "fuse nested loops for pipelining";

  let description = [{
    The `tritongpu-fuse-nested-loops` pass will analyze loop nests in the module
    that need to be pipelined and fuse them into a single loop. This composes
    with the pipeliner to pipeline loop nests.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::arith::ArithDialect",
    "mlir::ub::UBDialect",
  ];
}

def TritonGPUAutomaticWarpSpecialization : Pass<"tritongpu-automatic-warp-specialization", "mlir::ModuleOp"> {
  let summary = "automatic warp specialization of loops";

  let description = [{
    The `tritongpu-automatic-warp-specialization` pass applies automatic
    warp specialization to eligible loops in the module. The pass will analyze
    the loops in the kernel and attempt to create a partition schedule, which
    if successful lowers the loop by duplicating it into `ttg.warp_specialize`
    partition regions.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::scf::SCFDialect",
    "mlir::arith::ArithDialect",
    "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
    "triton::nvws::NVWSDialect"
  ];

  let options = [
    Option<"numStages", "num-stages", "int32_t", /*default*/"3",
           "number of pipeline stages">
  ];
}

def TritonGPUPartitionLoops : Pass<"tritongpu-partition-loops", "mlir::ModuleOp"> {
  let summary = "split scheduled loops into `ttg.warp_specialize`";

  let description = [{
    The `tritongpu-partition-loops` pass will analyze the loops in the module
    that have been scheduled for warp specialization and split them into
    `ttg.warp_specialize` partition regions. This requires no SSA dependencies
    between any of the partitions.
  }];

  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "triton::nvws::NVWSDialect"
  ];
}

def TritonGPUOptimizePartitionWarps : Pass<"tritongpu-optimize-partition-warps", "mlir::ModuleOp"> {
  let summary = "optimize the number of warps assigned to partitions";

  let description = [{
    The `tritongpu-optimize-partition-warps` pass will analyze the partitions
    of `ttg.warp_specialize` ops and attempts to reduce the number of warps
    assigned to them and optimize the register usage of the partitions.
  }];
}

def TritonGPUPartitionScheduling : Pass<"tritongpu-partition-scheduling", "mlir::ModuleOp"> {
  let summary = "warp specialization partitioning pass";

  let description = [{
    The `tritongpu-partition-scheduling` analyzes the loads, MMAs, and other
    operations in a loop that is meant to be warp specialized and determines
    which partitions to assign to each operation.
  }];
}

def TritonGPUF32DotTC : Pass<"tritongpu-F32DotTC", "mlir::ModuleOp"> {
  let summary = "Emulate dot-product tensor core precision using TF32s or BF16s";

  let description = [{
      Generic pass to emulate/decompose f32 `DotOp` instructions.
    * Decompose fp32 `DotOp` instructions into 4 pointwise ops and 3 fp16 `DotOp`s
      to allow using TensorCores. See https://github.com/NVIDIA/cutlass/discussions/385.
    * Decompose fp32 `DotOp` instructions into BF16 operations.
      See https://arxiv.org/abs/1904.06376
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect"];
  let options = [
    Option<"emuTF32", "emu-tf32",
           "bool", /*default*/"false",
           "whether to handle InputPrecision TF32xN for Nvidia GPUs">
  ];
}

def TritonGPUPrefetch : Pass<"tritongpu-prefetch", "mlir::ModuleOp"> {
  let summary = "prefetch";

  let description = [{
    This pass attempts to prefetch from shared memory the operands (A and B)
    of a `tt.dot`, when this operation is located in a loop.
    Decompose `DotOp` instructions in loops into several finer-grained `DotOp`
    that may have their operands constructed at the end of the previous
    iteration.
    Transformations are performed in five different places:
      1. The pass emits a prologue to the loop where the data for the first
         loop iteration are prefetched.
      2. The loop arguments are extended with the new prefetched values.
      3. The dotOp parameters is updated with the new args.
      4. The prefetch operations for the next iteration are added to the loop.
      5. The yieldOp is updated by adding the prefetched values for the next
         iteration.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::arith::ArithDialect"];
}

#ifdef __FLAGTREE_CONCAT_DOT_OPERAND__
def TritonGPUConcatDotOperand : Pass<"tritongpu-concat-dot-operand", "mlir::ModuleOp"> {
  let summary = "fold an ordered K concat into one op";

  let description = [{
    Recognize an ordered reassembly along the contraction axis, written as a
    balanced `tt.join` tree followed by a transpose and a reshape, and replace
    it with `ttg.concat_dot_operand`. Both orders the tree can spell are
    matched: fragments laid end to end, and fragments interleaved as sub-byte
    packing produces them. A reassembly built in stages is flattened into one
    op so it reaches the same single wide operand.

    Must run before layout assignment, so that the operand encodings are chosen
    for one wide operand rather than for the join chain.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonGPUExpandConcatDotOperand : Pass<"tritongpu-expand-concat-dot-operand", "mlir::ModuleOp"> {
  let summary = "expand a K concat the register relabel cannot serve";

  let description = [{
    Rebuild the `tt.join` tree for any `ttg.concat_dot_operand` whose operand
    did not end up with a layout the register relabel works on, which is the
    expected outcome for an operand staged through `ttg.local_alloc` and for
    every interleaved concat.

    Must run once the layouts are final and before lowering, since the relabel
    only follows from the encoding layout propagation assigns.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonGPUMergeSegmentedDot : Pass<"tritongpu-merge-segmented-dot", "mlir::ModuleOp"> {
  let summary = "merge compatible segmented MMA chains";

  let description = [{
    Recognize straight-line `tt.dot` chains whose operands are adjacent static
    K segments, including chains that have no user-written join tree, and merge
    them into one wide dot. Also rewrites the inverse spelling, where one wide
    operand is split into per-segment dots, into extracts off that operand.

    Merging requires the concatenated operand to be representable as a
    dot-operand layout, so a chain whose total K is not a power of two stays
    segmented; `tt.dot` rejects such an operand outright.

    Must run after `tritongpu-accelerate-matmul`, which decides the mma layout
    the match depends on.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::TritonDialect"];
}
#endif // __FLAGTREE_CONCAT_DOT_OPERAND__

def TritonGPUAccelerateMatmul : Pass<"tritongpu-accelerate-matmul", "mlir::ModuleOp"> {
  let summary = "accelerate matmul";

  let description = [{
    Optimize the input/output layout of `dot` instruction to make them compatible hardware accelerators
    (e.g., Nvidia tensor cores)
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonGPUOptimizeDotOperands : Pass<"tritongpu-optimize-dot-operands", "mlir::ModuleOp"> {
  let summary = "fuse transpositions";

  let description = [{
    Re-arranged layouts of tensors used as matrix multiplication operands so as to promote the use of
    hardware-accelerated transpositions.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::TritonDialect"];

  let options = [
    Option<"hoistLayoutConversion", "hoist-layout-conversion",
           "bool", /*default*/"true",
           "whether to move conver to dot operand earlier pass elementwise ops">
  ];
}

// flagtree hints # @hint: shared_memory
def TritonGPUProcessSharedMemoryHint : Pass<"tritongpu-process-shared-memory-hint", "mlir::ModuleOp"> {
  let summary = "process shared memory hint";

  let description = [{
    The pass only process load op with `@hint: shared_memory` annotation.
    Manaully specify the data that needs to be loaded into shared memory.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect"];
}

def TritonGPUCoalesce: Pass<"tritongpu-coalesce", "mlir::ModuleOp"> {
  let summary = "coalesce";

  let description = [{
    The pass analyses loads/stores with type `tensor<tt.ptr<>>` or
    `tt.ptr<tensor<>>` and replaces the layouts of these operations with
    coalesced layouts, i.e. cache friendly access patterns.
    Layout conversions are inserted before and after the load/store op
    to maintain consistency with the rest of the program.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect"];
}


def TritonGPURemoveLayoutConversions : Pass<"tritongpu-remove-layout-conversions", "mlir::ModuleOp"> {
  let summary = "remove superfluous layout conversions";

  let description = [{
    The purpose of this pass is to rewrite the `ConvertLayoutOps` to reduce
    the number of operations and to prefer favorable layouts like
    `BlockedEncodingAttr` layout for "expensive" loads and stores
    (good for coalescing) and `NvidiaMmaEncodingAttr` otherwise
    (good for tensor ops).
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];

#ifdef __FLAGTREE_RLC_ENHANCE__
  let options = [
    Option<"enableRlcEnhance", "enable-rlc-enhance",
           "bool", /*default=*/"false",
           "Master switch for the FlagTree phases (FLAGTREE_RLC_ENHANCE); the "
           "other enable-* options only take effect when it is set">,
    Option<"enableCostBasedResolution", "enable-cost-based-resolution",
           "bool", /*default=*/"true",
           "Use cost-based conflict resolution instead of heuristic rules; "
           "required by the backward-propagation and small-component phases">,
    Option<"enableBackwardPropagation", "enable-backward-propagation",
           "bool", /*default=*/"true",
           "Enable backward layout propagation from convert_layout ops">,
    Option<"enableSmallComponentSolving", "enable-small-component-solving",
           "bool", /*default=*/"true",
           "Enable small local layout component solving">,
    Option<"enableStoreLayoutRematerialization",
           "enable-store-layout-rematerialization",
           "bool", /*default=*/"true",
           "Drop store/atomic writeback convert_layout ops by rematerializing "
           "their address/mask chains in the value's layout">
  ];
#endif // __FLAGTREE_RLC_ENHANCE__
}

def TritonGPUOptimizeThreadLocality : Pass<"tritongpu-optimize-thread-locality", "mlir::ModuleOp"> {
  let summary = "Reduce the cost of synchronization between threads in an SM";

  let description = [{
    The aim of this pass is to reduce cross-thread communication for certain
    operations, like reductions, reshapes, and gathers.

    For reduction operations, this pass attempts to adjust the reduction size
    (or layout) to avoid splitting the reduction operation between multiple
    threads. Currently, this pass only optimizes reduction yielded by loop to be
    thread-local until after the loop completes.

    For gathers, this pass will attempt to pick an optimized layout for gather
    operations in the module. This is determined based on the shapes of the
    gather operands as well as their existing layouts. The pass applies
    heuristics to determine when it is appropriate to assign specific layouts
    and trigger their respective codegen paths. For now, the pass only attempts
    to apply layouts that result in warp-synchronous gathers.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonGPUReorderInstructions: Pass<"tritongpu-reorder-instructions", "mlir::ModuleOp"> {
  let summary = "Reorder instructions";

  let description = "This pass reorder instructions so as to (1) decrease register pressure (e.g., by moving "
                    "conversions from shared memory before their first use) and (2) promote LLVM instruction "
                    "order more friendly to `ptxas`.";

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];

#ifdef __FLAGTREE_KEEP_SMEM_READ_ORDER__
  let options = [
    Option<"keepSmemReadOrder", "keep-smem-read-order",
           "bool", /*default*/"false",
           "Keep a load of mutable shared memory before a write between it and "
           "its use (FLAGTREE_KEEP_SMEM_READ_ORDER)">
  ];
#endif // __FLAGTREE_KEEP_SMEM_READ_ORDER__
}

def TritonGPUReduceDataDuplication: Pass<"tritongpu-reduce-data-duplication", "mlir::ModuleOp"> {
  let summary = "Reduce data duplication in register by decomposing convert[distributed -> dotOperand] "
                "into convert[distributed -> shared -> dotOperand]";

  let description = "Decomposing conversions this way makes it possible to use CSE and reuse #shared tensors";

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonGPUCombineTensorSelectAndIf: Pass<"tritongpu-combine-tensor-select-and-if", "mlir::ModuleOp"> {
  let summary = "Combine tensor select and if";

  let description = "For select instruction that uses the same condition as the if instruction in the same block "
                    "this pass combines the select into the if instruction, making the select operands returned by the "
                    "then/else yields.";

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonGPUOptimizeAccumulatorInit: Pass<"tritongpu-optimize-accumulator-init", "mlir::ModuleOp"> {
  let summary = "Replace accumulator zero-initialization with the flag indicating first use of the accumulator";

  let description = "For the dot operations that support accumulator-use flag this pass replaces the zero-initialization "
                    "of the accumulator with the flag indicating the first use of the accumulator.";

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def TritonGPUCoalesceAsyncCopy: Pass<"tritongpu-coalesce-async-copy", "mlir::ModuleOp"> {
  let summary = "Improve coalescing for async global to local copies";

  let description = "For AsyncCopyGlobalToLocal ops where the shared encoding's vec is less than "
                    "the blocked encoding's sizePerThread, this pass improves coalescing by clipping the "
                    "sizePerThread value";

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

#endif
