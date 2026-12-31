#ifndef TRITONGPU_PASSES
#define TRITONGPU_PASSES

include "mlir/Pass/PassBase.td"

def TritonHCUGPUScheduleLoops : Pass<"tritonhcugpu-schedule-loops", "mlir::ModuleOp"> {
  let summary = "Generate schedule for loops";

  let description = [{
    Create a schedule for loops that will be handed over to the pipeline expander to
    implement software pipelining
  }];

  let dependentDialects = ["mlir::triton::hcugpu::TritonHCUGPUDialect"];

  let options = [
    Option<"numStages", "num_stages",
           "int32_t", /*default*/"2",
           "Number of Pipeline stages">
  ];
}

def TritonHCUGPUPipeline : Pass<"tritonhcugpu-pipeline", "mlir::ModuleOp"> {
  let summary = "pipeline";
  let description = [{
    Allocate LDS buffer, convert some loads to async loads, and expand loops
  }];

  let dependentDialects = ["mlir::triton::hcugpu::TritonHCUGPUDialect"];

  let options = [
    Option<"useAsyncCopy", "use_async_copy",
           "bool", /*default*/"false",
           "Use AsyncCopyGlobalToLocal to directly load to shared memory">,
    Option<"usePingpong", "use_pingpong",
           "bool", /*default*/"false",
           "Use schedules to enable block ping-pong">
  ];
}

def TritonHCUGPUAccelerateMatmul : Pass<"tritonhcugpu-accelerate-matmul", "mlir::ModuleOp"> {
  let summary = "accelerate matmul";

  let description = [{
    Optimize the input/output layout of `dot` instruction to make them compatible hardware accelerators
    (e.g., HCU matrix cores)
  }];

  let dependentDialects = ["mlir::triton::hcugpu::TritonHCUGPUDialect"];

  let options = [
    Option<"archGenerationName", "arch-generation-name",
           "std::string", /*default=*/"std::string{}",
           "GFX generation name of target device.">,
    Option<"matrixInstructionSize", "matrix-instruction-size",
           "int32_t", /*default*/"0",
           "enforce matrix instruction MN size">,
    Option<"kPack", "kPack",
           "int32_t", /*default*/"1",
           "KWidth / kBase">,
    Option<"mmacLayoutForce", "mmac-layout-force",
           "int32_t", /*default*/"-1",
           "enforce mmac layout">,
    Option<"fp8WarpsM", "fp8-warps-m", "int32_t", "0",
           "gfx938 FP8 MMAC waves along M. Zero keeps the automatic layout.">
  ];
}

def TritonHCUGPUOptimizeEpilogue : Pass<"tritonhcugpu-optimize-epilogue", "mlir::ModuleOp"> {
  let summary = "Store accumulators directly without staging through shared memory";
  let description = [{
    In FP8 wave mode, rewrite scaled BF16 stores within a wave. Run the
    default mode afterwards to optimize any remaining eligible stores.
  }];
  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
  let options = [
    Option<"fp8WaveStore", "fp8-wave-store", "bool", "false",
           "Optimize only wave-local scaled FP8 epilogues.">
  ];
}

def TritonHCUGPUHoistLayoutConversions : Pass<"tritonhcugpu-hoist-layout-conversions", "mlir::triton::FuncOp"> {
  let summary = "Hoist layout conversions out of the loop";

  let description = [{
  This pass tries to hoist a convert_layout op out of the loop if 1) its dst is a tensor
  of dotOperand layout, and 2) its src is defined out of the loop.
  The rational is as follows:
  1. When the defining op of the src is out of the loop, it means the src is loop-invariant.
     Then we can potentially hoist this convert_layout op, since it's also loop-invariant.
  2. The drawback of this LICM is higher register pressure. However, on HCU GPUs, we have
     a larger register file but smaller shared memory. It's beneficial to keep loop-invariant
     variables in registers rather than loading them from shared memory in the loop.
  }];

}

def TritonHCUGPUCanonicalizePointers : Pass<"tritonhcugpu-canonicalize-pointers", "mlir::triton::FuncOp"> {
  let summary = "Canonicalize pointers: rewrite pointers passed to load/store operation as a `<basePtr, offset>` pair.";

  let description = [{
  This pass pushes all the constant pointer arithmetic on a scalar basePtr, while all the vector
  pointer arithmetic to a vector offset. I.e., if we consider the following IR:
  ```
    %v_ptr = tt.splat %s_ptr
    %c_offset = tt.splat %s_offset
    %v_offset0 = tt.make_range
    %v_offset1 = tt.make_range
    %v_ptr0 = tt.addptr %v_ptr, %c_offset
    %v_ptr1 = tt.addptr %v_ptr0, %v_offset0
    %v_ptr2 = tt.addptr %v_ptr0, %v_offset1
    %data = tt.load(%v_ptr2)
  ```
  We transform this into:
  ```
    %s_ptr0 = tt.addptr %s_ptr, %s_offset
    %v_offset = %zero
    %v_offset = arith.addi %v_offset, %v_offset0
    %v_offset = arith.addi %v_offset, %v_offset1
    %c_ptr = tt.splat %s_ptr0
    %v_ptr = tt.addptr %c_ptr, %v_offset
    %data = tt.load(%v_ptr)
  ```
  In the above IR:
  -  `v_` means "variable vector across the program"
  -  `c_` means "constant vector across the program"
  -  `s_` means "scalar"
  So we transform the IR such that the constant updates become scalar updates, and the variable updates happen on the offset. Note that
  when we have to load the data, we splat the scalar pointer, add the "variable" offset and then issue the load.
  }];

  let dependentDialects = [];

  let options = [
    Option<"enableLargeTensorPtrCanon", "enable-large-tensor-ptr-canon",
           "bool", /*default=*/"false",
           "Whether to enable canonicalization for pointers pointing to large-tensors (a specialization for tensors over 2GB)">
  ];
}

def TritonHCUGPUReorderInstructions: Pass<"tritonhcugpu-reorder-instructions", "mlir::ModuleOp"> {
  let summary = "Reorder instructions";

  let description = "This pass reorder instructions so as to (1) decrease register pressure (e.g., by moving "
                    "conversions from shared memory before their first use) and (2) promote LLVM instruction "
                    "order more friendly to `ptxas`.";

  let dependentDialects = [];
}

def TritonHCUGPUConvertToBufferOps : Pass<"tritonhcugpu-convert-buffer-ops", "mlir::ModuleOp"> {
  let summary = "Convert memory operations to buffer operations";

  let description = "This pass converts memory and atomic operations (e.g., tt.load/tt.store/tt.atomic_rmw) to  hcugpu buffer operations, if possible";

  let dependentDialects = ["mlir::triton::hcugpu::TritonHCUGPUDialect"];

  let options = [
    Option<"archGenerationName", "arch-generation-name",
           "std::string", /*default=*/"std::string{}",
           "GFX generation name of target device.">,
    Option<"allowBufferAtomics", "allow-buffer-atomics",
           "bool", /*default*/"true",
           "Allow buffer atomic operations when the hardware supports it.">,
    Option<"analyzeSmallTensorOfst", "analyze-small-tensor-ofst",
          "bool", /*default=*/"false",
           "Whether to still analyze index range for tensors whose base has tt.pointer_range = 32 specialization. If false load/store from such tensors will go down buffer ops without analyzing index range.">,
    Option<"fp8ACacheSwizzle", "fp8-a-cache-swizzle", "bool", "false",
           "Tag eligible gfx938 FP8 A loads with a proven cache stride.">,
    Option<"fp8BCacheSwizzle", "fp8-b-cache-swizzle", "bool", "false",
           "Tag eligible gfx938 FP8 B loads with a proven cache stride.">
  ];
}

def TritonHCUGPUBlockPingpong: Pass<"tritonhcugpu-block-pingpong", "mlir::ModuleOp"> {
  let summary = "Interleaving instructions from two warps on the same SIMD to better utilize matrix core";

  let description = [{
    This pass reorder instructions to interleave instructions from two warps on the same SIMD unit.
    We call this a ping-pong scheduling pattern, where two warps run concurrently in the synchronized fashion
    This block ping-pong pattern could be beneficial under few conditions including
    occupancy and number of warps.
  }];

  let dependentDialects = ["mlir::ROCDL::ROCDLDialect, mlir::triton::hcugpu::TritonHCUGPUDialect"];

  let options = [
    Option<"numStages", "num-stages",
        "int32_t", /*default*/"2",
        "Number of Pipeline stages">,
    Option<"fp8SingleSlot", "fp8-single-slot", "bool", "false",
        "Leave asymmetric FP8 loops available for single-slot reuse.">,
    ];
}

def TritonHCUGPUInThreadTranspose: Pass<"tritonhcugpu-in-thread-transpose", "mlir::triton::FuncOp"> {
  let summary = "Extend global load sizePerThread to 2D shape and perform transpose within registers per thread before writing to shared memory";

  let description = [{
    Pass looks for inefficient load->local_store->local_load chains.
    In particular, this pass optimizes dot operand loading from shared memory
    in cases when operand is stored in global memory in non-K-continous way.

    ```
      #blocked = #ttg.blocked<{sizePerThread = [1, 8], ..., order = [1, 0]}>
      #shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
      #mma = #ttg.hcu_mfma<{...}>

      // pass consider global loads are coalesced at this point
      %loaded_data = tt.load ... : tensor<#blocked>
      %local_data = ttg.local_alloc %loaded_data : (tensor<#blocked>) -> !ttg.memdesc<#shared>
      // following local_load is not vectorized because of different mma dot register order and memory order of shared layout
      %dot_operand = ttg.local_load %local_data : !ttg.memdesc<#shared> -> tensor<#ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    ```

    transforms it into code with vectorized local_loads and local_store with specialized shared layout to minimize bank conflicts:

    ```
      #blocked = #ttg.blocked<{sizePerThread = [1, 8], ..., order = [1, 0]}>
      #transposable_layout = #ttg.blocked<{sizePerThread = [4, 8], ..., order = [1, 0]}>
      // layout identical to #transposable_layout, but with transposed register values
      // transposition makes it possible to do vectorized shared memory stores
      #linear = #ttg.linear<{register = [[1, 0], [2, 0], [0, 1], [0, 2], [0, 4] ... }>
      // shared layout with order compatible with mma layout, so shared loads are vectorized
      #shared = #ttg.hcu_rotating_shared<{vec = 4, perPhase = 1, maxPhase = 16, order = [0, 1]}>

      %loaded_data = tt.load ... : tensor<#transposable_layout>
      %tmp1 = ttg.convert_layout %loaded_data : tensor<#transposable_layout> -> tensor<#blocked>
      %tmp2 = ttg.convert_layout %tmp1 : tensor<#blocked> -> tensor<#transposable_layout>
      %transposed = hcug.in_thread_transpose %tmp2 : tensor<#transposable_layout> -> tensor<#linear>
      %local_data = ttg.local_alloc %transposed : tensor<#linear> -> !ttg.memdesc<#shared>
      %dot_operand = ttg.local_load %local_data : !ttg.memdesc<#shared> -> tensor<#ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>
    ```

    After transformation tt.load stays coalesced, because optimization do not change anything across fastest dimension.
    local_alloc is vectorized and uses swizzled memory, number of bank conflics reduced
    local_load is vectorized, because shared memory order matches destination layout register order.

    This pass introduces two ttg.convert_layouts to properly cover cases when between ttg.load and ttg.local_alloc/ttg.local_store
    exist more operations like scf or ttg.memdesc_index. These convert_layouts ops are optimized out by later passes.
  }];

  let dependentDialects = ["mlir::triton::hcugpu::TritonHCUGPUDialect", "mlir::triton::gpu::TritonGPUDialect"];
}

def TritonHCUGPUCoalesceAsyncCopy: Pass<"tritonhcugpu-coalesce-async-copy", "mlir::ModuleOp"> {
  let summary = "Improve coalescing for async global to local copies";

  let description = [{
    GFX9:
      For AsyncCopyGlobalToLocal ops where the blocked encoding's sizePerThread is larger than the contiguity of the
      source or the supported load vector size we clip it to the largest supported size. This ensures we get coalesced writes to
      shared memory as required by the hardware. Does only work for non swizzled shared memory layouts
  }];

  let dependentDialects = [];

  let options = [
    Option<"archGenerationName", "arch-generation-name",
           "std::string", /*default=*/"std::string{}",
           "GFX generation name of target device.">,
  ];
}

def TritonHCUGPUUpdateAsyncWaitCount: Pass<"tritonhcugpu-update-async-wait-count", "mlir::ModuleOp"> {
  let summary = "Adjust async wait count to allow prefetching over multiple loop iterations";

  let description = [{
    GFX9:
      LLVM cannot see the dependency across loop iterations between AsyncCopy and local_reads. So we
      compute the number of interleaving global memory instructions to emit the correct waitcnt during lowering.
  }];

  let dependentDialects = ["mlir::triton::hcugpu::TritonHCUGPUDialect"];

  let options = [
    Option<"archGenerationName", "arch-generation-name",
           "std::string", /*default=*/"std::string{}",
           "GFX generation name of target device.">,
  ];
}

def TritonHCUGPUOptimizeFP8Staging : Pass<"tritonhcugpu-optimize-fp8-staging", "mlir::ModuleOp"> {
  let summary = "Optimize gfx938 FP8 buffer addresses and LDS staging";
  let description = [{
    Run after async wait counts are finalized. Mark copies with proven linear
    row offsets and, for eligible two-stage loops, reuse a single LDS slot
    after all waves have read the previous tile. Only single requests slot
    reuse. If the proof fails, preserve the existing allocation. The runtime
    checks total shared memory against the device limit before launch.
    hcug.fp8_lds_slots reports the direct FP8 copy ring depth, or zero for
    no such copy and -1 for mixed or unknown depths.
  }];

  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::gpu::GPUDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::hcugpu::TritonHCUGPUDialect"];

  let options = [
    Option<"archGenerationName", "arch-generation-name", "std::string",
           "std::string{}", "GFX generation name of target device.">,
    Option<"bufferMode", "buffer-mode", "std::string", "std::string{}",
           "FP8 GEMM buffer mode (default, sync, double or single).">,
    Option<"numStages", "num-stages", "int32_t", "2",
           "Number of stages used by the software pipeline.">
  ];
}

def TritonHCUFoldTrueCmpI: Pass<"tritonhcugpu-fold-true-cmpi", "mlir::ModuleOp"> {
  let summary = "Fold true arith.cmpi to %true";

  let description = [{
    Fold true arith.cmpi to %true. Useful for removing unnecessary predicated loads.
  }];
}

def TritonHCUGPUOptimizeDotOperands : Pass<"tritonhcugpu-optimize-dot-operands", "mlir::ModuleOp"> {
  let summary = "Optimize shared memory use for dot operands";

  let description = [{
    Perform transformations to promote shared memory reuse between matrix multiplication operands.
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::hcugpu::TritonHCUGPUDialect",
                           "mlir::triton::TritonDialect"];
  let options = [
    Option<"archGenerationName", "arch-generation-name",
           "std::string", /*default=*/"std::string{}",
           "GFX generation name of target device.">,
    // Only profitable where the QK operand is the whole value dimension; a
    // wider K extent makes the operand's layout unreadable.
    Option<"foldLoadToDotOperand", "fold-load-to-dot-operand", "bool",
           /*default=*/"false",
           "Load directly into the dot operand layout instead of via LDS.">,
    Option<"fp8Direct", "fp8-direct", "bool", "false",
           "Plan wave-private gfx938 FP8 loads using the MMAC consumer layout.">,
    Option<"fp8Affine", "fp8-affine", "bool", "false",
           "Fold provably full FP8 masks before affine LDS address analysis.">
  ];
}


// =================================================================================================
// HCU Pass

def TritonHCUGPUMlsStreamPipeline : Pass<"tritonhcugpu-mls-stream-pipeline", "mlir::ModuleOp"> {
  let summary = "Pipeline MatrixLoad to shared memory async";

  let description = [{
    Pipeline MatrixLoad to shared memory asynchronously while computing on previous
    tile
  }];

  let dependentDialects = ["mlir::triton::hcugpu::TritonHCUGPUDialect"];

  let options = [
    Option<"numStages", "num_stages",
           "int32_t", /*default*/"2",
           "Number of Pipeline stages">,
    Option<"globalPrefetch", "global_prefetch",
           "int32_t", /*default*/"0",
           "Set global prefetch stage count">,
    Option<"asyncCopySingleBuffer", "async_copy_single_buffer",
           "int32_t", /*default*/"1",
           "Use AsyncCopyGlobalToLocal to directly load to shared memory with single buffer">,
  ];
}

def TritonHCUGPUMlsEncodingInsertion: Pass<"tritonhcugpu-mls-encoding-insertion", "mlir::ModuleOp"> {
  let summary = "Insert MlsEncoding to the matrix_load instruction";

  let description = "This pass insert MlsEncoding attribute to the matrix_load instruction";

  let dependentDialects = [];
}

def TritonHCUGPUMlsLowering: Pass<"tritonhcugpu-mls-lowering", "mlir::ModuleOp"> {
  let summary = "Lower matrix_load to the matrix_load_to_local instruction";

  let description = "This pass lower matrix_load to the matrix_load_to_local instruction";

  let dependentDialects = ["mlir::triton::hcugpu::TritonHCUGPUDialect"];
}

#endif
