#ifndef TRITON_METAX_COMMON_IR_TO_TTGIR_PASSES
#define TRITON_METAX_COMMON_IR_TO_TTGIR_PASSES

include "mlir/Pass/PassBase.td"

def CommonIROptimizeSharedLayouts
    : Pass<"commonir-optimize-shared-layouts", "mlir::ModuleOp"> {
  let summary = "optimize unspecified shared layouts for existing MMA operands";
  let description = [{
    Choose a compatible shared layout for FP16/BF16 MMA consumers when the
    allocation's views and writers support it, taking writer order into account.
    Preserve fixed layouts.
  }];
  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect"];
}

def CommonIRCoalesceAsyncCopy
    : Pass<"commonir-coalesce-async-copy", "mlir::ModuleOp"> {
  let summary = "adapt async copy inputs to the destination shared layout";
  let description = [{
    Select a compatible blocked layout for the pointer and mask operands of
    MetaX async copies. Diagnose copies unsupported by native lowering.
  }];
  let dependentDialects = ["mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect"];
}

def CommonIRLowerAsyncGroups
    : Pass<"commonir-lower-async-groups", "mlir::ModuleOp"> {
  let summary = "lower explicit TLE copy groups to MetaX GVM waits";
  let description = [{
    Count guaranteed requests in the newest committed groups using the final
    copy layouts. Wait for all requests when no overlap can be proven.
  }];
}

#endif
