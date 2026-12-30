#ifndef TTX2LLVM_CONVERSION_PASSES
#define TTX2LLVM_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

def ConvertTritonXPUToLLVM: Pass<"convert-triton-xpu-to-llvm", "mlir::ModuleOp"> {
    let summary = "Convert TritonXPU to LLVM";
    let description = [{

    }];
    let constructor = "mlir::triton::createConvertTritonXPUToLLVMPass()";

    // DLTI is needed by `triton_xpu.raw`: importing a textual-LLVM-IR payload
    // goes through translateLLVMIRToModule, which asserts the dialect is
    // available in the context (it carries the module's data layout).
    let dependentDialects = ["mlir::triton::xpu::TritonXPUDialect",
                             "mlir::DLTIDialect"];

   let options = [
        Option<"xpu_arch", "xpu_arch",
               "uint32_t", /*default*/"3",
               "XPU Architecture">,
        Option<"buffer_size", "buffer_size",
               "uint32_t", /*default*/"128",
               "Buffer Size of LM">,
        Option<"isUseMaskZero", "is-use-mask-zero",
               "bool", /*default*/"0",
               "Whether Use Mask Zero Method">,
        Option<"assertBarrier", "assert-barrier",
               "bool", /*default*/"0",
               "Keep the upstream cluster barrier after a tensor-condition "
               "tt.assert (diagnostics-ordering escape hatch; off by default "
               "because every XPU core folds the condition and traps on its "
               "own, so the barrier only serialises the cluster)">,
   ];
}

def AllocateXPUSharedMemory: Pass<"allocate-xpu-shared-memory", "mlir::ModuleOp"> {
    let summary = "Allocate shared memory for TritonXPU ops";
    let description = [{
      Attach allocation.offset and ttg.shared using XPU-specific scratch sizes.
    }];
    let constructor = "mlir::triton::createAllocateXPUSharedMemoryPass()";
    let dependentDialects = ["mlir::triton::xpu::TritonXPUDialect"];
}


#endif // TTX2LLVM_CONVERSION_PASSES
