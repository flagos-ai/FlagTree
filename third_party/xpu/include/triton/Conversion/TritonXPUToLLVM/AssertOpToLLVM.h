#ifndef TRITON_CONVERSION_TRITONXPU_TO_LLVM_ASSERTOP_H
#define TRITON_CONVERSION_TRITONXPU_TO_LLVM_ASSERTOP_H

#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"

namespace mlir::triton::xpu {
void populateAssertOpToLLVMPattern(LLVMTypeConverter &typeConverter,
                                   RewritePatternSet &patterns,
                                   const TargetInfoBase &targetInfo,
                                   PatternBenefit benefit, bool barrier);
} // namespace mlir::triton::xpu

#endif
