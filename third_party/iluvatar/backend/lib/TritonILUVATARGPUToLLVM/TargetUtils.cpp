#include "TritonILUVATARGPUToLLVM/TargetUtils.h"

namespace mlir::triton::ILUVATAR {

gpu::CorexGeneration deduceCorexGeneration(llvm::StringRef arch) {
  if (arch.starts_with("ivcore11"))
    return gpu::CorexGeneration::MR;
  if (arch.starts_with("ivcore20"))
    return gpu::CorexGeneration::QS;
  if (arch.starts_with("ivcore30"))
    return gpu::CorexGeneration::CQ;
  return gpu::CorexGeneration::Unknown;
}

} // namespace mlir::triton::ILUVATAR
