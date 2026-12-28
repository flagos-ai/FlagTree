#include "TritonHCUGPUToLLVM/MembarUtility.h"
#include "AsyncUtility.h"

namespace mlir::triton::HCU {
void prepareMembarAnalysis(ModuleOp mod, bool annotateAsyncLoads) {
  if (annotateAsyncLoads)
    annotateLocalLoadsSyncedViaAsyncWait(mod);
  addLocalBarrierAfterAmdGpuAsyncWait(mod);
}
} // namespace mlir::triton::HCU
