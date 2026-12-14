#include "TritonHCUGPUToLLVM/MembarUtility.h"
#include "AsyncUtility.h"
#include "PhysicalSharedRegions.h"
#include "triton/Analysis/Membar.h"

namespace mlir::triton::HCU {
namespace {
bool isLDSBarrierOp(Operation *op) {
  return isa<hcugpu::InitBarrierOp, hcugpu::ArriveBarrierOp,
             hcugpu::AsyncCopyMbarrierArriveOp, hcugpu::WaitBarrierOp>(op);
}
} // namespace

void prepareMembarAnalysis(ModuleOp mod, bool annotateAsyncLoads) {
  if (annotateAsyncLoads)
    annotateLocalLoadsSyncedViaAsyncWait(mod);
  addLocalBarrierAfterAmdGpuAsyncWait(mod);
}

void runMembarAnalysis(ModuleAllocation &allocation) {
  PhysicalSharedRegions sharedRegions(allocation.getModuleOp(), allocation);
  auto filter = [&](Operation *before, Operation *after) {
    // Waits publish their copies via barriers in the IR. A token alone cannot
    // prove that this particular copy has completed or that its slot is free.
    return (isLDSBarrierOp(before) && isLDSBarrierOp(after)) ||
           sharedRegions.disjoint(before, after);
  };
  ModuleMembarAnalysis analysis(&allocation, filter);
  analysis.run();
}
} // namespace mlir::triton::HCU
