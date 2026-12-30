#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/NewAnalysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/AllocateSharedMemoryUtility.h"
#include "triton/Conversion/TritonXPUToLLVM/Passes.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonXPU/IR/Dialect.h"

namespace mlir::triton {
#define GEN_PASS_DEF_ALLOCATEXPUSHAREDMEMORY
#include "triton/Conversion/TritonXPUToLLVM/Passes.h.inc"
} // namespace mlir::triton

using namespace mlir;

namespace {

unsigned getXPUAllocationAnalysisScratchSize(Operation *op) {
  if (auto reduceOp = dyn_cast<triton::xpu::ReduceOp>(op)) {
    return ReduceOpHelper(reduceOp).getXPUScratchSizeInBytes();
  }

  if (auto scanOp = dyn_cast<triton::xpu::ScanOp>(op)) {
    ScanLoweringHelper helper(scanOp);
    unsigned elems = helper.getScratchSizeInElemsXPU();
    unsigned bytesPerElem = 0;
    for (const auto &ty : scanOp.getElementTypes()) {
      bytesPerElem +=
          (getElementTypeOrSelf(ty).getIntOrFloatBitWidth() + 7u) / 8u;
    }
    unsigned carrySlots = scanOp.getLoopIndex() ? 1 : 0;
    return bytesPerElem * (2 * elems + carrySlots);
  }

  return triton::defaultAllocationAnalysisScratchSizeFn(op);
}

struct AllocateXPUSharedMemory
    : public triton::impl::AllocateXPUSharedMemoryBase<
          AllocateXPUSharedMemory> {
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    ModuleAllocation allocation(mod, getXPUAllocationAnalysisScratchSize);

    triton::gpu::attachAllocationSizeAndOffsetAttr(mod, allocation);
  }
};

} // namespace

namespace mlir::triton {

std::unique_ptr<OperationPass<ModuleOp>> createAllocateXPUSharedMemoryPass() {
  return std::make_unique<AllocateXPUSharedMemory>();
}

} // namespace mlir::triton
