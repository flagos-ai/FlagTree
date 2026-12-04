#ifndef TRITON_THIRD_PARTY_HCU_INCLUDE_TRITONHCUGPUTOLLVM_MEMBARUTILITY_H_
#define TRITON_THIRD_PARTY_HCU_INCLUDE_TRITONHCUGPUTOLLVM_MEMBARUTILITY_H_

#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace mlir {
class ModuleAllocation;
}

namespace mlir::triton::HCU {
class PhysicalSharedRegions;

// Publish completed async copies before analyzing dependencies between
// accesses.
void prepareMembarAnalysis(ModuleOp mod, bool annotateAsyncLoads);

// Run the backend's barrier insertion for the supplied allocation analysis.
void runMembarAnalysis(ModuleAllocation &allocation);
void runMembarAnalysis(
    ModuleAllocation &allocation, const PhysicalSharedRegions &sharedRegions,
    llvm::function_ref<bool(Operation *, Operation *)> additionalFilter = {});
} // namespace mlir::triton::HCU

#endif
