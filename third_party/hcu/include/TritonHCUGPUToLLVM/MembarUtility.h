#ifndef TRITON_THIRD_PARTY_HCU_INCLUDE_TRITONHCUGPUTOLLVM_MEMBARUTILITY_H_
#define TRITON_THIRD_PARTY_HCU_INCLUDE_TRITONHCUGPUTOLLVM_MEMBARUTILITY_H_

#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <utility>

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

// Private gfx936 diagnostic. Prove a narrowly shaped synchronous two-slot CF
// loop immediately before membar, synchronize its unique preheader, and return
// only its exact LocalLoad -> LocalStore WAR pairs. No global state or IR
// certificates survive this invocation. Unsupported CFGs return no pairs.
llvm::SmallVector<std::pair<Operation *, Operation *>>
prepareTwoSlotPrefetchWAR(ModuleOp mod);

} // namespace mlir::triton::HCU

#endif
