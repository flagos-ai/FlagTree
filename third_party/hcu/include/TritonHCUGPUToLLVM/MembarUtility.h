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

// A proved same-iteration WAR on disjoint slots in one async ring.
bool hasAlternatingSlotWAR(Operation *before, Operation *after);

// Private gfx936 diagnostic. Prove a narrowly shaped synchronous two-slot CF
// loop immediately before membar, synchronize its unique preheader, and return
// only its exact LocalLoad -> LocalStore WAR pairs. No global state or IR
// certificates survive this invocation. Unsupported CFGs return no pairs.
llvm::SmallVector<std::pair<Operation *, Operation *>>
prepareTwoSlotPrefetchWAR(ModuleOp mod);

// Private gfx936 read-first diagnostic. Prove the final two-root async CF
// queue's slot phases and mandatory publication barrier without mutating IR.
// Return only exact main-body LocalLoad -> BufferLoadToLocal WAR pairs;
// unsupported CFGs/aliases return no pairs. Call immediately before membar.
llvm::SmallVector<std::pair<Operation *, Operation *>>
prepareAsyncSlotPrefetchWAR(ModuleOp mod);
} // namespace mlir::triton::HCU

#endif
