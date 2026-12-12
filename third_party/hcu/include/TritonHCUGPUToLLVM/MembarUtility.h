#ifndef TRITON_THIRD_PARTY_HCU_INCLUDE_TRITONHCUGPUTOLLVM_MEMBARUTILITY_H_
#define TRITON_THIRD_PARTY_HCU_INCLUDE_TRITONHCUGPUTOLLVM_MEMBARUTILITY_H_

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/SmallVector.h"
#include <optional>
#include <utility>

namespace mlir {
class ModuleAllocation;
}

namespace mlir::triton::HCU {

// Ignore only async-copy RAW dependencies covered by AsyncWait; retain WAR
// dependencies because the next copy may overwrite a tile still being read.
// The pipeline does not provide an unconditional two-buffer guarantee.
bool membarFilter(Operation *op1, Operation *op2);
} // namespace mlir::triton::HCU

#endif
