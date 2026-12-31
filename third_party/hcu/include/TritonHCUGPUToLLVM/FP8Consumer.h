#ifndef TRITON_THIRD_PARTY_HCU_INCLUDE_TRITONHCUGPUTOLLVM_FP8CONSUMER_H_
#define TRITON_THIRD_PARTY_HCU_INCLUDE_TRITONHCUGPUTOLLVM_FP8CONSUMER_H_

#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Instructions.h"

namespace mlir::triton::HCU {
namespace fp8 {
inline constexpr llvm::StringLiteral fp8Mmac =
    "llvm.hcu.mmac.f32.16x16x32.fp8.fp8";

// Keep the actual use edges, including different slices of the same load.
struct Fragment {
  llvm::LoadInst *load;
  llvm::SmallVector<llvm::CallInst *, 4> consumers;
};
struct IssueGroup {
  llvm::SmallVector<Fragment, 4> fragments;
  llvm::SmallVector<llvm::CallInst *, 16> mmacs;
};

llvm::SmallVector<IssueGroup, 4> planIssueGroups(llvm::BasicBlock &block);
} // namespace fp8

// Schedule only register consumption inside a proven LDS read window.
// No CTA handoff or producer operation is moved.
unsigned scheduleFP8Consumers(llvm::Function &fn);
} // namespace mlir::triton::HCU

#endif
