#ifndef TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_TRITONILUVATARGPUTOLLVM_UTILITY_H_
#define TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_TRITONILUVATARGPUTOLLVM_UTILITY_H_

#include "triton/Conversion/TritonGPUToLLVM/Utility.h"

namespace mlir::LLVM::ILUVATAR {

// Called only by SME consumers. Creates a dominating value on first use and
// finds it in the scope's entry block thereafter. All IR changes go through the
// caller's rewriter, so dialect-conversion rollback also rolls back creation.
Value getOrCreateUniformWarpId(RewriterBase &rewriter);

inline Value genReadFirstLane(OpBuilder &rewriter, Value v) {
  assert(v.getType().isInteger(32) && "readfirstlane requires an i32 value");
  return LLVM::createLLVMIntrinsicCallOp(rewriter, v.getLoc(),
                                         "llvm.bi.readfirstlane",
                                         rewriter.getI32Type(), v)
      .getResult(0);
}

} // namespace mlir::LLVM::ILUVATAR

#endif // TRITON_THIRD_PARTY_ILUVATAR_INCLUDE_TRITONILUVATARGPUTOLLVM_UTILITY_H_
