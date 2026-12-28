// Copyright (c) 2026 Iluvatar CoreX. All rights reserved.
#ifndef TRITON_ILUVATAR_UTILITY_ASYNCWAIT_H
#define TRITON_ILUVATAR_UTILITY_ASYNCWAIT_H

#include "llvm/ADT/StringRef.h"

namespace mlir::triton::gpu::iluvatar {

// UpdateAsyncWaitCount has resolved num from commit groups to outstanding
// native SME instructions. Later passes must not reinterpret it as groups.
constexpr llvm::StringLiteral kG2SWaitCountAttrName = "ttg.iluvatar.g2sWaitCnt";

} // namespace mlir::triton::gpu::iluvatar

#endif
