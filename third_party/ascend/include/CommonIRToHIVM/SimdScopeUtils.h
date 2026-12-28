//===- SimdScopeUtils.h - Shared SIMD scope identification ------*- C++ -*-===//
//
// Shared helpers between the Ascend driver (has_simd_scope) and the
// CommonIRToHIVM SIMD scope lowering. Keeping the marker check in one place
// prevents the two from drifting on attribute names or required pairs.
//
//===----------------------------------------------------------------------===//

#ifndef TRITON_ASCEND_COMMONIRTOHIVM_SIMD_SCOPE_UTILS_H
#define TRITON_ASCEND_COMMONIRTOHIVM_SIMD_SCOPE_UTILS_H

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include <cstdint>

namespace mlir::triton::simd_scope {

/// Total bits of one SIMD vector register (hivm::util::VL_BITS).
constexpr int64_t kVectorRegisterBits = 2048;

/// True when `op` is a scope.scope carrying the frontend's SIMD marker pair.
inline bool isSimdScope(scope::ScopeOp op) {
  auto core = op->getAttrOfType<hivm::TCoreTypeAttr>("hivm.tcore_type");
  auto mode = op->getAttrOfType<hivm::VFModeAttr>("hivm.vf_mode");
  return core && core.getTcoretype() == hivm::TCoreType::VECTOR && mode &&
         mode.getValue() == hivm::VFMode::SIMD;
}

} // namespace mlir::triton::simd_scope

#endif // TRITON_ASCEND_COMMONIRTOHIVM_SIMD_SCOPE_UTILS_H
