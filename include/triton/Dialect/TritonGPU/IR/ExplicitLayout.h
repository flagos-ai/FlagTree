/*
 * Copyright 2025-     FlagOS Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#ifndef TRITON_DIALECT_TRITONGPU_IR_EXPLICIT_LAYOUT_H_
#define TRITON_DIALECT_TRITONGPU_IR_EXPLICIT_LAYOUT_H_

#include "mlir/IR/Operation.h"
#include "llvm/ADT/Twine.h"

#if defined(__TLE__) || defined(__ILUVATAR_TLE__)
#include "mlir/IR/BuiltinTypes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#endif

namespace mlir {

#if defined(__TLE__) || defined(__ILUVATAR_TLE__)

// Keep the origin on the access as layout passes may fold pointer conversions.
inline constexpr llvm::StringLiteral kTleInferredDotPointerAttr =
    "tle.inferred_dot_pointer";

inline bool usesCudaLayoutHints(Operation *op) {
  auto module = op->getParentOfType<ModuleOp>();
  auto target =
      module ? module->getAttrOfType<StringAttr>(triton::gpu::AttrTargetName)
             : nullptr;
  return target && target.strref().starts_with("cuda:");
}

inline std::string getTleExplicitResultAttrName(unsigned index) {
  return (llvm::Twine("tle.explicit_encoding.") + llvm::Twine(index)).str();
}

inline std::string getTleInferredEncodingAttrName(unsigned index) {
  return (llvm::Twine("tle.inferred_encoding.") + llvm::Twine(index)).str();
}

// Inferred layouts follow the tensor type when a pass rewrites the result.
// A user request records the target encoding independently of the type.
inline Attribute getTleLayoutHint(Value value) {
  auto result = dyn_cast<OpResult>(value);
  if (!result)
    return {};
  auto *op = result.getOwner();
  unsigned index = result.getResultNumber();
  if (Attribute encoding = op->getAttr(getTleExplicitResultAttrName(index)))
    return encoding;
  if (op->hasAttr(getTleInferredEncodingAttrName(index)))
    if (auto type = dyn_cast<RankedTensorType>(result.getType()))
      return type.getEncoding();
  return {};
}

inline void setTleInferredResultEncoding(OpResult result) {
  auto *op = result.getOwner();
  op->setAttr(getTleInferredEncodingAttrName(result.getResultNumber()),
              UnitAttr::get(op->getContext()));
}

#endif

// Explicit layout constraints are carried by operation attributes regardless
// of which backend or TLE frontend produced the IR. Layout-changing rewrites
// must preserve these constraints even when no TLE dialect is registered.
inline bool hasTleExplicitEncoding(Operation *op) {
  if (op->hasAttr("tle.explicit_memory_encoding"))
    return true;
  for (unsigned index = 0; index < op->getNumResults(); ++index) {
    if (op->hasAttr(
            (llvm::Twine("tle.explicit_encoding.") + llvm::Twine(index)).str()))
      return true;
  }
  return false;
}

} // namespace mlir

#endif // TRITON_DIALECT_TRITONGPU_IR_EXPLICIT_LAYOUT_H_
