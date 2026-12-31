// MIT License
//
// Copyright (c) 2025 The FlagOS Contributors

#ifndef TRITON_METAX_COMMONIR_DOT_LAYOUT_PLANNER_H
#define TRITON_METAX_COMMONIR_DOT_LAYOUT_PLANNER_H

#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

#include <string>

namespace mlir::triton::metax {

inline bool isMixedFP8Dot(triton::DotOp dot) {
  Type a = dot.getA().getType().getElementType();
  Type b = dot.getB().getType().getElementType();
  return a != b && isa<Float8E4M3FNType, Float8E5M2Type>(a) &&
         isa<Float8E4M3FNType, Float8E5M2Type>(b);
}

inline unsigned getMinMmaElementsPerK(triton::DotOp dot,
                                      unsigned versionMinor) {
  Type elem = dot.getA().getType().getElementType();
  if (elem.isF32() && dot.getInputPrecision() == InputPrecision::TF32)
    return 2;
  if (elem.isF16() || elem.isBF16())
    return 4;
  if (elem.isSignlessInteger(8))
    return versionMinor >= 6 ? 8 : 4;
  if (isa<Float8E4M3FNType, Float8E5M2Type>(elem))
    return 8;
  return 1;
}

struct DotLayoutPlan {
  Attribute mma;
  Attribute operandA;
  Attribute operandB;
};

// Enumerate locally valid layouts, with the default first.
// Full-kernel compilation may still reject a candidate.
FailureOr<SmallVector<DotLayoutPlan>>
generateDotLayoutPlans(triton::DotOp dot, int computeCapability, int numWarps);

struct DotLayoutDomain {
  triton::DotOp dot;
  // <function>/dot/<index>. Each function numbers all dots in preorder from
  // zero, including fixed dots. Re-enumerate if the name or dot order changes.
  std::string dotId;
  SmallVector<DotLayoutPlan> plans;
};

// Skip mixed FP8 dots and dots with explicit dot-operand layouts on both A
// and B and an explicit MMA layout on the accumulator or result.
FailureOr<SmallVector<DotLayoutDomain>>
enumerateDotLayoutPlans(ModuleOp module, int computeCapability, int numWarps);

// Insert one selected plan per returned dotId into unencoded TTIR.
LogicalResult
insertDotLayoutHints(ModuleOp module,
                     const llvm::StringMap<DotLayoutPlan> &selection);

// Stable layout ID, independent of context and SSA names.
std::string getDotLayoutPlanId(const DotLayoutPlan &plan);
// Group plans by accumulator layout, ignoring operand transfer details.
std::string getDotLayoutProfileId(const DotLayoutPlan &plan);

} // namespace mlir::triton::metax

#endif // TRITON_METAX_COMMONIR_DOT_LAYOUT_PLANNER_H
