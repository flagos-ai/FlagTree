// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#ifndef EVAS_SUPPORT_LOWERINGUTILS_H
#define EVAS_SUPPORT_LOWERINGUTILS_H

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include <numeric>

namespace mlir::triton::evas {

// Convert !tt.ptr<T> to memref<*xT> across EVAS memory lowering passes.
class PtrToUnrankedMemrefConverter : public TypeConverter {
public:
  PtrToUnrankedMemrefConverter() {
    addConversion([](Type type) { return type; });
    addConversion([](triton::PointerType ptrType) {
      return UnrankedMemRefType::get(ptrType.getPointeeType(), 0);
    });
    auto materializeCast = [](OpBuilder &builder, Type resultType,
                              ValueRange inputs, Location loc) -> Value {
      return UnrealizedConversionCastOp::create(builder, loc, resultType,
                                                inputs)
          .getResult(0);
    };
    addTargetMaterialization(materializeCast);
    addSourceMaterialization(materializeCast);
  }
};

inline Value createEmptyTensor(OpBuilder &builder, Location loc,
                               RankedTensorType type) {
  return tensor::EmptyOp::create(builder, loc, type.getShape(),
                                 type.getElementType())
      .getResult();
}

inline Value createFilledTensor(OpBuilder &builder, Location loc,
                                RankedTensorType type, Value scalar) {
  Value empty = createEmptyTensor(builder, loc, type);
  return linalg::FillOp::create(builder, loc, ValueRange{scalar},
                                ValueRange{empty})
      .getResult(0);
}

inline Value flattenTensor(OpBuilder &builder, Location loc, Value tensor) {
  auto type = cast<RankedTensorType>(tensor.getType());
  if (type.getRank() <= 1)
    return tensor;
  ReassociationIndices dims(type.getRank());
  std::iota(dims.begin(), dims.end(), 0);
  auto flatType =
      RankedTensorType::get({type.getNumElements()}, type.getElementType());
  return tensor::CollapseShapeOp::create(builder, loc, flatType, tensor,
                                         ArrayRef<ReassociationIndices>{dims})
      .getResult();
}

inline Value restoreTensorShape(OpBuilder &builder, Location loc, Value tensor,
                                RankedTensorType targetType) {
  if (targetType.getRank() <= 1)
    return tensor;
  ReassociationIndices dims(targetType.getRank());
  std::iota(dims.begin(), dims.end(), 0);
  return tensor::ExpandShapeOp::create(builder, loc, targetType, tensor,
                                       ArrayRef<ReassociationIndices>{dims})
      .getResult();
}

} // namespace mlir::triton::evas

#endif // EVAS_SUPPORT_LOWERINGUTILS_H
