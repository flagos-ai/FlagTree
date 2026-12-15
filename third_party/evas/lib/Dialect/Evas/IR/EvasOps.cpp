// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#include "evas/Dialect/Evas/IR/Evas.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/Support/MathExtras.h"

#define GET_OP_CLASSES
#include "evas/Dialect/Evas/IR/EvasOps.cpp.inc"

namespace mlir::triton::evas {

//-- TopkOp

// Result shape is the input shape with `dimension` narrowed to `k`.
static SmallVector<int64_t> getTopkResultShape(RankedTensorType inputTy,
                                               int64_t k, int64_t dimension) {
  SmallVector<int64_t> shape(inputTy.getShape());
  shape[dimension] = k;
  return shape;
}

void TopkOp::build(OpBuilder &builder, OperationState &state, Value input,
                   int64_t k, int64_t dimension, bool largest,
                   Type indexElementType) {
  auto inputTy = cast<RankedTensorType>(input.getType());
  assert(dimension >= 0 && dimension < inputTy.getRank() &&
         "evas.topk dimension out of range");
  assert(k > 0 && k <= inputTy.getDimSize(dimension) && "evas.topk invalid k");

  SmallVector<int64_t> shape = getTopkResultShape(inputTy, k, dimension);
  build(builder, state, RankedTensorType::get(shape, inputTy.getElementType()),
        RankedTensorType::get(shape, indexElementType), input,
        builder.getI64IntegerAttr(k), builder.getI64IntegerAttr(dimension),
        builder.getBoolAttr(largest));
}

LogicalResult TopkOp::verify() {
  RankedTensorType inputTy = getInput().getType();
  RankedTensorType valuesTy = getValues().getType();
  RankedTensorType indicesTy = getIndices().getType();

  if (!inputTy.hasStaticShape())
    return emitOpError("requires a static input shape");
  if (!indicesTy.getElementType().isSignlessInteger(32))
    return emitOpError("indices element type must be signless i32");

  // Read through the attributes rather than getDimension()/getK(), whose
  // generated return type is unsigned and would wrap a negative literal.
  int64_t dimension = getDimensionAttr().getInt();
  if (dimension < 0 || dimension >= inputTy.getRank())
    return emitOpError("dimension ")
           << dimension << " is out of range for input rank "
           << inputTy.getRank();

  int64_t k = getKAttr().getInt();
  int64_t dimSize = inputTy.getDimSize(dimension);
  if (k <= 0 || k > dimSize)
    return emitOpError("k must be in [1, ")
           << dimSize << "] for dimension " << dimension << ", but got " << k;
  if (!llvm::isIntN(32, dimSize - 1))
    return emitOpError("input axis exceeds the signed i32 index range");
  // Triton tensor shapes are powers of two, so a non-power-of-two k would make
  // the results illegal TTIR tensors. EvoFC's kernel.topk does not check this.
  if (!llvm::isPowerOf2_64(k))
    return emitOpError("k must be a power of two, but got ") << k;

  if (valuesTy.getElementType() != inputTy.getElementType())
    return emitOpError("values element type must match the input (")
           << inputTy.getElementType() << "), but got "
           << valuesTy.getElementType();

  SmallVector<int64_t> expected = getTopkResultShape(inputTy, k, dimension);
  if (valuesTy.getShape() != ArrayRef<int64_t>(expected))
    return emitOpError("values type must be ")
           << RankedTensorType::get(expected, valuesTy.getElementType())
           << ", but got " << valuesTy;
  if (indicesTy.getShape() != ArrayRef<int64_t>(expected))
    return emitOpError("indices type must be ")
           << RankedTensorType::get(expected, indicesTy.getElementType())
           << ", but got " << indicesTy;

  return success();
}

} // namespace mlir::triton::evas
