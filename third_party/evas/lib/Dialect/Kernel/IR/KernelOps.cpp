// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#include "evas/Dialect/Kernel/IR/Kernel.h"

#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::kernel {
namespace {

ShapedType getShapedType(Value value) {
  return cast<ShapedType>(value.getType());
}

bool areCompatibleDimensions(int64_t lhs, int64_t rhs) {
  return lhs == rhs || ShapedType::isDynamic(lhs) || ShapedType::isDynamic(rhs);
}

LogicalResult verifyDimension(Operation *op, ShapedType input,
                              int64_t dimension) {
  if (dimension < 0 || dimension >= input.getRank())
    return op->emitOpError("dimension must be within the input rank");
  return success();
}

LogicalResult verifyMatchingShapes(Operation *op, ShapedType lhs,
                                   ShapedType rhs) {
  if (lhs.getRank() != rhs.getRank())
    return op->emitOpError("input and output ranks must match");
  for (auto [a, b] : llvm::zip(lhs.getShape(), rhs.getShape()))
    if (!areCompatibleDimensions(a, b))
      return op->emitOpError("input and output shapes must match");
  return success();
}

LogicalResult verifyMatchingElementTypes(Operation *op, ShapedType lhs,
                                         ShapedType rhs) {
  if (lhs.getElementType() != rhs.getElementType())
    return op->emitOpError("input and output element types must match");
  return success();
}

LogicalResult verifyIndexBuffer(Operation *op, ShapedType indices) {
  if (indices.getRank() != 1 || !isa<IntegerType>(indices.getElementType()))
    return op->emitOpError(
        "indices must be a rank-one integer tensor or memref");
  return success();
}

LogicalResult verifyIndexScratchBuffer(Operation *op, Value scratch,
                                       ShapedType indices) {
  if (!scratch)
    return success();
  if (failed(verifyMatchingShapes(op, getShapedType(scratch), indices)) ||
      failed(verifyMatchingElementTypes(op, getShapedType(scratch), indices)))
    return failure();
  return success();
}

LogicalResult verifyArgIndexReduction(Operation *op, Value input, Value output,
                                      ArrayRef<int64_t> dimensions) {
  auto source = getShapedType(input), destination = getShapedType(output);
  if (dimensions.empty())
    return op->emitOpError("requires at least one reduction dimension");
  llvm::SmallBitVector reduced(source.getRank());
  int64_t extent = 1;
  for (int64_t dimension : dimensions) {
    if (failed(verifyDimension(op, source, dimension)))
      return failure();
    if (reduced.test(dimension))
      return op->emitOpError("reduction dimensions must be unique");
    reduced.set(dimension);
    int64_t size = source.getDimSize(dimension);
    if (ShapedType::isDynamic(size) || size <= 0 ||
        llvm::MulOverflow(extent, size, extent))
      return op->emitOpError("requires a positive static reduction extent");
  }
  auto index = dyn_cast<IntegerType>(destination.getElementType());
  if (!index || !index.isUnsigned() ||
      !llvm::isUIntN(index.getWidth(), extent - 1))
    return op->emitOpError(
        "output needs unsigned indices wide enough for the reduction extent");
  SmallVector<int64_t> keep, drop;
  for (int64_t dim = 0; dim < source.getRank(); ++dim) {
    keep.push_back(reduced.test(dim) ? 1 : source.getDimSize(dim));
    if (!reduced.test(dim))
      drop.push_back(source.getDimSize(dim));
  }
  // EvoFC represents a fully reduced scalar by a singleton tensor.
  if (drop.empty())
    drop.push_back(1);
  auto matches = [&](ArrayRef<int64_t> expected) {
    return expected.size() == static_cast<size_t>(destination.getRank()) &&
           llvm::all_of(llvm::zip(expected, destination.getShape()),
                        [](auto dims) {
                          return areCompatibleDimensions(std::get<0>(dims),
                                                         std::get<1>(dims));
                        });
  };
  if (!matches(keep) && !matches(drop))
    return op->emitOpError(
        "output shape must preserve singleton reduction axes or drop them");
  return success();
}

} // namespace

LogicalResult TakeOp::verify() {
  auto input = getShapedType(getInput()), indices = getShapedType(getIndices()),
       output = getShapedType(getOutput());
  int64_t dim = getDimensionAttr().getInt();
  if (failed(verifyDimension(*this, input, dim)) ||
      failed(verifyIndexBuffer(*this, indices)) ||
      failed(verifyMatchingElementTypes(*this, input, output)) ||
      failed(verifyIndexScratchBuffer(*this, getTmpBuffer(), indices)))
    return failure();
  if (getIndicesDimAttr().getInt() != 1)
    return emitOpError("the EVAS frontend supports indices_dim=1");
  if (input.getRank() != output.getRank())
    return emitOpError("input and output ranks must match");
  for (int64_t axis = 0; axis < input.getRank(); ++axis) {
    int64_t expected =
        axis == dim ? indices.getDimSize(0) : input.getDimSize(axis);
    if (!areCompatibleDimensions(expected, output.getDimSize(axis)))
      return emitOpError(
          "output shape must replace the selected axis by the index count");
  }
  // Unstructured source views may describe only the base element. Their
  // shape is not the allocation capacity; runtime index bounds remain a
  // property of the original load/mask contract.
  return success();
}

LogicalResult EvScatterOp::verify() {
  auto indices = getShapedType(getIndices()),
       update = getShapedType(getUpdate()), output = getShapedType(getOutput());
  int64_t dim = getDimensionAttr().getInt();
  if (failed(verifyDimension(*this, output, dim)) ||
      failed(verifyIndexBuffer(*this, indices)) ||
      failed(verifyMatchingElementTypes(*this, update, output)) ||
      failed(verifyIndexScratchBuffer(*this, getTmpBuffer(), indices)))
    return failure();
  if (update.getRank() != output.getRank())
    return emitOpError("update and output ranks must match");
  for (int64_t axis = 0; axis < output.getRank(); ++axis) {
    int64_t expected =
        axis == dim ? indices.getDimSize(0) : output.getDimSize(axis);
    if (!areCompatibleDimensions(expected, update.getDimSize(axis)))
      return emitOpError(
          "update shape must replace the selected axis by the index count");
  }
  if (static_cast<bool>(getMask()) != static_cast<bool>(getFreeMm()))
    return emitOpError("mask and free_mm must be provided together");
  if (Value mask = getMask()) {
    auto type = getShapedType(mask);
    if (failed(verifyMatchingShapes(*this, type, indices)))
      return failure();
    if (!type.getElementType().isUnsignedInteger(8))
      return emitOpError("mask element type must be ui8");
    auto free = getShapedType(getFreeMm());
    if (free.getRank() != 1 || !free.getElementType().isUnsignedInteger(8))
      return emitOpError("free_mm must be a rank-one ui8 buffer");
    if (indices.hasStaticShape() && free.hasStaticShape()) {
      int64_t count = indices.getNumElements();
      int64_t bytes;
      if (llvm::MulOverflow(count, int64_t{16}, bytes) ||
          llvm::AddOverflow(bytes, int64_t{4}, bytes) ||
          free.getNumElements() < bytes)
        return emitOpError("free_mm needs at least 16 * index_count + 4 bytes");
    }
  }
  return success();
}

LogicalResult CastOp::verify() {
  auto input = getShapedType(getInput()), output = getShapedType(getOutput());
  if (!input.getElementType().isIntOrFloat() ||
      !output.getElementType().isIntOrFloat())
    return emitOpError("cast requires integer or floating-point elements");
  return verifyMatchingShapes(*this, input, output);
}

LogicalResult ArgmaxOp::verify() {
  return verifyArgIndexReduction(*this, getInput(), getOutput(),
                                 getDimensions());
}

LogicalResult ArgminOp::verify() {
  return verifyArgIndexReduction(*this, getInput(), getOutput(),
                                 getDimensions());
}

LogicalResult TopkOp::verify() {
  auto input = getShapedType(getInput()),
       values = getShapedType(getOutputVal());
  int64_t dim = getDimensionAttr().getInt(), k = getKAttr().getInt();
  if (failed(verifyDimension(*this, input, dim)) ||
      failed(verifyMatchingElementTypes(*this, input, values)))
    return failure();
  int64_t size = input.getDimSize(dim);
  if (ShapedType::isDynamic(size) || k <= 0 || k > size)
    return emitOpError(
        "k must be positive and no larger than the static input axis");
  if (input.getRank() != values.getRank())
    return emitOpError("input and values ranks must match");
  for (int64_t axis = 0; axis < input.getRank(); ++axis)
    if (!areCompatibleDimensions(values.getDimSize(axis),
                                 axis == dim ? k : input.getDimSize(axis)))
      return emitOpError("values shape must replace the selected axis by k");
  if (Value indices = getOutputIndex()) {
    auto type = getShapedType(indices);
    if (failed(verifyMatchingShapes(*this, values, type)))
      return failure();
    auto index = dyn_cast<IntegerType>(type.getElementType());
    if (!index || !index.isUnsigned() ||
        !llvm::isUIntN(index.getWidth(), size - 1))
      return emitOpError(
          "output indices must be unsigned and wide enough for the input axis");
  }
  return success();
}

LogicalResult CumsumOp::verify() {
  auto input = getShapedType(getInput()), output = getShapedType(getOutput());
  if (failed(verifyDimension(*this, input, getDimensionAttr().getInt())) ||
      failed(verifyMatchingShapes(*this, input, output)))
    return failure();
  return verifyMatchingElementTypes(*this, input, output);
}

} // namespace mlir::kernel

#define GET_OP_CLASSES
#include "evas/Dialect/Kernel/IR/KernelOps.cpp.inc"
