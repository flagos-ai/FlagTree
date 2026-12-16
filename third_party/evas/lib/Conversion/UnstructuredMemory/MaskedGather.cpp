// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#include "evas/Conversion/UnstructuredMemory/MaskedGather.h"
#include "evas/Dialect/Kernel/IR/Kernel.h"
#include "evas/Support/LocalScalarBridge.h"
#include "evas/Support/LoweringUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace mlir::triton::evas {
Value createKernelTake(OpBuilder &builder, Location loc,
                       RankedTensorType resultType, Value input, Value indices,
                       int64_t dimension) {
  auto indexType = cast<RankedTensorType>(indices.getType());
  Value output = createEmptyTensor(builder, loc, resultType);
  Value temporary = createEmptyTensor(builder, loc, indexType);
  return builder
      .create<kernel::TakeOp>(loc, resultType, input, indices, output,
                              temporary, dimension)
      .getResult()[0];
}

Value createKernelWhere(OpBuilder &builder, Location loc, Value mask, Value yes,
                        Value no) {
  auto type = cast<RankedTensorType>(yes.getType());
  Value empty = createEmptyTensor(builder, loc, type);
  return builder
      .create<kernel::WhereOp>(loc, TypeRange{type}, ValueRange{mask, yes, no},
                               ValueRange{empty})
      ->getResult(0);
}

static Value signedWordIndices(OpBuilder &builder, Location loc,
                               Value indices) {
  // A signed i32-to-i64 cast is a lossless embedding. Redirect lanes in its
  // original word type instead of asking the SDK to select i64 values. A
  // genuine i64 input or a zero-extended u32 value must keep its wide type.
  Value word;
  if (auto cast = indices.getDefiningOp<kernel::CastOp>())
    word = cast.getInputs()[0];
  else if (auto extension = indices.getDefiningOp<arith::ExtSIOp>())
    // Byte-buffer views lower before arith casts become named SDK casts.
    word = extension.getIn();
  if (word) {
    auto source = dyn_cast<RankedTensorType>(word.getType());
    auto target = dyn_cast<RankedTensorType>(indices.getType());
    if (source && target && source.getShape() == target.getShape() &&
        source.getElementType().isSignlessInteger(32) &&
        target.getElementType().isSignlessInteger(64))
      return word;
  }
  // Gather lowering flattens multidimensional offsets before redirecting
  // disabled lanes. A collapse changes only shape, so it preserves the same
  // signed-word proof as the cast beneath it.
  if (auto collapse = indices.getDefiningOp<tensor::CollapseShapeOp>())
    if (Value source = signedWordIndices(builder, loc, collapse.getSrc()))
      return builder.create<tensor::CollapseShapeOp>(
          loc, source, collapse.getReassociationIndices());
  return {};
}

// Strip rank-flattening reshapes so multiple multidimensional gathers sharing
// the same original mask share one cache key even though each flattens it into
// a distinct tensor.collapse_shape SSA value.
static Value canonicalGatherMask(Value mask) {
  while (auto collapse = mask.getDefiningOp<tensor::CollapseShapeOp>())
    mask = collapse.getSrc();
  return mask;
}

// Verify same-block dominance explicitly before reusing cached mask values so
// dialect conversion can never introduce use-before-def or cross-branch uses.
static bool dominatesInsertionPoint(Value value, OpBuilder &builder) {
  Operation *def = value.getDefiningOp();
  Block *block = builder.getInsertionBlock();
  if (!def || !block || def->getBlock() != block)
    return false;
  auto ip = builder.getInsertionPoint();
  return ip == block->end() || def->isBeforeInBlock(&*ip);
}

MaskedGatherPlan prepareMaskedGather(OpBuilder &builder, Location loc,
                                     Value indices, Value mask,
                                     MaskedGatherMaskCache *maskCache) {
  if (Value source = signedWordIndices(builder, loc, indices))
    indices = source;
  auto type = cast<RankedTensorType>(indices.getType());
  Value selected;
  Value any;
  Block *block = builder.getInsertionBlock();
  std::pair<Block *, Value> cacheKey{block, canonicalGatherMask(mask)};
  if (maskCache && block) {
    auto it = maskCache->find(cacheKey);
    if (it != maskCache->end() &&
        dominatesInsertionPoint(it->second.selected, builder) &&
        dominatesInsertionPoint(it->second.anyActive, builder)) {
      selected = it->second.selected;
      any = it->second.anyActive;
    }
  }
  if (!selected || !any) {
    auto floatType = type.clone(builder.getF32Type());
    Value floatInit = createEmptyTensor(builder, loc, floatType);
    Value floatMask =
        builder
            .create<kernel::CastOp>(loc, TypeRange{floatType}, mask, floatInit)
            ->getResult(0);
    auto selectedType =
        RankedTensorType::get({1}, builder.getIntegerType(32, false));
    Value init = createEmptyTensor(builder, loc, selectedType);
    // Argmax only sees 0/1. No offset is converted through floating point.
    selected =
        builder
            .create<kernel::ArgmaxOp>(loc, TypeRange{selectedType}, floatMask,
                                      init, builder.getDenseI64ArrayAttr({0}))
            ->getResult(0);
    // Reduce the 0/1 flags directly: singleton MM gather can return zero on
    // repeated executions, and keeping that gather out of the control path also
    // avoids an unnecessary indexed transfer while offsets stay integer-only.
    Value expandedMask = builder.create<tensor::ExpandShapeOp>(
        loc,
        RankedTensorType::get({type.getNumElements(), 1}, builder.getF32Type()),
        floatMask, ArrayRef<ReassociationIndices>{{0, 1}});
    Value zero =
        builder.create<arith::ConstantOp>(loc, builder.getF32FloatAttr(0));
    Value sumInit = createFilledTensor(
        builder, loc, RankedTensorType::get({1}, builder.getF32Type()), zero);
    Value chosenMask =
        builder
            .create<linalg::ReduceOp>(
                loc, ValueRange{expandedMask}, ValueRange{sumInit},
                ArrayRef<int64_t>{0},
                [](OpBuilder &nested, Location loc, ValueRange args) {
                  Value sum =
                      nested.create<arith::AddFOp>(loc, args[0], args[1]);
                  nested.create<linalg::YieldOp>(loc, sum);
                })
            ->getResult(0);
    any = createLocalScalarReadViaMM(builder, loc, chosenMask,
                                     builder.getI1Type(),
                                     "__evas_read_mask_predicate");
    if (maskCache && block)
      (*maskCache)[cacheKey] = MaskedGatherMaskInfo{selected, any};
  }
  Value chosen = createKernelTake(
      builder, loc, RankedTensorType::get({1}, type.getElementType()), indices,
      selected, 0);
  auto scalarType = RankedTensorType::get({}, type.getElementType());
  Value scalar = builder.create<tensor::CollapseShapeOp>(
      loc, scalarType, chosen, SmallVector<ReassociationIndices>{});
  Value empty = createEmptyTensor(builder, loc, type);
  Value safe = builder
                   .create<linalg::BroadcastOp>(
                       loc, scalar, empty, builder.getDenseI64ArrayAttr({0}))
                   ->getResult(0);
  return {any, createKernelWhere(builder, loc, mask, indices, safe)};
}
} // namespace mlir::triton::evas
