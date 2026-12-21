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

#include "tle/dialect/include/Analysis/SmemReadOrder.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "tle/dialect/include/Transforms/Passes.h"
#include "tle/dialect/include/Transforms/TransformAttrs.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <optional>

namespace mlir::triton::tle {

#define GEN_PASS_DEF_TRITONTLEOPTIMIZELOCALPOINTERLOADS
#include "tle/dialect/include/Transforms/Passes.h.inc"

namespace {

namespace ttg = mlir::triton::gpu;

// Address space of a tt.ptr of shared memory, for the pointers of
// tle.local_pointers.
constexpr int kSharedMemoryAddressSpace = 3;

struct RematerializedValue {
  Value value;
  bool usesLocalPointerLoad = false;
};

struct RematerializationCacheEntry {
  Value source;
  Type targetType;
  RematerializedValue rematerialized;
};

struct RematerializationState {
  SmallVector<RematerializationCacheEntry> cache;
  // Re-issue a local pointer load only within its block and with nothing in
  // between that may write its buffer (keep-smem-read-order). The analysis
  // that tells which ops may write it is made for the module the pass runs on.
  bool keepSmemReadOrder = false;
  SmemReadOrderAnalysis *smemReadOrder = nullptr;
};

static Value stripConvertLayouts(Value value) {
  Value current = value;
  while (auto cvt = current.getDefiningOp<ttg::ConvertLayoutOp>())
    current = cvt.getSrc();
  return current;
}

static Value stripIndexValueWrappers(Value value) {
  Value current = value;
  while (true) {
    if (auto cvt = current.getDefiningOp<ttg::ConvertLayoutOp>()) {
      current = cvt.getSrc();
      continue;
    }
    if (auto ext = current.getDefiningOp<arith::ExtSIOp>()) {
      current = ext.getIn();
      continue;
    }
    if (auto ext = current.getDefiningOp<arith::ExtUIOp>()) {
      current = ext.getIn();
      continue;
    }
    if (auto trunc = current.getDefiningOp<arith::TruncIOp>()) {
      current = trunc.getIn();
      continue;
    }
    if (auto cast = current.getDefiningOp<arith::IndexCastOp>()) {
      current = cast.getIn();
      continue;
    }
    break;
  }
  return current;
}

static std::optional<int64_t> getConstantIntLike(Value value) {
  Value current = stripIndexValueWrappers(value);
  if (auto splat = current.getDefiningOp<triton::SplatOp>())
    return getConstantIntLike(splat.getSrc());
  if (auto cst = current.getDefiningOp<arith::ConstantOp>()) {
    if (auto dense = dyn_cast<DenseIntElementsAttr>(cst.getValue())) {
      if (dense.isSplat())
        return dense.getSplatValue<APInt>().getSExtValue();
    }
  }
  if (auto cst = current.getDefiningOp<arith::ConstantIntOp>())
    return cst.value();
  if (auto cst = current.getDefiningOp<arith::ConstantIndexOp>())
    return cst.value();
  return std::nullopt;
}

static bool matchRangeWithStaticOffset(Value value, int64_t extent,
                                       int64_t &offset) {
  Value current = stripIndexValueWrappers(value);
  if (auto range = current.getDefiningOp<triton::MakeRangeOp>()) {
    offset = range.getStart();
    return range.getEnd() - range.getStart() == extent;
  }

  auto add = current.getDefiningOp<arith::AddIOp>();
  if (!add)
    return false;

  auto tryMatch = [&](Value lhs, Value rhs) -> bool {
    Value lhsStripped = stripIndexValueWrappers(lhs);
    auto range = lhsStripped.getDefiningOp<triton::MakeRangeOp>();
    if (!range)
      return false;
    std::optional<int64_t> cst = getConstantIntLike(rhs);
    if (!cst)
      return false;
    offset = range.getStart() + *cst;
    return range.getEnd() - range.getStart() == extent;
  };

  return tryMatch(add.getLhs(), add.getRhs()) ||
         tryMatch(add.getRhs(), add.getLhs());
}

static bool matchFullIndexTensorForAxis(Value index, size_t axis,
                                        ArrayRef<int64_t> shape,
                                        int64_t &offset) {
  auto indexTy = dyn_cast<RankedTensorType>(index.getType());
  if (!indexTy || !indexTy.getElementType().isInteger())
    return false;
  if (indexTy.getShape() != shape)
    return false;

  Value current = stripIndexValueWrappers(index);
  if (shape.size() == 1)
    return matchRangeWithStaticOffset(current, shape.front(), offset);

  auto bcast = current.getDefiningOp<triton::BroadcastOp>();
  if (!bcast)
    return false;

  auto bcastSrcTy = dyn_cast<RankedTensorType>(bcast.getSrc().getType());
  if (!bcastSrcTy || bcastSrcTy.getRank() != static_cast<int64_t>(shape.size()))
    return false;
  for (auto [dim, dimSize] : llvm::enumerate(shape)) {
    const int64_t expected = dim == axis ? dimSize : 1;
    if (bcastSrcTy.getShape()[dim] != expected)
      return false;
  }

  current = stripIndexValueWrappers(bcast.getSrc());
  while (auto expand = current.getDefiningOp<triton::ExpandDimsOp>())
    current = stripIndexValueWrappers(expand.getSrc());

  auto rangeTy = dyn_cast<RankedTensorType>(current.getType());
  if (!rangeTy || rangeTy.getRank() != 1)
    return false;
  if (rangeTy.getShape()[0] != shape[axis])
    return false;

  return matchRangeWithStaticOffset(current, shape[axis], offset);
}

struct StaticSubviewMatch {
  Value baseMemDesc;
  SmallVector<int32_t> offsets;
  RankedTensorType valueType;
};

static std::optional<StaticSubviewMatch>
matchStaticSubviewMemDesc(triton::LoadOp load) {
  if (load.getMask() || load.getOther())
    return std::nullopt;
  if (load.getIsVolatile())
    return std::nullopt;
  if (load.getCache() != triton::CacheModifier::NONE ||
      load.getEvict() != triton::EvictionPolicy::NORMAL)
    return std::nullopt;

  auto loadTy = dyn_cast<RankedTensorType>(load.getType());
  if (!loadTy)
    return std::nullopt;

  Value ptr = stripConvertLayouts(load.getPtr());
  auto localPointers = ptr.getDefiningOp<tle::LocalPointersOp>();
  if (!localPointers)
    return std::nullopt;

  auto ptrTy = dyn_cast<RankedTensorType>(localPointers.getResult().getType());
  if (!ptrTy)
    return std::nullopt;

  auto memDescTy = dyn_cast<ttg::MemDescType>(localPointers.getSrc().getType());
  if (!memDescTy)
    return std::nullopt;

  auto memDescShape = memDescTy.getShape();
  if (loadTy.getShape() != ptrTy.getShape())
    return std::nullopt;
  if (loadTy.getElementType() != memDescTy.getElementType())
    return std::nullopt;

  SmallVector<int32_t> offsets(memDescTy.getRank(), 0);
  auto indices = localPointers.getIndices();
  if (indices.empty()) {
    if (loadTy.getShape() == memDescShape)
      return StaticSubviewMatch{localPointers.getSrc(), std::move(offsets),
                                loadTy};
    return std::nullopt;
  }
  if (indices.size() != memDescShape.size())
    return std::nullopt;

  for (auto [axis, index] : llvm::enumerate(indices)) {
    int64_t offset = 0;
    if (!matchFullIndexTensorForAxis(index, axis, loadTy.getShape(), offset))
      return std::nullopt;
    if (offset < 0 || offset + loadTy.getShape()[axis] > memDescShape[axis])
      return std::nullopt;
    // memdesc_subslice can split only at a result-tile boundary. Arbitrary
    // valid local_ptr offsets must retain the elementwise load instead.
    if (offset & (loadTy.getShape()[axis] - 1))
      return std::nullopt;
    offsets[axis] = static_cast<int32_t>(offset);
  }

  return StaticSubviewMatch{localPointers.getSrc(), std::move(offsets), loadTy};
}

static Value createSubviewForLoad(OpBuilder &builder, Location loc,
                                  StaticSubviewMatch match) {
  auto memDescTy = cast<ttg::MemDescType>(match.baseMemDesc.getType());
  bool isFullView =
      llvm::equal(match.valueType.getShape(), memDescTy.getShape()) &&
      llvm::all_of(match.offsets, [](int32_t offset) { return offset == 0; });
  if (isFullView)
    return match.baseMemDesc;

  auto subTy = ttg::MemDescType::get(
      match.valueType.getShape(), match.valueType.getElementType(),
      memDescTy.getEncoding(), memDescTy.getMemorySpace(),
      memDescTy.getMutableMemory(), memDescTy.getAllocShape());
  return ttg::MemDescSubsliceOp::create(builder, loc, subTy, match.baseMemDesc,
                                        match.offsets);
}

static RankedTensorType cloneWithElementAndEncoding(RankedTensorType type,
                                                    Type elementType,
                                                    Attribute encoding) {
  return RankedTensorType::get(type.getShape(), elementType, encoding);
}

static std::optional<RematerializedValue>
findCachedRematerialization(Value source, Type targetType,
                            ArrayRef<RematerializationCacheEntry> cache) {
  for (const RematerializationCacheEntry &entry : llvm::reverse(cache)) {
    if (entry.source == source && entry.targetType == targetType)
      return entry.rematerialized;
  }
  return std::nullopt;
}

static void cacheRematerialization(
    Value source, Type targetType, RematerializedValue rematerialized,
    llvm::SmallVectorImpl<RematerializationCacheEntry> &cache) {
  cache.push_back({source, targetType, rematerialized});
}

static std::optional<RematerializedValue>
rematerializeForLayout(Value value, RankedTensorType targetTy,
                       OpBuilder &builder, RematerializationState &state,
                       unsigned depth = 0);

static std::optional<RematerializedValue>
rematerializeConstant(arith::ConstantOp constant, RankedTensorType targetTy,
                      OpBuilder &builder) {
  auto sourceTy = dyn_cast<RankedTensorType>(constant.getType());
  if (!sourceTy || sourceTy.getShape() != targetTy.getShape() ||
      sourceTy.getElementType() != targetTy.getElementType())
    return std::nullopt;

  auto splat = dyn_cast<SplatElementsAttr>(constant.getValue());
  if (!splat)
    return std::nullopt;

  auto newAttr =
      SplatElementsAttr::get(targetTy, splat.getSplatValue<Attribute>());
  Value newConstant =
      builder.create<arith::ConstantOp>(constant.getLoc(), targetTy, newAttr);
  return RematerializedValue{newConstant, false};
}

static std::optional<RematerializedValue>
rematerializeMakeRange(triton::MakeRangeOp range, RankedTensorType targetTy,
                       OpBuilder &builder) {
  auto sourceTy = dyn_cast<RankedTensorType>(range.getType());
  if (!sourceTy || sourceTy.getShape() != targetTy.getShape() ||
      sourceTy.getElementType() != targetTy.getElementType())
    return std::nullopt;
  if (!targetTy.getElementType().isInteger(32) || targetTy.getRank() != 1)
    return std::nullopt;

  Value newRange = builder
                       .create<triton::MakeRangeOp>(
                           range.getLoc(), targetTy,
                           static_cast<uint32_t>(range.getStartAttr().getInt()),
                           static_cast<uint32_t>(range.getEndAttr().getInt()))
                       .getResult();
  return RematerializedValue{newRange, false};
}

static std::optional<RematerializedValue>
rematerializeSplat(triton::SplatOp splat, RankedTensorType targetTy,
                   OpBuilder &builder) {
  auto sourceTy = dyn_cast<RankedTensorType>(splat.getType());
  if (!sourceTy || sourceTy.getShape() != targetTy.getShape() ||
      sourceTy.getElementType() != targetTy.getElementType())
    return std::nullopt;

  Value newSplat =
      builder.create<triton::SplatOp>(splat.getLoc(), targetTy, splat.getSrc());
  return RematerializedValue{newSplat, false};
}

static std::optional<RematerializedValue>
rematerializeBroadcast(triton::BroadcastOp broadcast, RankedTensorType targetTy,
                       OpBuilder &builder, RematerializationState &state,
                       unsigned depth) {
  auto sourceResultTy = dyn_cast<RankedTensorType>(broadcast.getType());
  auto sourceInputTy = dyn_cast<RankedTensorType>(broadcast.getSrc().getType());
  if (!sourceResultTy || !sourceInputTy ||
      sourceResultTy.getShape() != targetTy.getShape() ||
      sourceResultTy.getElementType() != targetTy.getElementType())
    return std::nullopt;

  auto targetInputTy = RankedTensorType::get(sourceInputTy.getShape(),
                                             sourceInputTy.getElementType(),
                                             targetTy.getEncoding());
  auto input = rematerializeForLayout(broadcast.getSrc(), targetInputTy,
                                      builder, state, depth + 1);
  if (!input)
    return std::nullopt;

  Value newBroadcast = builder
                           .create<triton::BroadcastOp>(broadcast.getLoc(),
                                                        targetTy, input->value)
                           .getResult();
  return RematerializedValue{newBroadcast, input->usesLocalPointerLoad};
}

static std::optional<RematerializedValue>
rematerializeExpandDims(triton::ExpandDimsOp expand, RankedTensorType targetTy,
                        OpBuilder &builder, RematerializationState &state,
                        unsigned depth) {
  auto sourceResultTy = dyn_cast<RankedTensorType>(expand.getType());
  auto sourceInputTy = dyn_cast<RankedTensorType>(expand.getSrc().getType());
  if (!sourceResultTy || !sourceInputTy ||
      sourceResultTy.getShape() != targetTy.getShape() ||
      sourceResultTy.getElementType() != targetTy.getElementType())
    return std::nullopt;

  unsigned axis = expand.getAxis();
  if (axis >= static_cast<unsigned>(targetTy.getRank()))
    return std::nullopt;
  auto targetEncoding =
      dyn_cast_or_null<ttg::DistributedEncodingTrait>(targetTy.getEncoding());
  if (!targetEncoding)
    return std::nullopt;
  Attribute inputEncoding =
      ttg::SliceEncodingAttr::get(builder.getContext(), axis, targetEncoding);
  auto targetInputTy = RankedTensorType::get(
      sourceInputTy.getShape(), sourceInputTy.getElementType(), inputEncoding);
  auto input = rematerializeForLayout(expand.getSrc(), targetInputTy, builder,
                                      state, depth + 1);
  if (!input)
    return std::nullopt;

  Value newExpand =
      builder
          .create<triton::ExpandDimsOp>(expand.getLoc(), targetTy, input->value,
                                        expand.getAxisAttr())
          .getResult();
  return RematerializedValue{newExpand, input->usesLocalPointerLoad};
}

static std::optional<RematerializedValue>
rematerializeLocalPointerLoad(triton::LoadOp load, RankedTensorType targetTy,
                              OpBuilder &builder, RematerializationState &state,
                              unsigned depth) {
  if (load.getMask() || load.getOther())
    return std::nullopt;
  if (!load.getBoundaryCheck().empty() || load.getPadding())
    return std::nullopt;
  if (load.getIsVolatile())
    return std::nullopt;
  if (load.getCache() != triton::CacheModifier::NONE ||
      load.getEvict() != triton::EvictionPolicy::NORMAL)
    return std::nullopt;

  auto sourceTy = dyn_cast<RankedTensorType>(load.getType());
  if (!sourceTy || sourceTy.getShape() != targetTy.getShape() ||
      sourceTy.getElementType() != targetTy.getElementType())
    return std::nullopt;

  Value ptr = stripConvertLayouts(load.getPtr());
  auto localPointers = ptr.getDefiningOp<tle::LocalPointersOp>();
  if (!localPointers)
    return std::nullopt;

  auto memDescTy = dyn_cast<ttg::MemDescType>(localPointers.getSrc().getType());
  if (!memDescTy || memDescTy.getElementType() != targetTy.getElementType())
    return std::nullopt;

  // The load is re-issued at the conversion: it stays in its block, with
  // nothing in between that may write the buffer it reads (an op whose
  // effects are unknown counts as a write).
  if (state.keepSmemReadOrder) {
    Block *insertBlock = builder.getInsertionBlock();
    if (!insertBlock || insertBlock != load->getBlock())
      return std::nullopt;
    SmemRead read = getSmemRead(localPointers.getSrc());
    // The load reads the part of its descriptor that its indices name, when
    // they are a static window of it; otherwise all of it.
    if (read.window)
      if (auto match = matchStaticSubviewMemDesc(load))
        narrowSmemWindow(*read.window, match->offsets,
                         match->valueType.getShape());
    for (Operation *op = load->getNextNode();
         op && op != &*builder.getInsertionPoint(); op = op->getNextNode())
      if (state.smemReadOrder->mayWriteReadBuffer(op, read))
        return std::nullopt;
  }

  SmallVector<Value> indices;
  indices.reserve(localPointers.getIndices().size());
  for (Value index : localPointers.getIndices()) {
    auto indexTy = dyn_cast<RankedTensorType>(index.getType());
    if (!indexTy || indexTy.getShape() != sourceTy.getShape() ||
        !indexTy.getElementType().isInteger())
      return std::nullopt;

    auto targetIndexTy = RankedTensorType::get(
        targetTy.getShape(), indexTy.getElementType(), targetTy.getEncoding());
    auto rematerializedIndex =
        rematerializeForLayout(index, targetIndexTy, builder, state, depth + 1);
    if (!rematerializedIndex || rematerializedIndex->usesLocalPointerLoad)
      return std::nullopt;
    indices.push_back(rematerializedIndex->value);
  }

  Type ptrElementTy = triton::PointerType::get(targetTy.getElementType(),
                                               kSharedMemoryAddressSpace);
  auto targetPtrTy = RankedTensorType::get(targetTy.getShape(), ptrElementTy,
                                           targetTy.getEncoding());
  auto newLocalPointers = builder.create<tle::LocalPointersOp>(
      localPointers.getLoc(), targetPtrTy, localPointers.getSrc(), indices);
  for (NamedAttribute attr : localPointers->getAttrs())
    newLocalPointers->setAttr(attr.getName(), attr.getValue());

  Value newLoad = builder
                      .create<triton::LoadOp>(
                          load.getLoc(), newLocalPointers.getResult(),
                          load.getCache(), load.getEvict(),
                          load.getIsVolatile(), load.getFlagtreeHintsAttr())
                      .getResult();
  return RematerializedValue{newLoad, true};
}

template <typename OpTy>
static std::optional<RematerializedValue>
rematerializeSameTypeBinary(OpTy op, RankedTensorType targetTy,
                            OpBuilder &builder, RematerializationState &state,
                            unsigned depth) {
  auto sourceTy = dyn_cast<RankedTensorType>(op.getType());
  if (!sourceTy || sourceTy.getShape() != targetTy.getShape() ||
      sourceTy.getElementType() != targetTy.getElementType())
    return std::nullopt;

  auto lhs =
      rematerializeForLayout(op.getLhs(), targetTy, builder, state, depth + 1);
  auto rhs =
      rematerializeForLayout(op.getRhs(), targetTy, builder, state, depth + 1);
  if (!lhs || !rhs)
    return std::nullopt;

  Value result =
      builder.create<OpTy>(op.getLoc(), targetTy, lhs->value, rhs->value)
          .getResult();
  return RematerializedValue{result, lhs->usesLocalPointerLoad ||
                                         rhs->usesLocalPointerLoad};
}

static std::optional<RematerializedValue>
rematerializeForLayout(Value value, RankedTensorType targetTy,
                       OpBuilder &builder, RematerializationState &state,
                       unsigned depth) {
  if (depth > 32)
    return std::nullopt;

  if (value.getType() == targetTy)
    return RematerializedValue{value, false};

  if (auto cached = findCachedRematerialization(value, targetTy, state.cache))
    return cached;

  auto sourceTy = dyn_cast<RankedTensorType>(value.getType());
  if (!sourceTy || sourceTy.getShape() != targetTy.getShape())
    return std::nullopt;

  Operation *def = value.getDefiningOp();
  if (!def)
    return std::nullopt;

  std::optional<RematerializedValue> rematerialized;
  if (auto constant = dyn_cast<arith::ConstantOp>(def)) {
    rematerialized = rematerializeConstant(constant, targetTy, builder);
  } else if (auto convert = dyn_cast<ttg::ConvertLayoutOp>(def)) {
    rematerialized = rematerializeForLayout(convert.getSrc(), targetTy, builder,
                                            state, depth + 1);
  } else if (auto range = dyn_cast<triton::MakeRangeOp>(def)) {
    rematerialized = rematerializeMakeRange(range, targetTy, builder);
  } else if (auto splat = dyn_cast<triton::SplatOp>(def)) {
    rematerialized = rematerializeSplat(splat, targetTy, builder);
  } else if (auto broadcast = dyn_cast<triton::BroadcastOp>(def)) {
    rematerialized =
        rematerializeBroadcast(broadcast, targetTy, builder, state, depth);
  } else if (auto expand = dyn_cast<triton::ExpandDimsOp>(def)) {
    rematerialized =
        rematerializeExpandDims(expand, targetTy, builder, state, depth);
  } else if (auto load = dyn_cast<triton::LoadOp>(def)) {
    rematerialized =
        rematerializeLocalPointerLoad(load, targetTy, builder, state, depth);
  } else if (auto addPtr = dyn_cast<triton::AddPtrOp>(def)) {
    auto offsetTy = dyn_cast<RankedTensorType>(addPtr.getOffset().getType());
    auto sourceResultTy = dyn_cast<RankedTensorType>(addPtr.getType());
    if (offsetTy && sourceResultTy &&
        sourceResultTy.getShape() == targetTy.getShape() &&
        sourceResultTy.getElementType() == targetTy.getElementType()) {
      auto targetOffsetTy =
          RankedTensorType::get(targetTy.getShape(), offsetTy.getElementType(),
                                targetTy.getEncoding());
      auto ptr = rematerializeForLayout(addPtr.getPtr(), targetTy, builder,
                                        state, depth + 1);
      auto offset = rematerializeForLayout(addPtr.getOffset(), targetOffsetTy,
                                           builder, state, depth + 1);
      if (ptr && offset) {
        Value result = builder
                           .create<triton::AddPtrOp>(addPtr.getLoc(), targetTy,
                                                     ptr->value, offset->value)
                           .getResult();
        rematerialized = RematerializedValue{
            result, ptr->usesLocalPointerLoad || offset->usesLocalPointerLoad};
      }
    }
  } else if (auto cmp = dyn_cast<arith::CmpIOp>(def)) {
    if (targetTy.getElementType().isInteger(1)) {
      auto lhsTy = cloneWithElementAndEncoding(
          targetTy,
          cast<RankedTensorType>(cmp.getLhs().getType()).getElementType(),
          targetTy.getEncoding());
      auto rhsTy = cloneWithElementAndEncoding(
          targetTy,
          cast<RankedTensorType>(cmp.getRhs().getType()).getElementType(),
          targetTy.getEncoding());
      auto lhs = rematerializeForLayout(cmp.getLhs(), lhsTy, builder, state,
                                        depth + 1);
      auto rhs = rematerializeForLayout(cmp.getRhs(), rhsTy, builder, state,
                                        depth + 1);
      if (lhs && rhs) {
        Value result =
            builder
                .create<arith::CmpIOp>(cmp.getLoc(), cmp.getPredicate(),
                                       lhs->value, rhs->value)
                .getResult();
        rematerialized = RematerializedValue{
            result, lhs->usesLocalPointerLoad || rhs->usesLocalPointerLoad};
      }
    }
  } else if (auto select = dyn_cast<arith::SelectOp>(def)) {
    if (sourceTy.getElementType() == targetTy.getElementType()) {
      auto condTy = cloneWithElementAndEncoding(targetTy, builder.getI1Type(),
                                                targetTy.getEncoding());
      auto cond = rematerializeForLayout(select.getCondition(), condTy, builder,
                                         state, depth + 1);
      auto trueValue = rematerializeForLayout(select.getTrueValue(), targetTy,
                                              builder, state, depth + 1);
      auto falseValue = rematerializeForLayout(select.getFalseValue(), targetTy,
                                               builder, state, depth + 1);
      if (cond && trueValue && falseValue) {
        Value result =
            builder
                .create<arith::SelectOp>(select.getLoc(), targetTy, cond->value,
                                         trueValue->value, falseValue->value)
                .getResult();
        rematerialized =
            RematerializedValue{result, cond->usesLocalPointerLoad ||
                                            trueValue->usesLocalPointerLoad ||
                                            falseValue->usesLocalPointerLoad};
      }
    }
  } else if (auto ext = dyn_cast<arith::ExtSIOp>(def)) {
    auto inTy = cloneWithElementAndEncoding(
        targetTy,
        cast<RankedTensorType>(ext.getIn().getType()).getElementType(),
        targetTy.getEncoding());
    auto in =
        rematerializeForLayout(ext.getIn(), inTy, builder, state, depth + 1);
    if (in) {
      Value result =
          builder.create<arith::ExtSIOp>(ext.getLoc(), targetTy, in->value)
              .getResult();
      rematerialized = RematerializedValue{result, in->usesLocalPointerLoad};
    }
  } else if (auto ext = dyn_cast<arith::ExtUIOp>(def)) {
    auto inTy = cloneWithElementAndEncoding(
        targetTy,
        cast<RankedTensorType>(ext.getIn().getType()).getElementType(),
        targetTy.getEncoding());
    auto in =
        rematerializeForLayout(ext.getIn(), inTy, builder, state, depth + 1);
    if (in) {
      Value result =
          builder.create<arith::ExtUIOp>(ext.getLoc(), targetTy, in->value)
              .getResult();
      rematerialized = RematerializedValue{result, in->usesLocalPointerLoad};
    }
  } else if (auto trunc = dyn_cast<arith::TruncIOp>(def)) {
    auto inTy = cloneWithElementAndEncoding(
        targetTy,
        cast<RankedTensorType>(trunc.getIn().getType()).getElementType(),
        targetTy.getEncoding());
    auto in =
        rematerializeForLayout(trunc.getIn(), inTy, builder, state, depth + 1);
    if (in) {
      Value result =
          builder.create<arith::TruncIOp>(trunc.getLoc(), targetTy, in->value)
              .getResult();
      rematerialized = RematerializedValue{result, in->usesLocalPointerLoad};
    }
  } else if (auto add = dyn_cast<arith::AddIOp>(def)) {
    rematerialized =
        rematerializeSameTypeBinary(add, targetTy, builder, state, depth);
  } else if (auto sub = dyn_cast<arith::SubIOp>(def)) {
    rematerialized =
        rematerializeSameTypeBinary(sub, targetTy, builder, state, depth);
  } else if (auto mul = dyn_cast<arith::MulIOp>(def)) {
    rematerialized =
        rematerializeSameTypeBinary(mul, targetTy, builder, state, depth);
  } else if (auto andOp = dyn_cast<arith::AndIOp>(def)) {
    rematerialized =
        rematerializeSameTypeBinary(andOp, targetTy, builder, state, depth);
  } else if (auto orOp = dyn_cast<arith::OrIOp>(def)) {
    rematerialized =
        rematerializeSameTypeBinary(orOp, targetTy, builder, state, depth);
  } else if (auto xorOp = dyn_cast<arith::XOrIOp>(def)) {
    rematerialized =
        rematerializeSameTypeBinary(xorOp, targetTy, builder, state, depth);
  }

  if (!rematerialized)
    return std::nullopt;
  cacheRematerialization(value, targetTy, *rematerialized, state.cache);
  return rematerialized;
}

// A conversion the rematerialization cannot reach from the conversion itself
// because a shared-memory barrier stands between the load it rebuilds and the
// conversion: the barrier may write anything, so the write test stops there.
// Such a barrier only orders the buffers of the local pointers, and the ops the
// load would move past write none of the buffer it reads. Re-issue the load
// just before the first such barrier and check the shortened interval as the
// first attempt does, so that the value is not held in registers from the load
// up to the conversion. The barrier stays where it is: the load does not cross
// it.
static std::optional<RematerializedValue>
rematerializeBeforeSharedBarrier(ttg::ConvertLayoutOp convert,
                                 RankedTensorType targetTy,
                                 SmemReadOrderAnalysis &smemReadOrder) {
  auto load =
      stripConvertLayouts(convert.getSrc()).getDefiningOp<triton::LoadOp>();
  if (!load || load->getBlock() != convert->getBlock())
    return std::nullopt;

  for (Operation *op = load->getNextNode(); op && op != convert;
       op = op->getNextNode()) {
    if (!isa<mlir::gpu::BarrierOp>(op) ||
        !op->hasAttr(kTleSharedOnlyBarrierAttr))
      continue;
    // No barrier after this one can succeed where this one fails: its
    // interval holds everything this one holds, the barrier itself included.
    OpBuilder builder(op);
    RematerializationState state;
    state.keepSmemReadOrder = true;
    state.smemReadOrder = &smemReadOrder;
    return rematerializeLocalPointerLoad(load, targetTy, builder, state, 0);
  }
  return std::nullopt;
}

static bool isLocalPointerLoad(triton::LoadOp load) {
  if (!load || load.getIsVolatile() || load.getMask() || load.getOther())
    return false;
  return stripConvertLayouts(load.getPtr())
             .getDefiningOp<tle::LocalPointersOp>() != nullptr;
}

static bool isDeadRematerializableOp(Operation *op) {
  if (!op || !op->use_empty())
    return false;
  if (auto load = dyn_cast<triton::LoadOp>(op))
    return isLocalPointerLoad(load);
  return isa<tle::LocalPointersOp, ttg::ConvertLayoutOp, triton::MakeRangeOp,
             triton::SplatOp, triton::BroadcastOp, triton::ExpandDimsOp,
             triton::AddPtrOp, arith::ConstantOp, arith::CmpIOp,
             arith::SelectOp, arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
             arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::AndIOp,
             arith::OrIOp, arith::XOrIOp>(op);
}

static void eraseDeadRematerializableOps(ModuleOp module) {
  while (true) {
    SmallVector<Operation *> deadOps;
    module.walk([&](Operation *op) {
      if (isDeadRematerializableOp(op))
        deadOps.push_back(op);
    });
    if (deadOps.empty())
      return;
    for (Operation *op : deadOps)
      op->erase();
  }
}

class OptimizeLocalPointerLoadsPass
    : public impl::TritonTleOptimizeLocalPointerLoadsBase<
          OptimizeLocalPointerLoadsPass> {
public:
  using impl::TritonTleOptimizeLocalPointerLoadsBase<
      OptimizeLocalPointerLoadsPass>::TritonTleOptimizeLocalPointerLoadsBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();

    struct ConvertRewriteItem {
      ttg::ConvertLayoutOp convert;
      Value source;
      RematerializedValue replacement;
    };
    struct RewriteItem {
      triton::LoadOp load;
      StaticSubviewMatch match;
    };
    SmallVector<ConvertRewriteItem> convertRewrites;
    SmallVector<RewriteItem> rewrites;
    SmemReadOrderAnalysis smemReadOrder(module);

    module.walk([&](ttg::ConvertLayoutOp convert) {
      auto targetTy = dyn_cast<RankedTensorType>(convert.getType());
      auto sourceTy = dyn_cast<RankedTensorType>(convert.getSrc().getType());
      if (!targetTy || !sourceTy || targetTy.getShape() != sourceTy.getShape())
        return;

      OpBuilder builder(convert);
      RematerializationState state;
      state.keepSmemReadOrder = keepSmemReadOrder;
      state.smemReadOrder = &smemReadOrder;
      auto rematerialized =
          rematerializeForLayout(convert.getSrc(), targetTy, builder, state);
      if (!rematerialized && state.keepSmemReadOrder)
        rematerialized =
            rematerializeBeforeSharedBarrier(convert, targetTy, smemReadOrder);
      if (!rematerialized || !rematerialized->usesLocalPointerLoad)
        return;
      convertRewrites.push_back(
          {convert, convert.getSrc(), std::move(*rematerialized)});
    });

    for (ConvertRewriteItem &item : convertRewrites) {
      if (!item.convert || !item.replacement.value)
        continue;
      item.convert.replaceAllUsesWith(item.replacement.value);
      item.convert.erase();
    }
    eraseDeadRematerializableOps(module);

    module.walk([&](triton::LoadOp load) {
      if (auto match = matchStaticSubviewMemDesc(load))
        rewrites.push_back({load, std::move(*match)});
    });

    for (RewriteItem &item : rewrites) {
      if (!item.load || !item.match.baseMemDesc)
        continue;
      OpBuilder builder(item.load);
      Value memDesc = createSubviewForLoad(builder, item.load.getLoc(),
                                           std::move(item.match));
      auto localLoad = builder.create<ttg::LocalLoadOp>(
          item.load.getLoc(), item.load.getType(), memDesc);
      item.load.replaceAllUsesWith(localLoad.getResult());
      item.load.erase();
    }
  }
};

} // namespace
} // namespace mlir::triton::tle
