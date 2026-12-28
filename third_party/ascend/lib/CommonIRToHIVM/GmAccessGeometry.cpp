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

#include "ascend/include/CommonIRToHIVM/GmAccessGeometry.h"

#include "incubated/Conversion/TritonToStructuredIncubated/MaskAnalysis.h"
#include "incubated/Conversion/TritonToStructuredIncubated/PtrAnalysis.h"

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Block.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"

using namespace mlir;
using namespace mlir::triton;

namespace hivm = mlir::hivm;

namespace mlir {
namespace triton {
namespace commonir {

namespace {

/// Run a recovery step on a builder that writes into a detached block.
///
/// The incubated analyses materialize stride, offset and bound arithmetic as
/// they walk, so they cannot be asked a question without building something.
/// Running them aside keeps a refusal free of side effects: on success the ops
/// move in front of the caller's insertion point, where their operands already
/// dominate, and on failure the block is dropped with them.
template <typename BodyFn>
LogicalResult runRecovery(OpBuilder &builder, BodyFn body) {
  // The block stays detached and owns nothing but the ops built into it. Its
  // builder is constructed from the context rather than from the block, since a
  // block with no parent region cannot be asked for one.
  auto scratch = std::make_unique<Block>();
  OpBuilder scratchBuilder(builder.getContext());
  scratchBuilder.setInsertionPointToStart(scratch.get());
  if (failed(body(scratchBuilder)))
    return failure();

  SmallVector<Operation *> recovered;
  for (Operation &op : *scratch)
    recovered.push_back(&op);
  for (Operation *op : recovered) {
    op->remove();
    builder.insert(op);
  }
  return success();
}

bool isTensorOfPointer(Type ty) {
  auto rankedTy = dyn_cast<RankedTensorType>(ty);
  return rankedTy && isa<triton::PointerType>(rankedTy.getElementType());
}

/// The GM memref a pointer already stands on, if any.
///
/// Only a base reached through an existing one-to-one cast from a memref is
/// accepted. Materializing `tt.ptr -> memref` here is the direction that was
/// measured and rejected on the tensor-view path: nothing downstream resolves
/// it, so the cast stays live and TritonToLinalg reports it. Retyping the
/// kernel argument is what puts a real memref behind the pointer, and this
/// function is the consumer of that.
Value findGmBase(Value ptr) {
  auto cast = ptr.getDefiningOp<UnrealizedConversionCastOp>();
  if (!cast || cast->getNumOperands() != 1 || cast->getNumResults() != 1)
    return {};
  Value inner = cast->getOperand(0);
  if (!isa<BaseMemRefType>(inner.getType()))
    return {};
  return inner;
}

/// Teach the analysis about the casts that bridge a legalized memref argument
/// back to a pointer.
///
/// `initStateByPointer` accepts a bare block argument, an addptr, a bitcast or
/// an int_to_ptr, and nothing else -- an unrealized cast from a memref stops
/// the walk. Seeding knownPtrs with a state whose source is the cast result
/// means visitOperand takes its memoized path and never looks at the cast,
/// while leaving the recovered base pointing at something a memref can be found
/// behind.
void seedLegalizedBases(FunctionOpInterface fn,
                        TritonToStructuredIncubated::PtrAnalysis &analysis,
                        OpBuilder &builder, Location loc) {
  if (fn.getFunctionBody().empty())
    return;
  for (Operation &op : fn.getFunctionBody().front()) {
    auto cast = dyn_cast<UnrealizedConversionCastOp>(&op);
    if (!cast || cast->getNumOperands() != 1 || cast->getNumResults() != 1)
      continue;
    if (!isa<BaseMemRefType>(cast->getOperand(0).getType()))
      continue;
    Value result = cast->getResult(0);
    if (!isa<triton::PointerType>(result.getType()))
      continue;

    TritonToStructuredIncubated::PtrState state;
    state.updatePtrState({}, {}, result, builder.getIndexAttr(0), loc, builder);
    analysis.knownPtrs[result] = state;
  }
}

/// Normalize an OpFoldResult to index: a constant becomes an attribute so the
/// memref type and the reinterpret_cast's operands agree on what is static, and
/// a runtime value is cast from whatever integer width the pointer expression
/// used (tt.make_tensor_ptr carries i64 shapes and strides, addptr i32).
OpFoldResult asIndexOfr(OpBuilder &b, Location loc, OpFoldResult ofr) {
  if (!ofr)
    return b.getIndexAttr(0);
  if (auto c = getConstantIntValue(ofr))
    return b.getIndexAttr(*c);
  Value v = cast<Value>(ofr);
  if (!v.getType().isIndex())
    v = b.create<arith::IndexCastOp>(loc, b.getIndexType(), v);
  return OpFoldResult(v);
}

/// Fold `a * b` over OpFoldResults, materializing only what does not fold.
OpFoldResult mulOfr(OpBuilder &builder, Location loc, OpFoldResult a,
                    OpFoldResult b) {
  auto ca = getConstantIntValue(a);
  auto cb = getConstantIntValue(b);
  if (ca && cb)
    return builder.getIndexAttr(*ca * *cb);
  if (ca && *ca == 0)
    return builder.getIndexAttr(0);
  if (cb && *cb == 0)
    return builder.getIndexAttr(0);
  if (ca && *ca == 1)
    return b;
  if (cb && *cb == 1)
    return a;
  Value va = getValueOrCreateConstantIndexOp(builder, loc, a);
  Value vb = getValueOrCreateConstantIndexOp(builder, loc, b);
  return OpFoldResult(builder.create<arith::MulIOp>(loc, va, vb).getResult());
}

OpFoldResult addOfr(OpBuilder &builder, Location loc, OpFoldResult a,
                    OpFoldResult b) {
  auto ca = getConstantIntValue(a);
  auto cb = getConstantIntValue(b);
  if (ca && cb)
    return builder.getIndexAttr(*ca + *cb);
  if (ca && *ca == 0)
    return b;
  if (cb && *cb == 0)
    return a;
  Value va = getValueOrCreateConstantIndexOp(builder, loc, a);
  Value vb = getValueOrCreateConstantIndexOp(builder, loc, b);
  return OpFoldResult(builder.create<arith::AddIOp>(loc, va, vb).getResult());
}

/// Peel the tt.addptr chain off a recovered base, folding each element offset
/// into the tile's own.
///
/// A kernel that writes `Q + off_z * stride_qb` before building the block
/// pointer leaves that shift sitting on tt.make_tensor_ptr's base operand, and
/// the analysis records that operand as the source rather than splitting the
/// shift out. So the memref is one hop further back, and the shift has to be
/// added here or the tile reads the wrong batch.
///
/// The tensor-of-pointers path has already consumed its tt.addptr ops by the
/// time it gets here, so this is a no-op for it.
Value peelBaseShift(OpBuilder &b, Location loc, Value source,
                    GmAccessGeometry &geom) {
  Value current = source;
  while (auto addPtr = current.getDefiningOp<triton::AddPtrOp>()) {
    geom.offset = addOfr(b, loc, geom.offset,
                         asIndexOfr(b, loc, OpFoldResult(addPtr.getOffset())));
    current = addPtr.getPtr();
  }
  return current;
}

/// Fold whatever offset the base memref already carries into the tile's own.
///
/// A base forwarded into a helper arrives shifted: the caller did the
/// `K + off_z * stride_kb` part, and that shift lives in the layout's offset
/// field. `memref.reinterpret_cast` *replaces* that field rather than composing
/// with it, so a shift left in the layout would simply be dropped and the
/// helper would read the wrong rows. Read it back and add it here, once, where
/// every recovery path converges.
///
/// A kernel argument has the plain `memref<?xT, gm>` form with a static zero
/// offset, so this costs it nothing.
LogicalResult absorbBaseOffset(OpBuilder &b, Location loc,
                               GmAccessGeometry &geom) {
  auto memTy = dyn_cast<MemRefType>(geom.base.getType());
  if (!memTy)
    return success(); // unranked: no layout to carry an offset

  SmallVector<int64_t> strides;
  int64_t offset = 0;
  if (failed(memTy.getStridesAndOffset(strides, offset)))
    return failure();
  if (offset == 0)
    return success();

  OpFoldResult baseOffset;
  if (ShapedType::isDynamic(offset)) {
    auto metadata = b.create<memref::ExtractStridedMetadataOp>(loc, geom.base);
    baseOffset = metadata.getOffset();
  } else {
    baseOffset = b.getIndexAttr(offset);
  }
  geom.offset = addOfr(b, loc, geom.offset, baseOffset);
  return success();
}

OpFoldResult subOfr(OpBuilder &builder, Location loc, OpFoldResult a,
                    OpFoldResult b) {
  auto ca = getConstantIntValue(a);
  auto cb = getConstantIntValue(b);
  if (ca && cb)
    return builder.getIndexAttr(*ca - *cb);
  if (cb && *cb == 0)
    return a;
  Value va = getValueOrCreateConstantIndexOp(builder, loc, a);
  Value vb = getValueOrCreateConstantIndexOp(builder, loc, b);
  return OpFoldResult(builder.create<arith::SubIOp>(loc, va, vb).getResult());
}

/// Read a block pointer's PtrState as a dense tile geometry.
///
/// The field roles follow `PtrState::createMakeTensorPtrOp`: per logical
/// dimension, `stateInfo[d].stride` is the element stride, `dimOffsets[d]` the
/// start index and `sizes[d]` the block extent. The flat offset is the usual
/// inner product of start indices and strides. `order` only says which
/// dimension is minor, which a reinterpret_cast states for itself by carrying a
/// stride per dimension, so it is checked for arity and otherwise unused.
LogicalResult readBlockPtrState(const TritonToStructuredIncubated::PtrState &st,
                                ArrayRef<int64_t> tileShape,
                                OpBuilder &builder, Location loc,
                                GmAccessGeometry &geom) {
  size_t rank = st.sizes.size();
  if (rank != tileShape.size() || st.stateInfo.size() != rank ||
      st.dimOffsets.size() != rank || st.order.size() != rank)
    return failure();

  OpFoldResult offset = builder.getIndexAttr(0);
  for (size_t d = 0; d < rank; ++d) {
    auto extent = getConstantIntValue(st.sizes[d]);
    if (!extent || *extent != tileShape[d])
      return failure();
    OpFoldResult stride = asIndexOfr(builder, loc, st.stateInfo[d].stride);
    geom.sizes.push_back(builder.getIndexAttr(tileShape[d]));
    geom.strides.push_back(stride);
    offset = addOfr(
        builder, loc, offset,
        mulOfr(builder, loc, asIndexOfr(builder, loc, st.dimOffsets[d]),
               stride));
  }
  geom.offset = offset;
  return success();
}

/// Read a tensor-of-pointers PtrState as a dense tile geometry.
///
/// The surviving dimensions follow `PtrState::createAddPtrOp`: iterate
/// `permuteIds` and drop stride-0 dimensions. A dropped dimension is a
/// broadcast, which makes the access something other than a dense tile of this
/// rank, so the rank check below refuses it rather than silently reshaping.
LogicalResult readPtrTensorState(const TritonToStructuredIncubated::PtrState &st,
                                 ArrayRef<int64_t> tileShape,
                                 OpBuilder &builder, Location loc,
                                 GmAccessGeometry &geom) {
  if (st.permuteIds.size() != st.stateInfo.size())
    return failure();

  for (size_t id : st.permuteIds) {
    if (id >= st.stateInfo.size())
      return failure();
    const auto &info = st.stateInfo[id];
    auto stride = getConstantIntValue(info.stride);
    auto extent = getConstantIntValue(info.shape);
    // A stride-0 dimension is a broadcast: one element read across the whole
    // extent, which is not a dense tile. Dropping it is what makes the rank
    // check below refuse such an access.
    //
    // An extent of 1 is not a broadcast. One lane is addressed, so every stride
    // describes it equally, and a rank raised by tt.expand_dims on the pointer
    // tensor leaves exactly that: a unit dimension whose stride PtrAnalysis
    // never had to pick. Dropping it would refuse a dense tile for being thin.
    if (stride && *stride == 0 && !(extent && *extent == 1))
      continue;
    if (!extent)
      return failure();
    geom.sizes.push_back(builder.getIndexAttr(*extent));
    geom.strides.push_back(asIndexOfr(builder, loc, info.stride));
  }

  if (geom.sizes.size() != tileShape.size())
    return failure();
  for (size_t d = 0; d < tileShape.size(); ++d)
    if (*getConstantIntValue(geom.sizes[d]) != tileShape[d])
      return failure();

  geom.offset = asIndexOfr(builder, loc, st.offset);
  return success();
}


/// Flatten a per-dimension movement into one element offset: the inner product
/// of the deltas with the tile's strides. tt.advance states its deltas in
/// elements of each dimension, which is what the strides convert.
FailureOr<OpFoldResult> flatDelta(OpBuilder &b, Location loc, ValueRange deltas,
                                  ArrayRef<OpFoldResult> strides) {
  if (deltas.size() != strides.size())
    return failure();
  OpFoldResult flat = b.getIndexAttr(0);
  for (size_t d = 0; d < deltas.size(); ++d)
    flat = addOfr(b, loc, flat,
                  mulOfr(b, loc, asIndexOfr(b, loc, OpFoldResult(deltas[d])),
                         strides[d]));
  return flat;
}

LogicalResult recoverInto(Value ptr, ArrayRef<int64_t> tileShape, OpBuilder &b,
                          Location loc, FunctionOpInterface fn,
                          GmAccessGeometry &geom);

/// Recover the geometry of one pointer value, whatever form it arrives in.
LogicalResult recoverInto(Value ptr, ArrayRef<int64_t> tileShape, OpBuilder &b,
                          Location loc, FunctionOpInterface fn,
                          GmAccessGeometry &geom) {
  // A block argument is a loop-carried pointer, which has no geometry to read:
  // what trip k stands at is the loop's business, and reading it from outside
  // means assuming a closed form. The only one that exists is a fixed step per
  // trip, which a loop that advances under a condition does not have.
  //
  // So it is not guessed here. populateLoopGeometryPatterns runs before the
  // copies are lowered and turns the pointer recurrence into an offset
  // recurrence, after which each access carries its own tt.make_tensor_ptr and
  // this function sees that instead. Reaching here means that rewrite declined
  // -- it says why -- and the honest answer is that the address is unknown.
  if (isa<BlockArgument>(ptr))
    return failure();

  Operation *def = ptr.getDefiningOp();

  // A block pointer advanced outside a loop: one fixed step off its source.
  if (auto advance = dyn_cast<triton::AdvanceOp>(def)) {
    if (failed(recoverInto(advance.getPtr(), tileShape, b, loc, fn, geom)))
      return failure();
    auto delta = flatDelta(b, loc, advance.getOffsets(), geom.strides);
    if (failed(delta))
      return failure();
    geom.offset = addOfr(b, loc, geom.offset, *delta);
    return success();
  }

  TritonToStructuredIncubated::PtrAnalysis analysis;
  TritonToStructuredIncubated::PtrState state;
  if (fn)
    seedLegalizedBases(fn, analysis, b, loc);

  LogicalResult read = failure();
  if (auto makeTensorPtr = dyn_cast<triton::MakeTensorPtrOp>(def)) {
    // A block pointer never reaches PtrAnalysis::visitOperand -- that entry
    // point refuses tt.make_tensor_ptr on purpose -- so dispatch directly.
    if (succeeded(
            analysis.visitOperandMakeTensorPtr(makeTensorPtr, state, loc, b)))
      read = readBlockPtrState(state, tileShape, b, loc, geom);
  } else if (isTensorOfPointer(ptr.getType())) {
    if (succeeded(analysis.visitOperand(ptr, state, loc, b))) {
      // visitOperand leaves permuteIds empty; only the structured pass fills
      // it, by sorting dimensions on stride to pick a tts layout. A
      // reinterpret_cast carries a stride per dimension of its own, so the
      // identity order is what this path wants, and the extent check inside is
      // what rejects a state that does not describe this tile.
      state.generateOriginPermuteIds();
      read = readPtrTensorState(state, tileShape, b, loc, geom);
    }
  }
  if (failed(read))
    return failure();

  geom.base = findGmBase(peelBaseShift(b, loc, state.source, geom));
  if (!geom.base)
    return failure();
  return absorbBaseOffset(b, loc, geom);
}

} // namespace

FailureOr<GmAccessGeometry> recoverGmGeometry(Value ptr,
                                              ArrayRef<int64_t> tileShape,
                                              OpBuilder &builder,
                                              Location loc) {
  if (tileShape.empty())
    return failure();

  Operation *parent = builder.getInsertionBlock()->getParentOp();
  FunctionOpInterface fn =
      parent ? (isa<FunctionOpInterface>(parent)
                    ? cast<FunctionOpInterface>(parent)
                    : parent->getParentOfType<FunctionOpInterface>())
             : nullptr;

  GmAccessGeometry geom;
  if (failed(runRecovery(builder, [&](OpBuilder &b) {
        return recoverInto(ptr, tileShape, b, loc, fn, geom);
      })))
    return failure();
  return geom;
}

FailureOr<SmallVector<Value>> recoverMaskPrefix(Value mask,
                                                ArrayRef<int64_t> tileShape,
                                                OpBuilder &builder,
                                                Location loc) {
  SmallVector<Value> validLengths;
  auto recover = [&](OpBuilder &b) -> LogicalResult {
    TritonToStructuredIncubated::MaskState state;
    if (failed(state.parse(mask, loc, b)))
      return failure();
    if (state.stateInfo.size() != tileShape.size())
      return failure();

    for (size_t d = 0; d < tileShape.size(); ++d) {
      const auto &info = state.stateInfo[d];
      Value extent = b.create<arith::ConstantIndexOp>(loc, tileShape[d]);

      // A dimension the mask broadcasts over is unconstrained, so the whole
      // extent is valid.
      if (info.hasBroadCast) {
        validLengths.push_back(extent);
        continue;
      }

      // `shape` is the extent of the compared range, not the valid length; the
      // comparison bound lives in `rhs`, read against `currentType`. Only an
      // upper bound leaves a prefix: `i >= n` keeps a suffix, which a clipped
      // subview anchored at the origin cannot express, so it is refused.
      if (!info.compareTypeIsLess() || !info.rhs)
        return failure();

      // `offset` is where the compared range starts in the index space the
      // bound is written in, while the tile's own lanes always start at zero:
      // `tl.arange(0, BLOCK) + pid * BLOCK < n` has offset `pid * BLOCK`. So
      // the lane count that passes is `n - offset`, and ignoring the offset
      // would clip every block but the first to the wrong length.
      OpFoldResult length =
          subOfr(b, loc, asIndexOfr(b, loc, info.rhs),
                 asIndexOfr(b, loc, info.offset));
      Value clipped = getValueOrCreateConstantIndexOp(b, loc, length);
      Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
      clipped = b.create<arith::MinSIOp>(loc, clipped, extent);
      validLengths.push_back(b.create<arith::MaxSIOp>(loc, clipped, zero));
    }
    return success();
  };

  if (failed(runRecovery(builder, recover)))
    return failure();
  return validLengths;
}

Value emitGmTileView(OpBuilder &builder, Location loc,
                     const GmAccessGeometry &geom, ArrayRef<int64_t> tileShape,
                     Type elementType) {
  SmallVector<int64_t> staticStrides;
  for (OpFoldResult stride : geom.strides) {
    if (auto c = getConstantIntValue(stride))
      staticStrides.push_back(*c);
    else
      staticStrides.push_back(ShapedType::kDynamic);
  }

  auto layout = StridedLayoutAttr::get(builder.getContext(),
                                       ShapedType::kDynamic, staticStrides);
  auto gmSpace =
      hivm::AddressSpaceAttr::get(builder.getContext(), hivm::AddressSpace::GM);
  auto gmTy = MemRefType::get(tileShape, elementType, layout, gmSpace);

  return builder.create<memref::ReinterpretCastOp>(
      loc, gmTy, geom.base, geom.offset, geom.sizes, geom.strides);
}

} // namespace commonir
} // namespace triton
} // namespace mlir
