/**
 * Copyright 2024-2026 Enflame. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *  http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <algorithm>
#include <optional>
#include <utility>

#include "Conversion/TritonToGCU/TritonToGCUPass.h"

#include "Utils.h"

#include "ConstantUtil.h"

#include "Analysis/MaskAnalysis.h"
#include "Analysis/OpFoldResultUtils.h"
#include "Analysis/PtrAnalysis.h"
#include "Dialect/TritonGCU/IR/TritonGCUDialect.h"
#include "Dialect/TritonGCU/IR/TritonGCUTypes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"

#include "Utils/TritonVersionCompat.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#define DEBUG_TYPE "triton-loadstore-to-dma"

namespace mlir {
#define GEN_PASS_DEF_CONVERTTRITONLOADSTORETOGCUDMAPASS
#include "Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::triton;

namespace {

struct ConvertTritonLoadStoreToDmaPass
    : public mlir::impl::ConvertTritonLoadStoreToGCUDmaPassBase<
          ConvertTritonLoadStoreToDmaPass> {
  using Base::Base;

  void runOnOperation() override;

  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<arith::ArithDialect, memref::MemRefDialect, scf::SCFDialect,
                triton::TritonDialect, mlir::triton::gcu::TritonGCUDialect>();
  }
};

// Contiguous row-gather → DTE fold
struct ContiguousRowGather {
  struct Match {
    triton::AddPtrOp gatherPtr;
    triton::StoreOp store;
    triton::LoadOp gatherLoad, rowLoad;
    Value srcPtr, dstBase, idxPtr, idxRowBase, dstRowBase, cols, bound;
    IntegerAttr srcStride, dstStride;
    int64_t nRows = 0, width = 0;
  };

  static FailureOr<Match> match(triton::AddPtrOp gatherPtr);
  static void rewrite(Match &m, PatternRewriter &rewriter);

private:
  struct TilePtr {
    Value base;
    Value rowTerm;
    IntegerAttr stride;
    Value cols;
    int64_t nRows = 0, width = 0;
  };

  static FailureOr<Value> matchRowOff(Value v, int64_t n);
  static FailureOr<std::pair<IntegerAttr, Value>> matchStrideMul(Value offset);
  static FailureOr<TilePtr> matchTilePtr(Value ptr, int64_t expectRows = -1,
                                         int64_t expectWidth = -1);
  static FailureOr<Value> matchPrefixBound(Value mask, int64_t nRows);
  static FailureOr<Value> matchRowBase(Value rowTerm, int64_t nRows);
  static FailureOr<std::pair<Value, Value>> matchIdxPtr(triton::LoadOp rowLoad,
                                                        int64_t nRows);
  static triton::LoadOp uniqueLoad(Value ptr);
  static triton::StoreOp uniqueStoreOf(triton::LoadOp load);
  static FailureOr<Value> mergeBounds(ArrayRef<FailureOr<Value>> bounds);

  static Value buildRowPtr(OpBuilder &b, Location loc, RankedTensorType ty,
                           Value base, Value cols);
  static void eraseDeadChain(PatternRewriter &rewriter, Value v);
  static void eraseOpAndDeadOperands(PatternRewriter &rewriter, Operation *op);
  static void emitRow(OpBuilder &ob, Location loc, Match &m, Value absIdx,
                      Value absDst, Value cols, RankedTensorType rowPtrTy,
                      RankedTensorType dstRowPtrTy, Value srcStride,
                      Value dstStride);
};

FailureOr<Value> ContiguousRowGather::matchRowOff(Value v, int64_t n) {
  auto isRange = [&](Value x) {
    Value r = gcu::getMakeRangeOrNull(x);
    if (!r)
      return false;
    auto mr = r.getDefiningOp<triton::MakeRangeOp>();
    return mr && mr.getStartAttr().getInt() == 0 &&
           static_cast<int64_t>(mr.getEndAttr().getInt()) == n;
  };
  v = gcu::stripLayoutCasts(v);
  if (isRange(v))
    return Value{};
  auto add = v.getDefiningOp<arith::AddIOp>();
  if (!add)
    return failure();
  Value a = gcu::stripLayoutCasts(add.getLhs()),
        b = gcu::stripLayoutCasts(add.getRhs());
  Value side = isRange(a) ? b : (isRange(b) ? a : Value{});
  auto splat =
      side ? gcu::stripLayoutCasts(side).getDefiningOp<triton::SplatOp>()
           : nullptr;
  if (!splat || isa<RankedTensorType>(splat.getSrc().getType()))
    return failure();
  return splat.getSrc();
}

FailureOr<std::pair<IntegerAttr, Value>>
ContiguousRowGather::matchStrideMul(Value offset) {
  auto mul = offset.getDefiningOp<arith::MulIOp>();
  if (!mul)
    return failure();
  IntegerAttr stride = gcu::getConstInt(mul.getLhs());
  Value row = mul.getRhs();
  if (!stride) {
    stride = gcu::getConstInt(mul.getRhs());
    row = mul.getLhs();
  }
  if (!stride)
    return failure();
  return std::pair<IntegerAttr, Value>{stride, gcu::stripLayoutCasts(row)};
}

// match base[rows, None] * stride + cols[None, :] kernel pattern
FailureOr<ContiguousRowGather::TilePtr>
ContiguousRowGather::matchTilePtr(Value ptr, int64_t expectRows,
                                  int64_t expectWidth) {
  auto outer = ptr.getDefiningOp<triton::AddPtrOp>();
  Value cols = outer ? gcu::getMakeRangeOrNull(outer.getOffset()) : Value{};
  auto outTy = outer ? dyn_cast<RankedTensorType>(outer.getType()) : nullptr;
  if (!outer || !cols || !outTy || outTy.getRank() != 2 ||
      outTy.getShape()[0] < 1 || outTy.getShape()[1] < 1)
    return failure();
  int64_t nRows = outTy.getShape()[0], width = outTy.getShape()[1];
  if ((expectRows >= 0 && nRows != expectRows) ||
      (expectWidth >= 0 && width != expectWidth))
    return failure();

  Value inner = outer.getPtr();
  if (auto b = inner.getDefiningOp<triton::BroadcastOp>()) {
    auto baseTy = dyn_cast<RankedTensorType>(b.getSrc().getType());
    if (!baseTy || baseTy.getRank() != 2 || baseTy.getShape()[1] != 1 ||
        baseTy.getShape()[0] != nRows)
      return failure();
    inner = b.getSrc();
  } else if (nRows == 1) {
    auto s = inner.getDefiningOp<triton::SplatOp>();
    if (!s || !isa<triton::PointerType>(s.getSrc().getType()))
      return failure();
    inner = s.getSrc();
  } else {
    return failure();
  }

  if (nRows == 1 && isa<triton::PointerType>(inner.getType()) &&
      !inner.getDefiningOp<triton::AddPtrOp>()) {
    auto stride =
        IntegerAttr::get(IntegerType::get(ptr.getContext(), 32), /*value=*/1);
    return TilePtr{inner, /*rowTerm=*/Value{}, stride, cols, nRows, width};
  }

  auto baseAdd = inner.getDefiningOp<triton::AddPtrOp>();
  if (!baseAdd)
    return failure();
  Value base = gcu::getScalarPtr(baseAdd.getPtr());
  auto scaled = matchStrideMul(baseAdd.getOffset());
  if (!isa<triton::PointerType>(base.getType()) || failed(scaled))
    return failure();
  return TilePtr{base, scaled->second, scaled->first, cols, nRows, width};
}

FailureOr<Value> ContiguousRowGather::matchPrefixBound(Value mask,
                                                       int64_t nRows) {
  if (!mask)
    return Value();
  Value m = gcu::peelThroughSplat(mask);
  if (auto ia = gcu::getConstInt(m))
    return ia.getInt() ? Value() : FailureOr<Value>(failure());
  auto cmp = m.getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt)
    return failure();
  if (!isa<RankedTensorType>(cmp.getResult().getType())) {
    if (nRows != 1)
      return failure();
    return cmp.getRhs();
  }
  if (failed(matchRowOff(gcu::stripLayoutCasts(cmp.getLhs()), nRows)))
    return failure();
  auto splat =
      gcu::stripLayoutCasts(cmp.getRhs()).getDefiningOp<triton::SplatOp>();
  if (!splat || isa<RankedTensorType>(splat.getSrc().getType()))
    return failure();
  return splat.getSrc();
}

FailureOr<Value> ContiguousRowGather::matchRowBase(Value rowTerm,
                                                   int64_t nRows) {
  if (!rowTerm) {
    if (nRows == 1)
      return Value();
    return failure();
  }
  auto ty = dyn_cast<RankedTensorType>(rowTerm.getType());
  if (!ty || ty.getRank() != 1 || ty.getShape()[0] != nRows)
    return failure();
  return matchRowOff(rowTerm, nRows);
}

FailureOr<std::pair<Value, Value>>
ContiguousRowGather::matchIdxPtr(triton::LoadOp rowLoad, int64_t nRows) {
  Value ptrTensor = rowLoad.getPtr();
  Value idxPtr = gcu::getScalarPtr(ptrTensor);
  Value idxOff;
  if (auto ap = ptrTensor.getDefiningOp<triton::AddPtrOp>()) {
    if (!isa<triton::PointerType>(idxPtr.getType()))
      idxPtr = gcu::getScalarPtr(ap.getPtr());
    idxOff = ap.getOffset();
  }
  if (!isa<triton::PointerType>(idxPtr.getType()))
    return failure();
  if (!idxOff)
    return std::pair<Value, Value>{idxPtr, Value{}};
  auto base = matchRowOff(idxOff, nRows);
  if (failed(base))
    return failure();
  return std::pair<Value, Value>{idxPtr, *base};
}

triton::LoadOp ContiguousRowGather::uniqueLoad(Value ptr) {
  triton::LoadOp found;
  auto take = [&](Operation *u) {
    auto load = dyn_cast<triton::LoadOp>(u);
    if (!load)
      return true;
    if (found)
      return false;
    found = load;
    return true;
  };
  for (Operation *u : ptr.getUsers()) {
    if (auto cvt = dyn_cast<triton::gpu::ConvertLayoutOp>(u)) {
      for (Operation *u2 : cvt.getResult().getUsers())
        if (!take(u2))
          return {};
    } else if (!take(u)) {
      return {};
    }
  }
  return found;
}

triton::StoreOp ContiguousRowGather::uniqueStoreOf(triton::LoadOp load) {
  if (!load->hasOneUse())
    return {};
  Operation *u = *load->user_begin();
  Value stored = load.getResult();
  if (auto cvt = dyn_cast<triton::gpu::ConvertLayoutOp>(u)) {
    if (!cvt->hasOneUse())
      return {};
    stored = cvt.getResult();
    u = *cvt->user_begin();
  }
  auto store = dyn_cast<triton::StoreOp>(u);
  if (!store || store.getValue() != stored)
    return {};
  return store;
}

FailureOr<Value>
ContiguousRowGather::mergeBounds(ArrayRef<FailureOr<Value>> bounds) {
  Value merged;
  for (const FailureOr<Value> &bound : bounds) {
    if (failed(bound))
      return failure();
    Value cur = *bound;
    if (!cur)
      continue;
    if (!merged)
      merged = cur;
    else if (merged != cur)
      return failure();
  }
  return merged;
}

void ContiguousRowGather::eraseDeadChain(PatternRewriter &rewriter, Value v) {
  Operation *op = v.getDefiningOp();
  if (!op || !op->use_empty())
    return;
  SmallVector<Value> operands(op->getOperands());
  rewriter.eraseOp(op);
  for (Value o : operands)
    eraseDeadChain(rewriter, o);
}

void ContiguousRowGather::eraseOpAndDeadOperands(PatternRewriter &rewriter,
                                                 Operation *op) {
  SmallVector<Value> operands(op->getOperands());
  rewriter.eraseOp(op);
  for (Value o : operands)
    eraseDeadChain(rewriter, o);
}

Value ContiguousRowGather::buildRowPtr(OpBuilder &b, Location loc,
                                       RankedTensorType ty, Value base,
                                       Value cols) {
  return b.create<triton::AddPtrOp>(
      loc, ty, b.create<triton::SplatOp>(loc, ty, base), cols);
}

FailureOr<ContiguousRowGather::Match>
ContiguousRowGather::match(triton::AddPtrOp gatherPtr) {
  auto g = matchTilePtr(gatherPtr.getResult());
  if (failed(g) || !g->rowTerm)
    return failure();
  auto rowLoad = g->rowTerm.getDefiningOp<triton::LoadOp>();
  auto rowTy = dyn_cast<RankedTensorType>(g->rowTerm.getType());
  if (!rowLoad || triton_gcu::compat::hasBlockPointerBounds(rowLoad) ||
      !rowTy || rowTy.getRank() != 1 || rowTy.getShape()[0] != g->nRows)
    return failure();

  auto gatherLoad = uniqueLoad(gatherPtr.getResult());
  if (!gatherLoad || triton_gcu::compat::hasBlockPointerBounds(gatherLoad))
    return failure();
  auto store = uniqueStoreOf(gatherLoad);
  if (!store || triton_gcu::compat::hasBlockPointerBounds(store))
    return failure();

  // Skipping a masked row must leave dst unchanged, that requires a store mask
  if ((rowLoad.getMask() || gatherLoad.getMask()) && !store.getMask())
    return failure();

  auto d = matchTilePtr(store.getPtr(), g->nRows, g->width);
  if (failed(d))
    return failure();
  auto dstRow = matchRowBase(d->rowTerm, g->nRows);
  auto idx = matchIdxPtr(rowLoad, g->nRows);
  if (failed(dstRow) || failed(idx))
    return failure();

  auto bound = mergeBounds({matchPrefixBound(rowLoad.getMask(), g->nRows),
                            matchPrefixBound(gatherLoad.getMask(), g->nRows),
                            matchPrefixBound(store.getMask(), g->nRows)});
  if (failed(bound))
    return failure();

  // narrow rows stay on gather_load, DTE setup dominates below this size.
  int64_t rowBytes =
      g->width *
      cast<RankedTensorType>(gatherLoad.getType()).getElementTypeBitWidth() / 8;
  if (rowBytes < 128)
    return failure();

  Match m;
  m.gatherPtr = gatherPtr;
  m.store = store;
  m.gatherLoad = gatherLoad;
  m.rowLoad = rowLoad;
  m.srcPtr = g->base;
  m.dstBase = d->base;
  m.idxPtr = idx->first;
  m.idxRowBase = idx->second;
  m.dstRowBase = *dstRow;
  m.cols = d->cols;
  m.bound = *bound;
  m.srcStride = g->stride;
  m.dstStride = d->stride;
  m.nRows = g->nRows;
  m.width = g->width;
  return m;
}

void ContiguousRowGather::emitRow(OpBuilder &ob, Location loc, Match &m,
                                  Value absIdx, Value absDst, Value cols,
                                  RankedTensorType rowPtrTy,
                                  RankedTensorType dstRowPtrTy, Value srcStride,
                                  Value dstStride) {
  auto srcTy = cast<triton::PointerType>(m.srcPtr.getType());
  auto dstTy = cast<triton::PointerType>(m.dstBase.getType());
  Value row =
      ob.create<triton::LoadOp>(loc,
                                ob.create<triton::AddPtrOp>(
                                    loc, m.idxPtr.getType(), m.idxPtr, absIdx),
                                m.rowLoad.getCache(), m.rowLoad.getEvict(),
                                m.rowLoad.getIsVolatile())
          .getResult();
  Value srcBase = ob.create<triton::AddPtrOp>(
      loc, srcTy, m.srcPtr, ob.create<arith::MulIOp>(loc, row, srcStride));
  Value data = ob.create<triton::LoadOp>(
      loc, buildRowPtr(ob, loc, rowPtrTy, srcBase, cols), Value{}, Value{},
      m.gatherLoad.getCache(), m.gatherLoad.getEvict(),
      m.gatherLoad.getIsVolatile());
  Value dstRow = ob.create<triton::AddPtrOp>(
      loc, dstTy, m.dstBase, ob.create<arith::MulIOp>(loc, absDst, dstStride));
  ob.create<triton::StoreOp>(
      loc, buildRowPtr(ob, loc, dstRowPtrTy, dstRow, cols), data, Value{},
      m.store.getCache(), m.store.getEvict());
}

void ContiguousRowGather::rewrite(Match &m, PatternRewriter &rewriter) {
  Location loc = m.store.getLoc();
  auto srcTy = cast<triton::PointerType>(m.srcPtr.getType());
  auto dstTy = cast<triton::PointerType>(m.dstBase.getType());

  Attribute enc1d;
  if (auto ty = dyn_cast<RankedTensorType>(m.gatherLoad.getType()))
    if (auto enc = dyn_cast_or_null<triton::gpu::DistributedEncodingTrait>(
            ty.getEncoding()))
      enc1d =
          triton::gpu::SliceEncodingAttr::get(rewriter.getContext(), 0, enc);
  auto mk1d = [&](Type elem) {
    return enc1d ? RankedTensorType::get({m.width}, elem, enc1d)
                 : RankedTensorType::get({m.width}, elem);
  };
  auto rowPtrTy = mk1d(srcTy), dstRowPtrTy = mk1d(dstTy);
  Value cols = m.cols;
  auto colsTy = mk1d(cast<RankedTensorType>(cols.getType()).getElementType());
  if (cols.getType() != colsTy)
    cols = rewriter.create<triton::MakeRangeOp>(loc, colsTy, 0,
                                                static_cast<int32_t>(m.width));

  Value srcStride = rewriter.create<arith::ConstantOp>(loc, m.srcStride);
  Value dstStride = rewriter.create<arith::ConstantOp>(loc, m.dstStride);
  Type idxTy = cast<triton::PointerType>(m.idxPtr.getType()).getPointeeType();
  auto castTo = [&](Value v) -> Value {
    return !v || v.getType() == idxTy
               ? v
               : rewriter.create<arith::IndexCastOp>(loc, idxTy, v);
  };
  Value idxBase = castTo(m.idxRowBase);
  Value dstOff = castTo(m.dstRowBase);
  Value bound = castTo(m.bound);

  auto emitGuarded = [&](OpBuilder &b, Location loc, Value absIdx,
                         Value absDst) {
    auto doEmit = [&](OpBuilder &ob, Location loc) {
      emitRow(ob, loc, m, absIdx, absDst, cols, rowPtrTy, dstRowPtrTy,
              srcStride, dstStride);
    };
    if (!bound) {
      doEmit(b, loc);
      return;
    }
    b.create<scf::IfOp>(
        loc,
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, absDst, bound),
        [&](OpBuilder &ob, Location loc) {
          doEmit(ob, loc);
          ob.create<scf::YieldOp>(loc);
        });
  };

  auto addBase = [&](OpBuilder &b, Location loc, Value base, Value i) -> Value {
    return base ? Value(b.create<arith::AddIOp>(loc, base, i)) : i;
  };

  if (m.nRows == 1) {
    Value zero =
        rewriter.create<arith::ConstantOp>(loc, rewriter.getZeroAttr(idxTy));
    emitGuarded(rewriter, loc, idxBase ? idxBase : zero,
                dstOff ? dstOff : zero);
  } else {
    rewriter.create<scf::ForOp>(
        loc, rewriter.create<arith::ConstantIndexOp>(loc, 0),
        rewriter.create<arith::ConstantIndexOp>(loc, m.nRows),
        rewriter.create<arith::ConstantIndexOp>(loc, 1), ValueRange{},
        [&](OpBuilder &b, Location loc, Value iv, ValueRange) {
          Value i = b.create<arith::IndexCastOp>(loc, idxTy, iv);
          emitGuarded(b, loc, addBase(b, loc, idxBase, i),
                      addBase(b, loc, dstOff, i));
          b.create<scf::YieldOp>(loc);
        });
  }

  rewriter.eraseOp(m.store);
  for (Operation *u : llvm::make_early_inc_range(m.gatherLoad->getUsers()))
    if (u->use_empty())
      rewriter.eraseOp(u);
  rewriter.eraseOp(m.gatherLoad);
  for (Operation *u :
       llvm::make_early_inc_range(m.gatherPtr.getResult().getUsers()))
    if (u->use_empty())
      rewriter.eraseOp(u);
  eraseOpAndDeadOperands(rewriter, m.gatherPtr);
  if (m.rowLoad->use_empty())
    eraseOpAndDeadOperands(rewriter, m.rowLoad);
}

struct FoldContiguousRowToDma : public OpRewritePattern<triton::AddPtrOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(triton::AddPtrOp op,
                                PatternRewriter &rewriter) const override {
    auto m = ContiguousRowGather::match(op);
    if (failed(m))
      return failure();
    ContiguousRowGather::rewrite(*m, rewriter);
    return success();
  }
};

struct PreprocessForOp : public OpRewritePattern<scf::ForOp> {
  llvm::SmallDenseMap<Value, gcu::PtrState> &knownPtrs;
  llvm::SmallDenseMap<Value, gcu::MaskState> &knownMasks;
  llvm::SmallVector<Operation *, 8> &candidateOps;
  llvm::SmallDenseMap<Operation *, SmallVector<int32_t>> &candidateHints;

  explicit PreprocessForOp(
      MLIRContext *context,
      llvm::SmallDenseMap<Value, gcu::PtrState> &knownPtrs,
      llvm::SmallDenseMap<Value, gcu::MaskState> &knownMasks,
      llvm::SmallVector<Operation *, 8> &candidateOps,
      llvm::SmallDenseMap<Operation *, SmallVector<int32_t>> &candidateHints)
      : OpRewritePattern<scf::ForOp>(context), knownPtrs(knownPtrs),
        knownMasks(knownMasks), candidateOps(candidateOps),
        candidateHints(candidateHints) {}

  LogicalResult matchAndRewrite(scf::ForOp op,
                                PatternRewriter &rewriter) const override {
    if (gcu::PtrAnalysis::byPassForOp(rewriter, op, candidateOps))
      return failure();
    return gcu::PtrAnalysis::rewriteForOp(rewriter, op, knownPtrs, knownMasks,
                                          candidateOps, candidateHints);
  }
};

struct PreprocessWhileOp : public OpRewritePattern<scf::WhileOp> {
  llvm::SmallDenseMap<Value, gcu::PtrState> &knownPtrs;
  llvm::SmallDenseMap<Value, gcu::MaskState> &knownMasks;
  llvm::SmallVector<Operation *, 8> &candidateOps;
  llvm::SmallDenseMap<Operation *, SmallVector<int32_t>> &candidateHints;

  explicit PreprocessWhileOp(
      MLIRContext *context,
      llvm::SmallDenseMap<Value, gcu::PtrState> &knownPtrs,
      llvm::SmallDenseMap<Value, gcu::MaskState> &knownMasks,
      llvm::SmallVector<Operation *, 8> &candidateOps,
      llvm::SmallDenseMap<Operation *, SmallVector<int32_t>> &candidateHints)
      : OpRewritePattern<scf::WhileOp>(context), knownPtrs(knownPtrs),
        knownMasks(knownMasks), candidateOps(candidateOps),
        candidateHints(candidateHints) {}

  LogicalResult matchAndRewrite(scf::WhileOp op,
                                PatternRewriter &rewriter) const override {
    if (gcu::PtrAnalysis::byPassWhileOp(rewriter, op, candidateOps))
      return failure();
    return gcu::PtrAnalysis::rewriteWhileOp(rewriter, op, knownPtrs, knownMasks,
                                            candidateOps, candidateHints);
  }
};

struct PostprocessForOp : public OpRewritePattern<scf::ForOp> {
  llvm::SmallDenseMap<Value, gcu::PtrState> &knownPtrs;

  explicit PostprocessForOp(
      MLIRContext *context,
      llvm::SmallDenseMap<Value, gcu::PtrState> &knownPtrs)
      : OpRewritePattern<scf::ForOp>(context), knownPtrs(knownPtrs) {}

  LogicalResult matchAndRewrite(scf::ForOp op,
                                PatternRewriter &rewriter) const override {
    gcu::PtrAnalysis::foldAwayForOp(rewriter, op, knownPtrs);
    return failure();
  }
};

bool IsStaticStride(SmallVector<int32_t> &candidateHints) {
  bool bStaticStride = true;
  int32_t rank = candidateHints.size();
  for (int32_t i = 0; i < rank; ++i) {
    if (candidateHints[i] == -1) {
      bStaticStride = false;
      break;
    }
  }

  return bStaticStride;
}

bool IsStaticReshape(SmallVector<int32_t> &candidateHints) {
  bool isReshape = true;
  int32_t rank = candidateHints.size();
  if (IsStaticStride(candidateHints)) {
    for (int32_t i = 0; i < rank; ++i) {
      if (candidateHints[i] == 1 || candidateHints[i] == 0) {
        isReshape = false;
        break;
      }
    }
  } else {
    isReshape = false;
  }

  return isReshape;
}

SmallVector<int32_t> GetOrderByHint(SmallVector<int32_t> &candidateHints) {
  SmallVector<int32_t> orderHint;
  int32_t rank = candidateHints.size();
  assert(IsStaticStride(candidateHints) &&
         "dynamic stride not support get static order");

  SmallVector<int32_t> broadcastDims;
  for (int32_t i = 0; i < rank; ++i)
    if (candidateHints[i] == 0)
      broadcastDims.push_back(i);

  for (int32_t i = 0; i < rank; ++i)
    if (candidateHints[i] != 0)
      orderHint.push_back(i);

  std::sort(orderHint.begin(), orderHint.end(), [&](int32_t a, int32_t b) {
    return (candidateHints[a] > candidateHints[b]);
  });

  if (orderHint.size() < static_cast<unsigned>(rank))
    for (auto dim : broadcastDims)
      orderHint.insert(orderHint.begin() + dim, dim);

  SmallVector<int32_t> transOrder(rank, 0);
  for (int32_t i = 0; i < rank; ++i)
    transOrder[orderHint[i]] = i;

  for (int32_t i = 0; i < rank; ++i)
    LLVM_DEBUG(llvm::dbgs() << "dim: " << i << "\n"
                            << "order: " << orderHint[i] << "\n");

  for (int32_t i = 0; i < rank; ++i)
    LLVM_DEBUG(llvm::dbgs() << "trans order: " << i << "\n"
                            << "order: " << transOrder[i] << "\n");

  return transOrder;
}

struct ConvertLoadOpToDma : public OpRewritePattern<triton::LoadOp> {
  llvm::SmallDenseMap<Value, gcu::PtrState> &knownPtrs;
  llvm::SmallDenseMap<Value, gcu::MaskState> &knownMasks;
  llvm::SmallVector<Operation *, 8> &candidateOps;
  llvm::SmallDenseMap<Operation *, SmallVector<int32_t>> &candidateHints;
  bool support_stride0;

  explicit ConvertLoadOpToDma(
      MLIRContext *context,
      llvm::SmallDenseMap<Value, gcu::PtrState> &knownPtrs,
      llvm::SmallDenseMap<Value, gcu::MaskState> &knownMasks,
      llvm::SmallVector<Operation *, 8> &candidateOps,
      llvm::SmallDenseMap<Operation *, SmallVector<int32_t>> &candidateHints,
      bool support_stride0)
      : OpRewritePattern<triton::LoadOp>(context), knownPtrs(knownPtrs),
        knownMasks(knownMasks), candidateOps(candidateOps),
        candidateHints(candidateHints), support_stride0(support_stride0) {}
  LogicalResult rewriteTensorLoad(triton::LoadOp op,
                                  PatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    // 2. Analyze the mask operand to determine at runtime the size of the data
    // we are moving.
    gcu::MaskState mstate;
    if (op.getMask()) {
      LLVM_DEBUG(llvm::dbgs() << "=== analyze load mask state ===\n");
      gcu::MaskAnalysis::parse(rewriter, loc, op.getMask(), mstate, knownMasks);
      assert(!mstate.isEmpty() &&
             "expect valid mask state after analysis succeed\n");
    }

    // 3. Get ptr info
    LLVM_DEBUG(llvm::dbgs() << "=== analyze load ptr state ===\n");
    gcu::PtrState pstate;
    gcu::PtrAnalysis::visitOperand(rewriter, loc, op.getPtr(), pstate,
                                   knownPtrs);

    // 4. Analyze the other operand to get a scalar value
    Value defaultValue;
    auto tType = dyn_cast<RankedTensorType>(op.getType());
    if (op.getOther()) {
      auto scalarValue = gcu::getScalarValue(rewriter, loc, op.getOther());
      assert(scalarValue.has_value() &&
             "other value used in masked load produced by "
             "unsupported instruction");
      defaultValue = scalarValue.value();
    } else {
      defaultValue =
          gcu::createConstantZero(rewriter, loc, tType.getElementType());
    }

    auto rank = pstate.getRank();
    auto one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    auto ptrInfo = pstate.getPtrInfo(rewriter, loc, mstate);
    bool bNeedBroadCast = false;
    auto resultShape = tType.getShape();
    auto elemType = tType.getElementType();
    for (auto dim : ptrInfo.broadcastDims) {
      if (resultShape[dim] > 1) {
        bNeedBroadCast = true;
        break;
      }
    }

    assert(candidateHints.find(op.getOperation()) != candidateHints.end() &&
           "get order failed");
    auto opHint = candidateHints[op.getOperation()];
    // dynamic stride process
    if (!IsStaticStride(opHint)) {
      LLVM_DEBUG(llvm::dbgs() << "=== dynamic stride process ===\n");
      if (!support_stride0) {
        SmallVector<Value> updateStrides;
        SmallVector<Value> updateShapes;
        SmallVector<int32_t> dynamicOpHint;
        for (int32_t i = 0; i < rank; ++i) {
          if (!ptrInfo.broadcastDims.count(i)) {
            updateStrides.push_back(ptrInfo.strides[i]);
            updateShapes.push_back(ptrInfo.shape[i]);
            dynamicOpHint.push_back(opHint[i]);
          } else {
            updateShapes.push_back(one);
            if (i == rank - 1) {
              dynamicOpHint.push_back(1);
              updateStrides.push_back(one);
            } else {
              dynamicOpHint.push_back(opHint[i]);
              updateStrides.push_back(ptrInfo.strides[i]);
            }
          }
        }

        if (bNeedBroadCast) {
          SmallVector<int64_t, 4> sliceShape(rank);
          for (unsigned int i = 0; i < rank; i++) {
            if (ptrInfo.broadcastDims.count(i))
              sliceShape[i] = 1;
            else
              sliceShape[i] = resultShape[i];
          }
          auto sliceType =
              RankedTensorType::get(sliceShape, elemType, tType.getEncoding());
          auto load = rewriter.create<mlir::triton::gcu::LoadOp>(
              loc, sliceType, ptrInfo.base, updateShapes, updateStrides,
              ptrInfo.offsets, defaultValue, dynamicOpHint);
          auto broadcastOp =
              rewriter.create<triton::BroadcastOp>(loc, op.getType(), load);
          rewriter.replaceOp(op, broadcastOp);
          return success();
        } else {
          auto load = rewriter.create<mlir::triton::gcu::LoadOp>(
              loc, tType, ptrInfo.base, updateShapes, updateStrides,
              ptrInfo.offsets, defaultValue, dynamicOpHint);
          rewriter.replaceOp(op, load);
          return success();
        }
      } else {
        if (rank == 1) {
          Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
          Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
          Value bIsDynicBroadcast = rewriter.create<arith::CmpIOp>(
              loc, arith::CmpIPredicate::eq, ptrInfo.strides[0], zero);
          Value replaceOp =
              rewriter
                  .create<scf::IfOp>(
                      loc, bIsDynicBroadcast,
                      [&](OpBuilder &builder, Location loc) {
                        SmallVector<Value> updateStrides{one};
                        SmallVector<Value> updateShapes{one};
                        SmallVector<int32_t> dynamicOpHint{0};
                        SmallVector<int64_t, 4> sliceShape{1};
                        auto sliceType = RankedTensorType::get(
                            sliceShape, elemType, tType.getEncoding());
                        auto loadSlice =
                            builder.create<mlir::triton::gcu::LoadOp>(
                                loc, sliceType, ptrInfo.base, updateShapes,
                                updateStrides, ptrInfo.offsets, defaultValue,
                                dynamicOpHint);
                        auto broadcastOp = builder.create<triton::BroadcastOp>(
                            loc, op.getType(), loadSlice);
                        builder.create<scf::YieldOp>(loc,
                                                     ValueRange{broadcastOp});
                      },
                      [&](OpBuilder &builder, Location loc) {
                        auto load = rewriter.create<mlir::triton::gcu::LoadOp>(
                            loc, tType, ptrInfo.base, ptrInfo.shape,
                            ptrInfo.strides, ptrInfo.offsets, defaultValue,
                            opHint);
                        builder.create<scf::YieldOp>(loc, ValueRange{load});
                      })
                  .getResult(0);
          rewriter.replaceOp(op, replaceOp);
          return success();
          // } else if (rank == 2) {
          //   Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
          //   Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
          //   SmallVector<Value> vIsBrDim;
          //   for (int i = 0; i < rank; ++i)
          //     vIsBrDim.push_back(rewriter.create<arith::CmpIOp>(
          //       loc, arith::CmpIPredicate::eq, ptrInfo.strides[i], zero));
          //   Value bIsAll = rewriter.create<arith::AndIOp>(loc,
          //     vIsBrDim[0], vIsBrDim[1]);
          //   SmallVector<Value> updateStrides;
          //   SmallVector<Value> updateShapes;
          //   for (int i = 0; i < rank; ++i) {
          //  updateStrides.push_back(rewriter.create<scf::IfOp>(loc,
          //  vIsBrDim[i],
          //       [&](OpBuilder &builder, Location loc) {
          //         builder.create<scf::YieldOp>(loc, ValueRange{one});
          //       },
          //       [&](OpBuilder &builder, Location loc) {
          //    builder.create<scf::YieldOp>(loc,
          //    ValueRange{ptrInfo.strides[i]});
          //       }).getResult(0));
          //   updateShapes.push_back(rewriter.create<scf::IfOp>(loc,
          //   vIsBrDim[i],
          //       [&](OpBuilder &builder, Location loc) {
          //         builder.create<scf::YieldOp>(loc, ValueRange{one});
          //       },
          //       [&](OpBuilder &builder, Location loc) {
          //      builder.create<scf::YieldOp>(loc,
          //      ValueRange{ptrInfo.shape[i]});
          //       }).getResult(0));
          //   }
          //   Value replaceOp = rewriter.create<scf::IfOp>(loc, bIsAll,
          //     [&](OpBuilder &builder, Location loc) {
          //       SmallVector<int32_t> dynamicOpHint{1, 0};
          //       SmallVector<int64_t> sliceShape{1, 1};
          //       auto sliceType = RankedTensorType::get(sliceShape, elemType,
          //                                             tType.getEncoding());
          //       auto loadSlice = builder.create<mlir::triton::gcu::LoadOp>(
          //         loc, sliceType, ptrInfo.base, updateShapes, updateStrides,
          //         ptrInfo.offsets, defaultValue, dynamicOpHint);
          //       auto broadcastOp = builder.create<triton::BroadcastOp>(
          //           loc, op.getType(), loadSlice);
          //       builder.create<scf::YieldOp>(loc, ValueRange{broadcastOp});
          //     },
          //     [&](OpBuilder &builder, Location loc) {
          //       Value brDim0OP = builder.create<scf::IfOp>(loc, vIsBrDim[0],
          //         [&](OpBuilder &childbuilder, Location loc) {
          //           SmallVector<int32_t> dynamicOpHint{1, opHint[1]};
          //           SmallVector<int64_t, 4> sliceShape{1, resultShape[1]};
          //           auto sliceType = RankedTensorType::get(sliceShape,
          //           elemType,
          //                                                 tType.getEncoding());
          //        auto loadSlice =
          //        childbuilder.create<mlir::triton::gcu::LoadOp>(
          //             loc, sliceType, ptrInfo.base, updateShapes,
          //             updateStrides, ptrInfo.offsets, defaultValue,
          //             dynamicOpHint);
          //           auto broadcastOp =
          //           childbuilder.create<triton::BroadcastOp>(
          //               loc, op.getType(), loadSlice);
          //        childbuilder.create<scf::YieldOp>(loc,
          //        ValueRange{broadcastOp});
          //         },
          //         [&](OpBuilder &childbuilder, Location loc) {
          //           Value brDim1OP =
          //            childbuilder.create<scf::IfOp>(loc, vIsBrDim[1],
          //             [&](OpBuilder &child1builder, Location loc) {
          //               SmallVector<int32_t> dynamicOpHint{opHint[0], 1};
          //               SmallVector<int64_t, 4> sliceShape{resultShape[0],
          //               1};
          //            auto sliceType = RankedTensorType::get(sliceShape,
          //            elemType,
          //                                                  tType.getEncoding());
          //               auto loadSlice =
          //                child1builder.create<mlir::triton::gcu::LoadOp>(loc,
          //                sliceType, ptrInfo.base, updateShapes,
          //                updateStrides,
          //                 ptrInfo.offsets, defaultValue, dynamicOpHint);
          //               auto broadcastOp =
          //                 child1builder.create<triton::BroadcastOp>(
          //                   loc, op.getType(), loadSlice);
          //               child1builder.create<scf::YieldOp>(loc,
          //                 ValueRange{broadcastOp});
          //             },
          //             [&](OpBuilder &child1builder, Location loc) {
          //            auto load =
          //            child1builder.create<mlir::triton::gcu::LoadOp>(
          //               loc, tType, ptrInfo.base, ptrInfo.shape,
          //               ptrInfo.strides, ptrInfo.offsets, defaultValue,
          //               opHint);
          //              child1builder.create<scf::YieldOp>(loc,
          //              ValueRange{load});
          //             }).getResult(0);
          //           childbuilder.create<scf::YieldOp>(loc,
          //           ValueRange{brDim1OP});
          //         }).getResult(0);
          //       builder.create<scf::YieldOp>(loc, ValueRange{brDim0OP});
          //     }).getResult(0);
          //     rewriter.replaceOp(op, replaceOp);
          //     return success();
        } else {
          auto load = rewriter.create<mlir::triton::gcu::LoadOp>(
              loc, tType, ptrInfo.base, ptrInfo.shape, ptrInfo.strides,
              ptrInfo.offsets, defaultValue, opHint);
          load.getOperation()->setAttr(triton::gcu::kLoadEx,
                                       rewriter.getBoolAttr(true));
          rewriter.replaceOp(op, load);
          return success();
        }
      }
    } else { // static stride process will be delete for pingpong support
             // dynamic
      LLVM_DEBUG(llvm::dbgs() << "=== static stride process ===\n");
      auto staticOrder = GetOrderByHint(opHint);

      assert(static_cast<int64_t>(staticOrder.size()) == rank &&
             "the order size and rank mismatch \n");
      bool bNeedTranspose = false;
      for (uint32_t i = 0; i < rank; ++i) {
        if (staticOrder[i] != static_cast<int>(i)) {
          bNeedTranspose = true;
          break;
        }
      }

      SmallVector<int32_t> staticDefaultOrder;
      for (int i = 0; i < rank; ++i)
        staticDefaultOrder.push_back(i);

      if (IsStaticReshape(opHint)) {
        for (int i = 0; i < rank; ++i)
          staticDefaultOrder[i]++;
      }

      // update broadcast dim stride & shape
      SmallVector<Value> updateShapes(rank);
      for (int i = rank - 1; i >= 0; --i) {
        if (ptrInfo.broadcastDims.count(i))
          updateShapes[i] = one;
        else
          updateShapes[i] = ptrInfo.shape[i];
      }

      SmallVector<Value> orderStrides(rank);
      SmallVector<Value> orderShapes(rank);
      for (int i = 0; i < rank; ++i) {
        if (!bNeedTranspose) {
          orderStrides[i] = ptrInfo.strides[i];
          orderShapes[i] = updateShapes[i];
        } else {
          orderStrides[staticOrder[i]] = ptrInfo.strides[i];
          orderShapes[staticOrder[i]] = updateShapes[i];
        }
      }

      // update broadcast dim stride
      for (int i = rank - 1; i >= 0; --i) {
        if (ptrInfo.broadcastDims.count(i)) {
          if (i == rank - 1)
            orderStrides[i] = one;
          else
            orderStrides[i] = rewriter.create<arith::MulIOp>(
                loc, orderShapes[i + 1], orderStrides[i + 1]);
        }
      }

      if (rank > 2) {
        Value checkStride = orderStrides[0];
        for (unsigned i = 1; i < rank - 1; ++i) {
          if (ptrInfo.broadcastDims.count(i)) {
            auto cond = rewriter.create<arith::CmpIOp>(
                loc, arith::CmpIPredicate::ne, orderStrides[i], checkStride);
            orderStrides[i] =
                rewriter
                    .create<scf::IfOp>(
                        loc, cond,
                        [&](OpBuilder &ifBuilder, Location loc) {
                          ifBuilder.create<scf::YieldOp>(
                              loc, ValueRange{checkStride});
                        },
                        [&](OpBuilder &elseBuilder, Location loc) {
                          elseBuilder.create<scf::YieldOp>(
                              loc, ValueRange{orderStrides[i]});
                        })
                    .getResult(0);
          }
          checkStride = orderStrides[i];
        }
      }

      SmallVector<int64_t, 4> updateResultShape(rank);
      for (int i = 0; i < rank; ++i) {
        if (ptrInfo.broadcastDims.count(i))
          updateResultShape[i] = 1;
        else
          updateResultShape[i] = resultShape[i];
      }

      if (bNeedTranspose) {
        SmallVector<int64_t, 4> sliceResultShape(rank);
        for (unsigned int i = 0; i < rank; i++)
          sliceResultShape[staticOrder[i]] = updateResultShape[i];

        auto warpsPerCTA = triton::gcu::getWarpsPerCTA(tType.getEncoding());
        auto order = triton::gpu::getOrder(tType);
        auto ctaLayout = triton_gcu::compat::getCGALayout(tType.getEncoding());

        SmallVector<unsigned> sliceWarpsPerCTA(rank);
        SmallVector<unsigned> sliceOrder(rank);
        for (unsigned int i = 0; i < rank; ++i) {
          sliceWarpsPerCTA[staticOrder[i]] = warpsPerCTA[i];
          sliceOrder[order[i]] = staticOrder[i];
        }

        auto sliceOutType = RankedTensorType::get(
            sliceResultShape, elemType,
            triton::gpu::BlockedEncodingAttr::get(
                getContext(), SmallVector<unsigned>(rank, 1),
                SmallVector<unsigned>(rank, 1), sliceWarpsPerCTA, sliceOrder,
                ctaLayout));

        auto load = rewriter.create<mlir::triton::gcu::LoadOp>(
            loc, sliceOutType, ptrInfo.base, orderShapes, orderStrides,
            ptrInfo.offsets, defaultValue, staticDefaultOrder);
        if (bNeedBroadCast) {
          auto transType = RankedTensorType::get(updateResultShape, elemType,
                                                 tType.getEncoding());
          auto transpose = rewriter.create<triton::TransOp>(loc, transType,
                                                            load, staticOrder);
          auto broadcastOp = rewriter.create<triton::BroadcastOp>(
              loc, op.getType(), transpose);
          rewriter.replaceOp(op, broadcastOp);
          return success();
        } else {
          auto transpose = rewriter.create<triton::TransOp>(loc, op.getType(),
                                                            load, staticOrder);
          rewriter.replaceOp(op, transpose);
          return success();
        }
      } else if (bNeedBroadCast) {
        auto loadType = RankedTensorType::get(updateResultShape, elemType,
                                              tType.getEncoding());
        auto load = rewriter.create<mlir::triton::gcu::LoadOp>(
            loc, loadType, ptrInfo.base, orderShapes, orderStrides,
            ptrInfo.offsets, defaultValue, staticDefaultOrder);
        auto broadcastOp =
            rewriter.create<triton::BroadcastOp>(loc, op.getType(), load);
        rewriter.replaceOp(op, broadcastOp);
        return success();
      } else {
        auto load = rewriter.create<mlir::triton::gcu::LoadOp>(
            loc, tType, ptrInfo.base, orderShapes, orderStrides,
            ptrInfo.offsets, defaultValue, staticDefaultOrder);
        rewriter.replaceOp(op, load);
        return success();
      }
    }
  }

  LogicalResult matchAndRewrite(triton::LoadOp op,
                                PatternRewriter &rewriter) const override {
    // 1. Analyze the ptr operand to check whether it is continuous.
    LLVM_DEBUG(llvm::dbgs() << "=== check load ptr contiguous ===\n");
    if (std::find(candidateOps.begin(), candidateOps.end(),
                  op.getOperation()) == candidateOps.end()) {
      return failure();
    }
    return rewriteTensorLoad(op, rewriter);
  }
};

struct ConvertStoreOpToDma : public OpRewritePattern<triton::StoreOp> {
  llvm::SmallDenseMap<Value, gcu::PtrState> &knownPtrs;
  llvm::SmallDenseMap<Value, gcu::MaskState> &knownMasks;
  llvm::SmallVector<Operation *, 8> &candidateOps;
  llvm::SmallDenseMap<Operation *, SmallVector<int32_t>> &candidateHints;
  bool support_stride0;

  explicit ConvertStoreOpToDma(
      MLIRContext *context,
      llvm::SmallDenseMap<Value, gcu::PtrState> &knownPtrs,
      llvm::SmallDenseMap<Value, gcu::MaskState> &knownMasks,
      llvm::SmallVector<Operation *, 8> &candidateOps,
      llvm::SmallDenseMap<Operation *, SmallVector<int32_t>> &candidateHints,
      bool support_stride0)
      : OpRewritePattern<triton::StoreOp>(context), knownPtrs(knownPtrs),
        knownMasks(knownMasks), candidateOps(candidateOps),
        candidateHints(candidateHints), support_stride0(support_stride0) {}
  LogicalResult rewriteTensorStore(triton::StoreOp op,
                                   PatternRewriter &rewriter) const {
    // 2. Analyze the mask operand to determine at runtime the size of the data
    // we are moving.
    auto loc = op.getLoc();
    LLVM_DEBUG(llvm::dbgs() << "=== analyze store mask state ===\n");
    gcu::MaskState mstate;
    if (op.getMask()) {
      gcu::MaskAnalysis::parse(rewriter, loc, op.getMask(), mstate, knownMasks);
      assert(!mstate.isEmpty() &&
             "expect valid mask state after analysis succeed\n");
    }

    // 3. Get ptr info
    LLVM_DEBUG(llvm::dbgs() << "=== analyze store ptr state ===\n");
    gcu::PtrState pstate;
    gcu::PtrAnalysis::visitOperand(rewriter, loc, op.getPtr(), pstate,
                                   knownPtrs);

    auto tType = dyn_cast<RankedTensorType>(op.getValue().getType());
    assert(tType && "the store value type is null\n");
    auto rank = pstate.getRank();
    auto one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    auto ptrInfo = pstate.getPtrInfo(rewriter, loc, mstate);
    auto storeShape = tType.getShape();
    auto elemType = tType.getElementType();

    SmallVector<Value> vSliceShape;
    for (unsigned int i = 0; i < rank; i++) {
      if (ptrInfo.broadcastDims.count(i))
        vSliceShape.push_back(one);
      else
        vSliceShape.push_back(ptrInfo.shape[i]);
    }
    assert(candidateHints.find(op.getOperation()) != candidateHints.end() &&
           "get order failed");
    auto opHint = candidateHints[op.getOperation()];
    // dynamic stride process
    if (!IsStaticStride(opHint)) {
      // update broadcast dim stride(move to tritontogcu pass)
      SmallVector<Value> updateStrides;
      SmallVector<int32_t> dynamicOpHint;
      for (int32_t i = 0; i < rank; ++i) {
        if (!ptrInfo.broadcastDims.count(i)) {
          updateStrides.push_back(ptrInfo.strides[i]);
          dynamicOpHint.push_back(opHint[i]);
        } else {
          if (i == rank - 1) {
            dynamicOpHint.push_back(1);
            updateStrides.push_back(one);
          } else {
            dynamicOpHint.push_back(opHint[i]);
            updateStrides.push_back(ptrInfo.strides[i]);
          }
        }
      }

      auto store = rewriter.create<mlir::triton::gcu::StoreOp>(
          loc, op.getValue(), ptrInfo.base, vSliceShape, updateStrides,
          ptrInfo.offsets, dynamicOpHint);
      rewriter.replaceOp(op, store);
      return success();
    } else { // static stride process will be delete for pingpong support
             // dynamic
      auto staticOrder = GetOrderByHint(opHint);
      // if (IsStaticReshape(opHint)) {
      //   for (int i = 0; i < rank; ++i)
      //     staticOrder[i]++;
      // }
      assert(static_cast<int64_t>(staticOrder.size()) == rank &&
             "the order size and rank mismatch \n");
      bool bNeedTranspose = false;
      for (uint32_t i = 0; i < rank; ++i) {
        if (staticOrder[i] != static_cast<int>(i)) {
          bNeedTranspose = true;
          break;
        }
      }

      SmallVector<int32_t> staticDefaultOrder;
      for (int i = 0; i < rank; ++i)
        staticDefaultOrder.push_back(i);

      if (IsStaticReshape(opHint)) {
        for (int i = 0; i < rank; ++i)
          staticDefaultOrder[i]++;
      }

      SmallVector<Value> orderStrides(rank);
      SmallVector<Value> orderShapes(rank);
      for (int i = 0; i < rank; ++i) {
        if (!bNeedTranspose) {
          orderStrides[i] = ptrInfo.strides[i];
          orderShapes[i] = vSliceShape[i];
        } else {
          orderStrides[staticOrder[i]] = ptrInfo.strides[i];
          orderShapes[staticOrder[i]] = vSliceShape[i];
        }
      }

      // update broadcast dim stride
      for (int i = rank - 1; i >= 0; --i) {
        if (ptrInfo.broadcastDims.count(i)) {
          if (i == rank - 1)
            orderStrides[i] = one;
          else
            orderStrides[i] = rewriter.create<arith::MulIOp>(
                loc, orderShapes[i + 1], orderStrides[i + 1]);
        }
      }

      if (bNeedTranspose) {
        SmallVector<int64_t, 4> transShapes(rank);
        for (unsigned int i = 0; i < rank; i++)
          transShapes[staticOrder[i]] = storeShape[i];

        auto warpsPerCTA = triton::gcu::getWarpsPerCTA(tType.getEncoding());
        auto ctaLayout = triton_gcu::compat::getCGALayout(tType.getEncoding());
        auto order = triton::gpu::getOrder(tType);
        if (isa<triton::gpu::BlockedEncodingAttr>(tType.getEncoding())) {
          // TODO(haizhu.shao): it seems that the order is not correct when this
          // is a BlockedEncodingAttr. tmp workaround to keep same logical with
          // triton 3.3, while in 3.4 triton::gpu::getOrder will firstly convert
          // BlockedEncodingAttr to LinearLayout, and then call its getOrder()
          // method, which return error order.
          auto blockedOrder =
              cast<triton::gpu::BlockedEncodingAttr>(tType.getEncoding())
                  .getOrder();
          order = {blockedOrder.begin(), blockedOrder.end()};
        }

        SmallVector<unsigned> transWarpsPerCTA(rank);
        SmallVector<unsigned> transOrder(rank);
        for (unsigned int i = 0; i < rank; ++i) {
          transWarpsPerCTA[staticOrder[i]] = warpsPerCTA[i];
          transOrder[order[i]] = staticOrder[i];
        }

        auto transType = RankedTensorType::get(
            transShapes, elemType,
            triton::gpu::BlockedEncodingAttr::get(
                getContext(), SmallVector<unsigned>(rank, 1),
                SmallVector<unsigned>(rank, 1), transWarpsPerCTA, transOrder,
                ctaLayout));

        auto transpose = rewriter.create<triton::TransOp>(
            loc, transType, op.getValue(), staticOrder);
        auto store = rewriter.create<mlir::triton::gcu::StoreOp>(
            loc, transpose, ptrInfo.base, orderShapes, orderStrides,
            ptrInfo.offsets, staticDefaultOrder);
        rewriter.replaceOp(op, store);
        return success();
      } else {
        auto store = rewriter.create<mlir::triton::gcu::StoreOp>(
            loc, op.getValue(), ptrInfo.base, orderShapes, orderStrides,
            ptrInfo.offsets, staticDefaultOrder);
        rewriter.replaceOp(op, store);
        return success();
      }
    }
  }

  LogicalResult matchAndRewrite(triton::StoreOp op,
                                PatternRewriter &rewriter) const override {
    // 1. Analyze the ptr operand to check whether it is continuous.
    LLVM_DEBUG(llvm::dbgs() << "=== check store ptr contiguous ===\n");
    if (std::find(candidateOps.begin(), candidateOps.end(),
                  op.getOperation()) == candidateOps.end()) {
      return failure();
    }
    return rewriteTensorStore(op, rewriter);
  }
};

} // namespace

void ConvertTritonLoadStoreToDmaPass::runOnOperation() {
  LLVM_DEBUG(llvm::dbgs() << "ConvertTritonLoadStoreToDmaPass\n");

  auto *ctx = &getContext();
  auto op = getOperation();

  RewritePatternSet foldPatterns(ctx);
  foldPatterns.add<FoldContiguousRowToDma>(ctx);
  if (applyPatternsGreedily(op, std::move(foldPatterns)).failed()) {
    signalPassFailure();
    return;
  }

  // 1. collect load/store ops
  auto moduleOp = op->getParentOfType<ModuleOp>();
  llvm::SmallVector<Operation *, 8> candidateOps;
  llvm::SmallDenseMap<Operation *, SmallVector<int32_t>> candidateHints;
  gcu::PtrAnalysis::collectCandidateLoadStoreOps(moduleOp, candidateOps,
                                                 candidateHints, enable_i64);

  // 2. Pre-process some ops
  GreedyRewriteConfig rewriteConfig;
  rewriteConfig.setStrictness(GreedyRewriteStrictness::ExistingOps);

  llvm::SmallDenseMap<Value, gcu::MaskState> knowMasks;
  llvm::SmallDenseMap<Value, gcu::PtrState> knownPtrs;
  RewritePatternSet prePatterns(ctx);
  prePatterns.add<PreprocessForOp>(ctx, knownPtrs, knowMasks, candidateOps,
                                   candidateHints);
  prePatterns.add<PreprocessWhileOp>(ctx, knownPtrs, knowMasks, candidateOps,
                                     candidateHints);

  if (applyPatternsGreedily(op, std::move(prePatterns), rewriteConfig)
          .failed()) {
    signalPassFailure();
  }

  // 3. Start to process load/store op
  RewritePatternSet patterns(ctx);
  patterns.add<ConvertLoadOpToDma, ConvertStoreOpToDma>(
      ctx, knownPtrs, knowMasks, candidateOps, candidateHints, support_stride0);
  if (applyPatternsGreedily(op, std::move(patterns)).failed()) {
    signalPassFailure();
  }

  // 4. Post-process some ops
  RewritePatternSet postPatterns(ctx);
  postPatterns.add<PostprocessForOp>(ctx, knownPtrs);
  if (applyPatternsGreedily(op, std::move(postPatterns), rewriteConfig)
          .failed())
    signalPassFailure();
}
