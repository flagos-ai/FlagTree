// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#include "ascend/include/CommonIRToHIVM/Passes.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Analysis/SliceWalk.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/ViewLikeInterfaceUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

namespace mlir::triton {
#define GEN_PASS_DEF_LEGALIZESTRIDEDDOTSTORES
#include "ascend/include/CommonIRToHIVM/Passes.h.inc"
} // namespace mlir::triton

using namespace mlir;

namespace {
bool comesFromInt8Dot(Value source) {
  auto visit = [](Value value) {
    if (!isa<RankedTensorType>(value.getType()))
      return WalkContinuation::skip();
    if (auto predecessors = getControlFlowPredecessors(value))
      return WalkContinuation::advanceTo(*predecessors);
    Operation *op = value.getDefiningOp();
    if (!op)
      return WalkContinuation::skip();
    if (auto contraction = dyn_cast<linalg::LinalgOp>(op)) {
      if (linalg::isaContractionOpInterface(contraction) &&
          contraction.getNumDpsInputs() == 2 &&
          llvm::all_of(contraction.getDpsInputs(), [](Value input) {
            return getElementTypeOrSelf(input.getType()).isInteger(8);
          }))
        return WalkContinuation::interrupt();
    }
    return WalkContinuation::advanceTo(op->getOperands());
  };
  return walkSlice(source, visit).wasInterrupted();
}

// Index the statically sized accumulator even when the store clips a tail tile.
Value extractTileElement(OpBuilder &builder, Location loc, Value source,
                         ValueRange indices) {
  IRRewriter rewriter(builder);
  SmallVector<Value> srcIndices(indices);
  while (auto slice = source.getDefiningOp<tensor::ExtractSliceOp>()) {
    SmallVector<Value> resolved;
    affine::resolveIndicesIntoOpWithOffsetsAndStrides(
        rewriter, loc, slice.getMixedOffsets(), slice.getMixedStrides(),
        slice.getDroppedDims(), ValueRange(srcIndices), resolved);
    srcIndices = std::move(resolved);
    source = slice.getSource();
  }
  return rewriter.create<tensor::ExtractOp>(loc, source, srcIndices);
}

struct LegalizeStridedDotStores
    : triton::impl::LegalizeStridedDotStoresBase<LegalizeStridedDotStores> {
  void runOnOperation() override {
    getOperation().walk([](bufferization::MaterializeInDestinationOp store) {
      auto dst = dyn_cast<MemRefType>(store.getDest().getType());
      if (!dst || dst.getRank() != 2 || !dst.getElementType().isInteger(32))
        return;
      if (auto space =
              dyn_cast_if_present<hivm::AddressSpaceAttr>(dst.getMemorySpace()))
        if (space.getAddressSpace() != hivm::AddressSpace::GM)
          return;
      SmallVector<int64_t> strides;
      int64_t offset;
      if ((succeeded(dst.getStridesAndOffset(strides, offset)) &&
           strides.back() == 1) ||
          !comesFromInt8Dot(store.getSource()))
        return;

      // NZ2ND Fixpipe only takes a GM row stride. Scatter the row with MTE3
      // instead: scalar GM stores can lose updates when adjacent programs
      // modify different words in the same cache line.
      OpBuilder b(store);
      Location loc = store.getLoc();
      // Keep the entire copy on the vector core. Otherwise CANN can insert
      // a cube/vector handshake for every tensor.extract in the inner loop.
      if (!store->getParentOfType<scope::ScopeOp>()) {
        auto vectorScope = b.create<scope::ScopeOp>(loc, TypeRange{});
        vectorScope->setAttr(
            hivm::TCoreTypeAttr::name,
            hivm::TCoreTypeAttr::get(b.getContext(), hivm::TCoreType::VECTOR));
        b.setInsertionPointToStart(&vectorScope.getBodyRegion().emplaceBlock());
        auto end = b.create<scope::ReturnOp>(loc);
        b.setInsertionPoint(end);
      }
      Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
      Value one = b.create<arith::ConstantIndexOp>(loc, 1);
      // MTE3 requires each UB burst to start on a 32-byte boundary. Pack
      // one i32 per block and reuse at most 1 KiB of UB across the tile.
      constexpr int64_t wordsPerBlock = 32 / sizeof(int32_t);
      constexpr int64_t chunkSize = 32;
      auto scratchTy = MemRefType::get(
          {chunkSize * wordsPerBlock}, dst.getElementType(),
          MemRefLayoutAttrInterface{},
          hivm::AddressSpaceAttr::get(b.getContext(), hivm::AddressSpace::UB));
      Value scratch = b.create<memref::AllocOp>(loc, scratchTy);
      Value chunk = b.create<arith::ConstantIndexOp>(loc, chunkSize);
      Value pitch = b.create<arith::ConstantIndexOp>(loc, wordsPerBlock);
      Value rows = b.createOrFold<memref::DimOp>(loc, store.getDest(), 0);
      Value cols = b.createOrFold<memref::DimOp>(loc, store.getDest(), 1);
      scf::buildLoopNest(
          b, loc, {zero, zero}, {rows, cols}, {one, chunk},
          [&](OpBuilder &rowBuilder, Location loc, ValueRange iv) {
            Value row = iv[0], start = iv[1];
            Value remaining =
                rowBuilder.create<arith::SubIOp>(loc, cols, start);
            Value count =
                rowBuilder.create<arith::MinSIOp>(loc, remaining, chunk);
            scf::buildLoopNest(
                rowBuilder, loc, zero, count, one,
                [&](OpBuilder &pack, Location loc, ValueRange lanes) {
                  Value lane = lanes.front();
                  Value col = pack.create<arith::AddIOp>(loc, start, lane);
                  Value value = extractTileElement(pack, loc, store.getSource(),
                                                   {row, col});
                  Value slot = pack.create<arith::MulIOp>(loc, lane, pitch);
                  pack.create<memref::StoreOp>(loc, value, scratch, slot);
                });
            OpFoldResult oneAttr = rowBuilder.getIndexAttr(1);
            auto from = rowBuilder.create<memref::SubViewOp>(
                loc, scratch,
                ArrayRef<OpFoldResult>{rowBuilder.getIndexAttr(0)},
                ArrayRef<OpFoldResult>{count},
                ArrayRef<OpFoldResult>{rowBuilder.getIndexAttr(wordsPerBlock)});
            SmallVector<OpFoldResult> offsets{row, start},
                sizes{oneAttr, count}, steps{oneAttr, oneAttr};
            auto rowTy = memref::SubViewOp::inferRankReducedResultType(
                {ShapedType::kDynamic}, dst, offsets, sizes, steps);
            auto to = rowBuilder.create<memref::SubViewOp>(
                loc, cast<MemRefType>(rowTy), store.getDest(), offsets, sizes,
                steps);
            rowBuilder.create<hivm::StoreOp>(loc, TypeRange{}, from, to);
          });
      store.erase();
    });
  }
};
} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createLegalizeStridedDotStoresPass() {
  return std::make_unique<LegalizeStridedDotStores>();
}
