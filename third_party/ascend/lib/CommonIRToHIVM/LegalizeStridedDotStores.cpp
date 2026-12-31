// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
#include "ascend/include/CommonIRToHIVM/Passes.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Analysis/SliceWalk.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/ViewLikeInterfaceUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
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

// A static unit column stride lets Fixpipe write a contiguous row directly.
void specializeUnitColumnStride(
    OpBuilder &b, bufferization::MaterializeInDestinationOp store) {
  Value dest = store.getDest();
  auto view = dest.getDefiningOp<memref::SubViewOp>();
  if (view && (view.getSourceType().getRank() !=
                   cast<MemRefType>(dest.getType()).getRank() ||
               view.getStaticStrides().back() != 1))
    return;
  auto castOp = (view ? Value(view.getSource()) : dest)
                    .getDefiningOp<memref::ReinterpretCastOp>();
  if (!castOp || !castOp.getType().hasStaticShape())
    return;
  auto strides = castOp.getMixedStrides();
  auto column = dyn_cast<Value>(strides.back());
  if (!column)
    return;
  Value source = store.getSource();
  auto slice = source.getDefiningOp<tensor::ExtractSliceOp>();
  if (view) {
    // BiSheng needs a static accumulator shape inside the conditional copy.
    if (!slice ||
        slice.getSourceType().getShape() != castOp.getType().getShape() ||
        !llvm::all_of(slice.getStaticStrides(),
                      [](int64_t v) { return v == 1; }) ||
        !llvm::all_of(view.getStaticStrides(),
                      [](int64_t v) { return v == 1; }) ||
        slice.getMixedSizes() != view.getMixedSizes())
      return;
    source = slice.getSource();
  } else if (!cast<RankedTensorType>(source.getType()).hasStaticShape()) {
    return;
  }
  Location loc = store.getLoc();
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value contiguous =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, column, one);
  if (view) {
    auto match = [&](OpFoldResult field, int64_t expected) {
      Value value = getValueOrCreateConstantIndexOp(b, loc, field);
      Value bound = b.create<arith::ConstantIndexOp>(loc, expected);
      Value equal = b.createOrFold<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                  value, bound);
      contiguous = b.createOrFold<arith::AndIOp>(loc, contiguous, equal);
    };
    for (auto offset : slice.getMixedOffsets())
      match(offset, 0);
    for (auto offset : view.getMixedOffsets())
      match(offset, 0);
    for (auto [size, extent] :
         llvm::zip(view.getMixedSizes(), castOp.getType().getShape()))
      match(size, extent);
  }
  auto branch = b.create<scf::IfOp>(loc, contiguous, true);
  b.setInsertionPoint(branch.thenYield());
  auto type = castOp.getType();
  auto layoutStrides = llvm::to_vector(castOp.getStaticStrides());
  layoutStrides.back() = 1;
  strides.back() = b.getIndexAttr(1);
  auto layout = StridedLayoutAttr::get(
      b.getContext(), castOp.getStaticOffsets().front(), layoutStrides);
  auto unitTy = MemRefType::get(type.getShape(), type.getElementType(), layout,
                                type.getMemorySpace());
  Value unit = b.create<memref::ReinterpretCastOp>(
      loc, unitTy, castOp.getSource(), castOp.getMixedOffsets().front(),
      castOp.getMixedSizes(), strides);
  IRMapping mapping;
  mapping.map(store.getSource(), source);
  mapping.map(dest, unit);
  b.clone(*store, mapping);
  b.setInsertionPoint(branch.elseYield());
}

bool isSoftwareStorageFloat(Type ty) {
  return ty.isF64() || isa<Float8E4M3FNType, Float8E4M3FNUZType, Float8E5M2Type,
                           Float8E5M2FNUZType>(ty);
}

bool isRawStoragePair(MemRefType logical, MemRefType raw) {
  Type elem = logical.getElementType();
  return isSoftwareStorageFloat(elem) &&
         raw.getElementType().isInteger(elem.getIntOrFloatBitWidth()) &&
         logical.getShape() == raw.getShape() &&
         logical.getLayout() == raw.getLayout() &&
         logical.getMemorySpace() == raw.getMemorySpace();
}

bool isKernelEntry(func::FuncOp func) {
  if (!func.isPublic() || func.getFunctionType().getNumResults() != 0)
    return false;
  // ttadapter emits global_kernel and marks the kernel's tensor arguments.
  return func->hasAttr("global_kernel") || func->hasAttr("hacc.entry") ||
         llvm::any_of(func.getArguments(), [&](BlockArgument arg) {
           return bool(func.getArgAttr(arg.getArgNumber(), "tt.tensor_kind"));
         });
}

// Rewrites top-level func.func memref<?xf8*/f64> arguments whose only uses are
// builtin.unrealized_conversion_cast to width-matched integer memref<?xi8/i64>
// directly to integer memref arguments. Removing the cast lets BiShengIR's
// hivm-bind-sub-block split 2:1 AIV sub-blocks on typed FP8/FP64 kernels
// without spilling UB, while keeping GM pointer ABI and arg attrs unchanged.
void legalizeSoftwareStorageMemRefArgs(ModuleOp module) {
  for (auto func : module.getOps<func::FuncOp>()) {
    if (func.empty() || !isKernelEntry(func) ||
        !SymbolTable::symbolKnownUseEmpty(func, module))
      continue;
    Block &entry = func.front();
    SmallVector<Type> newInputs(func.getFunctionType().getInputs().begin(),
                                func.getFunctionType().getInputs().end());
    bool changed = false;
    for (BlockArgument arg : entry.getArguments()) {
      auto srcTy = dyn_cast<MemRefType>(arg.getType());
      if (!srcTy || !isSoftwareStorageFloat(srcTy.getElementType()) ||
          arg.use_empty())
        continue;
      MemRefType expectedDstTy;
      SmallVector<UnrealizedConversionCastOp> casts;
      bool allRawCasts = true;
      for (Operation *user : arg.getUsers()) {
        auto castOp = dyn_cast<UnrealizedConversionCastOp>(user);
        if (!castOp || castOp.getNumOperands() != 1 ||
            castOp.getNumResults() != 1) {
          allRawCasts = false;
          break;
        }
        auto dstTy = dyn_cast<MemRefType>(castOp.getResult(0).getType());
        if (!dstTy || !isRawStoragePair(srcTy, dstTy)) {
          allRawCasts = false;
          break;
        }
        if (!expectedDstTy)
          expectedDstTy = dstTy;
        else if (expectedDstTy != dstTy) {
          allRawCasts = false;
          break;
        }
        casts.push_back(castOp);
      }
      if (!allRawCasts || !expectedDstTy)
        continue;
      newInputs[arg.getArgNumber()] = expectedDstTy;
      arg.setType(expectedDstTy);
      for (UnrealizedConversionCastOp castOp : casts) {
        castOp.getResult(0).replaceAllUsesWith(arg);
        castOp.erase();
      }
      changed = true;
    }
    if (changed)
      func.setFunctionType(FunctionType::get(
          module.getContext(), newInputs, func.getFunctionType().getResults()));
  }
}

struct LegalizeStridedDotStores
    : triton::impl::LegalizeStridedDotStoresBase<LegalizeStridedDotStores> {
  void runOnOperation() override {
    // TritonToUnstructured can lower tt.bitcast on software-storage base
    // pointers (!tt.ptr<f8*/f64> -> !tt.ptr<i8/i64>) into arith.bitcast on
    // memref, which BiShengIR rejects during GM scope propagation. Rewrite to
    // builtin.unrealized_conversion_cast to match structured pointer lowering.
    IRRewriter rewriter(&getContext());
    getOperation().walk([&](arith::BitcastOp bitcast) {
      auto src = dyn_cast<MemRefType>(bitcast.getIn().getType());
      auto dst = dyn_cast<MemRefType>(bitcast.getType());
      if (src && dst &&
          (isRawStoragePair(src, dst) || isRawStoragePair(dst, src))) {
        rewriter.setInsertionPoint(bitcast);
        rewriter.replaceOpWithNewOp<UnrealizedConversionCastOp>(
            bitcast, TypeRange{bitcast.getType()}, ValueRange{bitcast.getIn()});
      }
    });
    legalizeSoftwareStorageMemRefArgs(getOperation());

    getOperation().walk([](bufferization::MaterializeInDestinationOp store) {
      auto dst = dyn_cast<MemRefType>(store.getDest().getType());
      if (!dst || (dst.getRank() != 2 && dst.getRank() != 3) ||
          !dst.getElementType().isInteger(32))
        return;
      if (auto space =
              dyn_cast_if_present<hivm::AddressSpaceAttr>(dst.getMemorySpace()))
        if (space.getAddressSpace() != hivm::AddressSpace::GM)
          return;
      SmallVector<int64_t> strides;
      int64_t offset;
      if (failed(dst.getStridesAndOffset(strides, offset)) ||
          strides.back() == 1 || !comesFromInt8Dot(store.getSource()))
        return;

      // NZ2ND Fixpipe only takes a GM row stride. Scatter the row with MTE3
      // instead: scalar GM stores can lose updates when adjacent programs
      // modify different words in the same cache line.
      auto scopeOp = store->getParentOfType<scope::ScopeOp>();
      if (scopeOp) {
        auto core = scopeOp->getAttrOfType<hivm::TCoreTypeAttr>(
            hivm::TCoreTypeAttr::name);
        // UB scatter operations require a vector core.
        if (!core || core.getTcoretype() != hivm::TCoreType::VECTOR)
          return;
      }
      OpBuilder b(store);
      if (ShapedType::isDynamic(strides.back()))
        specializeUnitColumnStride(b, store);
      Location loc = store.getLoc();
      // Keep the entire copy on the vector core. Otherwise CANN can insert
      // a cube/vector handshake for every tensor.extract in the inner loop.
      if (!scopeOp) {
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
      unsigned rank = dst.getRank();
      SmallVector<Value> lbs(rank, zero), ubs, loopSteps(rank, one);
      for (unsigned d = 0; d < rank; ++d)
        ubs.push_back(b.createOrFold<memref::DimOp>(loc, store.getDest(), d));
      Value cols = ubs.back();
      loopSteps.back() = chunk;
      scf::buildLoopNest(
          b, loc, lbs, ubs, loopSteps,
          [&](OpBuilder &rowBuilder, Location loc, ValueRange iv) {
            Value start = iv.back();
            Value remaining =
                rowBuilder.create<arith::SubIOp>(loc, cols, start);
            Value count =
                rowBuilder.create<arith::MinSIOp>(loc, remaining, chunk);
            scf::buildLoopNest(
                rowBuilder, loc, zero, count, one,
                [&](OpBuilder &pack, Location loc, ValueRange lanes) {
                  Value lane = lanes.front();
                  Value col = pack.create<arith::AddIOp>(loc, start, lane);
                  SmallVector<Value> coords(iv.drop_back());
                  coords.push_back(col);
                  Value value =
                      extractTileElement(pack, loc, store.getSource(), coords);
                  Value slot = pack.create<arith::MulIOp>(loc, lane, pitch);
                  pack.create<memref::StoreOp>(loc, value, scratch, slot);
                });
            OpFoldResult oneAttr = rowBuilder.getIndexAttr(1);
            auto from = rowBuilder.create<memref::SubViewOp>(
                loc, scratch,
                ArrayRef<OpFoldResult>{rowBuilder.getIndexAttr(0)},
                ArrayRef<OpFoldResult>{count},
                ArrayRef<OpFoldResult>{rowBuilder.getIndexAttr(wordsPerBlock)});
            SmallVector<OpFoldResult> offsets(iv.begin(), iv.end());
            SmallVector<OpFoldResult> sizes(rank - 1, oneAttr);
            sizes.push_back(count);
            SmallVector<OpFoldResult> subSteps(rank, oneAttr);
            auto rowTy = memref::SubViewOp::inferRankReducedResultType(
                {ShapedType::kDynamic}, dst, offsets, sizes, subSteps);
            auto to = rowBuilder.create<memref::SubViewOp>(
                loc, cast<MemRefType>(rowTy), store.getDest(), offsets, sizes,
                subSteps);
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
