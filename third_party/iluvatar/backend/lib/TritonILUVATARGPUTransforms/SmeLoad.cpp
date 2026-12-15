/*
 * Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
 * All Rights Reserved.
 *
 *    Licensed under the Apache License, Version 2.0 (the "License"); you may
 *    not use this file except in compliance with the License. You may obtain
 *    a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 *    Unless required by applicable law or agreed to in writing, software
 *    distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *    WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *    License for the specific language governing permissions and limitations
 *    under the License.
 */

#include "Dialect/TritonILUVATARGPU/IR/CorexCapabilities.h"
#include "Dialect/TritonILUVATARGPU/IR/CorexConstants.h"
#include "Dialect/TritonILUVATARGPU/Utility/CommonUtils.h"
#include "TritonILUVATARGPUTransforms/CorexSmeTile.h"
#include "TritonILUVATARGPUTransforms/Passes.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <memory>
#include <vector>

namespace mlir {
namespace triton {
namespace gpu {

namespace {

Value cloneMaskComputation(Value root, PatternRewriter &rewriter) {
  auto withSmeMaskEncoding = [](Type type) -> Type {
    auto tensorTy = dyn_cast<RankedTensorType>(type);
    if (!tensorTy)
      return type;
    Attribute encoding = tensorTy.getEncoding();
    MLIRContext *ctx = encoding.getContext();
    if (auto slice = dyn_cast<SliceEncodingAttr>(encoding)) {
      if (auto parent = dyn_cast<BlockedEncodingAttr>(slice.getParent())) {
        auto newParent = BlockedEncodingAttr::get(
            ctx, parent.getSizePerThread(), parent.getThreadsPerWarp(),
            parent.getWarpsPerCTA(), parent.getOrder(), parent.getCTALayout(),
            /*smeMask=*/true, parent.getSmeWarpsPerCTA(), parent.getLoadType());
        return RankedTensorType::get(
            tensorTy.getShape(), tensorTy.getElementType(),
            SliceEncodingAttr::get(ctx, slice.getDim(), newParent));
      }
    }
    if (auto blocked = dyn_cast<BlockedEncodingAttr>(encoding)) {
      auto newEncoding = BlockedEncodingAttr::get(
          ctx, blocked.getSizePerThread(), blocked.getThreadsPerWarp(),
          blocked.getWarpsPerCTA(), blocked.getOrder(), blocked.getCTALayout(),
          /*smeMask=*/true, blocked.getSmeWarpsPerCTA(), blocked.getLoadType());
      return RankedTensorType::get(tensorTy.getShape(),
                                   tensorTy.getElementType(), newEncoding);
    }
    return type;
  };

  IRMapping mapping;
  std::function<Value(Value)> cloneValue = [&](Value value) -> Value {
    if (Value mapped = mapping.lookupOrNull(value))
      return mapped;
    Operation *def = value.getDefiningOp();
    if (!def)
      return value;
    if (def->getNumRegions() != 0 || !mlir::isMemoryEffectFree(def))
      return value;
    for (Value operand : def->getOperands())
      mapping.map(operand, cloneValue(operand));
    Operation *cloned = rewriter.clone(*def, mapping);
    for (auto [oldResult, newResult] :
         llvm::zip_equal(def->getResults(), cloned->getResults())) {
      newResult.setType(withSmeMaskEncoding(newResult.getType()));
      mapping.map(oldResult, newResult);
    }
    if (auto constant = dyn_cast<arith::ConstantOp>(cloned)) {
      if (auto dense = dyn_cast<DenseElementsAttr>(constant.getValue())) {
        auto resultTy = cast<ShapedType>(constant.getResult().getType());
        constant->setAttr("value", dense.reshape(resultTy));
      }
    }
    return mapping.lookup(value);
  };
  return cloneValue(root);
}

// One warp tile is one hardware tile, so an ordinary reader loads the SME
// allocation directly.
LocalLoadOp createOrdinarySharedLoad(PatternRewriter &rewriter, Location loc,
                                     LocalAllocOp alloc,
                                     RankedTensorType resultTy) {
  return LocalLoadOp::create(rewriter, loc, resultTy, alloc.getResult());
}

class BlockedToSME : public mlir::RewritePattern {
  gpu::CorexGeneration gen;

public:
  BlockedToSME(MLIRContext *context, gpu::CorexGeneration gen)
      : RewritePattern(LoadOp::getOperationName(), 1, context), gen(gen) {}
  mlir::LogicalResult
  matchAndRewrite(Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    if (gpu::isUnknown(gen))
      return failure();
    // Every SME layout this pass builds names the tile addressing of the
    // generation it is compiled for, so a device without one has no SME path.
    CorexGeneration generation = gen;
    auto loadOp = dyn_cast<LoadOp>(op);
#ifdef __ILUVATAR_TLE__
    Attribute explicitEncoding;
    if (failed(inferTleExplicitMemoryEncoding(op, explicitEncoding)) ||
        explicitEncoding)
      return failure();
#endif
    if (auto retTy =
            mlir::dyn_cast<RankedTensorType>(loadOp.getResult().getType()))
      if (auto enc = mlir::dyn_cast<BlockedEncodingAttr>(retTy.getEncoding()))
        if (enc.getIsSme())
          return failure();
    // only use sme for dot_load
    if (loadOp.getResult().use_empty())
      return failure();

    LocalAllocOp localAlloc;
    ConvertLayoutOp convertLayout;
    TransOp transOp;
    RankedTensorType tensorType;
    DotOperandEncodingAttr dotOpEnc;
    auto capture = [&](Type type) {
      auto tensor = dyn_cast<RankedTensorType>(type);
      auto dot = tensor ? dyn_cast<DotOperandEncodingAttr>(tensor.getEncoding())
                        : DotOperandEncodingAttr();
      if (!dot || !dot.getUseSme())
        return false;
      tensorType = tensor;
      dotOpEnc = dot;
      return true;
    };
    // Select a real SME reader, independent of the load's use-list order.
    // A pre-existing allocation takes precedence over register conversions.
    for (Operation *user : loadOp.getResult().getUsers()) {
      auto alloc = dyn_cast<LocalAllocOp>(user);
      if (!alloc)
        continue;
      for (Operation *reader : alloc.getResult().getUsers())
        if (auto load = dyn_cast<LocalLoadOp>(reader))
          if (capture(load.getType())) {
            localAlloc = alloc;
            break;
          }
      if (localAlloc)
        break;
    }
    if (!localAlloc) {
      for (Operation *user : loadOp.getResult().getUsers()) {
        auto cvt = dyn_cast<ConvertLayoutOp>(user);
        if (!cvt)
          continue;
        // Prefer the transpose so all direct/transpose readers can use one
        // allocation, including dot(x, x.T).
        if (cvt.getResult().hasOneUse()) {
          auto trans = dyn_cast<TransOp>(*cvt->getUsers().begin());
          if (trans && trans.getOrder() == ArrayRef<int32_t>({1, 0}) &&
              capture(trans.getType())) {
            convertLayout = cvt;
            transOp = trans;
            break;
          }
        }
        if (!convertLayout && capture(cvt.getType()))
          convertLayout = cvt;
      }
    }

    // Determine whether sme can be used
    if (!dotOpEnc || (dotOpEnc.getUseSme() == 0))
      return failure();
    auto mmaOpEnc =
        mlir::dyn_cast<IluvatarMmaEncodingAttr>(dotOpEnc.getParent());
    if (!mmaOpEnc)
      return failure();
    auto oldRetType =
        mlir::dyn_cast<RankedTensorType>(loadOp.getResult().getType());
    auto oldRetEncod =
        mlir::dyn_cast<BlockedEncodingAttr>(oldRetType.getEncoding());
    if (!oldRetEncod)
      return failure();
    if (oldRetType.getRank() != 2)
      return failure();
    bool isMR = gpu::isMR(gen);
    bool isI8RowXfb8 = isMR && oldRetType.getElementType().isInteger(8) &&
                       oldRetEncod.getOrder()[0] != 0;
    if (isI8RowXfb8 && transOp &&
        (loadOp.getMask() || !loadOp.getBoundaryCheck().empty())) {
      return failure();
    }

    auto isDirectSmeConvert = [](Operation *user) {
      auto cvt = dyn_cast<ConvertLayoutOp>(user);
      if (!cvt)
        return false;
      auto resultTy = dyn_cast<RankedTensorType>(cvt.getType());
      if (!resultTy)
        return false;
      auto dot = dyn_cast<DotOperandEncodingAttr>(resultTy.getEncoding());
      return dot && dot.getUseSme() != 0;
    };
    bool needsOrdinaryReader =
        llvm::any_of(loadOp.getResult().getUsers(), [&](Operation *user) {
          if (localAlloc)
            return user != localAlloc.getOperation();
          if (isDirectSmeConvert(user))
            return false;
          auto cvt = dyn_cast<ConvertLayoutOp>(user);
          if (!cvt || !cvt.getResult().hasOneUse())
            return true;
          auto trans = dyn_cast<TransOp>(*cvt->getUsers().begin());
          if (!trans || trans.getOrder() != ArrayRef<int32_t>({1, 0}))
            return true;
          auto dot =
              dyn_cast<DotOperandEncodingAttr>(trans.getType().getEncoding());
          return !dot || !dot.getUseSme();
        });

    // Only these 16-bit physical formats have an ordinary-reader path.
    // Reject unsupported sharing before creating or mutating any IR.
    bool canShareSme = ILUVATAR::supportsOrdinarySmeReaders(
        generation, oldRetType.getElementType());
    if (needsOrdinaryReader && !canShareSme)
      return failure();

    if (localAlloc) {
      // Existing ordinary local readers have their own shared-format contract.
      // Only adopt allocations whose existing readers are SME dot operands.
      for (Operation *user : localAlloc.getResult().getUsers()) {
        auto reader = dyn_cast<LocalLoadOp>(user);
        auto dot = reader ? dyn_cast<DotOperandEncodingAttr>(
                                reader.getType().getEncoding())
                          : DotOperandEncodingAttr();
        if (!dot || !dot.getUseSme())
          return failure();
      }
    }
    // Everything built below carries this generation's tile addressing, which
    // is what makes the layout say "SME" at all.
    unsigned loadType = corexDefaultTileLoad(gen);

    Value in_stride = loadOp.getInputStride();
    if (!in_stride)
      in_stride = mlir::arith::ConstantIntOp::create(rewriter, loadOp.getLoc(),
                                                     dotOpEnc.getUseSme(), 32);
    if (in_stride.getType().isInteger(64))
      in_stride = arith::TruncIOp::create(rewriter, loadOp.getLoc(),
                                          rewriter.getI32Type(), in_stride);

    auto retShape = oldRetType.getShape();
    auto mod = op->getParentOfType<ModuleOp>();
    int numWarps = lookupNumWarps(mod);
    int numCTAs = TritonGPUDialect::getNumCTAs(mod);

    if (isI8RowXfb8 && transOp && loadOp.getResult().hasOneUse()) {
      // Sink the value transpose through the load:
      //
      //   trans(load(ptr[N,K] row-major))
      //     -> load(trans(ptr)[K,N] col-major)
      //
      // The transposed pointer is a genuine col-major view of the same
      // row-contiguous storage: addr(k,n) = k + n*K. This lets G2S use the
      // GF(2)-linear colxfb8 layout and avoids exposing the non-linear rowxfb8
      // surrogate through memdesc_trans.
      auto loc = loadOp.getLoc();
      auto *ctx = oldRetType.getContext();
      SmallVector<int32_t> order({1, 0});
      Value transPtr = TransOp::create(rewriter, loc, loadOp.getPtr(), order);
      auto transPtrTy = mlir::cast<RankedTensorType>(transPtr.getType());
      auto transPtrEnc =
          mlir::cast<BlockedEncodingAttr>(transPtrTy.getEncoding());

      // Rebuild the SME encoding from the transposed shape/order so the SME
      // warp distribution is computed for the col tile (64x16 for int8).
      auto transDist = getSmeTileDistribution(
          ctx, oldRetType.getElementType(), transPtrTy.getShape(),
          transPtrEnc.getOrder(), numWarps, numCTAs, loadType);
      auto transSmeEnc = BlockedEncodingAttr::get(
          ctx, /*smeMask=*/false, numWarps, oldRetType.getElementType(),
          transPtrTy.getShape(), transPtrEnc.getOrder(),
          transDist.sizePerThread, transDist.threadsPerWarp,
          transDist.warpsPerCTA, numCTAs, loadType);
      auto smePtrTy = RankedTensorType::get(
          transPtrTy.getShape(), transPtrTy.getElementType(), transSmeEnc);
      Value smePtr = ConvertLayoutOp::create(rewriter, loc, smePtrTy, transPtr);
      auto transLoadTy = RankedTensorType::get(
          transPtrTy.getShape(), oldRetType.getElementType(), transSmeEnc);
      auto transLoad =
          LoadOp::create(rewriter, loc, transLoadTy, smePtr, Value(), Value(),
                         loadOp.getBoundaryCheckAttr(), loadOp.getPaddingAttr(),
                         loadOp.getCache(), loadOp.getEvict(),
                         loadOp.getIsVolatile(), in_stride);

      auto sharedMemorySpace = SharedMemorySpaceAttr::get(ctx);
      auto sharedOrder = getOrderForMemory(transLoadTy);
      auto ctaLayout = getCTALayout(transSmeEnc);
      auto sharedEnc = SwizzledSharedEncodingAttr::get(
          ctx, dotOpEnc, transLoadTy.getShape(), sharedOrder, ctaLayout,
          oldRetType.getElementType(), /*needTrans=*/false);
      auto allocTy =
          MemDescType::get(transLoadTy.getShape(), oldRetType.getElementType(),
                           sharedEnc, sharedMemorySpace);
      auto alloc =
          LocalAllocOp::create(rewriter, loc, allocTy, transLoad.getResult());
      auto localLoad =
          LocalLoadOp::create(rewriter, loc, tensorType, alloc.getResult());

      rewriter.replaceOp(transOp, localLoad.getResult());
      rewriter.eraseOp(convertLayout);
      rewriter.eraseOp(op);
      return success();
    }

    auto smeDist = getSmeTileDistribution(
        oldRetType.getContext(), oldRetType.getElementType(), retShape,
        oldRetEncod.getOrder(), numWarps, numCTAs, loadType);
    BlockedEncodingAttr smeEnc;
    smeEnc = BlockedEncodingAttr::get(
        oldRetType.getContext(), /*smeMask=*/false, numWarps,
        oldRetType.getElementType(), retShape, oldRetEncod.getOrder(),
        smeDist.sizePerThread, smeDist.threadsPerWarp, smeDist.warpsPerCTA,
        numCTAs, loadType);

    auto newRetType =
        RankedTensorType::get(retShape, oldRetType.getElementType(), smeEnc);
    // loadOp need operand encoding equal result encoding
    // ptr operand
    Value ptr = loadOp.getPtr();
    auto oldPtrType = mlir::dyn_cast<RankedTensorType>(ptr.getType());
    auto newPtrEncoding = BlockedEncodingAttr::get(
        oldPtrType.getContext(), /*smeMask=*/false, numWarps,
        oldRetType.getElementType(), oldPtrType.getShape(),
        oldRetEncod.getOrder(), smeDist.sizePerThread, smeDist.threadsPerWarp,
        smeDist.warpsPerCTA, numCTAs, loadType);
    auto newPtrType = RankedTensorType::get(
        oldPtrType.getShape(), oldPtrType.getElementType(), newPtrEncoding);
    ptr = ConvertLayoutOp::create(rewriter, ptr.getLoc(), newPtrType, ptr);
    // LoadOp requires ptr/mask/other/result encodings to match. The cloned mask
    // DAG carries smeMask=true up to this final conversion; ptr-side ranges
    // carry the same loadType with smeMask=false.
    Value mask = loadOp.getMask();
    if (mask) {
      // A typical K-tail mask and its pointer share the same make_range. Clone
      // the pure mask DAG before assigning the SME encoding so the pointer-only
      // make_range canonicalization cannot also zero the predicate range.
      mask = cloneMaskComputation(mask, rewriter);
      auto oldMaskType = mlir::dyn_cast<RankedTensorType>(mask.getType());
      auto newMaskEncoding = BlockedEncodingAttr::get(
          oldMaskType.getContext(), /*smeMask=*/false, numWarps,
          oldRetType.getElementType(), oldMaskType.getShape(),
          oldRetEncod.getOrder(), smeDist.sizePerThread, smeDist.threadsPerWarp,
          smeDist.warpsPerCTA, numCTAs, loadType);
      auto newMaskType =
          RankedTensorType::get(oldMaskType.getShape(),
                                oldMaskType.getElementType(), newMaskEncoding);
      mask =
          ConvertLayoutOp::create(rewriter, mask.getLoc(), newMaskType, mask);
    }
    Value other = loadOp.getOther();
    if (other) {
      auto oldOtherType = mlir::dyn_cast<RankedTensorType>(other.getType());
      auto newOtherEncoding = BlockedEncodingAttr::get(
          oldOtherType.getContext(), /*smeMask=*/false, numWarps,
          oldRetType.getElementType(), oldOtherType.getShape(),
          oldRetEncod.getOrder(), smeDist.sizePerThread, smeDist.threadsPerWarp,
          smeDist.warpsPerCTA, numCTAs, loadType);
      auto newOtherType = RankedTensorType::get(oldOtherType.getShape(),
                                                oldOtherType.getElementType(),
                                                newOtherEncoding);
      other = ConvertLayoutOp::create(rewriter, other.getLoc(), newOtherType,
                                      other);
    }

    auto newload =
        LoadOp::create(rewriter, loadOp.getLoc(), newRetType, ptr, mask, other,
                       loadOp.getBoundaryCheckAttr(), loadOp.getPaddingAttr(),
                       loadOp.getCache(), loadOp.getEvict(),
                       loadOp.getIsVolatile(), in_stride);

    if (localAlloc || transOp || (canShareSme && needsOrdinaryReader)) {
      auto loc = loadOp.getLoc();
      if (localAlloc) {
        // Keep the producer at the old global load so it dominates all readers.
        localAlloc->moveAfter(newload);
        localAlloc.getSrcMutable().assign(newload.getResult());
      } else {
        auto sharedEnc = SwizzledSharedEncodingAttr::get(
            getContext(), dotOpEnc, oldRetType.getShape(),
            getOrderForMemory(oldRetType), getCTALayout(oldRetEncod),
            oldRetType.getElementType(), /*needTrans=*/bool(transOp));
        auto allocTy = MemDescType::get(
            oldRetType.getShape(), oldRetType.getElementType(), sharedEnc,
            SharedMemorySpaceAttr::get(getContext()));
        localAlloc =
            LocalAllocOp::create(rewriter, loc, allocTy, newload.getResult());

        for (Operation *user : llvm::to_vector(loadOp.getResult().getUsers())) {
          auto cvt = dyn_cast<ConvertLayoutOp>(user);
          if (!cvt)
            continue;
          auto trans = cvt.getResult().hasOneUse()
                           ? dyn_cast<TransOp>(*cvt->getUsers().begin())
                           : TransOp();
          auto resultTy = trans ? trans.getType() : cvt.getType();
          auto dot = dyn_cast<DotOperandEncodingAttr>(resultTy.getEncoding());
          if (!dot || !dot.getUseSme() ||
              (trans && trans.getOrder() != ArrayRef<int32_t>({1, 0})))
            continue;

          // Keep S2R at the original consumer to avoid extending fragment
          // live ranges. Direct and transposed readers share one allocation.
          rewriter.setInsertionPoint(cvt);
          Value view = localAlloc.getResult();
          if (trans)
            view = MemDescTransOp::create(rewriter, loc, view,
                                          ArrayRef<int32_t>({1, 0}));
          auto reader = LocalLoadOp::create(rewriter, loc, resultTy, view);
          if (trans) {
            rewriter.replaceOp(trans, reader.getResult());
            rewriter.eraseOp(cvt);
          } else {
            rewriter.replaceOp(cvt, reader.getResult());
          }
        }
      }

      if (op->use_empty()) {
        rewriter.eraseOp(op);
      } else if (canShareSme) {
        rewriter.setInsertionPointAfter(localAlloc);
        auto ordinary =
            createOrdinarySharedLoad(rewriter, loc, localAlloc, oldRetType);
        rewriter.replaceOp(op, ordinary.getResult());
      } else {
        // Preserve the legacy non-sharing path for other physical formats.
        rewriter.setInsertionPoint(loadOp);
        auto ordinary = LoadOp::create(
            rewriter, loc, oldRetType, loadOp.getPtr(), loadOp.getMask(),
            loadOp.getOther(), loadOp.getBoundaryCheckAttr(),
            loadOp.getPaddingAttr(), loadOp.getCache(), loadOp.getEvict(),
            loadOp.getIsVolatile(), loadOp.getInputStride());
        rewriter.replaceOp(op, ordinary.getResult());
      }
      return success();
    }

    rewriter.replaceOpWithNewOp<ConvertLayoutOp>(op, oldRetType,
                                                 newload.getResult());
    return success();
  }
};
} // namespace

#define GEN_PASS_DECL_TRITONILUVATARGPUSMELOAD
#define GEN_PASS_DEF_TRITONILUVATARGPUSMELOAD
#include "TritonILUVATARGPUTransforms/Passes.h.inc"

struct TritonILUVATARGPUSmeLoadPass
    : public impl::TritonILUVATARGPUSmeLoadBase<TritonILUVATARGPUSmeLoadPass> {
  using Base = impl::TritonILUVATARGPUSmeLoadBase<TritonILUVATARGPUSmeLoadPass>;

  TritonILUVATARGPUSmeLoadPass() = default;
  explicit TritonILUVATARGPUSmeLoadPass(int computeCapability) {
    this->computeCapability = computeCapability;
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();

    auto gen = gpu::corexGenerationFromCapability(this->computeCapability);
    mlir::RewritePatternSet patterns(context);
    patterns.add<BlockedToSME>(context, gen);
    if (mlir::applyPatternsGreedily(m, std::move(patterns)).failed())
      signalPassFailure();
  }
};

} // namespace gpu
} // namespace triton
} // namespace mlir

namespace mlir {

std::unique_ptr<Pass>
createTritonILUVATARGPUSmeLoadPass(int computeCapability) {
  return std::make_unique<triton::gpu::TritonILUVATARGPUSmeLoadPass>(
      computeCapability);
}

} // namespace mlir
