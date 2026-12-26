/*
 * Copyright (c) 2023 NVIDIA Corporation & Affiliates. All rights reserved.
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

#include "TritonHCUGPUTransforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include <algorithm>

namespace mlir {

#define GEN_PASS_DEF_TRITONHCUGPUOPTIMIZEEPILOGUE
#include "TritonHCUGPUTransforms/Passes.h.inc"

namespace {

bool isOneOperandElementwiseOp(Operation *op) {
  if (llvm::isa<arith::ExtFOp, arith::ExtSIOp, arith::ExtUIOp, arith::FPToSIOp,
                arith::FPToUIOp, arith::NegFOp, arith::SIToFPOp,
                arith::TruncFOp, arith::TruncIOp, arith::UIToFPOp>(op))
    return true;
  if (llvm::isa<math::AbsFOp, math::AbsIOp, math::AtanOp, math::Atan2Op,
                math::CeilOp, math::CosOp, math::SinOp,
                math::CountLeadingZerosOp, math::CountTrailingZerosOp,
                math::CtPopOp, math::ErfOp, math::ExpOp, math::Exp2Op,
                math::ExpM1Op, math::FloorOp, math::LogOp, math::Log10Op,
                math::Log1pOp, math::Log2Op, math::SqrtOp, math::RsqrtOp,
                math::TanhOp>(op))
    return true;
  if (llvm::isa<triton::IntToPtrOp, triton::PtrToIntOp, triton::BitcastOp,
                triton::FpToFpOp>(op))
    return true;
  if (auto externElementwiseOp = dyn_cast<triton::ExternElementwiseOp>(op))
    return op->getNumOperands() == 1 && op->getNumResults() == 1 &&
           externElementwiseOp.getPure();
  return false;
}

// Tries to optimize oldStoreOp with v_permlane*_swap instruction when possible.
// Returns null store op if not suitable.
static triton::StoreOp
usePermlaneSwapToOptimizeStore(PatternRewriter &rewriter, Value ptr, Value val,
                               Value mask, triton::StoreOp oldStoreOp) {
  auto ptrType = cast<RankedTensorType>(ptr.getType());
  auto valType = cast<RankedTensorType>(val.getType());

  // Create a new layout where each thread holds 8 consecutive elements, in
  // order to enable wide 128-bit global stores.
  std::optional<triton::LinearLayout> storeLL =
      triton::gpu::chooseMfmaLikeStoreLayout(valType);
  if (!storeLL)
    return nullptr;

  Attribute newEncoding = triton::gpu::LinearEncodingAttr::get(
      oldStoreOp.getContext(), storeLL.value());
  auto newPtrType = ptrType.cloneWithEncoding(newEncoding);
  Value newPtr = triton::gpu::ConvertLayoutOp::create(rewriter, ptr.getLoc(),
                                                      newPtrType, ptr);

  auto newValType = valType.cloneWithEncoding(newEncoding);
  Value newVal = triton::gpu::ConvertLayoutOp::create(rewriter, val.getLoc(),
                                                      newValType, val);

  Value newMask = mask;
  if (mask) {
    auto maskType = dyn_cast<RankedTensorType>(mask.getType());
    auto newMaskType = maskType.cloneWithEncoding(newEncoding);
    newMask = triton::gpu::ConvertLayoutOp::create(rewriter, mask.getLoc(),
                                                   newMaskType, mask);
  }

  return triton::StoreOp::create(rewriter, oldStoreOp.getLoc(), newPtr, newVal,
                                 newMask, oldStoreOp.getCache(),
                                 oldStoreOp.getEvict());
}

// convert(val) : xmma -> blocked
// elementWiseOp(val) : blocked
// ...
// elementWiseOp(val) : blocked
// tt.store(ptr, val, mask, ...) : blocked
// ==>
// convert(ptr) : blocked -> xmma
// convert(mask) : blocked -> xmma
// elementWiseOp(val) : xmma
// ...
// elementWiseOp(val) : xmma
// tt.store(ptr, val, mask, ...) : xmma
//
// Keep the output in its owning wave. In an interleaved 16x16 MMAC a lane
// owns four adjacent columns. Move column bit 2 into the register dimension
// for 8 BF16 per store, then place the column lane bits first for coalescing.
static Attribute getWaveStoreLayout(RankedTensorType ty) {
  using namespace triton::gpu;
  auto mma = dyn_cast_or_null<AMDMfmaEncodingAttr>(ty.getEncoding());
  if (!mma || ty.getRank() != 2 || !ty.getElementType().isBF16() ||
      mma.getVersion() != 3 || mma.getIsTransposed() ||
      mma.getMmacLayout() != MmacLayout::INTERLEAVE ||
      mma.getInstrShape()[0] != 16 || mma.getInstrShape()[1] != 16 ||
      mma.getWarpsPerCTA().back() != 1 || ty.getDimSize(1) < 32)
    return {};

  auto ll = mma.toLinearLayout(ty.getShape());
  auto bases = ll.getBases();
  auto &reg = bases[StringAttr::get(ty.getContext(), "register")];
  auto &lane = bases[StringAttr::get(ty.getContext(), "lane")];
  if (lane.size() != 6 || reg.size() < 3 || reg.size() > 7 || reg[0][1] != 1 ||
      reg[1][1] != 2 || reg[2][1] != 16 || lane[4][1] != 4 || lane[5][1] != 8)
    return {};
  std::swap(reg[2], lane[4]);
  std::rotate(lane.begin(), lane.begin() + 4, lane.end());
  return LinearEncodingAttr::get(
      ty.getContext(),
      triton::LinearLayout(std::move(bases),
                           llvm::to_vector(ll.getOutDimNames())));
}

struct WaveFP8Store : OpRewritePattern<triton::StoreOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::StoreOp store,
                                PatternRewriter &rewriter) const override {
    namespace ttg = triton::gpu;
    auto cvt = store.getValue().getDefiningOp<ttg::ConvertLayoutOp>();
    if (store.getMask() || !cvt || !cvt->hasOneUse() ||
        !isa<ttg::BlockedEncodingAttr>(cvt.getType().getEncoding()))
      return failure();
    auto ty = cvt.getSrc().getType();
    auto layout = getWaveStoreLayout(ty);
    auto trunc = cvt.getSrc().getDefiningOp<arith::TruncFOp>();
    if (!layout || !trunc)
      return failure();
    auto product = trunc.getIn().getDefiningOp<arith::MulFOp>();
    if (!product)
      return failure();
    auto loop = product.getLhs().getDefiningOp<scf::ForOp>();
    auto scales = product.getRhs().getDefiningOp<arith::MulFOp>();
    if (!loop || loop.getNumResults() != 1 || !scales)
      return failure();
    auto dot = loop.getBody()
                   ->getTerminator()
                   ->getOperand(0)
                   .getDefiningOp<triton::DotOp>();
    if (!dot || !isa<Float8E4M3FNType>(getElementTypeOrSelf(dot.getA())) ||
        !isa<Float8E4M3FNType>(getElementTypeOrSelf(dot.getB())))
      return failure();
    auto bc = scales.getRhs().getDefiningOp<triton::BroadcastOp>();
    auto expand = bc ? bc.getSrc().getDefiningOp<triton::ExpandDimsOp>()
                     : triton::ExpandDimsOp();
    if (!expand || expand.getAxis() != 0)
      return failure();
    auto scaleCvt = expand.getSrc().getDefiningOp<ttg::ConvertLayoutOp>();
    if (!scaleCvt || !scaleCvt->hasOneUse())
      return failure();
    auto load = scaleCvt.getSrc().getDefiningOp<triton::LoadOp>();
    auto slice = dyn_cast_or_null<ttg::SliceEncodingAttr>(
        scaleCvt.getType().getEncoding());
    if (!load || !load->hasOneUse() || load.getMask() || load.getOther() ||
        load.getIsVolatile() || !slice ||
        slice.getParent() != ty.getEncoding() ||
        !scaleCvt.getType().getElementType().isF32() ||
        !isa<RankedTensorType>(load.getPtr().getType()))
      return failure();

    // Retarget the single-use channel scale at its original program point.
    // Subsequent layout propagation rematerializes the index arithmetic.
    auto changeLayout = [&](Value v, Attribute enc) -> Value {
      auto newTy = cast<RankedTensorType>(v.getType()).cloneWithEncoding(enc);
      return ttg::ConvertLayoutOp::create(rewriter, v.getLoc(), newTy, v);
    };
    rewriter.setInsertionPoint(load);
    auto ptr = changeLayout(load.getPtr(), slice);
    auto direct =
        triton::LoadOp::create(rewriter, load.getLoc(), scaleCvt.getType(),
                               ValueRange{ptr}, load->getAttrs());
    rewriter.replaceOp(scaleCvt, direct.getResult());
    rewriter.eraseOp(load);

    rewriter.setInsertionPoint(store);
    auto dst = changeLayout(store.getPtr(), layout);
    auto val = changeLayout(cvt.getSrc(), layout);
    rewriter.modifyOpInPlace(store, [&] {
      store.getPtrMutable().assign(dst);
      store.getValueMutable().assign(val);
    });
    return success();
  }
};

// Store with xmma layout directly
//
// xmma layout is either MFMA or WMMA
class BypassEpilogueSMEM : public mlir::OpRewritePattern<triton::StoreOp> {

public:
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(triton::StoreOp stOp,
                  mlir::PatternRewriter &rewriter) const override {

    Value ptr = stOp.getPtr();
    Value val = stOp.getValue();
    Value mask = stOp.getMask();
    auto ptrType = dyn_cast<RankedTensorType>(ptr.getType());
    auto valType = dyn_cast<RankedTensorType>(val.getType());
    if (!ptrType || !valType ||
        !isa<triton::gpu::BlockedEncodingAttr>(ptrType.getEncoding()) ||
        !isa<triton::gpu::BlockedEncodingAttr>(valType.getEncoding()))
      return mlir::failure();

    llvm::SmallVector<mlir::Operation *> chainedOps;
    while (true) {
      auto chainedOp = val.getDefiningOp();
      if (!chainedOp)
        return mlir::failure();
      if (llvm::isa<triton::gpu::ConvertLayoutOp>(chainedOp))
        break;
      if (!chainedOp->hasOneUse())
        return mlir::failure();
      if (!isOneOperandElementwiseOp(chainedOp))
        return mlir::failure();
      val = chainedOp->getOperand(0);
      chainedOps.push_back(chainedOp);
    }

    auto cvtOp = val.getDefiningOp<triton::gpu::ConvertLayoutOp>();
    if (!cvtOp)
      return mlir::failure();

    auto encoding = cvtOp.getSrc().getType().getEncoding();
    if (!isa<triton::gpu::MmaEncodingTrait>(encoding))
      return mlir::failure();

    if (!cvtOp.getResult().hasOneUse())
      return mlir::failure();

    auto newEncoding =
        cast<RankedTensorType>(cvtOp.getSrc().getType()).getEncoding();

    auto newPtrType = ptrType.cloneWithEncoding(newEncoding);
    Value newPtr = triton::gpu::ConvertLayoutOp::create(rewriter, ptr.getLoc(),
                                                        newPtrType, ptr);

    auto newVal = cvtOp.getSrc();

    for (auto chainedOp : llvm::reverse(chainedOps)) {
      auto oldType =
          cast<mlir::RankedTensorType>(chainedOp->getResult(0).getType());
      chainedOp->setOperand(0, newVal);
      newVal = llvm::cast<mlir::TypedValue<RankedTensorType>>(
          chainedOp->getResult(0));

      auto newType = oldType.cloneWithEncoding(newEncoding);
      newVal.setType(newType);
    }

    Value newMask = mask;
    if (mask) {
      auto maskType = dyn_cast<RankedTensorType>(mask.getType());
      auto newMaskType = maskType.cloneWithEncoding(newEncoding);
      newMask = triton::gpu::ConvertLayoutOp::create(rewriter, mask.getLoc(),
                                                     newMaskType, mask);
    }
    triton::StoreOp newStoreOp =
        usePermlaneSwapToOptimizeStore(rewriter, newPtr, newVal, newMask, stOp);
    if (!newStoreOp) {
      newStoreOp =
          triton::StoreOp::create(rewriter, stOp.getLoc(), newPtr, newVal,
                                  newMask, stOp.getCache(), stOp.getEvict());
    }

    rewriter.replaceOp(stOp, newStoreOp);
    return mlir::success();
  }
};

} // anonymous namespace

class TritonHCUGPUOptimizeEpiloguePass
    : public impl::TritonHCUGPUOptimizeEpilogueBase<
          TritonHCUGPUOptimizeEpiloguePass> {

public:
  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();

    mlir::RewritePatternSet patterns(context);

    if (m->removeAttr("hcug.fp8_warp_epilogue"))
      patterns.add<WaveFP8Store>(context);
    else
      patterns.add<BypassEpilogueSMEM>(context);

    if (applyPatternsGreedily(m, std::move(patterns)).failed()) {
      signalPassFailure();
    }
  }
};

} // namespace mlir
