#include "PatternTritonGPUOpToLLVM.h"
#include "TritonILUVATARGPUToLLVM/Utility.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "triton/Conversion/TritonGPUToLLVM/TargetInfoBase.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"

namespace {

using namespace mlir;
using namespace mlir::triton;
struct MakeRangeOpConversion
    : public ConvertOpToLLVMPattern<triton::MakeRangeOp> {
  MakeRangeOpConversion(LLVMTypeConverter &converter,
                        const triton::ILUVATAR::TargetInfo &targetInfo,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern<triton::MakeRangeOp>(converter, benefit),
        targetInfo(targetInfo) {}
  LogicalResult
  matchAndRewrite(triton::MakeRangeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    RankedTensorType ty = op.getType();
    auto shape = ty.getShape();
    auto layout = ty.getEncoding();
    auto elemTy = ty.getElementType();
    assert(elemTy.isInteger(32));
    Value start = createIndexAttrConstant(rewriter, loc, elemTy, op.getStart());
    auto idxs = emitIndices(loc, rewriter, targetInfo, layout, ty, true);
    unsigned elems = idxs.size();
    SmallVector<Value> retVals(elems);
    auto sliEncoding =
        mlir::dyn_cast<::mlir::triton::gpu::SliceEncodingAttr>(layout);
    bool is_sme = false;
    if (sliEncoding) {
      auto resEncoding =
          mlir::dyn_cast<::mlir::triton::gpu::BlockedEncodingAttr>(
              sliEncoding.getParent());
      if (resEncoding && resEncoding.getIsSme() && !resEncoding.getSmeMask()) {
        is_sme = true;
      }
    } else if (auto resEncoding =
                   mlir::dyn_cast<::mlir::triton::gpu::BlockedEncodingAttr>(
                       layout)) {
      if (resEncoding.getIsSme() && !resEncoding.getSmeMask()) {
        is_sme = true;
      }
    }
    if (is_sme) {
      // The Corex global->shared engine addresses one hardware tile per warp
      // and every lane of that warp must hand it the same address, so a range
      // that feeds an SME pointer carries tile origins rather than per-lane
      // indices: evaluate the layout with the lane component pinned to zero.
      //
      // SmeLoad.cpp shapes the SME encoding so that one warp tile is exactly
      // one hardware tile, which puts an origin in every register and lets the
      // LLVM lowering read the tile addresses straight out of the pointer
      // tensor instead of re-deriving them from the row stride (see
      // emitIluvatarSmeTileLoads).
      auto *ctx = ty.getContext();
      auto ll = triton::gpu::toLinearLayout(ty);
      StringAttr kRegister = str_attr("register");
      StringAttr kWarp = str_attr("warp");
      Value warpId = LLVM::ILUVATAR::getOrCreateUniformWarpId(rewriter);
      assert(elems == static_cast<unsigned>(ll.getInDimSize(kRegister)));
      for (unsigned i = 0; i < elems; ++i) {
        SmallVector<std::pair<StringAttr, Value>> inIdx;
        for (StringAttr dim : ll.getInDimNames()) {
          if (dim == kRegister)
            inIdx.emplace_back(dim, b.i32_val(i));
          else if (dim == kWarp)
            inIdx.emplace_back(dim, warpId);
          else
            inIdx.emplace_back(dim, b.i32_val(0));
        }
        auto origin = applyLinearLayout(loc, rewriter, ll, inIdx);
        retVals[i] = b.add(origin[0].second, start);
      }
      rewriter.replaceOp(
          op, packLLElements(loc, getTypeConverter(), retVals, rewriter, ty));
      return success();
    }
    // TODO: slice layout has more elements than expected.
    // Unexpected behavior for make range, but generally OK when followed by
    // expand dims + broadcast. very weird behavior otherwise potentially.
    for (const auto &multiDim : llvm::enumerate(idxs)) {
      assert(multiDim.value().size() == 1);
      retVals[multiDim.index()] = b.add(multiDim.value()[0], start);
    }
    auto typeConverter = getTypeConverter();
    Value result = packLLElements(loc, typeConverter, retVals, rewriter, ty);
    rewriter.replaceOp(op, result);
    return success();
  }

private:
  const triton::ILUVATAR::TargetInfo &targetInfo;
};

} // namespace

void mlir::triton::ILUVATAR::populateMakeRangeOpToLLVMPattern(
    LLVMTypeConverter &typeConverter, const TargetInfo &targetInfo,
    RewritePatternSet &patterns, PatternBenefit benefit) {
  patterns.add<MakeRangeOpConversion>(typeConverter, targetInfo, benefit);
}
