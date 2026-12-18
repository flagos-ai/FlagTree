#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "TritonHCUGPUToLLVM/GCNAsmFormat.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "third_party/hcu/include/Dialect/TritonHCUGPU/Utility/CommonUtils.h"
#include "third_party/hcu/include/Utils/Utility.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/MLIRTypes.h"
#include "triton/Conversion/TritonGPUToLLVM/PatternTritonGPUOpToLLVM.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"

using namespace mlir;
using namespace mlir::triton;

// In distributed layouts, tensors are divided into CTA tiles.
// A CTA tile represents the smallest contiguous portion of a tensor that is
// distributed across all threads and warps within a workgroup. The ExtractSlice
// operation extracts a portion of the tensor that is a multiple of CTA tiles.

namespace {

struct ExtractSliceOpConversion
    : public ConvertOpToLLVMPattern<hcugpu::ExtractSliceOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult processLayout(hcugpu::ExtractSliceOp op, OpAdaptor adaptor,
                              ConversionPatternRewriter &rewriter) const {
    Location loc = op->getLoc();
    auto srcTy = cast<RankedTensorType>(op.getSource().getType());
    auto dstTy = cast<RankedTensorType>(op.getType());
    auto vals = unpackLLElements(loc, adaptor.getSource(), rewriter);
    auto offsets = op.getStaticOffsets();

    auto linearLayoutSrc = triton::gpu::toLinearLayout(srcTy);
    auto outDimNames = llvm::to_vector(linearLayoutSrc.getOutDimNames());
    // Call transposeOuts, to ensure that order of input and output tensor
    // element coordinates are compatible on stage 7 in algorithm below.
    auto linearLayoutDst =
        triton::gpu::toLinearLayout(dstTy).transposeOuts(outDimNames);

    // Algorithm:
    // 1. for every dst register
    // 2.   get dst element coordinates relative to tile start
    // 3.   add coordinates of tile start relative to parent tensor
    // 4.   find source register number which holds dst value
    // 5.   copy from corresponding src register
    auto ctx = rewriter.getContext();
    int rank = srcTy.getRank();
    StringAttr kReg = StringAttr::get(ctx, "register");
    auto dstRegBases = linearLayoutDst.getBases().lookup(kReg);

    // for every output register get element coords, copy corresponding src
    // register
    int dstRegNum = 1 << dstRegBases.size();
    SmallVector<Value> resultVals;

    // 1. for every dst register
    for (int regId = 0; regId < dstRegNum; ++regId) {
      // 2.   get dst element coordinates relative to tile start
      auto elemCoords = mlir::triton::HCU::getElemCoordinatesFromRegisters(
          linearLayoutDst, regId, ctx);
      // 3.   add coordinates of tile start relative to parent tensor
      for (int i = 0; i < rank; ++i)
        elemCoords[i].second += offsets[i];
      // 4.   find source register number which holds dst value
      std::optional<int> srcReg = mlir::triton::HCU::getRegFromCoordinates(
          linearLayoutSrc, elemCoords, ctx);
      assert(srcReg.has_value());

      // 5.   copy from corresponding src register
      resultVals.push_back(vals[srcReg.value()]);
    }

    Value ret = packLLElements(loc, this->getTypeConverter(), resultVals,
                               rewriter, dstTy);

    rewriter.replaceOp(op, ret);
    return success();
  }

  LogicalResult
  matchAndRewrite(hcugpu::ExtractSliceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcTy = op.getSource().getType();
    return processLayout(op, adaptor, rewriter);
  }
};
} // namespace

namespace mlir::triton::HCU {

void populateExtractSliceOpToLLVMPatterns(LLVMTypeConverter &typeConverter,
                                          RewritePatternSet &patterns,
                                          PatternBenefit benefit) {
  patterns.add<ExtractSliceOpConversion>(typeConverter, benefit);
}
} // namespace mlir::triton::HCU

namespace {

// hcug.lane_any: per-lane OR -> i1, register-only.
// Replaces `cmpf(ogt, tt.reduce(max, %x), 0.0)` for row-wise rescale gates:
// max(x) > 0 <=> any_owned(x > 0), emitting an fcmp+or chain over owned
// elements with zero LDS and zero barriers.
struct LaneAnyOpConversion : public ConvertOpToLLVMPattern<hcugpu::LaneAnyOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(hcugpu::LaneAnyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto b = TritonLLVMOpBuilder(loc, rewriter);
    auto srcTy = cast<RankedTensorType>(op.getSource().getType());
    if (!srcTy.getElementType().isF32())
      return rewriter.notifyMatchFailure(op, "f32 only");
    auto elems = unpackLLElements(loc, adaptor.getSource(), rewriter);
    if (elems.empty())
      return rewriter.notifyMatchFailure(op, "empty source");
    Value zero = b.f32_val(0.0f);
    Value acc = rewriter.create<LLVM::FCmpOp>(loc, LLVM::FCmpPredicate::ogt,
                                              elems[0], zero);
    for (size_t i = 1; i < elems.size(); ++i) {
      Value c = rewriter.create<LLVM::FCmpOp>(loc, LLVM::FCmpPredicate::ogt,
                                              elems[i], zero);
      acc = rewriter.create<LLVM::OrOp>(loc, acc, c);
    }
    rewriter.replaceOp(op, acc);
    return success();
  }
};

} // namespace

namespace mlir::triton::HCU {

void populateLaneAnyOpToLLVMPatterns(LLVMTypeConverter &typeConverter,
                                     RewritePatternSet &patterns,
                                     PatternBenefit benefit) {
  patterns.add<LaneAnyOpConversion>(typeConverter, benefit);
}

} // namespace mlir::triton::HCU
