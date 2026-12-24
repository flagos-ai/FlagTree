#include "tle/dialect/include/Conversion/TleToLLVM/FlagcxPointerToLLVM.h"
#include "PatternTritonXPUOpToLLVM.h"
#include "triton/Conversion/TritonXPUToLLVM/FlagCxOpToLLVM/FlagcxUtils.h"

#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "triton/Dialect/TritonXPU/IR/Dialect.h"

using namespace mlir;

namespace {

using triton::xpu::getFlagcxGlobalPtrType;

struct RemotePointerConversion
    : public ConvertOpToLLVMPattern<triton::xpu::RemotePointerOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(triton::xpu::RemotePointerOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (getTypeConverter()->convertType(op.getType()) !=
        getFlagcxGlobalPtrType(rewriter.getContext()))
      return op.emitOpError(
          "remote pointer must use XPU global address space 1");
    auto ptr = triton::flagcx::lowerPointer(
        op, adaptor.getMemory(), adaptor.getOffset(), adaptor.getPeer(),
        /*abiSpace=*/1, rewriter, /*signedOffset=*/true);
    if (failed(ptr))
      return failure();
    rewriter.replaceOp(op, *ptr);
    return success();
  }
};

} // namespace

void mlir::triton::xpu::populateRemotePointerOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    PatternBenefit benefit) {
  patterns.add<RemotePointerConversion>(typeConverter, benefit);
}
