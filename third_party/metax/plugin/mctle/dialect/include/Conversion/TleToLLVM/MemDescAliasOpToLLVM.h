#pragma once

#include "mctle/dialect/include/IR/Dialect.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"

namespace mlir::triton::mctle {

struct MemDescAliasOpConversion
    : public ConvertOpToLLVMPattern<MemDescAliasOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(MemDescAliasOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto srcTy = op.getSrc().getType();
    auto dstTy = op.getType();
    Type srcElemTy = getTypeConverter()->convertType(srcTy.getElementType());
    Type dstElemTy = getTypeConverter()->convertType(dstTy.getElementType());

    auto src = LLVM::getSharedMemoryObjectFromStruct(loc, adaptor.getSrc(),
                                                     srcElemTy, rewriter);
    // Resolve subslice offsets before applying the view-relative byte offset.
    Value base = src.getShmemAffineBase(loc, rewriter, srcTy);
    if (int64_t offset = op.getOffsetBytesAttr().getInt()) {
      TritonLLVMOpBuilder b(loc, rewriter);
      base = b.gep(base.getType(), i8_ty, base, b.i32_val(offset));
    }
    LLVM::SharedMemoryObject dst(base, dstElemTy, dstTy.getRank(), loc,
                                 rewriter);
    rewriter.replaceOp(
        op, LLVM::getStructFromSharedMemoryObject(loc, dst, rewriter));
    return success();
  }
};

} // namespace mlir::triton::mctle
