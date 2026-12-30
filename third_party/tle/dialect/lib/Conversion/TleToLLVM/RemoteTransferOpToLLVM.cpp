/*
 * Copyright 2025-     FlagOS Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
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

#include "tle/dialect/include/Conversion/TleToLLVM/RemoteTransferOpToLLVM.h"

#include "tle/dialect/include/Conversion/TleToLLVM/FlagcxPointerToLLVM.h"

#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "tle/dialect/include/Tools/FlagcxMemoryOrder.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace {

using namespace mlir;
using namespace mlir::triton;

enum class RemoteTransferKind { Put, Get };

static FailureOr<LLVM::LLVMFuncOp>
getOrInsertTransfer(Operation *op, RemoteTransferKind kind,
                    ConversionPatternRewriter &r) {
  auto *ctx = r.getContext();
  const char *funcName =
      kind == RemoteTransferKind::Put ? "flagcxDevPut" : "flagcxDevGet";

  auto voidTy = LLVM::LLVMVoidType::get(ctx);
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  auto i32Ty = IntegerType::get(ctx, 32);
  auto i64Ty = IntegerType::get(ctx, 64);
  SmallVector<Type> argTypes{ptrTy, ptrTy, i64Ty, ptrTy, i64Ty, i64Ty,
                             i32Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty};
  auto funcTy = LLVM::LLVMFunctionType::get(voidTy, argTypes, false);
  return flagcx::getOrDeclare(op, funcName, funcTy, r);
}

static LogicalResult
lowerRemoteTransfer(Location loc, Operation *op, Value srcHandle,
                    Value dstHandle, Value commHandle, Value peer,
                    Value srcOffset, Value dstOffset, Value nelems,
                    int32_t contextId, int64_t elemBytes,
                    tle::FlagCXTeamKind teamKind, tle::FlagCXCoopKind coopKind,
                    tle::MemoryOrder order, RemoteTransferKind kind,
                    ConversionPatternRewriter &rewriter) {
  MLIRContext *ctx = rewriter.getContext();
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  auto i32Ty = rewriter.getI32Type();
  Value dstMem = rewriter.create<LLVM::IntToPtrOp>(loc, ptrTy, dstHandle);
  Value srcMem = rewriter.create<LLVM::IntToPtrOp>(loc, ptrTy, srcHandle);
  Value comm = rewriter.create<LLVM::IntToPtrOp>(loc, ptrTy, commHandle);

  auto transfer = getOrInsertTransfer(op, kind, rewriter);
  if (failed(transfer))
    return failure();

  // All participants use the same scalar range. Keep the call off the
  // failure path even if a target's assertion handler returns.
  auto i64Ty = rewriter.getI64Type();
  Value zero = rewriter.create<LLVM::ConstantOp>(loc, i64Ty, 0);
  Value valid = flagcx::fitsBytes(rewriter, loc, nelems, elemBytes);
  // Subtract in elements to avoid both a wrapping end and a premature
  // multiplication. If nelems exceeds capacity, valid is already false.
  Value capacity = rewriter.create<LLVM::ConstantOp>(
      loc, i64Ty, rewriter.getI64IntegerAttr(flagcx::transferLimit(elemBytes)));
  Value remaining = rewriter.create<LLVM::SubOp>(loc, capacity, nelems);
  for (Value offset : {srcOffset, dstOffset}) {
    Value fits = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ule,
                                               offset, remaining);
    // At width one a negative i64 can pass the unsigned comparison.
    if (elemBytes == 1) {
      Value nonnegative = rewriter.create<LLVM::ICmpOp>(
          loc, LLVM::ICmpPredicate::sge, offset, zero);
      fits = rewriter.create<LLVM::AndOp>(loc, fits, nonnegative);
    }
    valid = rewriter.create<LLVM::AndOp>(loc, valid, fits);
  }
  for (Value handle : {commHandle, srcHandle, dstHandle}) {
    Value present = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ne,
                                                  handle, zero);
    valid = rewriter.create<LLVM::AndOp>(loc, valid, present);
  }
  Value positive = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::sgt,
                                                 nelems, zero);
  valid = rewriter.create<LLVM::AndOp>(loc, valid, positive);
  rewriter.create<triton::AssertOp>(
      loc, valid,
      rewriter.getStringAttr("remote transfer requires valid handles, nelems > "
                             "0 and representable byte ranges"));
  Block *start = rewriter.getInsertionBlock();
  Block *end = rewriter.splitBlock(start, rewriter.getInsertionPoint());
  Block *issue = rewriter.createBlock(end);
  rewriter.setInsertionPointToEnd(start);
  rewriter.create<LLVM::CondBrOp>(loc, valid, issue, end);
  rewriter.setInsertionPointToStart(issue);
  Value srcByteOffset = flagcx::toBytes(rewriter, loc, srcOffset, elemBytes);
  Value dstByteOffset = flagcx::toBytes(rewriter, loc, dstOffset, elemBytes);
  Value byteCount = flagcx::toBytes(rewriter, loc, nelems, elemBytes);

  auto makeI32 = [&](int32_t value) {
    return rewriter.create<LLVM::ConstantOp>(loc, i32Ty,
                                             rewriter.getI32IntegerAttr(value));
  };
  Value teamKindValue = makeI32(static_cast<int32_t>(teamKind));
  Value contextIdValue = makeI32(contextId);
  Value coopKindValue = makeI32(static_cast<int32_t>(coopKind));
  Value scope = makeI32(static_cast<int32_t>(tle::SyncScope::SYSTEM));
  Value orderValue = makeI32(toFlagcxMemoryOrder(static_cast<int32_t>(order)));

  bool isPut = kind == RemoteTransferKind::Put;
  rewriter.create<LLVM::CallOp>(
      loc, TypeRange{}, FlatSymbolRefAttr::get(*transfer),
      ValueRange{comm, isPut ? dstMem : srcMem,
                 isPut ? dstByteOffset : srcByteOffset, isPut ? srcMem : dstMem,
                 isPut ? srcByteOffset : dstByteOffset, byteCount,
                 teamKindValue, peer, contextIdValue, coopKindValue, scope,
                 orderValue});
  rewriter.create<LLVM::BrOp>(loc, ValueRange{}, end);
  rewriter.setInsertionPointToStart(end);
  return success();
}

struct RemotePutOpConversion : public ConvertOpToLLVMPattern<tle::RemotePutOp> {
  RemotePutOpConversion(LLVMTypeConverter &typeConverter,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern(typeConverter, benefit) {}

  LogicalResult
  matchAndRewrite(tle::RemotePutOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (failed(lowerRemoteTransfer(
            op.getLoc(), op.getOperation(), adaptor.getSrc(),
            adaptor.getDstMem(), adaptor.getComm(), adaptor.getPeer(),
            adaptor.getSrcOffset(), adaptor.getDstOffset(), adaptor.getNelems(),
            static_cast<int32_t>(op.getContextIdAttr().getInt()),
            op.getElemBytesAttr().getInt(), op.getTeamKind(), op.getCoopKind(),
            op.getOrder(), RemoteTransferKind::Put, rewriter)))
      return failure();
    rewriter.eraseOp(op);
    return success();
  }
};

struct RemoteGetOpConversion : public ConvertOpToLLVMPattern<tle::RemoteGetOp> {
  RemoteGetOpConversion(LLVMTypeConverter &typeConverter,
                        PatternBenefit benefit)
      : ConvertOpToLLVMPattern(typeConverter, benefit) {}

  LogicalResult
  matchAndRewrite(tle::RemoteGetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (failed(lowerRemoteTransfer(
            op.getLoc(), op.getOperation(), adaptor.getSrc(),
            adaptor.getDstMem(), adaptor.getComm(), adaptor.getPeer(),
            adaptor.getSrcOffset(), adaptor.getDstOffset(), adaptor.getNelems(),
            static_cast<int32_t>(op.getContextIdAttr().getInt()),
            op.getElemBytesAttr().getInt(), op.getTeamKind(), op.getCoopKind(),
            op.getOrder(), RemoteTransferKind::Get, rewriter)))
      return failure();
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void mlir::triton::tle::populateRemoteTransferOpToLLVMPatterns(
    LLVMTypeConverter &typeConverter, RewritePatternSet &patterns,
    PatternBenefit benefit) {
  patterns.add<RemotePutOpConversion, RemoteGetOpConversion>(typeConverter,
                                                             benefit);
}
