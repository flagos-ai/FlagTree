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

#include <optional>

#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace {

using namespace mlir;
using namespace mlir::triton;

enum class RemoteTransferKind { Put, Get };

static LLVM::LLVMFuncOp getOrInsertCallee(ModuleOp module, StringRef name,
                                          Type result, ArrayRef<Type> args) {
  if (auto func = module.lookupSymbol<LLVM::LLVMFuncOp>(name))
    return func;
  auto funcTy = LLVM::LLVMFunctionType::get(result, args, false);
  OpBuilder builder(module.getBodyRegion());
  auto func = builder.create<LLVM::LLVMFuncOp>(module.getLoc(), name, funcTy);
  func.setLinkage(LLVM::Linkage::External);
  return func;
}

static std::optional<int64_t> getConstantInt(Value value) {
  auto constant = value.getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return std::nullopt;
  auto integer = dyn_cast<IntegerAttr>(constant.getValue());
  if (!integer)
    return std::nullopt;
  return integer.getInt();
}

static LogicalResult
lowerRemoteTransfer(Location loc, Operation *op, Value srcHandle,
                    Value dstHandle, Value commHandle, Value peer,
                    Value srcOffset, Value dstOffset, Value nelems,
                    int32_t contextId, int64_t elemBytes,
                    tle::FlagCXTeamKind teamKind, tle::FlagCXCoopKind coopKind,
                    tle::MemoryOrder order, RemoteTransferKind kind,
                    Value signalSlot, std::optional<int64_t> constantNelems,
                    ConversionPatternRewriter &rewriter) {
  ModuleOp module = op->getParentOfType<ModuleOp>();
  if (!module)
    return rewriter.notifyMatchFailure(op, "expected a parent module");

  MLIRContext *ctx = rewriter.getContext();
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  auto i32Ty = rewriter.getI32Type();
  Value dstMem = rewriter.create<LLVM::IntToPtrOp>(loc, ptrTy, dstHandle);
  Value srcMem = rewriter.create<LLVM::IntToPtrOp>(loc, ptrTy, srcHandle);
  Value comm = rewriter.create<LLVM::IntToPtrOp>(loc, ptrTy, commHandle);

  Value srcByteOffset = srcOffset;
  Value dstByteOffset = dstOffset;
  Value byteCount = nelems;
  if (elemBytes != 1) {
    Value elemBytesValue =
        rewriter.create<arith::ConstantIntOp>(loc, elemBytes, 64);
    srcByteOffset =
        rewriter.create<arith::MulIOp>(loc, srcOffset, elemBytesValue);
    dstByteOffset =
        rewriter.create<arith::MulIOp>(loc, dstOffset, elemBytesValue);
    byteCount = rewriter.create<arith::MulIOp>(loc, nelems, elemBytesValue);
  }

  if (!constantNelems) {
    Value zero = rewriter.create<LLVM::ConstantOp>(
        loc, rewriter.getI64Type(), rewriter.getI64IntegerAttr(0));
    Value hasElements = rewriter.create<LLVM::ICmpOp>(
        loc, LLVM::ICmpPredicate::sgt, nelems, zero);
    rewriter.create<triton::AssertOp>(
        loc, hasElements,
        rewriter.getStringAttr(
            "remote transfer requires nelems > 0; use an unmasked scalar "
            "transfer, or with offsets = tl.arange(0, N), require 1 <= valid_n "
            "<= N"));
  }

  auto makeI32 = [&](int32_t value) {
    return rewriter.create<LLVM::ConstantOp>(loc, i32Ty,
                                             rewriter.getI32IntegerAttr(value));
  };
  Value teamKindValue = makeI32(static_cast<int32_t>(teamKind));
  Value contextIdValue = makeI32(contextId);
  Value coopKindValue = makeI32(static_cast<int32_t>(coopKind));
  Value scope = makeI32(static_cast<int32_t>(tle::SyncScope::SYSTEM));
  Value orderValue = makeI32(static_cast<int32_t>(order));

  auto voidTy = LLVM::LLVMVoidType::get(ctx);
  auto i64Ty = rewriter.getI64Type();
  // A network PUT with one receiver-side increment is a single transport
  // operation. A separate signal would not guarantee payload visibility.
  if (signalSlot) {
    auto getNet = getOrInsertCallee(module, "flagcxDevNetGetFromCommS", ptrTy,
                                    {ptrTy, i32Ty});
    auto net = rewriter.create<LLVM::CallOp>(loc, TypeRange{ptrTy},
                                             FlatSymbolRefAttr::get(getNet),
                                             ValueRange{comm, contextIdValue});
    auto put = getOrInsertCallee(module, "flagcxDevNetPutS_RSigInc", voidTy,
                                 {ptrTy, ptrTy, i32Ty, i32Ty, ptrTy, i64Ty,
                                  ptrTy, i64Ty, i64Ty, i32Ty, i32Ty});
    rewriter.create<LLVM::CallOp>(
        loc, TypeRange{}, FlatSymbolRefAttr::get(put),
        ValueRange{net.getResult(), comm, teamKindValue, peer, dstMem,
                   dstByteOffset, srcMem, srcByteOffset, byteCount,
                   coopKindValue, signalSlot});
    return success();
  }
  bool isPut = kind == RemoteTransferKind::Put;
  auto transfer =
      getOrInsertCallee(module, isPut ? "flagcxDevPut" : "flagcxDevGet", voidTy,
                        {ptrTy, ptrTy, i64Ty, ptrTy, i64Ty, i64Ty, i32Ty, i32Ty,
                         i32Ty, i32Ty, i32Ty, i32Ty});
  rewriter.create<LLVM::CallOp>(
      loc, TypeRange{}, FlatSymbolRefAttr::get(transfer),
      ValueRange{comm, isPut ? dstMem : srcMem,
                 isPut ? dstByteOffset : srcByteOffset, isPut ? srcMem : dstMem,
                 isPut ? srcByteOffset : dstByteOffset, byteCount,
                 teamKindValue, peer, contextIdValue, coopKindValue, scope,
                 orderValue});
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
            op.getOrder(), RemoteTransferKind::Put, adaptor.getSignalSlot(),
            getConstantInt(op.getNelems()), rewriter)))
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
            op.getOrder(), RemoteTransferKind::Get, Value(),
            getConstantInt(op.getNelems()), rewriter)))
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
