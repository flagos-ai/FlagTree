/*
 * Copyright 2025-     FlagOS Contributors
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

#include "tle/dialect/include/Tools/FlagcxUtils.h"

#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::triton::tle {
using namespace mlir;

static const llvm::StringMap<StringRef> runtimeNames = {
    {"getLocalPeFunction", "flagcxDevCommGetIntraRank"},
    {"getWorldRankFunction", "flagcxDevCommGetRank"},
    {"getNumPesFunction", "flagcxDevCommGetIntraSize"},
    {"getBarrierArriveFunction", "flagcxDevBarrierArrive"},
    {"getBarrierWaitFunction", "flagcxDevBarrierWait"},
    {"getBarrierSyncFunction", "flagcxDevBarrierSync"},
    {"signalIncFunction", "flagcxDevSignalInc"},
    {"signalAddFunction", "flagcxDevSignalAdd"},
    {"waitSignalFunction", "flagcxDevWaitSignal"},
    {"waitShadowFunction", "flagcxDevWaitSignalMeetShadow"},
    {"waitCounterFunction", "flagcxDevWaitCounter"}};

static inline LLVM::LLVMFuncOp createFuncInstance(const char *funcName,
                                                  ModuleOp module,
                                                  ArrayRef<Type> argTypes,
                                                  Type returnType) {
  if (auto func = module.lookupSymbol<LLVM::LLVMFuncOp>(funcName))
    return func;
  auto funcType = LLVM::LLVMFunctionType::get(returnType, argTypes, false);

  OpBuilder builder(module.getBodyRegion());
  auto func =
      builder.create<LLVM::LLVMFuncOp>(module.getLoc(), funcName, funcType);

  func.setLinkage(LLVM::Linkage::External);
  return func;
}

// The frontend passes the FlagCX global memory/communication pointer as an
// integer. Materialize it in the source address space (AS1 for Triton global
// pointers) and cast to the FlagCX ABI address space at the call boundary when
// the two differ. MUSA keeps the historical AS1->AS0 addrspacecast; PPU's
// Device IR exports generic AS0 pointers and asks for AS0 directly.
static inline Value getFlagcxMemOrCommPtr(mlir::Location loc,
                                          ConversionPatternRewriter &rewriter,
                                          Value memPtrInt,
                                          unsigned ptrAddressSpace,
                                          unsigned srcPtrAddressSpace) {
  auto ctx = rewriter.getContext();
  Value ptr = rewriter.create<LLVM::IntToPtrOp>(
      loc, LLVM::LLVMPointerType::get(ctx, srcPtrAddressSpace), memPtrInt);
  if (srcPtrAddressSpace != ptrAddressSpace)
    ptr = rewriter.create<LLVM::AddrSpaceCastOp>(
        loc, LLVM::LLVMPointerType::get(ctx, ptrAddressSpace), ptr);
  return ptr;
}

LLVM::CallOp getNumPesFunCall(mlir::Location loc,
                              ConversionPatternRewriter &rewriter,
                              Value memPtrInt, unsigned ptrAddressSpace,
                              unsigned srcPtrAddressSpace) {
  auto ctx = rewriter.getContext();
  ModuleOp module =
      rewriter.getInsertionPoint()->getParentOp()->getParentOfType<ModuleOp>();

  auto PtrTy = LLVM::LLVMPointerType::get(ctx, ptrAddressSpace);
  auto i32Ty = IntegerType::get(ctx, 32);
  auto func = createFuncInstance(
      runtimeNames.lookup("getNumPesFunction").data(), module, {PtrTy}, i32Ty);

  auto comm_dev_ptr = getFlagcxMemOrCommPtr(loc, rewriter, memPtrInt,
                                            ptrAddressSpace, srcPtrAddressSpace);
  return rewriter.create<LLVM::CallOp>(
      loc, TypeRange{func.getFunctionType().getReturnType()},
      FlatSymbolRefAttr::get(func), ValueRange{comm_dev_ptr});
}

LLVM::CallOp getWorldRankFuncCall(mlir::Location loc,
                                  ConversionPatternRewriter &rewriter,
                                  Value memPtrInt, unsigned ptrAddressSpace,
                                  unsigned srcPtrAddressSpace) {
  auto ctx = rewriter.getContext();
  ModuleOp module =
      rewriter.getInsertionPoint()->getParentOp()->getParentOfType<ModuleOp>();

  auto ptrTy = LLVM::LLVMPointerType::get(ctx, ptrAddressSpace);
  auto i32Ty = IntegerType::get(ctx, 32);
  auto func =
      createFuncInstance(runtimeNames.lookup("getWorldRankFunction").data(),
                         module, {ptrTy}, i32Ty);

  auto commDevPtr = getFlagcxMemOrCommPtr(loc, rewriter, memPtrInt,
                                          ptrAddressSpace, srcPtrAddressSpace);
  return rewriter.create<LLVM::CallOp>(
      loc, TypeRange{func.getFunctionType().getReturnType()},
      FlatSymbolRefAttr::get(func), ValueRange{commDevPtr});
}

static void emitPpuSystemFence(Location loc,
                               ConversionPatternRewriter &rewriter);

LLVM::CallOp getUnifiedBarrierFuncCall(
    mlir::Location loc, ConversionPatternRewriter &rewriter, Value comm,
    int32_t teamKind, int32_t barrierIndex, int32_t contextId, int32_t coopKind,
    int32_t order, int32_t scope, llvm::StringRef barrierType,
    unsigned ptrAddressSpace, bool collectiveFence,
    unsigned srcPtrAddressSpace) {
  auto ctx = rewriter.getContext();
  ModuleOp module =
      rewriter.getInsertionPoint()->getParentOp()->getParentOfType<ModuleOp>();

  auto ptrTy = LLVM::LLVMPointerType::get(ctx, ptrAddressSpace);
  auto i32Ty = IntegerType::get(ctx, 32);
  auto voidTy = LLVM::LLVMVoidType::get(ctx);
  StringRef funcName;
  if (barrierType == "arrive") {
    funcName = "getBarrierArriveFunction";
  } else if (barrierType == "wait") {
    funcName = "getBarrierWaitFunction";
  } else if (barrierType == "sync") {
    funcName = "getBarrierSyncFunction";
  } else {
    llvm_unreachable("Unknown barrier type");
  }

  auto func = createFuncInstance(
      runtimeNames.lookup(funcName).data(), module,
      {ptrTy, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty}, voidTy);

  auto commDevPtr = getFlagcxMemOrCommPtr(loc, rewriter, comm, ptrAddressSpace,
                                          srcPtrAddressSpace);
  auto teamKindVal = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, teamKind);
  auto barrierIndexVal =
      rewriter.create<LLVM::ConstantOp>(loc, i32Ty, barrierIndex);
  auto contextIdVal = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, contextId);
  auto coopKindVal = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, coopKind);
  auto orderVal = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, order);
  auto scopeVal = rewriter.create<LLVM::ConstantOp>(loc, i32Ty, scope);

  // FlagCX's collective barrier is executed by a subset of threads (the
  // leader in block/warp groups).  Publish prior payload stores before the
  // barrier and acquire peer writes afterwards for every thread.
  const bool needsFence =
      collectiveFence &&
      coopKind != static_cast<int32_t>(FlagCXCoopKind::THREAD);
  const bool fenceBefore =
      needsFence && (barrierType == "arrive" || barrierType == "sync");
  const bool fenceAfter =
      needsFence && (barrierType == "wait" || barrierType == "sync");
  if (fenceBefore)
    emitPpuSystemFence(loc, rewriter);
  auto call = rewriter.create<LLVM::CallOp>(
      loc, func,
      ValueRange{commDevPtr, teamKindVal, barrierIndexVal, contextIdVal,
                 coopKindVal, orderVal, scopeVal});
  if (fenceAfter)
    emitPpuSystemFence(loc, rewriter);
  return call;
}

LLVM::CallOp getLocalPeFuncCall(mlir::Location loc,
                                ConversionPatternRewriter &rewriter,
                                Value memPtrInt, unsigned ptrAddressSpace,
                                unsigned srcPtrAddressSpace) {
  auto ctx = rewriter.getContext();
  ModuleOp module =
      rewriter.getInsertionPoint()->getParentOp()->getParentOfType<ModuleOp>();

  auto PtrTy = LLVM::LLVMPointerType::get(ctx, ptrAddressSpace);
  auto i32Ty = IntegerType::get(ctx, 32);
  auto func = createFuncInstance(
      runtimeNames.lookup("getLocalPeFunction").data(), module, {PtrTy}, i32Ty);

  auto comm_dev_ptr = getFlagcxMemOrCommPtr(loc, rewriter, memPtrInt,
                                            ptrAddressSpace, srcPtrAddressSpace);
  return rewriter.create<LLVM::CallOp>(
      loc, TypeRange{func.getFunctionType().getReturnType()},
      FlatSymbolRefAttr::get(func), ValueRange{comm_dev_ptr});
}

// PPU's collective (block/warp) signal and wait are executed by one
// thread/lane after a group sync.  The release/acquire atomic therefore does
// not order the other threads' payload stores/loads, so each thread needs a
// system fence around the collective operation.
static void emitPpuSystemFence(Location loc,
                               ConversionPatternRewriter &rewriter) {
  auto ctx = rewriter.getContext();
  LLVM::InlineAsmOp::create(
      rewriter, loc, LLVM::LLVMVoidType::get(ctx), ValueRange{},
      "ppu.fence.sc.sys;", "~{memory}", /*has_side_effects=*/true,
      /*is_align_stack=*/false, LLVM::TailCallKind::None,
      LLVM::AsmDialectAttr::get(ctx, LLVM::AsmDialect::AD_ATT),
      ArrayAttr::get(ctx, {}));
}

LLVM::CallOp getSignalFuncCall(mlir::Location loc,
                               ConversionPatternRewriter &rewriter, Value comm,
                               Value peer, Value slotId, Value value,
                               uint32_t contextId, FlagCXTeamKind teamKind,
                               FlagCXCoopKind coopKind, SignalOpKind signalOp,
                               SyncScope scope, unsigned ptrAddressSpace,
                               bool collectiveFence,
                               unsigned srcPtrAddressSpace) {
  auto ctx = rewriter.getContext();
  ModuleOp module =
      rewriter.getInsertionPoint()->getParentOp()->getParentOfType<ModuleOp>();

  auto ptrTy = LLVM::LLVMPointerType::get(ctx, ptrAddressSpace);
  auto i32Ty = IntegerType::get(ctx, 32);
  auto i64Ty = IntegerType::get(ctx, 64);
  auto voidTy = LLVM::LLVMVoidType::get(ctx);
  auto commPtr = getFlagcxMemOrCommPtr(loc, rewriter, comm, ptrAddressSpace,
                                       srcPtrAddressSpace);

  auto teamKindValue = rewriter.create<LLVM::ConstantOp>(
      loc, i32Ty, rewriter.getI32IntegerAttr(static_cast<int32_t>(teamKind)));
  auto coopKindValue = rewriter.create<LLVM::ConstantOp>(
      loc, i32Ty, rewriter.getI32IntegerAttr(static_cast<int32_t>(coopKind)));
  auto contextIdValue = rewriter.create<LLVM::ConstantOp>(
      loc, i32Ty, rewriter.getI32IntegerAttr(static_cast<int32_t>(contextId)));
  auto scopeValue = rewriter.create<LLVM::ConstantOp>(
      loc, i32Ty, rewriter.getI32IntegerAttr(static_cast<int32_t>(scope)));

  // Unified: (comm, teamKind, peer, signal, contextId, coopKind, scope)
  SmallVector<Value> args{commPtr,        teamKindValue, peer,      slotId,
                          contextIdValue, coopKindValue, scopeValue};
  SmallVector<Type> argTypes{ptrTy, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty, i32Ty};

  StringRef runtimeName;
  switch (signalOp) {
  case SignalOpKind::INC:
    runtimeName = runtimeNames.lookup("signalIncFunction");
    break;
  case SignalOpKind::ADD:
    runtimeName = runtimeNames.lookup("signalAddFunction");
    // Unified: (comm, teamKind, peer, signal, value, contextId, coopKind,
    // scope)
    argTypes.insert(argTypes.begin() + 4, i64Ty);
    args.insert(args.begin() + 4, value);
    break;
  default:
    llvm_unreachable("unknown signal operation");
  }

  if (collectiveFence && coopKind != FlagCXCoopKind::THREAD) {
    // The release atomic only orders the issuing thread's stores; fence every
    // thread before the group sync so the whole payload is visible.
    emitPpuSystemFence(loc, rewriter);
  }

  auto signalFunc =
      createFuncInstance(runtimeName.data(), module, argTypes, voidTy);
  return rewriter.create<LLVM::CallOp>(
      loc, TypeRange{}, FlatSymbolRefAttr::get(signalFunc), args);
}

LLVM::CallOp getDevNetWaitFuncCallByKind(
    mlir::Location loc, ConversionPatternRewriter &rewriter, Value comm,
    Value slot_id, SignalWaitKind wait_kind, std::optional<Value> target,
    FlagCXCoopKind coop_kind, uint32_t contextId, MemoryOrder order,
    unsigned ptrAddressSpace, bool collectiveFence,
    unsigned srcPtrAddressSpace) {
  auto ctx = rewriter.getContext();
  ModuleOp module =
      rewriter.getInsertionPoint()->getParentOp()->getParentOfType<ModuleOp>();

  auto PtrTy = LLVM::LLVMPointerType::get(ctx, ptrAddressSpace);
  auto I32Ty = IntegerType::get(ctx, 32);
  auto I64Ty = IntegerType::get(ctx, 64);
  auto VoidTy = LLVM::LLVMVoidType::get(ctx);

  auto commPtr = getFlagcxMemOrCommPtr(loc, rewriter, comm, ptrAddressSpace,
                                       srcPtrAddressSpace);
  auto coop_kind_val = rewriter.create<LLVM::ConstantOp>(
      loc, I32Ty, rewriter.getI32IntegerAttr(static_cast<int32_t>(coop_kind)));
  auto contextIdValue = rewriter.create<LLVM::ConstantOp>(
      loc, I32Ty, rewriter.getI32IntegerAttr(static_cast<int32_t>(contextId)));
  auto orderValue = rewriter.create<LLVM::ConstantOp>(
      loc, I32Ty, rewriter.getI32IntegerAttr(static_cast<int32_t>(order)));

  LLVM::ConstantOp bits;
  LLVM::LLVMFuncOp func;
  auto make_call = [&](ValueRange args) {
    return rewriter.create<LLVM::CallOp>(loc, TypeRange{},
                                         FlatSymbolRefAttr::get(func), args);
  };

  LLVM::CallOp call;
  switch (wait_kind) {
  case SignalWaitKind::COUNTER:
    // Unified: (comm, counter, least, bits, contextId, coopKind, order)
    func = createFuncInstance(
        runtimeNames.lookup("waitCounterFunction").data(), module,
        {PtrTy, I32Ty, I64Ty, I32Ty, I32Ty, I32Ty, I32Ty}, VoidTy);
    bits = rewriter.create<LLVM::ConstantOp>(loc, I32Ty, 56);
    call = make_call(ValueRange{commPtr, slot_id, target.value(), bits,
                                contextIdValue, coop_kind_val, orderValue});
    break;
  case SignalWaitKind::SIGNAL:
    // Unified: (comm, signal, least, bits, contextId, coopKind, order)
    func = createFuncInstance(
        runtimeNames.lookup("waitSignalFunction").data(), module,
        {PtrTy, I32Ty, I64Ty, I32Ty, I32Ty, I32Ty, I32Ty}, VoidTy);
    bits = rewriter.create<LLVM::ConstantOp>(loc, I32Ty, 64);
    call = make_call(ValueRange{commPtr, slot_id, target.value(), bits,
                                contextIdValue, coop_kind_val, orderValue});
    break;
  case SignalWaitKind::SHADOW:
    // Unified: (comm, contextId, signal, bits, coopKind, order)
    func = createFuncInstance(
        runtimeNames.lookup("waitShadowFunction").data(), module,
        {PtrTy, I32Ty, I32Ty, I32Ty, I32Ty, I32Ty}, VoidTy);
    bits = rewriter.create<LLVM::ConstantOp>(loc, I32Ty, 64);
    call = make_call(ValueRange{commPtr, contextIdValue, slot_id, bits,
                                coop_kind_val, orderValue});
    break;
  default:
    llvm_unreachable("unknown wait kind");
  }
  if (collectiveFence && coop_kind != FlagCXCoopKind::THREAD) {
    // Only the group leader performs the acquire; fence every thread after
    // the group sync so the following payload loads observe the peer writes.
    emitPpuSystemFence(loc, rewriter);
  }
  return call;
}

} // namespace mlir::triton::tle
