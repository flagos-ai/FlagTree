/* Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "ascend/include/TleDistributedToHIVM/Passes.h"

#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir {
namespace triton {
#define GEN_PASS_DEF_TLEDISTRIBUTEDTOHIVM
#define GEN_PASS_DEF_TLEDISTRIBUTEDFFTS
#include "ascend/include/TleDistributedToHIVM/Passes.h.inc"
} // namespace triton
} // namespace mlir

using namespace mlir;
using namespace mlir::triton;
namespace tt = mlir::triton;
namespace tle = mlir::triton::tle;
namespace hivm = mlir::hivm;
namespace hacc = mlir::hacc;

namespace {

static bool functionHasDot(Operation *op) {
  auto func = op->getParentOfType<tt::FuncOp>();
  if (!func)
    return false;
  bool hasDot = false;
  func.walk([&](Operation *nested) {
    if (isa<tt::DotOp>(nested))
      hasDot = true;
  });
  return hasDot;
}

struct TleDistributedToHIVMPass
    : public mlir::triton::impl::TleDistributedToHIVMBase<
          TleDistributedToHIVMPass> {
  TleDistributedToHIVMPass() = default;
  explicit TleDistributedToHIVMPass(const std::string &path)
      : mlir::triton::impl::TleDistributedToHIVMBase<TleDistributedToHIVMPass>(
            TleDistributedToHIVMOptions{path}) {}

  hivm::CustomOp createFlagcxOp(IRRewriter &rewriter, Operation *srcOp,
                                StringRef symbol, ValueRange operands,
                                TypeRange resultTypes, bool isPure) {
    Location loc = srcOp->getLoc();
    std::string opName = ("dist." + symbol).str();
    auto customOp = rewriter.create<hivm::CustomOp>(
        loc, resultTypes, opName, operands, ValueRange{}, ValueRange{}, isPure);
    auto *ctx = rewriter.getContext();
    customOp.setCoreType(functionHasDot(srcOp)
                             ? hivm::TCoreType::CUBE_AND_VECTOR
                             : hivm::TCoreType::VECTOR);
    customOp.setPipe(hivm::PIPE::PIPE_S);
    customOp.setVFMode(hivm::VFMode::SIMD);
    customOp->setAttr("hivm.is_distributed", rewriter.getUnitAttr());
    customOp->setAttr("symbol", rewriter.getStringAttr(symbol));
    std::string bcPath = bitcodePath;
    if (!bcPath.empty())
      customOp->setAttr("bitcode", rewriter.getStringAttr(bcPath));
    customOp->setAttr("gm_addr_args_indices",
                      DenseI32ArrayAttr::get(ctx, ArrayRef<int32_t>{}));
    return customOp;
  }

  LogicalResult lowerRankQuery(IRRewriter &rewriter, Operation *op,
                               StringRef symbol, Value comm) {
    if (!comm)
      return op->emitError()
             << "TLE distributed operation requires a communicator handle "
                "(pass a DistributedRtContext as device_dptr)";
    if (op->getNumResults() != 1)
      return op->emitError() << "expected a single result";
    auto customOp =
        createFlagcxOp(rewriter, op, symbol, ValueRange{comm},
                       TypeRange{op->getResult(0).getType()}, /*isPure=*/true);
    rewriter.replaceOp(op, customOp.getResults());
    return success();
  }

  Value createI32Const(IRRewriter &rewriter, Location loc, int64_t value) {
    return rewriter.create<arith::ConstantIntOp>(loc, value, 32).getResult();
  }

  LogicalResult lowerBarrier(IRRewriter &rewriter,
                             tle::DistributedBarrierOp op) {
    auto space = op.getSpace();
    if (!space)
      return op.emitError()
             << "TLE distributed_barrier on Ascend requires an explicit space "
                "(device, inter, or world)";
    int32_t teamKind;
    if (*space == "device") {
      teamKind = static_cast<int32_t>(tle::FlagCXTeamKind::INTRA);
    } else if (*space == "inter") {
      teamKind = static_cast<int32_t>(tle::FlagCXTeamKind::INTER);
    } else if (*space == "world") {
      teamKind = static_cast<int32_t>(tle::FlagCXTeamKind::WORLD);
    } else {
      return op.emitError() << "unsupported TLE distributed_barrier space '"
                            << *space << "' on Ascend";
    }

    StringRef barrierType = op.getBarrierType().value_or("sync");
    StringRef symbol;
    if (barrierType == "sync") {
      symbol = "flagcxDevBarrierSync";
    } else if (barrierType == "arrive") {
      symbol = "flagcxDevBarrierArrive";
    } else if (barrierType == "wait") {
      symbol = "flagcxDevBarrierWait";
    } else {
      return op.emitError() << "unsupported TLE distributed_barrier kind '"
                            << barrierType << "'";
    }

    Value comm = op.getSrc();
    if (!comm)
      return op.emitError()
             << "TLE distributed_barrier requires a communicator handle "
                "(pass a DistributedRtContext as device_dptr)";

    StringRef groupKind = op.getGroupKind().value_or("block");
    int32_t coopKind;
    if (groupKind == "thread") {
      coopKind = static_cast<int32_t>(tle::FlagCXCoopKind::THREAD);
    } else if (groupKind == "warp") {
      coopKind = static_cast<int32_t>(tle::FlagCXCoopKind::WARP);
    } else if (groupKind == "block") {
      coopKind = static_cast<int32_t>(tle::FlagCXCoopKind::BLOCK);
    } else {
      return op.emitError()
             << "unsupported TLE distributed_barrier group_kind '" << groupKind
             << "'";
    }

    int32_t barrierIndex =
        static_cast<int32_t>(op.getBarrierIndex().value_or(0));
    int32_t contextId = static_cast<int32_t>(op.getContextId().value_or(0));
    int32_t order =
        static_cast<int32_t>(op.getOrder().value_or(tle::MemoryOrder::ACQ_REL));
    int32_t scope = static_cast<int32_t>(
        op.getMemoryScope().value_or(tle::SyncScope::SYSTEM));

    Location loc = op.getLoc();
    SmallVector<Value> operands{comm,
                                createI32Const(rewriter, loc, teamKind),
                                createI32Const(rewriter, loc, barrierIndex),
                                createI32Const(rewriter, loc, contextId),
                                createI32Const(rewriter, loc, coopKind),
                                createI32Const(rewriter, loc, order),
                                createI32Const(rewriter, loc, scope)};
    createFlagcxOp(rewriter, op, symbol, operands, TypeRange{},
                   /*isPure=*/false);
    rewriter.eraseOp(op);
    return success();
  }

  LogicalResult lowerSignal(IRRewriter &rewriter, tle::SignalOp op) {
    Value comm = op.getComm();
    if (!comm)
      return op.emitError() << "TLE signal requires a communicator handle "
                               "(pass a DistributedRtContext as device_dptr)";
    int32_t teamKind = static_cast<int32_t>(op.getTeamKind());
    int32_t coopKind = static_cast<int32_t>(op.getCoopKind());
    int32_t contextId = static_cast<int32_t>(op.getContextId());
    int32_t scope = static_cast<int32_t>(op.getScope());
    Location loc = op.getLoc();
    SmallVector<Value> operands{comm,
                                createI32Const(rewriter, loc, teamKind),
                                op.getPeer(),
                                op.getSlotId(),
                                createI32Const(rewriter, loc, contextId),
                                createI32Const(rewriter, loc, coopKind),
                                createI32Const(rewriter, loc, scope)};

    StringRef symbol;
    switch (op.getSignalOp()) {
    case tle::SignalOpKind::INC:
      symbol = "flagcxDevSignalInc";
      break;
    case tle::SignalOpKind::ADD: {
      Value value = op.getValue();
      if (!value)
        return op.emitError() << "TLE signal add requires a value operand";
      symbol = "flagcxDevSignalAdd";
      operands.insert(operands.begin() + 4, value);
      break;
    }
    default:
      return op.emitError() << "unsupported TLE signal operation";
    }

    createFlagcxOp(rewriter, op, symbol, operands, TypeRange{},
                   /*isPure=*/false);
    rewriter.eraseOp(op);
    return success();
  }

  LogicalResult lowerSignalWait(IRRewriter &rewriter, tle::SignalWaitOp op) {
    Value comm = op.getComm();
    if (!comm)
      return op.emitError() << "TLE signal_wait requires a communicator handle "
                               "(pass a DistributedRtContext as device_dptr)";
    Location loc = op.getLoc();
    // FlagCX's Ascend aclshmem transport uses 32-bit completion words.
    Value bits = createI32Const(rewriter, loc, 32);
    Value contextId =
        createI32Const(rewriter, loc, static_cast<int32_t>(op.getContextId()));
    Value coopKind =
        createI32Const(rewriter, loc, static_cast<int32_t>(op.getCoopKind()));
    Value order =
        createI32Const(rewriter, loc, static_cast<int32_t>(op.getOrder()));

    StringRef symbol;
    SmallVector<Value> operands;
    switch (op.getWaitKind()) {
    case tle::SignalWaitKind::SIGNAL: {
      Value target = op.getTarget();
      if (!target)
        return op.emitError()
               << "TLE signal_wait signal kind requires a target";
      symbol = "flagcxDevWaitSignal";
      operands = {comm,      op.getSlotId(), target, bits,
                  contextId, coopKind,       order};
      break;
    }
    case tle::SignalWaitKind::COUNTER: {
      Value target = op.getTarget();
      if (!target)
        return op.emitError()
               << "TLE signal_wait counter kind requires a target";
      symbol = "flagcxDevWaitCounter";
      operands = {comm,      op.getSlotId(), target, bits,
                  contextId, coopKind,       order};
      break;
    }
    case tle::SignalWaitKind::SHADOW:
      symbol = "flagcxDevWaitSignalMeetShadow";
      operands = {comm, contextId, op.getSlotId(), bits, coopKind, order};
      break;
    default:
      return op.emitError() << "unsupported TLE signal_wait kind";
    }

    createFlagcxOp(rewriter, op, symbol, operands, TypeRange{},
                   /*isPure=*/false);
    rewriter.eraseOp(op);
    return success();
  }

  template <typename OpTy>
  LogicalResult lowerRemoteTransfer(IRRewriter &rewriter, OpTy op,
                                    StringRef symbol, bool isPut) {
    Value comm = op.getComm();
    if (!comm)
      return op.emitError()
             << "TLE remote transfer requires a communicator handle "
                "(pass a DistributedRtContext as device_dptr)";
    Location loc = op.getLoc();
    Value rawNelems = op.getNelems();
    IntegerAttr constNelems;
    if (!matchPattern(rawNelems, m_Constant(&constNelems))) {
      Value zero = rewriter.create<arith::ConstantIntOp>(loc, 0, 64);
      Value positive = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::sgt, rawNelems, zero);
      rewriter.create<triton::AssertOp>(
          loc, positive,
          rewriter.getStringAttr(
              "remote transfer requires nelems > 0; use an unmasked scalar "
              "transfer, or with offsets = tl.arange(0, N), require 1 <= "
              "valid_n <= N"));
    }

    Value srcOffset = op.getSrcOffset();
    Value dstOffset = op.getDstOffset();
    Value byteCount = rawNelems;
    int64_t elemBytes = static_cast<int64_t>(op.getElemBytes());
    if (elemBytes != 1) {
      Value elemBytesValue =
          rewriter.create<arith::ConstantIntOp>(loc, elemBytes, 64);
      srcOffset =
          rewriter.create<arith::MulIOp>(loc, srcOffset, elemBytesValue);
      dstOffset =
          rewriter.create<arith::MulIOp>(loc, dstOffset, elemBytesValue);
      byteCount =
          rewriter.create<arith::MulIOp>(loc, byteCount, elemBytesValue);
    }

    Value teamKind =
        createI32Const(rewriter, loc, static_cast<int32_t>(op.getTeamKind()));
    Value contextId =
        createI32Const(rewriter, loc, static_cast<int32_t>(op.getContextId()));
    Value coopKind =
        createI32Const(rewriter, loc, static_cast<int32_t>(op.getCoopKind()));
    Value scope = createI32Const(rewriter, loc,
                                 static_cast<int32_t>(tle::SyncScope::SYSTEM));
    Value order =
        createI32Const(rewriter, loc, static_cast<int32_t>(op.getOrder()));

    SmallVector<Value> operands;
    if (isPut) {
      operands = {comm,      op.getDstMem(), dstOffset, op.getSrc(),
                  srcOffset, byteCount,      teamKind,  op.getPeer(),
                  contextId, coopKind,       scope,     order};
    } else {
      operands = {comm,      op.getSrc(), srcOffset, op.getDstMem(),
                  dstOffset, byteCount,   teamKind,  op.getPeer(),
                  contextId, coopKind,    scope,     order};
    }
    createFlagcxOp(rewriter, op, symbol, operands, TypeRange{},
                   /*isPure=*/false);
    rewriter.eraseOp(op);
    return success();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<Operation *> ops;
    module.walk([&](Operation *op) {
      if (isa<tle::GetDeviceIdOp, tle::GetWorldRankOp, tle::GetNumPesOp,
              tle::DistributedBarrierOp, tle::SignalOp, tle::SignalWaitOp,
              tle::RemotePutOp, tle::RemoteGetOp>(op))
        ops.push_back(op);
    });

    IRRewriter rewriter(&getContext());
    bool hadFailure = false;
    for (Operation *op : ops) {
      rewriter.setInsertionPoint(op);
      LogicalResult res = success();
      if (auto getDevice = dyn_cast<tle::GetDeviceIdOp>(op)) {
        res = lowerRankQuery(rewriter, op, "flagcxDevCommGetIntraRank",
                             getDevice.getInput());
      } else if (auto getWorld = dyn_cast<tle::GetWorldRankOp>(op)) {
        res = lowerRankQuery(rewriter, op, "flagcxDevCommGetRank",
                             getWorld.getInput());
      } else if (auto getNumPes = dyn_cast<tle::GetNumPesOp>(op)) {
        res = lowerRankQuery(rewriter, op, "flagcxDevCommGetIntraSize",
                             getNumPes.getSrc());
      } else if (auto barrier = dyn_cast<tle::DistributedBarrierOp>(op)) {
        res = lowerBarrier(rewriter, barrier);
      } else if (auto signal = dyn_cast<tle::SignalOp>(op)) {
        res = lowerSignal(rewriter, signal);
      } else if (auto signalWait = dyn_cast<tle::SignalWaitOp>(op)) {
        res = lowerSignalWait(rewriter, signalWait);
      } else if (auto remotePut = dyn_cast<tle::RemotePutOp>(op)) {
        res = lowerRemoteTransfer(rewriter, remotePut, "flagcxDevPut",
                                  /*isPut=*/true);
      } else if (auto remoteGet = dyn_cast<tle::RemoteGetOp>(op)) {
        res = lowerRemoteTransfer(rewriter, remoteGet, "flagcxDevGet",
                                  /*isPut=*/false);
      }
      if (failed(res)) {
        hadFailure = true;
        break;
      }
    }
    if (!hadFailure) {
      module.walk([&](tle::RemotePointersOp remote) -> WalkResult {
        remote.emitOpError()
            << "direct remote pointer access is not supported on Ascend; "
               "use tle.remote(..., mode=\"copy\") with a registered "
               "DistributedRtContext";
        hadFailure = true;
        return WalkResult::interrupt();
      });
    }
    if (hadFailure)
      signalPassFailure();
  }
};

struct TleDistributedFftsPass
    : public mlir::triton::impl::TleDistributedFftsBase<
          TleDistributedFftsPass> {
  TleDistributedFftsPass() = default;
  explicit TleDistributedFftsPass(bool enable)
      : mlir::triton::impl::TleDistributedFftsBase<TleDistributedFftsPass>(
            TleDistributedFftsOptions{enable}) {}

  void runOnOperation() override {
    if (!enable)
      return;
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();
    ctx->getOrLoadDialect<hacc::HACCDialect>();
    module.walk([&](func::FuncOp func) {
      bool usesFlagcx = false;
      func.walk([&](hivm::CustomOp custom) {
        if (custom->hasAttr("hivm.is_distributed") &&
            StringRef(custom.getSymbol()).starts_with("flagcxDev"))
          usesFlagcx = true;
      });
      if (!usesFlagcx)
        return;

      for (unsigned i = 0, e = func.getNumArguments(); i < e; ++i) {
        if (auto attr = func.getArgAttrOfType<hacc::KernelArgTypeAttr>(
                i, hacc::KernelArgTypeAttr::name)) {
          if (attr.getArgType() == hacc::KernelArgType::kFFTSBaseAddr)
            return;
        }
      }

      DictionaryAttr fftsArgAttrs = DictionaryAttr::get(
          ctx,
          {NamedAttribute(StringAttr::get(ctx, hacc::KernelArgTypeAttr::name),
                          hacc::KernelArgTypeAttr::get(
                              ctx, hacc::KernelArgType::kFFTSBaseAddr))});
      if (failed(func.insertArgument(0, IntegerType::get(ctx, 64), fftsArgAttrs,
                                     func.getLoc()))) {
        signalPassFailure();
        return;
      }

      for (StringRef key : {"SyncBlockLockArgIdx", "WorkspaceArgIdx"}) {
        if (auto idxAttr = func->getAttrOfType<IntegerAttr>(key)) {
          func->setAttr(
              key, IntegerAttr::get(idxAttr.getType(), idxAttr.getInt() + 1));
        }
      }

      Block &entry = func.getBody().front();
      OpBuilder builder(&entry, entry.begin());
      builder.create<hivm::SetFFTSBaseAddrOp>(func.getLoc(),
                                              func.getArgument(0));
      builder.create<hivm::PipeBarrierOp>(
          func.getLoc(), hivm::PipeAttr::get(ctx, hivm::PIPE::PIPE_ALL));
    });
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createTleDistributedToHIVMPass() {
  return std::make_unique<TleDistributedToHIVMPass>();
}

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createTleDistributedToHIVMPass(const std::string &bitcodePath) {
  return std::make_unique<TleDistributedToHIVMPass>(bitcodePath);
}

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createTleDistributedFftsPass() {
  return std::make_unique<TleDistributedFftsPass>();
}

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createTleDistributedFftsPass(bool enable) {
  return std::make_unique<TleDistributedFftsPass>(enable);
}
