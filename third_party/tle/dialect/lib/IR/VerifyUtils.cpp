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

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/Builders.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallSet.h"
#include <cctype>

#include "tle/dialect/include/IR/VerifyUtils.h"
#include "tle/dialect/include/Tools/FlagcxRange.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include <iostream>
#include <optional>

namespace mlir::triton::tle {
namespace {
std::optional<int64_t> getConstantIntValue(Value value) {
  auto constant = value.getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return std::nullopt;
  auto integer = dyn_cast<IntegerAttr>(constant.getValue());
  if (!integer)
    return std::nullopt;
  return integer.getInt();
}

LogicalResult verifyTransferContextId(Operation *op, IntegerAttr contextId) {
  if (!contextId)
    return op->emitOpError() << "requires context_id";
  if (contextId.getInt() < 0)
    return op->emitOpError()
           << "expects context_id to be in range [0, INT32_MAX]";
  return success();
}
} // namespace

namespace RemotePointers {
llvm::LogicalResult verifyDeviceSpace(mlir::Value src, mlir::Value result) {
  if (!src)
    return success();

  if (auto tensorTy = dyn_cast<RankedTensorType>(result.getType())) {
    auto ptr = dyn_cast<triton::PointerType>(tensorTy.getElementType());
    if (!ptr)
      return failure();
    return success();
  }
  return success();
}

llvm::LogicalResult verifyTransferMarker(RemotePointersOp op) {
  StringRef space = op.getSpace();
  if (Value result = op.getResult()) {
    auto requireMarkerOperand = [&](Value value,
                                    StringRef name) -> LogicalResult {
      if (!value)
        return op.emitOpError() << space << " remote pointer marker requires "
                                << name << " operand";
      return success();
    };
    if (failed(requireMarkerOperand(op.getSrc(), "src")) ||
        failed(requireMarkerOperand(op.getComm(), "comm")))
      return failure();
    if (op.getOffset())
      return op.emitOpError()
             << space
             << " remote pointer marker does not accept an offset operand";
    if (!op.getSrc().getType().isSignlessInteger(64) ||
        !op.getComm().getType().isSignlessInteger(64))
      return op.emitOpError()
             << "expects " << space << " marker src and comm to be i64 handles";
    if (failed(verifyTransferContextId(op, op.getContextIdAttr())))
      return failure();
    if (!op.getCoopKindAttr())
      return op.emitOpError() << space << " marker requires coop_kind";
    auto ptrTy = dyn_cast<triton::PointerType>(result.getType());
    if (!ptrTy || ptrTy.getAddressSpace() != 1)
      return op.emitOpError()
             << space
             << " remote pointer marker must produce a scalar global "
                "pointer to an integer or floating-point element";
    Type pointeeTy = ptrTy.getPointeeType();
    unsigned bitWidth = 0;
    if (auto intTy = dyn_cast<IntegerType>(pointeeTy))
      bitWidth = intTy.getWidth();
    else if (auto floatTy = dyn_cast<FloatType>(pointeeTy))
      bitWidth = floatTy.getWidth();
    if (bitWidth < 8 || bitWidth % 8 != 0)
      return op.emitOpError() << space
                              << " remote pointer marker element type must be "
                                 "byte-addressable";
    if (std::optional<int64_t> peer = getConstantIntValue(op.getShardId());
        peer && *peer < 0)
      return op.emitOpError() << "expects constant peer to be >= 0";
    return success();
  }

  return op.emitOpError()
         << space << " remote pointer marker must produce a pointer result";
}

} // namespace RemotePointers

LogicalResult verifyRemoteTransfer(Operation *op, Value src, Value dstMem,
                                   Value comm, Value peer, Value srcOffset,
                                   Value dstOffset, Value nelems,
                                   IntegerAttr contextId, IntegerAttr elemBytes,
                                   FlagCXCoopKind coopKind) {
  auto emitError = [&]() { return op->emitOpError(); };

  if (!src.getType().isSignlessInteger(64))
    return emitError()
           << "expects source to be an i64 registered-memory handle";
  if (!dstMem.getType().isSignlessInteger(64))
    return emitError()
           << "expects destination to be an i64 registered-memory handle";
  if (!comm.getType().isSignlessInteger(64))
    return emitError() << "expects comm to be an i64 handle";
  if (!peer.getType().isSignlessInteger(32))
    return emitError() << "expects peer to be i32";
  if (!srcOffset.getType().isSignlessInteger(64) ||
      !dstOffset.getType().isSignlessInteger(64))
    return emitError() << "expects source and destination offsets to be i64";
  if (!nelems.getType().isSignlessInteger(64))
    return emitError() << "expects nelems to be i64";
  if (failed(verifyTransferContextId(op, contextId)))
    return failure();
  if (!elemBytes || elemBytes.getInt() <= 0)
    return emitError() << "expects elem_bytes to be > 0";
  if (coopKind != FlagCXCoopKind::THREAD && coopKind != FlagCXCoopKind::WARP &&
      coopKind != FlagCXCoopKind::BLOCK)
    return emitError() << "expects coop_kind to be THREAD, WARP, or BLOCK";

  if (auto rank = getConstantIntValue(peer); rank && *rank < 0)
    return emitError() << "expects constant peer to be >= 0";
  if (std::optional<int64_t> constant = getConstantIntValue(nelems);
      constant && *constant <= 0)
    return emitError() << "expects constant nelems to be > 0";

  const int64_t width = elemBytes.getInt();
  if (failed(flagcx::verifyElementRange(op, nelems, "nelems", width)))
    return failure();
  auto count = getConstantIntValue(nelems);
  auto verifyRange = [&](Value offset, StringRef name) -> LogicalResult {
    if (failed(flagcx::verifyElementRange(op, offset, name, width)))
      return failure();
    auto start = getConstantIntValue(offset);
    if (start && count &&
        static_cast<uint64_t>(*start) > flagcx::transferLimit(width) - *count)
      return emitError() << name
                         << " plus nelems exceeds the FlagCX byte range";
    return success();
  };
  if (failed(verifyRange(srcOffset, "src_offset")) ||
      failed(verifyRange(dstOffset, "dst_offset")))
    return failure();
  return success();
}

namespace DistributedBarrier {
llvm::LogicalResult verifyBarrierType(mlir::Operation *op, llvm::StringRef kind,
                                      bool intra) {
  if (kind == "sync")
    return success();
  if (kind != "arrive" && kind != "wait")
    return op->emitOpError()
           << "FlagCX barrier_type must be 'arrive', 'wait', or 'sync', got '"
           << kind << "'";
  if (!intra)
    return op->emitOpError("FlagCX arrive and wait require an INTRA team, "
                           "use sync for INTER and WORLD");
  return success();
}

llvm::LogicalResult verifyFlagCxSpace(tle::DistributedBarrierOp op,
                                      mlir::Value src) {
  if (!src)
    return op.emitOpError()
           << "expects src to be present for a FlagCX distributed barrier";

  auto kindAttr = op.getGroupKindAttr();
  auto barrierTypeAttr = op.getBarrierTypeAttr();
  auto orderAttr = op.getOrderAttr();
  auto indexAttr = op.getBarrierIndexAttr();
  auto contextIdAttr = op.getContextIdAttr();
  auto scopeAttr = op.getMemoryScopeAttr();

  if (op.getGroupRank() || op.getGroupShape() || op.getGroupAxes() ||
      op.getGroupMask())
    return op.emitOpError()
           << "FlagCX distributed barriers do not accept mesh group metadata";

  if (!kindAttr || !barrierTypeAttr || !orderAttr || !indexAttr ||
      !contextIdAttr || !scopeAttr)
    return op.emitOpError()
           << "expects src, group_kind, barrier_type, order, barrier_index, "
              "context_id and memory_scope to be present for a FlagCX "
              "distributed barrier";

  StringRef kind = kindAttr.getValue();
  if (kind != "thread" && kind != "warp" && kind != "block")
    return op.emitOpError()
           << "FlagCX group_kind must be 'thread', 'warp', or 'block', got '"
           << kind << "'";

  if (failed(verifyBarrierType(op, barrierTypeAttr.getValue(),
                               op.getSpaceAttr().getValue() == "device")))
    return failure();

  if (indexAttr.getInt() < 0)
    return op.emitOpError() << "barrier_index must be non-negative";
  if (contextIdAttr.getInt() < 0)
    return op.emitOpError() << "context_id must be non-negative";
  return success();
}

} // namespace DistributedBarrier

namespace Signal {
std::optional<std::string> verifySignalOp(SignalOpKind kind, mlir::Value value,
                                          SyncScope scope) {
  switch (kind) {
  case SignalOpKind::INC:
    if (value)
      return "value shouldn't be provided when op is 'inc'";
    break;
  case SignalOpKind::ADD:
    if (!value)
      return "value must be provided when op is 'add'";
    break;
  }
  if (scope != SyncScope::SYSTEM && scope != SyncScope::DEVICE)
    return "signal scope must be 'system' or 'device', got '" +
           stringifySyncScope(scope).str() + "'";
  return std::nullopt;
}

std::optional<std::string>
verifySignalWaitOp(SignalWaitKind kind, mlir::Value target, MemoryOrder order) {
  switch (kind) {
  case SignalWaitKind::SIGNAL:
  case SignalWaitKind::COUNTER:
    if (!target)
      return "target must be provided when wait_kind is signal or counter";
    break;
  case SignalWaitKind::SHADOW:
    if (target)
      return "target shouldn't be provided when wait_kind is shadow";
    break;
  }
  if (order != MemoryOrder::RELAXED && order != MemoryOrder::ACQUIRE)
    return "signal_wait order must be 'relaxed' or 'acquire' for atomic loads, "
           "got '" +
           stringifyMemoryOrder(order).str() + "'";
  return std::nullopt;
}

} // namespace Signal

} // namespace mlir::triton::tle
