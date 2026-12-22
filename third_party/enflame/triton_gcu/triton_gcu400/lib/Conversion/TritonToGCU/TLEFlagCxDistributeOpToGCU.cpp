/**
 * Copyright 2024-2026 Enflame. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *  http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// TLE FlagCX distributed ops → gcu.extern_device_call(libflagcx).
//
// The FlagCX device bitcode (libflagcx_device.bc) is attached to the module by
// the python compiler (extern_libs key "libflagcx", forwarded as
// --gcu-attach-target l=<path>), exactly like libnvshmem_device for efshmem.
// These patterns only emit the calls; symbol resolution happens at link time.
//
// Covered ops:
//   tle.get_device_id / tle.get local rank  -> flagcxDevCommGetIntraRank
//   tle.get_num_pes                         -> flagcxDevCommGetIntraSize
//   tle.get_world_rank                      -> flagcxDevCommGetRank
//   tle.remote_pointers (space=device)      -> flagcxGetIntraPointerC
//   tle.node_put / tle.node_get             -> flagcxDevNetGetFromCommS +
//                                              flagcxDevNetPutS / NetGetS
//   tle.flagcx_barrier / tle.distributed_barrier (device/inter/world)
//                                           -> flagcxDevBarrierArrive/Wait/Sync
//   tle.signal / tle.flagcx signal          -> flagcxDevSignalInc/Add
//   tle.signal_wait / tle.flagcx signal_wait
//                                           -> flagcxDevWaitSignal /
//                                              flagcxDevWaitCounter /
//                                              flagcxDevWaitSignalMeetShadow
//
// Generic (string based) patterns are used because the FlagCx ops are gated by
// FLAGCX_ENABLED in the TLE dialect; the abstract ops are matched by name too.

#include <algorithm>
#include <map>
#include <optional>

#include "Analysis/FirstLastUserAnalysis.h"
#include "PatternTritonGPUOpToGCU.h"
#include "Utility.h"
#include "TritonGCUToGCU/TritionToGCUBase.h"
#include "Dialect/GCU/IR/Dialect.h"
#include "Dialect/GCU/IR/Types.h"
#include "Dialect/TritonGCU/IR/TritonGCUDialect.h"
#include "Dialect/TritonGCU/IR/TritonGCUTypes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/Triton/IR/Types.h"

#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "tle-flagcx-to-gcu"

using namespace mlir;

namespace mlir {
namespace triton {
namespace {

constexpr StringLiteral kFlagCxLib = "libflagcx";

// FlagCX enum values (bindings/ir/flagcx_device_*.h)
enum FlagCxTeamKind : int32_t { kTeamIntra = 0, kTeamInter = 1, kTeamWorld = 2 };
enum FlagCxCoopKind : int32_t { kCoopThread = 0, kCoopWarp = 1, kCoopBlock = 2 };
enum FlagCxSignalOp : int32_t { kSignalInc = 0, kSignalAdd = 1 };
enum FlagCxWaitKind : int32_t {
  kWaitSignal = 0,
  kWaitShadow = 1,
  kWaitCounter = 2
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Nearest enclosing function argument (the two injected FlagCX pointers are
/// args 0/1; 1 is the device communicator).
static Value getFunctionArg(Operation *op, unsigned index,
                            ConversionPatternRewriter &rewriter) {
  Operation *parent = op->getParentOp();
  while (parent && !isa<FunctionOpInterface>(parent))
    parent = parent->getParentOp();
  auto fn = dyn_cast_or_null<FunctionOpInterface>(parent);
  if (!fn || fn.getFunctionBody().empty())
    return Value();
  Block &entry = fn.getFunctionBody().front();
  if (entry.getNumArguments() <= index)
    return Value();
  return entry.getArgument(index);
}

/// i64/int/ptr -> gcu.ptr<i8>, the type FlagCX device entry points expect.
static Value toFlagCxPtr(Location loc, Value value,
                         ConversionPatternRewriter &rewriter) {
  if (!value)
    return Value();
  auto ptrTy = ::mlir::gcu::PtrType::get(rewriter.getContext(), rewriter.getI8Type());
  if (value.getType() == ptrTy)
    return value;
  if (isa<::mlir::gcu::PtrType>(value.getType()))
    return value;
  if (auto intTy = dyn_cast<IntegerType>(value.getType())) {
    Value asI64 = value;
    if (intTy.getWidth() < 64)
      asI64 = rewriter.create<arith::ExtUIOp>(loc, rewriter.getI64Type(),
                                              value);
    else if (intTy.getWidth() > 64)
      asI64 = rewriter.create<arith::TruncIOp>(loc, rewriter.getI64Type(),
                                               value);
    return rewriter.create<::mlir::gcu::IntToPtrOp>(loc, ptrTy, asI64);
  }
  return Value();
}

static Value asI32(Location loc, Value value,
                   ConversionPatternRewriter &rewriter) {
  if (!value)
    return Value();
  if (value.getType().isInteger(32))
    return value;
  if (auto intTy = dyn_cast<IntegerType>(value.getType())) {
    if (intTy.getWidth() < 32)
      return rewriter.create<arith::ExtUIOp>(loc, rewriter.getI32Type(), value);
    return rewriter.create<arith::TruncIOp>(loc, rewriter.getI32Type(), value);
  }
  return Value();
}

static Value asI64(Location loc, Value value,
                   ConversionPatternRewriter &rewriter) {
  if (!value)
    return Value();
  if (value.getType().isInteger(64))
    return value;
  if (auto intTy = dyn_cast<IntegerType>(value.getType())) {
    if (intTy.getWidth() < 64)
      return rewriter.create<arith::ExtUIOp>(loc, rewriter.getI64Type(), value);
    return rewriter.create<arith::TruncIOp>(loc, rewriter.getI64Type(), value);
  }
  return Value();
}

static Value constI32(Location loc, int64_t value,
                      ConversionPatternRewriter &rewriter) {
  return rewriter.create<arith::ConstantIntOp>(loc, rewriter.getI32Type(),
                                               value);
}

static Value constI64(Location loc, int64_t value,
                      ConversionPatternRewriter &rewriter) {
  return rewriter.create<arith::ConstantIntOp>(loc, rewriter.getI64Type(),
                                               value);
}

static std::optional<int64_t> intAttr(Operation *op, StringRef name) {
  if (auto attr = op->getAttrOfType<IntegerAttr>(name))
    return attr.getInt();
  return std::nullopt;
}

static int64_t intAttrOr(Operation *op, StringRef name, int64_t fallback) {
  if (auto value = intAttr(op, name))
    return *value;
  return fallback;
}

static std::optional<int64_t> enumAttr(Operation *op, StringRef name) {
  // I32EnumAttr is stored as an IntegerAttr.
  if (auto attr = op->getAttrOfType<IntegerAttr>(name))
    return attr.getInt();
  return std::nullopt;
}

static std::optional<int64_t> coopKindAttr(Operation *op, StringRef name) {
  if (auto attr = op->getAttrOfType<IntegerAttr>(name))
    return attr.getInt();
  if (auto str = op->getAttrOfType<StringAttr>(name)) {
    StringRef value = str.getValue();
    if (value == "thread")
      return kCoopThread;
    if (value == "warp")
      return kCoopWarp;
    if (value == "block")
      return kCoopBlock;
  }
  return std::nullopt;
}

/// The communicator operand, or function argument 1 (device communicator).
static Value getCommValue(Operation *op, ValueRange operands, unsigned index,
                          ConversionPatternRewriter &rewriter) {
  if (operands.size() > index)
    return operands[index];
  return getFunctionArg(op, 1, rewriter);
}

static Value createCall(Location loc, Type resultTy, ValueRange args,
                        StringRef symbol, ConversionPatternRewriter &rewriter,
                        bool pure = false) {
  return rewriter
      .create<::mlir::gcu::ExternDeviceCallOp>(loc, resultTy, args,
                                       rewriter.getStringAttr(kFlagCxLib),
                                       rewriter.getStringAttr(symbol),
                                       rewriter.getBoolAttr(pure))
      .getResult();
}

static void createVoidCall(Location loc, ValueRange args, StringRef symbol,
                           ConversionPatternRewriter &rewriter,
                           bool pure = false) {
  rewriter.create<::mlir::gcu::ExternDeviceCallOp>(
      loc, TypeRange{}, args, rewriter.getStringAttr(kFlagCxLib),
      rewriter.getStringAttr(symbol), rewriter.getBoolAttr(pure));
}

/// Byte width of the pointee of a remote pointer result.
static int64_t pointeeByteWidth(Type originalResultTy) {
  if (auto ptrTy = dyn_cast<triton::PointerType>(originalResultTy)) {
    Type pointee = ptrTy.getPointeeType();
    if (pointee.isIntOrFloat())
      return std::max<int64_t>(1, pointee.getIntOrFloatBitWidth() / 8);
  }
  return 1;
}

// ---------------------------------------------------------------------------
// Pattern base (string based, benefit configurable so the FlagCX barrier can
// take precedence over the generic cluster/grid barrier pattern)
// ---------------------------------------------------------------------------
class FlagCxGenericPattern : public ConversionPattern {
public:
  FlagCxGenericPattern(StringRef opName, const TypeConverter &converter,
                       MLIRContext *ctx,
                       triton::gcu::FirstLastUserAnalysis &userAnalysis,
                       std::map<Operation *, Operation *> &replaced2Origin,
                       triton::gcu::DTETagPool &pTagPool, PatternBenefit benefit)
      : ConversionPattern(converter, opName, benefit, ctx),
        userAnalysis(userAnalysis), replaced2Origin(replaced2Origin),
        pTagPool(pTagPool) {}

protected:
  triton::gcu::FirstLastUserAnalysis &userAnalysis;
  std::map<Operation *, Operation *> &replaced2Origin;
  triton::gcu::DTETagPool &pTagPool;
};

// ---------------------------------------------------------------------------
// Rank / size queries
// ---------------------------------------------------------------------------
struct TleFlagCxGetDeviceIdLowering : FlagCxGenericPattern {
  TleFlagCxGetDeviceIdLowering(
      const TypeConverter &converter, MLIRContext *ctx,
      triton::gcu::FirstLastUserAnalysis &userAnalysis,
      std::map<Operation *, Operation *> &replaced2Origin,
      triton::gcu::DTETagPool &pTagPool)
      : FlagCxGenericPattern("tle.get_device_id", converter, ctx, userAnalysis,
                             replaced2Origin, pTagPool, /*benefit=*/1) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op->getLoc();
    Value comm = getCommValue(op, operands, /*index=*/0, rewriter);
    Value commPtr = toFlagCxPtr(loc, comm, rewriter);
    if (!commPtr)
      return op->emitError("tle.get_device_id: cannot materialize communicator");
    Value rank = createCall(loc, rewriter.getI32Type(), {commPtr},
                            "flagcxDevCommGetIntraRank", rewriter);
    rewriter.replaceOp(op, rank);
    return success();
  }
};

struct TleFlagCxGetLocalRankLowering : FlagCxGenericPattern {
  TleFlagCxGetLocalRankLowering(
      const TypeConverter &converter, MLIRContext *ctx,
      triton::gcu::FirstLastUserAnalysis &userAnalysis,
      std::map<Operation *, Operation *> &replaced2Origin,
      triton::gcu::DTETagPool &pTagPool)
      : FlagCxGenericPattern("tle.get local rank", converter, ctx, userAnalysis,
                             replaced2Origin, pTagPool, /*benefit=*/1) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op->getLoc();
    Value comm = getCommValue(op, operands, /*index=*/0, rewriter);
    Value commPtr = toFlagCxPtr(loc, comm, rewriter);
    if (!commPtr)
      return op->emitError(
          "tle.get local rank: cannot materialize communicator");
    Value rank = createCall(loc, rewriter.getI32Type(), {commPtr},
                            "flagcxDevCommGetIntraRank", rewriter);
    rewriter.replaceOp(op, rank);
    return success();
  }
};

struct TleFlagCxGetNumPesLowering : FlagCxGenericPattern {
  TleFlagCxGetNumPesLowering(
      const TypeConverter &converter, MLIRContext *ctx,
      triton::gcu::FirstLastUserAnalysis &userAnalysis,
      std::map<Operation *, Operation *> &replaced2Origin,
      triton::gcu::DTETagPool &pTagPool)
      : FlagCxGenericPattern("tle.get_num_pes", converter, ctx, userAnalysis,
                             replaced2Origin, pTagPool, /*benefit=*/1) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op->getLoc();
    Value comm = getCommValue(op, operands, /*index=*/0, rewriter);
    Value commPtr = toFlagCxPtr(loc, comm, rewriter);
    if (!commPtr)
      return op->emitError("tle.get_num_pes: cannot materialize communicator");
    Value size = createCall(loc, rewriter.getI32Type(), {commPtr},
                            "flagcxDevCommGetIntraSize", rewriter);
    rewriter.replaceOp(op, size);
    return success();
  }
};

struct TleFlagCxGetWorldRankLowering : FlagCxGenericPattern {
  TleFlagCxGetWorldRankLowering(
      const TypeConverter &converter, MLIRContext *ctx,
      triton::gcu::FirstLastUserAnalysis &userAnalysis,
      std::map<Operation *, Operation *> &replaced2Origin,
      triton::gcu::DTETagPool &pTagPool)
      : FlagCxGenericPattern("tle.get_world_rank", converter, ctx, userAnalysis,
                             replaced2Origin, pTagPool, /*benefit=*/1) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op->getLoc();
    Value comm = getCommValue(op, operands, /*index=*/0, rewriter);
    Value commPtr = toFlagCxPtr(loc, comm, rewriter);
    if (!commPtr)
      return op->emitError(
          "tle.get_world_rank: cannot materialize communicator");
    Value rank = createCall(loc, rewriter.getI32Type(), {commPtr},
                            "flagcxDevCommGetRank", rewriter);
    rewriter.replaceOp(op, rank);
    return success();
  }
};

// ---------------------------------------------------------------------------
// tle.remote_pointers(space="device") -> flagcxGetIntraPointerC
// ---------------------------------------------------------------------------
struct TleFlagCxRemotePointersLowering : FlagCxGenericPattern {
  TleFlagCxRemotePointersLowering(
      const TypeConverter &converter, MLIRContext *ctx,
      triton::gcu::FirstLastUserAnalysis &userAnalysis,
      std::map<Operation *, Operation *> &replaced2Origin,
      triton::gcu::DTETagPool &pTagPool)
      : FlagCxGenericPattern("tle.remote_pointers", converter, ctx,
                             userAnalysis, replaced2Origin, pTagPool,
                             /*benefit=*/1) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto spaceAttr = op->getAttrOfType<StringAttr>("space");
    if (!spaceAttr || spaceAttr.getValue() != "device")
      return failure(); // cluster/chiplet/node are not FlagCX pointer paths

    if (op->getNumResults() != 1)
      return op->emitError("tle.remote_pointers: expected a single result");

    auto loc = op->getLoc();
    SmallVector<Value> ops(operands.begin(), operands.end());

    // Operand segments: Optional src, Optional comm, shard_id, Optional offset.
    bool hasSrc = false, hasComm = false, hasOffset = false;
    if (auto seg = op->getAttrOfType<DenseI32ArrayAttr>("operandSegmentSizes")) {
      ArrayRef<int32_t> sizes = seg.asArrayRef();
      if (sizes.size() >= 4) {
        hasSrc = sizes[0] > 0;
        hasComm = sizes[1] > 0;
        hasOffset = sizes[3] > 0;
      }
    }
    unsigned idx = 0;
    Value src = hasSrc ? ops[idx++] : Value();
    Value comm = hasComm ? ops[idx++] : Value();
    if (idx >= ops.size())
      return op->emitError("tle.remote_pointers: missing shard_id");
    Value shardId = ops[idx++];
    Value offset = hasOffset && idx < ops.size() ? ops[idx++] : Value();
    (void)comm;

    if (!src)
      return op->emitError("tle.remote_pointers(space=device): missing source "
                           "memory handle");
    if (!offset)
      return op->emitError("tle.remote_pointers(space=device): missing offset");

    int64_t elemBytes = pointeeByteWidth(op->getResult(0).getType());
    Value offsetI64 = asI64(loc, offset, rewriter);
    Value peer = asI32(loc, shardId, rewriter);
    if (!offsetI64 || !peer)
      return op->emitError("tle.remote_pointers: unsupported operand types");

    Value byteOffset = offsetI64;
    if (elemBytes != 1) {
      byteOffset = rewriter.create<arith::MulIOp>(
          loc, offsetI64, constI64(loc, elemBytes, rewriter));
    }

    Value memPtr = toFlagCxPtr(loc, src, rewriter);
    if (!memPtr)
      return op->emitError(
          "tle.remote_pointers: cannot materialize memory handle");

    Type i8PtrTy =
        ::mlir::gcu::PtrType::get(rewriter.getContext(), rewriter.getI8Type());
    Value remotePtr =
        createCall(loc, i8PtrTy, {memPtr, byteOffset, peer},
                   "flagcxGetIntraPointerC", rewriter, /*pure=*/false);

    // The FlagCX ABI returns a generic pointer; restore the kernel's pointer
    // type (the GCU type converter maps every gcu.ptr to llvm.ptr).
    Type convertedTy = getTypeConverter()->convertType(op->getResult(0).getType());
    if (!convertedTy || !isa<::mlir::gcu::PtrType>(convertedTy))
      return op->emitError(
          "tle.remote_pointers: unsupported result type (expect a scalar "
          "pointer)");
    Value asInt = rewriter.create<::mlir::gcu::PtrToIntOp>(loc, rewriter.getI64Type(),
                                                   remotePtr);
    Value typed = rewriter.create<::mlir::gcu::IntToPtrOp>(loc, convertedTy, asInt);
    rewriter.replaceOp(op, typed);
    return success();
  }
};

// ---------------------------------------------------------------------------
// tle.node_put / tle.node_get
//
// net = flagcxDevNetGetFromCommS(comm, contextId)
// flagcxDevNetPutS(net, comm, WORLD, peer, dst, dstOff, src, srcOff, bytes, coop)
// flagcxDevNetGetS(net, comm, WORLD, peer, src, srcOff, dst, dstOff, bytes, coop)
// ---------------------------------------------------------------------------
struct TleFlagCxNodeTransferLowering : FlagCxGenericPattern {
  bool isPut;
  TleFlagCxNodeTransferLowering(
      StringRef opName, bool isPut, const TypeConverter &converter,
      MLIRContext *ctx, triton::gcu::FirstLastUserAnalysis &userAnalysis,
      std::map<Operation *, Operation *> &replaced2Origin,
      triton::gcu::DTETagPool &pTagPool)
      : FlagCxGenericPattern(opName, converter, ctx, userAnalysis,
                             replaced2Origin, pTagPool, /*benefit=*/1),
        isPut(isPut) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    if (operands.size() < 7)
      return op->emitError("node transfer: expected 7 operands");

    auto loc = op->getLoc();
    // src, dst_mem, comm, peer, src_offset, dst_offset, nelems
    Value src = toFlagCxPtr(loc, operands[0], rewriter);
    Value dst = toFlagCxPtr(loc, operands[1], rewriter);
    Value comm = toFlagCxPtr(loc, operands[2], rewriter);
    Value peer = asI32(loc, operands[3], rewriter);
    Value srcOff = asI64(loc, operands[4], rewriter);
    Value dstOff = asI64(loc, operands[5], rewriter);
    Value nelems = asI64(loc, operands[6], rewriter);
    if (!src || !dst || !comm || !peer || !srcOff || !dstOff || !nelems)
      return op->emitError("node transfer: unsupported operand types");

    int64_t contextId = intAttrOr(op, "context_id", 0);
    int64_t elemBytes = intAttrOr(op, "elem_bytes", 1);
    int64_t coopKind = intAttrOr(op, "coop_kind", kCoopBlock);

    Value elemBytesVal = constI64(loc, elemBytes, rewriter);
    if (elemBytes != 1) {
      srcOff = rewriter.create<arith::MulIOp>(loc, srcOff, elemBytesVal);
      dstOff = rewriter.create<arith::MulIOp>(loc, dstOff, elemBytesVal);
      nelems = rewriter.create<arith::MulIOp>(loc, nelems, elemBytesVal);
    }

    Type i8PtrTy =
        ::mlir::gcu::PtrType::get(rewriter.getContext(), rewriter.getI8Type());
    Value net = createCall(loc, i8PtrTy,
                           {comm, constI32(loc, contextId, rewriter)},
                           "flagcxDevNetGetFromCommS", rewriter);

    Value teamKind = constI32(loc, kTeamWorld, rewriter);
    Value coop = constI32(loc, coopKind, rewriter);
    if (isPut) {
      createVoidCall(loc,
                     {net, comm, teamKind, peer, dst, dstOff, src, srcOff,
                      nelems, coop},
                     "flagcxDevNetPutS", rewriter);
    } else {
      createVoidCall(loc,
                     {net, comm, teamKind, peer, src, srcOff, dst, dstOff,
                      nelems, coop},
                     "flagcxDevNetGetS", rewriter);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

// ---------------------------------------------------------------------------
// Barrier: tle.flagcx_barrier (typed attrs) and tle.distributed_barrier
// (string space/group_kind). Only device/inter/world spaces are FlagCX.
// ---------------------------------------------------------------------------
static std::optional<int32_t> teamKindFromSpace(StringRef space) {
  if (space == "device" || space == "intra" || space == "intra_node")
    return kTeamIntra;
  if (space == "inter" || space == "inter_node")
    return kTeamInter;
  if (space == "world")
    return kTeamWorld;
  return std::nullopt;
}

static void emitBarrierCall(Location loc, Value commPtr, int32_t teamKind,
                            int64_t index, int64_t contextId, int64_t coopKind,
                            int64_t order, int64_t scope, StringRef barrierType,
                            ConversionPatternRewriter &rewriter) {
  StringRef symbol = "flagcxDevBarrierSync";
  if (barrierType == "arrive")
    symbol = "flagcxDevBarrierArrive";
  else if (barrierType == "wait")
    symbol = "flagcxDevBarrierWait";

  createVoidCall(loc,
                 {commPtr, constI32(loc, teamKind, rewriter),
                  constI32(loc, index, rewriter),
                  constI32(loc, contextId, rewriter),
                  constI32(loc, coopKind, rewriter),
                  constI32(loc, order, rewriter),
                  constI32(loc, scope, rewriter)},
                 symbol, rewriter);
}

struct TleFlagCxBarrierLowering : FlagCxGenericPattern {
  TleFlagCxBarrierLowering(
      const TypeConverter &converter, MLIRContext *ctx,
      triton::gcu::FirstLastUserAnalysis &userAnalysis,
      std::map<Operation *, Operation *> &replaced2Origin,
      triton::gcu::DTETagPool &pTagPool)
      : FlagCxGenericPattern("tle.flagcx_barrier", converter, ctx,
                             userAnalysis, replaced2Origin, pTagPool,
                             /*benefit=*/2) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op->getLoc();
    Value comm = getCommValue(op, operands, /*index=*/0, rewriter);
    Value commPtr = toFlagCxPtr(loc, comm, rewriter);
    if (!commPtr)
      return op->emitError("tle.flagcx_barrier: cannot materialize "
                           "communicator");

    std::optional<int64_t> teamKind = enumAttr(op, "team_kind");
    if (!teamKind)
      return op->emitError("tle.flagcx_barrier: missing team_kind");
    int64_t coopKind = coopKindAttr(op, "coop_kind").value_or(kCoopBlock);
    int64_t index = intAttrOr(op, "index", 0);
    int64_t contextId = intAttrOr(op, "context_id", 0);
    int64_t order = enumAttr(op, "order").value_or(3 /* acq_rel */);
    int64_t scope = enumAttr(op, "scope").value_or(0 /* system */);
    auto typeAttr = op->getAttrOfType<StringAttr>("barrier_type");
    StringRef barrierType = typeAttr ? typeAttr.getValue() : "sync";

    emitBarrierCall(loc, commPtr, static_cast<int32_t>(*teamKind), index,
                    contextId, coopKind, order, scope, barrierType, rewriter);
    rewriter.eraseOp(op);
    return success();
  }
};

struct TleDistributedBarrierFlagCxLowering : FlagCxGenericPattern {
  TleDistributedBarrierFlagCxLowering(
      const TypeConverter &converter, MLIRContext *ctx,
      triton::gcu::FirstLastUserAnalysis &userAnalysis,
      std::map<Operation *, Operation *> &replaced2Origin,
      triton::gcu::DTETagPool &pTagPool)
      : FlagCxGenericPattern("tle.distributed_barrier", converter, ctx,
                             userAnalysis, replaced2Origin, pTagPool,
                             /*benefit=*/2) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    auto spaceAttr = op->getAttrOfType<StringAttr>("space");
    if (!spaceAttr)
      return failure(); // generic/cluster/grid barrier: leave to TleOpToGCU
    auto teamKind = teamKindFromSpace(spaceAttr.getValue());
    if (!teamKind)
      return failure(); // cluster/chiplet/grid

    auto loc = op->getLoc();
    Value comm = getCommValue(op, operands, /*index=*/0, rewriter);
    Value commPtr = toFlagCxPtr(loc, comm, rewriter);
    if (!commPtr)
      return op->emitError("tle.distributed_barrier: cannot materialize "
                           "communicator");

    auto coopAttr = op->getAttrOfType<StringAttr>("group_kind");
    int64_t coopKind = kCoopBlock;
    if (coopAttr) {
      StringRef value = coopAttr.getValue();
      if (value == "thread")
        coopKind = kCoopThread;
      else if (value == "warp")
        coopKind = kCoopWarp;
    }
    int64_t index = intAttrOr(op, "barrier_index", 0);
    int64_t contextId = intAttrOr(op, "context_id", 0);
    int64_t order = enumAttr(op, "order").value_or(3 /* acq_rel */);
    int64_t scope = enumAttr(op, "memory_scope").value_or(0 /* system */);
    auto typeAttr = op->getAttrOfType<StringAttr>("barrier_type");
    StringRef barrierType = typeAttr ? typeAttr.getValue() : "sync";

    emitBarrierCall(loc, commPtr, *teamKind, index, contextId, coopKind, order,
                    scope, barrierType, rewriter);
    rewriter.eraseOp(op);
    return success();
  }
};

// ---------------------------------------------------------------------------
// tle.signal / tle.flagcx signal
//   inc: flagcxDevSignalInc(comm, team, peer, slot, ctx, coop, scope)
//   add: flagcxDevSignalAdd(comm, team, peer, slot, value, ctx, coop, scope)
// ---------------------------------------------------------------------------
struct TleFlagCxSignalLowering : FlagCxGenericPattern {
  TleFlagCxSignalLowering(
      StringRef opName, const TypeConverter &converter, MLIRContext *ctx,
      triton::gcu::FirstLastUserAnalysis &userAnalysis,
      std::map<Operation *, Operation *> &replaced2Origin,
      triton::gcu::DTETagPool &pTagPool)
      : FlagCxGenericPattern(opName, converter, ctx, userAnalysis,
                             replaced2Origin, pTagPool, /*benefit=*/1) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    if (operands.size() < 3)
      return op->emitError("signal: expected comm, peer and slot_id");

    auto loc = op->getLoc();
    Value commPtr = toFlagCxPtr(loc, operands[0], rewriter);
    Value peer = asI32(loc, operands[1], rewriter);
    Value slot = asI32(loc, operands[2], rewriter);
    if (!commPtr || !peer || !slot)
      return op->emitError("signal: unsupported operand types");

    int64_t signalOp = enumAttr(op, "signal_op").value_or(kSignalInc);
    int64_t teamKind = enumAttr(op, "team_kind").value_or(kTeamIntra);
    int64_t coopKind = coopKindAttr(op, "coop_kind").value_or(kCoopBlock);
    int64_t contextId = intAttrOr(op, "context_id", 0);
    int64_t scope = enumAttr(op, "scope").value_or(0 /* system */);

    SmallVector<Value> args{commPtr, constI32(loc, teamKind, rewriter), peer,
                            slot,    constI32(loc, contextId, rewriter),
                            constI32(loc, coopKind, rewriter),
                            constI32(loc, scope, rewriter)};
    StringRef symbol = "flagcxDevSignalInc";
    if (signalOp == kSignalAdd) {
      Value value = operands.size() > 3 ? asI64(loc, operands[3], rewriter)
                                        : constI64(loc, 0, rewriter);
      if (!value)
        return op->emitError("signal: unsupported value type");
      args.insert(args.begin() + 4, value);
      symbol = "flagcxDevSignalAdd";
    }
    createVoidCall(loc, args, symbol, rewriter);
    rewriter.eraseOp(op);
    return success();
  }
};

// ---------------------------------------------------------------------------
// tle.signal_wait / tle.flagcx signal_wait
//   signal : flagcxDevWaitSignal(comm, slot, least, 64, ctx, coop, order)
//   counter: flagcxDevWaitCounter(comm, slot, least, 56, ctx, coop, order)
//   shadow : flagcxDevWaitSignalMeetShadow(comm, ctx, slot, 64, coop, order)
// ---------------------------------------------------------------------------
struct TleFlagCxSignalWaitLowering : FlagCxGenericPattern {
  TleFlagCxSignalWaitLowering(
      StringRef opName, const TypeConverter &converter, MLIRContext *ctx,
      triton::gcu::FirstLastUserAnalysis &userAnalysis,
      std::map<Operation *, Operation *> &replaced2Origin,
      triton::gcu::DTETagPool &pTagPool)
      : FlagCxGenericPattern(opName, converter, ctx, userAnalysis,
                             replaced2Origin, pTagPool, /*benefit=*/1) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    if (operands.size() < 2)
      return op->emitError("signal_wait: expected comm and slot_id");

    auto loc = op->getLoc();
    Value commPtr = toFlagCxPtr(loc, operands[0], rewriter);
    Value slot = asI32(loc, operands[1], rewriter);
    if (!commPtr || !slot)
      return op->emitError("signal_wait: unsupported operand types");

    int64_t waitKind = enumAttr(op, "wait_kind").value_or(kWaitSignal);
    int64_t coopKind = coopKindAttr(op, "coop_kind").value_or(kCoopBlock);
    int64_t contextId = intAttrOr(op, "context_id", 0);
    int64_t order = enumAttr(op, "order").value_or(1 /* acquire */);
    Value context = constI32(loc, contextId, rewriter);
    Value coop = constI32(loc, coopKind, rewriter);
    Value orderVal = constI32(loc, order, rewriter);

    if (waitKind == kWaitShadow) {
      createVoidCall(loc,
                     {commPtr, context, slot, constI32(loc, 64, rewriter), coop,
                      orderVal},
                     "flagcxDevWaitSignalMeetShadow", rewriter);
      rewriter.eraseOp(op);
      return success();
    }

    Value target = operands.size() > 2 ? asI64(loc, operands[2], rewriter)
                                       : constI64(loc, 0, rewriter);
    if (!target)
      return op->emitError("signal_wait: unsupported target type");

    if (waitKind == kWaitCounter) {
      createVoidCall(loc,
                     {commPtr, slot, target, constI32(loc, 56, rewriter),
                      context, coop, orderVal},
                     "flagcxDevWaitCounter", rewriter);
    } else {
      createVoidCall(loc,
                     {commPtr, slot, target, constI32(loc, 64, rewriter),
                      context, coop, orderVal},
                     "flagcxDevWaitSignal", rewriter);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

} // namespace triton
} // namespace mlir

// ---------------------------------------------------------------------------
// Population entry point
// ---------------------------------------------------------------------------
void mlir::triton::populateTLEFlagCxDistributeOpToGCUPatterns(
    const TypeConverter &converter, RewritePatternSet &patterns,
    ConversionTarget &target, triton::gcu::FirstLastUserAnalysis &userAnalysis,
    std::map<Operation *, Operation *> &replaced2Origin,
    triton::gcu::DTETagPool &pTagPool) {
  auto *ctx = patterns.getContext();

  patterns.add<TleFlagCxGetDeviceIdLowering>(converter, ctx, userAnalysis,
                                             replaced2Origin, pTagPool);
  patterns.add<TleFlagCxGetLocalRankLowering>(converter, ctx, userAnalysis,
                                              replaced2Origin, pTagPool);
  patterns.add<TleFlagCxGetNumPesLowering>(converter, ctx, userAnalysis,
                                           replaced2Origin, pTagPool);
  patterns.add<TleFlagCxGetWorldRankLowering>(converter, ctx, userAnalysis,
                                              replaced2Origin, pTagPool);
  patterns.add<TleFlagCxRemotePointersLowering>(converter, ctx, userAnalysis,
                                                replaced2Origin, pTagPool);
  patterns.add<TleFlagCxNodeTransferLowering>("tle.remote_put", /*isPut=*/true,
                                              converter, ctx, userAnalysis,
                                              replaced2Origin, pTagPool);
  patterns.add<TleFlagCxNodeTransferLowering>("tle.remote_get", /*isPut=*/false,
                                              converter, ctx, userAnalysis,
                                              replaced2Origin, pTagPool);
  patterns.add<TleFlagCxBarrierLowering>(converter, ctx, userAnalysis,
                                         replaced2Origin, pTagPool);
  patterns.add<TleDistributedBarrierFlagCxLowering>(converter, ctx, userAnalysis,
                                                    replaced2Origin, pTagPool);
  patterns.add<TleFlagCxSignalLowering>("tle.signal", converter, ctx,
                                        userAnalysis, replaced2Origin, pTagPool);
  patterns.add<TleFlagCxSignalLowering>("tle.flagcx signal", converter, ctx,
                                        userAnalysis, replaced2Origin, pTagPool);
  patterns.add<TleFlagCxSignalWaitLowering>("tle.signal_wait", converter, ctx,
                                            userAnalysis, replaced2Origin,
                                            pTagPool);
  patterns.add<TleFlagCxSignalWaitLowering>("tle.flagcx signal_wait", converter,
                                            ctx, userAnalysis, replaced2Origin,
                                            pTagPool);

  // Unknown TLE ops are left alone by applyPartialConversion; mark ours
  // illegal so the patterns above actually run.
  for (StringRef name :
       {"tle.get_device_id", "tle.get local rank", "tle.get_num_pes",
        "tle.get_world_rank", "tle.remote_pointers", "tle.remote_put",
        "tle.remote_get", "tle.flagcx_barrier", "tle.distributed_barrier",
        "tle.signal", "tle.flagcx signal", "tle.signal_wait",
        "tle.flagcx signal_wait"}) {
    target.addDynamicallyLegalOp(OperationName(name, ctx),
                                 [](Operation *) { return false; });
  }
}
