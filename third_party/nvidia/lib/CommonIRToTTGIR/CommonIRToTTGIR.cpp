// MIT License
//
// Copyright (c) 2025 The FlagOS Contributors

#include "nvidia/include/CommonIRToTTGIR/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include <limits>

namespace mlir::triton {

#define GEN_PASS_DEF_COMMONIRTOTTGIR
#include "nvidia/include/CommonIRToTTGIR/Passes.h.inc"

namespace {

namespace tile = mlir::triton::tile;
namespace ttg = mlir::triton::gpu;

static FailureOr<ttg::MemDescType> getMemDescType(Operation *op,
                                                  tile::BufType bufferType) {
  if (bufferType.getMemorySpace() != tile::MemorySpace::Shared) {
    op->emitError("GPU TileIR conversion currently requires #tile.shared");
    return failure();
  }

  Attribute layout = op->getAttr("tle.gpu_layout");
  if (!layout) {
    op->emitError("is missing the preserved tle.gpu_layout attribute");
    return failure();
  }
  if (!isa<ttg::SharedEncodingTrait>(layout)) {
    op->emitError("requires a preserved TritonGPU shared-memory layout");
    return failure();
  }

  auto memorySpace = ttg::SharedMemorySpaceAttr::get(op->getContext());
  return ttg::MemDescType::get(bufferType.getShape(),
                               bufferType.getElementType(), layout, memorySpace,
                               /*mutableMemory=*/true);
}

static FailureOr<ttg::MemDescType>
getSubviewMemDescType(tile::SubViewOp op, ttg::MemDescType sourceType) {
  auto resultType =
      getMemDescType(op, cast<tile::BufType>(op.getResult().getType()));
  if (failed(resultType))
    return failure();
#ifdef __TLE__
  // A subslice and a slot of a subslice use the backing allocation's
  // strides. A slot of an unsliced buffer uses its compact shape.
  if (sourceType.getRank() == resultType->getRank() ||
      sourceType.getAllocShape() != sourceType.getShape()) {
    return ttg::MemDescType::get(
        resultType->getShape(), resultType->getElementType(),
        resultType->getEncoding(), resultType->getMemorySpace(),
        resultType->getMutableMemory(), sourceType.getAllocShape());
  }
#endif
  return *resultType;
}

static FailureOr<ttg::MemDescType>
inferCallOperandMemDescType(Value operand,
                            const llvm::DenseMap<Value, Value> &mapped) {
  if (auto it = mapped.find(operand); it != mapped.end())
    return dyn_cast<ttg::MemDescType>(it->second.getType());
  if (auto type = dyn_cast<ttg::MemDescType>(operand.getType()))
    return type;

  // Calls can pass a view before the pass has lowered tile.subview.
  auto subview = operand.getDefiningOp<tile::SubViewOp>();
  if (!subview)
    return ttg::MemDescType{};
  auto sourceType = inferCallOperandMemDescType(subview.getSource(), mapped);
  if (failed(sourceType) || !*sourceType)
    return sourceType;
  return getSubviewMemDescType(subview, *sourceType);
}

static FailureOr<Value>
lookupBuffer(Operation *op, Value buffer,
             const llvm::DenseMap<Value, Value> &mapped) {
  auto it = mapped.find(buffer);
  if (it == mapped.end()) {
    op->emitError("uses a TileIR buffer without a converted allocation");
    return failure();
  }
  return it->second;
}

static FailureOr<ttg::MemDescType>
inferMemDescType(ModuleOp module, triton::FuncOp func, BlockArgument argument,
                 const llvm::DenseMap<Value, Value> &mapped) {
  ttg::MemDescType inferred;
  for (Operation *user : argument.getUsers()) {
    auto bridge = dyn_cast<UnrealizedConversionCastOp>(user);
    if (!bridge || bridge.getInputs().size() != 1 ||
        bridge.getInputs().front() != argument || bridge->getNumResults() != 1)
      continue;
    auto type = dyn_cast<ttg::MemDescType>(bridge.getResult(0).getType());
    if (!type)
      continue;
    if (inferred && inferred != type) {
      bridge.emitError(
          "conflicting descriptor types for the same TileIR buffer");
      return failure();
    }
    inferred = type;
  }
  if (!inferred) {
    unsigned argumentNumber = argument.getArgNumber();
    WalkResult result = module.walk([&](triton::CallOp call) {
      if (inferred ||
          module.lookupSymbol<triton::FuncOp>(call.getCallee()) != func ||
          argumentNumber >= call.getNumOperands())
        return WalkResult::advance();
      auto type =
          inferCallOperandMemDescType(call.getOperand(argumentNumber), mapped);
      if (failed(type))
        return WalkResult::interrupt();
      inferred = *type;
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      return failure();
  }
  if (!inferred) {
    emitError(argument.getLoc())
        << "cannot infer a TritonGPU descriptor type for TileIR block argument";
    return failure();
  }
  return inferred;
}

// Keep the original types until all TileIR users have been converted. A
// temporary bridge exposes the descriptor at the same point as the SSA value.
static void bridgeBuffer(Value value, Type type,
                         llvm::DenseMap<Value, Value> &mapped,
                         SmallVectorImpl<UnrealizedConversionCastOp> &bridges) {
  OpBuilder builder(value.getContext());
  builder.setInsertionPointAfterValue(value);
  auto bridge = builder.create<UnrealizedConversionCastOp>(
      value.getLoc(), TypeRange{type}, ValueRange{value});
  mapped[value] = bridge.getResult(0);
  bridges.push_back(bridge);
}

static LogicalResult
convertFunctionArguments(ModuleOp module, llvm::DenseMap<Value, Value> &mapped,
                         SmallVectorImpl<UnrealizedConversionCastOp> &bridges) {
  for (auto func : module.getOps<triton::FuncOp>()) {
    if (func.getBody().empty())
      continue;
    Block &entry = func.getBody().front();
    for (BlockArgument argument : entry.getArguments()) {
      if (!isa<tile::BufType>(argument.getType()))
        continue;
      auto type = inferMemDescType(module, func, argument, mapped);
      if (failed(type))
        return failure();
      bridgeBuffer(argument, *type, mapped, bridges);
    }
  }
  return success();
}

static LogicalResult convertWarpSpecializeCaptures(
    ModuleOp module, llvm::DenseMap<Value, Value> &mapped,
    SmallVectorImpl<UnrealizedConversionCastOp> &bridges) {
  bool failedConversion = false;
  module.walk([&](ttg::WarpSpecializeOp op) {
    if (failedConversion)
      return;
    auto captures = op.getExplicitCaptures();
    for (Region *region : op.getPartitionRegions()) {
      for (auto [index, capture] : llvm::enumerate(captures)) {
        BlockArgument argument = region->getArgument(index);
        if (!isa<tile::BufType>(argument.getType()))
          continue;
        auto converted = lookupBuffer(op, capture, mapped);
        if (failed(converted)) {
          failedConversion = true;
          return;
        }
        bridgeBuffer(argument, (*converted).getType(), mapped, bridges);
      }
    }
  });
  return failure(failedConversion);
}

static bool isPointerLike(Type type) {
  if (isa<triton::PointerType>(type))
    return true;
  auto tensorType = dyn_cast<RankedTensorType>(type);
  return tensorType && isa<triton::PointerType>(tensorType.getElementType());
}

static Type getPointeeValueType(Type pointerType) {
  if (auto ptr = dyn_cast<triton::PointerType>(pointerType))
    return ptr.getPointeeType();
  auto tensorType = dyn_cast<RankedTensorType>(pointerType);
  if (!tensorType)
    return {};
  auto ptr = dyn_cast<triton::PointerType>(tensorType.getElementType());
  if (!ptr)
    return {};
  return RankedTensorType::get(tensorType.getShape(), ptr.getPointeeType(),
                               tensorType.getEncoding());
}

static FailureOr<Value> castToI32(OpBuilder &builder, Location loc,
                                  Value value) {
  if (value.getType().isInteger(32))
    return value;
  if (value.getType().isIndex())
    return builder.create<arith::IndexCastOp>(loc, builder.getI32Type(), value)
        .getResult();
  emitError(loc) << "expected an index or i32 TileIR subview offset";
  return failure();
}

static FailureOr<int64_t> getConstantOffset(Value value) {
  if (auto indexCast = value.getDefiningOp<arith::IndexCastOp>())
    value = indexCast.getIn();
  auto constant = value.getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return failure();
  auto integer = dyn_cast<IntegerAttr>(constant.getValue());
  if (!integer)
    return failure();
  return integer.getInt();
}

static LogicalResult checkTensorType(Operation *op, Type type,
                                     ttg::MemDescType bufferType) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor || tensor.getShape() != bufferType.getShape() ||
      tensor.getElementType() != bufferType.getElementType())
    return op->emitError(
        "requires a full-buffer tensor with matching shape and element type");
  return success();
}

static LogicalResult checkCopy(tile::CopyOp op, Value pointers,
                               ttg::MemDescType bufferType) {
  // The frozen CommonIR interface carries more copy modes than this backend
  // supports. Reject their semantics rather than silently doing a plain copy.
  if (op->hasAttr("engine") || op->hasAttr("transpose") ||
      op->hasAttr("dst_nz_layout") ||
      (op.getSrcLayout() && *op.getSrcLayout() != tile::Layout::ND))
    return op.emitError("GPU tile.copy supports only plain ND copies without "
                        "engine, transpose or NZ layout attributes");
  auto tensor = dyn_cast<RankedTensorType>(pointers.getType());
  auto pointer = tensor ? dyn_cast<triton::PointerType>(tensor.getElementType())
                        : triton::PointerType();
  if (!pointer || pointer.getAddressSpace() != 1)
    return op.emitError("GPU tile.copy requires a tensor of global pointers");
  return checkTensorType(op, getPointeeValueType(pointers.getType()),
                         bufferType);
}

static LogicalResult
convertAllocations(ModuleOp module, llvm::DenseMap<Value, Value> &mapped,
                   SmallVectorImpl<Operation *> &eraseOps) {
  WalkResult result = module.walk([&](tile::AllocOp op) {
    auto memDescType =
        getMemDescType(op, cast<tile::BufType>(op.getResult().getType()));
    if (failed(memDescType))
      return WalkResult::interrupt();
    OpBuilder builder(op);
    auto alloc = builder.create<ttg::LocalAllocOp>(op.getLoc(), *memDescType);
    if (auto alignment = op->getAttrOfType<IntegerAttr>("alignment"))
      alloc.setAlignmentAttr(alignment);
    mapped[op.getResult()] = alloc;
    eraseOps.push_back(op);
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

// Native views already have storage. Record their descriptors before converting
// any TileIR users (including subviews and function arguments).
static LogicalResult
recordNativeBufferBridges(ModuleOp module, llvm::DenseMap<Value, Value> &mapped,
                          SmallVectorImpl<Operation *> &eraseOps) {
  WalkResult result = module.walk([&](UnrealizedConversionCastOp op) {
    if (op.getInputs().size() != 1 || op->getNumResults() != 1)
      return WalkResult::advance();
    Value input = op.getInputs().front();
    auto desc = dyn_cast<ttg::MemDescType>(input.getType());
    auto buffer = dyn_cast<tile::BufType>(op.getResult(0).getType());
    if (!desc || !buffer)
      return WalkResult::advance();
    if (buffer.getMemorySpace() != tile::MemorySpace::Shared ||
        !isa<ttg::SharedMemorySpaceAttr>(desc.getMemorySpace()) ||
        buffer.getShape() != desc.getShape() ||
        buffer.getElementType() != desc.getElementType()) {
      op.emitError("incompatible shared descriptor for a TileIR buffer");
      return WalkResult::interrupt();
    }
    mapped[op.getResult(0)] = input;
    eraseOps.push_back(op);
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

static void
rewriteConvertedOperands(ModuleOp module,
                         const llvm::DenseMap<Value, Value> &mapped) {
  module.walk([&](Operation *op) {
    if (isa<tile::AllocOp, tile::SubViewOp, tile::CopyOp, tile::ToTensorOp,
            tile::StoreTensorOp, UnrealizedConversionCastOp>(op))
      return;
    for (OpOperand &operand : op->getOpOperands()) {
      auto it = mapped.find(operand.get());
      if (it != mapped.end())
        operand.set(it->second);
    }
  });
}

static LogicalResult
convertBufferBridges(ModuleOp module, llvm::DenseMap<Value, Value> &mapped,
                     SmallVectorImpl<Operation *> &eraseOps) {
  WalkResult result = module.walk([&](UnrealizedConversionCastOp op) {
    if (op.getInputs().size() != 1 || op->getNumResults() != 1 ||
        !isa<tile::BufType>(op.getInputs().front().getType()) ||
        !isa<ttg::MemDescType>(op.getResult(0).getType()))
      return WalkResult::advance();

    auto source = lookupBuffer(op, op.getInputs().front(), mapped);
    if (failed(source))
      return WalkResult::interrupt();
    // Leave the temporary bridge itself for finalizeConvertedValues.
    if (*source == op.getResult(0))
      return WalkResult::advance();
    if ((*source).getType() != op.getResult(0).getType()) {
      op.emitError("CommonIR buffer bridge descriptor type does not match the "
                   "converted buffer");
      return WalkResult::interrupt();
    }
    mapped[op.getResult(0)] = *source;
    eraseOps.push_back(op);
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

static void
finalizeConvertedValues(ModuleOp module,
                        ArrayRef<UnrealizedConversionCastOp> bridges) {
  for (UnrealizedConversionCastOp cast : bridges) {
    Value original = cast.getInputs().front();
    original.setType(cast.getResult(0).getType());
    cast.getResult(0).replaceAllUsesWith(original);
    cast.erase();
  }

  for (auto func : module.getOps<triton::FuncOp>()) {
    if (func.getBody().empty())
      continue;
    SmallVector<Type> inputTypes(func.getBody().front().getArgumentTypes());
    SmallVector<Type> resultTypes(func.getResultTypes());
    func.setFunctionType(
        FunctionType::get(func.getContext(), inputTypes, resultTypes));
  }
}

static WalkResult
convertSCFBuffers(Operation *op, llvm::DenseMap<Value, Value> &mapped,
                  SmallVectorImpl<UnrealizedConversionCastOp> &bridges) {
  if (auto loop = dyn_cast<scf::ForOp>(op)) {
    for (auto [init, arg, result] : llvm::zip_equal(
             loop.getInitArgs(), loop.getRegionIterArgs(), loop.getResults())) {
      if (!isa<tile::BufType>(init.getType()))
        continue;
      auto converted = lookupBuffer(loop, init, mapped);
      if (failed(converted))
        return WalkResult::interrupt();
      bridgeBuffer(arg, (*converted).getType(), mapped, bridges);
      bridgeBuffer(result, (*converted).getType(), mapped, bridges);
    }
  }

  auto yield = dyn_cast<scf::YieldOp>(op);
  if (!yield || !isa<scf::IfOp, scf::ForOp>(yield->getParentOp()))
    return WalkResult::advance();
  for (auto [value, result] : llvm::zip_equal(
           yield.getOperands(), yield->getParentOp()->getResults())) {
    if (!isa<tile::BufType>(result.getType()))
      continue;
    auto converted = lookupBuffer(yield, value, mapped);
    if (failed(converted))
      return WalkResult::interrupt();
    // The first if arm establishes the result type. The other arm and loop
    // backedges must agree, including the layout and backing allocation shape.
    Type type = (*converted).getType();
    Value previous = mapped.lookup(result);
    if (!previous) {
      bridgeBuffer(result, type, mapped, bridges);
    } else if (previous.getType() != type) {
      yield.emitOpError("incompatible shared buffer descriptors: ")
          << type << " vs " << previous.getType();
      return WalkResult::interrupt();
    }
  }
  return WalkResult::advance();
}

static LogicalResult
convertViewsAndControlFlow(ModuleOp module,
                           llvm::DenseMap<Value, Value> &mapped,
                           SmallVectorImpl<UnrealizedConversionCastOp> &bridges,
                           SmallVectorImpl<Operation *> &eraseOps) {
  // Visit loop arguments before their users, and branch-local views before
  // their yields. Only the descriptor type crosses a region boundary here.
  auto convert = [&](Operation *operation) {
    auto op = dyn_cast<tile::SubViewOp>(operation);
    if (!op)
      return convertSCFBuffers(operation, mapped, bridges);
    auto source = lookupBuffer(op, op.getSource(), mapped);
    if (failed(source))
      return WalkResult::interrupt();
    auto sourceType = cast<ttg::MemDescType>((*source).getType());
    auto resultType = getSubviewMemDescType(op, sourceType);
    if (failed(resultType))
      return WalkResult::interrupt();

    OpBuilder builder(op);
    if (op.getOffsets().size() != sourceType.getRank() ||
        op.getSizes().size() != resultType->getRank() ||
        op.getStrides().size() != resultType->getRank()) {
      op.emitError("GPU tile.subview requires source-rank offsets and "
                   "result-rank sizes and strides");
      return WalkResult::interrupt();
    }
    for (auto [size, dim] : llvm::zip(op.getSizes(), resultType->getShape())) {
      if (cast<IntegerAttr>(size).getInt() != dim) {
        op.emitError("tile.subview sizes must match its result shape");
        return WalkResult::interrupt();
      }
    }
    if (llvm::any_of(op.getStrides(), [](Attribute stride) {
          return cast<IntegerAttr>(stride).getInt() != 1;
        })) {
      op.emitError("GPU tile.subview requires unit strides");
      return WalkResult::interrupt();
    }
    Value converted;
    if (sourceType.getRank() == resultType->getRank() + 1) {
      if (sourceType.getShape().drop_front() != resultType->getShape()) {
        op.emitError("rank-reducing tile.subview must preserve trailing shape");
        return WalkResult::interrupt();
      }
      for (Value offset : op.getOffsets().drop_front()) {
        auto constant = getConstantOffset(offset);
        if (failed(constant) || *constant != 0) {
          op.emitError(
              "rank-reducing tile.subview requires zero trailing offsets");
          return WalkResult::interrupt();
        }
      }
      auto leading = getConstantOffset(op.getOffsets().front());
      if (succeeded(leading) &&
          (*leading < 0 || *leading >= sourceType.getShape().front())) {
        op.emitError("tile.subview offset is outside the source buffer");
        return WalkResult::interrupt();
      }
      auto index = castToI32(builder, op.getLoc(), op.getOffsets().front());
      if (failed(index))
        return WalkResult::interrupt();
      converted = builder.create<ttg::MemDescIndexOp>(op.getLoc(), *resultType,
                                                      *source, *index);
    } else if (sourceType.getRank() == resultType->getRank()) {
      SmallVector<int32_t> offsets;
      offsets.reserve(op.getOffsets().size());
      for (auto [axis, offset] : llvm::enumerate(op.getOffsets())) {
        auto constant = getConstantOffset(offset);
        if (failed(constant)) {
          op.emitError(
              "same-rank tile.subview currently requires static offsets");
          return WalkResult::interrupt();
        }
        if (*constant < 0 || *constant > std::numeric_limits<int32_t>::max() ||
            *constant >
                sourceType.getShape()[axis] - resultType->getShape()[axis]) {
          op.emitError("tile.subview offset is outside the source buffer");
          return WalkResult::interrupt();
        }
        offsets.push_back(static_cast<int32_t>(*constant));
      }
      converted = builder.create<ttg::MemDescSubsliceOp>(
          op.getLoc(), *resultType, *source,
          builder.getDenseI32ArrayAttr(offsets));
    } else {
      op.emitError("unsupported tile.subview rank change");
      return WalkResult::interrupt();
    }

    mapped[op.getResult()] = converted;
    eraseOps.push_back(op);
    return WalkResult::advance();
  };
  return failure(module.walk<WalkOrder::PreOrder>(convert).wasInterrupted());
}

static LogicalResult
convertTileUsers(ModuleOp module, llvm::DenseMap<Value, Value> &mapped,
                 SmallVectorImpl<Operation *> &eraseOps, bool enableAsyncCopy,
                 SmallVectorImpl<ttg::AsyncCopyGlobalToLocalOp> &copies) {
  bool failedConversion = false;
  OpBuilder builder(module.getContext());

  module.walk([&](Operation *operation) {
    if (failedConversion)
      return;

    if (auto op = dyn_cast<tile::ToTensorOp>(operation)) {
      auto source = lookupBuffer(op, op.getSrc(), mapped);
      if (failed(source)) {
        failedConversion = true;
        return;
      }
      if (auto view = dyn_cast<ttg::MemDescType>(op.getResult().getType())) {
        if (view != (*source).getType()) {
          op.emitError(
              "storage view must preserve the shared buffer descriptor");
          failedConversion = true;
          return;
        }
        op.getResult().replaceAllUsesWith(*source);
        eraseOps.push_back(op);
        return;
      }
      if (failed(
              checkTensorType(op, op.getResult().getType(),
                              cast<ttg::MemDescType>((*source).getType())))) {
        failedConversion = true;
        return;
      }
      builder.setInsertionPoint(op);
      Value replacement = builder.create<ttg::LocalLoadOp>(
          op.getLoc(), op.getResult().getType(), *source);
      op.getResult().replaceAllUsesWith(replacement);
      eraseOps.push_back(op);
      return;
    }

    if (auto op = dyn_cast<tile::StoreTensorOp>(operation)) {
      auto destination = lookupBuffer(op, op.getDst(), mapped);
      if (failed(destination)) {
        failedConversion = true;
        return;
      }
      if (failed(checkTensorType(
              op, op.getSrc().getType(),
              cast<ttg::MemDescType>((*destination).getType())))) {
        failedConversion = true;
        return;
      }
      builder.setInsertionPoint(op);
      builder.create<ttg::LocalStoreOp>(op.getLoc(), op.getSrc(), *destination);
      eraseOps.push_back(op);
      return;
    }

    if (auto op = dyn_cast<tile::CopyOp>(operation)) {
      Value src = op.getSrc();
      Value dst = op.getDst();
      if (isa<tile::BufType>(src.getType())) {
        auto converted = lookupBuffer(op, src, mapped);
        if (failed(converted)) {
          failedConversion = true;
          return;
        }
        src = *converted;
      }
      if (isa<tile::BufType>(dst.getType())) {
        auto converted = lookupBuffer(op, dst, mapped);
        if (failed(converted)) {
          failedConversion = true;
          return;
        }
        dst = *converted;
      }

      builder.setInsertionPoint(op);
      if (isa<ttg::MemDescType>(dst.getType())) {
        if (failed(checkCopy(op, src, cast<ttg::MemDescType>(dst.getType())))) {
          failedConversion = true;
          return;
        }
        Value mask = op.getMask();
        Value other = op.getOther();
        // cp.async can only fill masked lanes with zero bits. Leave explicit
        // fill values to the predicated load (including negative zero).
        bool useAsync = enableAsyncCopy && !other;
        if (mask && !other) {
          auto valueType = getPointeeValueType(src.getType());
          other = builder.create<arith::ConstantOp>(
              op.getLoc(), valueType,
              cast<TypedAttr>(builder.getZeroAttr(valueType)));
        }
        if (useAsync) {
          auto copy = builder.create<ttg::AsyncCopyGlobalToLocalOp>(
              op.getLoc(), src, dst, mask, other, triton::CacheModifier::NONE,
              triton::EvictionPolicy::NORMAL, false);
          auto commit = builder.create<ttg::AsyncCommitGroupOp>(
              op.getLoc(), ValueRange{copy.getToken()});
          copies.push_back(copy);
          // tile.copy is synchronous to its users. Keep the completion token
          // explicit so later GPU passes can reason about shared-memory reads.
          builder.create<ttg::AsyncWaitOp>(op.getLoc(), commit.getResult(), 0);
        } else {
          Value value = builder.create<triton::LoadOp>(
              op.getLoc(), src, mask, other, triton::CacheModifier::NONE,
              triton::EvictionPolicy::NORMAL, false);
          builder.create<ttg::LocalStoreOp>(op.getLoc(), value, dst);
        }
      } else if (isa<ttg::MemDescType>(src.getType()) &&
                 isPointerLike(dst.getType())) {
        if (failed(checkCopy(op, dst, cast<ttg::MemDescType>(src.getType())))) {
          failedConversion = true;
          return;
        }
        Type valueType = getPointeeValueType(dst.getType());
        if (!valueType) {
          op.emitError("cannot determine tile.copy destination value type");
          failedConversion = true;
          return;
        }
        Value value =
            builder.create<ttg::LocalLoadOp>(op.getLoc(), valueType, src);
        builder.create<triton::StoreOp>(op.getLoc(), dst, value, op.getMask(),
                                        triton::CacheModifier::NONE,
                                        triton::EvictionPolicy::NORMAL);
      } else {
        op.emitError("unsupported operands for GPU tile.copy conversion");
        failedConversion = true;
        return;
      }
      eraseOps.push_back(op);
      return;
    }

    if (isa<tile::SetFlagOp, tile::WaitFlagOp, tile::PipeBarrierOp>(
            operation)) {
      operation->emitError("GPU CommonIR conversion does not support tile "
                           "engine/event synchronization; use the existing "
                           "GPU synchronization path");
      failedConversion = true;
    }
  });

  return failure(failedConversion);
}

static Value getSharedAllocation(Value value) {
  while (value) {
    if (value.getDefiningOp<ttg::LocalAllocOp>())
      return value;
    if (auto index = value.getDefiningOp<ttg::MemDescIndexOp>())
      value = index.getSrc();
    else if (auto slice = value.getDefiningOp<ttg::MemDescSubsliceOp>())
      value = slice.getSrc();
    else
      return {};
  }
  return {};
}

static void combineCopyWaits(ArrayRef<ttg::AsyncCopyGlobalToLocalOp> copies) {
  llvm::SmallPtrSet<Operation *, 16> generated;
  for (auto copy : copies)
    generated.insert(copy);
  for (auto copy : copies) {
    auto commit =
        dyn_cast_or_null<ttg::AsyncCommitGroupOp>(copy->getNextNode());
    if (!commit || commit.getInputTokens().size() != 1)
      continue;
    auto wait = dyn_cast_or_null<ttg::AsyncWaitOp>(commit->getNextNode());
    Value allocation = getSharedAllocation(copy.getResult());
    if (!wait || !wait.getResult().use_empty() || !allocation)
      continue;
    SmallVector<Value> allocations{allocation};
    while (true) {
      Operation *next = wait->getNextNode();
      // Only cross pure, region-free address/value computations. A read,
      // write, barrier or control-flow boundary must observe the earlier copy.
      while (next && !next->getNumRegions() && isMemoryEffectFree(next))
        next = next->getNextNode();
      if (!next || !generated.contains(next))
        break;
      auto nextCopy = cast<ttg::AsyncCopyGlobalToLocalOp>(next);
      Value nextAllocation = getSharedAllocation(nextCopy.getResult());
      if (!nextAllocation || llvm::is_contained(allocations, nextAllocation))
        break;
      auto nextCommit =
          dyn_cast_or_null<ttg::AsyncCommitGroupOp>(next->getNextNode());
      auto nextWait =
          nextCommit
              ? dyn_cast_or_null<ttg::AsyncWaitOp>(nextCommit->getNextNode())
              : ttg::AsyncWaitOp();
      if (!nextWait || !nextWait.getResult().use_empty())
        break;
      SmallVector<Value> tokens(commit.getInputTokens());
      llvm::append_range(tokens, nextCommit.getInputTokens());
      nextCommit.getInputTokensMutable().assign(tokens);
      wait.erase();
      commit.erase();
      commit = nextCommit;
      wait = nextWait;
      allocations.push_back(nextAllocation);
    }
  }
}

class CommonIRToTTGIRPass
    : public impl::CommonIRToTTGIRBase<CommonIRToTTGIRPass> {
public:
  using CommonIRToTTGIRBase::CommonIRToTTGIRBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    llvm::DenseMap<Value, Value> mapped;
    SmallVector<Operation *> eraseOps;
    SmallVector<ttg::AsyncCopyGlobalToLocalOp> copies;
    SmallVector<UnrealizedConversionCastOp> bridges;

    if (failed(convertAllocations(module, mapped, eraseOps)) ||
        failed(recordNativeBufferBridges(module, mapped, eraseOps)) ||
        failed(convertWarpSpecializeCaptures(module, mapped, bridges)) ||
        failed(convertFunctionArguments(module, mapped, bridges)) ||
        failed(convertViewsAndControlFlow(module, mapped, bridges, eraseOps)) ||
        failed(convertBufferBridges(module, mapped, eraseOps)) ||
        failed(convertTileUsers(module, mapped, eraseOps, enableAsyncCopy,
                                copies))) {
      signalPassFailure();
      return;
    }

    rewriteConvertedOperands(module, mapped);

    for (Operation *op : llvm::reverse(eraseOps)) {
      if (llvm::any_of(op->getResults(),
                       [](Value result) { return !result.use_empty(); })) {
        op->emitError("still has users after GPU TileIR conversion");
        signalPassFailure();
        return;
      }
      op->erase();
    }

    finalizeConvertedValues(module, bridges);
    combineCopyWaits(copies);

    bool hasRemainingGpuTileOps = false;
    module.walk([&](Operation *op) {
      if (op->getName().getDialectNamespace() == "tile") {
        op->emitError("was not eliminated by GPU TileIR conversion");
        hasRemainingGpuTileOps = true;
        return;
      }
      if (auto cast = dyn_cast<UnrealizedConversionCastOp>(op);
          cast && cast.getInputs().size() == 1 &&
          isa<tile::BufType>(cast.getInputs().front().getType())) {
        cast.emitError("CommonIR buffer bridge was not eliminated");
        hasRemainingGpuTileOps = true;
      }
    });
    if (hasRemainingGpuTileOps)
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::triton
