// MIT License
//
// Copyright (c) 2025 The FlagOS Contributors

#include "tle/include/CommonIRToTTGIR/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/InliningUtils.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#ifdef USE_MACA
#include "triton/Dialect/TritonGPU/IR/AsyncGroup.h"
#endif

#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <limits>

namespace mlir::triton {

#define GEN_PASS_DEF_TLECOMMONIRTOTTGIR
#include "tle/include/CommonIRToTTGIR/Passes.h.inc"

namespace {

namespace tile = mlir::triton::tile;
namespace ttg = mlir::triton::gpu;

struct TileAllocInlinerInterface final : public DialectInlinerInterface {
  using DialectInlinerInterface::DialectInlinerInterface;

  bool isLegalToInline(Operation *op, Region *, bool, IRMapping &) const final {
    return isa<tile::AllocOp>(op);
  }
};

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
  // A subslice and a slot of a subslice use the backing allocation's
  // strides. A slot of an unsliced buffer uses its compact shape.
  if (sourceType.getRank() == resultType->getRank() ||
      sourceType.getAllocShape() != sourceType.getShape()) {
    return ttg::MemDescType::get(
        resultType->getShape(), resultType->getElementType(),
        resultType->getEncoding(), resultType->getMemorySpace(),
        resultType->getMutableMemory(), sourceType.getAllocShape());
  }
  return *resultType;
}

static FailureOr<ttg::MemDescType>
getReshapeMemDescType(tile::ReshapeOp op, ttg::MemDescType sourceType) {
  auto result = cast<tile::BufType>(op.getResult().getType());
  if (result.getMemorySpace() != tile::MemorySpace::Shared ||
      !isa<ttg::SharedEncodingTrait>(sourceType.getEncoding())) {
    op.emitError("GPU tile.reshape requires a shared-memory buffer");
    return failure();
  }
  auto shape = sourceType.getShape();
  if (sourceType.getAllocShape().take_back(shape.size()) != shape) {
    op.emitError("GPU tile.reshape does not support reshaping a subslice");
    return failure();
  }
  // LinearLayout::reshapeOuts requires power-of-two dimensions and computes
  // their product in int32_t. A memdesc can have a non-power-of-two stage
  // count.
  auto canReshape = [](ArrayRef<int64_t> dims) {
    int64_t count = 1;
    for (int64_t dim : dims) {
      if (dim <= 0 || !llvm::isPowerOf2_64(dim) ||
          count > std::numeric_limits<int32_t>::max() / dim)
        return false;
      count *= dim;
    }
    return !dims.empty();
  };
  if (!canReshape(shape) || !canReshape(result.getShape())) {
    op.emitError("GPU tile.reshape requires power-of-two dimensions and a "
                 "32-bit element count");
    return failure();
  }

  ttg::MemDescType inferred;
  if (failed(ttg::MemDescReshapeOp::inferReturnTypes(
          op.getContext(), op.getLoc(), sourceType, result.getShape(),
          inferred)))
    return failure();
  if (Attribute layout = op->getAttr("tle.gpu_layout")) {
    if (!isa<ttg::SharedEncodingTrait>(layout)) {
      op.emitError("GPU tile.reshape requires a shared-memory layout");
      return failure();
    }
    if (layout != inferred.getEncoding()) {
      op.emitError("tile.reshape layout does not match the inferred "
                   "shared-memory layout");
      return failure();
    }
  }
  return inferred;
}

// [CommonIR] The TritonGPU dialect exposes a warp_specialize op's explicit
// captures directly on the op in most backends (upstream/metax/enflame/hcu),
// but on the nested partitions op in others (mthreads). Pick whichever
// accessor compiles so this generic pass stays backend-agnostic.
namespace {
template <typename Op>
auto getWarpSpecializeExplicitCaptures(Op op, int)
    -> decltype(op.getExplicitCaptures()) {
  return op.getExplicitCaptures();
}
template <typename Op>
auto getWarpSpecializeExplicitCaptures(Op op, long)
    -> decltype(op.getPartitionOp().getExplicitCaptures()) {
  return op.getPartitionOp().getExplicitCaptures();
}
} // namespace

static FailureOr<ttg::MemDescType>
inferCallOperandMemDescType(Value operand,
                            const llvm::DenseMap<Value, Value> &mapped) {
  if (auto it = mapped.find(operand); it != mapped.end())
    return dyn_cast<ttg::MemDescType>(it->second.getType());
  if (auto type = dyn_cast<ttg::MemDescType>(operand.getType()))
    return type;

  // Calls can pass views or partition arguments before the pre-order walk.
  if (auto arg = dyn_cast<BlockArgument>(operand)) {
    auto *parent = arg.getOwner()->getParentOp();
    if (isa<ttg::WarpSpecializePartitionsOp>(parent)) {
      auto warp = cast<ttg::WarpSpecializeOp>(parent->getParentOp());
      auto captures = getWarpSpecializeExplicitCaptures(warp, 0);
      return inferCallOperandMemDescType(captures[arg.getArgNumber()], mapped);
    }
  }
  if (auto reshape = operand.getDefiningOp<tile::ReshapeOp>()) {
    auto sourceType = inferCallOperandMemDescType(reshape.getSource(), mapped);
    if (failed(sourceType) || !*sourceType)
      return sourceType;
    return getReshapeMemDescType(reshape, *sourceType);
  }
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

static LogicalResult convertFunctionArguments(
    ModuleOp module, llvm::DenseMap<Value, Value> &mapped,
    llvm::DenseMap<Value, Type> &convertedArgumentTypes,
    SmallVectorImpl<UnrealizedConversionCastOp> &argumentCasts) {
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
      OpBuilder builder(func.getContext());
      builder.setInsertionPointToStart(&entry);
      auto cast = builder.create<UnrealizedConversionCastOp>(
          argument.getLoc(), TypeRange{*type}, ValueRange{argument});
      mapped[argument] = cast.getResult(0);
      convertedArgumentTypes[argument] = *type;
      argumentCasts.push_back(cast);
    }
  }
  return success();
}

static WalkResult convertWarpSpecializeCaptures(
    ttg::WarpSpecializeOp op, llvm::DenseMap<Value, Value> &mapped,
    llvm::DenseMap<Value, Type> &convertedValueTypes,
    SmallVectorImpl<UnrealizedConversionCastOp> &temporaryCasts) {
  auto captures = getWarpSpecializeExplicitCaptures(op, 0);
  for (Region *region : op.getPartitionRegions()) {
    for (auto [index, capture] : llvm::enumerate(captures)) {
      BlockArgument argument = region->getArgument(index);
      if (!isa<tile::BufType>(argument.getType()))
        continue;
      auto converted = lookupBuffer(op, capture, mapped);
      if (failed(converted))
        return WalkResult::interrupt();
      OpBuilder builder(op.getContext());
      builder.setInsertionPointToStart(&region->front());
      Type type = (*converted).getType();
      auto cast = builder.create<UnrealizedConversionCastOp>(
          argument.getLoc(), TypeRange{type}, ValueRange{argument});
      mapped[argument] = cast.getResult(0);
      convertedValueTypes[argument] = type;
      temporaryCasts.push_back(cast);
    }
  }
  return WalkResult::advance();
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
                   llvm::SmallPtrSetImpl<Operation *> &foldedInitializers,
                   SmallVectorImpl<Operation *> &eraseOps) {
  WalkResult result = module.walk([&](tile::AllocOp op) {
    auto memDescType =
        getMemDescType(op, cast<tile::BufType>(op.getResult().getType()));
    if (failed(memDescType))
      return WalkResult::interrupt();
    OpBuilder builder(op);
    Value initialValue;
    if (auto store = dyn_cast_or_null<tile::StoreTensorOp>(op->getNextNode());
        op->hasAttr("musa_tle.initialized_alloc") && store &&
        store.getDst() == op.getResult()) {
      initialValue = store.getSrc();
      if (failed(checkTensorType(store, initialValue.getType(), *memDescType)))
        return WalkResult::interrupt();
      foldedInitializers.insert(store);
    }
    // Preserve the producer link that the MUSA SQMMA layout analysis uses.
    auto alloc =
        initialValue
            ? builder.create<ttg::LocalAllocOp>(op.getLoc(), *memDescType,
                                                initialValue)
            : builder.create<ttg::LocalAllocOp>(op.getLoc(), *memDescType);
    constexpr char autoSharedLayoutAttr[] = "musa_tle.auto_shared_layout";
    if (Attribute layout = op->getAttr(autoSharedLayoutAttr))
      alloc->setAttr(autoSharedLayoutAttr, layout);
    // Carry the cluster placement attributes onto the native allocation.
    constexpr char meshShareAttr[] = "ttg.local_alloc.mesh_share";
    if (Attribute meshShare = op->getAttr(meshShareAttr))
      alloc->setAttr(meshShareAttr, meshShare);
    constexpr char meshAxisAttr[] = "ttg.local_alloc.mesh_axis";
    if (Attribute meshAxis = op->getAttr(meshAxisAttr))
      alloc->setAttr(meshAxisAttr, meshAxis);
    if (auto alignment = op->getAttrOfType<IntegerAttr>("alignment")) {
      // Explicit alignment overrides the layout in getAlignmentOrDefault(), so
      // preserve the layout's minimum requirement when forwarding the request.
      auto layout = cast<ttg::SharedEncodingTrait>(memDescType->getEncoding());
      int32_t effectiveAlignment = std::max(
          static_cast<int32_t>(alignment.getInt()), layout.getAlignment());
      alloc.setAlignmentAttr(builder.getI32IntegerAttr(effectiveAlignment));
    }
#ifdef USE_MACA
    // Keep explicit layouts fixed during shared layout optimization.
    if (!op->hasAttr("metax.auto_shared_layout"))
      alloc->setAttr("tle.gpu_layout", memDescType->getEncoding());
#endif
    mapped[op.getResult()] = alloc;
    eraseOps.push_back(op);
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

static void recordNativeBufferBridges(ModuleOp module,
                                      llvm::DenseMap<Value, Value> &mapped,
                                      SmallVectorImpl<Operation *> &eraseOps) {
  module.walk([&](UnrealizedConversionCastOp op) {
    if (op.getInputs().size() == 1 && op->getNumResults() == 1 &&
        isa<ttg::MemDescType>(op.getInputs().front().getType()) &&
        isa<tile::BufType>(op.getResult(0).getType())) {
      mapped[op.getResult(0)] = op.getInputs().front();
      eraseOps.push_back(op);
    }
  });
}

static void
rewriteConvertedOperands(ModuleOp module,
                         const llvm::DenseMap<Value, Value> &mapped) {
  module.walk([&](Operation *op) {
    if (isa<tile::AllocOp, tile::SubViewOp, tile::ReshapeOp, tile::CopyOp,
            tile::ToTensorOp, tile::StoreTensorOp, UnrealizedConversionCastOp>(
            op))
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
                     ArrayRef<UnrealizedConversionCastOp> argumentCasts,
                     SmallVectorImpl<Operation *> &eraseOps) {
  WalkResult result = module.walk([&](UnrealizedConversionCastOp op) {
    if (llvm::is_contained(argumentCasts, op) || op.getInputs().size() != 1 ||
        op->getNumResults() != 1 ||
        !isa<tile::BufType>(op.getInputs().front().getType()) ||
        !isa<ttg::MemDescType>(op.getResult(0).getType()))
      return WalkResult::advance();

    auto source = lookupBuffer(op, op.getInputs().front(), mapped);
    if (failed(source))
      return WalkResult::interrupt();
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
                        const llvm::DenseMap<Value, Type> &convertedValueTypes,
                        ArrayRef<UnrealizedConversionCastOp> temporaryCasts) {
  for (auto [value, type] : convertedValueTypes)
    value.setType(type);

  for (UnrealizedConversionCastOp cast : temporaryCasts) {
    cast.getResult(0).replaceAllUsesWith(cast.getInputs().front());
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

static WalkResult convertLoopBuffers(
    scf::ForOp loop, llvm::DenseMap<Value, Value> &mapped,
    llvm::DenseMap<Value, Type> &convertedValueTypes,
    SmallVectorImpl<UnrealizedConversionCastOp> &temporaryCasts) {
  OpBuilder builder(loop);
  // Keep the original SCF types until all TileIR users have been rewritten.
  auto bridgeValue = [&](Value value, Type type) {
    auto cast = builder.create<UnrealizedConversionCastOp>(
        value.getLoc(), TypeRange{type}, ValueRange{value});
    mapped[value] = cast.getResult(0);
    convertedValueTypes[value] = type;
    temporaryCasts.push_back(cast);
  };
  for (auto [init, argument, result] : llvm::zip(
           loop.getInitArgs(), loop.getRegionIterArgs(), loop.getResults())) {
    if (!isa<tile::BufType>(init.getType()))
      continue;
    auto converted = lookupBuffer(loop, init, mapped);
    if (failed(converted))
      return WalkResult::interrupt();
    Type type = (*converted).getType();
    builder.setInsertionPointToStart(loop.getBody());
    bridgeValue(argument, type);
    builder.setInsertionPointAfter(loop);
    bridgeValue(result, type);
  }
  return WalkResult::advance();
}

static LogicalResult convertBufferViewsAndRegions(
    ModuleOp module, llvm::DenseMap<Value, Value> &mapped,
    llvm::DenseMap<Value, Type> &convertedValueTypes,
    SmallVectorImpl<UnrealizedConversionCastOp> &temporaryCasts,
    SmallVectorImpl<Operation *> &eraseOps) {
  // Map outer buffer views before converting loop and warp region arguments.
  WalkResult result =
      module.walk<WalkOrder::PreOrder>([&](Operation *operation) {
        if (auto loop = dyn_cast<scf::ForOp>(operation))
          return convertLoopBuffers(loop, mapped, convertedValueTypes,
                                    temporaryCasts);
        if (auto warp = dyn_cast<ttg::WarpSpecializeOp>(operation))
          return convertWarpSpecializeCaptures(
              warp, mapped, convertedValueTypes, temporaryCasts);
        if (auto reshape = dyn_cast<tile::ReshapeOp>(operation)) {
          auto source = lookupBuffer(reshape, reshape.getSource(), mapped);
          if (failed(source))
            return WalkResult::interrupt();
          auto type = getReshapeMemDescType(
              reshape, cast<ttg::MemDescType>((*source).getType()));
          if (failed(type))
            return WalkResult::interrupt();
          OpBuilder builder(reshape);
          mapped[reshape.getResult()] = builder.create<ttg::MemDescReshapeOp>(
              reshape.getLoc(), *type, *source);
          eraseOps.push_back(reshape);
          return WalkResult::advance();
        }
        auto op = dyn_cast<tile::SubViewOp>(operation);
        if (!op)
          return WalkResult::advance();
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
        for (auto [size, dim] :
             llvm::zip(op.getSizes(), resultType->getShape())) {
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
            op.emitError(
                "rank-reducing tile.subview must preserve trailing shape");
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
          converted = builder.create<ttg::MemDescIndexOp>(
              op.getLoc(), *resultType, *source, *index);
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
            if (*constant < 0 ||
                *constant > std::numeric_limits<int32_t>::max() ||
                *constant > sourceType.getShape()[axis] -
                                resultType->getShape()[axis]) {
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
      });
  return failure(result.wasInterrupted());
}

static LogicalResult
convertTileUsers(ModuleOp module, llvm::DenseMap<Value, Value> &mapped,
                 const llvm::SmallPtrSetImpl<Operation *> &foldedInitializers,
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
      if (foldedInitializers.contains(op)) {
        eraseOps.push_back(op);
        return;
      }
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
#ifdef USE_MACA
      if (op->hasAttr("tle.async") &&
          isa<tile::BufType>(op.getDst().getType())) {
        if (op.getOther()) {
          op.emitError("MetaX async copy supports implicit zero fill only");
          failedConversion = true;
          return;
        }
        auto dst = lookupBuffer(op, op.getDst(), mapped);
        if (failed(dst) ||
            failed(checkCopy(op, op.getSrc(),
                             cast<ttg::MemDescType>((*dst).getType())))) {
          failedConversion = true;
          return;
        }
        builder.setInsertionPoint(op);
        auto loc = op.getLoc();
        auto type =
            cast<RankedTensorType>(getPointeeValueType(op.getSrc().getType()));
        auto mask = op.getMask();
        if (!mask) {
          auto maskType = type.clone(builder.getI1Type());
          mask = builder.create<arith::ConstantOp>(
              loc, DenseElementsAttr::get(maskType, builder.getBoolAttr(true)));
        }
        auto zero =
            builder.create<arith::ConstantOp>(loc, builder.getZeroAttr(type));
        auto copy = builder.create<ttg::AsyncCopyGlobalToLocalOp>(
            loc, op.getSrc(), *dst, mask, zero, triton::CacheModifier::NONE,
            triton::EvictionPolicy::NORMAL, /*isVolatile=*/false,
            /*intrinsic=*/true);
        copy->setAttr(metax::kExplicitAsyncGroup, builder.getUnitAttr());
        eraseOps.push_back(op);
        return;
      }
#endif
#ifndef FLAGTREE_COMMON_IR_MASKED_COPY
      if (op->getNumOperands() != 2) {
        op.emitError("masked tile.copy is not supported by this lowering");
        failedConversion = true;
        return;
      }
#endif
      Value src = op.getSrc();
      Value dst = op.getDst();
      Value mask = op.getMask();
      Value other = op.getOther();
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
        if (!mask && (enableAsyncCopy || op->hasAttr("tle.async"))) {
          auto copy = builder.create<ttg::AsyncCopyGlobalToLocalOp>(
              op.getLoc(), src, dst, Value(), Value(),
              triton::CacheModifier::NONE, triton::EvictionPolicy::NORMAL,
              false);
          auto commit = builder.create<ttg::AsyncCommitGroupOp>(
              op.getLoc(), ValueRange{copy.getToken()});
          copies.push_back(copy);
          // tile.copy is synchronous to its users. Keep the completion token
          // explicit so later GPU passes can reason about shared-memory reads.
          builder.create<ttg::AsyncWaitOp>(op.getLoc(), commit.getResult(), 0);
        } else {
          if (mask && !other) {
            Type valueType = getPointeeValueType(src.getType());
            other = builder.create<arith::ConstantOp>(
                op.getLoc(), valueType,
                cast<TypedAttr>(builder.getZeroAttr(valueType)));
          }
          Value value = builder.create<triton::LoadOp>(
              op.getLoc(), src, mask, other, triton::CacheModifier::NONE,
              triton::EvictionPolicy::NORMAL, false);
          [[maybe_unused]] auto store =
              builder.create<ttg::LocalStoreOp>(op.getLoc(), value, dst);
#ifdef FLAGTREE_COMMON_IR_MTHREADS
          // MUSA async copies fill masked lanes with zero bits.
          if (!op.getOther() || matchPattern(other, m_Zero()) ||
              matchPattern(other, m_PosZeroFloat()))
            store->setAttr("musa_tle.commonir_copy", builder.getUnitAttr());
#endif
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
        builder.create<triton::StoreOp>(op.getLoc(), dst, value, mask,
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
    else if (auto reshape = value.getDefiningOp<ttg::MemDescReshapeOp>())
      value = reshape.getSrc();
    else if (auto trans = value.getDefiningOp<ttg::MemDescTransOp>())
      value = trans.getSrc();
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
    : public impl::TleCommonIRToTTGIRBase<CommonIRToTTGIRPass> {
public:
  using TleCommonIRToTTGIRBase::TleCommonIRToTTGIRBase;

  void getDependentDialects(DialectRegistry &registry) const override {
    TleCommonIRToTTGIRBase::getDependentDialects(registry);
    // Let the preceding inliner expose allocations returned by Triton helpers.
    registry.addExtension(+[](MLIRContext *, tile::CommonIRDialect *dialect) {
      if (!dialect->getRegisteredInterface<DialectInlinerInterface>())
        dialect->addInterfaces<TileAllocInlinerInterface>();
    });
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    llvm::DenseMap<Value, Value> mapped;
    llvm::DenseMap<Value, Type> convertedValueTypes;
    SmallVector<Operation *> eraseOps;
    SmallVector<ttg::AsyncCopyGlobalToLocalOp> copies;
    SmallVector<UnrealizedConversionCastOp> temporaryCasts;
    llvm::SmallPtrSet<Operation *, 8> foldedInitializers;

    recordNativeBufferBridges(module, mapped, eraseOps);

    if (failed(
            convertAllocations(module, mapped, foldedInitializers, eraseOps)) ||
        failed(convertFunctionArguments(module, mapped, convertedValueTypes,
                                        temporaryCasts)) ||
        failed(convertBufferViewsAndRegions(module, mapped, convertedValueTypes,
                                            temporaryCasts, eraseOps)) ||
        failed(
            convertBufferBridges(module, mapped, temporaryCasts, eraseOps)) ||
        failed(convertTileUsers(module, mapped, foldedInitializers, eraseOps,
                                enableAsyncCopy, copies))) {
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

    finalizeConvertedValues(module, convertedValueTypes, temporaryCasts);
    combineCopyWaits(copies);

    bool hasRemainingGpuTileOps = false;
    module.walk([&](Operation *op) {
      if (op->getName().getDialectNamespace() == "tile") {
#ifdef USE_MACA
        // The TTIR-to-TTGIR pass consumes this hint when it assigns encodings.
        if (isa<tile::SetLayoutOp>(op))
          return;
#endif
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
