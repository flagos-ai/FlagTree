#include "triton/Dialect/TritonGPU/Transforms/TritonGPUConversion.h"

#include <algorithm>
#include <numeric>
#ifdef __TLE__
#include <optional>
#endif

#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Support/LLVM.h"
#ifdef __TLE__
#include "Dialect/MUSATLE/IR/Dialect.h"
#include "MUSATLE/Transforms/TransformAttrs.h"
#endif
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"

using namespace mlir;
using namespace mlir::triton::gpu;

#ifdef __TLE__
static bool hasExplicitValueEncoding(Value value) {
  if (getTleExplicitValueEncoding(value))
    return true;
  auto result = dyn_cast<OpResult>(value);
  if (!result)
    return false;
  auto convert =
      dyn_cast_or_null<triton::gpu::ConvertLayoutOp>(result.getOwner());
  return convert && !convert->hasAttr(
                        triton::musa_tle::kMUSATLEPartitionMaterializationAttr);
}
#endif

//
// TypeConverter
//
TritonGPUTypeConverter::TritonGPUTypeConverter(MLIRContext *context,
                                               int numWarps, int threadsPerWarp,
                                               int numCTAs,
                                               bool enableSourceRemat)
    : context(context), numWarps(numWarps), threadsPerWarp(threadsPerWarp),
      numCTAs(numCTAs) {
  addConversion([](Type type) { return type; });

  // Add encoding for tensor
  addConversion([this](RankedTensorType tensorType) -> RankedTensorType {
#ifdef __TLE__
    if (tensorType.getEncoding())
      return tensorType;
    return convertRankedTensorType(tensorType, this->numWarps);
#else
    // types with encoding are already in the right format
    // TODO: check for layout encodings more specifically
    if (tensorType.getEncoding())
      return tensorType;
    ArrayRef<int64_t> shape = tensorType.getShape();
    triton::gpu::BlockedEncodingAttr encoding =
        getDefaultBlockedEncoding(this->context, shape, this->numWarps,
                                  this->threadsPerWarp, this->numCTAs);
    return tensorType.cloneWithEncoding(encoding);
#endif
  });

  // Add encoding for tensor pointer
  addConversion([this](triton::PointerType ptrType) -> triton::PointerType {
    // Check whether tensor pointer `tt.ptr<tensor<>>`
    auto pointeeTensorType =
        dyn_cast<RankedTensorType>(ptrType.getPointeeType());
    if (pointeeTensorType == nullptr)
      return ptrType;

    // Add layout into the tensor
    auto convertedTensorType = convertType(pointeeTensorType);
    return triton::PointerType::get(convertedTensorType,
                                    ptrType.getAddressSpace());
  });

#ifdef __TLE__
  // Values inside static warp-specialize partitions have a partition-local
  // warp count.  Type-only conversion cannot distinguish those values from
  // values in the default region, so give value-aware conversion precedence.
  addConversion([this](Value value) -> std::optional<Type> {
    Type type = value.getType();
    int valueNumWarps = getNumWarps(value);
    if (auto tensorType = dyn_cast<RankedTensorType>(type)) {
      if (tensorType.getEncoding() && hasExplicitValueEncoding(value))
        return tensorType;
      return convertRankedTensorType(tensorType, valueNumWarps);
    }

    if (auto ptrType = dyn_cast<triton::PointerType>(type)) {
      auto pointeeTensorType =
          dyn_cast<RankedTensorType>(ptrType.getPointeeType());
      if (pointeeTensorType) {
        if (pointeeTensorType.getEncoding() && hasExplicitValueEncoding(value))
          return ptrType;
        return triton::PointerType::get(
            convertRankedTensorType(pointeeTensorType, valueNumWarps),
            ptrType.getAddressSpace());
      }
    }

    return std::nullopt;
  });
#endif

  // If the origValue still has live user(s), use this to
  // convert origValue to newValue
  if (enableSourceRemat) {
    addSourceMaterialization([](OpBuilder &builder, RankedTensorType tensorType,
                                ValueRange inputs, Location loc) -> Value {
      return UnrealizedConversionCastOp::create(builder, loc, tensorType,
                                                inputs)
          .getResult(0);
    });
  }

#ifdef __TLE__
  // An outlined TLE helper may preserve an explicitly encoded function ABI
  // while reduction inference produces a different (slice) representation.
  // Both are already GPU tensors: materialize the representation conversion,
  // without enabling general rematerialization of unencoded source values.
  addSourceMaterialization([](OpBuilder &builder, RankedTensorType desired,
                              ValueRange inputs, Location loc) -> Value {
    if (inputs.size() != 1)
      return {};
    auto actual = dyn_cast<RankedTensorType>(inputs[0].getType());
    if (!actual || actual.getShape() != desired.getShape() ||
        actual.getElementType() != desired.getElementType() ||
        !isa_and_nonnull<DistributedEncodingTrait>(actual.getEncoding()) ||
        !isa_and_nonnull<DistributedEncodingTrait>(desired.getEncoding()))
      return {};
    auto src = toLinearLayout(actual), dst = toLinearLayout(desired);
    for (StringRef dim : {"lane", "warp", "block"}) {
      auto name = StringAttr::get(builder.getContext(), dim);
      if (src.getInDimSize(name) != dst.getInDimSize(name))
        return {}; // Never silently cross a partition's execution geometry.
    }
    auto cast =
        triton::gpu::ConvertLayoutOp::create(builder, loc, desired, inputs[0]);
    cast->setAttr(triton::musa_tle::kMUSATLEPartitionMaterializationAttr,
                  builder.getUnitAttr());
    return cast.getResult();
  });
#endif

  // This will be called when (desiredType != newOperandType)
  // where, desiredType = typeConverter->convertType(origType)
  // NOTE: only for remapped values.
  addTargetMaterialization([](OpBuilder &builder, RankedTensorType tensorType,
                              ValueRange inputs, Location loc) {
    auto cast =
        triton::gpu::ConvertLayoutOp::create(builder, loc, tensorType, inputs);
#ifdef __TLE__
    // This marker distinguishes dialect-conversion plumbing from an explicit
    // user-authored convert_layout.  Partition-aware cleanup must never erase
    // or retarget an explicit layout conversion.
    cast->setAttr(triton::musa_tle::kMUSATLEPartitionMaterializationAttr,
                  builder.getUnitAttr());
#endif
    return cast.getResult();
  });
}

#ifdef __TLE__
void TritonGPUTypeConverter::rememberBlockArgumentWarpCount(
    BlockArgument argument) const {
  originalBlockArgumentWarpCounts.try_emplace(argument, getNumWarps(argument));
}

int TritonGPUTypeConverter::getNumWarps(Value value) const {
  if (auto blockArg = dyn_cast<BlockArgument>(value)) {
    if (Block *owner = blockArg.getOwner()) {
      if (Region *region = owner->getParent())
        return lookupNumWarps(region);
    }
    // With rollback enabled, dialect conversion may remap uses of arguments
    // from a detached block. The replacement still belongs to its partition.
    auto it = originalBlockArgumentWarpCounts.find(blockArg);
    if (it != originalBlockArgumentWarpCounts.end())
      return it->second;
  }
  if (Operation *op = value.getDefiningOp()) {
    if (std::optional<int> contextualNumWarps = maybeLookupNumWarps(op))
      return *contextualNumWarps;
  }
  return numWarps;
}

RankedTensorType
TritonGPUTypeConverter::convertRankedTensorType(RankedTensorType tensorType,
                                                int contextualNumWarps) const {
  if (tensorType.getEncoding()) {
    auto blockedEncoding =
        dyn_cast<triton::gpu::BlockedEncodingAttr>(tensorType.getEncoding());
    if (!blockedEncoding)
      return tensorType;
    int encodedNumWarps = 1;
    for (unsigned warps : blockedEncoding.getWarpsPerCTA())
      encodedNumWarps *= warps;
    if (encodedNumWarps == contextualNumWarps)
      return tensorType;
  }
  ArrayRef<int64_t> shape = tensorType.getShape();
  triton::gpu::BlockedEncodingAttr encoding = getDefaultBlockedEncoding(
      context, shape, contextualNumWarps, threadsPerWarp, numCTAs);
  return tensorType.cloneWithEncoding(encoding);
}
#endif

//
// TritonGPUConversion
//
TritonGPUConversionTarget::TritonGPUConversionTarget(
    MLIRContext &context, TritonGPUTypeConverter &typeConverter)
    : ConversionTarget(context) {
  // TODO: we should also verify ops of TritonGPUDialect
  addLegalDialect<triton::gpu::TritonGPUDialect>();

  // Some ops from SCF are illegal
  addIllegalOp<scf::ExecuteRegionOp, scf::ParallelOp, scf::ReduceOp,
               scf::ReduceReturnOp>();

#ifdef __TLE__
  addDynamicallyLegalOp<triton::gpu::LocalAllocOp, triton::gpu::LocalStoreOp,
                        triton::gpu::LocalLoadOp>(
      [&](Operation *op) { return isDynamicallyLegal(op, typeConverter); });
  addDynamicallyLegalOp<mlir::triton::musa_tle::ExtractTileOp,
                        mlir::triton::musa_tle::InsertTileOp>(
      [&](Operation *op) { return isDynamicallyLegal(op, typeConverter); });
  addIllegalOp<mlir::triton::musa_tle::SetLayoutOp>();
  addDynamicallyLegalDialect<mlir::triton::musa_tle::MUSATLEDialect>(
      [&](Operation *op) { return isDynamicallyLegal(op, typeConverter); });
#endif // __TLE__

  addDynamicallyLegalDialect<arith::ArithDialect, math::MathDialect,
                             triton::TritonDialect, cf::ControlFlowDialect,
                             scf::SCFDialect, ub::UBDialect>(
      [&](Operation *op) { return isDynamicallyLegal(op, typeConverter); });

  // We have requirements for the data layouts
  addDynamicallyLegalOp<triton::DotOp>([](triton::DotOp dotOp) -> bool {
#ifdef __TLE__
    auto resultType = cast<RankedTensorType>(dotOp.getType());
    if (isa_and_nonnull<triton::gpu::MUSASqmmaEncodingAttr>(
            resultType.getEncoding()) &&
        getTleExplicitResultEncoding(dotOp.getOperation(), 0))
      return false;
#endif // __TLE__
    Attribute aEncoding =
        cast<RankedTensorType>(dotOp.getA().getType()).getEncoding();
    Attribute bEncoding =
        cast<RankedTensorType>(dotOp.getB().getType()).getEncoding();
    if (aEncoding && isa<triton::gpu::DotOperandEncodingAttr>(aEncoding) &&
        bEncoding && isa<triton::gpu::DotOperandEncodingAttr>(bEncoding))
      return true;
    return false;
  });
  addDynamicallyLegalOp<triton::FuncOp>([](triton::FuncOp funcOp) -> bool {
    for (auto arg : funcOp.getArguments()) {
      if (auto tensor = dyn_cast<RankedTensorType>(arg.getType())) {
        if (!tensor.getEncoding())
          return false;
      }
    }
    return true;
  });
}

bool TritonGPUConversionTarget::isDynamicallyLegal(
    Operation *op, const TypeConverter &typeConverter) {
#ifdef __TLE__
  // Having an encoding is not enough after explicit-layout propagation: a
  // shared producer can serve consumers requiring different operand layouts.
  if (auto expand = dyn_cast<triton::ExpandDimsOp>(op)) {
    auto sourceEncoding = dyn_cast_or_null<SliceEncodingAttr>(
        expand.getSrc().getType().getEncoding());
    if (!sourceEncoding || sourceEncoding.getDim() != expand.getAxis() ||
        sourceEncoding.getParent() != expand.getType().getEncoding())
      return false;
  }
  if (Attribute encoding = getTleExplicitMemoryEncoding(op)) {
    for (Value operand : op->getOperands()) {
      auto type = dyn_cast<RankedTensorType>(operand.getType());
      if (type && type.getEncoding() != encoding)
        return false;
    }
  }
#endif
  bool hasLegalRegions = true;
  for (auto &region : op->getRegions()) {
    hasLegalRegions = hasLegalRegions && typeConverter.isLegal(&region);
  }
  return hasLegalRegions && typeConverter.isLegal(op);
}

// This function returns the layout to use for gather/scatter indices. The
// `gather4` and `scatter4` TMA instructions require 4 consecutive indices.
// Thus, threads issuing these instructions must have all 4 index elements
// available.
static RankedTensorType getNewIndicesType(RankedTensorType type,
                                          unsigned numThreads,
                                          unsigned numWarps, unsigned numCTAs) {
  assert(type.getRank() == 1);
  auto enc = cast<DistributedEncodingTrait>(type.getEncoding());
  auto ctx = type.getContext();

  // Technically any layout where we have a pack of 4 neighbouring elements plus
  // broadcasted over the warp dimension is okay but for now we just pick a
  // layout.
  std::array<unsigned, 2> sizePerThread{1, 4};
  std::array<unsigned, 2> threadsPerWarp = {numThreads, 1};
  std::array<unsigned, 2> order = {1, 0};
  std::array<unsigned, 2> warpsPerCta = {1, numWarps};
  auto cgaLayout =
      CGAEncodingAttr::fromSplitParams(ctx, {1, numCTAs}, {1, numCTAs}, order);

  auto parentEncoding = BlockedEncodingAttr::get(
      ctx, sizePerThread, threadsPerWarp, warpsPerCta, order, cgaLayout);
  auto newEncoding = SliceEncodingAttr::get(ctx, /*dim=*/0, parentEncoding);
  if (enc == newEncoding)
    return {};

  return type.cloneWithEncoding(newEncoding);
}

// Function for converting any gather or scatter op that requires a specific
// index layout. This also handles converting result types if there are any.
static LogicalResult convertGatherScatterIndices(Operation *op,
                                                 OpOperand &indices,
                                                 ConversionPatternRewriter &b) {
  auto type = cast<RankedTensorType>(indices.get().getType());
  RankedTensorType newType = getNewIndicesType(
      type, lookupThreadsPerWarp(b), lookupNumWarps(op), lookupNumCTAs(op));
  if (!newType)
    return failure();
  Value index =
      ConvertLayoutOp::create(b, op->getLoc(), newType, indices.get());
  indices.set(index);
  return success();
}

LogicalResult impl::convertGatherScatterOp(
    Operation *op, ValueRange operands, OpOperand &xOffsetsMutable,
    const TypeConverter &typeConverter, ConversionPatternRewriter &rewriter) {
  LogicalResult result = success();
  rewriter.modifyOpInPlace(op, [&] {
    for (auto [operand, value] : llvm::zip(op->getOpOperands(), operands))
      operand.set(value);
    for (OpResult result : op->getOpResults())
#ifdef __TLE__
      result.setType(typeConverter.convertType(result));
#else
      result.setType(typeConverter.convertType(result.getType()));
#endif
    result = convertGatherScatterIndices(op, xOffsetsMutable, rewriter);
  });
  return result;
}
