// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#include "evas/Conversion/UnstructuredMemory/UnstructuredMemory.h"
#include "evas/Conversion/UnstructuredMemory/MaskedGather.h"
#include "evas/Dialect/Kernel/IR/Kernel.h"
#include "evas/Support/LocalScalarBridge.h"
#include "evas/Support/LoweringUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton-shared/Dialect/TritonStructured/IR/TritonStructuredDialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include <cstdint>
#include <functional>
#include <numeric>

namespace mlir::triton::evas {
namespace {

Value createPlaceholder1DSourceTensor(ConversionPatternRewriter &rewriter,
                                      Location loc, Value basePtr,
                                      int64_t numElements, Type elemType,
                                      bool writable,
                                      Value baseOffset = Value()) {
  if (!baseOffset)
    baseOffset =
        rewriter.create<arith::ConstantOp>(loc, rewriter.getIndexAttr(0));
  auto memrefType = MemRefType::get(
      {numElements}, elemType,
      StridedLayoutAttr::get(rewriter.getContext(), ShapedType::kDynamic, {1}));
  auto reinterpretOp = rewriter.create<memref::ReinterpretCastOp>(
      loc, memrefType, basePtr, getAsOpFoldResult(baseOffset),
      ArrayRef<OpFoldResult>{rewriter.getIndexAttr(numElements)},
      ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1)});
  auto tensorType = RankedTensorType::get({numElements}, elemType);
  return rewriter
      .create<bufferization::ToTensorOp>(loc, tensorType, reinterpretOp,
                                         /*restrict=*/true, writable)
      .getResult();
}

struct PeeledPointerBase {
  Value memrefPtr;
  Value baseOffset;
};

// Peel scalar tt.addptr chains emitted by affine gather/scatter splitting into
// a base unranked memref and a 64-bit index offset for memref.reinterpret_cast.
PeeledPointerBase peelScalarAddPtrBase(ConversionPatternRewriter &rewriter,
                                       Location loc, Value origPtr,
                                       Value convertedPtr, Type elemType) {
  Value cur = origPtr;
  SmallVector<Value> offsets;
  while (auto addptr = cur.getDefiningOp<triton::AddPtrOp>()) {
    if (isa<ShapedType>(addptr.getType()))
      break;
    offsets.push_back(addptr.getOffset());
    cur = addptr.getPtr();
  }
  if (offsets.empty())
    return {convertedPtr, Value()};

  Value rootMemref = rewriter
                         .create<UnrealizedConversionCastOp>(
                             loc, UnrankedMemRefType::get(elemType, 0), cur)
                         .getResult(0);
  Value totalOffset;
  for (Value off : llvm::reverse(offsets)) {
    Value idx;
    if (off.getType().isIndex()) {
      idx = off;
    } else if (off.getType().isInteger(1)) {
      Value neg = rewriter.create<arith::ConstantIndexOp>(loc, -1);
      Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      idx = rewriter.create<arith::SelectOp>(loc, off, neg, zero);
    } else {
      idx = rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(),
                                                off);
    }
    totalOffset =
        totalOffset
            ? rewriter.create<arith::AddIOp>(loc, totalOffset, idx).getResult()
            : idx;
  }
  return {rootMemref, totalOffset};
}

bool allStaticOffsetsZero(tts::MakeGatherScatterTensorPtrOp op) {
  if (!op.getOffsets().empty())
    return false;
  for (int64_t offset : op.getStaticOffsets()) {
    if (offset != 0)
      return false;
  }
  return true;
}

FailureOr<Value> createTensorViewForGatherScatterPtr(
    ConversionPatternRewriter &rewriter, Location loc,
    tts::MakeGatherScatterTensorPtrOp op, RankedTensorType tensorType,
    bool writable) {
  if (!tensorType.hasStaticShape())
    return failure();
  if (tensorType.getRank() > 2)
    return failure();
  if (!allStaticOffsetsZero(op))
    return failure();

  ArrayRef<int64_t> staticStrides = op.getStaticStrides();
  if (staticStrides.size() != static_cast<size_t>(tensorType.getRank()) ||
      !op.getStrides().empty())
    return failure();

  uint32_t gatherDim = op.getGatherScatterDim();
  if (gatherDim >= static_cast<uint32_t>(tensorType.getRank()))
    return failure();

  SmallVector<int64_t> inputShape(tensorType.getShape().begin(),
                                  tensorType.getShape().end());
  inputShape[gatherDim] = 1;

  auto elemType = tensorType.getElementType();
  auto ptr = rewriter
                 .create<UnrealizedConversionCastOp>(
                     loc, UnrankedMemRefType::get(elemType, 0), op.getBase())
                 .getResult(0);

  auto zeroIndex =
      rewriter.create<arith::ConstantOp>(loc, rewriter.getIndexAttr(0));
  SmallVector<OpFoldResult> sizes;
  SmallVector<OpFoldResult> strides;
  for (int64_t dim : inputShape)
    sizes.push_back(rewriter.getIndexAttr(dim));
  for (int64_t stride : staticStrides)
    strides.push_back(rewriter.getIndexAttr(stride));

  auto memrefType = MemRefType::get(inputShape, elemType,
                                    StridedLayoutAttr::get(op.getContext(),
                                                           ShapedType::kDynamic,
                                                           staticStrides));
  auto reinterpretOp = rewriter.create<memref::ReinterpretCastOp>(
      loc, memrefType, ptr, getAsOpFoldResult(zeroIndex.getResult()), sizes,
      strides);

  auto inputType = RankedTensorType::get(inputShape, elemType);
  return rewriter
      .create<bufferization::ToTensorOp>(loc, inputType, reinterpretOp,
                                         /*restrict*/ true, writable)
      .getResult();
}

FailureOr<Value> broadcastAlongDimension(ConversionPatternRewriter &rewriter,
                                         Location loc, Value mask,
                                         RankedTensorType resultType,
                                         uint32_t gatherDim) {
  auto maskType = dyn_cast<RankedTensorType>(mask.getType());
  if (!maskType)
    return failure();
  if (maskType == resultType)
    return mask;
  if (maskType.getRank() != 1 ||
      maskType.getDimSize(0) != resultType.getDimSize(gatherDim))
    return failure();

  SmallVector<int64_t> broadcastDims;
  for (int64_t dim = 0; dim < resultType.getRank(); ++dim) {
    if (dim != static_cast<int64_t>(gatherDim))
      broadcastDims.push_back(dim);
  }

  auto empty = rewriter.create<tensor::EmptyOp>(loc, resultType.getShape(),
                                                resultType.getElementType());
  auto broadcastOp =
      rewriter.create<linalg::BroadcastOp>(loc, mask, empty, broadcastDims);
  return broadcastOp->getResult(0);
}

// Keep the fallback buffer outside the conditional: the SDK cannot lower
// tensor-valued scf.if results. Only the guarded branch touches the DDR source.
Value createGuardedMaskedTake(ConversionPatternRewriter &rewriter, Location loc,
                              RankedTensorType type, Value input, Value offset,
                              int64_t dimension, Value indexMask,
                              Value outputMask, Value other,
                              MaskedGatherMaskCache *maskCache = nullptr) {
  if (!indexMask)
    return createKernelTake(rewriter, loc, type, input, offset, dimension);
  if (!other)
    other = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getZeroAttr(type.getElementType()));
  Value fallback = createFilledTensor(rewriter, loc, type, other);
  if (cast<RankedTensorType>(offset.getType()).getNumElements() == 0)
    return fallback;
  auto plan = prepareMaskedGather(rewriter, loc, offset, indexMask, maskCache);
  auto outputType = MemRefType::get(type.getShape(), type.getElementType());
  Value output = rewriter.create<memref::AllocOp>(loc, outputType);
  auto store = [&](Value value) {
    rewriter.create<bufferization::MaterializeInDestinationOp>(
        loc, TypeRange{}, value, output, false, true);
  };
  auto branch = rewriter.create<scf::IfOp>(loc, plan.anyActive, true);
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&branch.getThenRegion().front());
    Value loaded = createKernelTake(rewriter, loc, type, input,
                                    plan.safeIndices, dimension);
    store(createKernelWhere(rewriter, loc, outputMask, loaded, fallback));
    rewriter.setInsertionPointToStart(&branch.getElseRegion().front());
    store(fallback);
  }
  return rewriter
      .create<bufferization::ToTensorOp>(loc, type, output, true, true)
      .getResult();
}

FailureOr<Value>
convertElementOffsetsToSliceIndices(ConversionPatternRewriter &rewriter,
                                    Location loc,
                                    tts::MakeGatherScatterTensorPtrOp op,
                                    RankedTensorType resultType, Value offset) {
  auto offsetType = dyn_cast<RankedTensorType>(offset.getType());
  if (!offsetType)
    return failure();

  uint32_t gatherDim = op.getGatherScatterDim();
  ArrayRef<int64_t> staticStrides = op.getStaticStrides();
  int64_t divisor = 1;
  for (int64_t dim = gatherDim + 1; dim < resultType.getRank(); ++dim) {
    if (ShapedType::isDynamic(resultType.getDimSize(dim)) ||
        ShapedType::isDynamic(staticStrides[dim]))
      return failure();
    divisor *= resultType.getDimSize(dim) * staticStrides[dim];
  }
  // stride may have value 0 resulting in division by zero.
  if (divisor <= 1)
    return offset;

  auto divisorVal = rewriter.create<arith::ConstantOp>(
      loc, rewriter.getIntegerAttr(offsetType.getElementType(), divisor));
  Value divisorTensor =
      createFilledTensor(rewriter, loc, offsetType, divisorVal.getResult());
  auto empty = rewriter.create<tensor::EmptyOp>(loc, offsetType.getShape(),
                                                offsetType.getElementType());
  return rewriter
      .create<linalg::DivOp>(loc, TypeRange{offsetType},
                             ValueRange{offset, divisorTensor},
                             ValueRange{empty.getResult()})
      .getResult(0);
}

Value castMaskToUnsignedByte(ConversionPatternRewriter &rewriter, Location loc,
                             Value mask) {
  auto maskType = cast<RankedTensorType>(mask.getType());
  if (maskType.getElementType().isUnsignedInteger(8))
    return mask;
  auto uInt8Type = rewriter.getIntegerType(8, false);
  auto newMaskType = maskType.clone(uInt8Type);
  Value maskEmpty = createEmptyTensor(rewriter, loc, newMaskType);
  return kernel::CastOp::create(rewriter, loc, newMaskType, mask, maskEmpty)
      ->getResult(0);
}

Value createMaskedScatterScratch(ConversionPatternRewriter &rewriter,
                                 Location loc, Value mask) {
  // (4 * numElements + 1) * 4 bytes.
  auto maskType = cast<RankedTensorType>(mask.getType());
  int64_t numElements = maskType.getNumElements();

  auto uInt8Type = rewriter.getIntegerType(8, false);
  int64_t totalBytes = (4 * numElements + 1) * 4;
  auto empty = tensor::EmptyOp::create(rewriter, loc, {totalBytes}, uInt8Type);
  return empty.getResult();
}

// FLIR's scalar memref lowering ignores masks. Move scalar accesses behind
// real control flow first; a select after an unconditional load is not safe.
struct GuardScalarLoad : public OpRewritePattern<tts::GatherOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tts::GatherOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getType().isIntOrIndexOrFloat() || !op.getMask())
      return failure();
    Location loc = op.getLoc();
    Value other = op.getOther();
    if (!other)
      other = arith::ConstantOp::create(rewriter, loc,
                                        rewriter.getZeroAttr(op.getType()));
    auto branch = scf::IfOp::create(rewriter, loc, TypeRange{op.getType()},
                                    op.getMask(), true);
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&branch.getThenRegion().front());
      Value loaded =
          tts::GatherOp::create(rewriter, loc, op.getType(), op.getPtr(),
                                op.getOffset(), Value{}, Value{});
      scf::YieldOp::create(rewriter, loc, loaded);
      rewriter.setInsertionPointToStart(&branch.getElseRegion().front());
      scf::YieldOp::create(rewriter, loc, other);
    }
    rewriter.replaceOp(op, branch.getResults());
    return success();
  }
};

struct GuardScalarStore : public OpRewritePattern<tts::ScatterOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tts::ScatterOp op,
                                PatternRewriter &rewriter) const override {
    if (isa<ShapedType>(op.getValue().getType()) || !op.getMask())
      return failure();
    auto branch = scf::IfOp::create(rewriter, op.getLoc(), op.getMask(), false);
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&branch.getThenRegion().front());
      tts::ScatterOp::create(rewriter, op.getLoc(), op.getPtr(), op.getOffset(),
                             op.getValue(), Value{});
    }
    rewriter.eraseOp(op);
    return success();
  }
};

// Keep CPU DDR caches out of scalar device I/O. Typed MM allocations avoid
// SDK-unsupported MM byte views and retain each element's natural alignment.
struct ScalarTransferBuffers {
  Value global;
  Value local;
  Value descriptor;
};

static bool supportsScalarMemory(Type type) {
  if (auto integer = dyn_cast<IntegerType>(type)) {
    unsigned width = integer.getWidth();
    return width == 8 || width == 16 || width == 32;
  }
  return type.isF16() || type.isBF16() || type.isF32() || type.isF64();
}

// C++ bool is 0/1, but a sign-extended MLIR i1 is 0/-1.
static Value signedOffsetToIndex(ConversionPatternRewriter &rewriter,
                                 Location loc, Value value) {
  if (value.getType().isInteger(1)) {
    Value negative = rewriter.create<arith::ConstantIndexOp>(loc, -1);
    Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    return rewriter.create<arith::SelectOp>(loc, value, negative, zero);
  }
  return rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(),
                                             value);
}

// The SDK normalizes ordinary i64 arithmetic to i32. Address expressions must
// instead stay in index arithmetic; preserve signed vs unsigned extension.
static FailureOr<Value>
scalarOffsetToIndex(ConversionPatternRewriter &rewriter, Location loc,
                    Value offset, llvm::DenseMap<Value, Value> &cache) {
  if (offset.getType().isIndex())
    return offset;
  if (auto found = cache.find(offset); found != cache.end())
    return found->second;
  Value result;
  if (cast<IntegerType>(offset.getType()).getWidth() < 64) {
    result = signedOffsetToIndex(rewriter, loc, offset);
  } else if (auto value = getConstantIntValue(offset)) {
    result = rewriter.create<arith::ConstantIndexOp>(loc, *value);
  } else if (auto ext = offset.getDefiningOp<arith::ExtSIOp>()) {
    result = signedOffsetToIndex(rewriter, loc, ext.getIn());
  } else if (auto ext = offset.getDefiningOp<arith::ExtUIOp>()) {
    // The release SDK cannot lower index_castui or index bitwise ops.
    // Restore zero extension with index-width arithmetic instead of i64 ops.
    Value input = ext.getIn();
    unsigned width = cast<IntegerType>(input.getType()).getWidth();
    if (width == 1) {
      Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
      Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      result = rewriter.create<arith::SelectOp>(loc, input, one, zero);
    } else {
      Value zero = rewriter.create<arith::ConstantOp>(
          loc, rewriter.getZeroAttr(input.getType()));
      Value negative = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::slt, input, zero);
      Value index = signedOffsetToIndex(rewriter, loc, input);
      Value wrap = rewriter.create<arith::ConstantIndexOp>(
          loc, static_cast<int64_t>(uint64_t{1} << width));
      Value corrected = rewriter.create<arith::AddIOp>(loc, index, wrap);
      result =
          rewriter.create<arith::SelectOp>(loc, negative, corrected, index);
    }
  } else if (auto cast = offset.getDefiningOp<arith::IndexCastOp>()) {
    result = cast.getIn();
  } else if (Operation *op = offset.getDefiningOp();
             op && isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op)) {
    auto lhs = scalarOffsetToIndex(rewriter, loc, op->getOperand(0), cache);
    auto rhs = scalarOffsetToIndex(rewriter, loc, op->getOperand(1), cache);
    if (failed(lhs) || failed(rhs))
      return failure();
    OperationState state(loc, op->getName());
    state.addOperands({*lhs, *rhs});
    state.addTypes(rewriter.getIndexType());
    result = rewriter.create(state)->getResult(0);
  } else {
    return failure();
  }
  cache[offset] = result;
  return result;
}

static FailureOr<ScalarTransferBuffers>
createScalarTransferBuffers(ConversionPatternRewriter &rewriter, Location loc,
                            Value pointer, Value offset, Type element) {
  llvm::DenseMap<Value, Value> cache;
  auto index = scalarOffsetToIndex(rewriter, loc, offset, cache);
  if (failed(index))
    return failure();
  offset = *index;
  auto globalType = MemRefType::get(
      {1}, element,
      StridedLayoutAttr::get(rewriter.getContext(), ShapedType::kDynamic, {1}));
  Value global = rewriter.create<memref::ReinterpretCastOp>(
      loc, globalType, pointer, getAsOpFoldResult(offset),
      ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1)},
      ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1)});
  auto space = rewriter.getI64IntegerAttr(kLocalScalarMemorySpace);
  int64_t bytes = (element.getIntOrFloatBitWidth() + 7) / 8;
  auto localType =
      MemRefType::get({1}, element, MemRefLayoutAttrInterface{}, space);
  auto allocation = rewriter.create<memref::AllocOp>(loc, localType);
  allocation.setAlignmentAttr(rewriter.getI64IntegerAttr(bytes));
  Value local = allocation;
  return ScalarTransferBuffers{global, local,
                               createLocalDescriptor(rewriter, loc, local)};
}

static emitc::CallOpaqueOp
createLocalScalarHelperCall(ConversionPatternRewriter &rewriter, Location loc,
                            StringRef name, Type element, TypeRange results,
                            ValueRange operands) {
  return rewriter.create<emitc::CallOpaqueOp>(
      loc, results, name, ArrayAttr{},
      rewriter.getArrayAttr({TypeAttr::get(element)}), operands);
}

struct ScalarGatherViaMMConverter : public OpConversionPattern<tts::GatherOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tts::GatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type element = op.getType();
    if (isa<ShapedType>(element))
      return failure();
    if (!supportsScalarMemory(element))
      return op.emitOpError("unsupported EVAS scalar memory type; expected "
                            "i8/i16/i32/f16/bf16/f32/f64");
    // GuardScalarLoad has already moved the access inside its mask's true arm.
    auto staging = createScalarTransferBuffers(
        rewriter, op.getLoc(), adaptor.getPtr(), adaptor.getOffset(), element);
    if (failed(staging))
      return op.emitOpError("cannot preserve a wide scalar address offset "
                            "through the SDK i64 conversion");
    rewriter.create<emitc::CallOpaqueOp>(op.getLoc(), TypeRange{}, "FENCE_ALL",
                                         ValueRange{});
    rewriter.create<memref::CopyOp>(op.getLoc(), staging->global,
                                    staging->local);
    auto read = createLocalScalarHelperCall(
        rewriter, op.getLoc(), "__evas_read_local_scalar", element,
        TypeRange{element}, ValueRange{staging->descriptor});
    rewriter.replaceOp(op, read.getResults());
    return success();
  }
};

struct ScalarScatterViaMMConverter
    : public OpConversionPattern<tts::ScatterOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tts::ScatterOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type element = op.getValue().getType();
    if (isa<ShapedType>(element))
      return failure();
    if (!supportsScalarMemory(element))
      return op.emitOpError("unsupported EVAS scalar memory type; expected "
                            "i8/i16/i32/f16/bf16/f32/f64");
    auto staging = createScalarTransferBuffers(
        rewriter, op.getLoc(), adaptor.getPtr(), adaptor.getOffset(), element);
    if (failed(staging))
      return op.emitOpError("cannot preserve a wide scalar address offset "
                            "through the SDK i64 conversion");
    createLocalScalarHelperCall(
        rewriter, op.getLoc(), "__evas_write_local_scalar", element,
        TypeRange{}, ValueRange{staging->descriptor, adaptor.getValue()});
    rewriter.create<memref::CopyOp>(op.getLoc(), staging->local,
                                    staging->global);
    // Complete the write before reuse of the per-core scratch or an alias read.
    rewriter.create<emitc::CallOpaqueOp>(op.getLoc(), TypeRange{}, "FENCE_TE",
                                         ValueRange{});
    rewriter.eraseOp(op);
    return success();
  }
};

// tts.gather -> kernel.take + kernel.where
struct TensorGatherToKernelConverter
    : public OpConversionPattern<tts::GatherOp> {
  TensorGatherToKernelConverter(TypeConverter &typeConverter,
                                MLIRContext *context,
                                MaskedGatherMaskCache *maskCache)
      : OpConversionPattern<tts::GatherOp>(typeConverter, context),
        maskCache(maskCache) {}

  LogicalResult
  matchAndRewrite(tts::GatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto offset = adaptor.getOffset();
    auto result = op.getResult();
    auto offsetType = dyn_cast<RankedTensorType>(offset.getType());
    auto resultType = dyn_cast<RankedTensorType>(result.getType());

    if (!offsetType || !resultType)
      return rewriter.notifyMatchFailure(op, "offset or result must be ranked");
    if (!offsetType.hasStaticShape() || !resultType.hasStaticShape())
      return rewriter.notifyMatchFailure(
          op, "offset or result has no static shape");
    if (offsetType.getRank() < 1)
      return rewriter.notifyMatchFailure(op, "offset must be at least 1-dim");

    // 1. memref<*xT> -> memref<1xT> -> tensor<1xT>
    auto elemType = getElementTypeOrSelf(result.getType());
    auto peeled = peelScalarAddPtrBase(rewriter, loc, op.getPtr(),
                                       adaptor.getPtr(), elemType);
    Value input =
        createPlaceholder1DSourceTensor(rewriter, loc, peeled.memrefPtr,
                                        /*numElements=*/1, elemType,
                                        /*writable=*/false, peeled.baseOffset);

    // 2. Reshape offset to 1D as required by EvoFC.
    offset = flattenTensor(rewriter, loc, offset);

    // 3. create kernel.take
    auto newResultType = resultType;
    if (newResultType.getRank() > 1) {
      newResultType =
          RankedTensorType::get({resultType.getNumElements()}, elemType);
    }

    Value mask = adaptor.getMask();
    if (mask)
      mask = flattenTensor(rewriter, loc, mask);
    Value output =
        createGuardedMaskedTake(rewriter, loc, newResultType, input, offset, 0,
                                mask, mask, adaptor.getOther(), maskCache);

    // 4. restore original rank if flattened
    output = restoreTensorShape(rewriter, loc, output, resultType);

    rewriter.replaceOp(op, output);

    return success();
  }

private:
  MaskedGatherMaskCache *maskCache;
};

// tts.make_gather_scatter_tptr + tts.load -> kernel.take + kernel.where
struct TensorPointerLoadToKernelConverter
    : public OpConversionPattern<tts::LoadOp> {
  TensorPointerLoadToKernelConverter(TypeConverter &typeConverter,
                                     MLIRContext *context,
                                     MaskedGatherMaskCache *maskCache)
      : OpConversionPattern<tts::LoadOp>(typeConverter, context),
        maskCache(maskCache) {}

  LogicalResult
  matchAndRewrite(tts::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto ptrOp = op.getPtr().getDefiningOp<tts::MakeGatherScatterTensorPtrOp>();
    if (!ptrOp)
      return failure();

    auto loc = op.getLoc();
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    auto offset = ptrOp.getGatherScatterOffset();
    auto offsetType = dyn_cast<RankedTensorType>(offset.getType());
    if (!resultType || !offsetType || offsetType.getRank() != 1)
      return rewriter.notifyMatchFailure(
          op, "result and gather offset must be ranked tensors");

    uint32_t gatherDim = ptrOp.getGatherScatterDim();
    FailureOr<Value> input =
        createTensorViewForGatherScatterPtr(rewriter, loc, ptrOp, resultType,
                                            /*writable*/ false);
    if (failed(input))
      return rewriter.notifyMatchFailure(
          op, "unsupported make_gather_scatter_tptr shape/strides");
    FailureOr<Value> normalizedOffset = convertElementOffsetsToSliceIndices(
        rewriter, loc, ptrOp, resultType, offset);
    if (failed(normalizedOffset))
      return rewriter.notifyMatchFailure(op, "unsupported gather offset");

    Value mask = ptrOp.getGatherScatterMask();
    Value outputMask;
    if (mask) {
      auto maskType = resultType.clone(rewriter.getI1Type());
      auto broadcast =
          broadcastAlongDimension(rewriter, loc, mask, maskType, gatherDim);
      if (failed(broadcast))
        return rewriter.notifyMatchFailure(op,
                                           "unsupported gather/scatter mask");
      outputMask = *broadcast;
    }
    Value output = createGuardedMaskedTake(
        rewriter, loc, resultType, *input, *normalizedOffset, gatherDim, mask,
        outputMask, adaptor.getOther(), maskCache);

    rewriter.replaceOp(op, output);
    return success();
  }

private:
  MaskedGatherMaskCache *maskCache;
};

// tts.scatter -> kernel.ev_scatter
struct TensorScatterToKernelConverter
    : public OpConversionPattern<tts::ScatterOp> {
  using OpConversionPattern<tts::ScatterOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tts::ScatterOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto offset = op.getOffset();
    auto value = op.getValue();
    auto offsetType = dyn_cast<RankedTensorType>(offset.getType());
    auto valueType = dyn_cast<RankedTensorType>(value.getType());

    if (!offsetType || !valueType)
      return rewriter.notifyMatchFailure(op, "offset or value must be ranked");
    if (!offsetType.hasStaticShape() || !valueType.hasStaticShape())
      return rewriter.notifyMatchFailure(op,
                                         "offset or value has no static shape");
    if (offsetType.getRank() < 1)
      return rewriter.notifyMatchFailure(op, "offset must be at least 1-dim");

    // 1. memref<*xT> -> memref<NxT> -> tensor<NxT>
    auto elemType = getElementTypeOrSelf(value.getType());
    auto peeled = peelScalarAddPtrBase(rewriter, loc, op.getPtr(),
                                       adaptor.getPtr(), elemType);
    Value input = createPlaceholder1DSourceTensor(
        rewriter, loc, peeled.memrefPtr, valueType.getNumElements(), elemType,
        /*writable=*/true, peeled.baseOffset);

    // 2. Reshape offset/value to 1D as required by EvoFC.
    offset = flattenTensor(rewriter, loc, offset);
    value = flattenTensor(rewriter, loc, value);
    RankedTensorType newOffsetType = cast<RankedTensorType>(offset.getType());

    // 3. optional: handle mask
    auto mask = op.getMask();
    Value freeMm{};

    if (mask) {
      mask = flattenTensor(rewriter, loc, mask);
      // visa required.
      mask = castMaskToUnsignedByte(rewriter, loc, mask);
      freeMm = createMaskedScatterScratch(rewriter, loc, mask);
    }

    // 4. create kernel.ev_scatter
    Value tmpBuffer = createEmptyTensor(rewriter, loc, newOffsetType);
    // EvoFC requires input and output to share the same buffer.
    auto scatterOp = rewriter.create<kernel::EvScatterOp>(
        loc, input.getType(), offset, value, input, mask, tmpBuffer, freeMm,
        /*dimension=*/0,
        /*reduceMode=*/mlir::kernel::EvaMindReduceMode::NO_REDUCE);

    // 5. materialize result back to the underlying memref view.
    Value tensorMemref =
        input.getDefiningOp<bufferization::ToTensorOp>().getBuffer();
    rewriter.create<bufferization::MaterializeInDestinationOp>(
        loc, TypeRange{}, scatterOp->getResult(0), tensorMemref,
        /*restrict*/ true,
        /*writable*/ true);

    rewriter.eraseOp(op);
    return success();
  }
};

// The release SDK's masked gather/scatter primitive requires W == 1. Expand
// each selected row/column into element offsets, preserving physical strides;
// the ordinary scatter converter then handles mask staging and the DPS output.
LogicalResult flattenMaskedScatter(ConversionPatternRewriter &rewriter,
                                   tts::StoreOp store,
                                   tts::MakeGatherScatterTensorPtrOp ptr) {
  auto type = cast<RankedTensorType>(store.getValue().getType());
  auto indexType =
      cast<RankedTensorType>(ptr.getGatherScatterOffset().getType());
  Location loc = store.getLoc();
  auto fullIndexType = type.clone(indexType.getElementType());
  auto offset =
      broadcastAlongDimension(rewriter, loc, ptr.getGatherScatterOffset(),
                              fullIndexType, ptr.getGatherScatterDim());
  auto mask = broadcastAlongDimension(rewriter, loc, ptr.getGatherScatterMask(),
                                      type.clone(rewriter.getI1Type()),
                                      ptr.getGatherScatterDim());
  if (failed(offset) || failed(mask))
    return failure();
  for (int64_t dim = 0; dim < type.getRank(); ++dim) {
    if (dim == ptr.getGatherScatterDim())
      continue;
    Type element = indexType.getElementType();
    Value zero = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getIntegerAttr(element, 0));
    Value stride = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getIntegerAttr(element, ptr.getStaticStrides()[dim]));
    auto rangeType = RankedTensorType::get({type.getDimSize(dim)}, element);
    Value init =
        rewriter.create<tensor::EmptyOp>(loc, rangeType.getShape(), element);
    Value range =
        rewriter
            .create<kernel::RangeOp>(loc, TypeRange{rangeType},
                                     ValueRange{zero, stride}, ValueRange{init})
            .getResult(0);
    auto coordinates =
        broadcastAlongDimension(rewriter, loc, range, fullIndexType, dim);
    if (failed(coordinates))
      return failure();
    Value resultInit =
        rewriter.create<tensor::EmptyOp>(loc, type.getShape(), element);
    offset = rewriter
                 .create<linalg::AddOp>(loc, TypeRange{fullIndexType},
                                        ValueRange{*offset, *coordinates},
                                        ValueRange{resultInit})
                 .getResult(0);
  }
  rewriter.create<tts::ScatterOp>(
      loc, ptr.getBase(), flattenTensor(rewriter, loc, *offset),
      flattenTensor(rewriter, loc, store.getValue()),
      flattenTensor(rewriter, loc, *mask));
  rewriter.eraseOp(store);
  return success();
}

// tts.make_gather_scatter_tptr + tts.store -> kernel.ev_scatter
struct TensorPointerStoreToKernelConverter
    : public OpConversionPattern<tts::StoreOp> {
  using OpConversionPattern<tts::StoreOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tts::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto ptrOp = op.getPtr().getDefiningOp<tts::MakeGatherScatterTensorPtrOp>();
    if (!ptrOp)
      return failure();

    auto loc = op.getLoc();
    Value value = op.getValue();
    auto valueType = dyn_cast<RankedTensorType>(value.getType());
    auto offset = ptrOp.getGatherScatterOffset();
    auto offsetType = dyn_cast<RankedTensorType>(offset.getType());
    if (!valueType || !offsetType || offsetType.getRank() != 1)
      return rewriter.notifyMatchFailure(
          op, "value and gather offset must be ranked tensors");

    uint32_t gatherDim = ptrOp.getGatherScatterDim();
    FailureOr<Value> input =
        createTensorViewForGatherScatterPtr(rewriter, loc, ptrOp, valueType,
                                            /*writable*/ true);
    if (failed(input))
      return rewriter.notifyMatchFailure(
          op, "unsupported make_gather_scatter_tptr shape/strides");
    if (ptrOp.getGatherScatterMask() && valueType.getRank() > 1)
      return flattenMaskedScatter(rewriter, op, ptrOp);
    FailureOr<Value> normalizedOffset = convertElementOffsetsToSliceIndices(
        rewriter, loc, ptrOp, valueType, offset);
    if (failed(normalizedOffset))
      return rewriter.notifyMatchFailure(op, "unsupported gather offset");

    Value mask = ptrOp.getGatherScatterMask();
    Value freeMm{};

    if (mask) {
      // The SDK scatter mask is per index, even for row/column updates.
      // Broadcasting it to the update shape violates that primitive's ABI.
      mask = castMaskToUnsignedByte(rewriter, loc, mask);
      freeMm = createMaskedScatterScratch(rewriter, loc, mask);
    }

    auto tmpBuffer = rewriter
                         .create<tensor::EmptyOp>(loc, offsetType.getShape(),
                                                  offsetType.getElementType())
                         .getResult();
    auto scatterOp = rewriter.create<kernel::EvScatterOp>(
        loc, (*input).getType(), *normalizedOffset, value, *input, mask,
        tmpBuffer, freeMm, static_cast<int64_t>(gatherDim),
        /*reduceMode=*/mlir::kernel::EvaMindReduceMode::NO_REDUCE);

    auto tensorMemref =
        (*input).getDefiningOp<bufferization::ToTensorOp>().getBuffer();
    rewriter.create<bufferization::MaterializeInDestinationOp>(
        loc, TypeRange{}, scatterOp->getResult(0), tensorMemref,
        /*restrict*/ true, /*writable*/ true);

    rewriter.eraseOp(op);
    return success();
  }
};

class LowerUnstructuredMemoryPass
    : public PassWrapper<LowerUnstructuredMemoryPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerUnstructuredMemoryPass)

  llvm::StringRef getArgument() const final {
    return "evas-unstructured-to-linalg";
  }
  llvm::StringRef getDescription() const final {
    return "Lower scalar/tensor memory operations to MM transfers and "
           "guarded SDK gather/scatter";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<func::FuncDialect, linalg::LinalgDialect, kernel::KernelDialect,
                tensor::TensorDialect, bufferization::BufferizationDialect,
                arith::ArithDialect, memref::MemRefDialect, scf::SCFDialect,
                emitc::EmitCDialect>();
  }

  void runOnOperation() override {
    auto moduleOp = getOperation();

    RewritePatternSet scalarPatterns(&getContext());
    scalarPatterns.add<GuardScalarLoad, GuardScalarStore>(&getContext());
    if (failed(applyPatternsGreedily(moduleOp, std::move(scalarPatterns)))) {
      signalPassFailure();
      return;
    }

    RewritePatternSet patterns(&getContext());
    ConversionTarget target(getContext());

    target.addLegalDialect<
        func::FuncDialect, arith::ArithDialect, linalg::LinalgDialect,
        kernel::KernelDialect, tensor::TensorDialect,
        bufferization::BufferizationDialect, memref::MemRefDialect,
        scf::SCFDialect, emitc::EmitCDialect>();
    target.addLegalOp<UnrealizedConversionCastOp>();
    target.addLegalDialect<tts::TritonStructuredDialect>();
    target.addIllegalOp<tts::GatherOp, tts::ScatterOp>();
    target.addDynamicallyLegalOp<tts::LoadOp>([](tts::LoadOp op) {
      return !op.getPtr().getDefiningOp<tts::MakeGatherScatterTensorPtrOp>();
    });
    target.addDynamicallyLegalOp<tts::StoreOp>([](tts::StoreOp op) {
      return !op.getPtr().getDefiningOp<tts::MakeGatherScatterTensorPtrOp>();
    });

    PtrToUnrankedMemrefConverter typeConverter;
    MaskedGatherMaskCache maskCache;
    patterns.add<ScalarGatherViaMMConverter, ScalarScatterViaMMConverter,
                 TensorScatterToKernelConverter,
                 TensorPointerStoreToKernelConverter>(typeConverter,
                                                      patterns.getContext());
    patterns
        .add<TensorGatherToKernelConverter, TensorPointerLoadToKernelConverter>(
            typeConverter, patterns.getContext(), &maskCache);

    if (failed(applyPartialConversion(moduleOp, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    // Remove scalar tt.addptr chains peeled into memref.reinterpret_cast
    // offsets (and any dead conversion casts) before TritonPtrToMemref.
    bool changed = true;
    while (changed) {
      changed = false;
      SmallVector<Operation *> dead;
      moduleOp.walk([&](Operation *op) {
        if (isa<triton::AddPtrOp, UnrealizedConversionCastOp>(op) &&
            op->use_empty())
          dead.push_back(op);
      });
      for (Operation *op : dead) {
        op->erase();
        changed = true;
      }
    }
  }
};
static PassRegistration<LowerUnstructuredMemoryPass> registration;
} // namespace

std::unique_ptr<OperationPass<ModuleOp>> createLowerUnstructuredMemoryPass() {
  return std::make_unique<LowerUnstructuredMemoryPass>();
}
} // namespace mlir::triton::evas
