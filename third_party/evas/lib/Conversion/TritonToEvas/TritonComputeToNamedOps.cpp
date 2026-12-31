// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
//===----------------------------------------------------------------------===//
//
// EVAS Triton arithmetic to linalg conversion.
//
// This mirrors triton-shared's triton-arith-to-linalg pass, but lowers the
// tensor elementwise arithmetic needed by EVAS to standard linalg ops and
// EVAS-specific kernel ops directly.
//
//===----------------------------------------------------------------------===//

#include "evas/Conversion/TritonToEvas/TritonToEvasPipeline.h"
#include "evas/Dialect/Evas/IR/Evas.h"
#include "evas/Dialect/Kernel/IR/Kernel.h"
#include "evas/Support/CompilerLimits.h"
#include "evas/Support/LocalScalarBridge.h"
#include "evas/Support/LoweringUtils.h"
#include "evas/Support/SignedIndexBounds.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/Utils/Utils.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton-shared/Conversion/TritonArithToLinalg/TritonArithToLinalg.h"
#include "triton-shared/Dialect/TritonStructured/IR/TritonStructuredDialect.h"
#include "triton-shared/Dialect/TritonTilingExt/IR/TritonTilingExtDialect.h"
#include "triton-shared/Utils/Utils.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/MathExtras.h"
#include <optional>

namespace mlir::triton::evas {
namespace {

RankedTensorType toUnsignedTensorType(RankedTensorType type) {
  auto element = cast<IntegerType>(type.getElementType());
  return type.clone(IntegerType::get(type.getContext(), element.getWidth(),
                                     IntegerType::Unsigned));
}

Value bitcastTensor(PatternRewriter &rewriter, Location loc, Value input,
                    RankedTensorType type) {
  if (input.getType() == type)
    return input;
  Value init = createEmptyTensor(rewriter, loc, type);
  return kernel::BitcastOp::create(rewriter, loc, TypeRange{type},
                                   ValueRange{input}, ValueRange{init})
      ->getResult(0);
}

Value bitcastToUnsigned(PatternRewriter &rewriter, Location loc, Value input) {
  return bitcastTensor(
      rewriter, loc, input,
      toUnsignedTensorType(cast<RankedTensorType>(input.getType())));
}

Value selectTensor(PatternRewriter &rewriter, Location loc, Value mask,
                   Value lhs, Value rhs) {
  auto type = cast<RankedTensorType>(lhs.getType());
  Value init = createEmptyTensor(rewriter, loc, type);
  return kernel::WhereOp::create(rewriter, loc, TypeRange{type},
                                 ValueRange{mask, lhs, rhs}, ValueRange{init})
      ->getResult(0);
}

template <typename TritonOp, typename LinalgNamedOp>
class ElementwiseToNamedOpConverter : public OpConversionPattern<TritonOp> {
public:
  using OpConversionPattern<TritonOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(TritonOp op, typename TritonOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto dstType = dyn_cast<RankedTensorType>(op.getType());
    if (!dstType)
      return failure();

    Value init = createEmptyTensor(rewriter, op.getLoc(), dstType);
    auto namedOp = rewriter.create<LinalgNamedOp>(
        op.getLoc(), op.getType(), adaptor.getOperands(), ValueRange(init),
        linalg::getPrunedAttributeList(op));
    if constexpr (std::is_same_v<TritonOp, math::SinOp> ||
                  std::is_same_v<TritonOp, math::CosOp>) {
      // Request the SDK's higher-precision path where available. Its static
      // entry points can still use ISA trigonometry; tan does its own
      // reduction.
      namedOp->setAttr(
          "precision_config",
          kernel::EvaMindPrecisionConfigAttr::get(
              rewriter.getContext(), kernel::EvaMindPrecisionConfig::HIGH));
    }
    if constexpr (std::is_same_v<TritonOp, math::ErfOp>) {
      if (dstType.getElementType().isF32()) {
        // VISA erf loses the sign of zero. Restore the input sign through
        // integer bits so fast-math cannot simplify -0.0 back to +0.0.
        auto intType = dstType.clone(rewriter.getI32Type());
        Value inputBits = arith::BitcastOp::create(
            rewriter, op.getLoc(), intType, adaptor.getOperands()[0]);
        Value resultBits = arith::BitcastOp::create(
            rewriter, op.getLoc(), intType, namedOp->getResult(0));
        Value mask = arith::ConstantOp::create(
            rewriter, op.getLoc(), intType,
            DenseElementsAttr::get<int32_t>(intType, {-2147483647 - 1}));
        Value sign =
            arith::AndIOp::create(rewriter, op.getLoc(), inputBits, mask);
        Value restored =
            arith::OrIOp::create(rewriter, op.getLoc(), resultBits, sign);
        rewriter.replaceOpWithNewOp<arith::BitcastOp>(op, dstType, restored);
        return success();
      }
    }
    rewriter.replaceOp(op, namedOp.getResults());
    return success();
  }
};

// Named Linalg/Kernel regions describe per-element SDK computation, so scalar
// ops inside them (such as math.fma or arith.bitcast) stay legal and do not
// cross the MCU calling convention.
static bool isInsideNamedOpRegion(Operation *op) {
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    if (isa<linalg::LinalgOp>(parent) ||
        parent->getName().getDialectNamespace() == "kernel")
      return true;
  }
  return false;
}

// SDK macc computes accumulator + lhs * rhs with one rounding. Keep
// explicit math.fma fused even when automatic FP contraction is disabled.
struct FmaToMaccConverter : public OpConversionPattern<math::FmaOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::FmaOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = dyn_cast<RankedTensorType>(op.getType());
    bool scalar = !type;
    SmallVector<Value> operands(adaptor.getOperands());
    if (scalar) {
      auto element = dyn_cast<FloatType>(op.getType());
      if (!element ||
          !(element.isF16() || element.isF32() || element.isBF16()) ||
          isInsideNamedOpRegion(op))
        return failure();
      type = RankedTensorType::get({1}, element);
      // Use the same fused tensor operation for scalar computation. Its own
      // executable scalar region must remain legal, rather than recursively
      // materializing another singleton macc inside that region.
      for (Value &operand : operands)
        operand = createFilledTensor(rewriter, op.getLoc(), type, operand);
    }
    Value scalarLocal;
    if (scalar) {
      auto element = type.getElementType();
      auto localType =
          MemRefType::get({1}, element, MemRefLayoutAttrInterface{},
                          rewriter.getI64IntegerAttr(kLocalScalarMemorySpace));
      // DPS bufferization can forward this allocation to the Macc output.
      // Allocate before the producer so that the resulting buffer dominates it.
      auto local = rewriter.create<memref::AllocOp>(op.getLoc(), localType);
      local.setAlignmentAttr(
          rewriter.getI64IntegerAttr(element.getIntOrFloatBitWidth() / 8));
      scalarLocal = local;
    }
    Value init = createEmptyTensor(rewriter, op.getLoc(), type);
    auto result = rewriter
                      .create<kernel::MaccOp>(
                          op.getLoc(), TypeRange{type},
                          ValueRange{operands[2], operands[0], operands[1]},
                          ValueRange{init}, linalg::getPrunedAttributeList(op))
                      ->getResult(0);
    if (scalar) {
      auto element = type.getElementType();
      // SDK tensor.extract uses an MCU MM load that rejects half types.
      // Materialize into real MM and read through the existing typed bridge.
      rewriter.create<emitc::CallOpaqueOp>(op.getLoc(), TypeRange{},
                                           "FENCE_ALL", ValueRange{});
      rewriter.create<bufferization::MaterializeInDestinationOp>(
          op.getLoc(), TypeRange{}, result, scalarLocal, false, true);
      auto descriptor =
          createLocalDescriptor(rewriter, op.getLoc(), scalarLocal);
      auto read = rewriter.create<emitc::CallOpaqueOp>(
          op.getLoc(), TypeRange{element}, "__evas_read_local_scalar",
          ArrayAttr{}, rewriter.getArrayAttr({TypeAttr::get(element)}),
          ValueRange{descriptor});
      rewriter.replaceOp(op, read.getResults());
    } else {
      rewriter.replaceOp(op, result);
    }
    return success();
  }
};

static bool isLocalI32Extract(tensor::ExtractOp op) {
  auto type = cast<RankedTensorType>(op.getTensor().getType());
  return type.getRank() == 1 && type.hasStaticShape() &&
         type.getNumElements() == 1 && type.getElementType().isInteger(32) &&
         op.getIndices().size() == 1 &&
         matchPattern(op.getIndices()[0], m_Zero());
}

struct LocalI32ExtractConverter
    : public OpConversionPattern<tensor::ExtractOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tensor::ExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isLocalI32Extract(op))
      return failure();
    // SDK memref.load converts MM integers through fp32, and rejects i32
    // control values. Read the exact bits through the MCU mapping instead.
    rewriter.replaceOp(op,
                       createLocalScalarReadViaMM(
                           rewriter, op.getLoc(), adaptor.getTensor(),
                           rewriter.getI32Type(), "__evas_read_scalar_i32"));
    return success();
  }
};

template <typename ArithCastOp>
class TensorCastToKernelConverter : public OpConversionPattern<ArithCastOp> {
public:
  using OpConversionPattern<ArithCastOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArithCastOp op, typename ArithCastOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto dstType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!dstType)
      return failure();

    Value input = adaptor.getOperands()[0];
    auto inputType = cast<RankedTensorType>(input.getType());
    if constexpr (std::is_same_v<ArithCastOp, arith::SIToFPOp> ||
                  std::is_same_v<ArithCastOp, arith::ExtSIOp>) {
      if (inputType.getElementType().isInteger(1)) {
        // A set signed i1 is -1, whereas the SDK bool cast produces +1.
        Type element = dstType.getElementType();
        Attribute minusOne =
            isa<FloatType>(element)
                ? Attribute(rewriter.getFloatAttr(element, -1.0))
                : Attribute(rewriter.getIntegerAttr(element, -1));
        Value negative = arith::ConstantOp::create(
            rewriter, op.getLoc(), dstType,
            DenseElementsAttr::get(dstType, minusOne));
        Value zero = arith::ConstantOp::create(rewriter, op.getLoc(),
                                               rewriter.getZeroAttr(dstType));
        rewriter.replaceOpWithNewOp<arith::SelectOp>(op, input, negative, zero);
        return success();
      }
    }
    if constexpr (std::is_same_v<ArithCastOp, arith::UIToFPOp> ||
                  std::is_same_v<ArithCastOp, arith::ExtUIOp>) {
      if (cast<IntegerType>(inputType.getElementType()).getWidth() > 1)
        input = bitcastToUnsigned(rewriter, op.getLoc(), input);
    }
    auto castType = dstType;
    if constexpr (std::is_same_v<ArithCastOp, arith::FPToUIOp>) {
      if (cast<IntegerType>(dstType.getElementType()).getWidth() > 1)
        castType = toUnsignedTensorType(dstType);
    }
    // arith.fptosi/fptoui truncate. Floating-point narrowing and integer-to-
    // float conversion round to nearest-even, not VISA's default ties-away.
    auto rounding = (std::is_same_v<ArithCastOp, arith::FPToSIOp> ||
                     std::is_same_v<ArithCastOp, arith::FPToUIOp>)
                        ? kernel::EvaMindCastRndMode::RTZ
                        : kernel::EvaMindCastRndMode::RNE;
    Value init = createEmptyTensor(rewriter, op.getLoc(), castType);
    auto castOp = kernel::CastOp::create(
        rewriter, op.getLoc(), TypeRange{castType}, input, init,
        kernel::EvaMindCastRndModeAttr::get(rewriter.getContext(), rounding));
    rewriter.replaceOp(op, bitcastTensor(rewriter, op.getLoc(),
                                         castOp->getResult(0), dstType));
    return success();
  }
};

// A numeric cast would change the value. Keep bit reinterpretation explicit
// until EvoFC lowers it to a copy with equal-width integer transport types.
template <typename BitcastOp>
class TensorBitcastToKernelConverter : public OpConversionPattern<BitcastOp> {
public:
  using OpConversionPattern<BitcastOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(BitcastOp op, typename BitcastOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type scalarSrc = adaptor.getOperands()[0].getType();
    Type scalarDst = op->getResult(0).getType();
    if (isa<IntegerType, FloatType>(scalarSrc) &&
        isa<IntegerType, FloatType>(scalarDst)) {
      // Scalar bitcasts must stay on the MCU: extracting an i32 from MM
      // is rejected by EvoFC because it can lose integer precision.
      StringRef callee;
      if (scalarSrc.isF32() && scalarDst.isInteger(32))
        callee = "__evas_bitcast_f32_i32";
      else if (scalarSrc.isInteger(32) && scalarDst.isF32())
        callee = "__evas_bitcast_i32_f32";
      else
        return rewriter.notifyMatchFailure(op,
                                           "unsupported scalar bitcast types");
      // An opaque C call avoids EvoFC adding launch-context parameters to
      // an ordinary func.func declaration and changing the helper's ABI.
      rewriter.replaceOpWithNewOp<emitc::CallOpaqueOp>(
          op, TypeRange{scalarDst}, callee, adaptor.getOperands());
      return success();
    }
    auto dst = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    auto src = dyn_cast<RankedTensorType>(adaptor.getOperands()[0].getType());
    // Pointer casts belong to their existing conversion paths.
    if (!src || !dst || !isa<IntegerType, FloatType>(src.getElementType()) ||
        !isa<IntegerType, FloatType>(dst.getElementType()))
      return failure();
    auto dynamicSizes =
        tensor::getMixedSizes(rewriter, op.getLoc(), adaptor.getOperands()[0]);
    auto init = rewriter.create<tensor::EmptyOp>(op.getLoc(), dynamicSizes,
                                                 dst.getElementType());
    auto result = rewriter.create<kernel::BitcastOp>(
        op.getLoc(), TypeRange{dst}, ValueRange{adaptor.getOperands()[0]},
        ValueRange{init});
    rewriter.replaceOp(op, result.getResults());
    return success();
  }
};

class TensorSelectToKernelWhereConverter
    : public OpConversionPattern<arith::SelectOp> {
public:
  using OpConversionPattern<arith::SelectOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::SelectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto dstType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!dstType)
      return failure();

    Value cond = adaptor.getOperands()[0];
    if (auto condType = dyn_cast<RankedTensorType>(cond.getType());
        condType && condType.getElementType().isInteger(1)) {
      auto convertedCondType = condType.clone(rewriter.getI8Type());
      cond = rewriter
                 .create<UnrealizedConversionCastOp>(op.getLoc(),
                                                     convertedCondType, cond)
                 .getResult(0);
    }
    Value trueValue = adaptor.getOperands()[1];
    Value falseValue = adaptor.getOperands()[2];
    Value init = createEmptyTensor(rewriter, op.getLoc(), dstType);
    auto whereOp = rewriter.create<kernel::WhereOp>(
        op.getLoc(), TypeRange(dstType),
        SmallVector<Value>{cond, trueValue, falseValue}, ValueRange(init),
        linalg::getPrunedAttributeList(op));
    rewriter.replaceOp(op, whereOp.getResults());
    return success();
  }
};

template <typename ArithOp, typename KernelOp>
class UnsignedBinaryToKernelConverter : public OpConversionPattern<ArithOp> {
public:
  using OpConversionPattern<ArithOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArithOp op, typename ArithOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto type = dyn_cast<RankedTensorType>(op.getType());
    if (!type)
      return failure();
    auto element = dyn_cast<IntegerType>(type.getElementType());
    if (!element || element.getWidth() < 8 || element.getWidth() > 32)
      return failure();
    auto unsignedType = toUnsignedTensorType(type);
    Value lhs =
        bitcastTensor(rewriter, op.getLoc(), adaptor.getLhs(), unsignedType);
    Value rhs =
        bitcastTensor(rewriter, op.getLoc(), adaptor.getRhs(), unsignedType);
    Value init = createEmptyTensor(rewriter, op.getLoc(), unsignedType);
    Value result =
        KernelOp::create(rewriter, op.getLoc(), TypeRange{unsignedType},
                         ValueRange{lhs, rhs}, ValueRange{init})
            ->getResult(0);
    rewriter.replaceOp(op, bitcastTensor(rewriter, op.getLoc(), result, type));
    return success();
  }
};

class IntegerOrToKernelConverter : public OpConversionPattern<arith::OrIOp> {
public:
  using OpConversionPattern<arith::OrIOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::OrIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto dstType = dyn_cast<RankedTensorType>(op.getType());
    if (!dstType)
      return failure();

    auto elementType = dyn_cast<IntegerType>(dstType.getElementType());
    if (!elementType)
      return rewriter.notifyMatchFailure(op, "expected integer type");

    bool logical = elementType.getWidth() == 1;

    Value init = createEmptyTensor(rewriter, op.getLoc(), dstType);
    auto operands = adaptor.getOperands();
    Operation *newOp;
    if (logical) {
      newOp = rewriter.create<kernel::LogicalOrOp>(
          op.getLoc(), TypeRange{dstType}, operands, ValueRange{init},
          linalg::getPrunedAttributeList(op));
    } else {
      newOp = rewriter.create<kernel::BitwiseOrOp>(
          op.getLoc(), TypeRange{dstType}, operands, ValueRange{init},
          linalg::getPrunedAttributeList(op));
    }
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

FailureOr<Value> collapseUnitBroadcastDims(Location loc, Value input,
                                           ArrayRef<int64_t> broadcastDims,
                                           PatternRewriter &rewriter) {
  auto inputType = dyn_cast<ShapedType>(input.getType());
  if (!inputType || !inputType.hasRank())
    return failure();

  llvm::SmallDenseSet<int64_t> broadcastDimSet;
  for (int64_t dim : broadcastDims) {
    if (dim < 0 || dim >= inputType.getRank() || inputType.getDimSize(dim) != 1)
      return failure();
    broadcastDimSet.insert(dim);
  }

  SmallVector<ReassociationIndices> reassociation;
  SmallVector<int64_t> pendingBroadcastDims;
  for (int64_t dim = 0; dim < inputType.getRank(); ++dim) {
    if (broadcastDimSet.contains(dim)) {
      if (reassociation.empty())
        pendingBroadcastDims.push_back(dim);
      else
        reassociation.back().push_back(dim);
      continue;
    }

    ReassociationIndices group;
    if (!pendingBroadcastDims.empty()) {
      group.append(pendingBroadcastDims);
      pendingBroadcastDims.clear();
    }
    group.push_back(dim);
    reassociation.push_back(std::move(group));
  }

  if (!pendingBroadcastDims.empty()) {
    // All input dims are broadcast dims with no non-broadcast anchor.
    // Collapse the entire tensor to rank-0 via empty reassociation so
    // linalg.broadcast can re-add all dimensions.
    auto collapsedType = RankedTensorType::get({}, inputType.getElementType());
    if (isa<RankedTensorType>(input.getType()))
      return rewriter
          .create<tensor::CollapseShapeOp>(loc, collapsedType, input,
                                           ArrayRef<ReassociationIndices>{})
          .getResult();
    return failure(); // memref case not supported
  }

  if (isa<RankedTensorType>(input.getType()))
    return rewriter.create<tensor::CollapseShapeOp>(loc, input, reassociation)
        .getResult();

  if (isa<MemRefType>(input.getType()))
    return rewriter.create<memref::CollapseShapeOp>(loc, input, reassociation)
        .getResult();

  return failure();
}

class TritonBroadcastToLinalgBroadcastConverter
    : public OpConversionPattern<mlir::triton::BroadcastOp> {
public:
  using OpConversionPattern<mlir::triton::BroadcastOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::triton::BroadcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto sourceType = dyn_cast<RankedTensorType>(adaptor.getSrc().getType());
    auto resultType = dyn_cast<RankedTensorType>(op.getType());
    if (!sourceType || !resultType)
      return failure();

    int64_t sourceRank = sourceType.getRank();
    int64_t resultRank = resultType.getRank();
    if (sourceRank > resultRank)
      return failure();

    int64_t rankDiff = resultRank - sourceRank;
    SmallVector<int64_t> sourceCollapseDims;
    SmallVector<int64_t> broadcastDims;
    for (int64_t dim = 0; dim < rankDiff; ++dim)
      broadcastDims.push_back(dim);

    for (int64_t sourceDim = 0; sourceDim < sourceRank; ++sourceDim) {
      int64_t resultDim = sourceDim + rankDiff;
      int64_t sourceSize = sourceType.getDimSize(sourceDim);
      int64_t resultSize = resultType.getDimSize(resultDim);
      if (sourceSize == resultSize)
        continue;
      if (sourceSize != 1)
        return failure();
      sourceCollapseDims.push_back(sourceDim);
      broadcastDims.push_back(resultDim);
    }

    Value input = adaptor.getSrc();
    if (!sourceCollapseDims.empty()) {
      FailureOr<Value> collapsedInput = collapseUnitBroadcastDims(
          op.getLoc(), input, sourceCollapseDims, rewriter);
      if (failed(collapsedInput))
        return failure();
      input = *collapsedInput;
    }

    if (broadcastDims.empty()) {
      rewriter.replaceOp(op, input);
      return success();
    }

    auto init = rewriter.create<tensor::EmptyOp>(
        op.getLoc(), resultType.getShape(), resultType.getElementType());
    auto broadcastOp = rewriter.create<linalg::BroadcastOp>(
        op.getLoc(), input, init, broadcastDims);
    rewriter.replaceOp(op, broadcastOp->getResults());
    return success();
  }
};

// Keep comparisons in byte masks until the conversion boundary. SDK compares
// through fp32, so i32 ordering must compare exact 16-bit pieces, not rounded
// whole integers. Signed order is unsigned order after flipping the sign bit.
class ComparisonBuilder {
public:
  ComparisonBuilder(ConversionPatternRewriter &rewriter, Location loc)
      : rewriter(rewriter), loc(loc) {}

  template <typename Op> Value binary(Value lhs, Value rhs, bool mask = false) {
    auto type = cast<RankedTensorType>(lhs.getType());
    if (mask)
      type = type.clone(rewriter.getI8Type());
    auto init = rewriter.create<tensor::EmptyOp>(loc, type.getShape(),
                                                 type.getElementType());
    return rewriter
        .create<Op>(loc, TypeRange{type}, ValueRange{lhs, rhs},
                    ValueRange{init.getResult()})
        ->getResult(0);
  }

  Value constant(Value like, int64_t value) {
    auto type = cast<RankedTensorType>(like.getType());
    return rewriter.create<arith::ConstantOp>(
        loc, type,
        DenseElementsAttr::get(
            type, rewriter.getIntegerAttr(type.getElementType(), value)));
  }

  Value integer(arith::CmpIPredicate predicate, Value lhs, Value rhs,
                Value origLhs = {}, Value origRhs = {},
                Operation *context = nullptr) {
    using P = arith::CmpIPredicate;
    auto type = cast<RankedTensorType>(lhs.getType());
    unsigned width = cast<IntegerType>(type.getElementType()).getWidth();
    if (predicate == P::eq || predicate == P::ne) {
      Value bits = binary<kernel::BitwiseXorOp>(lhs, rhs);
      return predicate == P::eq
                 ? binary<kernel::EqualOp>(bits, constant(bits, 0), true)
                 : binary<kernel::NotEqualOp>(bits, constant(bits, 0), true);
    }
    bool signedOrder = predicate == P::slt || predicate == P::sle ||
                       predicate == P::sgt || predicate == P::sge;
    bool inclusive = predicate == P::sle || predicate == P::ule ||
                     predicate == P::sge || predicate == P::uge;
    if (predicate == P::sgt || predicate == P::ugt || predicate == P::sge ||
        predicate == P::uge) {
      std::swap(lhs, rhs);
      std::swap(origLhs, origRhs);
    }
    if (width == 1) {
      if (signedOrder)
        std::swap(lhs, rhs); // Signed i1 interprets the set bit as -1.
      return less(lhs, rhs, inclusive);
    }
    if (width < 32) {
      if (!signedOrder) {
        lhs = asUnsigned(lhs);
        rhs = asUnsigned(rhs);
      }
      return less(lhs, rhs, inclusive);
    }
    if (context && origLhs && origRhs) {
      detail::SignedIndexBounds bounds(context);
      auto lb = bounds.get(origLhs);
      auto rb = bounds.get(origRhs);
      // Every integer in [-2^24, 2^24] is represented exactly in IEEE-754 fp32,
      // so the SDK's single fp32-backed comparison matches exact integer order.
      constexpr int64_t kExactFp32Max = int64_t{1} << 24;
      if (signedOrder) {
        if (lb.lo >= -kExactFp32Max && lb.hi <= kExactFp32Max &&
            rb.lo >= -kExactFp32Max && rb.hi <= kExactFp32Max)
          return less(lhs, rhs, inclusive);
        // Bit-exact sign-bit test across the complete signed i32 domain
        // (including INT32_MIN), reducing 12 split ops to 2:
        //   (x < 0)  <=> (x <= -1) <=> ((x >>u 31) != 0)
        //   (0 <= x) <=> (-1 < x)  <=> ((x >>u 31) == 0)
        // The shifted sign bit is 0 or 1, both exact in fp32.
        if ((!inclusive && rb.lo == 0 && rb.hi == 0) ||
            (inclusive && rb.lo == -1 && rb.hi == -1)) {
          Value signBit =
              binary<kernel::ShiftRightLogicalOp>(lhs, constant(lhs, 31));
          return binary<kernel::NotEqualOp>(signBit, constant(signBit, 0),
                                            true);
        }
        if ((inclusive && lb.lo == 0 && lb.hi == 0) ||
            (!inclusive && lb.lo == -1 && lb.hi == -1)) {
          Value signBit =
              binary<kernel::ShiftRightLogicalOp>(rhs, constant(rhs, 31));
          return binary<kernel::EqualOp>(signBit, constant(signBit, 0), true);
        }
      } else if (lb.lo >= 0 && lb.hi <= kExactFp32Max && rb.lo >= 0 &&
                 rb.hi <= kExactFp32Max) {
        // Nonnegative signed i32 values in [0, 2^24] have identical unsigned
        // interpretation and exact fp32 representation.
        return less(lhs, rhs, inclusive);
      }
    }
    if (signedOrder) {
      Value sign = constant(lhs, INT32_MIN);
      lhs = binary<kernel::BitwiseXorOp>(lhs, sign);
      rhs = binary<kernel::BitwiseXorOp>(rhs, sign);
    }
    Value shift = constant(lhs, 16);
    Value mask = constant(lhs, 65535);
    Value highL = binary<kernel::ShiftRightLogicalOp>(lhs, shift);
    Value highR = binary<kernel::ShiftRightLogicalOp>(rhs, shift);
    Value lowL = binary<kernel::BitwiseAndOp>(lhs, mask);
    Value lowR = binary<kernel::BitwiseAndOp>(rhs, mask);
    Value highLess = less(highL, highR, false);
    Value highEqual = binary<kernel::EqualOp>(highL, highR, true);
    Value lowLess = less(lowL, lowR, inclusive);
    return binary<kernel::BitwiseOrOp>(
        highLess, binary<kernel::BitwiseAndOp>(highEqual, lowLess));
  }

  Value floating(arith::CmpFPredicate predicate, Value lhs, Value rhs) {
    using P = arith::CmpFPredicate;
    Value base;
    switch (predicate) {
    case P::AlwaysFalse:
    case P::AlwaysTrue: {
      auto type =
          cast<RankedTensorType>(lhs.getType()).clone(rewriter.getI8Type());
      return rewriter.create<arith::ConstantOp>(
          loc, type,
          DenseElementsAttr::get(
              type, rewriter.getI8IntegerAttr(predicate == P::AlwaysTrue)));
    }
    case P::OEQ:
    case P::UEQ:
      base = binary<kernel::EqualOp>(lhs, rhs, true);
      break;
    case P::ONE:
    case P::UNE:
      base = binary<kernel::NotEqualOp>(lhs, rhs, true);
      break;
    case P::OLT:
    case P::ULT:
      base = less(lhs, rhs, false);
      break;
    case P::OLE:
    case P::ULE:
      base = less(lhs, rhs, true);
      break;
    case P::OGT:
    case P::UGT:
      base = less(rhs, lhs, false);
      break;
    case P::OGE:
    case P::UGE:
      base = less(rhs, lhs, true);
      break;
    case P::ORD:
    case P::UNO:
      break;
    }
    // Hardware's ordinary comparisons already implement these predicates.
    if (predicate == P::OEQ || predicate == P::OLT || predicate == P::OLE ||
        predicate == P::OGT || predicate == P::OGE || predicate == P::UNE)
      return base;
    Value ordered =
        binary<kernel::BitwiseAndOp>(binary<kernel::EqualOp>(lhs, lhs, true),
                                     binary<kernel::EqualOp>(rhs, rhs, true));
    if (predicate == P::ORD)
      return ordered;
    if (predicate == P::ONE)
      return binary<kernel::BitwiseAndOp>(base, ordered);
    Value unordered =
        binary<kernel::BitwiseXorOp>(ordered, constant(ordered, 1));
    if (predicate == P::UNO)
      return unordered;
    return binary<kernel::BitwiseOrOp>(base, unordered);
  }

private:
  Value less(Value lhs, Value rhs, bool inclusive) {
    return inclusive ? binary<kernel::LessEqualOp>(lhs, rhs, true)
                     : binary<kernel::LessOp>(lhs, rhs, true);
  }

  Value asUnsigned(Value input) {
    return bitcastToUnsigned(rewriter, loc, input);
  }

  ConversionPatternRewriter &rewriter;
  Location loc;
};

// Do not route integer extrema through SDK min/max: i32 comparisons need
// exact bitwise ordering, and signless types do not encode unsigned order.
template <typename ArithOp, arith::CmpIPredicate predicate>
struct IntegerMinMaxConverter : public OpConversionPattern<ArithOp> {
  using OpConversionPattern<ArithOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArithOp op, typename ArithOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto type = dyn_cast<RankedTensorType>(op.getType());
    if (!type || !type.hasStaticShape() ||
        type.getElementType().getIntOrFloatBitWidth() > 32)
      return rewriter.notifyMatchFailure(
          op, "expected static integers up to 32 bits");
    ComparisonBuilder builder(rewriter, op.getLoc());
    Value mask = builder.integer(predicate, adaptor.getLhs(), adaptor.getRhs(),
                                 op.getLhs(), op.getRhs(), op);
    rewriter.replaceOp(op, selectTensor(rewriter, op.getLoc(), mask,
                                        adaptor.getLhs(), adaptor.getRhs()));
    return success();
  }
};

static std::optional<APFloat> getSplatFloatConstant(Value value) {
  while (Operation *op = value.getDefiningOp()) {
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      if (auto attr = dyn_cast<FloatAttr>(c.getValue()))
        return attr.getValue();
      if (auto dense = dyn_cast<DenseFPElementsAttr>(c.getValue());
          dense && dense.isSplat())
        return dense.getSplatValue<APFloat>();
      return std::nullopt;
    }
    if (isa<triton::SplatOp, triton::BroadcastOp, triton::ExpandDimsOp,
            triton::ReshapeOp, triton::TransOp, tensor::ExpandShapeOp,
            tensor::CollapseShapeOp, linalg::BroadcastOp, linalg::TransposeOp,
            linalg::FillOp>(op)) {
      value = op->getOperand(0);
      continue;
    }
    return std::nullopt;
  }
  return std::nullopt;
}

// Strength-reduce constant power-of-2 i32 division/remainder to a single
// logical shift or bitmask when exactness is guaranteed:
// - Signed divsi/remsi require proven lhs >= 0 and positive power-of-2 divisor
//   (truncating negative division rounds toward zero, unlike shift/mask).
// - Unsigned divui/remui hold across the full u32 domain, including 2^31.
template <typename ArithOp, bool isDiv, bool isSigned>
struct PowerOfTwoDivRemConverter : public OpConversionPattern<ArithOp> {
  using OpConversionPattern<ArithOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArithOp op, typename ArithOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto type = dyn_cast<RankedTensorType>(op.getType());
    if (!type || !type.hasStaticShape())
      return failure();
    auto element = dyn_cast<IntegerType>(type.getElementType());
    if (!element || element.getWidth() != 32)
      return failure();
    detail::SignedIndexBounds bounds(op);
    auto rhsBounds = bounds.get(op.getRhs());
    if (rhsBounds.lo != rhsBounds.hi)
      return failure();
    uint64_t divisor = static_cast<uint64_t>(rhsBounds.lo);
    if constexpr (isSigned) {
      if (rhsBounds.lo <= 1 || rhsBounds.lo > INT32_MAX)
        return failure();
      if (bounds.get(op.getLhs()).lo < 0)
        return failure();
    } else {
      divisor &= 0xffffffffULL;
      if (divisor <= 1)
        return failure();
    }
    if ((divisor & (divisor - 1)) != 0)
      return failure();
    unsigned shift = llvm::Log2_64(divisor);
    Location loc = op.getLoc();
    int32_t rhsConst =
        isDiv ? static_cast<int32_t>(shift) : static_cast<int32_t>(divisor - 1);
    Value rhsVal = rewriter.create<arith::ConstantOp>(
        loc, type,
        DenseElementsAttr::get(type,
                               rewriter.getIntegerAttr(element, rhsConst)));
    Value init = createEmptyTensor(rewriter, loc, type);
    if constexpr (isDiv) {
      rewriter.replaceOpWithNewOp<kernel::ShiftRightLogicalOp>(
          op, TypeRange{type}, ValueRange{adaptor.getLhs(), rhsVal},
          ValueRange{init});
    } else {
      rewriter.replaceOpWithNewOp<kernel::BitwiseAndOp>(
          op, TypeRange{type}, ValueRange{adaptor.getLhs(), rhsVal},
          ValueRange{init});
    }
    return success();
  }
};

// Explicit NaN selection distinguishes maximum/minimum from maxnum/minnum.
// Equal finite values differ in bits only for signed zero; AND chooses +0
// for maximum, OR chooses -0 for minimum. Keep that tie rule in integer bits
// so the SDK's fast-math C++ compilation cannot erase it. When a constant
// operand is provably non-NaN or cannot create a signed-zero tie, omit the
// redundant guards while preserving exact IEEE-754 semantics.
template <typename ArithOp, bool maximum, bool ignoreNaN>
struct FloatMinMaxConverter : public OpConversionPattern<ArithOp> {
  using OpConversionPattern<ArithOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ArithOp op, typename ArithOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto type = dyn_cast<RankedTensorType>(op.getType());
    if (!type || !type.hasStaticShape())
      return failure();
    Location loc = op.getLoc();
    Value lhs = adaptor.getLhs(), rhs = adaptor.getRhs();
    ComparisonBuilder builder(rewriter, loc);
    // Simplify constant operands without relaxing IEEE-754 semantics:
    // - A non-NaN constant skips its OEQ(c, c) orderedness guard.
    // - A non-zero constant cannot tie with +-0.0, skipping the bit-level tie
    // fix.
    // - +0.0 (for maximum) / -0.0 (for minimum) already wins the tie arm:
    //   on RHS, OGT/OLT is false on equal zeros and picks RHS;
    //   on LHS, OGE/OLE is true on equal zeros and picks LHS.
    auto lhsConst = getSplatFloatConstant(op.getLhs());
    auto rhsConst = getSplatFloatConstant(op.getRhs());
    bool lhsNonNaN = lhsConst && !lhsConst->isNaN();
    bool rhsNonNaN = rhsConst && !rhsConst->isNaN();
    bool rhsWinsZeroTie =
        rhsConst && rhsConst->isZero() &&
        (maximum ? !rhsConst->isNegative() : rhsConst->isNegative());
    bool lhsWinsZeroTie =
        lhsConst && lhsConst->isZero() &&
        (maximum ? !lhsConst->isNegative() : lhsConst->isNegative());
    bool needsZeroTieFix = !(lhsConst && !lhsConst->isZero()) &&
                           !(rhsConst && !rhsConst->isZero()) &&
                           !rhsWinsZeroTie && !lhsWinsZeroTie;
    auto choose = [&](Value mask, Value a, Value b) {
      return selectTensor(rewriter, loc, mask, a, b);
    };
    arith::CmpFPredicate orderPred =
        lhsWinsZeroTie
            ? (maximum ? arith::CmpFPredicate::OGE : arith::CmpFPredicate::OLE)
            : (maximum ? arith::CmpFPredicate::OGT : arith::CmpFPredicate::OLT);
    Value ordered = choose(builder.floating(orderPred, lhs, rhs), lhs, rhs);
    if (needsZeroTieFix) {
      auto bitsType = type.clone(rewriter.getIntegerType(
          type.getElementType().getIntOrFloatBitWidth()));
      Value lhsBits = bitcastTensor(rewriter, loc, lhs, bitsType);
      Value rhsBits = bitcastTensor(rewriter, loc, rhs, bitsType);
      Value tieBits =
          maximum
              ? builder.template binary<kernel::BitwiseAndOp>(lhsBits, rhsBits)
              : builder.template binary<kernel::BitwiseOrOp>(lhsBits, rhsBits);
      Value tie = bitcastTensor(rewriter, loc, tieBits, type);
      ordered = choose(builder.floating(arith::CmpFPredicate::OEQ, lhs, rhs),
                       tie, ordered);
    }
    Value result = ordered;
    if (!rhsNonNaN)
      result = choose(builder.floating(arith::CmpFPredicate::OEQ, rhs, rhs),
                      result, ignoreNaN ? lhs : rhs);
    if (!lhsNonNaN)
      result = choose(builder.floating(arith::CmpFPredicate::OEQ, lhs, lhs),
                      result, ignoreNaN ? rhs : lhs);
    rewriter.replaceOp(op, result);
    return success();
  }
};

template <typename CmpOp>
struct TensorCompareToKernelConverter : public OpConversionPattern<CmpOp> {
  using OpConversionPattern<CmpOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(CmpOp op, typename CmpOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto type = dyn_cast<RankedTensorType>(adaptor.getLhs().getType());
    if (!type || !type.hasStaticShape())
      return failure();
    ComparisonBuilder builder(rewriter, op.getLoc());
    Value result;
    if constexpr (std::is_same_v<CmpOp, arith::CmpIOp>) {
      auto element = dyn_cast<IntegerType>(type.getElementType());
      if (!element || element.getWidth() > 32)
        return rewriter.notifyMatchFailure(
            op, "EVAS integer comparisons require at most 32 bits");
      result = builder.integer(op.getPredicate(), adaptor.getLhs(),
                               adaptor.getRhs(), op.getLhs(), op.getRhs(), op);
    } else {
      result = builder.floating(op.getPredicate(), adaptor.getLhs(),
                                adaptor.getRhs());
    }
    rewriter.replaceOpWithNewOp<UnrealizedConversionCastOp>(op, op.getType(),
                                                            result);
    return success();
  }
};

tensor::EmptyOp createEmptyLike(PatternRewriter &rewriter, Location loc,
                                Value like) {
  auto type = cast<RankedTensorType>(like.getType());
  SmallVector<Value> dynamicSizes =
      tensor::createDynamicDimValues(rewriter, loc, like);
  return tensor::EmptyOp::create(rewriter, loc, type.getShape(),
                                 type.getElementType(), dynamicSizes);
}

class ExternElementwiseToNamedOpConverter
    : public OpConversionPattern<mlir::triton::ExternElementwiseOp> {
public:
  using OpConversionPattern<
      mlir::triton::ExternElementwiseOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::triton::ExternElementwiseOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto dstType = dyn_cast<RankedTensorType>(op.getType());
    if (!dstType || adaptor.getSrcs().empty())
      return failure();

    Location loc = op.getLoc();
    StringRef symbol = op.getSymbol();
    Value init = createEmptyLike(rewriter, loc, adaptor.getSrcs()[0]);
    auto replaceWith = [&](auto tag, ValueRange inputs,
                           ArrayRef<NamedAttribute> attrs = {}) {
      using OpT = decltype(tag);
      auto result = OpT::create(rewriter, loc, TypeRange{dstType}, inputs,
                                ValueRange{init}, attrs);
      rewriter.replaceOp(op, result.getResults());
      return success();
    };

    if (symbol == "__evas_pow_f32" && adaptor.getSrcs().size() == 2)
      return replaceWith(linalg::PowFOp{}, adaptor.getSrcs());
    if (adaptor.getSrcs().size() != 1)
      return failure();

    Value src = adaptor.getSrcs()[0];
    if (symbol == "__evas_tan_f32")
      return replaceWith(kernel::TanOp{}, ValueRange{src});
    if (symbol == "__evas_asin_f32")
      return replaceWith(kernel::ArcSinOp{}, ValueRange{src});
    if (symbol == "__evas_log10_f32")
      return replaceWith(kernel::Log10Op{}, ValueRange{src});
    if (symbol == "__evas_sigmoid_f32" || symbol == "__evas_sigmoid_f16" ||
        symbol == "__evas_sigmoid_bf16") {
      Type elem = dstType.getElementType();
      if (src.getType() != dstType ||
          (symbol == "__evas_sigmoid_f32" && !elem.isF32()) ||
          (symbol == "__evas_sigmoid_f16" && !elem.isF16()) ||
          (symbol == "__evas_sigmoid_bf16" && !elem.isBF16()))
        return failure();
      return replaceWith(kernel::SigmoidOp{}, ValueRange{src});
    }
    bool geluNone = symbol == "__evas_gelu_none_f32" ||
                    symbol == "__evas_gelu_none_f16" ||
                    symbol == "__evas_gelu_none_bf16";
    bool geluTanh = symbol == "__evas_gelu_tanh_f32" ||
                    symbol == "__evas_gelu_tanh_f16" ||
                    symbol == "__evas_gelu_tanh_bf16";
    if (geluNone || geluTanh) {
      NamedAttribute approximation = rewriter.getNamedAttr(
          "approx_algo",
          kernel::GeluApproxAlgoAttr::get(
              rewriter.getContext(), geluNone ? kernel::GeluApproxAlgo::NONE
                                              : kernel::GeluApproxAlgo::TANH));
      return replaceWith(kernel::GeluOp{}, ValueRange{src}, approximation);
    }
    if (symbol == "__evas_tanh_f32")
      return replaceWith(linalg::TanhOp{}, ValueRange{src},
                         linalg::getPrunedAttributeList(op));
    if (symbol == "__evas_relu_f32" || symbol == "__evas_relu_f16" ||
        symbol == "__evas_relu_bf16" || symbol == "__evas_relu_i8" ||
        symbol == "__evas_relu_i32") {
      Value zero = rewriter.create<arith::ConstantOp>(
          loc, dstType.getElementType(),
          rewriter.getZeroAttr(dstType.getElementType()));
      Value zeroFill = createFilledTensor(rewriter, loc, dstType, zero);
      return replaceWith(linalg::MaxOp{}, ValueRange{src, zeroFill},
                         linalg::getPrunedAttributeList(op));
    }
    if (symbol == "__evas_rsqrt_f32" || symbol == "__evas_rsqrt_f16" ||
        symbol == "__evas_rsqrt_bf16")
      return replaceWith(linalg::RsqrtOp{}, ValueRange{src},
                         linalg::getPrunedAttributeList(op));

    return failure();
  }
};

struct MakeRangeToKernelConverter
    : public OpConversionPattern<triton::MakeRangeOp> {
  using OpConversionPattern<triton::MakeRangeOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::MakeRangeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto tensorType = cast<RankedTensorType>(op.getResult().getType());

    if (tensorType.getRank() != 1 ||
        tensorType.getElementType().getIntOrFloatBitWidth() != 32)
      return rewriter.notifyMatchFailure(
          op, "make range can only return 1D int32 tensor");

    Value startVal = arith::ConstantOp::create(
        rewriter, loc, rewriter.getI32IntegerAttr(op.getStart()));
    Value stepVal =
        arith::ConstantOp::create(rewriter, loc, rewriter.getI32IntegerAttr(1));
    Value outputTensor = createEmptyTensor(rewriter, loc, tensorType);
    auto rangeOp = kernel::RangeOp::create(rewriter, loc, TypeRange{tensorType},
                                           ValueRange{startVal, stepVal},
                                           ValueRange{outputTensor});

    rewriter.replaceOp(op, rangeOp.getResults());
    return success();
  }
};

/// tt.reduce tagged `evas.reduce_kind = "argmax"` or `"argmin"` (set by
/// language/evas/libdevice.py) → the matching kernel arg-index operation.
// A native arg-index op returns positions, not arbitrary user-supplied index
// values. Only recognize the zero-based index construction used by libdevice.
static bool isAxisIndex(Value value, int64_t axis) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || axis < 0 || axis >= type.getRank())
    return false;
  // Canonicalization folds arange(0, 1), including its broadcasts, to zero.
  // Zero is a positional index only when this reduction axis has extent one.
  if (type.getDimSize(axis) == 1) {
    if (auto constant = value.getDefiningOp<arith::ConstantOp>())
      if (auto elements = dyn_cast<DenseIntElementsAttr>(constant.getValue());
          elements && elements.isSplat() &&
          elements.getSplatValue<APInt>().isZero())
        return true;
  }
  if (auto range = value.getDefiningOp<triton::MakeRangeOp>())
    return axis == 0 && range.getStart() == 0;
  if (auto broadcast = value.getDefiningOp<triton::BroadcastOp>()) {
    auto sourceType = cast<RankedTensorType>(broadcast.getSrc().getType());
    auto resultType = cast<RankedTensorType>(value.getType());
    return sourceType.getDimSize(axis) == resultType.getDimSize(axis) &&
           isAxisIndex(broadcast.getSrc(), axis);
  }
  if (auto expand = value.getDefiningOp<triton::ExpandDimsOp>())
    return axis != expand.getAxis() &&
           isAxisIndex(expand.getSrc(), axis - (axis > expand.getAxis()));
  if (auto expand = value.getDefiningOp<tensor::ExpandShapeOp>()) {
    for (auto [sourceAxis, group] :
         llvm::enumerate(expand.getReassociationIndices())) {
      if (!llvm::is_contained(group, axis))
        continue;
      if (llvm::any_of(group, [&](int64_t dim) {
            return dim != axis && type.getDimSize(dim) != 1;
          }))
        return false;
      return isAxisIndex(expand.getSrc(), sourceAxis);
    }
  }
  return false;
}

static bool matchesValueCompare(Value condition, Value lhs, Value rhs,
                                bool maximum, bool equal = false) {
  if (auto cmp = condition.getDefiningOp<arith::CmpFOp>()) {
    auto predicate = equal     ? arith::CmpFPredicate::OEQ
                     : maximum ? arith::CmpFPredicate::OGT
                               : arith::CmpFPredicate::OLT;
    return cmp.getLhs() == lhs && cmp.getRhs() == rhs &&
           cmp.getPredicate() == predicate;
  }
  if (auto cmp = condition.getDefiningOp<arith::CmpIOp>()) {
    auto predicate = equal     ? arith::CmpIPredicate::eq
                     : maximum ? arith::CmpIPredicate::sgt
                               : arith::CmpIPredicate::slt;
    return cmp.getLhs() == lhs && cmp.getRhs() == rhs &&
           cmp.getPredicate() == predicate;
  }
  return false;
}

static bool isArgIndexCombiner(triton::ReduceOp op, bool maximum) {
  Block *body = op.getBody();
  if (body->getNumArguments() != 4 ||
      !llvm::all_of(body->without_terminator(), [](Operation &nested) {
        return isMemoryEffectFree(&nested);
      }))
    return false;
  auto returned = dyn_cast<triton::ReduceReturnOp>(body->getTerminator());
  if (!returned || returned.getNumOperands() != 2)
    return false;
  auto values = returned.getOperand(0).getDefiningOp<arith::SelectOp>();
  auto indices = returned.getOperand(1).getDefiningOp<arith::SelectOp>();
  Value lhs = body->getArgument(0), leftIndex = body->getArgument(1);
  Value rhs = body->getArgument(2), rightIndex = body->getArgument(3);
  if (!values || !indices || values.getCondition() != indices.getCondition() ||
      values.getTrueValue() != lhs || values.getFalseValue() != rhs ||
      indices.getTrueValue() != leftIndex ||
      indices.getFalseValue() != rightIndex)
    return false;
  auto condition = values.getCondition().getDefiningOp<arith::OrIOp>();
  if (!condition)
    return false;
  for (auto [comparison, tie] :
       {std::pair{condition.getLhs(), condition.getRhs()},
        std::pair{condition.getRhs(), condition.getLhs()}}) {
    auto both = tie.getDefiningOp<arith::AndIOp>();
    if (!both || !matchesValueCompare(comparison, lhs, rhs, maximum))
      continue;
    for (auto [equal, index] : {std::pair{both.getLhs(), both.getRhs()},
                                std::pair{both.getRhs(), both.getLhs()}}) {
      auto less = index.getDefiningOp<arith::CmpIOp>();
      if (less && less.getPredicate() == arith::CmpIPredicate::slt &&
          less.getLhs() == leftIndex && less.getRhs() == rightIndex &&
          matchesValueCompare(equal, lhs, rhs, maximum, true))
        return true;
    }
  }
  return false;
}

static LogicalResult verifyArgIndex(triton::ReduceOp op) {
  Attribute annotation = op->getAttr("evas.reduce_kind");
  if (!annotation)
    return success();
  auto kind = dyn_cast<StringAttr>(annotation);
  if (!kind || (kind != "argmax" && kind != "argmin"))
    return op.emitOpError("evas.reduce_kind must be argmax or argmin");
  if (op.getNumOperands() != 2 || op.getNumResults() != 2)
    return op.emitOpError(
        "EVAS arg-index reduction requires two operands and two results");
  if (!op->getResult(0).use_empty())
    return op.emitOpError(
        "EVAS arg-index reduction requires an unused value result");
  if (!getElementTypeOrSelf(op->getResult(1).getType()).isInteger(32))
    return op.emitOpError("EVAS arg-index reduction requires i32 indices");
  if (!isAxisIndex(op.getOperand(1), op.getAxis()))
    return op.emitOpError(
        "EVAS arg-index reduction requires zero-based axis indices");
  if (!isArgIndexCombiner(op, kind == "argmax"))
    return op.emitOpError("EVAS arg-index reduction requires the matching "
                          "tie-break-left combiner");
  return success();
}

/// tt.reduce tagged `evas.reduce_kind = "argmax"` or `"argmin"` (set by
/// language/evas/libdevice.py) to kernel.arg{max,min}.
/// The validated-unused value result gets a DCE-removable placeholder.
class ArgIndexReduceToKernelConverter
    : public OpConversionPattern<mlir::triton::ReduceOp> {
public:
  using OpConversionPattern<mlir::triton::ReduceOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::triton::ReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto kind = op->getAttrOfType<StringAttr>("evas.reduce_kind");
    bool isArgmax = kind && kind.getValue() == "argmax";
    bool isArgmin = kind && kind.getValue() == "argmin";
    if ((!isArgmax && !isArgmin) || op.getNumResults() != 2 ||
        op.getNumOperands() != 2 || !op->getResult(0).use_empty())
      return failure();

    auto indexType = dyn_cast<RankedTensorType>(op->getResult(1).getType());
    auto inputType =
        dyn_cast<RankedTensorType>(adaptor.getOperands()[0].getType());
    if (!indexType || !inputType)
      return rewriter.notifyMatchFailure(op, "expected ranked tensor operands");

    Location loc = op.getLoc();

    Value argInput = adaptor.getOperands()[0];
    int64_t argAxis = static_cast<int64_t>(op.getAxis());

    // LegalizeTritonOps pads rank-1 reduces to (N, 1). EvoFC only picks the
    // wide (UI32) arg{max,min}_vs ABI for a genuine rank-1 input; (N, 1) falls
    // back to the dimh ABI, whose UI16 stride overflows past N=65535. Undo the
    // padding.
    if (inputType.getRank() == 2 && argAxis == 0 &&
        inputType.getDimSize(1) == 1) {
      auto collapsedType = RankedTensorType::get({inputType.getDimSize(0)},
                                                 inputType.getElementType());
      argInput = tensor::CollapseShapeOp::create(
          rewriter, loc, collapsedType, argInput,
          SmallVector<ReassociationIndices>{{0, 1}});
    }

    // EvoFC's VISA arg-index operations require an unsigned index buffer;
    // signless i32 fails their output type check.
    auto indexElemType = indexType.getElementType();
    auto argIndexType = isa<IntegerType>(indexElemType) &&
                                !cast<IntegerType>(indexElemType).isUnsigned()
                            ? toUnsignedTensorType(indexType)
                            : indexType;
    Value init = createEmptyTensor(rewriter, loc, argIndexType);
    auto axisAttr = rewriter.getDenseI64ArrayAttr({argAxis});
    Value argResult =
        isArgmax
            ? kernel::ArgmaxOp::create(rewriter, loc, TypeRange{argIndexType},
                                       argInput, init, axisAttr)
                  .getResult()[0]
            : kernel::ArgminOp::create(rewriter, loc, TypeRange{argIndexType},
                                       argInput, init, axisAttr)
                  .getResult()[0];

    // Placeholder for the unused value result; DCE removes it.
    Value deadValue;
    if (auto valueType = dyn_cast<RankedTensorType>(op->getResult(0).getType()))
      deadValue = createEmptyTensor(rewriter, loc, valueType);
    else
      deadValue = arith::ConstantOp::create(
          rewriter, loc, op->getResult(0).getType(),
          rewriter.getZeroAttr(op->getResult(0).getType()));

    if (argIndexType != indexType) {
      // arith.bitcast rejects non-signless operands; kernel.cast has no such
      // restriction and converts back to the type the kernel expects.
      Value castInit = createEmptyTensor(rewriter, loc, indexType);
      argResult = kernel::CastOp::create(rewriter, loc, TypeRange{indexType},
                                         argResult, castInit)
                      .getResult()[0];
    }

    rewriter.replaceOp(op, ValueRange{deadValue, argResult});
    return success();
  }
};

// Legalize EVAS TopK directly to the SDK's unsigned index representation.
struct TopkToKernelConverter : public OpConversionPattern<TopkOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(TopkOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto values = op.getValues().getType(), indices = op.getIndices().getType();
    unsigned width = values.getElementTypeBitWidth();
    int64_t axis = op.getDimensionAttr().getInt();
    int64_t extent = op.getInput().getType().getDimSize(axis);
    if (!llvm::isUIntN(width, extent - 1))
      return op.emitOpError("SDK TopK index width ")
             << width << " cannot represent the input axis of " << extent
             << " elements";
    Location loc = op.getLoc();
    auto unsignedIndices = indices.clone(rewriter.getIntegerType(width, false));
    Value valueInit = createEmptyTensor(rewriter, loc, values);
    Value indexInit = createEmptyTensor(rewriter, loc, unsignedIndices);
    auto topk = kernel::TopkOp::create(
        rewriter, loc, TypeRange{values, unsignedIndices}, adaptor.getInput(),
        valueInit, indexInit, op.getKAttr(), op.getDimensionAttr(),
        op.getLargestAttr());
    Value castInit = createEmptyTensor(rewriter, loc, indices);
    auto cast = kernel::CastOp::create(rewriter, loc, TypeRange{indices},
                                       topk.getResult()[1], castInit);
    rewriter.replaceOp(op,
                       ValueRange{topk.getResult()[0], cast.getResult()[0]});
    return success();
  }
};

/// ttx.cumsum to kernel.cumsum
class CumsumToKernelConverter : public OpConversionPattern<ttx::CumSumOp> {
public:
  using OpConversionPattern<ttx::CumSumOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ttx::CumSumOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    int64_t cumsumAxis = static_cast<int64_t>(op.getAxis());
    auto outputType = dyn_cast<RankedTensorType>(op->getResult(0).getType());

    if (outputType && outputType.getElementType().isInteger(32)) {
      // Every prefix sum along an axis of length `extent` with elements in
      // [lo, hi] lies in [-extent * max(0, -lo), extent * max(0, hi)]. When
      // both extremes stay within [-2^24, 2^24] (e.g. 0/1 mask scans), the
      // SDK's fp32-backed single kernel.cumsum is exact; skip the 4-byte split.
      if (outputType.hasStaticShape()) {
        detail::SignedIndexBounds bounds(op);
        auto range = bounds.get(op.getOperand(0));
        int64_t extent = outputType.getDimSize(cumsumAxis);
        constexpr __int128 kExactFp32Max = __int128{1} << 24;
        __int128 maxPos = range.hi > 0 ? __int128(range.hi) : 0;
        __int128 maxNeg = range.lo < 0 ? -__int128(range.lo) : 0;
        if (extent > 0 && __int128(extent) * maxPos <= kExactFp32Max &&
            __int128(extent) * maxNeg <= kExactFp32Max) {
          auto kernelOp = rewriter.create<kernel::CumsumOp>(
              op.getLoc(), outputType, adaptor.getOperands()[0],
              adaptor.getOperands()[1], cumsumAxis);
          rewriter.replaceOp(op, kernelOp.getResults());
          return success();
        }
      }
      // The SDK's i32 scan accumulates through fp32 and loses low bits above
      // 2**24. Scan the four bytes separately; each sum remains exact for
      // axes up to 65536 elements. Reassemble carries with integer operations.
      constexpr auto chunkBits = triton::evas::limits::kI32CumsumChunkBits;
      constexpr int64_t chunkMask = (int64_t{1} << chunkBits) - 1;
      if (!outputType.hasStaticShape() ||
          outputType.getDimSize(cumsumAxis) >
              triton::evas::limits::kMaxExactI32CumsumElements)
        return rewriter.notifyMatchFailure(
            op,
            "EVAS exact i32 cumsum needs an axis of at most 65536 elements");
      Location loc = op.getLoc();
      auto constant = [&](int64_t value) -> Value {
        auto attr = rewriter.getIntegerAttr(outputType.getElementType(), value);
        return rewriter.create<arith::ConstantOp>(
            loc, outputType, DenseElementsAttr::get(outputType, attr));
      };
      Value source = adaptor.getOperands()[0];
      Value zero = constant(0), chunkWidth = constant(chunkBits),
            mask = constant(chunkMask);
      Value result = zero, carry = zero;
      for (int64_t shift = 0; shift < outputType.getElementTypeBitWidth();
           shift += chunkBits) {
        Value amount = constant(shift);
        Value byte = rewriter.create<arith::ShRUIOp>(loc, source, amount);
        byte = rewriter.create<arith::AndIOp>(loc, byte, mask);
        Value init = createEmptyTensor(rewriter, loc, outputType);
        Value scanned = rewriter
                            .create<kernel::CumsumOp>(loc, outputType, byte,
                                                      init, cumsumAxis)
                            ->getResult(0);
        Value total = rewriter.create<arith::AddIOp>(loc, scanned, carry);
        Value part = rewriter.create<arith::AndIOp>(loc, total, mask);
        part = rewriter.create<arith::ShLIOp>(loc, part, amount);
        result = rewriter.create<arith::OrIOp>(loc, result, part);
        carry = rewriter.create<arith::ShRUIOp>(loc, total, chunkWidth);
      }
      rewriter.replaceOp(op, result);
      return success();
    }

    auto kernelOp = rewriter.create<kernel::CumsumOp>(
        op.getLoc(), outputType, adaptor.getOperands()[0],
        adaptor.getOperands()[1], cumsumAxis);

    rewriter.replaceOp(op, kernelOp.getResults());
    return success();
  }
};

// Lower rank-1 axis=0 tensor tt.gather to kernel.take.
class TritonGatherToKernelTakeConverter
    : public OpConversionPattern<mlir::triton::GatherOp> {
public:
  using OpConversionPattern<mlir::triton::GatherOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::triton::GatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    auto srcTy = dyn_cast<RankedTensorType>(adaptor.getSrc().getType());
    auto idxTy = dyn_cast<RankedTensorType>(adaptor.getIndices().getType());
    auto resTy = dyn_cast<RankedTensorType>(op.getType());
    if (!srcTy || !idxTy || !resTy)
      return failure();
    if (!srcTy.hasStaticShape() || !idxTy.hasStaticShape() ||
        !resTy.hasStaticShape())
      return rewriter.notifyMatchFailure(op, "tt.gather needs static shapes");
    // Restrict to rank-1 axis=0; ND kernel.take uses a different indices
    // layout than tt.gather.
    if (srcTy.getRank() != 1 || idxTy.getRank() != 1 || resTy.getRank() != 1 ||
        op.getAxis() != 0)
      return rewriter.notifyMatchFailure(
          op, "tt.gather -> kernel.take only supports rank-1 axis=0");

    Location loc = op.getLoc();
    Value outInit = createEmptyTensor(rewriter, loc, resTy);
    Value tmp = createEmptyTensor(rewriter, loc, idxTy);
    auto take = rewriter.create<kernel::TakeOp>(
        loc, resTy, adaptor.getSrc(), adaptor.getIndices(), outInit, tmp,
        /*dimension=*/int64_t(0));
    rewriter.replaceOp(op, take.getResults());
    return success();
  }
};

// FLIR's transpose converter handles matrices only. Hadamard butterflies
// transpose rank-three tensors; keep their permutation and element type
// explicit without changing the arithmetic or its intermediate rounding.
class TensorTransposeToLinalgConverter
    : public OpConversionPattern<mlir::triton::TransOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::triton::TransOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType = cast<RankedTensorType>(op.getType());
    if (resultType.getRank() == 2)
      return failure();

    SmallVector<int64_t> permutation(op.getOrder().begin(),
                                     op.getOrder().end());
    auto sourceSizes =
        tensor::getMixedSizes(rewriter, op.getLoc(), adaptor.getSrc());
    SmallVector<OpFoldResult> resultSizes;
    for (int64_t axis : permutation)
      resultSizes.push_back(sourceSizes[axis]);
    auto init = rewriter.create<tensor::EmptyOp>(op.getLoc(), resultSizes,
                                                 resultType.getElementType());
    rewriter.replaceOpWithNewOp<linalg::TransposeOp>(
        op, adaptor.getSrc(), init.getResult(), permutation);
    return success();
  }
};

void populateTritonComputeToNamedOpsPatterns(RewritePatternSet &patterns) {
  patterns.add<TensorTransposeToLinalgConverter>(patterns.getContext(),
                                                 PatternBenefit(10));
  patterns.add<ArgIndexReduceToKernelConverter>(patterns.getContext(),
                                                PatternBenefit(10));
  patterns.add<
      ElementwiseToNamedOpConverter<arith::AddFOp, linalg::AddOp>,
      ElementwiseToNamedOpConverter<arith::AddIOp, linalg::AddOp>,
      ElementwiseToNamedOpConverter<arith::AndIOp, kernel::BitwiseAndOp>,
      ElementwiseToNamedOpConverter<arith::XOrIOp, kernel::BitwiseXorOp>,
      ElementwiseToNamedOpConverter<arith::ShLIOp, kernel::ShiftLeftOp>,
      ElementwiseToNamedOpConverter<arith::ShRSIOp,
                                    kernel::ShiftRightArithmeticOp>,
      ElementwiseToNamedOpConverter<arith::ShRUIOp,
                                    kernel::ShiftRightLogicalOp>,
      TensorBitcastToKernelConverter<arith::BitcastOp>,
      TensorBitcastToKernelConverter<mlir::triton::BitcastOp>,
      ElementwiseToNamedOpConverter<arith::SubFOp, linalg::SubOp>,
      ElementwiseToNamedOpConverter<arith::SubIOp, linalg::SubOp>,
      ElementwiseToNamedOpConverter<arith::MulFOp, linalg::MulOp>,
      ElementwiseToNamedOpConverter<arith::MulIOp, linalg::MulOp>,
      ElementwiseToNamedOpConverter<arith::DivFOp, linalg::DivOp>,
      ElementwiseToNamedOpConverter<arith::DivSIOp, kernel::TruncdivOp>,
      UnsignedBinaryToKernelConverter<arith::DivUIOp, kernel::TruncdivOp>,
      FloatMinMaxConverter<arith::MaximumFOp, true, false>,
      FloatMinMaxConverter<arith::MaxNumFOp, true, true>,
      IntegerMinMaxConverter<arith::MaxSIOp, arith::CmpIPredicate::sgt>,
      IntegerMinMaxConverter<arith::MaxUIOp, arith::CmpIPredicate::ugt>,
      FloatMinMaxConverter<arith::MinimumFOp, false, false>,
      FloatMinMaxConverter<arith::MinNumFOp, false, true>,
      IntegerMinMaxConverter<arith::MinSIOp, arith::CmpIPredicate::slt>,
      IntegerMinMaxConverter<arith::MinUIOp, arith::CmpIPredicate::ult>,
      FmaToMaccConverter,
      ElementwiseToNamedOpConverter<math::AbsFOp, linalg::AbsOp>,
      ElementwiseToNamedOpConverter<math::AbsIOp, linalg::AbsOp>,
      ElementwiseToNamedOpConverter<math::ExpOp, linalg::ExpOp>,
      ElementwiseToNamedOpConverter<math::Exp2Op, kernel::Exp2Op>,
      ElementwiseToNamedOpConverter<math::SinOp, kernel::SinOp>,
      ElementwiseToNamedOpConverter<math::CosOp, kernel::CosOp>,
      ElementwiseToNamedOpConverter<math::ErfOp, linalg::ErfOp>,
      ElementwiseToNamedOpConverter<math::PowFOp, linalg::PowFOp>,
      ElementwiseToNamedOpConverter<math::LogOp, linalg::LogOp>,
      ElementwiseToNamedOpConverter<math::Log2Op, kernel::Log2Op>,
      ElementwiseToNamedOpConverter<math::SqrtOp, linalg::SqrtOp>,
      ElementwiseToNamedOpConverter<math::RsqrtOp, linalg::RsqrtOp>,
      ElementwiseToNamedOpConverter<math::FloorOp, linalg::FloorOp>,
      ElementwiseToNamedOpConverter<math::CeilOp, linalg::CeilOp>,
      ElementwiseToNamedOpConverter<arith::RemSIOp, kernel::ModOp>,
      UnsignedBinaryToKernelConverter<arith::RemUIOp, kernel::ModOp>,
      TensorCastToKernelConverter<arith::ExtSIOp>,
      TensorCastToKernelConverter<arith::ExtUIOp>,
      TensorCastToKernelConverter<arith::TruncIOp>,
      TensorCastToKernelConverter<arith::ExtFOp>,
      TensorCastToKernelConverter<arith::TruncFOp>,
      TensorCastToKernelConverter<arith::SIToFPOp>,
      TensorCastToKernelConverter<arith::UIToFPOp>,
      TensorCastToKernelConverter<arith::FPToSIOp>,
      TensorCastToKernelConverter<arith::FPToUIOp>, LocalI32ExtractConverter,
      TensorSelectToKernelWhereConverter, TritonGatherToKernelTakeConverter,
      TensorCompareToKernelConverter<arith::CmpIOp>,
      TensorCompareToKernelConverter<arith::CmpFOp>,
      ExternElementwiseToNamedOpConverter, MakeRangeToKernelConverter,
      TopkToKernelConverter>(patterns.getContext(), PatternBenefit(2));
  patterns.add<PowerOfTwoDivRemConverter<arith::DivSIOp, /*isDiv=*/true,
                                         /*isSigned=*/true>,
               PowerOfTwoDivRemConverter<arith::RemSIOp, /*isDiv=*/false,
                                         /*isSigned=*/true>,
               PowerOfTwoDivRemConverter<arith::DivUIOp, /*isDiv=*/true,
                                         /*isSigned=*/false>,
               PowerOfTwoDivRemConverter<arith::RemUIOp, /*isDiv=*/false,
                                         /*isSigned=*/false>>(
      patterns.getContext(), PatternBenefit(4));
  patterns.add<IntegerOrToKernelConverter>(patterns.getContext(),
                                           PatternBenefit(3));
  patterns
      .add<CumsumToKernelConverter, TritonBroadcastToLinalgBroadcastConverter>(
          patterns.getContext(), PatternBenefit(3));
}

// Split affine signed i64 gather/scatter offsets (`splat(base_i64) +
// extsi(delta_i32)` or `extsi(delta_i32)`) before compute lowering converts
// tensor arithmetic to Linalg/Kernel ops. Moving `base_i64` onto the scalar
// pointer via `tt.addptr` preserves exact 64-bit base addressing while keeping
// the per-lane index tensor in non-negative i32 for TE gather/scatter.
struct MatchedScalarSplatI64 {
  Value scalarI64;
  Value scalarI32;
  std::optional<int64_t> constant;

  explicit operator bool() const {
    return scalarI64 || scalarI32 || constant.has_value();
  }

  bool isZero() const { return constant.has_value() && *constant == 0; }

  detail::SignedBounds bounds(detail::SignedIndexBounds &proof) const {
    if (constant.has_value())
      return {*constant, *constant};
    if (scalarI32)
      return proof.get(scalarI32);
    return proof.get(scalarI64);
  }

  Value materialize(OpBuilder &builder, Location loc) const {
    if (scalarI64)
      return scalarI64;
    if (scalarI32)
      return arith::ExtSIOp::create(builder, loc, builder.getI64Type(),
                                    scalarI32);
    return arith::ConstantOp::create(builder, loc,
                                     builder.getI64IntegerAttr(*constant));
  }
};

static MatchedScalarSplatI64 matchScalarSplatI64(Value value) {
  auto tensor = dyn_cast<RankedTensorType>(value.getType());
  if (!tensor || !tensor.hasStaticShape() ||
      !tensor.getElementType().isSignlessInteger(64))
    return {};
  Attribute attr;
  if (matchPattern(value, m_Constant(&attr))) {
    if (auto dense = dyn_cast<DenseIntElementsAttr>(attr);
        dense && dense.isSplat())
      return {{}, {}, dense.getSplatValue<APInt>().getSExtValue()};
  }
  Value cur = value;
  bool fromExtSI = false;
  while (Operation *def = cur.getDefiningOp()) {
    if (isa<triton::BroadcastOp, triton::ExpandDimsOp, triton::ReshapeOp,
            triton::TransOp>(def)) {
      cur = def->getOperand(0);
      continue;
    }
    if (auto splat = dyn_cast<triton::SplatOp>(def)) {
      Value src = splat.getSrc();
      if (matchPattern(src, m_Constant(&attr))) {
        if (auto intAttr = dyn_cast<IntegerAttr>(attr);
            intAttr && intAttr.getValue().getBitWidth() <= 64)
          return {{}, {}, intAttr.getValue().getSExtValue()};
      }
      if (fromExtSI && src.getType().isSignlessInteger(32))
        return {{}, src, std::nullopt};
      if (!fromExtSI && src.getType().isSignlessInteger(64))
        return {src, {}, std::nullopt};
      return {};
    }
    if (!fromExtSI) {
      if (auto ext = dyn_cast<arith::ExtSIOp>(def)) {
        auto srcTy = dyn_cast<RankedTensorType>(ext.getIn().getType());
        if (srcTy && srcTy.getElementType().isSignlessInteger(32)) {
          fromExtSI = true;
          cur = ext.getIn();
          if (matchPattern(cur, m_Constant(&attr))) {
            if (auto dense = dyn_cast<DenseIntElementsAttr>(attr);
                dense && dense.isSplat())
              return {{}, {}, dense.getSplatValue<APInt>().getSExtValue()};
          }
          continue;
        }
      }
    }
    break;
  }
  return {};
}

static Value matchExtSI32Tensor(Value v) {
  auto ext = v.getDefiningOp<arith::ExtSIOp>();
  if (!ext)
    return {};
  auto srcTy = dyn_cast<RankedTensorType>(ext.getIn().getType());
  if (!srcTy || !srcTy.hasStaticShape() ||
      !srcTy.getElementType().isSignlessInteger(32))
    return {};
  return ext.getIn();
}

// Match a scaled affine linear term `(splat(base) + extsi(delta)) * splat(s)`,
// `extsi(delta) * splat(s)`, `extsi(delta)`, or `splat(base)`.
struct ScaledAffineTerm {
  Value origValue;
  MatchedScalarSplatI64 base;
  Value laneI32;
  Value laneExtI64;
  MatchedScalarSplatI64 scale;
  Value scaleTensor;
  bool negated = false;
  bool flipBoundedLane = false;
  int64_t laneHi = 0;
};

static bool matchScaledAffineTerm(Value term, detail::SignedIndexBounds &proof,
                                  ScaledAffineTerm &out) {
  out = ScaledAffineTerm{};
  out.origValue = term;
  if (auto base = matchScalarSplatI64(term)) {
    out.base = base;
    return true;
  }
  if (Value lane = matchExtSI32Tensor(term)) {
    auto bounds = proof.get(lane);
    if (bounds.lo < 0)
      return false;
    out.laneI32 = lane;
    out.laneExtI64 = term;
    out.laneHi = bounds.hi;
    return true;
  }
  auto mul = term.getDefiningOp<arith::MulIOp>();
  if (!mul)
    return false;
  for (unsigned side = 0; side < 2; ++side) {
    Value scaleVal = mul->getOperand(side);
    Value factorVal = mul->getOperand(1 - side);
    auto scale = matchScalarSplatI64(scaleVal);
    if (!scale)
      continue;
    if (Value lane = matchExtSI32Tensor(factorVal)) {
      auto bounds = proof.get(lane);
      if (bounds.lo < 0)
        continue;
      out.laneI32 = lane;
      out.laneExtI64 = factorVal;
      out.scale = scale;
      out.scaleTensor = scaleVal;
      out.laneHi = bounds.hi;
      return true;
    }
    if (auto add = factorVal.getDefiningOp<arith::AddIOp>()) {
      for (unsigned addSide = 0; addSide < 2; ++addSide) {
        Value baseVal = add->getOperand(addSide);
        Value laneVal = add->getOperand(1 - addSide);
        Value lane = matchExtSI32Tensor(laneVal);
        if (!lane)
          continue;
        auto bounds = proof.get(lane);
        if (bounds.lo < 0)
          continue;
        auto base = matchScalarSplatI64(baseVal);
        if (!base)
          continue;
        out.base = base;
        out.laneI32 = lane;
        out.laneExtI64 = laneVal;
        out.scale = scale;
        out.scaleTensor = scaleVal;
        out.laneHi = bounds.hi;
        return true;
      }
    }
  }
  return false;
}

static void collectLinearTerms(Value value, bool negated,
                               SmallVectorImpl<std::pair<Value, bool>> &terms) {
  if (auto add = value.getDefiningOp<arith::AddIOp>()) {
    collectLinearTerms(add.getLhs(), negated, terms);
    collectLinearTerms(add.getRhs(), negated, terms);
    return;
  }
  if (auto sub = value.getDefiningOp<arith::SubIOp>()) {
    collectLinearTerms(sub.getLhs(), negated, terms);
    collectLinearTerms(sub.getRhs(), !negated, terms);
    return;
  }
  terms.push_back({value, negated});
}

// Hoist scalar 64-bit base terms from linear combinations of runtime-strided
// affine offsets (e.g., `row * a_s0 + col * a_s1` or `row * s0 - arange * s1`).
// Guard hoisting so every residual lane term stays non-negative for TE
// gather/scatter, while preserving exact 64-bit base addressing past 2^31.
static bool tryHoistScaledAffineOffset(Operation *op, Value ptr, Value offset,
                                       OpOperand *ptrOperand,
                                       OpOperand *offsetOperand,
                                       SmallVectorImpl<Operation *> &dead) {
  auto offsetTy = cast<RankedTensorType>(offset.getType());
  SmallVector<std::pair<Value, bool>> rawTerms;
  collectLinearTerms(offset, /*negated=*/false, rawTerms);
  if (rawTerms.empty())
    return false;

  detail::SignedIndexBounds proof(op);
  SmallVector<ScaledAffineTerm> terms;
  terms.reserve(rawTerms.size());
  bool hasNonZeroBase = false;
  bool hasLane = false;
  constexpr int64_t kMaxBoundedNegLane = 1 << 20;
  for (auto [raw, negated] : rawTerms) {
    ScaledAffineTerm parsed;
    if (!matchScaledAffineTerm(raw, proof, parsed))
      return false;
    parsed.negated = negated;
    if (parsed.negated && parsed.laneI32) {
      bool scaleCouldBePositive =
          !parsed.scale || parsed.scale.bounds(proof).hi > 0;
      if (parsed.laneHi >= 0 && parsed.laneHi <= kMaxBoundedNegLane &&
          scaleCouldBePositive) {
        parsed.flipBoundedLane = true;
      } else if (!parsed.scale || parsed.scale.bounds(proof).lo > 0) {
        // Subtracting an unbounded non-negative lane with positive scale can
        // make the residual offset negative after hoisting.
        return false;
      }
    }
    if (parsed.base && !parsed.base.isZero())
      hasNonZeroBase = true;
    if (parsed.laneI32)
      hasLane = true;
    terms.push_back(parsed);
  }
  if (!hasNonZeroBase || !hasLane)
    return false;

  OpBuilder builder(op);
  Location loc = op->getLoc();
  Value c0I64;
  auto getZeroI64 = [&]() -> Value {
    if (!c0I64)
      c0I64 =
          arith::ConstantOp::create(builder, loc, builder.getI64IntegerAttr(0));
    return c0I64;
  };
  Value c0I32;
  auto getZeroI32 = [&]() -> Value {
    if (!c0I32)
      c0I32 =
          arith::ConstantOp::create(builder, loc, builder.getI32IntegerAttr(0));
    return c0I32;
  };

  Value canHoist;
  llvm::SmallPtrSet<Value, 8> checkedGe0;
  llvm::SmallPtrSet<Value, 8> checkedLe0;
  for (const ScaledAffineTerm &term : terms) {
    if (!term.scale)
      continue;
    bool requireLe0 = term.negated && !term.flipBoundedLane;
    auto scaleBounds = term.scale.bounds(proof);
    if (requireLe0 ? (scaleBounds.hi <= 0) : (scaleBounds.lo >= 0))
      continue;
    Value checkKey =
        term.scale.scalarI32 ? term.scale.scalarI32 : term.scale.scalarI64;
    auto &seen = requireLe0 ? checkedLe0 : checkedGe0;
    if (checkKey && !seen.insert(checkKey).second)
      continue;
    auto pred =
        requireLe0 ? arith::CmpIPredicate::sle : arith::CmpIPredicate::sge;
    Value cond;
    if (term.scale.scalarI32)
      cond = arith::CmpIOp::create(builder, loc, pred, term.scale.scalarI32,
                                   getZeroI32());
    else
      cond = arith::CmpIOp::create(builder, loc, pred,
                                   term.scale.materialize(builder, loc),
                                   getZeroI64());
    canHoist =
        canHoist
            ? arith::AndIOp::create(builder, loc, canHoist, cond).getResult()
            : cond;
  }

  Value hoistBase;
  for (const ScaledAffineTerm &term : terms) {
    bool contributesBase = (term.base && !term.base.isZero()) ||
                           (term.flipBoundedLane && term.laneHi > 0);
    if (!contributesBase)
      continue;
    Value termBase;
    if (term.base && !term.base.isZero())
      termBase = term.base.materialize(builder, loc);
    if (term.flipBoundedLane && term.laneHi > 0) {
      Value hi64 = arith::ConstantOp::create(
          builder, loc, builder.getI64IntegerAttr(term.laneHi));
      termBase =
          termBase
              ? arith::AddIOp::create(builder, loc, termBase, hi64).getResult()
              : hi64;
    }
    if (term.scale) {
      Value scale64 = term.scale.materialize(builder, loc);
      termBase = arith::MulIOp::create(builder, loc, termBase, scale64);
    }
    if (term.negated) {
      hoistBase =
          hoistBase
              ? arith::SubIOp::create(builder, loc, hoistBase, termBase)
                    .getResult()
              : arith::SubIOp::create(builder, loc, getZeroI64(), termBase)
                    .getResult();
    } else {
      hoistBase = hoistBase
                      ? arith::AddIOp::create(builder, loc, hoistBase, termBase)
                            .getResult()
                      : termBase;
    }
  }
  if (!hoistBase)
    return false;
  if (canHoist)
    hoistBase = arith::SelectOp::create(builder, loc, canHoist, hoistBase,
                                        getZeroI64());

  Value residual;
  auto appendResidual = [&](Value piece, bool subtract) {
    if (!subtract) {
      residual =
          residual
              ? arith::AddIOp::create(builder, loc, residual, piece).getResult()
              : piece;
      return;
    }
    if (residual) {
      residual = arith::SubIOp::create(builder, loc, residual, piece);
      return;
    }
    Value zeroT = arith::ConstantOp::create(builder, loc, offsetTy,
                                            builder.getZeroAttr(offsetTy));
    residual = arith::SubIOp::create(builder, loc, zeroT, piece);
  };

  for (const ScaledAffineTerm &term : terms) {
    if (term.flipBoundedLane) {
      // Under canHoist: +(laneHi - lane) * scale >= 0.
      // When !canHoist: +(-base - lane) * scale = -(base + lane) * scale.
      Value hi64 = arith::ConstantOp::create(
          builder, loc, builder.getI64IntegerAttr(term.laneHi));
      Value biasScalar = hi64;
      if (canHoist) {
        Value negBase =
            (term.base && !term.base.isZero())
                ? arith::SubIOp::create(builder, loc, getZeroI64(),
                                        term.base.materialize(builder, loc))
                      .getResult()
                : getZeroI64();
        biasScalar =
            arith::SelectOp::create(builder, loc, canHoist, hi64, negBase);
      }
      Value biasT = triton::SplatOp::create(builder, loc, offsetTy, biasScalar);
      Value factor =
          arith::SubIOp::create(builder, loc, biasT, term.laneExtI64);
      Value piece = term.scale ? arith::MulIOp::create(builder, loc, factor,
                                                       term.scaleTensor)
                                     .getResult()
                               : factor;
      appendResidual(piece, /*subtract=*/false);
      continue;
    }
    if (!term.base || term.base.isZero()) {
      appendResidual(term.origValue, term.negated);
      continue;
    }
    if (!term.laneI32) {
      if (!canHoist)
        continue;
      Value remBase =
          arith::SelectOp::create(builder, loc, canHoist, getZeroI64(),
                                  term.base.materialize(builder, loc));
      Value piece = triton::SplatOp::create(builder, loc, offsetTy, remBase);
      appendResidual(piece, term.negated);
      continue;
    }
    Value factor = term.laneExtI64;
    if (canHoist) {
      Value remBase =
          arith::SelectOp::create(builder, loc, canHoist, getZeroI64(),
                                  term.base.materialize(builder, loc));
      Value remBaseT = triton::SplatOp::create(builder, loc, offsetTy, remBase);
      factor = arith::AddIOp::create(builder, loc, remBaseT, factor);
    }
    Value piece = term.scale ? arith::MulIOp::create(builder, loc, factor,
                                                     term.scaleTensor)
                                   .getResult()
                             : factor;
    appendResidual(piece, term.negated);
  }
  if (!residual)
    return false;

  Value shiftedPtr =
      triton::AddPtrOp::create(builder, loc, ptr.getType(), ptr, hoistBase);
  if (Operation *oldDef = offset.getDefiningOp())
    dead.push_back(oldDef);
  ptrOperand->assign(shiftedPtr);
  offsetOperand->assign(residual);
  return true;
}

static void eraseDeadOffsetOps(ArrayRef<Operation *> candidates) {
  SmallVector<Operation *> worklist;
  llvm::SmallPtrSet<Operation *, 32> queued;
  llvm::SmallPtrSet<Operation *, 32> erased;
  for (Operation *op : candidates) {
    if (op && queued.insert(op).second)
      worklist.push_back(op);
  }
  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val();
    queued.erase(op);
    if (erased.contains(op) || !op->use_empty() || !isMemoryEffectFree(op))
      continue;
    for (Value operand : op->getOperands())
      if (Operation *def = operand.getDefiningOp();
          def && !erased.contains(def) && queued.insert(def).second)
        worklist.push_back(def);
    erased.insert(op);
    op->erase();
  }
}

static void splitAffineGatherScatterOffsets(ModuleOp moduleOp) {
  SmallVector<Operation *> memoryOps;
  moduleOp.walk([&](Operation *op) {
    if (isa<tts::GatherOp, tts::ScatterOp>(op))
      memoryOps.push_back(op);
  });

  SmallVector<Operation *> deadCandidates;
  for (Operation *op : memoryOps) {
    Value ptr, offset;
    OpOperand *ptrOperand = nullptr;
    OpOperand *offsetOperand = nullptr;
    if (auto gather = dyn_cast<tts::GatherOp>(op)) {
      ptr = gather.getPtr();
      offset = gather.getOffset();
      ptrOperand = &gather.getPtrMutable();
      offsetOperand = &gather.getOffsetMutable();
    } else if (auto scatter = dyn_cast<tts::ScatterOp>(op)) {
      ptr = scatter.getPtr();
      offset = scatter.getOffset();
      ptrOperand = &scatter.getPtrMutable();
      offsetOperand = &scatter.getOffsetMutable();
    } else {
      continue;
    }

    auto offsetTy = dyn_cast<RankedTensorType>(offset.getType());
    if (!offsetTy || !offsetTy.hasStaticShape() ||
        !offsetTy.getElementType().isSignlessInteger(64))
      continue;

    // Direct signed i32 -> i64 extension: keep i32 indices without widening.
    if (Value lane = matchExtSI32Tensor(offset)) {
      if (Operation *def = offset.getDefiningOp())
        deadCandidates.push_back(def);
      offsetOperand->assign(lane);
      continue;
    }

    // Affine splat(base_i64) + extsi(delta_i32): hoist scalar base_i64 to
    // tt.addptr when delta_i32 is non-negative (or can be shifted non-negative
    // within signed i32), matching TE gather/scatter's unsigned byte offsets.
    bool splitDirect = false;
    if (auto add = offset.getDefiningOp<arith::AddIOp>()) {
      OpBuilder builder(op);
      Location loc = op->getLoc();
      for (unsigned side = 0; side < 2; ++side) {
        Value baseOp = add->getOperand(side);
        Value laneOp = add->getOperand(1 - side);
        Value delta = matchExtSI32Tensor(laneOp);
        if (!delta)
          continue;
        detail::SignedIndexBounds proof(op);
        auto deltaBounds = proof.get(delta);
        bool needsShift = deltaBounds.lo < 0;
        if (needsShift &&
            (deltaBounds.lo <= INT32_MIN ||
             __int128(deltaBounds.hi) - deltaBounds.lo > INT32_MAX))
          continue;
        auto matchedBase = matchScalarSplatI64(baseOp);
        if (!matchedBase)
          continue;
        Value baseScalar = matchedBase.materialize(builder, loc);
        if (needsShift) {
          Value shift64 = arith::ConstantOp::create(
              builder, loc, builder.getI64IntegerAttr(deltaBounds.lo));
          baseScalar = arith::AddIOp::create(builder, loc, baseScalar, shift64);
          auto deltaTy = cast<RankedTensorType>(delta.getType());
          Value shift32T = arith::ConstantOp::create(
              builder, loc, deltaTy,
              DenseElementsAttr::get(
                  deltaTy, builder.getI32IntegerAttr(
                               static_cast<int32_t>(deltaBounds.lo))));
          delta = arith::SubIOp::create(builder, loc, delta, shift32T);
        }
        Value shiftedPtr = triton::AddPtrOp::create(builder, loc, ptr.getType(),
                                                    ptr, baseScalar);
        deadCandidates.push_back(add);
        ptrOperand->assign(shiftedPtr);
        offsetOperand->assign(delta);
        splitDirect = true;
        break;
      }
    }
    if (splitDirect)
      continue;

    tryHoistScaledAffineOffset(op, ptr, offset, ptrOperand, offsetOperand,
                               deadCandidates);
  }
  eraseDeadOffsetOps(deadCandidates);
}

class TritonComputeToNamedOpsPass
    : public PassWrapper<TritonComputeToNamedOpsPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TritonComputeToNamedOpsPass)

  StringRef getArgument() const final { return "evas-triton-arith-to-linalg"; }
  StringRef getDescription() const final {
    return "Lower Triton tensor computation to named Linalg/Kernel operations "
           "and adapt the scalar/launch ABI";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<EvasDialect, func::FuncDialect, arith::ArithDialect,
                math::MathDialect, linalg::LinalgDialect, kernel::KernelDialect,
                affine::AffineDialect, scf::SCFDialect, emitc::EmitCDialect,
                tensor::TensorDialect, bufferization::BufferizationDialect,
                memref::MemRefDialect, mlir::triton::TritonDialect,
                ttx::TritonTilingExtDialect, tts::TritonStructuredDialect>();
  }

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    auto valid = moduleOp.walk([](triton::ReduceOp op) {
      return failed(verifyArgIndex(op)) ? WalkResult::interrupt()
                                        : WalkResult::advance();
    });
    if (valid.wasInterrupted()) {
      signalPassFailure();
      return;
    }

    splitAffineGatherScatterOffsets(moduleOp);

    // Keep cmp+select intact: FLIR's min/max peephole handles only a subset
    // of predicates and changes NaN/tie semantics. Our predicate-aware
    // converters also cover inclusive comparisons without a special case.
    RewritePatternSet patterns(&getContext());
    ConversionTarget target(getContext());

    target.addLegalDialect<
        func::FuncDialect, arith::ArithDialect, math::MathDialect,
        linalg::LinalgDialect, kernel::KernelDialect, affine::AffineDialect,
        scf::SCFDialect, cf::ControlFlowDialect, emitc::EmitCDialect,
        tensor::TensorDialect, bufferization::BufferizationDialect,
        memref::MemRefDialect, ttx::TritonTilingExtDialect,
        tts::TritonStructuredDialect>();
    target.addLegalOp<ModuleOp>();
    target.addLegalOp<mlir::triton::FuncOp, mlir::triton::ReturnOp>();
    target.addLegalOp<UnrealizedConversionCastOp>();
    target.addDynamicallyLegalOp<tensor::ExtractOp>(
        [](tensor::ExtractOp op) { return !isLocalI32Extract(op); });

    target.addIllegalDialect<EvasDialect>();
    target.addDynamicallyLegalDialect<arith::ArithDialect, math::MathDialect>(
        [](Operation *op) {
          if (auto fma = dyn_cast<math::FmaOp>(op)) {
            auto type = dyn_cast<FloatType>(fma.getType());
            if (type && (type.isF16() || type.isF32() || type.isBF16()) &&
                !isInsideNamedOpRegion(op))
              return false;
          }
          if (auto constOp = dyn_cast<arith::ConstantOp>(op)) {
            if (!isa<RankedTensorType>(constOp.getResult().getType()))
              return true;
            if (auto denseAttr =
                    dyn_cast<DenseElementsAttr>(constOp.getValue())) {
              if (denseAttr.isSplat() &&
                  isa<FloatType, IntegerType>(denseAttr.getElementType()))
                return false;
            }
            return true;
          }

          bool operateOnTensors =
              llvm::all_of(op->getOperandTypes(), [](Type type) {
                return isa<RankedTensorType>(type);
              });
          return !operateOnTensors;
        });

    target.addDynamicallyLegalOp<arith::BitcastOp>([](arith::BitcastOp op) {
      // Named kernel/linalg regions describe per-element SDK computation. Their
      // scalar bitcasts do not cross the MCU calling convention.
      if (isInsideNamedOpRegion(op))
        return !isa<ShapedType>(op.getType());
      return !isa<RankedTensorType, IntegerType, FloatType>(op.getType());
    });

    target.addIllegalOp<mlir::triton::GetProgramIdOp,
                        mlir::triton::GetNumProgramsOp, mlir::triton::GatherOp,
                        ttx::CumSumOp>();
    target.addDynamicallyLegalOp<mlir::triton::AddPtrOp>(
        [](mlir::triton::AddPtrOp op) {
          return !isa<ShapedType>(op.getResult().getType());
        });
    target.addDynamicallyLegalOp<mlir::triton::BitcastOp>(
        [](mlir::triton::BitcastOp op) {
          return mlir::triton::isPtrTypeLike(op.getType()) &&
                 !isa<ShapedType>(op.getType());
        });

    target.addDynamicallyLegalOp<mlir::triton::LoadOp, mlir::triton::StoreOp,
                                 mlir::triton::IntToPtrOp,
                                 mlir::triton::PtrToIntOp>([](auto op) {
      return !isa<ShapedType>(op->getOperands()[0].getType());
    });
    mlir::triton::populateTritonTensorPtrConversionPatterns(patterns);

    populateTritonComputeToNamedOpsPatterns(patterns);
    mlir::triton::populateTritonArithToLinalgConversionPatterns(
        /*pidsToFuncArgs=*/true, /*addptrToLinalg=*/true,
        /*assertToCf=*/true,
        // FLIR owns the reduction-axis layout. High-rank equivalence requires
        // separate validation; do not expose an ignored transpose option.
        patterns);

    appendLaunchParameters();

    if (failed(applyPartialConversion(moduleOp, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }
    if (failed(decomposeTensorConcatenation())) {
      signalPassFailure();
      return;
    }
    lowerTritonFunctions();
  }

private:
  static auto constexpr LAUNCH_GRID_RANK =
      mlir::triton::getMaxEnumValForProgramIDDim() + 1;
  static unsigned int constexpr TRITON_PROGRAM_INFO_ARG_COUNT =
      LAUNCH_GRID_RANK * 2;

  void appendLaunchParameters() {
    for (auto func : getOperation().getOps<mlir::triton::FuncOp>()) {
      // External declarations have no entry block and keep their own ABI.
      // FLIR's call converter forwards launch arguments only to definitions
      // whose signatures have actually been extended.
      if (func.isExternal())
        continue;
      OpBuilder b(func);
      auto origFuncType = func.getFunctionType();
      SmallVector<Type> newInputTypes(origFuncType.getInputs());
      newInputTypes.append(TRITON_PROGRAM_INFO_ARG_COUNT, b.getI32Type());
      func.setFunctionType(
          b.getFunctionType(newInputTypes, origFuncType.getResults()));

      if (func.getAllArgAttrs()) {
        SmallVector<DictionaryAttr> newArgAttrs;
        func.getAllArgAttrs(newArgAttrs);
        newArgAttrs.append(TRITON_PROGRAM_INFO_ARG_COUNT, DictionaryAttr());
        func.setAllArgAttrs(newArgAttrs);
      }

      for (unsigned int i = 0; i < TRITON_PROGRAM_INFO_ARG_COUNT; i++)
        func.getBody().front().addArgument(b.getI32Type(), func.getLoc());
    }
  }

  LogicalResult decomposeTensorConcatenation() {
    RewritePatternSet patterns(&getContext());
    tensor::populateDecomposeTensorConcatPatterns(patterns);
    return applyPatternsGreedily(getOperation(), std::move(patterns));
  }

  void lowerTritonFunctions() {
    getOperation().walk([&](mlir::triton::FuncOp func) {
      OpBuilder builder(func);
      auto funcFunc = func::FuncOp::create(
          builder, func.getLoc(), func.getName(), func.getFunctionType());
      funcFunc.setVisibility(func.getVisibility());

      SmallVector<DictionaryAttr> argAttrs, resAttrs;
      func.getAllArgAttrs(argAttrs);
      func.getAllResultAttrs(resAttrs);
      funcFunc.setAllArgAttrs(argAttrs);
      funcFunc.setAllResultAttrs(resAttrs);

      IRMapping map;
      func.getBody().cloneInto(&funcFunc.getBody(), map);

      for (Block &block : funcFunc.getBody().getBlocks()) {
        Operation *term = block.getTerminator();
        if (isa<mlir::triton::ReturnOp>(term)) {
          builder.setInsertionPoint(term);
          func::ReturnOp::create(builder, func.getLoc(), term->getOperands());
          term->erase();
        }
      }
      func.erase();
    });
  }
};

static PassRegistration<TritonComputeToNamedOpsPass> registerComputeLowering;

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> createTritonComputeToNamedOpsPass() {
  return std::make_unique<TritonComputeToNamedOpsPass>();
}
} // namespace mlir::triton::evas
