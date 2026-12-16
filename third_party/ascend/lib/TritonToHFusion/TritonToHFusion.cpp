/*
 * Copyright (c) Huawei Technologies Co.
 * Licensed under the MIT license.
 */

#include "TritonToHFusion/Passes.h"

#include "Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/IR/HFusionImpl.h"
#include "bishengir/Dialect/Tensor/IR/TensorImpl.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Attributes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/LogicalResult.h"

namespace mlir {
namespace triton {
#define GEN_PASS_DEF_TRITONTOHFUSION
#include "ascend/include/TritonToHFusion/Passes.h.inc"
} // namespace triton
} // namespace mlir

using namespace mlir;
using namespace hfusion;

namespace {
FailureOr<Value> decomposeMaskedHistogram(OpBuilder &b,
                                          hfusion::HistogramOp op) {
  Value input = op.getInput();
  Value mask = op.getMask();
  if (!mask)
    return failure();

  auto inTy = dyn_cast<RankedTensorType>(input.getType());
  auto outTy = dyn_cast<RankedTensorType>(op.getOutput().getType());
  auto maskTy = dyn_cast<RankedTensorType>(mask.getType());
  if (!inTy || !outTy || !maskTy || inTy.getRank() != 1 ||
      outTy.getRank() != 1 || !isa<IntegerType>(inTy.getElementType()) ||
      !isa<IntegerType>(outTy.getElementType()))
    return failure();

  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(op);

  Location loc = op.getLoc();
  auto inputBins = static_cast<int64_t>(op.getNumBins());
  Type outEltTy = outTy.getElementType();
  Type idxTy = b.getIndexType();

  auto cstIdx = [&](int64_t v) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, v);
  };
  auto cstOut = [&](int64_t v) -> Value {
    return b.create<arith::ConstantOp>(loc, b.getIntegerAttr(outEltTy, v));
  };
  auto cstInZero = [&](Value src) -> Value {
    auto ty = cast<IntegerType>(src.getType());
    return b.create<arith::ConstantOp>(loc, b.getIntegerAttr(ty, 0));
  };

  Value c0 = cstIdx(0);
  Value c1 = cstIdx(1);
  Value bins = cstIdx(inputBins);
  Value oneOut = cstOut(1);
  Value zeroOut = cstOut(0);

  Value histEmpty = b.create<tensor::EmptyOp>(loc, outTy.getShape(), outEltTy);
  Value histInit =
      b.create<linalg::FillOp>(loc, zeroOut, histEmpty).getResult(0);

  // Vector predicates can have a packed representation on Ascend. Materialize
  // one integer per input element before extracting predicates in the loop.
  SmallVector<Value> dynamicSizes;
  for (int64_t dim = 0; dim < maskTy.getRank(); ++dim) {
    if (maskTy.isDynamicDim(dim))
      dynamicSizes.push_back(b.create<tensor::DimOp>(loc, mask, dim));
  }
  Value maskEmpty = b.create<tensor::EmptyOp>(loc, maskTy.getShape(),
                                              b.getI32Type(), dynamicSizes);
  Value zeroMask = b.create<arith::ConstantOp>(loc, b.getI32IntegerAttr(0));
  Value oneMask = b.create<arith::ConstantOp>(loc, b.getI32IntegerAttr(1));
  Value zeros = b.create<linalg::FillOp>(loc, zeroMask, maskEmpty).getResult(0);
  Value ones = b.create<linalg::FillOp>(loc, oneMask, maskEmpty).getResult(0);
  Value maskAsInt = b.create<arith::SelectOp>(loc, mask, ones, zeros);

  Value ub = inTy.hasStaticShape() ? cstIdx(inTy.getDimSize(0))
                                   : b.create<tensor::DimOp>(loc, input, 0);

  auto forOp = b.create<scf::ForOp>(loc, c0, ub, c1, ValueRange{histInit});
  {
    OpBuilder::InsertionGuard bodyGuard(b);
    b.setInsertionPointToStart(forOp.getBody());

    Value i = forOp.getInductionVar();
    Value hist = forOp.getRegionIterArg(0);

    Value elem = b.create<tensor::ExtractOp>(loc, input, ValueRange{i});
    Value isNeg = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, elem,
                                          cstInZero(elem));
    Value elemIdx = b.create<arith::IndexCastUIOp>(loc, idxTy, elem);
    Value posIdx = b.create<arith::SelectOp>(loc, isNeg, c0, elemIdx);
    Value outRange =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::uge, posIdx, bins);
    Value safeIdx = b.create<arith::SelectOp>(loc, outRange, c0, posIdx);

    Value maskElement =
        b.create<tensor::ExtractOp>(loc, maskAsInt, ValueRange{i});
    Value maskCond = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne,
                                             maskElement, zeroMask);

    Value skipCond = b.create<arith::OrIOp>(loc, isNeg, outRange);
    Value trueVal = b.create<arith::ConstantOp>(loc, b.getBoolAttr(true));
    Value writeMask = b.create<arith::AndIOp>(
        loc, maskCond, b.create<arith::XOrIOp>(loc, skipCond, trueVal));

    Value oldVal = b.create<tensor::ExtractOp>(loc, hist, ValueRange{safeIdx});
    Value newVal = b.create<arith::AddIOp>(loc, oldVal, oneOut);

    // Select the bin value before insertion so there is only one loop-carried
    // histogram buffer and a masked element performs an unchanged write.
    Value selectedVal =
        b.create<arith::SelectOp>(loc, writeMask, newVal, oldVal);
    Value resultHist =
        b.create<tensor::InsertOp>(loc, selectedVal, hist, ValueRange{safeIdx});

    b.create<scf::YieldOp>(loc, resultHist);
  }

  return forOp.getResult(0);
}

struct TritonModToHFusionConversion : OpRewritePattern<triton::ascend::ModOp> {
  using OpRewritePattern<triton::ascend::ModOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::ascend::ModOp op,
                                PatternRewriter &rewriter) const final {
    auto lhsType = dyn_cast<RankedTensorType>(op.getLhs().getType());
    auto rhsType = dyn_cast<RankedTensorType>(op.getRhs().getType());
    if (!lhsType || !rhsType) {
      return failure();
    }

    auto emptyTensor = rewriter.create<tensor::EmptyOp>(
        op.getLoc(), lhsType.getShape(), lhsType.getElementType());
    auto newOp =
        hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                                hfusion::BinaryFnAttr>(
            rewriter, op.getLoc(), hfusion::BinaryFn::mod,
            ValueRange({op.getLhs(), op.getRhs()}),
            ValueRange({emptyTensor.getResult()}));

    rewriter.replaceOp(op, newOp->getResult(0));
    return success();
  }
};

struct TritonHistogramToHFusionConversion
    : OpRewritePattern<triton::HistogramOp> {
  using OpRewritePattern<triton::HistogramOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::HistogramOp op,
                                PatternRewriter &rewriter) const final {
    auto loc = op.getLoc();
    Value input = op.getSrc();
    auto resultType = op.getResult().getType();

    int64_t numBins = 256; // 256 is default fallback.
    if (auto rankedTy = dyn_cast<RankedTensorType>(resultType))
      if (rankedTy.hasStaticShape() && rankedTy.getNumElements() > 0)
        numBins = rankedTy.getNumElements();

    auto numBinsAttr = rewriter.getI64IntegerAttr(numBins);

    auto newOp = rewriter.create<hfusion::HistogramOp>(
        loc, resultType, input, numBinsAttr, op.getMask());

    rewriter.replaceOp(op, newOp.getResult());
    return success();
  }
};

struct TritonFpToFpToHFusionConversion : OpRewritePattern<triton::FpToFpOp> {
  using OpRewritePattern<triton::FpToFpOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::FpToFpOp op,
                                PatternRewriter &rewriter) const final {
    auto loc = op.getLoc();
    Value input = op.getSrc();
    auto resultType = op.getResult().getType();

    // Only handle float-to-float conversions with non-RTNE rounding modes
    // RTNE (default) rounding is handled by TritonToLinalg pass using
    // arith.truncf/extf
    auto srcType = cast<TensorType>(input.getType());
    auto dstType = cast<TensorType>(resultType);
    if (!srcType.getElementType().isIntOrFloat() ||
        !dstType.getElementType().isIntOrFloat()) {
      return failure();
    }

    // Check if this has a non-RTNE rounding mode
    auto roundingMode = op.getRounding();
    if (!roundingMode.has_value() ||
        roundingMode.value() == triton::RoundingMode::RTNE) {
      // RTNE or no rounding mode specified: let TritonToLinalg handle it
      return failure();
    }

    // Map non-RTNE rounding modes to HFusion rounding mode
    hfusion::RoundMode hfusionRoundMode;
    switch (roundingMode.value()) {
    case triton::RoundingMode::RTZ:
      hfusionRoundMode = hfusion::RoundMode::TRUNC;
      break;
    default:
      return op.emitError("Unsupported rounding mode for HFusion conversion");
    }
    // Note: Only RTZ (and potential future non-RTNE modes) reach here

    // Get or create destination tensor (destination-style)
    SmallVector<Value> dsts;
    if (failed(tensor::getOrCreateDestinations(rewriter, loc, op, dsts)))
      return failure();

    // Create the HFusion cast operation with round_mode attribute
    auto roundModeAttr =
        hfusion::RoundModeAttr::get(rewriter.getContext(), hfusionRoundMode);
    auto modeAttr = rewriter.getNamedAttr("mode", roundModeAttr);

    rewriter.replaceOpWithNewOp<hfusion::CastOp>(
        op, ValueRange{input}, ValueRange{dsts}, ArrayRef{modeAttr});

    return success();
  }
};

struct TritonConv1dToHFusionConversion
    : OpRewritePattern<triton::ascend::Conv1dOp> {
  using OpRewritePattern<triton::ascend::Conv1dOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::ascend::Conv1dOp op,
                                PatternRewriter &rewriter) const final {
    auto loc = op.getLoc();

    Value input = op.getInput();
    Value weight = op.getWeight();
    Value biasValue = op.getBias();
    int64_t stride = op.getStride();
    int64_t padding_size = op.getPaddingSize();
    int64_t dilation = op.getDilation();
    int64_t groups = op.getGroups();

    auto inputType = mlir::cast<RankedTensorType>(input.getType());
    auto weightType = mlir::cast<RankedTensorType>(weight.getType());
    if (!inputType.hasStaticShape() || !weightType.hasStaticShape()) {
      return failure();
    }

    ArrayRef<int64_t> inputShape = inputType.getShape();
    ArrayRef<int64_t> weightShape = weightType.getShape();

    bool isBatched = inputShape.size() == 3;
    int64_t N;
    if (isBatched)
      N = inputShape[0];
    int64_t L_in = inputShape[isBatched ? 2 : 1];
    int64_t C_out = weightShape[0];
    int64_t kernel_size = weightShape[2];

    if (stride == 0) {
      return failure();
    }
    int64_t L_out =
        (L_in + 2 * padding_size - dilation * (kernel_size - 1) - 1) / stride +
        1;

    auto resultType = mlir::cast<RankedTensorType>(op.getResult().getType());
    Type resultElementType = resultType.getElementType();

    constexpr int64_t dim2 = 2;
    constexpr int64_t dim3 = 3;
    Value initTensor;
    if (isBatched) {
      SmallVector<int64_t, dim3> outputShape{N, C_out, L_out};
      initTensor =
          rewriter.create<tensor::EmptyOp>(loc, outputShape, resultElementType);
    } else {
      SmallVector<int64_t, dim2> outputShape{C_out, L_out};
      initTensor =
          rewriter.create<tensor::EmptyOp>(loc, outputShape, resultElementType);
    }

    SmallVector<Value, dim3> ins;
    ins.push_back(input);
    ins.push_back(weight);
    if (biasValue) {
      ins.push_back(biasValue);
    }

    auto newOp = rewriter.create<hfusion::Conv1DOp>(
        loc, ins, initTensor, stride, padding_size, dilation, groups);

    rewriter.replaceOp(op, newOp.getResult());

    return success();
  }
};
} // namespace

namespace {
struct TritonToHFusionPass
    : public mlir::triton::impl::TritonToHFusionBase<TritonToHFusionPass> {
  void runOnOperation() override;
};
} // namespace

void TritonToHFusionPass::runOnOperation() {
  auto module = getOperation();

  // Use greedy pattern rewriter for simpler pattern matching
  // Patterns decide themselves whether to convert (via returning
  // success/failure)
  RewritePatternSet patterns(&getContext());
  patterns.add<TritonHistogramToHFusionConversion>(patterns.getContext());
  patterns.add<TritonFpToFpToHFusionConversion>(patterns.getContext());
  patterns.add<TritonModToHFusionConversion>(patterns.getContext());
  patterns.add<TritonConv1dToHFusionConversion>(patterns.getContext());

  // Apply patterns with greedy rewriting
  // This allows patterns to return failure() without causing pass failure
  if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
    signalPassFailure();
    return;
  }

  // Decompose masked histograms directly in TritonToHFusion before handing
  // them to external CANN compilers that may still contain the older
  // decomposition.
  IRRewriter rewriter(&getContext());
  auto result = module.walk([&](hfusion::HistogramOp op) {
    if (!op.getMask())
      return WalkResult::advance();
    auto decomposed = decomposeMaskedHistogram(rewriter, op);
    if (failed(decomposed)) {
      op.emitError("failed to decompose masked histogram");
      return WalkResult::interrupt();
    }
    rewriter.replaceOp(op, *decomposed);
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    signalPassFailure();
}

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createTritonToHFusionPass() {
  return std::make_unique<TritonToHFusionPass>();
}
