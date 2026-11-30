/*
 * Copyright (c) Huawei Technologies Co.
 * Licensed under the MIT license.
 */

#include "TritonToHFusion/Passes.h"

#include "Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/IR/HFusionImpl.h"
#include "bishengir/Dialect/Tensor/IR/TensorImpl.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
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

    auto newOp = rewriter.create<hfusion::HistogramOp>(loc, resultType, input,
                                                       numBinsAttr, Value());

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

// Rounding commutes with clamping to integer limits. Keep explicit clamps:
// maxnum/minnum can map a NaN to a limit, while saturating F16_S8R maps it to
// 0.
static bool isFloatBound(Value v, double limit) {
  if (auto splat = v.getDefiningOp<triton::SplatOp>())
    v = splat.getSrc();
  APFloat value(0.0);
  return matchPattern(v, m_ConstantFloat(&value)) &&
         value.isExactlyValue(limit);
}

static Value stripInt8Bound(Value v, bool &lower, bool &upper) {
  if (auto clamp = v.getDefiningOp<triton::ClampFOp>()) {
    if (isFloatBound(clamp.getMin(), -128) &&
        isFloatBound(clamp.getMax(), 127)) {
      lower = upper = true;
      return clamp.getX();
    }
  }
  Operation *op = v.getDefiningOp();
  if (!op)
    return {};
  bool isMin = isa<arith::MinNumFOp, arith::MinimumFOp>(op);
  if (!isMin && !isa<arith::MaxNumFOp, arith::MaximumFOp>(op))
    return {};
  for (unsigned i : {0u, 1u}) {
    if (isFloatBound(op->getOperand(i), isMin ? 127 : -128)) {
      (isMin ? upper : lower) = true;
      return op->getOperand(1 - i);
    }
  }
  return {};
}

// Match only exact extensions of an FP16 source. Narrowing genuine FP32 input
// before rounding can change which side of a half-integer it lies on.
static Value roundedInt8Source(Value value, bool saturate,
                               PatternRewriter &rewriter) {
  Value current = value;
  math::RoundEvenOp round;
  bool lower = false, upper = false;
  SmallVector<Operation *> afterRound;
  while (Operation *op = current.getDefiningOp()) {
    if (auto r = dyn_cast<math::RoundEvenOp>(op)) {
      if (round)
        break;
      round = r;
      current = r.getOperand();
      continue;
    }
    if (Value inner = stripInt8Bound(current, lower, upper))
      current = inner;
    else if (auto ext = dyn_cast<arith::ExtFOp>(op))
      current = ext.getIn();
    else
      break;
    if (!round)
      afterRound.push_back(op);
  }
  if (!round || !getElementTypeOrSelf(current).isF16() ||
      !(saturate || (lower && upper)))
    return {};
  IRMapping mapping;
  mapping.map(round.getResult(), round.getOperand());
  for (Operation *op : llvm::reverse(afterRound))
    rewriter.clone(*op, mapping);
  Value src = mapping.lookupOrDefault(value);
  if (getElementTypeOrSelf(src).isF16())
    return src;
  return rewriter.createOrFold<arith::TruncFOp>(
      round.getLoc(),
      cast<RankedTensorType>(src.getType()).clone(rewriter.getF16Type()), src);
}

static Value roundedCast(RewriterBase &rewriter, Location loc, Value src,
                         RankedTensorType dst) {
  auto empty = rewriter.create<tensor::EmptyOp>(loc, dst.getShape(),
                                                dst.getElementType());
  auto *ctx = rewriter.getContext();
  return rewriter
      .create<hfusion::CastOp>(
          loc, TypeRange{dst}, ValueRange{src}, ValueRange{empty},
          hfusion::RoundModeAttr::get(ctx, hfusion::RoundMode::RINT),
          rewriter.getBoolAttr(false),
          hfusion::TypeFnAttr::get(ctx, hfusion::TypeFn::cast_signed))
      .getResult(0);
}

// tl.cast(..., overflow_mode="saturate") marks the FP-to-byte conversion.
struct FuseSaturatingRint : OpRewritePattern<annotation::MarkOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(annotation::MarkOp mark,
                                PatternRewriter &rewriter) const override {
    auto mode = mark->getAttrOfType<StringAttr>("overflow_mode");
    if (!mode || mode.getValue() != "saturate" || mark->getNumOperands() != 1)
      return failure();
    auto castOp = mark->getOperand(0).getDefiningOp<arith::FPToSIOp>();
    if (!castOp)
      return failure();
    auto dst = dyn_cast<RankedTensorType>(castOp.getType());
    if (!dst || !dst.hasStaticShape() || !dst.getElementType().isInteger(8))
      return failure();
    SmallVector<annotation::MarkOp> marks;
    for (Operation *user : castOp->getUsers()) {
      if (auto other = dyn_cast<annotation::MarkOp>(user)) {
        if (auto otherMode = other->getAttr("overflow_mode")) {
          if (otherMode != mode)
            return failure();
          marks.push_back(other);
        }
      }
    }
    rewriter.setInsertionPoint(castOp);
    Value src = roundedInt8Source(castOp.getIn(), true, rewriter);
    if (!src)
      return failure();
    Value result = roundedCast(rewriter, castOp.getLoc(), src, dst);
    rewriter.replaceOp(castOp, result);
    for (auto other : marks) {
      rewriter.modifyOpInPlace(other,
                               [&] { other->removeAttr("overflow_mode"); });
      if (other->getAttrs().empty())
        rewriter.eraseOp(other);
    }
    return success();
  }
};

// An ordinary narrowing keeps the low byte. Saturating RINT is equivalent only
// when explicit bounds keep the rounded float within the signed byte range.
struct FuseClampedRint : OpRewritePattern<arith::TruncIOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::TruncIOp op,
                                PatternRewriter &rewriter) const override {
    auto dst = dyn_cast<RankedTensorType>(op.getType());
    auto castOp = op.getIn().getDefiningOp<arith::FPToSIOp>();
    if (!dst || !dst.hasStaticShape() || !dst.getElementType().isInteger(8) ||
        !castOp)
      return failure();
    Value src = roundedInt8Source(castOp.getIn(), false, rewriter);
    if (!src)
      return failure();
    rewriter.replaceOp(op, roundedCast(rewriter, op.getLoc(), src, dst));
    return success();
  }
};

// The 910B vector unit supports nearest-even F32 -> F32 directly. All
// rounded FP16 inputs remain exactly representable when narrowed back.
static void lowerRemainingRint(math::RoundEvenOp op, IRRewriter &rewriter) {
  auto ty = dyn_cast<RankedTensorType>(op.getType());
  if (!ty || !ty.hasStaticShape() ||
      !(ty.getElementType().isF16() || ty.getElementType().isF32()))
    return;
  rewriter.setInsertionPoint(op);
  auto f32 = ty.clone(rewriter.getF32Type());
  Value x = op.getOperand();
  if (ty != f32)
    x = rewriter.create<arith::ExtFOp>(op.getLoc(), f32, x);
  Value result = roundedCast(rewriter, op.getLoc(), x, f32);
  if (ty != f32)
    result = rewriter.create<arith::TruncFOp>(op.getLoc(), ty, result);
  if (llvm::all_of(op->getUsers(), [](Operation *user) {
        return isa<arith::FPToSIOp, arith::FPToUIOp>(user);
      })) {
    rewriter.replaceOp(op, result);
    return;
  }
  // F32_F32R can return +0 for a negative input in [-0.5, 0]. Keep
  // the input sign for a floating result (including negative subnormals).
  unsigned width = ty.getElementTypeBitWidth();
  auto bitsTy = ty.clone(rewriter.getIntegerType(width));
  auto mask = rewriter.create<arith::ConstantOp>(
      op.getLoc(), DenseElementsAttr::get(bitsTy, APInt::getSignMask(width)));
  Value bits =
      rewriter.create<arith::BitcastOp>(op.getLoc(), bitsTy, op.getOperand());
  Value sign = rewriter.create<arith::AndIOp>(op.getLoc(), bits, mask);
  Value roundedBits =
      rewriter.create<arith::BitcastOp>(op.getLoc(), bitsTy, result);
  Value signedBits =
      rewriter.create<arith::OrIOp>(op.getLoc(), roundedBits, sign);
  rewriter.replaceOpWithNewOp<arith::BitcastOp>(op, ty, signedBits);
}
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

  auto target = module->getAttrOfType<hacc::TargetAttr>(hacc::TargetAttr::name);
  bool on910B =
      target && target.getTarget().getValue().starts_with("Ascend910B");
  if (on910B)
    patterns.add<FuseSaturatingRint, FuseClampedRint>(&getContext());

  // Apply patterns with greedy rewriting
  // This allows patterns to return failure() without causing pass failure
  if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
    signalPassFailure();
    return;
  }
  // Lower floating results that survive integer-cast fusion.
  if (on910B) {
    IRRewriter rewriter(&getContext());
    module.walk(
        [&](math::RoundEvenOp op) { lowerRemainingRint(op, rewriter); });
  }
}

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createTritonToHFusionPass() {
  return std::make_unique<TritonToHFusionPass>();
}
