/*
 * Copyright (c) Huawei Technologies Co.
 * Licensed under the MIT license.
 */

#include "TritonToHFusion/Passes.h"

#include <optional>

#include "Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/IR/HFusionImpl.h"
#include "bishengir/Dialect/Tensor/IR/TensorImpl.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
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

// Preserve unsigned scalar casts in TTIR until the target is known. On
// 910B/910C use signed conversions of exactly representable pieces.
struct LowerScalarUIntToFp32 : OpRewritePattern<arith::UIToFPOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::UIToFPOp op,
                                PatternRewriter &rewriter) const override {
    Value x = op.getIn();
    auto ty = dyn_cast<IntegerType>(x.getType());
    if (!op.getType().isF32() || !ty ||
        (ty.getWidth() != 16 && ty.getWidth() != 32 && ty.getWidth() != 64))
      return failure();

    Location loc = op.getLoc();
    auto toFloat = [&](Value v) -> Value {
      return rewriter.create<arith::SIToFPOp>(loc, op.getType(), v);
    };
    auto fp = [&](float v) -> Value {
      return rewriter.create<arith::ConstantOp>(loc,
                                                rewriter.getF32FloatAttr(v));
    };
    if (ty.getWidth() <= 32) {
      auto c32 = [&](int32_t v) -> Value {
        return rewriter.create<arith::ConstantOp>(
            loc, rewriter.getI32IntegerAttr(v));
      };
      if (ty.getWidth() == 16)
        x = rewriter.create<arith::ExtSIOp>(loc, rewriter.getI32Type(), x);
      Value mask = c32(0xffff);
      Value lo = toFloat(rewriter.create<arith::AndIOp>(loc, x, mask));
      if (ty.getWidth() == 16) {
        rewriter.replaceOp(op, lo);
        return success();
      }
      Value hi = rewriter.create<arith::ShRUIOp>(loc, x, c32(16));
      hi = toFloat(rewriter.create<arith::AndIOp>(loc, hi, mask));
      Value scaled = rewriter.create<arith::MulFOp>(loc, hi, fp(0x1p16f));
      rewriter.replaceOpWithNewOp<arith::AddFOp>(op, scaled, lo);
      return success();
    }

    // In [2^63, 2^64) one FP32 ulp is 2^40. Round the top 24 bits
    // up iff the guard bit is set and the sticky bits or retained LSB are set.
    auto masked = [&](int64_t mask) -> Value {
      Value c = rewriter.create<arith::ConstantOp>(
          loc, rewriter.getI64IntegerAttr(mask));
      return rewriter.create<arith::AndIOp>(loc, x, c);
    };
    Value zero =
        rewriter.create<arith::ConstantOp>(loc, rewriter.getI64IntegerAttr(0));
    auto anySet = [&](int64_t mask) -> Value {
      return rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne,
                                            masked(mask), zero);
    };
    constexpr int64_t ulp = 1LL << 40;
    Value high = toFloat(masked(0x7fffff0000000000LL));
    Value base = rewriter.create<arith::AddFOp>(loc, high, fp(0x1p63f));
    Value roundUp = rewriter.create<arith::AndIOp>(loc, anySet(ulp / 2),
                                                   anySet(ulp | (ulp / 2 - 1)));
    Value next = rewriter.create<arith::AddFOp>(loc, base, fp(0x1p40f));
    Value rounded = rewriter.create<arith::SelectOp>(loc, roundUp, next, base);
    Value negative =
        rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, x, zero);
    rewriter.replaceOpWithNewOp<arith::SelectOp>(op, negative, rounded,
                                                 toFloat(x));
    return success();
  }
};

static Value lowerScalarFp32Rtz(Location loc, Value input, Type dstType,
                                PatternRewriter &rewriter) {
  Type i32Ty = rewriter.getI32Type();
  Type i16Ty = rewriter.getI16Type();
  auto c32 = [&](int32_t v) -> Value {
    return rewriter.create<arith::ConstantOp>(loc,
                                              rewriter.getI32IntegerAttr(v));
  };
  Value bits = rewriter.create<arith::BitcastOp>(loc, i32Ty, input);
  Value absBits = rewriter.create<arith::AndIOp>(loc, bits, c32(0x7fffffff));
  Value isNaN = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ugt,
                                               absBits, c32(0x7f800000));
  if (dstType.isBF16()) {
    Value hi = rewriter.create<arith::ShRUIOp>(loc, bits, c32(16));
    Value trunc16 = rewriter.create<arith::TruncIOp>(loc, i16Ty, hi);
    Value qnanMask = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI16IntegerAttr(0x0040));
    Value qnan = rewriter.create<arith::OrIOp>(loc, trunc16, qnanMask);
    Value resBits = rewriter.create<arith::SelectOp>(loc, isNaN, qnan, trunc16);
    return rewriter.create<arith::BitcastOp>(loc, dstType, resBits);
  }
  if (!dstType.isF16())
    return {};
  Value sign16 = rewriter.create<arith::AndIOp>(
      loc, rewriter.create<arith::ShRUIOp>(loc, bits, c32(16)), c32(0x8000));
  // Match hardware vcast<trunc>: values >= 65536 overflow to signed infinity,
  // while finite values in [65504, 65536) truncate to +-65504.
  Value isOverflow = rewriter.create<arith::CmpIOp>(
      loc, arith::CmpIPredicate::uge, absBits, c32(0x47800000));
  Value isSub = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                               absBits, c32(0x38800000));
  Value isUnder = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                                 absBits, c32(0x33800000));
  Value norm = rewriter.create<arith::ShRUIOp>(
      loc, rewriter.create<arith::SubIOp>(loc, absBits, c32(0x38000000)),
      c32(13));
  Value exp = rewriter.create<arith::ShRUIOp>(loc, absBits, c32(23));
  Value rawShift = rewriter.create<arith::SubIOp>(loc, c32(126), exp);
  Value shift = rewriter.create<arith::MinSIOp>(
      loc, rewriter.create<arith::MaxSIOp>(loc, rawShift, c32(14)), c32(23));
  Value sig = rewriter.create<arith::OrIOp>(
      loc, rewriter.create<arith::AndIOp>(loc, absBits, c32(0x007fffff)),
      c32(0x00800000));
  Value subShifted = rewriter.create<arith::ShRUIOp>(loc, sig, shift);
  Value sub =
      rewriter.create<arith::SelectOp>(loc, isUnder, c32(0), subShifted);
  Value mag = rewriter.create<arith::SelectOp>(loc, isSub, sub, norm);
  mag = rewriter.create<arith::SelectOp>(loc, isOverflow, c32(0x7c00), mag);
  Value nanPayload = rewriter.create<arith::AndIOp>(
      loc, rewriter.create<arith::ShRUIOp>(loc, bits, c32(13)), c32(0x01ff));
  Value nanMag = rewriter.create<arith::OrIOp>(loc, c32(0x7e00), nanPayload);
  mag = rewriter.create<arith::SelectOp>(loc, isNaN, nanMag, mag);
  Value res32 = rewriter.create<arith::OrIOp>(loc, sign16, mag);
  Value res16 = rewriter.create<arith::TruncIOp>(loc, i16Ty, res32);
  return rewriter.create<arith::BitcastOp>(loc, dstType, res16);
}

struct TritonFpToFpToHFusionConversion : OpRewritePattern<triton::FpToFpOp> {
  TritonFpToFpToHFusionConversion(MLIRContext *ctx, bool on910B)
      : OpRewritePattern(ctx), on910B(on910B) {}

  bool on910B;

  LogicalResult matchAndRewrite(triton::FpToFpOp op,
                                PatternRewriter &rewriter) const final {
    auto loc = op.getLoc();
    Value input = op.getSrc();
    auto resultType = op.getResult().getType();

    // Only handle float-to-float conversions with non-RTNE rounding modes.
    // RTNE (default) rounding is handled by TritonToLinalg pass using
    // arith.truncf/extf.
    auto roundingMode = op.getRounding();
    if (!roundingMode.has_value() ||
        roundingMode.value() == triton::RoundingMode::RTNE) {
      return failure();
    }

    hfusion::RoundMode hfusionRoundMode;
    switch (roundingMode.value()) {
    case triton::RoundingMode::RTZ:
      hfusionRoundMode = hfusion::RoundMode::TRUNC;
      break;
    default:
      return op.emitError("Unsupported rounding mode for HFusion conversion");
    }

    auto srcType = dyn_cast<TensorType>(input.getType());
    auto dstType = dyn_cast<TensorType>(resultType);
    if (srcType && dstType) {
      if (!on910B && srcType.getElementType().isF32() &&
          (dstType.getElementType().isF16() ||
           dstType.getElementType().isBF16()))
        return failure();
      if (!srcType.getElementType().isIntOrFloat() ||
          !dstType.getElementType().isIntOrFloat()) {
        return failure();
      }

      SmallVector<Value> dsts;
      if (failed(tensor::getOrCreateDestinations(rewriter, loc, op, dsts)))
        return failure();

      auto *ctx = rewriter.getContext();
      rewriter.replaceOpWithNewOp<hfusion::CastOp>(
          op, TypeRange{resultType}, ValueRange{input}, ValueRange{dsts},
          hfusion::RoundModeAttr::get(ctx, hfusionRoundMode),
          rewriter.getBoolAttr(true),
          hfusion::TypeFnAttr::get(ctx, hfusion::TypeFn::cast_signed));
      return success();
    }

    if (on910B && roundingMode.value() == triton::RoundingMode::RTZ &&
        input.getType().isF32() &&
        (resultType.isF16() || resultType.isBF16())) {
      Value lowered = lowerScalarFp32Rtz(loc, input, resultType, rewriter);
      rewriter.replaceOp(op, lowered);
      return success();
    }

    return failure();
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

static bool isI32Constant(Value v, uint32_t expected) {
  if (auto splat = v.getDefiningOp<triton::SplatOp>())
    v = splat.getSrc();
  APInt bits;
  return getElementTypeOrSelf(v).isInteger(32) &&
         matchPattern(v, m_ConstantInt(&bits)) && bits == expected;
}

static Value bitsBeforeSignMask(arith::AndIOp mask) {
  if (isI32Constant(mask.getRhs(), 0x7fffffff))
    return mask.getLhs();
  if (isI32Constant(mask.getLhs(), 0x7fffffff))
    return mask.getRhs();
  return {};
}

// The frontend substitutes zero outside the signed i32 range before wrapping.
static Value stripInt32WrapGuard(Value v) {
  auto select = v.getDefiningOp<arith::SelectOp>();
  if (!select || !getElementTypeOrSelf(v).isF32() ||
      !isFloatBound(select.getFalseValue(), 0.0))
    return v;
  auto cmp = select.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!cmp)
    return v;
  Value magnitude = cmp.getLhs(), limit = cmp.getRhs();
  if (cmp.getPredicate() == arith::CmpIPredicate::sgt)
    std::swap(magnitude, limit);
  else if (cmp.getPredicate() != arith::CmpIPredicate::slt)
    return v;
  auto mask = magnitude.getDefiningOp<arith::AndIOp>();
  if (!mask || !isI32Constant(limit, 0x4f000000))
    return v;
  Value bits = bitsBeforeSignMask(mask);
  Operation *bitcast = bits ? bits.getDefiningOp() : nullptr;
  Value x = select.getTrueValue();
  if (isa_and_nonnull<triton::BitcastOp, arith::BitcastOp>(bitcast) &&
      bitcast->getOperand(0) == x)
    return x;
  return v;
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

static std::optional<hfusion::RoundMode> byteRoundingMode(Operation *op) {
  if (isa<math::RoundEvenOp>(op))
    return hfusion::RoundMode::RINT;
  if (isa<math::FloorOp>(op))
    return hfusion::RoundMode::FLOOR;
  if (isa<math::CeilOp>(op))
    return hfusion::RoundMode::CEIL;
  if (auto ext = dyn_cast<triton::ExternElementwiseOp>(op)) {
    if (ext.getPure() && ext.getSymbol() == "__hmf_roundf" &&
        ext.getLibname().empty() && ext.getLibpath().empty() &&
        ext->getNumOperands() == 1 &&
        getElementTypeOrSelf(ext.getType()).isF32())
      return hfusion::RoundMode::ROUND;
  }
  return std::nullopt;
}

// FP16 represents BF16 values near every INT8 half-integer exactly. Underflow
// far below 0.5 and overflow far beyond the INT8 limits cannot change a
// saturated byte. This argument does not hold for an unrestricted FP32 input.
static Value roundedInt8Source(Value value, bool saturate,
                               hfusion::RoundMode &mode,
                               PatternRewriter &rewriter) {
  Value current = value;
  Operation *round = nullptr;
  bool lower = false, upper = false;
  SmallVector<Operation *> afterRound;
  while (Operation *op = current.getDefiningOp()) {
    if (auto rounding = byteRoundingMode(op)) {
      if (round)
        break;
      round = op;
      mode = *rounding;
      current = op->getOperand(0);
      continue;
    }
    if (Value inner = stripInt8Bound(current, lower, upper))
      current = inner;
    else if (auto ext = dyn_cast<arith::ExtFOp>(op);
             ext && getElementTypeOrSelf(ext.getType()).isF32())
      current = ext.getIn();
    else
      break;
    if (!round)
      afterRound.push_back(op);
  }
  Type sourceType = getElementTypeOrSelf(current);
  if (!round ||
      !(sourceType.isF16() ||
        (sourceType.isBF16() && mode == hfusion::RoundMode::RINT)) ||
      !(saturate || (lower && upper)))
    return {};
  IRMapping mapping;
  mapping.map(round->getResult(0), round->getOperand(0));
  ArrayRef<Operation *> replay = afterRound;
  while (!replay.empty() && isa<arith::ExtFOp>(replay.front())) {
    value = replay.front()->getOperand(0);
    replay = replay.drop_front();
  }
  for (Operation *op : llvm::reverse(replay))
    rewriter.clone(*op, mapping);
  Value src = mapping.lookupOrDefault(value);
  if (getElementTypeOrSelf(src).isF16())
    return src;
  if (getElementTypeOrSelf(src).isBF16())
    src = rewriter.create<arith::ExtFOp>(
        round->getLoc(),
        cast<RankedTensorType>(src.getType()).clone(rewriter.getF32Type()),
        src);
  return rewriter.createOrFold<arith::TruncFOp>(
      round->getLoc(),
      cast<RankedTensorType>(src.getType()).clone(rewriter.getF16Type()), src);
}

static Value roundedCast(RewriterBase &rewriter, Location loc, Value src,
                         RankedTensorType dst,
                         hfusion::RoundMode mode = hfusion::RoundMode::RINT) {
  auto empty = rewriter.create<tensor::EmptyOp>(loc, dst.getShape(),
                                                dst.getElementType());
  auto *ctx = rewriter.getContext();
  return rewriter
      .create<hfusion::CastOp>(
          loc, TypeRange{dst}, ValueRange{src}, ValueRange{empty},
          hfusion::RoundModeAttr::get(ctx, mode), rewriter.getBoolAttr(false),
          hfusion::TypeFnAttr::get(ctx, hfusion::TypeFn::cast_signed))
      .getResult(0);
}

// Pack the high word of a software FP64 result with vector instructions.
// The frontend guarantees exact FP32 representation of this signed i32 word.
struct PackExactHighWord : OpRewritePattern<arith::ShLIOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::ShLIOp op,
                                PatternRewriter &rewriter) const override {
    if (!op->hasAttr("ascend.exact_fp32_high_word"))
      return failure();
    auto ty = dyn_cast<RankedTensorType>(op.getType());
    auto ext = op.getLhs().getDefiningOp<arith::ExtUIOp>();
    APInt shift;
    if (!ty || !ty.hasStaticShape() || !ty.getElementType().isInteger(64) ||
        !ext || !getElementTypeOrSelf(ext.getIn()).isInteger(32) ||
        !matchPattern(op.getRhs(), m_ConstantInt(&shift)) || shift != 32)
      return failure();
    Location loc = op.getLoc();
    auto f32 = ty.clone(rewriter.getF32Type());
    Value high = roundedCast(rewriter, loc, ext.getIn(), f32);
    Value scale = rewriter.create<arith::ConstantOp>(
        loc, DenseElementsAttr::get(f32, rewriter.getF32FloatAttr(0x1p32f)));
    Value scaled = rewriter.create<arith::MulFOp>(loc, high, scale);
    rewriter.replaceOp(op, roundedCast(rewriter, loc, scaled, ty));
    return success();
  }
};

// A result-less marker cannot identify which unmarked use it describes.
// Check for ambiguity before creating either the tensor or scalar replacement.
static bool hasAmbiguousSaturationUses(annotation::MarkOp mark) {
  Value original = mark->getOperand(0);
  Attribute mode = mark->getAttr("overflow_mode");
  unsigned dataUses = 0;
  bool conflict = false, unmarked = false;
  for (Operation *user : original.getUsers()) {
    Attribute other = user->getAttr("overflow_mode");
    conflict |= other && other != mode;
    if (isa<annotation::MarkOp, triton::ascend::AnnotationOp>(user))
      continue;
    ++dataUses;
    unmarked |= !other;
  }
  if (!unmarked)
    return false;
  // Reorder-broadcast keeps the frontend's dedicated-cast tag on the scalar.
  if (auto splat = original.getDefiningOp<triton::SplatOp>())
    original = splat.getSrc();
  Operation *castOp = original.getDefiningOp();
  return conflict ||
         (dataUses > 1 && !(castOp && castOp->hasAttr("ascend.saturate")));
}

static void replaceSaturatedUses(annotation::MarkOp mark, Value saturated,
                                 PatternRewriter &rewriter) {
  Value original = mark->getOperand(0);
  Attribute mode = mark->getAttr("overflow_mode");
  SmallVector<annotation::MarkOp> marks;
  rewriter.replaceUsesWithIf(original, saturated, [&](OpOperand &use) {
    Operation *user = use.getOwner();
    Attribute other = user->getAttr("overflow_mode");
    if (other && other != mode)
      return false;
    if (auto marker = dyn_cast<annotation::MarkOp>(user);
        marker && other && marker->getNumOperands() == 1)
      marks.push_back(marker);
    return true;
  });
  for (auto marker : marks) {
    rewriter.modifyOpInPlace(marker,
                             [&] { marker->removeAttr("overflow_mode"); });
    if (marker->getAttrs().empty())
      rewriter.eraseOp(marker);
  }
}

// Combining a uniform tile moves the conversion before tt.splat, leaving the
// overflow marker on the tile. Scalar FP-to-int instructions do not saturate.
static LogicalResult saturateSplat(triton::SplatOp splat,
                                   annotation::MarkOp mark,
                                   PatternRewriter &rewriter) {
  Operation *castOp = splat.getSrc().getDefiningOp();
  if (!isa_and_nonnull<arith::FPToSIOp, arith::FPToUIOp>(castOp) ||
      !splat.getSrc().getType().isInteger(8))
    return failure();
  Value x = castOp->getOperand(0);
  auto ty = dyn_cast<FloatType>(x.getType());
  if (!ty || (!ty.isF16() && !ty.isF32()))
    return failure();
  bool isSigned = isa<arith::FPToSIOp>(castOp);
  rewriter.setInsertionPoint(splat);
  Location loc = splat.getLoc();
  auto bound = [&](double value) {
    return rewriter.create<arith::ConstantOp>(loc,
                                              rewriter.getFloatAttr(ty, value));
  };
  Value ordered =
      rewriter.create<arith::CmpFOp>(loc, arith::CmpFPredicate::ORD, x, x);
  x = rewriter.create<arith::SelectOp>(loc, ordered, x, bound(0));
  x = rewriter.create<arith::MaxNumFOp>(loc, x, bound(isSigned ? -128 : 0));
  x = rewriter.create<arith::MinNumFOp>(loc, x, bound(isSigned ? 127 : 255));
  IRMapping mapping;
  mapping.map(castOp->getOperand(0), x);
  Value saturated = rewriter.clone(*castOp, mapping)->getResult(0);
  Value tile =
      rewriter.create<triton::SplatOp>(loc, splat.getType(), saturated);
  replaceSaturatedUses(mark, tile, rewriter);
  return success();
}

// tl.cast(..., overflow_mode="saturate") marks the FP-to-byte conversion.
struct FuseSaturatingByteRound : OpRewritePattern<annotation::MarkOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(annotation::MarkOp mark,
                                PatternRewriter &rewriter) const override {
    auto mode = mark->getAttrOfType<StringAttr>("overflow_mode");
    if (!mode || mode.getValue() != "saturate" || mark->getNumOperands() != 1 ||
        hasAmbiguousSaturationUses(mark))
      return failure();
    if (auto splat = mark->getOperand(0).getDefiningOp<triton::SplatOp>())
      return saturateSplat(splat, mark, rewriter);
    auto castOp = mark->getOperand(0).getDefiningOp<arith::FPToSIOp>();
    if (!castOp)
      return failure();
    auto dst = dyn_cast<RankedTensorType>(castOp.getType());
    if (!dst || !dst.hasStaticShape() || !dst.getElementType().isInteger(8))
      return failure();
    rewriter.setInsertionPoint(castOp);
    hfusion::RoundMode rounding;
    Value src = roundedInt8Source(castOp.getIn(), true, rounding, rewriter);
    if (!src)
      return failure();
    Value result = roundedCast(rewriter, castOp.getLoc(), src, dst, rounding);
    replaceSaturatedUses(mark, result, rewriter);
    return success();
  }
};

// An ordinary narrowing keeps the low byte. A saturating cast is equivalent
// only when explicit bounds keep the rounded float within the signed byte
// range.
struct FuseClampedByteRound : OpRewritePattern<arith::TruncIOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::TruncIOp op,
                                PatternRewriter &rewriter) const override {
    auto dst = dyn_cast<RankedTensorType>(op.getType());
    auto castOp = op.getIn().getDefiningOp<arith::FPToSIOp>();
    if (!dst || !dst.hasStaticShape() || !dst.getElementType().isInteger(8) ||
        !castOp)
      return failure();
    hfusion::RoundMode rounding;
    // With both byte bounds, only NaN can take the zero arm; the byte cast maps
    // NaN to zero.
    Value src = roundedInt8Source(stripInt32WrapGuard(castOp.getIn()), false,
                                  rounding, rewriter);
    if (!src)
      return failure();
    rewriter.replaceOp(op,
                       roundedCast(rewriter, op.getLoc(), src, dst, rounding));
    return success();
  }
};

static Value restoreRintSign(Location loc, Value result, Value input,
                             IRRewriter &rewriter) {
  Type ty = input.getType();
  unsigned width = getElementTypeOrSelf(ty).getIntOrFloatBitWidth();
  IntegerType iTy = rewriter.getIntegerType(width);
  APInt signMask = APInt::getSignMask(width);
  Type bitsTy = iTy;
  TypedAttr maskAttr = rewriter.getIntegerAttr(iTy, signMask);
  if (auto tensor = dyn_cast<RankedTensorType>(ty)) {
    auto tensorBits = tensor.clone(iTy);
    bitsTy = tensorBits;
    maskAttr = DenseElementsAttr::get(tensorBits, signMask);
  }
  Value mask = rewriter.create<arith::ConstantOp>(loc, maskAttr);
  Value bits = rewriter.create<arith::BitcastOp>(loc, bitsTy, input);
  Value sign = rewriter.create<arith::AndIOp>(loc, bits, mask);
  Value roundedBits = rewriter.create<arith::BitcastOp>(loc, bitsTy, result);
  Value signedBits = rewriter.create<arith::OrIOp>(loc, roundedBits, sign);
  return rewriter.create<arith::BitcastOp>(loc, ty, signedBits);
}

static bool usesIgnoreZeroSign(Value value) {
  for (Operation *user : value.getUsers()) {
    if (isa<arith::FPToSIOp, arith::FPToUIOp>(user))
      continue;
    if (auto ext = dyn_cast<arith::ExtFOp>(user)) {
      if (usesIgnoreZeroSign(ext.getResult()))
        continue;
    } else if (isa<triton::BitcastOp, arith::BitcastOp>(user) &&
               getElementTypeOrSelf(value).isF32()) {
      Value bits = user->getResult(0);
      if (llvm::all_of(bits.getUsers(), [&](Operation *use) {
            auto mask = dyn_cast<arith::AndIOp>(use);
            return mask && bitsBeforeSignMask(mask) == bits;
          }))
        continue;
    } else if (auto select = dyn_cast<arith::SelectOp>(user)) {
      if (stripInt32WrapGuard(select) == value &&
          llvm::all_of(select->getUsers(), [](Operation *use) {
            return isa<arith::FPToSIOp, arith::FPToUIOp>(use);
          }))
        continue;
    }
    return false;
  }
  return true;
}

// Scalar loads and canonicalized one-lane tensors do not use vector casts.
// For |x| < 2^23 a same-sign FP32 bias of magnitude 2^23 rounds to unit
// spacing with ties to even. Larger finite FP32 values are already integers.
static void lowerScalarRint(math::RoundEvenOp op, IRRewriter &rewriter) {
  Location loc = op.getLoc();
  Type ty = op.getType();
  Value x = op.getOperand();
  if (!ty.isF32())
    x = rewriter.create<arith::ExtFOp>(loc, rewriter.getF32Type(), x);
  Value positiveBias = rewriter.create<arith::ConstantOp>(
      loc, rewriter.getF32FloatAttr(0x1p23f));
  Value negativeBias = rewriter.create<arith::ConstantOp>(
      loc, rewriter.getF32FloatAttr(-0x1p23f));
  Value zero =
      rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(0.0));
  Value negative =
      rewriter.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT, x, zero);
  Value bias = rewriter.create<arith::SelectOp>(loc, negative, negativeBias,
                                                positiveBias);
  Value sum = rewriter.create<arith::AddFOp>(loc, x, bias);
  Value nearest = rewriter.create<arith::SubFOp>(loc, sum, bias);
  Value below = rewriter.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT,
                                               x, positiveBias);
  Value above = rewriter.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT,
                                               x, negativeBias);
  Value small = rewriter.create<arith::AndIOp>(loc, below, above);
  Value result = rewriter.create<arith::SelectOp>(loc, small, nearest, x);
  if (!ty.isF32())
    result = rewriter.create<arith::TruncFOp>(loc, ty, result);
  if (!usesIgnoreZeroSign(op))
    result = restoreRintSign(loc, result, op.getOperand(), rewriter);
  rewriter.replaceOp(op, result);
}

// The 910B vector unit supports nearest-even F32 -> F32 directly. All
// rounded FP16 and BF16 inputs remain exactly representable in their original
// type.
static void lowerRemainingRint(math::RoundEvenOp op, IRRewriter &rewriter) {
  rewriter.setInsertionPoint(op);
  if (op.getType().isF16() || op.getType().isBF16() || op.getType().isF32())
    return lowerScalarRint(op, rewriter);
  auto ty = dyn_cast<RankedTensorType>(op.getType());
  if (!ty || !ty.hasStaticShape() ||
      !(ty.getElementType().isF16() || ty.getElementType().isBF16() ||
        ty.getElementType().isF32()))
    return;
  auto f32 = ty.clone(rewriter.getF32Type());
  Value x = op.getOperand();
  if (ty != f32)
    x = rewriter.create<arith::ExtFOp>(op.getLoc(), f32, x);
  Value result = roundedCast(rewriter, op.getLoc(), x, f32);
  if (ty != f32)
    result = rewriter.create<arith::TruncFOp>(op.getLoc(), ty, result);
  if (usesIgnoreZeroSign(op)) {
    rewriter.replaceOp(op, result);
    return;
  }
  // F32_F32R can return +0 for a negative input in [-0.5, 0]. Keep
  // the input sign for a floating result (including negative subnormals).
  rewriter.replaceOp(
      op, restoreRintSign(op.getLoc(), result, op.getOperand(), rewriter));
}

static Type withF32ElementType(Type ty, Builder &builder) {
  if (ty.isBF16())
    return builder.getF32Type();
  if (auto ranked = dyn_cast<RankedTensorType>(ty);
      ranked && ranked.getElementType().isBF16())
    return ranked.clone(builder.getF32Type());
  return {};
}

static Operation *exactByteToFloatCast(Value value) {
  if (auto cast = value.getDefiningOp<arith::SIToFPOp>())
    return getElementTypeOrSelf(cast.getIn()).isInteger(8) ? cast.getOperation()
                                                           : nullptr;
  if (auto cast = value.getDefiningOp<arith::UIToFPOp>())
    return getElementTypeOrSelf(cast.getIn()).isInteger(8) ? cast.getOperation()
                                                           : nullptr;
  return nullptr;
}

static Value exactByteFp32Source(Value value) {
  auto trunc = value.getDefiningOp<arith::TruncFOp>();
  if (!trunc || !getElementTypeOrSelf(trunc.getIn()).isF32())
    return {};
  return exactByteToFloatCast(trunc.getIn()) ? trunc.getIn() : Value();
}

static Value stripBf16ViewOps(Value value, Builder &builder,
                              SmallVectorImpl<Operation *> *views = nullptr) {
  while (Operation *op = value.getDefiningOp()) {
    if (!isa<triton::BroadcastOp, triton::ExpandDimsOp, triton::SplatOp,
             triton::ReshapeOp>(op))
      break;
    Value src = op->getOperand(0);
    if (!withF32ElementType(src.getType(), builder))
      break;
    if (views)
      views->push_back(op);
    value = src;
  }
  return value;
}

static bool hasExactByteBf16Source(Value value, Builder &builder) {
  Value base = stripBf16ViewOps(value, builder);
  return exactByteToFloatCast(base) || exactByteFp32Source(base);
}

static Value replayBf16ViewOpInF32(Operation *view, Value src,
                                   PatternRewriter &rewriter) {
  Location loc = view->getLoc();
  Type f32Ty = withF32ElementType(view->getResult(0).getType(), rewriter);
  if (isa<triton::BroadcastOp>(view))
    return rewriter.create<triton::BroadcastOp>(loc, f32Ty, src);
  if (auto expand = dyn_cast<triton::ExpandDimsOp>(view))
    return rewriter.create<triton::ExpandDimsOp>(loc, f32Ty, src,
                                                 expand.getAxisAttr());
  if (isa<triton::SplatOp>(view))
    return rewriter.create<triton::SplatOp>(loc, f32Ty, src);
  auto reshape = cast<triton::ReshapeOp>(view);
  return rewriter.create<triton::ReshapeOp>(loc, f32Ty, src,
                                            reshape.getAllowReorderAttr(),
                                            reshape.getEfficientLayoutAttr());
}

static Value widenBf16MulOperandToF32(Value value, PatternRewriter &rewriter) {
  SmallVector<Operation *> views;
  Value base = stripBf16ViewOps(value, rewriter, &views);
  Value baseF32;
  if (Value existing = exactByteFp32Source(base)) {
    baseF32 = existing;
  } else if (Operation *castOp = exactByteToFloatCast(base)) {
    PatternRewriter::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(castOp);
    Location castLoc = castOp->getLoc();
    Type castF32Ty =
        withF32ElementType(castOp->getResult(0).getType(), rewriter);
    if (isa<arith::SIToFPOp>(castOp))
      baseF32 = rewriter.create<arith::SIToFPOp>(castLoc, castF32Ty,
                                                 castOp->getOperand(0));
    else
      baseF32 = rewriter.create<arith::UIToFPOp>(castLoc, castF32Ty,
                                                 castOp->getOperand(0));
    // Replace the byte->bf16 cast with truncf(byte->f32) so other uses share
    // the widened FP32 value and dead truncf is eliminated when only mulf uses
    // it.
    Value rounded = rewriter.create<arith::TruncFOp>(
        castLoc, castOp->getResult(0).getType(), baseF32);
    rewriter.replaceOp(castOp, rounded);
  } else {
    Type baseF32Ty = withF32ElementType(base.getType(), rewriter);
    baseF32 =
        rewriter.createOrFold<arith::ExtFOp>(base.getLoc(), baseF32Ty, base);
  }
  Value cur = baseF32;
  for (Operation *view : llvm::reverse(views))
    cur = replayBf16ViewOpInF32(view, cur, rewriter);
  return cur;
}

// On 910B/910C, BF16 vector multiply is promoted to FP32 in BiShengIR. Every
// 8-bit integer is exact in BF16 and its product with any BF16 value fits in
// FP32 significand precision (<= 16 <= 24 bits) without FP32 subnormal
// rounding. Carrying the widened FP32 byte into the multiply and rounding only
// the product avoids the intermediate FP32 -> BF16 -> FP32 cast pair while
// preserving bit-exact BF16 semantics.
struct PromoteExactByteBf16Mul : OpRewritePattern<arith::MulFOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::MulFOp op,
                                PatternRewriter &rewriter) const override {
    Type resultTy = op.getType();
    if (!withF32ElementType(resultTy, rewriter))
      return failure();
    if (!hasExactByteBf16Source(op.getLhs(), rewriter) &&
        !hasExactByteBf16Source(op.getRhs(), rewriter))
      return failure();
    Value lhsF32 = widenBf16MulOperandToF32(op.getLhs(), rewriter);
    Value rhsF32 = op.getLhs() == op.getRhs()
                       ? lhsF32
                       : widenBf16MulOperandToF32(op.getRhs(), rewriter);
    Value prodF32 = rewriter.create<arith::MulFOp>(op.getLoc(), lhsF32, rhsF32,
                                                   op.getFastmathAttr());
    rewriter.replaceOpWithNewOp<arith::TruncFOp>(op, resultTy, prodF32);
    return success();
  }
};
static bool isZeroIntTensor(Value v) {
  if (auto splat = v.getDefiningOp<triton::SplatOp>())
    return matchPattern(splat.getSrc(), m_Zero());
  DenseElementsAttr attr;
  if (matchPattern(v, m_Constant(&attr)) && attr.isSplat()) {
    if (auto intAttr = dyn_cast<IntegerAttr>(attr.getSplatValue<Attribute>()))
      return intAttr.getValue().isZero();
  }
  return false;
}

static bool isInt8Dot(triton::DotOp dot) {
  auto aTy = dyn_cast<RankedTensorType>(dot.getA().getType());
  auto bTy = dyn_cast<RankedTensorType>(dot.getB().getType());
  auto cTy = dyn_cast<RankedTensorType>(dot.getType());
  return aTy && bTy && cTy && aTy.getElementType().isInteger(8) &&
         bTy.getElementType().isInteger(8) &&
         cTy.getElementType().isInteger(32);
}

// On 910B/910C (including BiShengIR 2.0.0 / CANN 9.2.1), passing a non-zero
// (e.g. loaded) INT32 accumulator as an scf.for iter_arg directly into an
// i8 x i8 -> i32 dot triggers a crash in hivm-normalize-matmul. Hoist the
// initial accumulator out of pure dot-accumulation loops so the Cube loop
// starts from zero in L0C and adds the initial value once after the loop.
struct HoistInt8DotLoopInit : OpRewritePattern<scf::ForOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rewriter) const override {
    auto yield = dyn_cast<scf::YieldOp>(loop.getBody()->getTerminator());
    if (!yield)
      return failure();
    bool changed = false;
    for (unsigned idx = 0, e = loop.getNumRegionIterArgs(); idx < e; ++idx) {
      BlockArgument iterArg = loop.getRegionIterArg(idx);
      auto tensorTy = dyn_cast<RankedTensorType>(iterArg.getType());
      if (!tensorTy || !tensorTy.hasStaticShape() ||
          !tensorTy.getElementType().isInteger(32) ||
          (tensorTy.getRank() != 2 && tensorTy.getRank() != 3))
        continue;
      Value initVal = loop.getInitArgs()[idx];
      if (isZeroIntTensor(initVal) || !iterArg.hasOneUse())
        continue;
      Value cur = yield.getOperand(idx);
      bool sawDot = false;
      bool validChain = true;
      while (cur != iterArg) {
        auto dot = cur.getDefiningOp<triton::DotOp>();
        if (!dot || !isInt8Dot(dot) || !cur.hasOneUse()) {
          validChain = false;
          break;
        }
        sawDot = true;
        cur = dot.getC();
      }
      if (!validChain || !sawDot)
        continue;

      rewriter.setInsertionPoint(loop);
      auto zeroAttr =
          DenseElementsAttr::get(tensorTy, rewriter.getI32IntegerAttr(0));
      Value zero = rewriter.create<arith::ConstantOp>(loop.getLoc(), zeroAttr);
      rewriter.modifyOpInPlace(loop,
                               [&] { loop.getInitsMutable()[idx].set(zero); });
      Value result = loop.getResult(idx);
      if (!result.use_empty()) {
        rewriter.setInsertionPointAfter(loop);
        Value sum =
            rewriter.create<arith::AddIOp>(loop.getLoc(), result, initVal);
        rewriter.replaceAllUsesExcept(result, sum, sum.getDefiningOp());
      }
      changed = true;
    }
    return success(changed);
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
  patterns.add<TritonModToHFusionConversion>(patterns.getContext());
  patterns.add<TritonConv1dToHFusionConversion>(patterns.getContext());

  auto target = module->getAttrOfType<hacc::TargetAttr>(hacc::TargetAttr::name);
  StringRef arch = target ? target.getTarget().getValue() : StringRef();
  bool on910B =
      arch.starts_with("Ascend910B") || arch.starts_with("Ascend910_93");
  patterns.add<TritonFpToFpToHFusionConversion>(&getContext(), on910B);
  if (on910B)
    patterns.add<LowerScalarUIntToFp32, PackExactHighWord,
                 FuseSaturatingByteRound, FuseClampedByteRound,
                 PromoteExactByteBf16Mul, HoistInt8DotLoopInit>(&getContext());

  // Apply patterns with greedy rewriting
  // This allows patterns to return failure() without causing pass failure
  if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
    signalPassFailure();
    return;
  }
  module.walk([](Operation *op) {
    if (isa<arith::ShLIOp>(op))
      op->removeAttr("ascend.exact_fp32_high_word");
    if (isa<arith::FPToSIOp, arith::FPToUIOp>(op))
      op->removeAttr("ascend.saturate");
  });
  // Lower floating results that survive integer-cast fusion.
  if (on910B) {
    // Discrete stores extract individual lanes. Moving an extract before
    // fptosi would leave the saturation marker on the unused tensor result.
    module.walk([](annotation::MarkOp mark) {
      auto mode = mark->getAttrOfType<StringAttr>("overflow_mode");
      if (!mode || mode.getValue() != "saturate" || mark->getNumOperands() != 1)
        return;
      Value value = mark->getOperand(0);
      if (!isa_and_nonnull<arith::FPToSIOp, arith::FPToUIOp>(
              value.getDefiningOp()) ||
          !getElementTypeOrSelf(value).isInteger(8))
        return;
      for (Operation *user : value.getUsers())
        if (isa<tensor::ExtractOp, tensor::ExtractSliceOp>(user))
          user->setAttr("disable_bubble_up", UnitAttr::get(mark.getContext()));
    });
    IRRewriter rewriter(&getContext());
    module.walk(
        [&](math::RoundEvenOp op) { lowerRemainingRint(op, rewriter); });
  }
}

std::unique_ptr<OperationPass<ModuleOp>>
mlir::triton::createTritonToHFusionPass() {
  return std::make_unique<TritonToHFusionPass>();
}
