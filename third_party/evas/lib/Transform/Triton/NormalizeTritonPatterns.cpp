// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
//===----------------------------------------------------------------------===//
//
// Normalize Triton and surrounding control-flow constructs to the finite set
// of patterns supported by the EVAS lowering pipeline.
//
//===----------------------------------------------------------------------===//

#include "evas/Support/SignedIndexBounds.h"
#include "evas/Transform/Triton/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::evas {
namespace {

static bool isPointerLike(Type type) {
  if (isa<triton::PointerType>(type))
    return true;
  auto shapedType = dyn_cast<ShapedType>(type);
  return shapedType && isa<triton::PointerType>(shapedType.getElementType());
}

// A signed i32 value embeds losslessly into i64. Keep this proof explicit;
// arbitrary i64 inputs and zero-extended u32 values do not satisfy it.
struct SignedIndexOperand {
  Value value;
  TypedAttr constant;
  Type type;

  explicit operator bool() const { return value || constant; }

  Value materialize(PatternRewriter &rewriter, Location loc) const {
    if (!value)
      return arith::ConstantOp::create(rewriter, loc, type, constant);
    if (value.getType() == type)
      return value;
    return arith::TruncIOp::create(rewriter, loc, type, value);
  }
};

static Type narrowI32Type(Type type, MLIRContext *ctx) {
  Type i32 = IntegerType::get(ctx, 32);
  if (auto tensor = dyn_cast<RankedTensorType>(type))
    return tensor.clone(i32);
  return i32;
}

static std::optional<APInt> getSplatIntConstant(Value value) {
  Attribute attr;
  if (!matchPattern(value, m_Constant(&attr)))
    return std::nullopt;
  if (auto integer = dyn_cast<IntegerAttr>(attr))
    return integer.getValue();
  if (auto elements = dyn_cast<DenseIntElementsAttr>(attr);
      elements && elements.isSplat())
    return elements.getSplatValue<APInt>();
  return std::nullopt;
}

// A scalar i64 value replicated across a static tensor (possibly via
// MoveIndexExtensionAfterShape as extsi(splat(i32)) or a splat constant).
struct ScalarSplatI64 {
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

  Value materializeI64(PatternRewriter &rewriter, Location loc) const {
    if (scalarI64)
      return scalarI64;
    if (scalarI32)
      return arith::ExtSIOp::create(rewriter, loc, rewriter.getI64Type(),
                                    scalarI32);
    return arith::ConstantOp::create(rewriter, loc,
                                     rewriter.getI64IntegerAttr(*constant));
  }

  Value materializeI32(PatternRewriter &rewriter, Location loc) const {
    if (scalarI32)
      return scalarI32;
    if (constant.has_value())
      return arith::ConstantOp::create(
          rewriter, loc,
          rewriter.getI32IntegerAttr(static_cast<int32_t>(*constant)));
    return arith::TruncIOp::create(rewriter, loc, rewriter.getI32Type(),
                                   scalarI64);
  }
};

static ScalarSplatI64 matchScalarSplatI64(Value value) {
  auto tensor = dyn_cast<RankedTensorType>(value.getType());
  if (!tensor || !tensor.hasStaticShape() ||
      !tensor.getElementType().isSignlessInteger(64))
    return {};
  if (auto c = getSplatIntConstant(value); c && c->getBitWidth() == 64)
    return {{}, {}, c->getSExtValue()};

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
      if (auto c = getSplatIntConstant(src); c && c->getBitWidth() <= 64)
        return {{}, {}, c->getSExtValue()};
      if (fromExtSI) {
        if (src.getType().isSignlessInteger(32))
          return {{}, src, std::nullopt};
        return {};
      }
      if (src.getType().isSignlessInteger(64))
        return {src, {}, std::nullopt};
      return {};
    }
    if (!fromExtSI) {
      if (auto ext = dyn_cast<arith::ExtSIOp>(def)) {
        auto srcTy = dyn_cast<RankedTensorType>(ext.getIn().getType());
        if (srcTy && srcTy.getElementType().isSignlessInteger(32)) {
          fromExtSI = true;
          cur = ext.getIn();
          if (auto c = getSplatIntConstant(cur); c && c->getBitWidth() == 32)
            return {{}, {}, c->getSExtValue()};
          continue;
        }
      }
    }
    break;
  }
  return {};
}

// Match an affine signed i64 tensor expression:
//   splat(base_i64) + extsi(lane_i32)   (hasExplicitBase = true)
// or pure sign-extended lane:
//   extsi(lane_i32)                     (hasExplicitBase = false, base = 0)
struct AffineSignedI64 {
  ScalarSplatI64 base;
  Value laneI32;
  bool hasExplicitBase = false;

  explicit operator bool() const { return static_cast<bool>(laneI32); }
};

static Value matchSignlessI32ExtSI(Value value) {
  auto ext = value.getDefiningOp<arith::ExtSIOp>();
  if (!ext)
    return {};
  auto srcTy = dyn_cast<RankedTensorType>(ext.getIn().getType());
  auto dstTy = dyn_cast<RankedTensorType>(ext.getType());
  if (!srcTy || !dstTy || !srcTy.hasStaticShape() ||
      !srcTy.getElementType().isSignlessInteger(32) ||
      !dstTy.getElementType().isSignlessInteger(64))
    return {};
  return ext.getIn();
}

static AffineSignedI64 decomposeAffineSignedI64(Value value) {
  auto tensor = dyn_cast<RankedTensorType>(value.getType());
  if (!tensor || !tensor.hasStaticShape() ||
      !tensor.getElementType().isSignlessInteger(64))
    return {};
  if (Value lane = matchSignlessI32ExtSI(value))
    return {ScalarSplatI64{{}, {}, 0}, lane, false};
  if (auto add = value.getDefiningOp<arith::AddIOp>()) {
    for (unsigned side = 0; side < 2; ++side) {
      Value baseOp = add->getOperand(side);
      Value laneOp = add->getOperand(1 - side);
      if (auto base = matchScalarSplatI64(baseOp))
        if (Value lane = matchSignlessI32ExtSI(laneOp))
          return {base, lane, true};
    }
  }
  return {};
}

static bool canDecomposeAffineDivRem(Value lhs, Value rhs,
                                     detail::SignedIndexBounds &proof,
                                     AffineSignedI64 &affineOut,
                                     ScalarSplatI64 &divisorOut,
                                     detail::SignedBounds &laneBoundsOut,
                                     detail::SignedBounds &divisorBoundsOut) {
  affineOut = decomposeAffineSignedI64(lhs);
  if (!affineOut)
    return false;
  divisorOut = matchScalarSplatI64(rhs);
  if (!divisorOut)
    return false;
  auto baseBounds = affineOut.base.bounds(proof);
  laneBoundsOut = proof.get(affineOut.laneI32);
  divisorBoundsOut = divisorOut.bounds(proof);
  if (baseBounds.lo < 0 || laneBoundsOut.lo < 0 || laneBoundsOut.hi > INT32_MAX)
    return false;
  if (__int128(baseBounds.hi) + laneBoundsOut.hi > INT64_MAX)
    return false;
  if (!divisorBoundsOut.fitsI32() ||
      (divisorBoundsOut.lo == 0 && divisorBoundsOut.hi == 0))
    return false;
  return true;
}

static SignedIndexOperand signedIndexOperand(Value input,
                                             PatternRewriter &rewriter,
                                             detail::SignedIndexBounds &proof) {
  Type type = input.getType();
  auto tensor = dyn_cast<RankedTensorType>(type);
  Type element = tensor ? tensor.getElementType() : type;
  if (!element.isSignlessInteger(64) || (tensor && !tensor.hasStaticShape()))
    return {};
  if (auto extension = input.getDefiningOp<arith::ExtSIOp>()) {
    Type source = extension.getIn().getType();
    auto sourceTensor = dyn_cast<RankedTensorType>(source);
    Type sourceElement = sourceTensor ? sourceTensor.getElementType() : source;
    if (sourceElement.isSignlessInteger(32))
      return {extension.getIn(), {}, source};
  }
  Attribute attr;
  Type narrow = narrowI32Type(type, rewriter.getContext());
  if (!matchPattern(input, m_Constant(&attr))) {
    if (proof.wordDerived(input) && proof.get(input).fitsI32())
      return {input, {}, narrow};
    return {};
  }
  if (auto scalar = dyn_cast<IntegerAttr>(attr)) {
    if (scalar.getValue().isSignedIntN(32))
      return {{}, rewriter.getI32IntegerAttr(scalar.getInt()), narrow};
  } else if (auto elements = dyn_cast<DenseIntElementsAttr>(attr)) {
    if (elements.isSplat()) {
      APInt value = elements.getSplatValue<APInt>();
      if (value.isSignedIntN(32))
        return {{},
                DenseElementsAttr::get(
                    cast<RankedTensorType>(narrow),
                    rewriter.getI32IntegerAttr(value.getSExtValue())),
                narrow};
    } else {
      SmallVector<APInt> values;
      for (const APInt &value : elements.getValues<APInt>()) {
        if (!value.isSignedIntN(32))
          return {};
        values.push_back(value.trunc(32));
      }
      return {{},
              DenseElementsAttr::get(cast<RankedTensorType>(narrow), values),
              narrow};
    }
  }
  return {};
}

// Reordering/replicating elements commutes with sign extension. Expose the
// extension to later selection/division rules instead of losing its proof.
template <typename Op>
struct MoveIndexExtensionAfterShape : public OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(Op op,
                                PatternRewriter &rewriter) const override {
    auto extension = op->getOperand(0).template getDefiningOp<arith::ExtSIOp>();
    auto result = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!extension || !result || !result.getElementType().isInteger(64))
      return failure();
    Type source = extension.getIn().getType();
    auto sourceTensor = dyn_cast<RankedTensorType>(source);
    if (!(sourceTensor ? sourceTensor.getElementType() : source).isInteger(32))
      return failure();
    IRMapping mapping;
    mapping.map(op->getOperand(0), extension.getIn());
    Operation *narrow = rewriter.clone(*op, mapping);
    narrow->getResult(0).setType(result.clone(rewriter.getI32Type()));
    rewriter.replaceOpWithNewOp<arith::ExtSIOp>(op, result,
                                                narrow->getResult(0));
    return success();
  }
};

// Shape/layout-only ops commute with adding a scalar splat base to a
// sign-extended lane tensor:
//   shape(splat(base_i64) + extsi(lane_i32))
//     -> splat(base_i64) + extsi(shape(lane_i32))
// Keeping 2D/ND tiled affine indices (e.g. rm[:, None] * N + rn[None, :]) in
// canonical affine form enables downstream mul/add/cmp/div/gather patterns.
template <typename Op>
struct DistributeShapeOverAffineAdd : public OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(Op op,
                                PatternRewriter &rewriter) const override {
    auto result = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!result || !result.hasStaticShape() ||
        !result.getElementType().isSignlessInteger(64))
      return failure();
    auto affine = decomposeAffineSignedI64(op->getOperand(0));
    if (!affine || !affine.hasExplicitBase)
      return failure();

    Location loc = op.getLoc();
    IRMapping mapping;
    mapping.map(op->getOperand(0), affine.laneI32);
    Operation *narrow = rewriter.clone(*op, mapping);
    narrow->getResult(0).setType(result.clone(rewriter.getI32Type()));
    Value lane64 =
        arith::ExtSIOp::create(rewriter, loc, result, narrow->getResult(0));
    Value baseScalar = affine.base.materializeI64(rewriter, loc);
    Value baseT = triton::SplatOp::create(rewriter, loc, result, baseScalar);
    rewriter.replaceOpWithNewOp<arith::AddIOp>(op, baseT, lane64);
    return success();
  }
};

struct SelectSignedIndices : public OpRewritePattern<arith::SelectOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SelectOp op,
                                PatternRewriter &rewriter) const override {
    detail::SignedIndexBounds proof(op);
    if (!proof.safePredicate(op.getCondition()))
      return failure();
    auto yes = signedIndexOperand(op.getTrueValue(), rewriter, proof);
    auto no = signedIndexOperand(op.getFalseValue(), rewriter, proof);
    if (!yes || !no)
      return failure();
    Value selected =
        arith::SelectOp::create(rewriter, op.getLoc(), op.getCondition(),
                                yes.materialize(rewriter, op.getLoc()),
                                no.materialize(rewriter, op.getLoc()));
    rewriter.replaceOpWithNewOp<arith::ExtSIOp>(op, op.getType(), selected);
    return success();
  }
};

template <typename Op>
struct MinMaxSignedIndices : public OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(Op op,
                                PatternRewriter &rewriter) const override {
    detail::SignedIndexBounds proof(op);
    auto lhs = signedIndexOperand(op.getLhs(), rewriter, proof);
    auto rhs = signedIndexOperand(op.getRhs(), rewriter, proof);
    if (!lhs || !rhs)
      return failure();
    Value result = Op::create(rewriter, op.getLoc(),
                              lhs.materialize(rewriter, op.getLoc()),
                              rhs.materialize(rewriter, op.getLoc()));
    rewriter.template replaceOpWithNewOp<arith::ExtSIOp>(op, op.getType(),
                                                         result);
    return success();
  }
};

struct CompareSignedIndices : public OpRewritePattern<arith::CmpIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::CmpIOp op,
                                PatternRewriter &rewriter) const override {
    detail::SignedIndexBounds proof(op);
    auto lhs = signedIndexOperand(op.getLhs(), rewriter, proof);
    auto rhs = signedIndexOperand(op.getRhs(), rewriter, proof);
    if (!lhs || !rhs)
      return failure();
    // Sign extension preserves both signed order and unsigned bit-pattern
    // order, including comparisons between negative and nonnegative values.
    rewriter.replaceOpWithNewOp<arith::CmpIOp>(
        op, op.getPredicate(), lhs.materialize(rewriter, op.getLoc()),
        rhs.materialize(rewriter, op.getLoc()));
    return success();
  }
};

// Ring operations commute with truncation when their full result is proved
// representable in i32. In particular, proof of the result does not require
// guessing that a pointer, allocation or runtime index fits in one word.
template <typename Op>
struct BoundedIndexArithmetic : public OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(Op op,
                                PatternRewriter &rewriter) const override {
    Type type = op.getType();
    auto tensor = dyn_cast<RankedTensorType>(type);
    Type element = tensor ? tensor.getElementType() : type;
    detail::SignedIndexBounds proof(op);
    if (!element.isSignlessInteger(64) ||
        (tensor && !tensor.hasStaticShape()) ||
        !proof.wordDerived(op.getResult()) ||
        !proof.get(op.getResult()).fitsI32())
      return failure();
    Type narrow = narrowI32Type(type, rewriter.getContext());
    SmallVector<Value> operands;
    if constexpr (std::is_same_v<Op, arith::DivSIOp> ||
                  std::is_same_v<Op, arith::RemSIOp>) {
      auto divisor = getSplatIntConstant(op.getRhs());
      if (!divisor || !divisor->isStrictlyPositive() ||
          !divisor->isSignedIntN(32))
        return failure();
      auto lhs = signedIndexOperand(op.getLhs(), rewriter, proof);
      auto rhs = signedIndexOperand(op.getRhs(), rewriter, proof);
      if (!lhs || !rhs)
        return failure();
      operands = {lhs.materialize(rewriter, op.getLoc()),
                  rhs.materialize(rewriter, op.getLoc())};
    } else {
      for (Value input : op->getOperands())
        operands.push_back(
            arith::TruncIOp::create(rewriter, op.getLoc(), narrow, input));
    }
    Value result = Op::create(rewriter, op.getLoc(), operands[0], operands[1]);
    rewriter.template replaceOpWithNewOp<arith::ExtSIOp>(op, type, result);
    return success();
  }
};

/// The SDK cannot lower arith.mului_extended, which the shared conversion
/// normally creates for tt.mulhiui. Use exact 16-bit partial products instead;
/// all intermediate sums fit in 32 bits and require no vector i64 arithmetic.
struct UnsignedMultiplyHighToWordProducts
    : public OpRewritePattern<triton::MulhiUIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::MulhiUIOp op,
                                PatternRewriter &rewriter) const override {
    Type type = op.getType();
    auto tensorType = dyn_cast<RankedTensorType>(type);
    Type element = tensorType ? tensorType.getElementType() : type;
    if (!element.isInteger(32))
      return failure();
    Location loc = op.getLoc();
    auto constant = [&](int32_t value) -> Value {
      Attribute attr = rewriter.getIntegerAttr(element, value);
      if (tensorType)
        attr = DenseElementsAttr::get(tensorType, attr);
      return arith::ConstantOp::create(rewriter, loc, type,
                                       cast<TypedAttr>(attr));
    };
    Value mask = constant(65535), shift = constant(16);
    auto low = [&](Value value) -> Value {
      return arith::AndIOp::create(rewriter, loc, value, mask);
    };
    auto high = [&](Value value) -> Value {
      return arith::ShRUIOp::create(rewriter, loc, value, shift);
    };
    auto mul = [&](Value a, Value b) -> Value {
      return arith::MulIOp::create(rewriter, loc, a, b);
    };
    auto add = [&](Value a, Value b) -> Value {
      return arith::AddIOp::create(rewriter, loc, a, b);
    };
    Value a0 = low(op.getOperand(0)), a1 = high(op.getOperand(0));
    Value b0 = low(op.getOperand(1)), b1 = high(op.getOperand(1));
    Value t = add(mul(a1, b0), high(mul(a0, b0)));
    Value middle = add(mul(a0, b1), low(t));
    rewriter.replaceOp(op, add(add(mul(a1, b1), high(t)), high(middle)));
    return success();
  }
};

/// VISA supports arithmetic min/max reductions, not bitwise AND/OR reducers.
/// For boolean inputs these are exactly min/max of their 0/1 encodings.
struct BooleanReduceToMinMax : public OpRewritePattern<triton::ReduceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::ReduceOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getNumOperands() != 1 || op.getNumResults() != 1)
      return failure();
    auto inputType = dyn_cast<RankedTensorType>(op.getOperand(0).getType());
    auto outputType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!inputType || !outputType || !inputType.getElementType().isInteger(1))
      return failure();
    Block *body = op.getBody();
    if (body->getOperations().size() != 2)
      return failure();
    Operation &combine = body->front();
    bool any = isa<arith::OrIOp>(combine);
    if (!any && !isa<arith::AndIOp>(combine))
      return failure();
    if (combine.getOperand(0) != body->getArgument(0) ||
        combine.getOperand(1) != body->getArgument(1) ||
        body->getTerminator()->getOperand(0) != combine.getResult(0))
      return failure();

    Location loc = op.getLoc();
    auto floatInputType = inputType.clone(rewriter.getF32Type());
    auto floatOutputType = outputType.clone(rewriter.getF32Type());
    Value input = arith::UIToFPOp::create(rewriter, loc, floatInputType,
                                          op.getOperand(0));
    auto reduce =
        triton::ReduceOp::create(rewriter, loc, TypeRange{floatOutputType},
                                 ValueRange{input}, op.getAxis());
    Block &newBody = reduce->getRegion(0).emplaceBlock();
    Value lhs = newBody.addArgument(rewriter.getF32Type(), loc);
    Value rhs = newBody.addArgument(rewriter.getF32Type(), loc);
    rewriter.setInsertionPointToStart(&newBody);
    Value value =
        any ? arith::MaximumFOp::create(rewriter, loc, lhs, rhs).getResult()
            : arith::MinimumFOp::create(rewriter, loc, lhs, rhs).getResult();
    triton::ReduceReturnOp::create(rewriter, loc, value);
    rewriter.setInsertionPointAfter(reduce);
    Value zero = arith::ConstantOp::create(
        rewriter, loc, floatOutputType, rewriter.getZeroAttr(floatOutputType));
    rewriter.replaceOpWithNewOp<arith::CmpFOp>(op, arith::CmpFPredicate::ONE,
                                               reduce->getResult(0), zero);
    return success();
  }
};

/// Keep branch-local pointer work in zero-or-one-trip loops, which shared
/// pointer analysis supports. A passthrough else supplies the initial values;
/// otherwise only result-free branches are normalized, using two complementary
/// loops without merging values or speculating memory accesses.
struct IfWithPointerWorkToZeroOrOneTripFor
    : public OpRewritePattern<scf::IfOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::IfOp ifOp,
                                PatternRewriter &rewriter) const override {
    if (ifOp.getThenRegion().getBlocks().size() != 1 ||
        (ifOp.elseBlock() && ifOp.getElseRegion().getBlocks().size() != 1))
      return failure();

    Block *thenBlock = ifOp.thenBlock();
    Block *elseBlock = ifOp.elseBlock();
    auto thenYield = dyn_cast<scf::YieldOp>(thenBlock->getTerminator());
    auto elseYield = elseBlock
                         ? dyn_cast<scf::YieldOp>(elseBlock->getTerminator())
                         : scf::YieldOp{};
    if (!thenYield || (elseBlock && !elseYield) ||
        thenYield.getNumOperands() != ifOp.getNumResults() ||
        (elseYield && elseYield.getNumOperands() != ifOp.getNumResults()) ||
        (!elseBlock && ifOp.getNumResults() != 0))
      return failure();

    // Keep pointer values local to the normalized body.  Loop-carried pointer
    // values would still require downstream base-pointer merging semantics.
    if (llvm::any_of(ifOp.getResultTypes(), isPointerLike) ||
        (elseYield && llvm::any_of(elseYield.getOperandTypes(), isPointerLike)))
      return failure();

    bool containsAddPtr = false;
    thenBlock->walk([&](triton::AddPtrOp) { containsAddPtr = true; });
    if (elseBlock)
      elseBlock->walk([&](triton::AddPtrOp) { containsAddPtr = true; });
    if (!containsAddPtr)
      return failure();

    // A result-free if without else is already a zero-or-one execution guard,
    // including nested die-local tail guards. Never speculate its loads.
    bool passthroughElse = !elseBlock || elseBlock->getOperations().size() == 1;
    if (!passthroughElse && ifOp.getNumResults() != 0)
      return failure();

    Location loc = ifOp.getLoc();
    Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value one = arith::ConstantIndexOp::create(rewriter, loc, 1);
    Value upperBound =
        arith::SelectOp::create(rewriter, loc, ifOp.getCondition(), one, zero);

    auto cloneBranchIntoLoop = [&](Block *branch, Value upper,
                                   ValueRange init) {
      auto loop = scf::ForOp::create(rewriter, loc, zero, upper, one, init);
      if (init.empty())
        rewriter.eraseOp(loop.getBody()->getTerminator());
      IRMapping mapping;
      rewriter.setInsertionPointToEnd(loop.getBody());
      for (Operation &op : branch->without_terminator())
        rewriter.clone(op, mapping);

      SmallVector<Value> yieldedValues;
      for (Value value : branch->getTerminator()->getOperands())
        yieldedValues.push_back(mapping.lookupOrDefault(value));
      scf::YieldOp::create(rewriter, loc, yieldedValues);
      rewriter.setInsertionPointAfter(loop);
      return loop;
    };

    auto loop = cloneBranchIntoLoop(
        thenBlock, upperBound,
        elseYield ? ValueRange(elseYield.getOperands()) : ValueRange{});
    if (!passthroughElse) {
      Value elseUpperBound = arith::SelectOp::create(
          rewriter, loc, ifOp.getCondition(), zero, one);
      loop = cloneBranchIntoLoop(elseBlock, elseUpperBound, ValueRange{});
    }
    rewriter.replaceOp(ifOp, loop.getResults());
    return success();
  }
};

// Compare an affine signed i64 tensor (splat(base_i64) + extsi(lane_i32))
// against a scalar i64 splat limit without vector i64 comparisons.
// Because lane lies in [L, H] with L > INT32_MIN and H < INT32_MAX, and
// base + [L, H] does not overflow i64, clamping (limit - base) into
// [L - 1, H + 1] preserves exact 64-bit ordering for all signed predicates and
// eq/ne across the complete i64 domain of limit.
struct CompareAffineSignedIndices : public OpRewritePattern<arith::CmpIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::CmpIOp op,
                                PatternRewriter &rewriter) const override {
    auto tensor = dyn_cast<RankedTensorType>(op.getLhs().getType());
    if (!tensor || !tensor.hasStaticShape() ||
        !tensor.getElementType().isSignlessInteger(64))
      return failure();

    auto pred = op.getPredicate();
    using P = arith::CmpIPredicate;
    auto isSupportedPred = [](P p) {
      return p == P::slt || p == P::sle || p == P::sgt || p == P::sge ||
             p == P::eq || p == P::ne;
    };
    if (!isSupportedPred(pred))
      return failure();

    detail::SignedIndexBounds proof(op);
    // Keep the direct i32 narrowing path whenever both operands already fit.
    if (signedIndexOperand(op.getLhs(), rewriter, proof) &&
        signedIndexOperand(op.getRhs(), rewriter, proof))
      return failure();

    AffineSignedI64 affine;
    ScalarSplatI64 limit;
    if (auto a = decomposeAffineSignedI64(op.getLhs())) {
      if (auto lim = matchScalarSplatI64(op.getRhs())) {
        affine = a;
        limit = lim;
      }
    }
    if (!affine) {
      if (auto a = decomposeAffineSignedI64(op.getRhs())) {
        if (auto lim = matchScalarSplatI64(op.getLhs())) {
          affine = a;
          limit = lim;
          if (pred == P::slt)
            pred = P::sgt;
          else if (pred == P::sle)
            pred = P::sge;
          else if (pred == P::sgt)
            pred = P::slt;
          else if (pred == P::sge)
            pred = P::sle;
        }
      }
    }
    if (!affine || !limit)
      return failure();

    auto baseBounds = affine.base.bounds(proof);
    auto laneBounds = proof.get(affine.laneI32);
    if (laneBounds.lo <= INT32_MIN || laneBounds.hi >= INT32_MAX)
      return failure();
    if (__int128(baseBounds.lo) + laneBounds.lo < INT64_MIN ||
        __int128(baseBounds.hi) + laneBounds.hi > INT64_MAX)
      return failure();

    Location loc = op.getLoc();
    Type i32 = rewriter.getI32Type();
    Type i64 = rewriter.getI64Type();
    Value limitVal = limit.materializeI64(rewriter, loc);
    Value loBound, hiBound, diff64;
    if (affine.base.isZero()) {
      loBound = arith::ConstantOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(laneBounds.lo));
      hiBound = arith::ConstantOp::create(
          rewriter, loc, rewriter.getI64IntegerAttr(laneBounds.hi));
      diff64 = limitVal;
    } else {
      Value baseVal = affine.base.materializeI64(rewriter, loc);
      loBound = laneBounds.lo == 0
                    ? baseVal
                    : arith::AddIOp::create(
                          rewriter, loc, baseVal,
                          arith::ConstantOp::create(
                              rewriter, loc,
                              rewriter.getI64IntegerAttr(laneBounds.lo)))
                          .getResult();
      hiBound = laneBounds.hi == 0
                    ? baseVal
                    : arith::AddIOp::create(
                          rewriter, loc, baseVal,
                          arith::ConstantOp::create(
                              rewriter, loc,
                              rewriter.getI64IntegerAttr(laneBounds.hi)))
                          .getResult();
      diff64 = arith::SubIOp::create(rewriter, loc, limitVal, baseVal);
    }

    Value ltLo =
        arith::CmpIOp::create(rewriter, loc, P::slt, limitVal, loBound);
    Value gtHi =
        arith::CmpIOp::create(rewriter, loc, P::sgt, limitVal, hiBound);
    Value diff32 = arith::TruncIOp::create(rewriter, loc, i32, diff64);
    Value loSentinel = arith::ConstantOp::create(
        rewriter, loc,
        rewriter.getI32IntegerAttr(static_cast<int32_t>(laneBounds.lo - 1)));
    Value hiSentinel = arith::ConstantOp::create(
        rewriter, loc,
        rewriter.getI32IntegerAttr(static_cast<int32_t>(laneBounds.hi + 1)));
    Value clampedHi =
        arith::SelectOp::create(rewriter, loc, gtHi, hiSentinel, diff32);
    Value bound32 =
        arith::SelectOp::create(rewriter, loc, ltLo, loSentinel, clampedHi);
    // Redundant scalar clamp makes the [L - 1, H + 1] bound explicit to
    // SignedIndexBounds so downstream comparison lowering can use the exact
    // fp32 single-op fast path when L - 1 and H + 1 fit within [-2^24, 2^24].
    bound32 = arith::MaxSIOp::create(rewriter, loc, bound32, loSentinel);
    bound32 = arith::MinSIOp::create(rewriter, loc, bound32, hiSentinel);

    auto i32TensorTy = tensor.clone(i32);
    Value boundTensor =
        triton::SplatOp::create(rewriter, loc, i32TensorTy, bound32);
    rewriter.replaceOpWithNewOp<arith::CmpIOp>(op, pred, affine.laneI32,
                                               boundTensor);
    return success();
  }
};

// Fold explicit affine i64 remainder `x - (x / d) * d` into `x % d` before
// affine division lowers `x / d`, so both share the exact scalar/u32 split.
struct ExpandedAffineRemainder : public OpRewritePattern<arith::SubIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SubIOp op,
                                PatternRewriter &rewriter) const override {
    auto tensor = dyn_cast<RankedTensorType>(op.getType());
    if (!tensor || !tensor.hasStaticShape() ||
        !tensor.getElementType().isSignlessInteger(64))
      return failure();
    auto mul = op.getRhs().getDefiningOp<arith::MulIOp>();
    if (!mul)
      return failure();
    auto div = mul.getLhs().getDefiningOp<arith::DivSIOp>();
    Value scale = mul.getRhs();
    if (!div) {
      div = mul.getRhs().getDefiningOp<arith::DivSIOp>();
      scale = mul.getLhs();
    }
    if (!div || div.getLhs() != op.getLhs() || div.getRhs() != scale)
      return failure();

    detail::SignedIndexBounds proof(op);
    AffineSignedI64 affine;
    ScalarSplatI64 divisor;
    detail::SignedBounds laneBounds, divisorBounds;
    if (!canDecomposeAffineDivRem(op.getLhs(), scale, proof, affine, divisor,
                                  laneBounds, divisorBounds))
      return failure();
    // Leave cases handled directly by BoundedIndexArithmetic untouched.
    if (proof.wordDerived(div.getResult()) &&
        proof.get(div.getResult()).fitsI32()) {
      auto c = getSplatIntConstant(scale);
      if (c && c->isStrictlyPositive() && c->isSignedIntN(32) &&
          signedIndexOperand(op.getLhs(), rewriter, proof) &&
          signedIndexOperand(scale, rewriter, proof))
        return failure();
    }
    rewriter.replaceOpWithNewOp<arith::RemSIOp>(op, op.getLhs(), scale);
    return success();
  }
};

// Reconstruct `x` from `(x / d) * d + (x % d)` on affine i64 indices so
// output-index expressions like `row * n_cols + col` stay in canonical form.
struct FoldDivMulPlusRem : public OpRewritePattern<arith::AddIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::AddIOp op,
                                PatternRewriter &rewriter) const override {
    auto tensor = dyn_cast<RankedTensorType>(op.getType());
    if (!tensor || !tensor.hasStaticShape() ||
        !tensor.getElementType().isSignlessInteger(64))
      return failure();
    for (unsigned side = 0; side < 2; ++side) {
      auto mul = op->getOperand(side).getDefiningOp<arith::MulIOp>();
      auto rem = op->getOperand(1 - side).getDefiningOp<arith::RemSIOp>();
      if (!mul || !rem)
        continue;
      auto div = mul.getLhs().getDefiningOp<arith::DivSIOp>();
      Value scale = mul.getRhs();
      if (!div) {
        div = mul.getRhs().getDefiningOp<arith::DivSIOp>();
        scale = mul.getLhs();
      }
      if (!div || div.getLhs() != rem.getLhs() || div.getRhs() != scale ||
          rem.getRhs() != scale)
        continue;
      detail::SignedIndexBounds proof(op);
      AffineSignedI64 affine;
      ScalarSplatI64 divisor;
      detail::SignedBounds laneBounds, divisorBounds;
      if (!canDecomposeAffineDivRem(rem.getLhs(), scale, proof, affine, divisor,
                                    laneBounds, divisorBounds))
        continue;
      rewriter.replaceOp(op, rem.getLhs());
      return success();
    }
    return failure();
  }
};

// Decompose non-negative affine i64 division/remainder by a scalar i32-range
// divisor into exact scalar i64 quotient/remainder plus bit-exact vector u32
// division:
//   base + lane = q0 * |d| + (r0 + lane),   0 <= r0 < |d| <= 2^31
//   r0 + lane <= (2^31 - 1) + (2^31 - 1) < 2^32   (exact in u32)
//   dq = (r0 + lane) /u |d|  in [0, lane_hi]
//   rem = (r0 + lane) - dq * |d|  in [0, |d| - 1] <= INT32_MAX
// For signed negative d, shifting base_row = -q0 - H and delta_row = H - dq
// keeps delta_row in [0, H] (non-negative for TE gather/scatter) while
// base_row + delta_row == -(q0 + dq) == (base + lane) / d exactly.
template <typename Op>
struct AffineDivRemSignedIndices : public OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(Op op,
                                PatternRewriter &rewriter) const override {
    auto tensor = dyn_cast<RankedTensorType>(op.getType());
    if (!tensor || !tensor.hasStaticShape() ||
        !tensor.getElementType().isSignlessInteger(64))
      return failure();

    detail::SignedIndexBounds proof(op);
    // Defer to BoundedIndexArithmetic when it already applies directly.
    if (proof.wordDerived(op.getResult()) &&
        proof.get(op.getResult()).fitsI32()) {
      auto c = getSplatIntConstant(op.getRhs());
      if (c && c->isStrictlyPositive() && c->isSignedIntN(32) &&
          signedIndexOperand(op.getLhs(), rewriter, proof) &&
          signedIndexOperand(op.getRhs(), rewriter, proof))
        return failure();
    }

    AffineSignedI64 affine;
    ScalarSplatI64 divisor;
    detail::SignedBounds laneBounds, divisorBounds;
    if (!canDecomposeAffineDivRem(op.getLhs(), op.getRhs(), proof, affine,
                                  divisor, laneBounds, divisorBounds))
      return failure();

    Location loc = op.getLoc();
    Type i32 = rewriter.getI32Type();
    Type i64 = rewriter.getI64Type();
    auto i32TensorTy = tensor.clone(i32);
    auto i1TensorTy = tensor.clone(rewriter.getI1Type());

    Value d64 = divisor.materializeI64(rewriter, loc);
    bool dKnownPositive = divisorBounds.lo > 0;
    Value c0I64, isNeg, absD;
    if (dKnownPositive) {
      absD = d64;
    } else {
      c0I64 = arith::ConstantOp::create(rewriter, loc,
                                        rewriter.getI64IntegerAttr(0));
      isNeg = arith::CmpIOp::create(rewriter, loc, arith::CmpIPredicate::slt,
                                    d64, c0I64);
      Value negD = arith::SubIOp::create(rewriter, loc, c0I64, d64);
      absD = arith::SelectOp::create(rewriter, loc, isNeg, negD, d64);
    }

    Value q0Abs;
    Value sumT;
    if (affine.base.isZero()) {
      sumT = affine.laneI32;
    } else {
      Value base64 = affine.base.materializeI64(rewriter, loc);
      q0Abs = arith::DivSIOp::create(rewriter, loc, base64, absD);
      Value prod = arith::MulIOp::create(rewriter, loc, q0Abs, absD);
      Value r0 = arith::SubIOp::create(rewriter, loc, base64, prod);
      Value r0I32 = arith::TruncIOp::create(rewriter, loc, i32, r0);
      Value r0T = triton::SplatOp::create(rewriter, loc, i32TensorTy, r0I32);
      sumT = arith::AddIOp::create(rewriter, loc, r0T, affine.laneI32);
    }

    Value absDI32;
    if (divisor.constant.has_value()) {
      int64_t absVal =
          *divisor.constant < 0 ? -*divisor.constant : *divisor.constant;
      absDI32 = arith::ConstantOp::create(
          rewriter, loc,
          rewriter.getI32IntegerAttr(static_cast<int32_t>(absVal)));
    } else {
      absDI32 = arith::TruncIOp::create(rewriter, loc, i32, absD);
    }
    Value absDT = triton::SplatOp::create(rewriter, loc, i32TensorTy, absDI32);

    if constexpr (std::is_same_v<Op, arith::RemSIOp>) {
      if (divisor.constant.has_value()) {
        uint64_t absVal = static_cast<uint64_t>(
            *divisor.constant < 0 ? -*divisor.constant : *divisor.constant);
        if (absVal > 0 && (absVal & (absVal - 1)) == 0) {
          Value remT = arith::RemUIOp::create(rewriter, loc, sumT, absDT);
          rewriter.replaceOpWithNewOp<arith::ExtSIOp>(op, tensor, remT);
          return success();
        }
      }
      Value dq = arith::DivUIOp::create(rewriter, loc, sumT, absDT);
      Value prodT = arith::MulIOp::create(rewriter, loc, dq, absDT);
      Value remT = arith::SubIOp::create(rewriter, loc, sumT, prodT);
      rewriter.replaceOpWithNewOp<arith::ExtSIOp>(op, tensor, remT);
      return success();
    } else {
      Value dq = arith::DivUIOp::create(rewriter, loc, sumT, absDT);

      // Fold any expanded-remainder consumers `x - (op * d)` before replacing
      // `op`, so worklist order cannot strand `muli`/`subi` on i64 tensors.
      SmallVector<arith::SubIOp> expandedRems;
      for (Operation *user : op->getUsers()) {
        auto mul = dyn_cast<arith::MulIOp>(user);
        if (!mul)
          continue;
        Value other =
            mul.getLhs() == op.getResult() ? mul.getRhs() : mul.getLhs();
        if (other != op.getRhs())
          continue;
        for (Operation *mulUser : mul->getUsers()) {
          if (auto sub = dyn_cast<arith::SubIOp>(mulUser);
              sub && sub.getLhs() == op.getLhs() &&
              sub.getRhs() == mul.getResult())
            expandedRems.push_back(sub);
        }
      }
      if (!expandedRems.empty()) {
        Value prodT = arith::MulIOp::create(rewriter, loc, dq, absDT);
        Value remT = arith::SubIOp::create(rewriter, loc, sumT, prodT);
        Value rem64 = arith::ExtSIOp::create(rewriter, loc, tensor, remT);
        for (arith::SubIOp sub : expandedRems)
          rewriter.replaceOp(sub, rem64);
      }

      if (dKnownPositive) {
        Value dq64 = arith::ExtSIOp::create(rewriter, loc, tensor, dq);
        if (affine.base.isZero()) {
          rewriter.replaceOp(op, dq64);
          return success();
        }
        Value baseT = triton::SplatOp::create(rewriter, loc, tensor, q0Abs);
        rewriter.replaceOpWithNewOp<arith::AddIOp>(op, baseT, dq64);
        return success();
      }

      int64_t maxLane = laneBounds.hi;
      Value baseRow;
      if (affine.base.isZero()) {
        Value negH = arith::ConstantOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(-maxLane));
        baseRow = arith::SelectOp::create(rewriter, loc, isNeg, negH, c0I64);
      } else {
        Value negQ0 = arith::SubIOp::create(rewriter, loc, c0I64, q0Abs);
        Value cHI64 = arith::ConstantOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(maxLane));
        Value negQ0Shifted = arith::SubIOp::create(rewriter, loc, negQ0, cHI64);
        baseRow =
            arith::SelectOp::create(rewriter, loc, isNeg, negQ0Shifted, q0Abs);
      }
      Value hT = arith::ConstantOp::create(
          rewriter, loc, i32TensorTy,
          DenseElementsAttr::get(
              i32TensorTy,
              rewriter.getI32IntegerAttr(static_cast<int32_t>(maxLane))));
      Value flippedDq = arith::SubIOp::create(rewriter, loc, hT, dq);
      Value isNegT = triton::SplatOp::create(rewriter, loc, i1TensorTy, isNeg);
      Value deltaRow =
          arith::SelectOp::create(rewriter, loc, isNegT, flippedDq, dq);
      Value baseRowT = triton::SplatOp::create(rewriter, loc, tensor, baseRow);
      Value deltaRow64 =
          arith::ExtSIOp::create(rewriter, loc, tensor, deltaRow);
      rewriter.replaceOpWithNewOp<arith::AddIOp>(op, baseRowT, deltaRow64);
      return success();
    }
  }
};

// Distribute scalar stride multiplication across an affine signed i64 index
// `(splat(base) + extsi(lane)) * splat(scale)` when `lane * scale` fits i32
// and stays non-negative.
struct DistributeAffineScalarMul : public OpRewritePattern<arith::MulIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::MulIOp op,
                                PatternRewriter &rewriter) const override {
    auto tensor = dyn_cast<RankedTensorType>(op.getType());
    if (!tensor || !tensor.hasStaticShape() ||
        !tensor.getElementType().isSignlessInteger(64))
      return failure();

    AffineSignedI64 affine;
    ScalarSplatI64 scale;
    for (unsigned side = 0; side < 2; ++side) {
      auto a = decomposeAffineSignedI64(op->getOperand(side));
      if (!a || !a.hasExplicitBase)
        continue;
      auto s = matchScalarSplatI64(op->getOperand(1 - side));
      if (!s)
        continue;
      affine = a;
      scale = s;
      break;
    }
    if (!affine || !scale)
      return failure();

    detail::SignedIndexBounds proof(op);
    auto laneBounds = proof.get(affine.laneI32);
    auto scaleBounds = scale.bounds(proof);
    if (!scaleBounds.fitsI32() || scaleBounds.lo < 0 || laneBounds.lo < 0)
      return failure();
    if (__int128(laneBounds.hi) * scaleBounds.hi > INT32_MAX)
      return failure();

    Location loc = op.getLoc();
    auto i32TensorTy = tensor.clone(rewriter.getI32Type());
    Value baseMul = arith::MulIOp::create(
        rewriter, loc, affine.base.materializeI64(rewriter, loc),
        scale.materializeI64(rewriter, loc));
    Value scaleI32T = triton::SplatOp::create(
        rewriter, loc, i32TensorTy, scale.materializeI32(rewriter, loc));
    Value laneMul =
        arith::MulIOp::create(rewriter, loc, affine.laneI32, scaleI32T);
    Value baseT = triton::SplatOp::create(rewriter, loc, tensor, baseMul);
    Value laneMul64 = arith::ExtSIOp::create(rewriter, loc, tensor, laneMul);
    rewriter.replaceOpWithNewOp<arith::AddIOp>(op, baseT, laneMul64);
    return success();
  }
};

// Combine sums involving affine signed i64 indices while keeping the vector
// lane component losslessly representable in signed i32.
struct CombineAffineSignedAdd : public OpRewritePattern<arith::AddIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::AddIOp op,
                                PatternRewriter &rewriter) const override {
    auto tensor = dyn_cast<RankedTensorType>(op.getType());
    if (!tensor || !tensor.hasStaticShape() ||
        !tensor.getElementType().isSignlessInteger(64))
      return failure();

    Location loc = op.getLoc();
    detail::SignedIndexBounds proof(op);
    Value lhs = op.getLhs(), rhs = op.getRhs();
    auto aL = decomposeAffineSignedI64(lhs);
    auto aR = decomposeAffineSignedI64(rhs);

    // (splat(b1) + extsi(v1)) + splat(b2) -> splat(b1 + b2) + extsi(v1)
    for (unsigned side = 0; side < 2; ++side) {
      const AffineSignedI64 &aff = side == 0 ? aL : aR;
      Value other = side == 0 ? rhs : lhs;
      if (!aff || !aff.hasExplicitBase)
        continue;
      if (auto b2 = matchScalarSplatI64(other)) {
        Value sumBase = arith::AddIOp::create(
            rewriter, loc, aff.base.materializeI64(rewriter, loc),
            b2.materializeI64(rewriter, loc));
        Value baseT = triton::SplatOp::create(rewriter, loc, tensor, sumBase);
        Value lane64 =
            arith::ExtSIOp::create(rewriter, loc, tensor, aff.laneI32);
        rewriter.replaceOpWithNewOp<arith::AddIOp>(op, baseT, lane64);
        return success();
      }
    }

    // (splat(b1) + extsi(v1)) + (splat(b2) + extsi(v2))
    // or (splat(b1) + extsi(v1)) + extsi(v2)
    if (aL && aR && (aL.hasExplicitBase || aR.hasExplicitBase)) {
      auto lb = proof.get(aL.laneI32);
      auto rb = proof.get(aR.laneI32);
      if (__int128(lb.lo) + rb.lo < INT32_MIN ||
          __int128(lb.hi) + rb.hi > INT32_MAX)
        return failure();
      Value baseSum;
      if (aL.hasExplicitBase && aR.hasExplicitBase)
        baseSum = arith::AddIOp::create(rewriter, loc,
                                        aL.base.materializeI64(rewriter, loc),
                                        aR.base.materializeI64(rewriter, loc));
      else if (aL.hasExplicitBase)
        baseSum = aL.base.materializeI64(rewriter, loc);
      else
        baseSum = aR.base.materializeI64(rewriter, loc);
      Value laneSum =
          arith::AddIOp::create(rewriter, loc, aL.laneI32, aR.laneI32);
      Value baseT = triton::SplatOp::create(rewriter, loc, tensor, baseSum);
      Value lane64 = arith::ExtSIOp::create(rewriter, loc, tensor, laneSum);
      rewriter.replaceOpWithNewOp<arith::AddIOp>(op, baseT, lane64);
      return success();
    }
    return failure();
  }
};

// Narrow `trunci(splat(base_i64) + extsi(lane_i32))` directly to i32.
struct TruncateAffineSignedIndices : public OpRewritePattern<arith::TruncIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::TruncIOp op,
                                PatternRewriter &rewriter) const override {
    auto dstTy = dyn_cast<RankedTensorType>(op.getType());
    if (!dstTy || !dstTy.hasStaticShape() ||
        !dstTy.getElementType().isSignlessInteger(32))
      return failure();
    auto affine = decomposeAffineSignedI64(op.getIn());
    if (!affine || !affine.hasExplicitBase)
      return failure();
    Location loc = op.getLoc();
    Value base32 = affine.base.materializeI32(rewriter, loc);
    Value baseT = triton::SplatOp::create(rewriter, loc, dstTy, base32);
    rewriter.replaceOpWithNewOp<arith::AddIOp>(op, baseT, affine.laneI32);
    return success();
  }
};

struct NormalizeTritonPatternsPass
    : public PassWrapper<NormalizeTritonPatternsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NormalizeTritonPatternsPass)

  StringRef getArgument() const final { return "ev-normalize-triton-patterns"; }
  StringRef getDescription() const final {
    return "Normalize Triton IR to the finite set of patterns supported by "
           "the EVAS lowering pipeline";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, scf::SCFDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<ExpandedAffineRemainder, FoldDivMulPlusRem,
                 MoveIndexExtensionAfterShape<triton::SplatOp>,
                 MoveIndexExtensionAfterShape<triton::BroadcastOp>,
                 MoveIndexExtensionAfterShape<triton::ExpandDimsOp>,
                 MoveIndexExtensionAfterShape<triton::ReshapeOp>,
                 MoveIndexExtensionAfterShape<triton::TransOp>,
                 DistributeShapeOverAffineAdd<triton::BroadcastOp>,
                 DistributeShapeOverAffineAdd<triton::ExpandDimsOp>,
                 DistributeShapeOverAffineAdd<triton::ReshapeOp>,
                 DistributeShapeOverAffineAdd<triton::TransOp>>(
        &getContext(), PatternBenefit(3));
    patterns.add<CompareSignedIndices, BoundedIndexArithmetic<arith::AddIOp>,
                 BoundedIndexArithmetic<arith::SubIOp>,
                 BoundedIndexArithmetic<arith::MulIOp>,
                 BoundedIndexArithmetic<arith::AndIOp>,
                 BoundedIndexArithmetic<arith::OrIOp>,
                 BoundedIndexArithmetic<arith::XOrIOp>,
                 BoundedIndexArithmetic<arith::DivSIOp>,
                 BoundedIndexArithmetic<arith::RemSIOp>>(&getContext(),
                                                         PatternBenefit(2));
    patterns.add<
        IfWithPointerWorkToZeroOrOneTripFor, BooleanReduceToMinMax,
        UnsignedMultiplyHighToWordProducts, SelectSignedIndices,
        MinMaxSignedIndices<arith::MinSIOp>,
        MinMaxSignedIndices<arith::MaxSIOp>,
        MinMaxSignedIndices<arith::MinUIOp>,
        MinMaxSignedIndices<arith::MaxUIOp>, CompareAffineSignedIndices,
        AffineDivRemSignedIndices<arith::DivSIOp>,
        AffineDivRemSignedIndices<arith::RemSIOp>, DistributeAffineScalarMul,
        CombineAffineSignedAdd, TruncateAffineSignedIndices>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

static PassRegistration<NormalizeTritonPatternsPass> pass;

} // namespace

std::unique_ptr<Pass> createNormalizeTritonPatternsPass() {
  return std::make_unique<NormalizeTritonPatternsPass>();
}

} // namespace mlir::triton::evas
