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
    patterns.add<IfWithPointerWorkToZeroOrOneTripFor, BooleanReduceToMinMax,
                 UnsignedMultiplyHighToWordProducts, SelectSignedIndices,
                 CompareSignedIndices, MinMaxSignedIndices<arith::MinSIOp>,
                 MinMaxSignedIndices<arith::MaxSIOp>,
                 MinMaxSignedIndices<arith::MinUIOp>,
                 MinMaxSignedIndices<arith::MaxUIOp>,
                 MoveIndexExtensionAfterShape<triton::SplatOp>,
                 MoveIndexExtensionAfterShape<triton::BroadcastOp>,
                 MoveIndexExtensionAfterShape<triton::ExpandDimsOp>,
                 BoundedIndexArithmetic<arith::AddIOp>,
                 BoundedIndexArithmetic<arith::SubIOp>,
                 BoundedIndexArithmetic<arith::MulIOp>,
                 BoundedIndexArithmetic<arith::AndIOp>,
                 BoundedIndexArithmetic<arith::OrIOp>,
                 BoundedIndexArithmetic<arith::XOrIOp>,
                 BoundedIndexArithmetic<arith::DivSIOp>,
                 BoundedIndexArithmetic<arith::RemSIOp>>(&getContext());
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
