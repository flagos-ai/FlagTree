// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
//===----------------------------------------------------------------------===//
//
// Expand scalar rank-1 reductions to tensor<1xT> and propagate that shape
// through their users.
//
//===----------------------------------------------------------------------===//

#include "evas/Transform/Triton/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::triton::evas {
namespace {

/// Splat a scalar to `shape`; return tensor values unchanged.
static Value toTensor(Value value, ArrayRef<int64_t> shape, Location loc,
                      PatternRewriter &rewriter) {
  if (isa<RankedTensorType>(value.getType()))
    return value;
  return rewriter.create<mlir::triton::SplatOp>(
      loc, RankedTensorType::get(shape, value.getType()), value);
}

// Follow region-carried values as SSA edges too. In particular, a reduction
// yielded by an if/for may later become a different loop's scalar bound.
static void appendRegionUsers(Value value, Operation *user,
                              SmallVectorImpl<Value> &worklist) {
  if (auto yield = dyn_cast<scf::YieldOp>(user)) {
    Operation *parent = yield->getParentOp();
    for (auto [i, operand] : llvm::enumerate(yield.getOperands())) {
      if (operand != value)
        continue;
      if (i < parent->getNumResults())
        worklist.push_back(parent->getResult(i));
      if (auto loop = dyn_cast<scf::ForOp>(parent))
        worklist.push_back(loop.getRegionIterArgs()[i]);
      if (auto loop = dyn_cast<scf::WhileOp>(parent))
        worklist.push_back(loop.getBeforeArguments()[i]);
    }
  }
  if (auto loop = dyn_cast<scf::ForOp>(user)) {
    for (auto [i, init] : llvm::enumerate(loop.getInitArgs())) {
      if (init == value) {
        worklist.push_back(loop.getRegionIterArgs()[i]);
        worklist.push_back(loop.getResult(i));
      }
    }
  }
  if (auto loop = dyn_cast<scf::WhileOp>(user)) {
    for (auto [i, init] : llvm::enumerate(loop.getInits())) {
      if (init == value)
        worklist.push_back(loop.getBeforeArguments()[i]);
    }
  }
  if (auto condition = dyn_cast<scf::ConditionOp>(user)) {
    auto loop = cast<scf::WhileOp>(condition->getParentOp());
    for (auto [i, argument] : llvm::enumerate(condition.getArgs())) {
      if (argument == value) {
        worklist.push_back(loop.getAfterArguments()[i]);
        worklist.push_back(loop.getResult(i));
      }
    }
  }
}

// Shared arithmetic can have exponentially many paths to the same user, as
// in unrolled Sinkhorn normalization. Visit each SSA value once per query.
// Keep the visited set local because greedy rewrites change the use graph.
template <typename IsTarget, typename CanTraverse>
static bool reachesUser(Value root, IsTarget isTarget,
                        CanTraverse canTraverse) {
  SmallVector<Value> worklist{root};
  llvm::DenseSet<Value> visited;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!visited.insert(value).second)
      continue;
    for (Operation *user : value.getUsers()) {
      if (isTarget(value, user))
        return true;
      appendRegionUsers(value, user, worklist);
      if (canTraverse(user))
        llvm::append_range(worklist, user->getResults());
    }
  }
  return false;
}

/// Extract element 0 from a promoted singleton tensor back into scalar form.
static Value extractScalarZero(Value tensor, Location loc,
                               PatternRewriter &rewriter) {
  Value zero = arith::ConstantIndexOp::create(rewriter, loc, 0);
  return tensor::ExtractOp::create(rewriter, loc, tensor, zero);
}

/// If `operands` (and optional `resultType`) mix scalar and ranked-tensor types
/// of a single consistent shape, return that tensor type; otherwise null.
static RankedTensorType findMixedTensorShape(ValueRange operands,
                                             Type resultType = {}) {
  RankedTensorType tensorType;
  bool hasScalar = resultType && !isa<RankedTensorType>(resultType);
  for (Value operand : operands) {
    if (auto type = dyn_cast<RankedTensorType>(operand.getType())) {
      if (tensorType && type.getShape() != tensorType.getShape())
        return {};
      tensorType = type;
    } else if (!isa<ShapedType>(operand.getType())) {
      hasScalar = true;
    } else {
      return {};
    }
  }
  return (tensorType && hasScalar) ? tensorType : RankedTensorType{};
}

static bool isElementwiseScalarOp(Operation *user) {
  return user->hasTrait<OpTrait::Elementwise>() &&
         (isa<arith::ArithDialect, math::MathDialect>(user->getDialect()) ||
          isa<triton::ExternElementwiseOp, triton::PreciseDivFOp>(user));
}

// SCF loop bounds, branch/while conditions, and scalar returns are ABI/control
// boundaries that must stay scalar even when a rank-1 reduction is expanded.
// Keeping the extraction at its source also supports mixed scalar/tensor users:
// tensor consumers can splat the scalar, but control consumers cannot accept a
// tensor. Region forwarding above is cycle-safe through reachesUser's set.
static bool requiresScalar(Value value) {
  return reachesUser(
      value,
      [](Value v, Operation *user) {
        if (auto forOp = dyn_cast<scf::ForOp>(user))
          return v == forOp.getLowerBound() || v == forOp.getUpperBound() ||
                 v == forOp.getStep();
        if (auto ifOp = dyn_cast<scf::IfOp>(user))
          return v == ifOp.getCondition();
        if (auto condition = dyn_cast<scf::ConditionOp>(user))
          return v == condition.getCondition();
        return isa<triton::ReturnOp>(user);
      },
      isElementwiseScalarOp);
}

/// Return true when a scalar value is used to form another pointer. Such
/// values must stay scalar: promoting them to tensor<1> turns the derived
/// pointer into tensor<1xptr>, which then pollutes higher-rank pointer math.
static bool feedsPointerOffset(Value v) {
  return reachesUser(
      v,
      [](Value value, Operation *user) {
        if (auto addPtr = dyn_cast<triton::AddPtrOp>(user))
          return value == addPtr.getOffset();
        return false;
      },
      [](Operation *user) {
        return isa<triton::SplatOp, triton::BroadcastOp, triton::ExpandDimsOp>(
                   user) ||
               (isa<arith::ArithDialect>(user->getDialect()) &&
                user->hasTrait<OpTrait::Elementwise>());
      });
}

/// FLIR's structured pointer analysis accepts a remainder even when a tile
/// crosses several periods, then drops the wrapping when lowering the load.
/// Make the quotient explicit so those offsets use unstructured gather/scatter.
template <typename RemOp, typename DivOp>
struct ExpandPointerRemainder : public OpRewritePattern<RemOp> {
  using OpRewritePattern<RemOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(RemOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(op.getType()) ||
        !feedsPointerOffset(op.getResult()))
      return failure();
    auto loc = op.getLoc();
    Value quotient = rewriter.create<DivOp>(loc, op.getLhs(), op.getRhs());
    Value product = rewriter.create<arith::MulIOp>(loc, quotient, op.getRhs());
    rewriter.replaceOpWithNewOp<arith::SubIOp>(op, op.getLhs(), product);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern 0 — Expand rank-1 tt.reduce → tensor<1xT> result
//===----------------------------------------------------------------------===//

/// tt.reduce(tensor<NxT>) → f32  →  expand input + tt.reduce → tensor<1xT>
struct ExpandReduce : public OpRewritePattern<mlir::triton::ReduceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::triton::ReduceOp op,
                                PatternRewriter &rewriter) const override {
    // This pass only expands scalar reductions.
    if (llvm::any_of(op->getResultTypes(),
                     [](Type type) { return isa<ShapedType>(type); }))
      return failure();

    auto loc = op.getLoc();

    // expand each input: tensor<NxT> → tensor<Nx1xT>
    SmallVector<Value> expandedInputs;
    for (Value input : op.getOperands()) {
      auto inputType = dyn_cast<RankedTensorType>(input.getType());
      if (!inputType || inputType.getRank() != 1)
        return failure();
      auto expandedType = RankedTensorType::get({inputType.getDimSize(0), 1},
                                                inputType.getElementType());
      auto reassoc = getReassociationIndicesForReshape(inputType, expandedType);
      if (!reassoc)
        return failure();
      expandedInputs.push_back(rewriter.create<tensor::ExpandShapeOp>(
          loc, expandedType, input, reassoc.value()));
    }

    // new tt.reduce → tensor<1xT> per result
    SmallVector<Type> resultTypes;
    for (Type resultType : op->getResultTypes())
      resultTypes.push_back(RankedTensorType::get({1}, resultType));

    Block *body = op.getBody();
    auto newReduce = rewriter.create<mlir::triton::ReduceOp>(
        loc, resultTypes, expandedInputs, op.getAxis());
    // Carry evas.reduce_kind and friends onto the new reduction.
    newReduce->setAttrs(op->getAttrs());

    IRMapping map;
    auto &newBlock = newReduce->getRegion(0).emplaceBlock();
    for (BlockArgument arg : body->getArguments())
      map.map(arg, newBlock.addArgument(arg.getType(), loc));
    rewriter.setInsertionPointToStart(&newBlock);
    for (auto &childOp : body->without_terminator())
      rewriter.clone(childOp, map);
    SmallVector<Value> yielded;
    for (auto v : body->back().getOperands())
      yielded.push_back(map.lookup(v));
    rewriter.create<mlir::triton::ReduceReturnOp>(loc, yielded);

    rewriter.setInsertionPointAfter(newReduce);
    SmallVector<Value> replacements;
    for (auto [original, expanded] :
         llvm::zip(op.getResults(), newReduce.getResults())) {
      Value value = expanded;
      if (requiresScalar(original))
        value = extractScalarZero(expanded, loc, rewriter);
      replacements.push_back(value);
    }
    rewriter.replaceOp(op, replacements);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern 1 — Keep tensor.extract results in the tensor domain
//===----------------------------------------------------------------------===//

/// Delete tensor.extract at index zero and keep propagating its tensor source.
/// The sink consumers (splat, arith, store) are handled by the other
/// patterns below.
struct EliminateExtract : public OpRewritePattern<tensor::ExtractOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::ExtractOp op,
                                PatternRewriter &rewriter) const override {
    auto tensorType = dyn_cast<RankedTensorType>(op.getTensor().getType());
    if (!tensorType || !tensorType.hasStaticShape() ||
        tensorType.getNumElements() != 1 || isa<ShapedType>(op.getType()) ||
        op.getIndices().size() != 1 ||
        !matchPattern(op.getIndices().front(), m_Zero()))
      return failure();
    if (requiresScalar(op.getResult()))
      return failure();
    rewriter.replaceOp(op, op.getTensor());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern 2 — tt.splat(tensor) → tt.broadcast
//===----------------------------------------------------------------------===//

/// Replace tt.splat whose source is already a tensor with tt.broadcast.
struct ExpandSplat : public OpRewritePattern<mlir::triton::SplatOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::triton::SplatOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(op.getSrc().getType()) ||
        !isa<RankedTensorType>(op.getType()))
      return failure();

    auto srcType = cast<RankedTensorType>(op.getSrc().getType());
    auto dstType = cast<RankedTensorType>(op.getType());
    if (srcType.getRank() != 1 || srcType.getDimSize(0) != 1)
      return failure();

    Value src = op.getSrc();
    if (srcType.getRank() != dstType.getRank()) {
      auto newSrcShape = SmallVector<int64_t>(dstType.getRank(), 1);
      auto newSrcType =
          RankedTensorType::get(newSrcShape, srcType.getElementType());
      auto reassoc = getReassociationIndicesForReshape(srcType, newSrcType);
      if (!reassoc)
        return failure();

      src = tensor::ExpandShapeOp::create(rewriter, op.getLoc(), newSrcType,
                                          src, *reassoc);
    }

    rewriter.replaceOpWithNewOp<mlir::triton::BroadcastOp>(op, dstType, src);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern 3 — Elementwise ops: promote mixed scalar/tensor operands & result
//===----------------------------------------------------------------------===//

/// Normalize unary, binary, and ternary (e.g. math.fma) elementwise ops that
/// mix scalars and tensors after expanding a reduction or scalar pointer load.
struct LiftElementwiseOp : public RewritePattern {
  LiftElementwiseOp(MLIRContext *ctx)
      : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    if (isa<arith::SelectOp>(op) || !isElementwiseScalarOp(op) ||
        op->getNumOperands() == 0 || op->getNumResults() != 1)
      return failure();

    RankedTensorType tensorType =
        findMixedTensorShape(op->getOperands(), op->getResult(0).getType());
    if (!tensorType)
      return failure();

    Location loc = op->getLoc();
    OperationState state(loc, op->getName());
    for (Value operand : op->getOperands())
      state.addOperands(
          toTensor(operand, tensorType.getShape(), loc, rewriter));
    state.addTypes(RankedTensorType::get(
        tensorType.getShape(),
        getElementTypeOrSelf(op->getResult(0).getType())));
    state.addAttributes(op->getAttrs());
    state.propertiesAttr = op->getPropertiesAsAttribute();
    Operation *replacement = rewriter.create(state);
    rewriter.replaceOp(op, replacement->getResults());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern 3c — arith.select with mixed scalar / tensor<1xT>
//===----------------------------------------------------------------------===//

struct LiftSelect : public OpRewritePattern<arith::SelectOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SelectOp op,
                                PatternRewriter &rewriter) const override {
    Value t = op.getTrueValue(), f = op.getFalseValue();
    auto tTy = dyn_cast<RankedTensorType>(t.getType());
    auto fTy = dyn_cast<RankedTensorType>(f.getType());
    if (!tTy && !fTy)
      return failure();
    ArrayRef<int64_t> shape = (tTy ? tTy : fTy).getShape();
    if ((tTy && tTy.getShape() != shape) || (fTy && fTy.getShape() != shape))
      return failure();
    auto condTy = dyn_cast<RankedTensorType>(op.getCondition().getType());
    if (condTy && condTy.getShape() != shape)
      return failure();
    if (isa<RankedTensorType>(op.getType()) && tTy && fTy && condTy)
      return failure();

    Location loc = op.getLoc();
    Type resTy =
        RankedTensorType::get(shape, getElementTypeOrSelf(op.getType()));
    rewriter.replaceOpWithNewOp<arith::SelectOp>(
        op, resTy, toTensor(op.getCondition(), shape, loc, rewriter),
        toTensor(t, shape, loc, rewriter), toTensor(f, shape, loc, rewriter));
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern 4 — tt.store with mixed scalar and tensor operands
//===----------------------------------------------------------------------===//

/// Normalize a store that mixes scalar and tensor operands.
struct LiftStore : public OpRewritePattern<mlir::triton::StoreOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::triton::StoreOp op,
                                PatternRewriter &rewriter) const override {
    RankedTensorType tensorType = findMixedTensorShape(op->getOperands());
    if (!tensorType)
      return failure();

    Location loc = op.getLoc();
    Value value = toTensor(op.getValue(), tensorType.getShape(), loc, rewriter);
    Value ptr = toTensor(op.getPtr(), tensorType.getShape(), loc, rewriter);
    Value mask;
    if (op.getMask())
      mask = toTensor(op.getMask(), tensorType.getShape(), loc, rewriter);

    rewriter.replaceOpWithNewOp<mlir::triton::StoreOp>(
        op, ptr, value, mask, op.getBoundaryCheckAttr(), op.getCacheAttr(),
        op.getEvictAttr());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern 5 — tt.addptr with mixed scalar and tensor types
//===----------------------------------------------------------------------===//

/// Normalize addptr when its operands and result mix scalar and tensor types.
struct LiftAddPtr : public OpRewritePattern<mlir::triton::AddPtrOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::triton::AddPtrOp op,
                                PatternRewriter &rewriter) const override {
    auto ptrType = dyn_cast<RankedTensorType>(op.getPtr().getType());
    auto offsetType = dyn_cast<RankedTensorType>(op.getOffset().getType());
    if ((!ptrType && !offsetType) || (ptrType && offsetType) ||
        isa<ShapedType>(op.getResult().getType()))
      return failure();

    RankedTensorType tensorType = ptrType ? ptrType : offsetType;
    Value scalar = ptrType ? op.getOffset() : op.getPtr();
    if (isa<ShapedType>(scalar.getType()))
      return failure();

    Location loc = op.getLoc();
    Value offset =
        toTensor(op.getOffset(), tensorType.getShape(), loc, rewriter);
    Value ptr = toTensor(op.getPtr(), tensorType.getShape(), loc, rewriter);
    Type resultType =
        RankedTensorType::get(tensorType.getShape(), op.getResult().getType());
    rewriter.replaceOpWithNewOp<mlir::triton::AddPtrOp>(op, resultType, ptr,
                                                        offset);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern 6 — scf.for fixup when loop-carried value promoted to tensor<1xT>
//===----------------------------------------------------------------------===//

/// When inner patterns (ExpandReduce, LiftArithBinary) promote the yielded
/// value from scalar to tensor<1xT>, the scf.for init arg and result type
/// must be updated accordingly.
struct FixupForOp : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp op,
                                PatternRewriter &rewriter) const override {
    if (!(op.getBody()->mightHaveTerminator())) {
      return failure();
    }

    auto yieldOp = cast<scf::YieldOp>(op.getBody()->getTerminator());
    SmallVector<Value> newInits = llvm::to_vector(op.getInitArgs());
    SmallVector<bool> promoted(op.getNumResults(), false);
    bool changed = false;

    for (auto [i, yieldVal] : llvm::enumerate(yieldOp.getOperands())) {
      auto yieldType = dyn_cast<RankedTensorType>(yieldVal.getType());
      if (!yieldType || yieldType.getRank() != 1 ||
          yieldType.getDimSize(0) != 1)
        continue;

      auto initVal = op.getInitArgs()[i];
      if (isa<RankedTensorType>(initVal.getType()))
        continue;

      // Promote scalar init to tensor<1xT>
      newInits[i] = rewriter.create<mlir::triton::SplatOp>(op.getLoc(),
                                                           yieldType, initVal);
      promoted[i] = true;
      changed = true;
    }

    if (!changed)
      return failure();

    // Create new scf.for with promoted init types
    auto newOp =
        rewriter.create<scf::ForOp>(op.getLoc(), op.getLowerBound(),
                                    op.getUpperBound(), op.getStep(), newInits);

    Block *newBody = newOp.getBody();
    Block *oldBody = op.getBody();

    // Move all operations from old body to new body
    newBody->getOperations().splice(newBody->end(), oldBody->getOperations());

    // Replace old block arguments with new ones (same count, updated types)
    for (auto [oldArg, newArg] :
         llvm::zip(oldBody->getArguments(), newBody->getArguments()))
      oldArg.replaceAllUsesWith(newArg);

    rewriter.setInsertionPointAfter(newOp);
    SmallVector<Value> replacements;
    replacements.reserve(op.getNumResults());
    for (auto [original, value] :
         llvm::zip(op.getResults(), newOp.getResults())) {
      Value replacement = value;
      // An inner non-elementwise op (such as tt.bitcast) can prevent
      // ExpandReduce from seeing a downstream scalar consumer beyond the loop.
      // Restore scalar form here whenever the promoted loop result feeds a
      // control boundary or scalar return, matching FixupIfOp.
      if (promoted[original.getResultNumber()] && requiresScalar(original))
        replacement = extractScalarZero(value, op.getLoc(), rewriter);
      replacements.push_back(replacement);
    }

    rewriter.replaceOp(op, replacements);
    return success();
  }
};

/// Branch results must follow singleton tensor promotion in either arm.
struct FixupIfOp : public OpRewritePattern<scf::IfOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::IfOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.elseBlock() || op.getNumResults() == 0)
      return failure();
    auto thenYield = cast<scf::YieldOp>(op.thenBlock()->getTerminator());
    auto elseYield = cast<scf::YieldOp>(op.elseBlock()->getTerminator());
    SmallVector<Type> types(op.getResultTypes());
    bool changed = false;
    for (unsigned i = 0; i < types.size(); ++i) {
      if (isa<ShapedType>(types[i]))
        continue;
      auto thenType =
          dyn_cast<RankedTensorType>(thenYield.getOperand(i).getType());
      auto elseType =
          dyn_cast<RankedTensorType>(elseYield.getOperand(i).getType());
      auto tensorType = thenType ? thenType : elseType;
      if (!tensorType || tensorType.getRank() != 1 ||
          tensorType.getDimSize(0) != 1)
        continue;
      types[i] = tensorType;
      changed = true;
      for (auto yield : {thenYield, elseYield}) {
        rewriter.setInsertionPoint(yield);
        Value lifted = toTensor(yield.getOperand(i), tensorType.getShape(),
                                op.getLoc(), rewriter);
        rewriter.modifyOpInPlace(yield, [&] { yield->setOperand(i, lifted); });
      }
    }
    if (!changed)
      return failure();
    rewriter.setInsertionPoint(op);
    auto replacement = scf::IfOp::create(rewriter, op.getLoc(), types,
                                         op.getCondition(), true);
    replacement.getThenRegion().takeBody(op.getThenRegion());
    replacement.getElseRegion().takeBody(op.getElseRegion());
    rewriter.setInsertionPointAfter(replacement);
    SmallVector<Value> results;
    for (auto [original, value] :
         llvm::zip(op.getResults(), replacement.getResults())) {
      Value result = value;
      if (types[original.getResultNumber()] != original.getType() &&
          requiresScalar(original))
        result = extractScalarZero(result, op.getLoc(), rewriter);
      results.push_back(result);
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

/// Propagate singleton tensor<1xT> promotion across scf.while loop-carried
/// arguments, conditions, and results (mirroring FixupForOp and FixupIfOp).
struct FixupWhileOp : public OpRewritePattern<scf::WhileOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::WhileOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getBefore().getBlocks().size() != 1 ||
        op.getAfter().getBlocks().size() != 1)
      return failure();
    Block *beforeBlock = op.getBeforeBody();
    Block *afterBlock = op.getAfterBody();
    if (!beforeBlock->mightHaveTerminator() ||
        !afterBlock->mightHaveTerminator())
      return failure();
    auto condOp = dyn_cast<scf::ConditionOp>(beforeBlock->getTerminator());
    auto yieldOp = dyn_cast<scf::YieldOp>(afterBlock->getTerminator());
    if (!condOp || !yieldOp)
      return failure();
    if (op.getInits().size() != beforeBlock->getNumArguments() ||
        yieldOp.getNumOperands() != beforeBlock->getNumArguments() ||
        condOp.getArgs().size() != afterBlock->getNumArguments() ||
        op.getNumResults() != afterBlock->getNumArguments())
      return failure();

    auto isSingletonTensor = [](Type type) -> RankedTensorType {
      auto tensor = dyn_cast<RankedTensorType>(type);
      if (tensor && tensor.getRank() == 1 && tensor.getDimSize(0) == 1)
        return tensor;
      return {};
    };

    SmallVector<Value> newInits = llvm::to_vector(op.getInits());
    SmallVector<Type> newBeforeTypes(beforeBlock->getArgumentTypes());
    SmallVector<Value> newYields = llvm::to_vector(yieldOp.getOperands());
    bool changed = false;

    for (unsigned i = 0; i < newBeforeTypes.size(); ++i) {
      RankedTensorType promotedType = isSingletonTensor(newYields[i].getType());
      if (!promotedType)
        promotedType = isSingletonTensor(newInits[i].getType());
      if (!promotedType)
        continue;
      auto matchesPromoted = [&](Type t) {
        return t == promotedType || t == promotedType.getElementType();
      };
      if (!matchesPromoted(newBeforeTypes[i]) ||
          !matchesPromoted(newInits[i].getType()) ||
          !matchesPromoted(newYields[i].getType()))
        continue;
      if (newBeforeTypes[i] == promotedType &&
          newInits[i].getType() == promotedType &&
          newYields[i].getType() == promotedType)
        continue;
      newBeforeTypes[i] = promotedType;
      changed = true;
    }

    SmallVector<Type> newResultTypes(op.getResultTypes());
    SmallVector<bool> promotedResult(op.getNumResults(), false);
    for (unsigned j = 0; j < condOp.getArgs().size(); ++j) {
      Value condArg = condOp.getArgs()[j];
      Type effectiveType = condArg.getType();
      if (auto blockArg = dyn_cast<BlockArgument>(condArg);
          blockArg && blockArg.getOwner() == beforeBlock)
        effectiveType = newBeforeTypes[blockArg.getArgNumber()];
      RankedTensorType promotedType = isSingletonTensor(effectiveType);
      if (!promotedType)
        continue;
      if (newResultTypes[j] == promotedType &&
          afterBlock->getArgument(j).getType() == promotedType)
        continue;
      if (newResultTypes[j] != promotedType.getElementType() &&
          newResultTypes[j] != promotedType)
        continue;
      newResultTypes[j] = promotedType;
      promotedResult[j] = true;
      changed = true;
    }

    if (!changed)
      return failure();

    Location loc = op.getLoc();
    rewriter.setInsertionPoint(op);
    for (unsigned i = 0; i < newBeforeTypes.size(); ++i) {
      if (newInits[i].getType() != newBeforeTypes[i])
        newInits[i] = rewriter.create<mlir::triton::SplatOp>(
            loc, newBeforeTypes[i], newInits[i]);
    }
    rewriter.setInsertionPoint(yieldOp);
    for (unsigned i = 0; i < newBeforeTypes.size(); ++i) {
      if (newYields[i].getType() != newBeforeTypes[i])
        newYields[i] = rewriter.create<mlir::triton::SplatOp>(
            loc, newBeforeTypes[i], newYields[i]);
    }
    rewriter.modifyOpInPlace(yieldOp, [&] {
      for (unsigned i = 0; i < newYields.size(); ++i)
        yieldOp->setOperand(i, newYields[i]);
    });

    rewriter.setInsertionPoint(op);
    auto newOp = scf::WhileOp::create(rewriter, loc, newResultTypes, newInits);

    SmallVector<Location> beforeLocs(newBeforeTypes.size(), loc);
    Block *newBefore = rewriter.createBlock(&newOp.getBefore(), {},
                                            newBeforeTypes, beforeLocs);
    newBefore->getOperations().splice(newBefore->end(),
                                      beforeBlock->getOperations());
    for (auto [oldArg, newArg] :
         llvm::zip(beforeBlock->getArguments(), newBefore->getArguments()))
      oldArg.replaceAllUsesWith(newArg);

    SmallVector<Location> afterLocs(newResultTypes.size(), loc);
    Block *newAfter =
        rewriter.createBlock(&newOp.getAfter(), {}, newResultTypes, afterLocs);
    newAfter->getOperations().splice(newAfter->end(),
                                     afterBlock->getOperations());
    for (auto [oldArg, newArg] :
         llvm::zip(afterBlock->getArguments(), newAfter->getArguments()))
      oldArg.replaceAllUsesWith(newArg);

    rewriter.setInsertionPointAfter(newOp);
    SmallVector<Value> replacements;
    replacements.reserve(op.getNumResults());
    for (auto [original, value] :
         llvm::zip(op.getResults(), newOp.getResults())) {
      Value replacement = value;
      if (promotedResult[original.getResultNumber()] &&
          requiresScalar(original))
        replacement = extractScalarZero(value, loc, rewriter);
      replacements.push_back(replacement);
    }
    rewriter.replaceOp(op, replacements);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern 7 — Expand scalar tt.addptr → T
//===----------------------------------------------------------------------===//

/// tt.addptr → T  →  expand inputs + tt.addptr → tensor<1xT>
struct ExpandAddPtr : public OpRewritePattern<mlir::triton::AddPtrOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::triton::AddPtrOp op,
                                PatternRewriter &rewriter) const override {
    if (isa<ShapedType>(op.getType()))
      return failure();

    auto loc = op->getLoc();
    if (!llvm::any_of(op->getUsers(), [](Operation *user) -> bool {
          return isa<mlir::triton::LoadOp, mlir::triton::StoreOp>(user);
        }))
      return failure();
    if (llvm::any_of(op->getUsers(), [](Operation *user) {
          auto load = dyn_cast<triton::LoadOp>(user);
          return load && (requiresScalar(load.getResult()) ||
                          feedsPointerOffset(load.getResult()));
        }))
      return failure();

    SmallVector<int64_t> newShape{1};
    SmallVector<Value> newOperands;
    // operands' type must be scalar.
    for (auto operand : op.getOperands()) {
      auto val = toTensor(operand, newShape, loc, rewriter);
      newOperands.push_back(val);
    }

    SmallVector<Type> newResultTypes;
    for (Type resultType : op->getResultTypes())
      newResultTypes.push_back(RankedTensorType::get(newShape, resultType));

    auto newOp = triton::AddPtrOp::create(rewriter, loc, newResultTypes,
                                          newOperands, op->getAttrs());

    op->replaceUsesWithIf(newOp->getResults(), [&](OpOperand &operand) -> bool {
      return isa<mlir::triton::LoadOp, mlir::triton::StoreOp>(
          operand.getOwner());
    });
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern 8 — tt.load with mixed scalar and tensor operands/result.
//===----------------------------------------------------------------------===//

/// Normalize a load that mixes scalar and tensor operands/result.
struct LiftLoad : public OpRewritePattern<mlir::triton::LoadOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::triton::LoadOp op,
                                PatternRewriter &rewriter) const override {
    RankedTensorType tensorType =
        findMixedTensorShape(op->getOperands(), op.getType());
    if (!tensorType)
      return failure();

    Location loc = op.getLoc();
    Value ptr = toTensor(op.getPtr(), tensorType.getShape(), loc, rewriter);
    Value mask, other;
    if (op.getMask())
      mask = toTensor(op.getMask(), tensorType.getShape(), loc, rewriter);
    if (op.getOther())
      other = toTensor(op.getOther(), tensorType.getShape(), loc, rewriter);

    auto newResultType = RankedTensorType::get(
        tensorType.getShape(), getElementTypeOrSelf(op.getType()));

    rewriter.replaceOpWithNewOp<mlir::triton::LoadOp>(
        op, newResultType, ptr, mask, other, op.getBoundaryCheckAttr(),
        op.getPaddingAttr(), op.getCacheAttr(), op.getEvictAttr(),
        op.getIsVolatileAttr(), op.getFlagtreeHintsAttr());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern 9 — tt.bitcast with mixed scalar and tensor operand/result.
//===----------------------------------------------------------------------===//

/// Normalize a bitcast that mixes scalar and tensor operand/result.
struct LiftBitcast : public OpRewritePattern<mlir::triton::BitcastOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::triton::BitcastOp op,
                                PatternRewriter &rewriter) const override {
    if (isa<ShapedType>(op.getType()) ||
        !isa<ShapedType>(op.getSrc().getType()))
      return failure();

    auto loc = op->getLoc();
    auto tensorType = dyn_cast<RankedTensorType>(op.getSrc().getType());
    if (!tensorType)
      return failure();
    auto newResultType =
        RankedTensorType::get(tensorType.getShape(), op.getType());

    rewriter.replaceOpWithNewOp<mlir::triton::BitcastOp>(op, newResultType,
                                                         op.getSrc());

    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

struct LegalizeTritonOpsPass
    : public PassWrapper<LegalizeTritonOpsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LegalizeTritonOpsPass)

  StringRef getArgument() const final { return "expand-tt-ops"; }
  StringRef getDescription() const final {
    return "Prepare Triton tensor/scalar forms for Linalg lowering while "
           "preserving control-flow and pointer-offset scalar semantics";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, math::MathDialect, scf::SCFDialect,
                    tensor::TensorDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<ExpandReduce, ExpandAddPtr, EliminateExtract, ExpandSplat,
                 FixupForOp, FixupIfOp, FixupWhileOp, LiftElementwiseOp,
                 LiftSelect, LiftAddPtr, LiftLoad, LiftStore, LiftBitcast,
                 ExpandPointerRemainder<arith::RemSIOp, arith::DivSIOp>,
                 ExpandPointerRemainder<arith::RemUIOp, arith::DivUIOp>>(
        &getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

static PassRegistration<LegalizeTritonOpsPass> pass;

} // namespace

std::unique_ptr<Pass> createLegalizeTritonOpsPass() {
  return std::make_unique<LegalizeTritonOpsPass>();
}

} // namespace mlir::triton::evas
