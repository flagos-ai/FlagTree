/*
 * Copyright 2025-     FlagOS Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include "ascend/include/CommonIRToHIVM/LoopGeometry.h"

#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::triton;

namespace {

//===----------------------------------------------------------------------===//
// The loop-invariant half of a block pointer
//===----------------------------------------------------------------------===//

/// Everything about a block pointer that tt.advance never touches.
///
/// A pointer recurrence only ever moves the tile origin, so the base, the
/// parent shape, the strides, the dimension order and the tile shape are
/// loop-invariant by construction. They stay where tt.make_tensor_ptr put
/// them, outside the loop, and every pointer rebuilt inside the body refers
/// back to them.
struct BlockPtrFrame {
  Value base;
  SmallVector<Value> shape;   // i64, one per dimension
  SmallVector<Value> strides; // i64, one per dimension
  SmallVector<int32_t> order;
  SmallVector<int32_t> blockShape;
};

/// The SSA values a rebuilt pointer reads out of `frame`, which therefore have
/// to be in scope wherever it is rebuilt.
SmallVector<Value> frameValues(const BlockPtrFrame &frame) {
  SmallVector<Value> values{frame.base};
  values.append(frame.shape.begin(), frame.shape.end());
  values.append(frame.strides.begin(), frame.strides.end());
  return values;
}

/// Walk `ptr` back to the tt.make_tensor_ptr that fixes its frame, recording
/// the tt.advance ops crossed on the way (nearest to `ptr` first).
triton::MakeTensorPtrOp peelAdvances(Value ptr,
                                     SmallVectorImpl<triton::AdvanceOp> &crossed) {
  Value current = ptr;
  while (auto advance = current.getDefiningOp<triton::AdvanceOp>()) {
    crossed.push_back(advance);
    current = advance.getPtr();
  }
  return current.getDefiningOp<triton::MakeTensorPtrOp>();
}

/// Read the frame behind `ptr` without touching the IR.
///
/// The offsets are deliberately not read here. Summing them emits arithmetic,
/// and nothing may be emitted until the rewrite is known to go through.
LogicalResult readFrame(Value ptr, BlockPtrFrame &frame) {
  SmallVector<triton::AdvanceOp> crossed;
  auto makePtr = peelAdvances(ptr, crossed);
  if (!makePtr)
    return failure();

  auto ptrType = dyn_cast<triton::PointerType>(makePtr.getType());
  if (!ptrType)
    return failure();
  auto tensorType = dyn_cast<RankedTensorType>(ptrType.getPointeeType());
  if (!tensorType || !tensorType.hasStaticShape())
    return failure();

  size_t rank = tensorType.getRank();
  if (makePtr.getShape().size() != rank ||
      makePtr.getStrides().size() != rank ||
      makePtr.getOffsets().size() != rank || makePtr.getOrder().size() != rank)
    return failure();
  for (triton::AdvanceOp advance : crossed)
    if (advance.getOffsets().size() != rank)
      return failure();

  frame.base = makePtr.getBase();
  frame.shape.assign(makePtr.getShape().begin(), makePtr.getShape().end());
  frame.strides.assign(makePtr.getStrides().begin(),
                       makePtr.getStrides().end());
  frame.order.assign(makePtr.getOrder().begin(), makePtr.getOrder().end());
  for (int64_t extent : tensorType.getShape())
    frame.blockShape.push_back(static_cast<int32_t>(extent));
  return success();
}

/// The offsets `ptr` stands at: the tt.make_tensor_ptr offsets plus every
/// tt.advance delta on the way to it.
///
/// Emitted at the builder's insertion point, which for an init operand is in
/// front of the loop, so the whole expression is loop-invariant.
SmallVector<Value> buildFrameOffsets(Value ptr, OpBuilder &builder) {
  SmallVector<triton::AdvanceOp> crossed;
  auto makePtr = peelAdvances(ptr, crossed);
  SmallVector<Value> offsets(makePtr.getOffsets().begin(),
                             makePtr.getOffsets().end());
  // peelAdvances walked backwards; replay in program order so the emitted
  // arithmetic reads the way the kernel does.
  for (triton::AdvanceOp advance : llvm::reverse(crossed))
    for (auto [dim, delta] : llvm::enumerate(advance.getOffsets()))
      offsets[dim] =
          builder.create<arith::AddIOp>(advance.getLoc(), offsets[dim], delta);
  return offsets;
}

//===----------------------------------------------------------------------===//
// Which pointers may be replaced by offsets
//===----------------------------------------------------------------------===//

/// Collect the tile.copy operands that read `arg` or a pointer derived from
/// it, failing if anything else does.
///
/// Carrying offsets instead of a pointer only works where the pointer is pure
/// addressing. A tt.load wants the pointer itself, and a pointer that escapes
/// into a call has no frame to rebuild from, so neither can be served this
/// way.
LogicalResult collectAddressingUses(BlockArgument arg, scf::ForOp forOp,
                                    SmallVectorImpl<OpOperand *> &copyOperands) {
  SmallVector<Value> worklist{arg};
  DenseSet<Value> seen{arg};
  auto push = [&](Value value) {
    if (seen.insert(value).second)
      worklist.push_back(value);
  };

  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (isa<triton::AdvanceOp>(user)) {
        push(user->getResult(0));
        continue;
      }
      if (isa<tile::CopyOp>(user)) {
        copyOperands.push_back(&use);
        continue;
      }
      if (auto yieldOp = dyn_cast<scf::YieldOp>(user)) {
        Operation *parent = yieldOp->getParentOp();
        // The recurrence closing on itself is the thing being replaced.
        if (parent == forOp.getOperation())
          continue;
        if (auto ifOp = dyn_cast<scf::IfOp>(parent)) {
          push(ifOp.getResult(use.getOperandNumber()));
          continue;
        }
        return failure();
      }
      return failure();
    }
  }
  return success();
}

/// Can the offsets of `ptr` be rebuilt at `at`, given that offsets are carried
/// for the pointers in `carried`?
///
/// Mirrors OffsetResolver::resolve case for case, without creating any IR: the
/// rewrite replaces the loop, so every part of it has to be known to work
/// before any of it happens.
bool canResolveOffsets(Value ptr, Operation *at, const DenseSet<Value> &carried,
                       DominanceInfo &dom) {
  if (carried.contains(ptr))
    return true;

  if (auto advance = ptr.getDefiningOp<triton::AdvanceOp>()) {
    for (Value delta : advance.getOffsets())
      if (!dom.properlyDominates(delta, at))
        return false;
    return canResolveOffsets(advance.getPtr(), at, carried, dom);
  }

  if (auto ifOp = ptr.getDefiningOp<scf::IfOp>()) {
    unsigned index = cast<OpResult>(ptr).getResultNumber();
    for (Region *region : {&ifOp.getThenRegion(), &ifOp.getElseRegion()}) {
      if (region->empty())
        return false;
      auto yieldOp = dyn_cast<scf::YieldOp>(region->front().getTerminator());
      if (!yieldOp || index >= yieldOp.getNumOperands())
        return false;
      // The branch expression is rebuilt in front of the if, so it is the if
      // that its inputs have to dominate, not the use site further down.
      if (!canResolveOffsets(yieldOp.getOperand(index), ifOp, carried, dom))
        return false;
    }
    return true;
  }

  return false;
}

//===----------------------------------------------------------------------===//
// Rebuilding offsets from the ones the loop carries
//===----------------------------------------------------------------------===//

/// Expresses the offsets of any pointer in the body in terms of the offsets
/// the rewritten loop carries.
class OffsetResolver {
public:
  OffsetResolver(unsigned rank, DominanceInfo &dom) : rank(rank), dom(dom) {}

  /// State that `ptr` stands at `offsets` -- the seed is the loop's own
  /// pointer iter arg paired with its new offset iter args.
  void carry(Value ptr, ValueRange offsets) {
    known[ptr].assign(offsets.begin(), offsets.end());
  }

  /// `at` is both where the arithmetic goes and what it has to dominate.
  FailureOr<SmallVector<Value>> resolve(Value ptr, RewriterBase &rewriter,
                                        Operation *at) {
    // A cached expression is only reusable where it is in scope. The same
    // pointer is resolved once inside an scf.if branch, for a copy there, and
    // once in front of the if, for the loop's yield.
    auto cached = known.find(ptr);
    if (cached != known.end() && inScope(cached->second, at))
      return cached->second;

    if (auto advance = ptr.getDefiningOp<triton::AdvanceOp>()) {
      if (advance.getOffsets().size() != rank || !inScope(advance.getOffsets(), at))
        return failure();
      auto origin = resolve(advance.getPtr(), rewriter, at);
      if (failed(origin))
        return failure();
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(at);
      SmallVector<Value> offsets;
      for (unsigned dim = 0; dim < rank; ++dim)
        offsets.push_back(rewriter.create<arith::AddIOp>(
            advance.getLoc(), (*origin)[dim], advance.getOffsets()[dim]));
      known[ptr] = offsets;
      return offsets;
    }

    if (auto ifOp = ptr.getDefiningOp<scf::IfOp>()) {
      // Each branch moves the tile by its own amount, so the offset after the
      // if is a select rather than a fixed step -- which is exactly the case
      // no closed form over the trip count can describe.
      //
      // Both branch expressions are rebuilt in front of the if. Nothing is
      // hoisted out of the regions to do it: tt.advance is pure, so only its
      // deltas have to be in scope there, and canResolveOffsets has checked
      // that they are.
      unsigned index = cast<OpResult>(ptr).getResultNumber();
      SmallVector<SmallVector<Value>, 2> branches;
      for (Region *region : {&ifOp.getThenRegion(), &ifOp.getElseRegion()}) {
        if (region->empty())
          return failure();
        auto yieldOp = dyn_cast<scf::YieldOp>(region->front().getTerminator());
        if (!yieldOp || index >= yieldOp.getNumOperands())
          return failure();
        auto offsets = resolve(yieldOp.getOperand(index), rewriter, ifOp);
        if (failed(offsets))
          return failure();
        branches.push_back(*offsets);
      }
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(ifOp);
      SmallVector<Value> offsets;
      for (unsigned dim = 0; dim < rank; ++dim)
        offsets.push_back(rewriter.create<arith::SelectOp>(
            ifOp.getLoc(), ifOp.getCondition(), branches[0][dim],
            branches[1][dim]));
      known[ptr] = offsets;
      return offsets;
    }

    return failure();
  }

private:
  bool inScope(ValueRange values, Operation *at) {
    return llvm::all_of(values, [&](Value value) {
      return dom.properlyDominates(value, at);
    });
  }

  unsigned rank;
  DominanceInfo &dom;
  DenseMap<Value, SmallVector<Value>> known;
};

//===----------------------------------------------------------------------===//
// The rewrite
//===----------------------------------------------------------------------===//

/// Rewrite a loop that carries a block pointer so it carries that tile's
/// offsets instead, and rebuild a pointer at each access from them.
///
/// The pointer recurrence is left behind rather than unpicked. Once no copy
/// reads it, it is dead pure arithmetic: erase-unread-advance drops the
/// tt.advance ops and the canonicalizer that follows this pass drops the iter
/// args and the scf.if results that were only there to carry them.
struct CarryTileOffsets : OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  struct Candidate {
    unsigned index;
    BlockPtrFrame frame;
    SmallVector<OpOperand *> copyOperands;
  };

  LogicalResult matchAndRewrite(scf::ForOp forOp,
                                PatternRewriter &rewriter) const final {
    auto yieldOp = dyn_cast<scf::YieldOp>(forOp.getBody()->getTerminator());
    if (!yieldOp)
      return failure();

    DominanceInfo dom;
    SmallVector<Candidate, 2> candidates;

    for (auto [index, init] : llvm::enumerate(forOp.getInitArgs())) {
      auto ptrType = dyn_cast<triton::PointerType>(init.getType());
      if (!ptrType || !isa<RankedTensorType>(ptrType.getPointeeType()))
        continue;

      Candidate candidate;
      candidate.index = index;
      if (failed(readFrame(init, candidate.frame)))
        continue;

      BlockArgument arg = forOp.getRegionIterArgs()[index];
      if (failed(collectAddressingUses(arg, forOp, candidate.copyOperands)))
        continue;
      // A candidate with no copy left to serve is one this pattern has already
      // rewritten. Requiring one is what keeps the rewrite idempotent: without
      // it the greedy driver would bolt a fresh pair of iter args onto the
      // same loop on every sweep.
      if (candidate.copyOperands.empty())
        continue;

      // The rebuilt pointers read the frame from inside the body, so it has to
      // be in scope there. An init operand's frame normally is.
      if (!llvm::all_of(frameValues(candidate.frame), [&](Value value) {
            return dom.properlyDominates(value, forOp);
          }))
        continue;

      DenseSet<Value> carried{arg};
      bool resolvable =
          canResolveOffsets(yieldOp.getOperand(index), yieldOp, carried, dom) &&
          llvm::all_of(candidate.copyOperands, [&](OpOperand *use) {
            return canResolveOffsets(use->get(), use->getOwner(), carried, dom);
          });
      if (!resolvable)
        continue;

      candidates.push_back(std::move(candidate));
    }

    if (candidates.empty())
      return failure();

    return rewrite(forOp, candidates, rewriter);
  }

private:
  /// Everything below here has been checked above, so it does not fail.
  LogicalResult rewrite(scf::ForOp forOp, ArrayRef<Candidate> candidates,
                        PatternRewriter &rewriter) const {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(forOp);

    // The offsets join the existing iter args; the pointer ones stay where
    // they are so no other iter arg has to be renumbered.
    SmallVector<Value> newInits(forOp.getInitArgs());
    SmallVector<unsigned> offsetBase;
    for (const Candidate &candidate : candidates) {
      offsetBase.push_back(newInits.size());
      SmallVector<Value> initOffsets =
          buildFrameOffsets(forOp.getInitArgs()[candidate.index], rewriter);
      newInits.append(initOffsets.begin(), initOffsets.end());
    }

    auto newFor = rewriter.create<scf::ForOp>(
        forOp.getLoc(), forOp.getLowerBound(), forOp.getUpperBound(),
        forOp.getStep(), newInits);
    // scf.for builds no terminator when it is given iter args, because it
    // cannot know what to yield. The body being moved in brings its own.
    rewriter.inlineBlockBefore(forOp.getBody(), newFor.getBody(),
                               newFor.getBody()->end(),
                               newFor.getBody()->getArguments().take_front(
                                   forOp.getBody()->getNumArguments()));

    auto newYield = cast<scf::YieldOp>(newFor.getBody()->getTerminator());
    SmallVector<Value> yieldOperands(newYield.getOperands());

    DominanceInfo dom;
    for (auto [candidate, base] : llvm::zip_equal(candidates, offsetBase)) {
      unsigned rank = candidate.frame.blockShape.size();
      SmallVector<Value> carriedOffsets;
      for (unsigned dim = 0; dim < rank; ++dim)
        carriedOffsets.push_back(newFor.getRegionIterArgs()[base + dim]);

      OffsetResolver resolver(rank, dom);
      resolver.carry(newFor.getRegionIterArgs()[candidate.index],
                     carriedOffsets);

      for (OpOperand *use : candidate.copyOperands) {
        Operation *copyOp = use->getOwner();
        auto offsets = resolver.resolve(use->get(), rewriter, copyOp);
        if (failed(offsets))
          return copyOp->emitError(
              "commonir-to-hivm: carrying loop geometry failed after the loop "
              "was rebuilt; this access passed the pre-check, so the two "
              "disagree");
        rewriter.setInsertionPoint(copyOp);
        Value rebuilt = rewriter.create<triton::MakeTensorPtrOp>(
            copyOp->getLoc(), candidate.frame.base, candidate.frame.shape,
            candidate.frame.strides, *offsets, candidate.frame.blockShape,
            candidate.frame.order);
        rewriter.modifyOpInPlace(copyOp, [&] { use->set(rebuilt); });
      }

      auto yielded =
          resolver.resolve(newYield.getOperand(candidate.index), rewriter,
                           newYield);
      if (failed(yielded))
        return newYield->emitError(
            "commonir-to-hivm: carrying loop geometry failed after the loop "
            "was rebuilt; this recurrence passed the pre-check, so the two "
            "disagree");
      yieldOperands.append(yielded->begin(), yielded->end());
    }

    rewriter.setInsertionPoint(newYield);
    rewriter.replaceOpWithNewOp<scf::YieldOp>(newYield, yieldOperands);
    rewriter.replaceOp(forOp,
                       newFor.getResults().take_front(forOp.getNumResults()));
    return success();
  }
};

} // namespace

void mlir::triton::commonir::populateLoopGeometryPatterns(
    RewritePatternSet &patterns) {
  patterns.add<CarryTileOffsets>(patterns.getContext());
}
