/*
 * Copyright 2018-2020 Philippe Tillet
 * Copyright 2020-2022 OpenAI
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

#include <memory>
#include <numeric>

#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Analysis/Utility.h"
#include "triton/Analysis/ValueBounds.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#if defined(__TLE__) || defined(__ILUVATAR_TLE__)
#include "triton/Dialect/TritonGPU/IR/ExplicitLayout.h"
#endif
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"
#ifdef __TLE__
#include "tle/dialect/include/Analysis/GatherLayout.h"
#endif

namespace mlir {
namespace triton {
namespace gpu {

#define GEN_PASS_DEF_TRITONGPUOPTIMIZETHREADLOCALITY
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"

namespace {
#if defined(__TLE__) || defined(__ILUVATAR_TLE__)
static bool hasTleLayoutHint(Operation *op) {
  return op->hasAttr("tle.explicit_memory_encoding") ||
         llvm::any_of(op->getResults(), getTleLayoutHint);
}
#endif

// Change the destination layout of reshape ops allowing reorder when used by a
// reduction in order to minimize the amount of cross thread communication for
// the reduction.
struct OptimizeReshapeLayoutPattern : public OpRewritePattern<ReshapeOp> {
  OptimizeReshapeLayoutPattern(MLIRContext *context)
      : OpRewritePattern<ReshapeOp>(context, 1) {}

  LogicalResult matchAndRewrite(ReshapeOp viewOp,
                                PatternRewriter &rewriter) const override {
#if defined(__TLE__) || defined(__ILUVATAR_TLE__)
    if (hasTleLayoutHint(viewOp))
      return failure();
#endif
    if (!viewOp.getAllowReorder())
      return failure();
    std::optional<int> reductionAxis;
    for (Operation *user : viewOp.getResult().getUsers()) {
      if (auto reduceOp = dyn_cast<triton::ReduceOp>(user)) {
        if (reductionAxis) {
          if (reductionAxis != reduceOp.getAxis())
            return failure();
        } else {
          reductionAxis = reduceOp.getAxis();
        }
      }
    }
    if (!reductionAxis)
      return failure();
    RankedTensorType tensorType = viewOp.getType();
    if (auto blocked =
            mlir::dyn_cast<BlockedEncodingAttr>(tensorType.getEncoding())) {
      // If the layout already has all the elements along the reduction
      // dimension in the same thread we can skip.
      if (blocked.getThreadsPerWarp()[*reductionAxis] == 1 &&
          blocked.getWarpsPerCTA()[*reductionAxis] == 1 &&
          blocked.getCTALayout().getCTAsPerCGA()[*reductionAxis] == 1)
        return failure();
    }
    ArrayRef<int64_t> shape = tensorType.getShape();
    SmallVector<unsigned> order;
    for (int i : triton::gpu::getOrder(tensorType)) {
      if (i != *reductionAxis)
        order.push_back(i);
    }
    // Make the reduction axis last so that elements won't be distributed
    // amongst threads along this dimension.
    order.push_back(*reductionAxis);
    SmallVector<unsigned> sizePerThread(shape.size(), 1);
    auto mod = viewOp->getParentOfType<ModuleOp>();
    int numWarps = lookupNumWarps(viewOp);
    int threadsPerWarp = TritonGPUDialect::getThreadsPerWarp(mod);
    int numCTAs = TritonGPUDialect::getNumCTAs(mod);
    auto encoding =
        BlockedEncodingAttr::get(viewOp.getContext(), shape, sizePerThread,
                                 order, numWarps, threadsPerWarp, numCTAs);
    if (encoding == tensorType.getEncoding())
      return failure();
    RankedTensorType newType =
        RankedTensorType::get(shape, tensorType.getElementType(), encoding);
    if (triton::gpu::isExpensiveView(viewOp.getSrc().getType(), newType))
      return failure();
    rewriter.setInsertionPointAfter(viewOp);
    rewriter.modifyOpInPlace(viewOp, [&]() {
      viewOp.getResult().setType(newType);
      viewOp.setEfficientLayout(true);
    });
    auto cvt = ConvertLayoutOp::create(rewriter, viewOp.getLoc(), tensorType,
                                       viewOp.getResult());
    rewriter.replaceAllUsesExcept(viewOp.getResult(), cvt.getResult(), cvt);
    return success();
  }
};
} // namespace

namespace {
static bool canChangeGatherLayout(GatherOp op) {
#if defined(__TLE__) || defined(__ILUVATAR_TLE__)
  if (hasTleLayoutHint(op))
    return false;
#endif
  return !op.getEfficientLayout();
}

// Match a permutation of the low coordinate bits. The caller must still
// prove that these are exactly the physical lane bits.
static bool isLowBitXor(Value index, unsigned lanes) {
  auto op = index.getDefiningOp<arith::XOrIOp>();
  if (!op)
    return false;
  for (unsigned i : {0u, 1u}) {
    auto range = op->getOperand(i).getDefiningOp<MakeRangeOp>();
    APInt mask;
    if (range && range.getStart() == 0 &&
        matchPattern(op->getOperand(1 - i), m_ConstantInt(&mask)) &&
        !mask.isZero() && mask.ult(lanes))
      return true;
  }
  return false;
}

// Reinterpret a vector, including a vector wrapped in unit dimensions, as
// [warp, position]. There must be no data movement in either view. Compare
// physical bases before rewriting, without relying on dimension order or
// the encoding kind chosen for a preceding reshape.
static LogicalResult
exposeWarpRows(GatherOp op, RewriterBase &rewriter, GatherPolicy policy,
               llvm::SetVector<Operation *> *pending = nullptr) {
  auto src = op.getSrc().getType();
  auto idx = op.getIndices().getType();
  auto axis = op.getAxis();
  if (src.getShape() != idx.getShape() ||
      src.getNumElements() != src.getDimSize(axis) ||
      src.getNumElements() > INT32_MAX || lookupNumCTAs(op) != 1 ||
      !isa<IntegerType>(idx.getElementType()) ||
      idx.getElementTypeBitWidth() > 64)
    return failure();
  auto layout = toLinearLayout(src);
  if (layout != toLinearLayout(idx))
    return failure();
  Builder b(op.getContext());
  auto warp = b.getStringAttr("warp");
  auto lane = b.getStringAttr("lane");
  auto reg = b.getStringAttr("register");
  unsigned rows = layout.getInDimSize(warp);
  unsigned lanes = layout.getInDimSize(lane);
  unsigned slots = layout.getInDimSize(reg);
  unsigned width = lanes * slots;
  if (rows < 2 || lanes != 32 ||
      uint64_t(rows) * width != uint64_t(src.getNumElements()))
    return failure();
  auto row = b.getStringAttr("row");
  auto col = b.getStringAttr("column");
  auto view = layout.reshapeOuts({{col, width}, {row, rows}});
  if (slots > 4 || !view.sublayoutIsZero({reg, lane}, row) ||
      !view.sublayoutIsZero(warp, col)) {
    // Outer register bits can select another row in the same warp. Keep
    // those bits and the warp fixed, with one source slot per lane per row.
    if (src.getRank() != 1 || !layout.isInvertible() ||
        !isLowBitXor(op.getIndices(), lanes))
      return failure();
    rows *= slots;
    width = lanes;
    slots = 1;
    auto inner = layout.reshapeOuts({{col, width}, {row, rows}});
    if (!inner.sublayoutIsZero(lane, row) ||
        !inner.sublayoutIsZero({reg, warp}, col))
      return failure();
  }
  auto proof = proveGatherRows(op, width, slots);
  if (proof == GatherRowProof::Unknown ||
      (policy.useWarpRows && !policy.useWarpRows(op, slots)))
    return failure();

  // Reuse this proof and the masked offsets only within the current
  // rewrite. A consumer guard never licenses rewriting a sibling.
  Value index = op.getIndices();
  GatherOp first = op;
  SmallVector<GatherOp> group{op};
  if (proof == GatherRowProof::WholeIndex && !index.hasOneUse()) {
    for (OpOperand &use : index.getUses()) {
      auto other = dyn_cast<GatherOp>(use.getOwner());
      if (!other || other == op || &use != &other.getIndicesMutable() ||
          other->getBlock() != op->getBlock() || other.getAxis() != axis ||
          other.getSrc().getType() != src || !canChangeGatherLayout(other))
        continue;
      group.push_back(other);
      if (other->isBeforeInBlock(first))
        first = other;
    }
  }
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(first);

  // Only narrow after proving the group in the original integer width.
  // All live indices are non-negative and bounded by the logical extent.
  Location loc = first.getLoc();
  auto i32 = rewriter.getI32Type();
  auto indexType = idx.clone(i32);
  if (idx.getElementTypeBitWidth() < 32)
    index = arith::ExtUIOp::create(rewriter, loc, indexType, index);
  else if (idx.getElementTypeBitWidth() > 32)
    index = arith::TruncIOp::create(rewriter, loc, indexType, index);
  auto mask = arith::ConstantOp::create(
      rewriter, loc,
      DenseElementsAttr::get(indexType, rewriter.getI32IntegerAttr(width - 1)));
  auto offsets = arith::AndIOp::create(rewriter, loc, index, mask);
  SmallVector<int64_t> shape{rows, width};
  Value indices = ReshapeOp::create(rewriter, loc, shape, offsets);
  for (GatherOp item : group) {
    if (pending && item != op)
      pending->remove(item.getOperation());
    rewriter.setInsertionPoint(item);
    auto where = item.getLoc();
    Value data = ReshapeOp::create(rewriter, where, shape, item.getSrc());
    auto gather = GatherOp::create(rewriter, where, data, indices, 1);
    gather.setEfficientLayout(true);
    rewriter.replaceOpWithNewOp<ReshapeOp>(item, item.getType(), gather,
                                           /*allowReorder=*/false,
                                           /*efficientLayout=*/true);
  }
  return success();
}
} // namespace

// This function considers a gather op in isolation and attempts to determine
// whether an optimized layout can be applied to the source and index tensors.
static LogicalResult setOptimizedGatherLayout(GatherOp op, RewriterBase &b,
                                              GatherPolicy policy) {
  RankedTensorType srcType = op.getSrc().getType();
  RankedTensorType idxType = op.getIndices().getType();

  // Determine a warp-local gather layout that minimizes the number of emitted
  // warp shuffles.
  unsigned numThreadsPerWarp = lookupThreadsPerWarp(b);
  unsigned numWarps = lookupNumWarps(op);

  // If in a gather column, each thread owns `srcSizePerThread[axis]` elements
  // in the source tensor and `idxSizePerThread[axis]` elements in the index
  // tensor (including broadcasting), then the number of index shuffles per
  // column is `srcSizePerThread[axis] * idxSizePerThread[axis]`. This is then
  // replicated over the number of columns in which a thread owns (an equal
  // number of) elements, which is `product(srcSizePerThread[i] for i != axis)`.
  //
  // Thus, the total number of index shuffles is `product(srcSizePerThread) *
  // idxSizePerThread[axis]`. Since we cannot alter the number of threads per
  // warp or the number of warps, `product(srcSizePerThread)` is just a function
  // of the shape.
  //
  // So we want to minimize `idxSizePerThread[axis]`. Note that broadcasting is
  // forbidden in the source tensor but allowed in the index tensor. Choose the
  // smallest value while still ensuring that a warp spans whole columns.
  //
  // In order to prevent broadcasting in the source tensor layout, ensure
  //
  //   sizePerThread(i) * threadsPerWarp(i) * warpsPerCTA(i) = shape(i)
  //
  // For all i != axis in the source tensor. The same relationship must hold for
  // the index tensor. This means we can't just set `idxSizePerThread[axis]` to
  // 1 and compute the rest from that. Find the smallest value where this
  // relationship is still respected.

  // We know that the layouts will be the same between the two tensors except
  // for `sizePerThread[axis]`.
  unsigned axis = op.getAxis();
  unsigned rank = srcType.getRank();
  // This transformation only redistributes values within a CTA. It cannot
  // make the whole source column local if the cluster splits that column.
  if (rank == 1 ||
      (policy.plan && getCTASplitNum(srcType.getEncoding())[axis] != 1))
    return failure();
  SmallVector<unsigned> threadsPerWarp(rank);
  SmallVector<unsigned> warpsPerCTA(rank);
  SmallVector<unsigned> order;
  order.push_back(axis);

  // Minimize `sizePerThread[axis]` by putting as many theads along the axis as
  // possible, limited to the actual size of the dimension.
  unsigned maxThreadsInAxis =
      std::min<unsigned>(srcType.getDimSize(axis), numThreadsPerWarp);
  threadsPerWarp[axis] = maxThreadsInAxis;

  // Now spread them along the other dimensions. Do this according to order
  // (arbitrary).
  unsigned threadsToAlloc = numThreadsPerWarp / maxThreadsInAxis;
  for (unsigned dim : getThreadOrder(srcType)) {
    if (dim == axis)
      continue;
    // The gather axis is now the fastest-changing dimension.
    order.push_back(dim);
    unsigned nextThreadAlloc =
        std::min<unsigned>(srcType.getDimSize(dim), threadsToAlloc);
    threadsPerWarp[dim] = nextThreadAlloc;
    threadsToAlloc /= nextThreadAlloc;
  }
  assert(llvm::none_of(threadsPerWarp, [](unsigned c) { return c == 0; }));

  // There must be one warp along the gather axis.
  warpsPerCTA[axis] = 1;
  // Allocate the remaining warps in the same manner.
  unsigned warpsToAlloc = numWarps;
  for (unsigned dim : getWarpOrder(srcType)) {
    if (dim == axis)
      continue;
    unsigned warpsCanFit = srcType.getDimSize(dim) / threadsPerWarp[dim];
    assert(warpsCanFit != 0);
    unsigned nextWarpAlloc = std::min<unsigned>(warpsCanFit, warpsToAlloc);
    warpsPerCTA[dim] = nextWarpAlloc;
    warpsToAlloc /= nextWarpAlloc;
  }
  assert(llvm::none_of(warpsPerCTA, [](unsigned c) { return c == 0; }));

  // Just set `sizePerThread` to 1 along other dimensions and let broadcasting
  // handling it. This also means we can use the same layout between the source
  // and index tensors for simplicity.
  SmallVector<unsigned> sizePerThread(rank, 1);
  sizePerThread[axis] = srcType.getDimSize(axis) / threadsPerWarp[axis];

  // Overflow by broadcasting along the gather axis since this is the most
  // predictable.
  threadsPerWarp[axis] *= threadsToAlloc;
  warpsPerCTA[axis] *= warpsToAlloc;

  assert(product(threadsPerWarp) == numThreadsPerWarp);
  assert(product(warpsPerCTA) == numWarps);

  // Construct the new layout.
  MLIRContext *ctx = srcType.getContext();
  auto baseLayout = cast<LayoutEncodingTrait>(srcType.getEncoding());
  auto ctaLayout = getCTALayout(baseLayout);
  auto newLayout = BlockedEncodingAttr::get(ctx, sizePerThread, threadsPerWarp,
                                            warpsPerCTA, order, ctaLayout);

  // Only the newly eligible case splits queries across warps. Preserve the
  // coalesced index/result layout when the source alone can be repacked.
  // If neither candidate will use shuffles, avoid paying for conversions
  // just to perform the gather through shared memory.
  auto newSrc = srcType.cloneWithEncoding(newLayout);
  auto newIdx = idxType.cloneWithEncoding(newLayout);
  bool keepIndices = false;
  bool distributed =
      warpsPerCTA[axis] > 1 &&
      idxType.getDimSize(axis) > sizePerThread[axis] * threadsPerWarp[axis];
  if (policy.plan && distributed) {
    keepIndices = policy.plan(op, newSrc, idxType).scope != GatherScope::Shared;
    if (!keepIndices &&
        policy.plan(op, newSrc, newIdx).scope == GatherScope::Shared)
      return failure();
  }

  // Update the layout on the gather op and insert conversions.
  auto cvtSrc = ConvertLayoutOp::create(b, op.getLoc(), newSrc, op.getSrc());
  Value indices = op.getIndices();
  if (!keepIndices) {
    indices = ConvertLayoutOp::create(b, op.getLoc(), newIdx, indices);
    b.setInsertionPointAfter(op);
    auto cvtOut =
        ConvertLayoutOp::create(b, op.getLoc(), op.getType(), op.getResult());
    b.replaceAllUsesExcept(op.getResult(), cvtOut, cvtOut);
  }

  b.modifyOpInPlace(op, [&] {
    op.getSrcMutable().set(cvtSrc);
    if (!keepIndices) {
      op.getIndicesMutable().set(indices);
      op.getResult().setType(op.getType().cloneWithEncoding(newLayout));
    }

    // Mark the layout as optimized on the op to prevent it from being changed.
    op.setEfficientLayout(true);
  });

  // The generic pass may distribute queries even when the default backend
  // still needs scratch. Only promise a register path for a policy that
  // actually accepted that candidate.
  assert((distributed && !policy.plan) ||
         GatherLoweringHelper(op).isWarpLocal() ||
         (policy.plan &&
          policy.plan(op, op.getSrc().getType(), op.getIndices().getType())
                  .scope != GatherScope::Shared));

  return success();
}

namespace {
struct OptimizeGatherLayoutPattern : public mlir::OpRewritePattern<GatherOp> {
  OptimizeGatherLayoutPattern(MLIRContext *ctx, GatherPolicy policy)
      : OpRewritePattern(ctx), policy(policy) {}
  GatherPolicy policy;

  LogicalResult matchAndRewrite(GatherOp op,
                                PatternRewriter &rewriter) const override {
    if (!canChangeGatherLayout(op))
      return failure();
#ifdef __TLE__
    if (tle::hasUniformWarpLocalGather(op)) {
      rewriter.modifyOpInPlace(op, [&] { op.setEfficientLayout(true); });
      return success();
    }
#endif
    if (policy.plan) {
      auto src = op.getSrc().getType();
      auto idx = op.getIndices().getType();
      // A rank-one gather has no competing column layout to choose.
      // Avoid carrying the equivalent row views through the whole pipeline.
      if (src.getRank() == 1)
        return failure();
      if (src.getNumElements() == src.getDimSize(op.getAxis()) &&
          succeeded(exposeWarpRows(op, rewriter, policy)))
        return success();
      // Repacking a register-only gather would introduce communication.
      if (policy.plan(op, src, idx).scope == GatherScope::Thread)
        return failure();
    }
    return setOptimizedGatherLayout(op, rewriter, policy);
  }
};
} // namespace

namespace {
// Multiple cross-warp reads of the same SSA value can use one staging
// operation. Join and split only append or remove local register bits.
static void combineSharedGathers(ArrayRef<GatherOp> group) {
  if (group.size() < 2 || !llvm::isPowerOf2_64(group.size()))
    return;
  auto first = group.front();
  auto src = first.getSrc().getType();
  auto idx = first.getIndices().getType();
  auto enc = dyn_cast<BlockedEncodingAttr>(src.getEncoding());
  if (src.getRank() != 1 || !enc ||
      !isa<BlockedEncodingAttr>(idx.getEncoding()) ||
      !src.getElementType().isIntOrFloat() ||
      !idx.getElementType().isInteger(32) || lookupNumCTAs(first) != 1 ||
      enc.getWarpsPerCTA()[0] < 2 || !hasUniformControlFlow(first) ||
      src.getNumElements() <=
          enc.getThreadsPerWarp()[0] * enc.getSizePerThread()[0])
    return;

  // Keep both gathered values and indices in the full-occupancy budget.
  uint64_t words = 1 + llvm::divideCeil(src.getElementTypeBitWidth(), 32u);
  if (group.size() * getTotalElemsPerThread(idx) * words > 65536 / 2048)
    return;
  SmallVector<Value> level;
  for (auto op : group) {
    if (!canChangeGatherLayout(op) || op.getIndices().getType() != idx)
      return;
    Operation *index = op.getIndices().getDefiningOp();
    if (index && index->getBlock() == first->getBlock() &&
        !index->isBeforeInBlock(first))
      return;
    level.push_back(op.getIndices());
  }
  OpBuilder builder(first);
  auto loc = first.getLoc();
  while (level.size() > 1) {
    for (size_t i = 0; i < level.size() / 2; ++i)
      level[i] = JoinOp::create(builder, loc, level[i * 2], level[i * 2 + 1]);
    level.resize(level.size() / 2);
  }
  auto joined = cast<RankedTensorType>(level.front().getType());
  SmallVector<int64_t> flatShape{joined.getNumElements()};
  Value indices = ReshapeOp::create(builder, loc, flatShape, level.front());
  auto gather = GatherOp::create(builder, loc, first.getSrc(), indices, 0);
  gather.setEfficientLayout(true);
  auto resultType = joined.clone(src.getElementType());
  level.front() = ReshapeOp::create(builder, loc, resultType, gather,
                                    /*allowReorder=*/false,
                                    /*efficientLayout=*/true);
  while (level.size() < group.size()) {
    SmallVector<Value> next;
    for (Value value : level) {
      auto split = SplitOp::create(builder, loc, value);
      llvm::append_range(next, split->getResults());
    }
    level.swap(next);
  }
  for (auto [op, value] : llvm::zip(group, level)) {
    op->getResult(0).replaceAllUsesWith(value);
    op->erase();
  }
}

static void reuseGatherSources(ModuleOp mod) {
  // Sharing a staging buffer has a separate proof and stays restricted
  // to consecutive operations.
  SmallVector<SmallVector<GatherOp>> runs;
  mod.walk([&](GatherOp op) {
    if (runs.empty() || op->getPrevNode() != runs.back().back().getOperation())
      runs.emplace_back();
    runs.back().push_back(op);
  });
  for (const auto &run : runs) {
    if (run.size() < 2)
      continue;
    llvm::MapVector<Value, SmallVector<GatherOp>> groups;
    for (auto op : run)
      groups[op.getSrc()].push_back(op);
    for (auto &entry : groups)
      combineSharedGathers(entry.second);
  }
}

class TritonGPUOptimizeThreadLocalityPass
    : public impl::TritonGPUOptimizeThreadLocalityBase<
          TritonGPUOptimizeThreadLocalityPass> {
public:
  explicit TritonGPUOptimizeThreadLocalityPass(GatherPolicy policy = {})
      : policy(policy) {}

private:
  GatherPolicy policy;
  void runOnOperation() override {
    ModuleOp mod = getOperation();

    // First try to optimize the layout of views and gathers.
    mlir::RewritePatternSet layoutPatterns(&getContext());
    layoutPatterns.add<OptimizeReshapeLayoutPattern>(&getContext());
    layoutPatterns.add<OptimizeGatherLayoutPattern>(&getContext(), policy);
    if (mlir::applyPatternsGreedily(mod, std::move(layoutPatterns)).failed()) {
      signalPassFailure();
    }

    DenseSet<triton::ReduceOp> reduceOps;
    mod.walk([&](triton::ReduceOp reduce) -> void {
      auto srcType = cast<RankedTensorType>(reduce.getOperands()[0].getType());
      auto rank = srcType.getShape().size();
      auto srcEncoding = srcType.getEncoding();
      auto reductionOp = getReductionOp(reduce);
      if (!reductionOp ||
          !isa<arith::AddFOp, arith::MulFOp, arith::MaximumFOp,
               arith::MaxNumFOp, arith::MinimumFOp, arith::MinNumFOp>(
              reductionOp.value()))
        return;
      // TODO: relax this restriction
      if (!(isa<triton::gpu::BlockedEncodingAttr>(srcEncoding) && rank > 1))
        return;
      // The code currently assumes that the reduction is happening on the most
      // inner dim.
      if (reduce.getAxis() != rank - 1)
        return;
      for (auto operand : reduce->getOperands()) {
        if (!operand.getDefiningOp<triton::LoadOp>())
          return;
      }
      auto elemsPerThread =
          triton::gpu::getElemsPerThread(srcType)[reduce.getAxis()];
      // Not worth applying this optimization if there is only one element per
      // thread on the reduction axis
      if (elemsPerThread == 1)
        return;
      if (!reduce->hasOneUse())
        return;
      Operation *user = *(reduce->getUsers().begin());
#if defined(__TLE__) || defined(__ILUVATAR_TLE__)
      if (hasTleLayoutHint(reduce) || hasTleLayoutHint(user))
        return;
#endif
      if (!user->hasOneUse())
        return;
      OpOperand &yieldOpOperand = *(user->getUses().begin());
      auto yieldOp = dyn_cast<scf::YieldOp>(yieldOpOperand.getOwner());
      if (!yieldOp)
        return;
      auto operandNumber = yieldOpOperand.getOperandNumber();
      Block *block = reduce->getBlock();
      Operation *parentOp = block->getParentOp();
      auto forOp = dyn_cast<scf::ForOp>(parentOp);
      if (!forOp)
        return;
      auto argNum = yieldOpOperand.getOperandNumber();
      auto oldAccum = forOp.getInitArgs()[argNum];
      auto cstOp = oldAccum.getDefiningOp<arith::ConstantOp>();
      if (!cstOp)
        return;
      reduceOps.insert(reduce);
    });

    IRRewriter builder(&getContext());
    for (auto reduce : reduceOps) {
      builder.setInsertionPoint(reduce);
      auto srcType = cast<RankedTensorType>(reduce.getOperands()[0].getType());
      auto srcShape = srcType.getShape();
      auto srcEncoding = srcType.getEncoding();
      assert(isa<triton::gpu::BlockedEncodingAttr>(srcEncoding) &&
             "Thread locality optimization only supports blocked encoding");
      auto blocked = dyn_cast<triton::gpu::BlockedEncodingAttr>(srcEncoding);
      auto elemsPerThread =
          triton::gpu::getElemsPerThread(srcType)[reduce.getAxis()];
      auto rank = srcShape.size();
      // create new layouts
      auto blocked3d = getThreadLocalityOptimizedEncoding(reduce);
      auto viewOpTensorShape = getThreadLocalityOptimizedShape(reduce);
      auto viewOpTensorType = RankedTensorType::get(
          viewOpTensorShape, srcType.getElementType(), blocked3d);
      auto slice2d = triton::gpu::SliceEncodingAttr::get(mod.getContext(), rank,
                                                         blocked3d);
      // Get forOp
      assert(reduce->hasOneUse());
      OpOperand &use = *(reduce->getUses().begin());
      auto operandNumber = use.getOperandNumber();
      auto oldUpdate = use.getOwner();
      assert(oldUpdate->getNumOperands() == 2);
      auto accumOperandNumber = (operandNumber == 0) ? 1 : 0;
      auto accumOperand = oldUpdate->getOperand(accumOperandNumber);
      assert(isa<BlockArgument>(accumOperand));
      auto blockArg = dyn_cast<BlockArgument>(accumOperand);
      auto blockArgNum = blockArg.getArgNumber();
      auto forOp = dyn_cast<scf::ForOp>(blockArg.getOwner()->getParentOp());
      // get oldAccum
      auto oldAccum =
          forOp.getInitArgs()[blockArgNum - forOp.getNumInductionVars()];
      // get old loop user
      Value loopResult =
          forOp.getResult(blockArgNum - forOp.getNumInductionVars());
      assert(loopResult.hasOneUse());
      OpOperand &loopUse = *(loopResult.getUses().begin());
      Operation *loopUser = loopUse.getOwner();
      // get old loop yield
      auto oldYield = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
      // create newAccum initialization
      auto newAccum =
          createAccum(builder, reduce, oldAccum, viewOpTensorShape, slice2d);
      // create new loop by copying the old for op signature and appending
      // newAccum to the block arguments
      auto newLoop = replaceForOpWithNewSignature(
          builder, forOp, ValueRange{newAccum->getResult(0)});
      // create thread local reduction (also adds viewOps)
      auto newReduce = createReduce(builder, reduce, viewOpTensorType);

      // create new accum update
      auto newUpdate = createUpdate(builder, newLoop, newReduce, oldUpdate);
      // create new yield
      auto newYield = createYield(builder, newLoop, oldYield,
                                  newUpdate->getResult(0), blockArgNum);
      // create post loop reduction on the original reduce axis
      auto newReduce2 = createPostLoopReduce(builder, newLoop, reduce);
      // add convert_layout to get back to original layout, the result layout
      // should now match the layout of the old accumulator (%cst)
      Type destType = loopResult.getType();
      auto cvtLayout = createConvertLayout(builder, destType, newReduce2);
      // incorporate the original accumulator value into the final result
      auto finalOp = incorporateOriginalAccumulatorValue(builder, oldUpdate,
                                                         cvtLayout, oldAccum);
      // Replace the old loop user with the final result
      loopUser->setOperand(loopUse.getOperandNumber(), finalOp->getResult(0));

      // cleanup
      oldYield.erase();
      forOp.erase();
    }
  };

private:
  std::optional<Operation *> getReductionOp(triton::ReduceOp reduce) const {
    auto numRegions = reduce->getNumRegions();
    if (numRegions != 1)
      return std::nullopt;
    Region &region = reduce->getRegion(0);
    auto numBlocks = region.getBlocks().size();
    if (numBlocks != 1)
      return std::nullopt;
    Block &block = region.front();
    auto blockWithoutTerminator = block.without_terminator();
    auto blockSizeWithoutTerminator = std::distance(
        blockWithoutTerminator.begin(), blockWithoutTerminator.end());
    if (blockSizeWithoutTerminator != 1)
      return std::nullopt;
    Operation *op = &block.front();
    return std::optional<Operation *>(op);
  }
  Operation *incorporateOriginalAccumulatorValue(OpBuilder &builder,
                                                 Operation *oldUpdate,
                                                 Operation *cvtLayout,
                                                 Value oldAccum) const {
    builder.setInsertionPointAfter(cvtLayout);
    IRMapping mapping;
    mapping.map(oldUpdate->getOperand(0), oldAccum);
    mapping.map(oldUpdate->getOperand(1), cvtLayout->getResult(0));
    auto finalOp = cloneWithInferType(builder, &(*oldUpdate), mapping);
    return finalOp;
  }
  Operation *createConvertLayout(OpBuilder &builder, Type destType,
                                 Operation *newReduce) const {
    builder.setInsertionPointAfter(newReduce);
    auto newCvt = triton::gpu::ConvertLayoutOp::create(
        builder, newReduce->getLoc(), destType, newReduce->getResult(0));
    return newCvt;
  }

  Operation *createPostLoopReduce(OpBuilder &builder, scf::ForOp &loop,
                                  triton::ReduceOp &reduce) const {
    auto resultIndex =
        loop.getBody()->getNumArguments() - 1 - loop.getNumInductionVars();
    auto newLoopResult = loop.getResult(resultIndex);
    builder.setInsertionPointAfter(loop);
    IRMapping mapping;
    mapping.map(*(reduce.getOperands().begin()), newLoopResult);
    auto newReduce2 = cloneWithInferType(builder, &(*reduce), mapping);
    return newReduce2;
  }

  Operation *createYield(OpBuilder &builder, scf::ForOp &loop,
                         scf::YieldOp &oldYield, Value newUpdate,
                         int oldAccumBlockArgNum) const {
    builder.setInsertionPoint(oldYield);
    SmallVector<Value> yieldValues = llvm::to_vector(oldYield.getOperands());
    yieldValues[oldAccumBlockArgNum - 1] =
        loop.getBody()->getArgument(oldAccumBlockArgNum);
    yieldValues.push_back(newUpdate);
    auto newYield =
        scf::YieldOp::create(builder, oldYield.getLoc(), yieldValues);
    return newYield;
  }

  Operation *createUpdate(OpBuilder &builder, scf::ForOp &loop,
                          Operation *newReduce, Operation *oldUpdate) const {
    auto blockArgNum = loop.getBody()->getNumArguments() - 1;
    auto newArg = loop.getBody()->getArgument(blockArgNum);
    builder.setInsertionPointAfter(newReduce);
    IRMapping mapping;
    mapping.map(oldUpdate->getOperand(0), newArg);
    mapping.map(oldUpdate->getOperand(1), newReduce->getResult(0));
    auto newUpdate = cloneWithInferType(builder, oldUpdate, mapping);
    return newUpdate;
  }

  Operation *createReduce(OpBuilder &builder, triton::ReduceOp reduce,
                          Type viewOpTensorType) const {
    auto srcType = cast<RankedTensorType>(reduce.getOperands()[0].getType());
    auto rank = srcType.getShape().size();
    builder.setInsertionPointAfter(reduce);
    IRMapping mapping;
    for (auto operand : reduce.getOperands()) {
      auto viewOp = triton::ReshapeOp::create(
          builder, reduce.getLoc(), viewOpTensorType, operand,
          /*allowReorder=*/true, /*efficientLayout=*/true);
      mapping.map(operand, viewOp);
    }

    auto newReduce = cloneWithInferType(builder, &(*reduce), mapping);
    newReduce->setAttr("axis", builder.getI32IntegerAttr(rank));
    auto typeInfer = dyn_cast<InferTypeOpInterface>(newReduce);
    if (typeInfer) {
      SmallVector<Type, 1> newTypes;
      auto success = typeInfer.inferReturnTypes(
          newReduce->getContext(), newReduce->getLoc(),
          newReduce->getOperands(), newReduce->getAttrDictionary(),
          newReduce->getPropertiesStorage(), newReduce->getRegions(), newTypes);
      if (succeeded(success)) {
        for (size_t i = 0; i < newTypes.size(); i++)
          newReduce->getResult(i).setType(newTypes[i]);
      }
    }
    return newReduce;
  }

  // Work around the lack of support for MaxNumFOp and MinNumFOp in
  // arith::getNeutralElement.
  std::optional<TypedAttr> getNeutralElement(Operation *op) const {
    if (isa<arith::MaxNumFOp, arith::MinNumFOp>(op)) {
      OpBuilder builder(op->getContext());

      Type resultType = op->getResult(0).getType();
      const llvm::fltSemantics &semantic =
          llvm::cast<FloatType>(resultType).getFloatSemantics();
      if (isa<arith::MaxNumFOp>(op)) {
        return builder.getFloatAttr(
            resultType, APFloat::getInf(semantic, /*Negative=*/true));
      }
      if (isa<arith::MinNumFOp>(op)) {
        return builder.getFloatAttr(
            resultType, APFloat::getInf(semantic, /*Negative=*/false));
      }
    } else {
      return mlir::arith::getNeutralElement(op);
    }
    llvm_unreachable("Unhandled reduction op");
    return std::nullopt;
  }

  Operation *createAccum(OpBuilder &builder, triton::ReduceOp reduce,
                         Value &oldAccum, SmallVector<int64_t> &shape,
                         Attribute &slice2d) const {
    // Drop the last dimension (thread locality dimension)
    SmallVector<int64_t> accumShape(shape.begin(), shape.end() - 1);
    auto elemType = cast<RankedTensorType>(oldAccum.getType()).getElementType();
    // Create tensor type for the new accumulator
    auto accumType = RankedTensorType::get(accumShape, elemType, slice2d);
    // Create new accumulator
    builder.setInsertionPointAfter(oldAccum.getDefiningOp());
    auto reductionOp = getReductionOp(reduce);
    assert(reductionOp && "Processing a reduce that is not supported!");
    auto neutralVal = getNeutralElement(reductionOp.value());
    assert(neutralVal && "Could not find neutral value for reduction op!");
    auto denseAttr = DenseElementsAttr::get(accumType, neutralVal.value());
    auto newAccum = arith::ConstantOp::create(builder, oldAccum.getLoc(),
                                              accumType, denseAttr);
    return newAccum;
  }

  SmallVector<int64_t>
  getThreadLocalityOptimizedShape(triton::ReduceOp reduce) const {
    auto srcType = cast<RankedTensorType>(reduce.getOperands()[0].getType());
    auto srcShape = srcType.getShape();
    auto rank = srcShape.size();
    auto elemsPerThread =
        triton::gpu::getElemsPerThread(srcType)[reduce.getAxis()];
    auto viewOpTensorShape = insertValue(srcShape, rank, 1);
    viewOpTensorShape[reduce.getAxis()] /= elemsPerThread;
    viewOpTensorShape[rank] = elemsPerThread;
    return viewOpTensorShape;
  }

  BlockedEncodingAttr
  getThreadLocalityOptimizedEncoding(triton::ReduceOp reduce) const {
    auto srcType = cast<RankedTensorType>(reduce.getOperands()[0].getType());
    auto rank = srcType.getShape().size();
    auto srcEncoding = srcType.getEncoding();
    auto blocked = dyn_cast<triton::gpu::BlockedEncodingAttr>(srcEncoding);
    auto sizePerThread3d =
        insertValue(blocked.getSizePerThread(), rank,
                    blocked.getSizePerThread()[reduce.getAxis()]);
    sizePerThread3d[reduce.getAxis()] = 1;
    auto threadsPerWarp3d = insertValue(blocked.getThreadsPerWarp(), rank, 1);
    auto warsPerCTA3d = insertValue(blocked.getWarpsPerCTA(), rank, 1);
    auto order3d = insertValue(blocked.getOrder(), 0, rank);
    auto ctaLl = blocked.getCTALayout().getLinearLayout();
    auto kBlocked = *ctaLl.getInDimNames().begin();
    auto *ctx = kBlocked.getContext();
    auto dim = standardOutDimNames(ctx, rank + 1)[rank];
    ctaLl *= LinearLayout::identity1D(1, kBlocked, dim);
    auto ctaLayout3d = CTAEncodingAttr::get(ctx, ctaLl);
    auto blocked3d = triton::gpu::BlockedEncodingAttr::get(
        reduce.getContext(), sizePerThread3d, threadsPerWarp3d, warsPerCTA3d,
        order3d, ctaLayout3d);
    return blocked3d;
  }

  template <typename T>
  SmallVector<T> insertValue(ArrayRef<T> vec, unsigned index, int value) const {
    SmallVector<T> res(vec.begin(), vec.end());
    res.insert(res.begin() + index, static_cast<T>(value));
    return res;
  }
  template <typename T>
  SmallVector<T> insertValue(const SmallVector<T> &vec, unsigned index,
                             int value) const {
    SmallVector<T> res(vec.begin(), vec.end());
    res.insert(res.begin() + index, static_cast<T>(value));
    return res;
  }
};
} // namespace

// This walk only touches rank-one gathers. Singleton wrappers are
// handled earlier, before the multi-dimensional layout search can
// introduce a conversion. Sibling rewrites remove their own work items.
void optimizeGatherRows(ModuleOp mod, GatherPolicy policy) {
  llvm::SetVector<Operation *> pending;
  mod.walk([&](GatherOp op) {
    if (op.getSrc().getType().getRank() == 1 && canChangeGatherLayout(op))
      pending.insert(op.getOperation());
  });
  if (pending.empty())
    return;
  IRRewriter rewriter(mod.getContext());
  while (!pending.empty()) {
    auto op = cast<GatherOp>(pending.pop_back_val());
    (void)exposeWarpRows(op, rewriter, policy, &pending);
  }
  reuseGatherSources(mod);
}

std::unique_ptr<OperationPass<ModuleOp>>
createOptimizeThreadLocalityWithGatherPolicy(GatherPolicy policy) {
  return std::make_unique<TritonGPUOptimizeThreadLocalityPass>(policy);
}

} // namespace gpu
} // namespace triton
} // namespace mlir
