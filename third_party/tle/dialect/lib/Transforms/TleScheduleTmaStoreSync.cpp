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

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "nvidia/include/Dialect/NVWS/IR/Dialect.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "tle/dialect/include/Transforms/Passes.h"
#include "tle/dialect/include/Transforms/TransformAttrs.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::triton::tle {

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
namespace ttng = mlir::triton::nvidia_gpu;
namespace ttnvws = mlir::triton::nvws;

#define GEN_PASS_DEF_TRITONTLESCHEDULETMASTORESYNC
#include "tle/dialect/include/Transforms/Passes.h.inc"

namespace {

struct PendingTMAStoreGroup {
  SmallVector<Value, 2> sourceRoots;
  // Slot rotation period when every store in the group targets a circular
  // buffer slot selected by `iv % period`; nullopt means unknown/non-rotating.
  std::optional<int64_t> circularPeriod;
};

static Value canonicalizeWarpSpecializeCapture(Value value) {
  while (auto blockArg = dyn_cast<BlockArgument>(value)) {
    Block *block = blockArg.getOwner();
    auto partitions =
        dyn_cast_or_null<ttg::WarpSpecializePartitionsOp>(block->getParentOp());
    if (!partitions)
      break;
    auto wsOp = dyn_cast<ttg::WarpSpecializeOp>(partitions->getParentOp());
    if (!wsOp)
      break;
    unsigned argNo = blockArg.getArgNumber();
    OperandRange captures = wsOp.getExplicitCaptures();
    if (argNo >= captures.size())
      break;
    value = captures[argNo];
  }
  return value;
}

static Value getMemDescRootImpl(Value value,
                                SmallVectorImpl<Value> *indices) {
  Value current = canonicalizeWarpSpecializeCapture(value);
  while (true) {
    if (auto index = current.getDefiningOp<ttg::MemDescIndexOp>()) {
      if (indices)
        indices->push_back(index.getIndex());
      current = canonicalizeWarpSpecializeCapture(index.getSrc());
      continue;
    }
    if (auto subslice = current.getDefiningOp<ttg::MemDescSubsliceOp>()) {
      current = canonicalizeWarpSpecializeCapture(subslice.getSrc());
      continue;
    }
    if (auto alias = current.getDefiningOp<MemDescAliasOp>()) {
      current = canonicalizeWarpSpecializeCapture(alias.getSrc());
      continue;
    }
    if (auto trans = current.getDefiningOp<ttg::MemDescTransOp>()) {
      current = canonicalizeWarpSpecializeCapture(trans.getSrc());
      continue;
    }
    if (auto reshape = current.getDefiningOp<ttg::MemDescReshapeOp>()) {
      current = canonicalizeWarpSpecializeCapture(reshape.getSrc());
      continue;
    }
    if (auto reinterpret = current.getDefiningOp<ttg::MemDescReinterpretOp>()) {
      current = canonicalizeWarpSpecializeCapture(reinterpret.getSrc());
      continue;
    }
    if (auto wgmmaView = current.getDefiningOp<MemDescWGMMAViewOp>()) {
      current = canonicalizeWarpSpecializeCapture(wgmmaView.getSrc());
      continue;
    }
    break;
  }
  return current;
}

static Value getMemDescRoot(Value value) {
  return getMemDescRootImpl(value, /*indices=*/nullptr);
}

static std::optional<int64_t> getConstantIntegerValue(Value value) {
  APInt constant;
  if (matchPattern(value, m_ConstantInt(&constant)))
    return constant.getSExtValue();
  return std::nullopt;
}

// Returns the slot rotation period when `store` addresses its shared memory
// source through indices that are either compile-time constants or of the
// form `iv % C`, where `iv` is the induction variable of the scf.for
// containing `store` and the loop step is 1. Under those conditions
// consecutive iterations write disjoint slots that only repeat every C
// iterations, so a trailing wait may leave up to C - 1 groups in flight.
static std::optional<int64_t> detectCircularBufferPeriod(Operation *store,
                                                         Value memDesc) {
  SmallVector<Value, 4> indices;
  getMemDescRootImpl(memDesc, &indices);

  std::optional<int64_t> period;
  for (Value index : indices) {
    // A constant index selects the same slot every iteration; it neither
    // rotates nor invalidates rotation established by other levels.
    if (getConstantIntegerValue(index))
      continue;

    Operation *def = index.getDefiningOp();
    if (!def || !isa<arith::RemSIOp, arith::RemUIOp>(def))
      return std::nullopt;

    std::optional<int64_t> divisor =
        getConstantIntegerValue(def->getOperand(1));
    if (!divisor || *divisor <= 1)
      return std::nullopt;

    auto forOp = store->getParentOfType<scf::ForOp>();
    if (!forOp || def->getOperand(0) != forOp.getInductionVar())
      return std::nullopt;
    std::optional<int64_t> step = getConstantIntegerValue(forOp.getStep());
    if (!step || *step != 1)
      return std::nullopt;

    period = period ? std::min(*period, *divisor) : divisor;
  }
  return period;
}

static std::optional<int64_t> mergePeriod(std::optional<int64_t> lhs,
                                          std::optional<int64_t> rhs) {
  if (!lhs || !rhs)
    return std::nullopt;
  return std::min(*lhs, *rhs);
}

// Number of commit groups that may safely remain in flight when draining all
// pending groups. Non-zero only when every pending group rotates through
// circular buffer slots, in which case period - 1 older groups can still be
// outstanding without hazarding the slot written next.
static unsigned relaxedDrainPendings(
    ArrayRef<PendingTMAStoreGroup> pendingGroups) {
  std::optional<int64_t> period;
  for (const PendingTMAStoreGroup &group : pendingGroups) {
    if (!group.circularPeriod)
      return 0;
    period = period ? std::min(*period, *group.circularPeriod)
                    : group.circularPeriod;
  }
  if (!period)
    return 0;
  return static_cast<unsigned>(*period - 1);
}

static void appendUniqueRoot(SmallVectorImpl<Value> &roots, Value root) {
  if (!llvm::is_contained(roots, root))
    roots.push_back(root);
}

static std::optional<unsigned>
findLatestAliasingGroup(ArrayRef<PendingTMAStoreGroup> pendingGroups,
                        Value value) {
  Value root = getMemDescRoot(value);
  std::optional<unsigned> latest;
  for (auto indexed : llvm::enumerate(pendingGroups)) {
    if (llvm::is_contained(indexed.value().sourceRoots, root))
      latest = indexed.index();
  }
  return latest;
}

static std::optional<unsigned> mergeLatest(std::optional<unsigned> lhs,
                                           std::optional<unsigned> rhs) {
  if (!lhs)
    return rhs;
  if (!rhs)
    return lhs;
  return std::max(*lhs, *rhs);
}

static bool isTLEExplicitTMAStore(ttng::AsyncTMACopyLocalToGlobalOp op) {
  return op->hasAttr(kTleTMAStoreExplicitCommitAttr);
}

static bool isNonTLEStoreGroupBoundary(Operation *op) {
  if (auto tmaStore = dyn_cast<ttng::AsyncTMACopyLocalToGlobalOp>(op))
    return !isTLEExplicitTMAStore(tmaStore);
  return isa<ttng::AsyncTMAReduceOp, ttng::AsyncTMAScatterOp>(op);
}

static bool isPassThroughForTLEStoreRun(Operation *op) {
  return isa<ttng::FenceAsyncSharedOp>(op);
}

static bool isWriteOrFree(MemoryEffects::Effect *effect) {
  return isa<MemoryEffects::Write, MemoryEffects::Free>(effect);
}

static std::optional<unsigned>
findMemoryReuseHazard(Operation *op,
                      ArrayRef<PendingTMAStoreGroup> pendingGroups) {
  auto effectInterface = dyn_cast<MemoryEffectOpInterface>(op);
  if (!effectInterface)
    return std::nullopt;

  SmallVector<SideEffects::EffectInstance<MemoryEffects::Effect>, 4> effects;
  effectInterface.getEffects(effects);

  std::optional<unsigned> latestHazard;
  for (const auto &effect : effects) {
    if (!isWriteOrFree(effect.getEffect()))
      continue;
    Value value = effect.getValue();
    if (!value || !isa<ttg::MemDescType>(value.getType()))
      continue;
    latestHazard = mergeLatest(latestHazard,
                               findLatestAliasingGroup(pendingGroups, value));
  }
  return latestHazard;
}

static std::optional<unsigned>
findPipeReaderReleaseHazard(Operation *op,
                            ArrayRef<PendingTMAStoreGroup> pendingGroups) {
  auto release = dyn_cast<PipeReaderReleaseOp>(op);
  if (!release)
    return std::nullopt;

  std::optional<unsigned> latestHazard;
  for (Value field : release.getFields()) {
    latestHazard = mergeLatest(latestHazard,
                               findLatestAliasingGroup(pendingGroups, field));
  }
  return latestHazard;
}

static void insertWaitBefore(OpBuilder &builder, Operation *op,
                             unsigned pendings) {
  builder.setInsertionPoint(op);
  ttng::TMAStoreWaitOp::create(builder, op->getLoc(), pendings);
}

static bool
waitThroughGroupBefore(OpBuilder &builder, Operation *op,
                       SmallVectorImpl<PendingTMAStoreGroup> &pendingGroups,
                       unsigned groupIndex) {
  assert(groupIndex < pendingGroups.size());
  unsigned pendings = pendingGroups.size() - groupIndex - 1;
  insertWaitBefore(builder, op, pendings);
  pendingGroups.erase(pendingGroups.begin(),
                      pendingGroups.begin() + groupIndex + 1);
  return true;
}

static bool
waitAllBefore(OpBuilder &builder, Operation *op,
              SmallVectorImpl<PendingTMAStoreGroup> &pendingGroups,
              unsigned pendings = 0) {
  if (pendingGroups.empty())
    return false;
  insertWaitBefore(builder, op, pendings);
  pendingGroups.clear();
  return true;
}

static bool
commitCurrentGroupBefore(OpBuilder &builder, Operation *op,
                         SmallVectorImpl<Value> &currentRoots,
                         std::optional<int64_t> &currentPeriod,
                         SmallVectorImpl<PendingTMAStoreGroup> &pendingGroups) {
  if (currentRoots.empty())
    return false;

  builder.setInsertionPoint(op);
  TMAStoreCommitGroupOp::create(builder, op->getLoc());
  PendingTMAStoreGroup group;
  for (Value root : currentRoots)
    group.sourceRoots.push_back(root);
  group.circularPeriod = currentPeriod;
  pendingGroups.push_back(std::move(group));
  currentRoots.clear();
  currentPeriod = std::nullopt;
  return true;
}

static bool
commitCurrentGroupAtEnd(OpBuilder &builder, Block &block,
                        SmallVectorImpl<Value> &currentRoots,
                        std::optional<int64_t> &currentPeriod,
                        SmallVectorImpl<PendingTMAStoreGroup> &pendingGroups) {
  if (currentRoots.empty())
    return false;

  Location loc =
      block.empty() ? builder.getUnknownLoc() : block.back().getLoc();
  builder.setInsertionPointToEnd(&block);
  TMAStoreCommitGroupOp::create(builder, loc);
  PendingTMAStoreGroup group;
  for (Value root : currentRoots)
    group.sourceRoots.push_back(root);
  group.circularPeriod = currentPeriod;
  pendingGroups.push_back(std::move(group));
  currentRoots.clear();
  currentPeriod = std::nullopt;
  return true;
}

static bool waitAllAtEnd(OpBuilder &builder, Block &block,
                         SmallVectorImpl<PendingTMAStoreGroup> &pendingGroups,
                         unsigned pendings = 0) {
  if (pendingGroups.empty())
    return false;

  Location loc =
      block.empty() ? builder.getUnknownLoc() : block.back().getLoc();
  builder.setInsertionPointToEnd(&block);
  ttng::TMAStoreWaitOp::create(builder, loc, pendings);
  pendingGroups.clear();
  return true;
}

// `loopsToDrain` collects scf.for ops whose body was allowed to finish an
// iteration with TMA store groups still in flight (relaxed circular-buffer
// wait). Each such loop needs a pendings=0 wait right after it so no in-flight
// store escapes the loop boundary.
static bool scheduleBlock(Block &block,
                          SmallVectorImpl<Operation *> &loopsToDrain) {
  OpBuilder builder(block.getParentOp());
  SmallVector<Value, 2> currentRoots;
  std::optional<int64_t> currentPeriod;
  SmallVector<PendingTMAStoreGroup, 4> pendingGroups;
  bool changed = false;

  for (auto it = block.begin(), end = block.end(); it != end;) {
    Operation *op = &*it++;

    if (auto tmaStore = dyn_cast<ttng::AsyncTMACopyLocalToGlobalOp>(op)) {
      if (isTLEExplicitTMAStore(tmaStore)) {
        bool firstInRun = currentRoots.empty();
        appendUniqueRoot(currentRoots, getMemDescRoot(tmaStore.getSrc()));
        std::optional<int64_t> period =
            detectCircularBufferPeriod(tmaStore, tmaStore.getSrc());
        currentPeriod =
            firstInRun ? period : mergePeriod(currentPeriod, period);
        continue;
      }

      changed |= commitCurrentGroupBefore(builder, op, currentRoots,
                                          currentPeriod, pendingGroups);
      changed |= waitAllBefore(builder, op, pendingGroups);
      continue;
    }

    if (auto commit = dyn_cast<TMAStoreCommitGroupOp>(op)) {
      if (!currentRoots.empty()) {
        commit.erase();
        changed = true;
      }
      continue;
    }

    if (auto wait = dyn_cast<ttng::TMAStoreWaitOp>(op)) {
      if (!currentRoots.empty() || !pendingGroups.empty()) {
        wait.erase();
        changed = true;
      }
      continue;
    }

    if (!currentRoots.empty() && isPassThroughForTLEStoreRun(op))
      continue;

    if (isNonTLEStoreGroupBoundary(op)) {
      changed |= commitCurrentGroupBefore(builder, op, currentRoots,
                                          currentPeriod, pendingGroups);
      changed |= waitAllBefore(builder, op, pendingGroups);
      continue;
    }

    if (op->hasTrait<OpTrait::IsTerminator>()) {
      changed |= commitCurrentGroupBefore(builder, op, currentRoots,
                                          currentPeriod, pendingGroups);
      // Only relax the drain at an scf.for back edge: control returns to the
      // loop head where the circular buffer rotation resumes, so period - 1
      // older groups may stay in flight. The loop then gets a pendings=0
      // wait after it (see loopsToDrain) so nothing leaks past the loop.
      unsigned pendings = 0;
      if (isa<scf::YieldOp>(op) && isa<scf::ForOp>(block.getParentOp()))
        pendings = relaxedDrainPendings(pendingGroups);
      bool inserted = waitAllBefore(builder, op, pendingGroups, pendings);
      changed |= inserted;
      if (inserted && pendings > 0 &&
          !llvm::is_contained(loopsToDrain, block.getParentOp()))
        loopsToDrain.push_back(block.getParentOp());
      continue;
    }

    changed |= commitCurrentGroupBefore(builder, op, currentRoots,
                                        currentPeriod, pendingGroups);

    // At this point pipe reader releases may already be lowered to a plain
    // mbarrier arrive. Once field operands are gone, the cross-warp signal is
    // the conservative lifetime boundary for a pending TMA store source.
    if (isa<ttnvws::ConsumerReleaseOp, ttng::ArriveBarrierOp>(op)) {
      changed |= waitAllBefore(builder, op, pendingGroups);
      continue;
    }

    std::optional<unsigned> hazard =
        findPipeReaderReleaseHazard(op, pendingGroups);
    hazard = mergeLatest(hazard, findMemoryReuseHazard(op, pendingGroups));
    if (hazard)
      changed |= waitThroughGroupBefore(builder, op, pendingGroups, *hazard);
  }

  if (block.empty() || !block.back().hasTrait<OpTrait::IsTerminator>()) {
    changed |= commitCurrentGroupAtEnd(builder, block, currentRoots,
                                       currentPeriod, pendingGroups);
    changed |= waitAllAtEnd(builder, block, pendingGroups);
  }

  return changed;
}

class TritonTleScheduleTmaStoreSyncPass
    : public impl::TritonTleScheduleTmaStoreSyncBase<
          TritonTleScheduleTmaStoreSyncPass> {
public:
  using impl::TritonTleScheduleTmaStoreSyncBase<
      TritonTleScheduleTmaStoreSyncPass>::TritonTleScheduleTmaStoreSyncBase;

  void runOnOperation() override {
    SmallVector<Block *, 16> blocks;
    getOperation()->walk([&](Operation *op) {
      for (Region &region : op->getRegions()) {
        for (Block &block : region)
          blocks.push_back(&block);
      }
    });

    SmallVector<Operation *, 4> loopsToDrain;
    for (Block *block : blocks)
      scheduleBlock(*block, loopsToDrain);

    // Loops that finished iterations with in-flight store groups must drain
    // them before any op after the loop can observe or reuse the buffers.
    // Inserted after all blocks are scheduled so these waits are not touched
    // by scheduleBlock itself.
    for (Operation *loop : loopsToDrain) {
      OpBuilder builder(loop->getContext());
      builder.setInsertionPointAfter(loop);
      ttng::TMAStoreWaitOp::create(builder, loop->getLoc(), 0);
    }
  }
};

} // namespace

} // namespace mlir::triton::tle