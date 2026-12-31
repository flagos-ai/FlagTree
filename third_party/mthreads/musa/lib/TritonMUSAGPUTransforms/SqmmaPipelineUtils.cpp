#include "SqmmaPipelineUtils.h"

#include "Dialect/MUSA/IR/Dialect.h"
#include "MUSATLE/Transforms/TransformAttrs.h"
#include "TritonMUSACommon/MMAOperandUtils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#ifdef __FLAGTREE_PIPELINE_ENHANCE__
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/TritonGPU/Transforms/Schedule.h"
#endif // __FLAGTREE_PIPELINE_ENHANCE__
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace mlir::triton::musa::pipeline {
namespace {

using ProperlyAsyncDots = llvm::MapVector<Operation *, int /*iterArgIdx*/>;

bool isInCurrentPipelineLoop(Operation *op, scf::ForOp loop) {
  return op->getParentOfType<scf::ForOp>() == loop;
}

Value getTransparentSqmmaOperandSource(Operation *op) {
  if (auto cvt = dyn_cast<ttg::ConvertLayoutOp>(op))
    return cvt.getSrc();
  if (auto localLoad = dyn_cast<ttg::LocalLoadOp>(op))
    return localLoad.getSrc();
  if (auto index = dyn_cast<ttg::MemDescIndexOp>(op))
    return index.getSrc();
  if (auto subslice = dyn_cast<ttg::MemDescSubsliceOp>(op))
    return subslice.getSrc();
  if (auto trans = dyn_cast<ttg::MemDescTransOp>(op))
    return trans.getSrc();
  if (auto reshape = dyn_cast<ttg::MemDescReshapeOp>(op))
    return reshape.getSrc();
  if (auto reinterpret = dyn_cast<ttg::MemDescReinterpretOp>(op))
    return reinterpret.getSrc();
  if (isNoop(op) && op->getNumOperands() == 1 && op->getNumResults() == 1)
    return op->getOperand(0);
  return Value();
}

struct ResolvedSqmmaValue {
  Value root;
  bool loopCarryCycle = false;
};

ResolvedSqmmaValue resolveSqmmaValueRoot(Value value, scf::ForOp loop) {
  llvm::SmallPtrSet<void *, 16> visited;
  while (value) {
    if (loop.isDefinedOutsideOfLoop(value))
      return {value, false};

    if (!visited.insert(value.getAsOpaquePointer()).second)
      return {value, true};

    if (Operation *defOp = value.getDefiningOp()) {
      if (Value source = getTransparentSqmmaOperandSource(defOp)) {
        value = source;
        continue;
      }
      return {value, false};
    }

    auto blockArg = dyn_cast<BlockArgument>(value);
    if (!blockArg || blockArg.getOwner() != loop.getBody())
      return {value, false};

    OpOperand *yielded = loop.getTiedLoopYieldedValue(blockArg);
    if (!yielded)
      return {value, false};
    value = yielded->get();
  }
  return {};
}

bool sqmmaOperandCanBeProperlyAsync(Value operand, scf::ForOp loop) {
  ResolvedSqmmaValue resolved = resolveSqmmaValueRoot(operand, loop);
  return resolved.loopCarryCycle ||
         (resolved.root && loop.isDefinedOutsideOfLoop(resolved.root));
}

Value getWaitThreadableMemDesc(Value operand, scf::ForOp loop) {
  ResolvedSqmmaValue resolved = resolveSqmmaValueRoot(operand, loop);
  if (!resolved.root || !isa<ttg::MemDescType>(resolved.root.getType()))
    return Value();
  return resolved.root;
}

bool hasLoopLocalSharedReuse(Value operand, scf::ForOp loop) {
  ResolvedSqmmaValue resolved = resolveSqmmaValueRoot(operand, loop);
  return resolved.root && isa<ttg::MemDescType>(resolved.root.getType()) &&
         !resolved.loopCarryCycle &&
         !loop.isDefinedOutsideOfLoop(resolved.root);
}

void collectDependentSqmmaDots(Value value, scf::ForOp loop,
                               llvm::SetVector<triton::musa::SquadDotOp> &dots,
                               llvm::SmallPtrSetImpl<void *> &visited);

void collectIfResultSqmmaDots(scf::IfOp ifOp, unsigned resultIdx,
                              scf::ForOp loop,
                              llvm::SetVector<triton::musa::SquadDotOp> &dots,
                              llvm::SmallPtrSetImpl<void *> &visited) {
  auto collectFromRegion = [&](Region &region) {
    auto yieldOp = dyn_cast<scf::YieldOp>(region.front().getTerminator());
    if (!yieldOp || resultIdx >= yieldOp.getNumOperands())
      return;
    collectDependentSqmmaDots(yieldOp.getOperand(resultIdx), loop, dots,
                              visited);
  };
  collectFromRegion(ifOp.getThenRegion());
  if (ifOp.elseBlock())
    collectFromRegion(ifOp.getElseRegion());
}

void collectDependentSqmmaDots(Value value, scf::ForOp loop,
                               llvm::SetVector<triton::musa::SquadDotOp> &dots,
                               llvm::SmallPtrSetImpl<void *> &visited) {
  if (!value || !visited.insert(value.getAsOpaquePointer()).second)
    return;

  if (loop.isDefinedOutsideOfLoop(value))
    return;

  if (auto blockArg = dyn_cast<BlockArgument>(value)) {
    if (blockArg.getOwner() == loop.getBody()) {
      if (OpOperand *yielded = loop.getTiedLoopYieldedValue(blockArg))
        collectDependentSqmmaDots(yielded->get(), loop, dots, visited);
    }
    return;
  }

  auto result = dyn_cast<OpResult>(value);
  if (!result)
    return;

  Operation *defOp = result.getOwner();
  if (auto sqmma = dyn_cast<triton::musa::SquadDotOp>(defOp)) {
    if (!isInCurrentPipelineLoop(sqmma, loop))
      return;
    dots.insert(sqmma);
    collectDependentSqmmaDots(sqmma.getC(), loop, dots, visited);
    return;
  }

  if (auto wait = dyn_cast<triton::musa::SquadDotWaitOp>(defOp)) {
    unsigned idx = result.getResultNumber();
    if (idx < wait.getInputs().size())
      collectDependentSqmmaDots(wait.getInputs()[idx], loop, dots, visited);
    return;
  }

  if (auto ifOp = dyn_cast<scf::IfOp>(defOp)) {
    collectIfResultSqmmaDots(ifOp, result.getResultNumber(), loop, dots,
                             visited);
    return;
  }

  if (auto forResult = dyn_cast<scf::ForOp>(defOp)) {
    if (forResult == loop &&
        result.getResultNumber() < loop.getNumRegionIterArgs()) {
      collectDependentSqmmaDots(loop.getRegionIterArg(result.getResultNumber()),
                                loop, dots, visited);
    }
    return;
  }

  if (Value source = getTransparentSqmmaOperandSource(defOp)) {
    collectDependentSqmmaDots(source, loop, dots, visited);
    return;
  }
}

void collectSqmmaMemDescDependencies(ArrayRef<Value> values,
                                     Operation *waitAnchor, scf::ForOp loop,
                                     llvm::SetVector<Value> &memDescs) {
  llvm::SetVector<triton::musa::SquadDotOp> dots;
  llvm::SmallPtrSet<void *, 32> visited;
  for (Value value : values)
    collectDependentSqmmaDots(value, loop, dots, visited);

  Operation *domRoot = waitAnchor->getParentOfType<tt::FuncOp>();
  if (!domRoot)
    domRoot = waitAnchor->getParentOfType<ModuleOp>();
  DominanceInfo domInfo(domRoot ? domRoot : waitAnchor->getParentOp());

  for (triton::musa::SquadDotOp sqmma : dots) {
    for (Value operand : {sqmma.getA(), sqmma.getB()}) {
      Value memDesc = getWaitThreadableMemDesc(operand, loop);
      if (!memDesc || !domInfo.properlyDominates(memDesc, waitAnchor))
        continue;
      memDescs.insert(memDesc);
    }
  }
}

triton::musa::SquadDotWaitOp
threadValuesThroughWait(triton::musa::SquadDotWaitOp wait,
                        ArrayRef<Value> values, scf::ForOp loop) {
  IRRewriter rewriter(wait.getContext());
  rewriter.setInsertionPoint(wait);

  const unsigned origNumOperands = wait.getNumOperands();
  llvm::SetVector<Value> operands(wait.getInputs().begin(),
                                  wait.getInputs().end());
  operands.insert(values.begin(), values.end());

  llvm::SetVector<Value> memDescs;
  SmallVector<Value> dependencyRoots(operands.begin(), operands.end());
  collectSqmmaMemDescDependencies(dependencyRoots, wait, loop, memDescs);
  operands.insert(memDescs.begin(), memDescs.end());

  if (operands.size() == origNumOperands)
    return wait;

  SmallVector<Value> newOperands(operands.begin(), operands.end());
  auto newWait = triton::musa::SquadDotWaitOp::create(rewriter, wait.getLoc(),
                                                      newOperands);
  newWait->setAttrs(wait->getAttrs());

  auto dominatedByNewWait = [&](OpOperand &operand) {
    auto *topLevel =
        newWait->getBlock()->findAncestorOpInBlock(*operand.getOwner());
    return topLevel && newWait->isBeforeInBlock(topLevel);
  };

  for (unsigned idx = 0; idx < origNumOperands; ++idx) {
    Value oldResult = wait.getResult(idx);
    if (!isa<ttg::MemDescType>(oldResult.getType()))
      oldResult.replaceAllUsesWith(newWait.getResult(idx));
  }
  for (unsigned idx = origNumOperands; idx < newOperands.size(); ++idx) {
    Value operand = newWait.getOperand(idx);
    if (!isa<ttg::MemDescType>(operand.getType()))
      operand.replaceUsesWithIf(newWait.getResult(idx), dominatedByNewWait);
  }

  rewriter.eraseOp(wait);
  return newWait;
}

bool isTransitivelySqmmaCUse(OpOperand &use) {
  Operation *user = use.getOwner();
  if (isa<triton::musa::SquadDotOp>(user))
    return use.getOperandNumber() == 2;
  if (isNoop(user) && user->getNumResults() == 1)
    return llvm::all_of(user->getResult(0).getUses(), isTransitivelySqmmaCUse);
  return false;
}

std::optional<int> dotCanBeProperlyAsync(triton::musa::SquadDotOp sqmma,
                                         scf::ForOp loop) {
  if (!sqmmaOperandCanBeProperlyAsync(sqmma.getA(), loop) ||
      !sqmmaOperandCanBeProperlyAsync(sqmma.getB(), loop)) {
    return std::nullopt;
  }

  SmallVector<std::pair<int, Value>> yieldedIterArgs;
  auto recordYieldedIterArg = [&](int operandIdx) -> bool {
    if (operandIdx >= loop.getNumRegionIterArgs())
      return false;
    if (llvm::none_of(yieldedIterArgs, [&](const auto &entry) {
          return entry.first == operandIdx;
        })) {
      yieldedIterArgs.push_back(
          {operandIdx, loop.getRegionIterArg(operandIdx)});
    }
    return true;
  };

  SmallVector<std::pair<Operation *, int>> queue;
  for (OpOperand &use : sqmma->getUses())
    queue.push_back({use.getOwner(), static_cast<int>(use.getOperandNumber())});

  while (!queue.empty()) {
    auto [user, operandIdx] = queue.pop_back_val();
    if (user->getParentOp() == loop) {
      if (isNoop(user) && user->getNumResults() == 1) {
        for (OpOperand &use : user->getResult(0).getUses())
          queue.push_back(
              {use.getOwner(), static_cast<int>(use.getOperandNumber())});
        continue;
      }
      if (isa<scf::YieldOp>(user)) {
        if (!recordYieldedIterArg(operandIdx))
          return std::nullopt;
        continue;
      }
      return std::nullopt;
    }

    auto ifOp = dyn_cast<scf::IfOp>(user->getParentOp());
    if (!ifOp)
      return std::nullopt;

    if (isa<scf::YieldOp>(user)) {
      for (OpOperand &use : ifOp.getResult(operandIdx).getUses())
        queue.push_back(
            {use.getOwner(), static_cast<int>(use.getOperandNumber())});
    }
  }

  if (yieldedIterArgs.empty())
    return std::nullopt;
  if (yieldedIterArgs.size() != 1)
    return std::nullopt;

  auto selected = yieldedIterArgs.front();

  if (selected.second == sqmma.getC() &&
      llvm::all_of(selected.second.getUses(), isTransitivelySqmmaCUse)) {
    return selected.first;
  }

  if (llvm::all_of(selected.second.getUses(), isTransitivelySqmmaCUse))
    return selected.first;

  auto waitOps = loop.getBody()->getOps<triton::musa::SquadDotWaitOp>();
  auto firstWait =
      llvm::find_if(waitOps, [](triton::musa::SquadDotWaitOp) { return true; });
  auto iterArgUsersAreAfterFirstWait = [&](Value candidate) {
    return llvm::all_of(candidate.getUsers(), [&](Operation *user) {
      assert(loop->isAncestor(user));
      while (user->getParentOp() != loop)
        user = user->getParentOp();
      return (*firstWait)->isBeforeInBlock(user);
    });
  };
  if (firstWait != waitOps.end()) {
    if (iterArgUsersAreAfterFirstWait(selected.second)) {
      threadValuesThroughWait(*firstWait, {selected.second}, loop);
      return selected.first;
    }
  }

  return std::nullopt;
}

triton::musa::SquadDotWaitOp getOrCreateWaitBefore(Operation *op) {
  if (auto wait =
          dyn_cast_or_null<triton::musa::SquadDotWaitOp>(op->getPrevNode()))
    return wait;

  OpBuilder builder(op);
  return triton::musa::SquadDotWaitOp::create(builder, op->getLoc(),
                                              ArrayRef<Value>{});
}

triton::musa::SquadDotWaitOp getOrCreateWaitAfter(Operation *op) {
  if (auto wait =
          dyn_cast_or_null<triton::musa::SquadDotWaitOp>(op->getNextNode()))
    return wait;

  OpBuilder builder(op);
  builder.setInsertionPointAfter(op);
  return triton::musa::SquadDotWaitOp::create(builder, op->getLoc(),
                                              ArrayRef<Value>{});
}

void insertAsyncSqmmaWaitsInLoop(scf::ForOp loop,
                                 const ProperlyAsyncDots &properlyAsyncDots) {
  if (properlyAsyncDots.empty())
    return;

  for (auto [asyncDotOp, iterArgIdx] : properlyAsyncDots) {
    (void)iterArgIdx;
    auto asyncDot = cast<triton::musa::SquadDotOp>(asyncDotOp);
    DenseMap<Block *, SmallVector<OpOperand *>> blockToUses;
    for (OpOperand &use : asyncDot->getUses()) {
      if (isa<scf::YieldOp>(use.getOwner()))
        continue;
      blockToUses[use.getOwner()->getBlock()].push_back(&use);
    }

    for (auto &entry : blockToUses) {
      auto &uses = entry.second;
      std::sort(uses.begin(), uses.end(), [](OpOperand *lhs, OpOperand *rhs) {
        return lhs->getOwner()->isBeforeInBlock(rhs->getOwner());
      });

      auto firstUse =
          std::find_if_not(uses.begin(), uses.end(), [](OpOperand *use) {
            return isa<triton::musa::SquadDotOp>(use->getOwner()) &&
                   use->getOperandNumber() == 2;
          });
      if (firstUse == uses.end())
        continue;

      Operation *firstConsumer = (*firstUse)->getOwner();
      SmallVector<Value> waitOperands;
      for (auto useIt = firstUse; useIt != uses.end(); ++useIt)
        waitOperands.push_back((*useIt)->get());

      auto wait = getOrCreateWaitBefore(firstConsumer);
      threadValuesThroughWait(wait, waitOperands, loop);
    }
  }
}

void insertFinalWaitAfterLoop(scf::ForOp loop,
                              const ProperlyAsyncDots &properlyAsyncDots) {
  if (properlyAsyncDots.empty())
    return;

  OpBuilder builder(loop);
  builder.setInsertionPointAfter(loop);
  auto wait = triton::musa::SquadDotWaitOp::create(builder, loop.getLoc(),
                                                   ArrayRef<Value>{});

  SmallVector<Value> waitOperands;
  waitOperands.reserve(properlyAsyncDots.size());
  for (auto [asyncDotOp, iterArgIdx] : properlyAsyncDots)
    waitOperands.push_back(loop.getResult(iterArgIdx));
  threadValuesThroughWait(wait, waitOperands, loop);
}

SmallVector<triton::musa::SquadDotOp>
collectPipelineSqmmaDots(scf::ForOp loop) {
  SmallVector<triton::musa::SquadDotOp> dots;
  loop.getBody()->walk<mlir::WalkOrder::PreOrder>([&](Operation *op) {
    if (auto sqmma = dyn_cast<triton::musa::SquadDotOp>(op)) {
      dots.push_back(sqmma);
      return WalkResult::advance();
    }
    if (isa<scf::ForOp>(op))
      return WalkResult::skip();
    return WalkResult::advance();
  });
  return dots;
}

#ifdef __FLAGTREE_PIPELINE_ENHANCE__
struct SmemRef {
  Value root;
  Value indexedSrc;
  Value index;
  bool unknown = true;
  int ringInsertSlack = -1;
  int ringExtractSlack = -1;
};

bool isGlobalPointerLoad(tt::LoadOp load) {
  Type ty = load.getPtr().getType();
  if (auto tensorTy = dyn_cast<RankedTensorType>(ty))
    ty = tensorTy.getElementType();
  auto ptrTy = dyn_cast<tt::PointerType>(ty);
  return ptrTy && ptrTy.getAddressSpace() == 1;
}

SmemRef getSmemRef(Value v) {
  SmemRef ref;
  bool indexed = false;
  while (Operation *def = v.getDefiningOp()) {
    if (auto index = dyn_cast<ttg::MemDescIndexOp>(def)) {
      if (indexed)
        return ref;
      indexed = true;
      ref.indexedSrc = index.getSrc();
      ref.index = index.getIndex();
      if (auto attr =
              index->getAttrOfType<IntegerAttr>(tt::kFlagTreeRingInsertAttr))
        ref.ringInsertSlack = attr.getInt();
      if (auto attr =
              index->getAttrOfType<IntegerAttr>(tt::kFlagTreeRingExtractAttr))
        ref.ringExtractSlack = attr.getInt();
      v = index.getSrc();
      continue;
    }
    if (def->hasTrait<OpTrait::MemDescViewTrait>() ||
        isa<ttg::ConvertLayoutOp>(def)) {
      v = def->getOperand(0);
      continue;
    }
    if (isa<ttg::LocalAllocOp>(def)) {
      ref.root = v;
      ref.unknown = false;
    }
    return ref;
  }
  return ref;
}

SmallVector<SmemRef, 2> getSqmmaDotReads(triton::musa::SquadDotOp dot) {
  SmallVector<SmemRef, 2> reads;
  for (Value operand : {dot.getA(), dot.getB()}) {
    if (isa<ttg::MemDescType>(operand.getType())) {
      reads.push_back(getSmemRef(operand));
    } else {
      Value v = operand;
      while (auto cvt = v.getDefiningOp<ttg::ConvertLayoutOp>())
        v = cvt.getSrc();
      if (auto load = v.getDefiningOp<ttg::LocalLoadOp>())
        reads.push_back(getSmemRef(load.getSrc()));
    }
  }
  return reads;
}

bool mayAliasSameIteration(const SmemRef &dst, const SmemRef &read) {
  if (dst.unknown || read.unknown)
    return true;
  if (dst.root != read.root)
    return false;
  if (dst.index && read.index) {
    if (dst.indexedSrc != read.indexedSrc)
      return true;
    if (dst.index == read.index)
      return true;
    // With at least one extra ring slot beyond the stage distance, the slot
    // written in an iteration is disjoint from the slot read in that iteration.
    if (dst.ringInsertSlack >= 1 && read.ringExtractSlack >= 1)
      return false;
    auto lhs = dst.index.getDefiningOp<arith::ConstantIntOp>();
    auto rhs = read.index.getDefiningOp<arith::ConstantIntOp>();
    if (lhs && rhs)
      return lhs.value() == rhs.value();
  }
  return true;
}

bool aliasesAny(const SmemRef &ref, ArrayRef<SmemRef> others) {
  return llvm::any_of(others, [&](const SmemRef &other) {
    return mayAliasSameIteration(ref, other);
  });
}

Value getCopyDestination(Operation *op) {
  if (auto copy = dyn_cast<ttg::AsyncCopyGlobalToLocalOp>(op))
    return copy.getResult();
  if (auto copy = dyn_cast<triton::musa::AsyncTMECopyGlobalToLocalOp>(op))
    return copy.getResult();
  return Value();
}

bool isHoistBarrierOp(Operation *op) {
  if (op->getNumRegions() != 0)
    return true;
  return isa<triton::musa::SquadDotOp, triton::musa::SquadDotWaitOp,
             triton::musa::WmmaDotOp, triton::musa::WaitBarrierOp,
             triton::musa::InitArrivalOp, triton::musa::TMEStoreCommitOp,
             triton::musa::TMEStoreReadWaitOp,
             triton::musa::AsyncTMECopyLocalToGlobalOp, ttg::AsyncWaitOp,
             ttg::BarrierOp, ttg::LocalStoreOp, ttg::LocalAllocOp,
             ttg::LocalDeallocOp>(op);
}

#ifdef __TLE__
bool loopHasExplicitOrStaticWsSqmma(scf::ForOp loop) {
  for (Operation *parent = loop; parent; parent = parent->getParentOp()) {
    if (parent->hasAttr(triton::musa_tle::kMUSATLEStaticWarpSpecializeAttr))
      return true;
  }
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (op.hasAttr(triton::musa_tle::kMUSATLEExplicitSqmmaAttr))
      return true;
  }
  return false;
}
#endif // __TLE__

void pipelineSqmmaImpl(ModuleOp moduleOp, unsigned numStages,
                       bool allowSqmmaCarry, bool *carryApplied) {
  if (carryApplied)
    *carryApplied = false;
  SmallVector<scf::ForOp> loops;
  moduleOp.walk([&](scf::ForOp forOp) { loops.push_back(forOp); });

  for (scf::ForOp loop : loops) {
#ifdef __TLE__
    if (tt::getNumStagesOrDefault(loop, numStages) <= 1)
      continue;
#else
    if (tt::getNumStagesOrDefault(loop, numStages) < 1)
      continue;
#endif // __TLE__

    SmallVector<triton::musa::SquadDotOp> sqmmaDots =
        collectPipelineSqmmaDots(loop);
#ifdef __TLE__
    llvm::erase_if(sqmmaDots, [](triton::musa::SquadDotOp dot) {
      return dot->hasAttr(triton::musa_tle::kMUSATLEExplicitSqmmaAttr);
    });
#endif // __TLE__
    if (sqmmaDots.empty())
      continue;

    ProperlyAsyncDots properlyAsyncDots;
    for (triton::musa::SquadDotOp sqmma : sqmmaDots) {
      sqmma->setAttr("isAsync", BoolAttr::get(moduleOp.getContext(), true));
      if (allowSqmmaCarry) {
        if (auto iterArgIdx = dotCanBeProperlyAsync(sqmma, loop)) {
          properlyAsyncDots[sqmma] = *iterArgIdx;
          continue;
        }
      }

      auto wait = getOrCreateWaitAfter(sqmma);
      (void)threadValuesThroughWait(wait, {sqmma.getResult()}, loop);
    }

    if (!properlyAsyncDots.empty() && carryApplied)
      *carryApplied = true;
    insertAsyncSqmmaWaitsInLoop(loop, properlyAsyncDots);
    insertFinalWaitAfterLoop(loop, properlyAsyncDots);
  }
}

void hoistAsyncCopiesBeforeSqmmaWaitInLoop(scf::ForOp loop) {
#ifdef __TLE__
  if (loopHasExplicitOrStaticWsSqmma(loop))
    return;
#endif // __TLE__
  Block *body = loop.getBody();
  if (body->getOps<triton::musa::SquadDotOp>().empty())
    return;

  // Conservatively skip hoisting if any SquadDotOp or SquadDotWaitOp lives
  // inside a nested region (e.g. scf.if), since top-level in-flight scans
  // cannot establish whether a conditional async SQMMA is still reading SMEM.
  bool hasNestedSqmma = false;
  loop.walk([&](Operation *nested) {
    if (nested->getBlock() != body &&
        isa<triton::musa::SquadDotOp, triton::musa::SquadDotWaitOp>(nested)) {
      hasNestedSqmma = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (hasNestedSqmma)
    return;

  // Determine whether any SquadDotOp stays in flight across the back-edge.
  SmallVector<triton::musa::SquadDotOp, 4> inFlight;
  for (Operation &op : body->without_terminator()) {
    if (auto dot = dyn_cast<triton::musa::SquadDotOp>(op))
      inFlight.push_back(dot);
    else if (isa<triton::musa::SquadDotWaitOp>(op))
      inFlight.clear();
  }
  bool carriesDots = !inFlight.empty();

  SmallVector<triton::musa::SquadDotWaitOp, 4> waits;
  for (auto wait : body->getOps<triton::musa::SquadDotWaitOp>())
    waits.push_back(wait);

  for (triton::musa::SquadDotWaitOp wait : waits) {
    inFlight.clear();
    bool unknownInFlight = carriesDots;
    for (Operation &op : *body) {
      if (&op == wait.getOperation())
        break;
      if (auto dot = dyn_cast<triton::musa::SquadDotOp>(op)) {
        inFlight.push_back(dot);
      } else if (isa<triton::musa::SquadDotWaitOp>(op)) {
        inFlight.clear();
        unknownInFlight = false;
      }
    }

    SmallVector<SmemRef, 4> inFlightReads;
    for (triton::musa::SquadDotOp dot : inFlight)
      llvm::append_range(inFlightReads, getSqmmaDotReads(dot));

    llvm::SmallDenseSet<Operation *, 32> movedSet;
    SmallVector<Operation *, 32> moved;
    SmallVector<SmemRef, 4> movedCopyDsts;
    SmallVector<SmemRef, 4> stayedCopyDsts;
    SmallVector<SmemRef, 4> stayedSmemReads;

    auto operandsReadyWith =
        [&](Operation *op, const llvm::SmallDenseSet<Operation *, 32> &ready) {
          for (Value operand : op->getOperands()) {
            Operation *def = operand.getDefiningOp();
            if (!def)
              continue;
            Operation *inBody = body->findAncestorOpInBlock(*def);
            if (!inBody)
              continue;
            if (inBody == wait.getOperation())
              return false;
            if (inBody->isBeforeInBlock(wait))
              continue;
            if (!ready.count(inBody))
              return false;
          }
          return true;
        };

    for (Operation *op = wait->getNextNode();
         op && !op->hasTrait<OpTrait::IsTerminator>(); op = op->getNextNode()) {
      if (isHoistBarrierOp(op))
        break;

      // MUSA TME transaction groups (barrier_add_trans -> async_tme_copy* ->
      // arrive_barrier_noret) must be hoisted atomically or left intact.
      if (auto addTrans = dyn_cast<triton::musa::BarrierAddTransOp>(op)) {
        Value barId = addTrans.getBarId();
        llvm::SmallDenseSet<Operation *, 32> trialReady = movedSet;
        SmallVector<Operation *, 16> trialOps;
        SmallVector<SmemRef, 4> trialCopyDsts;
        SmallVector<SmemRef, 4> trialLocalMovedDsts = movedCopyDsts;
        SmallVector<SmemRef, 4> trialStayedReads = stayedSmemReads;
        SmallVector<SmemRef, 4> trialStayedDsts = stayedCopyDsts;
        Operation *groupEnd = nullptr;
        bool groupValid =
            !unknownInFlight && operandsReadyWith(addTrans, trialReady);
        if (groupValid) {
          trialOps.push_back(addTrans);
          trialReady.insert(addTrans);
        }
        for (Operation *cur = addTrans->getNextNode();
             cur && !cur->hasTrait<OpTrait::IsTerminator>();
             cur = cur->getNextNode()) {
          if (isHoistBarrierOp(cur)) {
            groupValid = false;
            break;
          }
          if (auto arrive = dyn_cast<triton::musa::ArriveBarrierNoRetOp>(cur)) {
            if (arrive.getBarId() != barId) {
              groupValid = false;
              break;
            }
            groupEnd = cur;
            if (groupValid && operandsReadyWith(arrive, trialReady)) {
              trialOps.push_back(arrive);
              trialReady.insert(arrive);
            } else {
              groupValid = false;
            }
            break;
          }
          if (auto tmeCopy =
                  dyn_cast<triton::musa::AsyncTMECopyGlobalToLocalOp>(cur)) {
            SmemRef ref = getSmemRef(tmeCopy.getResult());
            trialCopyDsts.push_back(ref);
            if (groupValid && tmeCopy.getBarId() == barId &&
                operandsReadyWith(tmeCopy, trialReady) &&
                !aliasesAny(ref, inFlightReads) &&
                !aliasesAny(ref, trialStayedReads) &&
                !aliasesAny(ref, trialStayedDsts)) {
              trialOps.push_back(tmeCopy);
              trialReady.insert(tmeCopy);
              trialLocalMovedDsts.push_back(ref);
            } else {
              groupValid = false;
            }
          } else if (auto localLoad = dyn_cast<ttg::LocalLoadOp>(cur)) {
            SmemRef ref = getSmemRef(localLoad.getSrc());
            if (groupValid && operandsReadyWith(localLoad, trialReady) &&
                !aliasesAny(ref, trialStayedDsts) &&
                !aliasesAny(ref, trialLocalMovedDsts)) {
              trialOps.push_back(localLoad);
              trialReady.insert(localLoad);
            } else {
              trialStayedReads.push_back(ref);
            }
          } else if (isMemoryEffectFree(cur)) {
            if (groupValid && operandsReadyWith(cur, trialReady)) {
              trialOps.push_back(cur);
              trialReady.insert(cur);
            }
          } else if (auto loadOp = dyn_cast<tt::LoadOp>(cur)) {
            if (!isGlobalPointerLoad(loadOp)) {
              // Non-global tt.load (e.g. MUSA addrspace-3 local_ptr load)
              // reads shared memory; never hoist copies past it.
              groupValid = false;
              break;
            }
            if (groupValid && !loadOp.getIsVolatile() &&
                operandsReadyWith(loadOp, trialReady)) {
              trialOps.push_back(loadOp);
              trialReady.insert(loadOp);
            }
          } else {
            groupValid = false;
            break;
          }
        }
        if (groupValid && groupEnd && !trialCopyDsts.empty()) {
          for (Operation *mOp : trialOps) {
            moved.push_back(mOp);
            movedSet.insert(mOp);
          }
          llvm::append_range(movedCopyDsts, trialCopyDsts);
          stayedSmemReads = std::move(trialStayedReads);
          op = groupEnd;
          continue;
        }
        llvm::append_range(stayedCopyDsts, trialCopyDsts);
        break;
      }

      if (isa<triton::musa::AsyncTMECopyGlobalToLocalOp,
              triton::musa::ArriveBarrierNoRetOp>(op))
        break;

      bool movable = false;
      if (auto copy = dyn_cast<ttg::AsyncCopyGlobalToLocalOp>(op)) {
        SmemRef ref = getSmemRef(copy.getResult());
        movable = !unknownInFlight && operandsReadyWith(op, movedSet) &&
                  !aliasesAny(ref, inFlightReads) &&
                  !aliasesAny(ref, stayedSmemReads) &&
                  !aliasesAny(ref, stayedCopyDsts);
        if (movable)
          movedCopyDsts.push_back(ref);
        else
          stayedCopyDsts.push_back(ref);
      } else if (auto load = dyn_cast<ttg::LocalLoadOp>(op)) {
        SmemRef ref = getSmemRef(load.getSrc());
        movable = operandsReadyWith(op, movedSet) &&
                  !aliasesAny(ref, stayedCopyDsts) &&
                  !aliasesAny(ref, movedCopyDsts);
        if (!movable)
          stayedSmemReads.push_back(ref);
      } else if (auto loadOp = dyn_cast<tt::LoadOp>(op)) {
        if (!isGlobalPointerLoad(loadOp)) {
          // Non-global tt.load (e.g. MUSA addrspace-3 local_ptr load) may
          // alias shared-memory copy destinations; record an unknown SMEM read.
          stayedSmemReads.push_back(SmemRef());
          movable = false;
        } else {
          movable = !loadOp.getIsVolatile() && operandsReadyWith(op, movedSet);
        }
      } else if (isMemoryEffectFree(op) || isa<ttg::AsyncCommitGroupOp>(op)) {
        movable = operandsReadyWith(op, movedSet);
      } else {
        break;
      }

      if (movable) {
        moved.push_back(op);
        movedSet.insert(op);
      }
    }

    if (llvm::none_of(moved, [](Operation *op) {
          return getCopyDestination(op) != nullptr;
        }))
      continue;
    for (Operation *op : moved)
      op->moveBefore(wait);
  }
}
#endif // __FLAGTREE_PIPELINE_ENHANCE__

} // namespace

#ifdef __FLAGTREE_PIPELINE_ENHANCE__
void pipelineSqmma(ModuleOp moduleOp, unsigned numStages, bool allowSqmmaCarry,
                   bool *carryApplied) {
  pipelineSqmmaImpl(moduleOp, numStages, allowSqmmaCarry, carryApplied);
}

void pipelineSqmma(ModuleOp moduleOp, unsigned numStages) {
  pipelineSqmmaImpl(moduleOp, numStages, /*allowSqmmaCarry=*/true,
                    /*carryApplied=*/nullptr);
}

void hoistAsyncCopiesBeforeSqmmaWait(ModuleOp moduleOp) {
  SmallVector<scf::ForOp> loops;
  moduleOp.walk([&](scf::ForOp forOp) { loops.push_back(forOp); });
  for (scf::ForOp loop : loops)
    hoistAsyncCopiesBeforeSqmmaWaitInLoop(loop);
}
#else
void pipelineSqmma(ModuleOp moduleOp, unsigned numStages) {
#ifdef __TLE__
  SmallVector<scf::ForOp> loops;
  moduleOp.walk([&](scf::ForOp forOp) { loops.push_back(forOp); });

  for (scf::ForOp loop : loops) {
    if (tt::getNumStagesOrDefault(loop, numStages) <= 1)
      continue;

    SmallVector<triton::musa::SquadDotOp> sqmmaDots =
        collectPipelineSqmmaDots(loop);
    llvm::erase_if(sqmmaDots, [](triton::musa::SquadDotOp dot) {
      return dot->hasAttr(triton::musa_tle::kMUSATLEExplicitSqmmaAttr);
    });
    if (sqmmaDots.empty())
      continue;

    ProperlyAsyncDots properlyAsyncDots;
    for (triton::musa::SquadDotOp sqmma : sqmmaDots) {
      sqmma->setAttr("isAsync", BoolAttr::get(moduleOp.getContext(), true));
      if (auto iterArgIdx = dotCanBeProperlyAsync(sqmma, loop)) {
        properlyAsyncDots[sqmma] = *iterArgIdx;
        continue;
      }

      auto wait = getOrCreateWaitAfter(sqmma);
      (void)threadValuesThroughWait(wait, {sqmma.getResult()}, loop);
    }

    insertAsyncSqmmaWaitsInLoop(loop, properlyAsyncDots);
    insertFinalWaitAfterLoop(loop, properlyAsyncDots);
  }
#else
  SmallVector<scf::ForOp> loops;
  moduleOp.walk([&](scf::ForOp forOp) { loops.push_back(forOp); });

  for (scf::ForOp loop : loops) {
    if (tt::getNumStagesOrDefault(loop, numStages) < 1)
      continue;

    SmallVector<triton::musa::SquadDotOp> sqmmaDots =
        collectPipelineSqmmaDots(loop);
    if (sqmmaDots.empty())
      continue;

    ProperlyAsyncDots properlyAsyncDots;
    for (triton::musa::SquadDotOp sqmma : sqmmaDots) {
      sqmma->setAttr("isAsync", BoolAttr::get(moduleOp.getContext(), true));
      if (auto iterArgIdx = dotCanBeProperlyAsync(sqmma, loop)) {
        properlyAsyncDots[sqmma] = *iterArgIdx;
        continue;
      }

      auto wait = getOrCreateWaitAfter(sqmma);
      (void)threadValuesThroughWait(wait, {sqmma.getResult()}, loop);
    }

    insertAsyncSqmmaWaitsInLoop(loop, properlyAsyncDots);
    insertFinalWaitAfterLoop(loop, properlyAsyncDots);
  }
#endif // __TLE__
}
#endif // __FLAGTREE_PIPELINE_ENHANCE__

} // namespace mlir::triton::musa::pipeline
