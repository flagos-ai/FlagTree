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

// flagtree pipeline enhance: merge layout duplicates of scheduled register
// loads between tritonhcugpu-schedule-loops and tritonhcugpu-pipeline.

#include "Dialect/TritonHCUGPU/Utility/CommonUtils.h"
#include "TritonHCUGPUTransforms/Passes.h"
#include "hcu/lib/TritonHCUGPUTransforms/PipelineUtility.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/OpInterfaces.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"

#ifdef __FLAGTREE_PIPELINE_ENHANCE__

#define DEBUG_TYPE "tritonhcugpu-merge-duplicate-loads"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

using mlir::triton::HCU::AttrBypassLDS;
using mlir::triton::HCU::AttrPipelinedLoadDist;

namespace mlir {

#define GEN_PASS_DEF_TRITONHCUGPUMERGEDUPLICATELOADS
#include "TritonHCUGPUTransforms/Passes.h.inc"

namespace {

static bool sameTypeModuloEncoding(Type a, Type b) {
  if (a == b)
    return true;
  auto ta = dyn_cast<RankedTensorType>(a);
  auto tb = dyn_cast<RankedTensorType>(b);
  if (!ta || !tb)
    return false;
  return ta.getShape() == tb.getShape() &&
         sameTypeModuloEncoding(ta.getElementType(), tb.getElementType());
}

static bool isScheduleAttrName(StringRef name) {
  return name == tt::kLoopStageAttrName || name == tt::kLoopClusterAttrName ||
         name == AttrPipelinedLoadDist;
}

static bool sameAttributesModuloEncoding(DictionaryAttr da, DictionaryAttr db,
                                         bool ignoreScheduleAttrs = false) {
  if (da == db)
    return true;
  auto isIgnored = [&](StringRef name) {
    return ignoreScheduleAttrs && isScheduleAttrName(name);
  };
  auto count = [&](DictionaryAttr d) {
    return llvm::count_if(d, [&](NamedAttribute na) {
      return !isIgnored(na.getName().getValue());
    });
  };
  if (count(da) != count(db))
    return false;
  for (NamedAttribute na : da) {
    if (isIgnored(na.getName().getValue()))
      continue;
    Attribute vb = db.get(na.getName());
    if (!vb)
      return false;
    if (na.getValue() == vb)
      continue;
    auto ea = dyn_cast<DenseElementsAttr>(na.getValue());
    auto eb = dyn_cast<DenseElementsAttr>(vb);
    if (!ea || !eb)
      return false;
    if (!sameTypeModuloEncoding(ea.getType(), eb.getType()) ||
        ea.isSplat() != eb.isSplat() || ea.getRawData() != eb.getRawData())
      return false;
  }
  return true;
}

class LayoutEquivalence {
public:
  bool equivalent(Value a, Value b) {
    a = stripConvertLayout(a);
    b = stripConvertLayout(b);
    if (a == b)
      return true;
    auto key = std::make_pair(a, b);
    auto it = memo.find(key);
    if (it != memo.end())
      return it->second;
    memo[key] = false;
    bool result = compute(a, b);
    memo[key] = result;
    return result;
  }

  static Value stripConvertLayout(Value v) {
    while (auto cvt = v.getDefiningOp<ttg::ConvertLayoutOp>())
      v = cvt.getSrc();
    return v;
  }

private:
  bool compute(Value a, Value b) {
    auto ra = dyn_cast<OpResult>(a);
    auto rb = dyn_cast<OpResult>(b);
    if (!ra || !rb)
      return false;
    if (ra.getResultNumber() != rb.getResultNumber())
      return false;
    Operation *oa = ra.getOwner();
    Operation *ob = rb.getOwner();
    if (oa->getName() != ob->getName() || oa->getNumRegions() != 0 ||
        ob->getNumRegions() != 0 ||
        oa->getNumOperands() != ob->getNumOperands() ||
        oa->getNumResults() != ob->getNumResults())
      return false;
    if (!isMemoryEffectFree(oa) || !isMemoryEffectFree(ob))
      return false;
    // Only compare layout-independent ops from arith/math/tt. Ops like tt.cat,
    // reordering tt.reshape, inline asm, or layout/lane-specific dialect ops
    // can produce different logical values under different encodings.
    Dialect *dialect = oa->getDialect();
    StringRef ns = dialect ? dialect->getNamespace() : "";
    if (ns != "arith" && ns != "math" && ns != "tt")
      return false;
    if (isa<tt::CatOp, tt::ElementwiseInlineAsmOp>(oa))
      return false;
    if (auto reshape = dyn_cast<tt::ReshapeOp>(oa);
        reshape && (reshape.getAllowReorder() || reshape.getEfficientLayout()))
      return false;
    for (auto [ta, tb] : llvm::zip(oa->getResultTypes(), ob->getResultTypes()))
      if (!sameTypeModuloEncoding(ta, tb))
        return false;
    if (!sameAttributesModuloEncoding(oa->getAttrDictionary(),
                                      ob->getAttrDictionary()))
      return false;
    for (auto [x, y] : llvm::zip(oa->getOperands(), ob->getOperands()))
      if (!equivalent(x, y))
        return false;
    return true;
  }

  DenseMap<std::pair<Value, Value>, bool> memo;
};

static bool mayWriteGlobalMemory(Operation *op) {
  if (op->getNumRegions() != 0) {
    bool nested = false;
    op->walk([&](Operation *inner) {
      if (inner != op && inner->getNumRegions() == 0 &&
          mayWriteGlobalMemory(inner))
        nested = true;
    });
    return nested;
  }
  if (isMemoryEffectFree(op))
    return false;
  auto iface = dyn_cast<MemoryEffectOpInterface>(op);
  if (!iface)
    return true;
  SmallVector<MemoryEffects::EffectInstance> effects;
  iface.getEffects(effects);
  for (auto &effect : effects) {
    if (!isa<MemoryEffects::Write>(effect.getEffect()))
      continue;
    SideEffects::Resource *resource = effect.getResource();
    if (resource == ttg::SharedMemory::get() ||
        resource == tt::SharedMemory::get())
      continue;
    return true;
  }
  return false;
}

static bool isGlobalMemoryLoad(tt::LoadOp load) {
  auto ptrType =
      dyn_cast<tt::PointerType>(getElementTypeOrSelf(load.getPtr().getType()));
  return ptrType && ptrType.getAddressSpace() == 1;
}

static bool isScheduled(Operation *op) {
  return op->hasAttr(tt::kLoopStageAttrName) &&
         op->hasAttr(tt::kLoopClusterAttrName);
}

// Match LowerLoops::getDotEncoding so dot-operand loads slated for LDS staging
// are not demoted into register pipelining by inserting a non-dot convert.
static bool feedsDotLinearOperand(Value inputValue) {
  if (!inputValue.hasOneUse())
    return false;
  Operation *user = *inputValue.getUsers().begin();
  if (user->getNumResults() != 1 ||
      user->getBlock() != inputValue.getParentBlock())
    return false;
  if (auto dotOp = dyn_cast<tt::DotOpInterface>(user)) {
    auto dotType = cast<RankedTensorType>(dotOp->getResult(0).getType());
    return isa<ttg::AMDMfmaEncodingAttr>(dotType.getEncoding());
  }
  return feedsDotLinearOperand(user->getResult(0));
}

static bool isDotOperandLoad(tt::LoadOp load) {
  for (Operation *user : load->getUsers()) {
    if (isa<ttg::LocalAllocOp>(user))
      return true;
    auto cvt = dyn_cast<ttg::ConvertLayoutOp>(user);
    if (!cvt)
      continue;
    auto dstTy = dyn_cast<RankedTensorType>(cvt.getType());
    if (!dstTy)
      continue;
    Attribute enc = dstTy.getEncoding();
    if (isa<ttg::DotOperandEncodingAttr>(enc))
      return true;
    if (isa<ttg::LinearEncodingAttr>(enc) &&
        feedsDotLinearOperand(cvt.getResult()))
      return true;
  }
  return false;
}

// Move `op` and the pure, unscheduled ops of the same block it depends on
// before `before`. Returns false without mutating IR if moving would reorder a
// side-effecting, region-bearing, or already-scheduled predecessor.
static bool moveWithPureSliceBefore(Operation *op, Operation *before) {
  Block *block = before->getBlock();
  SmallVector<Operation *> toMove;
  llvm::SmallDenseSet<Operation *, 16> visited;
  SmallVector<Operation *> worklist = {op};
  while (!worklist.empty()) {
    Operation *cur = worklist.pop_back_val();
    if (!visited.insert(cur).second)
      continue;
    if (cur != op) {
      if (cur->getNumRegions() != 0 || !isMemoryEffectFree(cur) ||
          cur->hasAttr(tt::kLoopStageAttrName))
        return false;
      toMove.push_back(cur);
    }
    for (Value operand : cur->getOperands()) {
      Operation *def = operand.getDefiningOp();
      if (!def || def->getBlock() != block || def->isBeforeInBlock(before))
        continue;
      worklist.push_back(def);
    }
  }
  llvm::sort(toMove,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
  for (Operation *moved : toMove)
    moved->moveBefore(before);
  op->moveBefore(before);
  return true;
}

static bool sameLoadModuloLayout(tt::LoadOp a, tt::LoadOp b,
                                 LayoutEquivalence &eq) {
  if (a.getNumOperands() != b.getNumOperands())
    return false;
  if (!sameTypeModuloEncoding(a.getType(), b.getType()))
    return false;
  if (!sameAttributesModuloEncoding(a->getAttrDictionary(),
                                    b->getAttrDictionary(),
                                    /*ignoreScheduleAttrs=*/true))
    return false;
  for (auto [x, y] : llvm::zip(a->getOperands(), b->getOperands()))
    if (!eq.equivalent(x, y))
      return false;
  return true;
}

// In mode="any", an unscheduled copy may be an index load intentionally left
// synchronous (e.g. pipeline_index_prefetch=False), a value feeding an op
// scheduled earlier than `kept`, or a value carried across the loop backedge
// via scf.yield. Do not pull such loads into `kept`.
static bool hasUnsafeUnscheduledMergeUser(tt::LoadOp load, int keptStage) {
  Block *block = load->getBlock();
  SmallVector<Operation *> worklist;
  llvm::SmallDenseSet<Operation *, 16> visited;
  for (Operation *user : load->getUsers()) {
    Operation *ancestor = block->findAncestorOpInBlock(*user);
    if (!ancestor)
      continue;
    if (ancestor->hasTrait<OpTrait::IsTerminator>()) {
      if (keptStage > 0)
        return true;
      continue;
    }
    if (visited.insert(ancestor).second)
      worklist.push_back(ancestor);
  }
  while (!worklist.empty()) {
    Operation *cur = worklist.pop_back_val();
    if (auto stageAttr =
            cur->getAttrOfType<IntegerAttr>(tt::kLoopStageAttrName)) {
      if (isa<tt::LoadOp>(cur) || stageAttr.getInt() < keptStage)
        return true;
      continue;
    }
    for (Operation *user : cur->getUsers()) {
      Operation *ancestor = block->findAncestorOpInBlock(*user);
      if (!ancestor)
        continue;
      if (ancestor->hasTrait<OpTrait::IsTerminator>()) {
        if (keptStage > 0)
          return true;
        continue;
      }
      if (visited.insert(ancestor).second)
        worklist.push_back(ancestor);
    }
  }
  return false;
}

static bool mergeGroup(ArrayRef<tt::LoadOp> group, bool mergeAny) {
  unsigned numScheduled =
      llvm::count_if(group, [](tt::LoadOp load) { return isScheduled(load); });
  if (numScheduled == 0 || (!mergeAny && numScheduled != group.size())) {
    LDBG("skip group of " << group.size() << " loads: " << numScheduled
                          << " scheduled");
    return false;
  }
  for (tt::LoadOp load : group) {
    if (!isGlobalMemoryLoad(load) || load.getIsVolatile() ||
        load->hasAttr(AttrBypassLDS) ||
        load->hasAttr(triton::HCU::FP4DecodeLoad) || isDotOperandLoad(load))
      return false;
  }
  for (Operation *op = group.front()->getNextNode(); op != group.back();
       op = op->getNextNode()) {
    if (mayWriteGlobalMemory(op)) {
      LDBG("skip group: " << *op << " may write global memory");
      return false;
    }
  }
  auto stageAndCluster = [](tt::LoadOp load) -> std::pair<int, int> {
    return {
        load->getAttrOfType<IntegerAttr>(tt::kLoopStageAttrName).getInt(),
        load->getAttrOfType<IntegerAttr>(tt::kLoopClusterAttrName).getInt()};
  };
  tt::LoadOp kept;
  for (tt::LoadOp load : group) {
    if (!isScheduled(load))
      continue;
    if (!kept || stageAndCluster(load) < stageAndCluster(kept))
      kept = load;
  }
  if (numScheduled < group.size()) {
    int keptStage = stageAndCluster(kept).first;
    for (tt::LoadOp load : group) {
      if (!isScheduled(load) &&
          hasUnsafeUnscheduledMergeUser(load, keptStage)) {
        LDBG("skip group: unscheduled copy "
             << *load << " feeds a scheduled load or earlier stage");
        return false;
      }
    }
  }
  if (kept != group.front() && !moveWithPureSliceBefore(kept, group.front())) {
    LDBG("skip group: scheduled copy " << *kept << " cannot be moved first");
    return false;
  }
  bool hasDist = false;
  int maxDist = 0;
  for (tt::LoadOp load : group) {
    if (auto distAttr =
            load->getAttrOfType<IntegerAttr>(AttrPipelinedLoadDist)) {
      hasDist = true;
      maxDist = std::max<int>(maxDist, distAttr.getInt());
    }
  }
  if (hasDist)
    kept->setAttr(AttrPipelinedLoadDist,
                  Builder(kept).getI32IntegerAttr(maxDist));

  for (tt::LoadOp load : group) {
    if (load == kept)
      continue;
    LDBG("replace " << *load << " with a layout conversion of " << *kept);
    if (load.getType() == kept.getType()) {
      load.replaceAllUsesWith(kept.getResult());
    } else {
      OpBuilder builder(load);
      auto cvt = ttg::ConvertLayoutOp::create(builder, load.getLoc(),
                                              load.getType(), kept.getResult());
      load.replaceAllUsesWith(cvt.getResult());
    }
    load.erase();
  }
  return true;
}

static void mergeDuplicateLoads(scf::ForOp forOp, bool mergeAny) {
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<tt::LoadOp> loads;
    for (Operation &op : forOp.getBody()->without_terminator()) {
      auto load = dyn_cast<tt::LoadOp>(&op);
      if (load && isa<RankedTensorType>(load.getType()))
        loads.push_back(load);
    }
    LayoutEquivalence eq;
    llvm::SmallDenseSet<Operation *, 8> grouped;
    for (unsigned i = 0; i < loads.size() && !changed; ++i) {
      if (grouped.count(loads[i]))
        continue;
      SmallVector<tt::LoadOp> group = {loads[i]};
      for (unsigned j = i + 1; j < loads.size(); ++j) {
        if (!grouped.count(loads[j]) &&
            sameLoadModuloLayout(loads[i], loads[j], eq))
          group.push_back(loads[j]);
      }
      if (group.size() < 2)
        continue;
      for (tt::LoadOp load : group)
        grouped.insert(load);
      changed = mergeGroup(group, mergeAny);
    }
  }
}

struct MergeDuplicateLoadsPass
    : impl::TritonHCUGPUMergeDuplicateLoadsBase<MergeDuplicateLoadsPass> {
  using Base::Base;

  void runOnOperation() override {
    if (mode != "all" && mode != "any") {
      getOperation().emitError("tritonhcugpu-merge-duplicate-loads: mode must "
                               "be \"all\" or \"any\", got \"")
          << mode << "\"";
      return signalPassFailure();
    }
    bool mergeAny = mode == "any";
    SmallVector<scf::ForOp> loops;
    getOperation()->walk([&](scf::ForOp forOp) { loops.push_back(forOp); });
    for (scf::ForOp forOp : loops)
      mergeDuplicateLoads(forOp, mergeAny);
  }
};

} // namespace
} // namespace mlir

#endif // __FLAGTREE_PIPELINE_ENHANCE__
