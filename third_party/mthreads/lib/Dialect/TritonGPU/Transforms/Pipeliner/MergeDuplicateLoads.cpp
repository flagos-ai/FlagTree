/*
 * Copyright (c) 2025-2026 FlagOS Contributors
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

// flagtree pipeline enhance: merge layout-duplicate tt.load ops inside a loop
// before loop lowering/expansion.
//
// RemoveLayoutConversions re-materializes cheap loads in every layout they are
// consumed with, causing the pipeliner to allocate duplicate ring buffers and
// issue duplicate async copies. This pass merges equivalent loads into one kept
// load plus ConvertLayoutOp conversions while preserving dot-operand staging,
// volatile ordering, and global store ordering.

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Schedule.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "tritongpu-merge-duplicate-loads"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace mlir::triton::gpu {

#define GEN_PASS_DEF_TRITONGPUMERGEDUPLICATELOADS
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"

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

static bool sameAttributesModuloEncoding(DictionaryAttr da, DictionaryAttr db,
                                         StringRef ignored = "") {
  if (da == db)
    return true;
  auto count = [&](DictionaryAttr d) {
    return llvm::count_if(d, [&](NamedAttribute na) {
      return na.getName().getValue() != ignored;
    });
  };
  if (count(da) != count(db))
    return false;
  for (NamedAttribute na : da) {
    if (na.getName().getValue() == ignored)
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

static bool feedsDotOperandLayout(tt::LoadOp load) {
  SmallVector<Operation *> worklist(load->getUsers().begin(),
                                    load->getUsers().end());
  llvm::SmallDenseSet<Operation *, 16> visited;
  while (!worklist.empty()) {
    Operation *user = worklist.pop_back_val();
    if (!visited.insert(user).second)
      continue;
    if (isa<ttg::LocalAllocOp, tt::DotOpInterface>(user))
      return true;
    if (auto cvt = dyn_cast<ttg::ConvertLayoutOp>(user)) {
      auto dstTy = dyn_cast<RankedTensorType>(cvt.getType());
      if (dstTy && isa<ttg::DotOperandEncodingAttr>(dstTy.getEncoding()))
        return true;
      worklist.append(cvt->getUsers().begin(), cvt->getUsers().end());
      continue;
    }
    if (isa<tt::TransOp, tt::ReshapeOp>(user)) {
      worklist.append(user->getUsers().begin(), user->getUsers().end());
      continue;
    }
  }
  return false;
}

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
      if (cur->getNumRegions() != 0 || !isMemoryEffectFree(cur))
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
                                 LayoutEquivalence &eq, StringRef ignoredAttr) {
  if (a.getNumOperands() != b.getNumOperands())
    return false;
  if (!sameTypeModuloEncoding(a.getType(), b.getType()))
    return false;
  if (!sameAttributesModuloEncoding(a->getAttrDictionary(),
                                    b->getAttrDictionary(), ignoredAttr))
    return false;
  for (auto [x, y] : llvm::zip(a->getOperands(), b->getOperands()))
    if (!eq.equivalent(x, y))
      return false;
  return true;
}

static bool isGlobalPointerLoad(tt::LoadOp load) {
  Type ty = load.getPtr().getType();
  if (auto tensorTy = dyn_cast<RankedTensorType>(ty))
    ty = tensorTy.getElementType();
  auto ptrTy = dyn_cast<tt::PointerType>(ty);
  return ptrTy && ptrTy.getAddressSpace() == 1;
}

// Compute the longest downstream latency path (matching ScheduleLoops) from
// each op inside `forOp`'s body to the end of the loop body. Returns the
// maximum distance across all latency-annotated ops in the loop.
static int computeLoopLatencyDistances(scf::ForOp forOp,
                                       tt::TritonDialect *dialect,
                                       DenseMap<Operation *, int> &distance) {
  Block *body = forOp.getBody();
  Operation *terminator = body->getTerminator();
  auto latHelper = dialect->getLatencyAttrHelper();
  std::function<int(Operation *)> compute = [&](Operation *op) -> int {
    auto it = distance.find(op);
    if (it != distance.end())
      return it->second;
    int maxDist = -1;
    for (Operation *user : op->getUsers()) {
      Operation *inBlockUser = body->findAncestorOpInBlock(*user);
      if (!inBlockUser || inBlockUser == terminator)
        continue;
      maxDist = std::max(maxDist, compute(inBlockUser));
    }
    int lat = 0;
    if (auto attr = latHelper.getAttr(op))
      lat = attr.getInt();
    int d = (lat > 0 || maxDist >= 0) ? (lat + std::max(0, maxDist)) : -1;
    distance[op] = d;
    return d;
  };
  int maxLoopDist = 0;
  for (Operation &op : body->without_terminator())
    if (latHelper.getAttr(&op) != nullptr)
      maxLoopDist = std::max(maxLoopDist, compute(&op));
  return maxLoopDist;
}

static int getMaxDownstreamLatency(tt::LoadOp load, scf::ForOp forOp,
                                   const DenseMap<Operation *, int> &distance) {
  Block *body = forOp.getBody();
  Operation *terminator = body->getTerminator();
  int maxDown = 0;
  for (Operation *user : load->getUsers()) {
    Operation *inBlockUser = body->findAncestorOpInBlock(*user);
    if (!inBlockUser || inBlockUser == terminator)
      continue;
    auto it = distance.find(inBlockUser);
    if (it != distance.end() && it->second > 0)
      maxDown = std::max(maxDown, it->second);
  }
  return maxDown;
}

static bool
mergeGroup(ArrayRef<tt::LoadOp> group, bool mergeAny,
           llvm::function_ref<bool(tt::LoadOp)> isPipelined,
           llvm::function_ref<bool(tt::LoadOp)> shouldSkip,
           llvm::function_ref<void(tt::LoadOp, ArrayRef<tt::LoadOp>)> onMerge) {
  unsigned numPipelined = llvm::count_if(group, isPipelined);
  if (numPipelined == 0 || (!mergeAny && numPipelined != group.size())) {
    LDBG("skip group of " << group.size() << " loads: " << numPipelined
                          << " pipelined");
    return false;
  }
  for (tt::LoadOp load : group) {
    if (!isGlobalPointerLoad(load) || load.getIsVolatile() ||
        feedsDotOperandLayout(load) || (shouldSkip && shouldSkip(load)))
      return false;
  }
  for (Operation *op = group.front()->getNextNode(); op != group.back();
       op = op->getNextNode()) {
    if (mayWriteGlobalMemory(op)) {
      LDBG("skip group: " << *op << " may write global memory");
      return false;
    }
  }
  tt::LoadOp kept = *llvm::find_if(group, isPipelined);
  if (kept != group.front() && !moveWithPureSliceBefore(kept, group.front())) {
    LDBG("skip group: the pipelined copy " << *kept
                                           << " cannot be moved first");
    return false;
  }
  if (onMerge)
    onMerge(kept, group);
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

static bool hasLatency(Operation *op, tt::TritonDialect *dialect) {
  return dialect->getLatencyAttrHelper().getAttr(op) != nullptr;
}

} // namespace

bool mergeDuplicateLoadsInLoop(
    scf::ForOp forOp, bool mergeAny,
    llvm::function_ref<bool(tt::LoadOp)> isPipelined,
    llvm::function_ref<bool(tt::LoadOp)> shouldSkip,
    llvm::function_ref<void(tt::LoadOp, ArrayRef<tt::LoadOp>)> onMerge,
    StringRef ignoredAttr) {
  bool anyChanged = false;
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<tt::LoadOp> loads;
    for (Operation &op : forOp.getBody()->without_terminator())
      if (auto load = dyn_cast<tt::LoadOp>(op))
        loads.push_back(load);
    if (loads.size() < 2 || llvm::none_of(loads, isPipelined))
      break;
    LayoutEquivalence eq;
    SmallVector<bool> grouped(loads.size(), false);
    for (size_t i = 0; i < loads.size(); ++i) {
      if (grouped[i])
        continue;
      SmallVector<tt::LoadOp> group = {loads[i]};
      grouped[i] = true;
      for (size_t j = i + 1; j < loads.size(); ++j) {
        if (grouped[j])
          continue;
        if (sameLoadModuloLayout(loads[i], loads[j], eq, ignoredAttr)) {
          group.push_back(loads[j]);
          grouped[j] = true;
        }
      }
      if (group.size() > 1 &&
          mergeGroup(group, mergeAny, isPipelined, shouldSkip, onMerge)) {
        changed = true;
        anyChanged = true;
        break;
      }
    }
  }
  return anyChanged;
}

struct MergeDuplicateLoads
    : public impl::TritonGPUMergeDuplicateLoadsBase<MergeDuplicateLoads> {
  using TritonGPUMergeDuplicateLoadsBase::TritonGPUMergeDuplicateLoadsBase;

  void runOnOperation() override {
    if (mode != "all" && mode != "any") {
      getOperation().emitError("tritongpu-merge-duplicate-loads: mode must be "
                               "\"all\" or \"any\", got \"")
          << mode << "\"";
      return signalPassFailure();
    }
    bool mergeAny = (mode == "any");
    ModuleOp moduleOp = getOperation();
    auto *dialect = tt::TritonDialect::getLoaded(moduleOp);
    StringRef latencyName = dialect->getLatencyAttrHelper().getName();
    moduleOp.walk([&](scf::ForOp forOp) {
      mergeDuplicateLoadsInLoop(
          forOp, mergeAny,
          [&](tt::LoadOp load) { return hasLatency(load, dialect); },
          /*shouldSkip=*/nullptr,
          [&](tt::LoadOp kept, ArrayRef<tt::LoadOp> group) {
            int maxLatency = 0;
            for (tt::LoadOp load : group)
              if (auto attr = dialect->getLatencyAttrHelper().getAttr(load))
                maxLatency = std::max<int>(maxLatency, attr.getInt());
            // Check whether giving `kept` `maxLatency` would push any
            // previously synchronous member's downstream latency chain past the
            // loop's existing stage budget (e.g., when
            // pipeline_index_prefetch=False left an index load unannotated and
            // gave its consumer K/V loads full num_stages - 1 depth). When the
            // merged chain still fits within the loop's stage budget, keep
            // `maxLatency` so valid index prefetching is preserved.
            DenseMap<Operation *, int> distance;
            int loopMaxDist =
                computeLoopLatencyDistances(forOp, dialect, distance);
            bool overflowsBudget = false;
            for (tt::LoadOp load : group) {
              if (hasLatency(load, dialect))
                continue;
              int down = getMaxDownstreamLatency(load, forOp, distance);
              if (down > 0 && maxLatency + down > loopMaxDist) {
                overflowsBudget = true;
                break;
              }
            }
            if (overflowsBudget) {
              kept->removeAttr(latencyName);
              return;
            }
            dialect->getLatencyAttrHelper().setAttr(
                kept, Builder(kept).getI32IntegerAttr(maxLatency));
          },
          latencyName);
    });
  }
};

} // namespace mlir::triton::gpu
