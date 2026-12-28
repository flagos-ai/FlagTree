//===- TileSimdBarrierAnalysis.cpp - VST->VLD barrier insertion ------------===//

#include "TileSimdBarrierAnalysis.h"
#include "TileSimdUtils.h"
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include <optional>

namespace mlir::triton::simd_scope {
namespace {
using namespace mlir::hivmave;

struct UBAccess {
  Operation *op;
  SmallVector<Value, 2> roots;
  bool isWrite;
};

/// Cache root tracing and access classification across the barrier walk; the
/// same buffers/ops are seen once by the write collector and again while
/// inserting barriers (and across nested loops).
struct BarrierAnalysis {
  DenseMap<Value, SmallVector<Value, 2>> rootCache;
  DenseMap<Operation *, std::optional<UBAccess>> accessCache;
  DenseMap<Region *, SmallVector<Value, 4>> regionWriteCache;

  /// Collect every root buffer a loop-carried value may refer to: a region
  /// iter arg / loop result may be the init argument on the first iteration
  /// and any corresponding yielded value on later iterations. Resolve the
  /// init and yield operands transitively so nested loops and reassigned
  /// subviews keep all of their aliases.
  void collectRoots(Value value, SmallPtrSetImpl<Value> &roots,
                    SmallPtrSetImpl<Value> &visited) {
    if (!visited.insert(value).second)
      return;
    Value root = getRootBuffer(value);
    if (root != value) {
      collectRoots(root, roots, visited);
      return;
    }
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      auto *owner = arg.getOwner();
      if (!owner) {
        roots.insert(value);
        return;
      }
      auto forOp = dyn_cast<scf::ForOp>(owner->getParentOp());
      if (!forOp || arg.getArgNumber() == 0)
        roots.insert(value);
      else {
        unsigned index = arg.getArgNumber() - 1;
        auto yield =
            dyn_cast_or_null<scf::YieldOp>(forOp.getBody()->getTerminator());
        if (!yield) {
          roots.insert(value);
          return;
        }
        if (index < forOp.getInitArgs().size())
          collectRoots(forOp.getInitArgs()[index], roots, visited);
        if (index < yield.getNumOperands())
          collectRoots(yield.getOperand(index), roots, visited);
      }
      return;
    }
    if (auto forOp = value.getDefiningOp<scf::ForOp>()) {
      unsigned index = cast<OpResult>(value).getResultNumber();
      auto yield =
          dyn_cast_or_null<scf::YieldOp>(forOp.getBody()->getTerminator());
      if (yield) {
        if (index < forOp.getInitArgs().size())
          collectRoots(forOp.getInitArgs()[index], roots, visited);
        if (index < yield.getNumOperands())
          collectRoots(yield.getOperand(index), roots, visited);
      } else {
        roots.insert(value);
      }
      return;
    }
    roots.insert(value);
  }

  SmallVector<Value, 2> rootsOf(Value value) {
    auto it = rootCache.find(value);
    if (it != rootCache.end())
      return it->second;
    SmallPtrSet<Value, 8> rootSet;
    SmallPtrSet<Value, 8> visited;
    collectRoots(value, rootSet, visited);
    SmallVector<Value, 2> roots(rootSet.begin(), rootSet.end());
    rootCache[value] = roots;
    return roots;
  }

  std::optional<UBAccess> getAccess(Operation *op) {
    auto it = accessCache.find(op);
    if (it != accessCache.end())
      return it->second;
    Value base;
    bool isWrite = false;
    if (auto write = dyn_cast<vector::TransferWriteOp>(op)) {
      base = write.getBase();
      isWrite = true;
    } else if (auto read = dyn_cast<vector::TransferReadOp>(op)) {
      base = read.getBase();
    } else if (auto gather = dyn_cast<vector::GatherOp>(op)) {
      base = gather.getBase();
    } else if (auto load = dyn_cast<VFLoadOp>(op)) {
      base = load.getBase();
    } else if (auto store = dyn_cast<VFMaskedStoreOp>(op)) {
      base = store.getBase();
      isWrite = true;
    } else if (auto store = dyn_cast<VFScatterOp>(op)) {
      base = store.getBase();
      isWrite = true;
    } else if (auto store = dyn_cast<VFStoreWithStrideOp>(op)) {
      base = store.getBase();
      isWrite = true;
    } else {
      accessCache[op] = std::nullopt;
      return std::nullopt;
    }
    UBAccess access{op, rootsOf(base), isWrite};
    accessCache[op] = access;
    return access;
  }

  void collectRegionWrites(Region &region, SmallPtrSetImpl<Value> &writes) {
    auto it = regionWriteCache.find(&region);
    if (it != regionWriteCache.end()) {
      for (Value value : it->second)
        writes.insert(value);
      return;
    }
    SmallPtrSet<Value, 8> found;
    region.walk([&](Operation *op) {
      if (auto access = getAccess(op))
        if (access->isWrite)
          for (Value root : access->roots)
            found.insert(root);
    });
    SmallVector<Value, 4> cached(found.begin(), found.end());
    regionWriteCache[&region] = cached;
    for (Value value : found)
      writes.insert(value);
  }

  void insertBarriersInRegion(Region &region, SmallPtrSetImpl<Value> &written) {
    for (Block &block : region)
      insertBarriersInBlock(block, written);
  }

  /// A loop that statically executes at least once can propagate the state
  /// returned by its body (a body barrier has definitely run); a possibly
  /// zero-trip loop keeps the pre-loop written set.
  static bool loopRunsAtLeastOnce(scf::ForOp forOp) {
    auto lb = getConstantIntValue(forOp.getLowerBound());
    auto ub = getConstantIntValue(forOp.getUpperBound());
    auto step = getConstantIntValue(forOp.getStep());
    return lb && ub && step && *step > 0 && *lb < *ub;
  }

  void insertBarriersInBlock(Block &block, SmallPtrSetImpl<Value> &written) {
    for (Operation &op : llvm::make_early_inc_range(block)) {
      if (auto access = getAccess(&op)) {
        if (access->isWrite) {
          for (Value root : access->roots)
            written.insert(root);
        } else if (llvm::any_of(access->roots, [&](Value root) {
                     return written.contains(root);
                   })) {
          OpBuilder builder(&op);
          builder.setInsertionPoint(&op);
          auto kind = builder.create<arith::ConstantOp>(
              op.getLoc(), builder.getI32Type(),
              builder.getI32IntegerAttr(1 /* VST_VLD */));
          builder.create<VFMemBarOp>(op.getLoc(), kind);
          // One VST_VLD barrier orders all earlier vector stores against every
          // following vector load, so no root remains visibly stale after it.
          written.clear();
        }
      }
      if (op.getNumRegions() == 0)
        continue;
      if (auto forOp = dyn_cast<scf::ForOp>(&op)) {
        SmallPtrSet<Value, 8> bodyWrites;
        collectRegionWrites(forOp->getRegion(0), bodyWrites);
        // For the back-edge, include all body writes before analyzing the body.
        SmallPtrSet<Value, 8> bodyState;
        for (Value value : written)
          bodyState.insert(value);
        for (Value value : bodyWrites)
          bodyState.insert(value);
        insertBarriersInRegion(forOp->getRegion(0), bodyState);
        if (loopRunsAtLeastOnce(forOp)) {
          written.clear();
          for (Value value : bodyState)
            written.insert(value);
        } else {
          for (Value value : bodyWrites)
            written.insert(value);
        }
        continue;
      }
      // Branches / unknown structured control flow: conservatively assume a
      // write in any region may be visible in every region and after the op.
      SmallPtrSet<Value, 8> regionWrites;
      for (Region &region : op.getRegions())
        collectRegionWrites(region, regionWrites);
      for (Region &region : op.getRegions()) {
        SmallPtrSet<Value, 8> incoming;
        for (Value value : written)
          incoming.insert(value);
        for (Value value : regionWrites)
          incoming.insert(value);
        insertBarriersInRegion(region, incoming);
      }
      for (Value value : regionWrites)
        written.insert(value);
    }
  }
};

} // namespace

void insertStoreLoadBarriers(Block &block) {
  BarrierAnalysis analysis;
  SmallPtrSet<Value, 8> written;
  analysis.insertBarriersInBlock(block, written);
}

} // namespace mlir::triton::simd_scope
