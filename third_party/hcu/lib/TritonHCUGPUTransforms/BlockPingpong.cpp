#include "TritonHCUGPUTransforms/Passes.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "third_party/hcu/include/Dialect/TritonHCUGPU/IR/Dialect.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include <array>
#include <functional>
#include <sstream>

#define DEBUG_TYPE "tritonhcugpu-block-pingpong"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace ttg = mlir::triton::gpu;
namespace tt = mlir::triton;

namespace mlir {

#define GEN_PASS_DEF_TRITONHCUGPUBLOCKPINGPONG
#include "TritonHCUGPUTransforms/Passes.h.inc"

namespace {

bool maySynchronize(Operation *op) {
  if (isa<gpu::BarrierOp, ttg::LocalBarrierOp, ROCDL::SBarrierOp,
          ROCDL::BarrierOp, tt::hcugpu::CondBarrierOp,
          tt::hcugpu::InitBarrierOp, tt::hcugpu::WaitBarrierOp,
          tt::hcugpu::ArriveBarrierOp, tt::hcugpu::AsyncCopyMbarrierArriveOp,
          tt::ScanOp, tt::HistogramOp, tt::GatherOp, tt::CallOp, tt::AssertOp,
          tt::ElementwiseInlineAsmOp, LLVM::InlineAsmOp, tt::AtomicRMWOp,
          tt::AtomicCASOp, tt::hcugpu::BufferAtomicRMWOp,
          tt::hcugpu::BufferAtomicCASOp, tt::hcugpu::AsyncWaitOp,
          tt::hcugpu::BufferStoreLdsOp, ttg::LocalAllocOp, ttg::AsyncWaitOp>(
          op) ||
      (op->getDialect() && op->getDialect()->getNamespace() == "tle"))
    return true;
  if (isa<ttg::LocalLoadOp>(op) && op->hasAttr("tle.explicit_async_loop_load"))
    return true;
  if (auto reduce = dyn_cast<tt::ReduceOp>(op))
    return !ReduceOpHelper(reduce).isWarpSynchronous();
  // Even warp-synchronous scratch accesses can require a CTA barrier
  // after OptimizeLDSUsage or during MembarAnalysis.
  if (auto cvt = dyn_cast<ttg::ConvertLayoutOp>(op))
    return cvtNeedsSharedMemory(cvt.getSrc().getType(), cvt.getType());
  return false;
}

// Pointer accesses can alias LDS without declaring a shared-memory effect.
bool hasNonGlobalPointerMemoryEffect(Operation *op) {
  return isa<MemoryEffectOpInterface>(op) &&
         llvm::any_of(op->getOperandTypes(), [](Type type) {
           auto ptr = dyn_cast<tt::PointerType>(getElementTypeOrSelf(type));
           return ptr && ptr.getAddressSpace() != 1;
         });
}

// An extra CTA barrier would pair different synchronization points across
// warp groups. Only waits at planned cluster boundaries are safe.
bool hasCrossWarpSyncOp(scf::ForOp forOp,
                        const DenseSet<Operation *> &allowedAsyncWaits = {}) {
  auto result = forOp.getBody()->walk([&](Operation *op) -> WalkResult {
    if (isa<ttg::AsyncWaitOp>(op) && allowedAsyncWaits.contains(op))
      return WalkResult::advance();
    if (maySynchronize(op) || hasNonGlobalPointerMemoryEffect(op))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return result.wasInterrupted();
}

// Different views of the same allocation may alias, including across the
// loop backedge. Follow both sources of each loop-carried descriptor.
bool getSharedMemoryRoots(Value value, DenseSet<Value> &roots) {
  SmallVector<Value> pending{value};
  DenseSet<Value> visited;
  while (!pending.empty()) {
    Value v = pending.pop_back_val();
    if (!visited.insert(v).second)
      continue;
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
      if (!loop || arg.getArgNumber() < loop.getNumInductionVars())
        return false;
      unsigned idx = arg.getArgNumber() - loop.getNumInductionVars();
      auto *yield = loop.getBody()->getTerminator();
      if (idx >= loop.getInitArgs().size() || idx >= yield->getNumOperands())
        return false;
      pending.push_back(loop.getInitArgs()[idx]);
      pending.push_back(yield->getOperand(idx));
    } else if (v.getDefiningOp<ttg::LocalAllocOp>()) {
      roots.insert(v);
    } else if (auto *def = v.getDefiningOp();
               isa_and_nonnull<ttg::MemDescIndexOp, ttg::MemDescSubsliceOp,
                               ttg::MemDescTransOp, ttg::MemDescReinterpretOp>(
                   def)) {
      pending.push_back(def->getOperand(0));
    } else {
      return false;
    }
  }
  return !roots.empty();
}

bool hasSafeChainedDotSharedMemSchedule(scf::ForOp forOp,
                                        ArrayRef<tt::DotOp> dotOps,
                                        ArrayRef<Operation *> starts) {
  // Each compute interval overlaps both memory intervals across warp groups.
  // Membar splits before a store or after a wait, but not at s_barrier.
  auto segmentStart = [](Operation *op) {
    return isa<ttg::AsyncWaitOp>(op) ? op->getNextNode() : op;
  };
  auto *memStart0 = segmentStart(starts[0]);
  auto *memStart1 = segmentStart(starts[1]);
  DenseSet<Value> reads[2], writes[2];
  SmallVector<std::pair<ttg::AsyncCopyGlobalToLocalOp, DenseSet<Value>>>
      asyncWrites[2];
  SmallVector<std::pair<ttg::LocalLoadOp, DenseSet<Value>>> localReads[2];
  auto result = forOp.getBody()->walk([&](Operation *op) -> WalkResult {
    auto iface = dyn_cast<MemoryEffectOpInterface>(op);
    if (!iface)
      return WalkResult::advance();
    SmallVector<MemoryEffects::EffectInstance> effects;
    iface.getEffectsOnResource(ttg::SharedMemory::get(), effects);
    auto inInterval = [&](Operation *begin, Operation *end) {
      return !op->isBeforeInBlock(begin) && op->isBeforeInBlock(end);
    };
    for (auto &effect : effects) {
      if (!isa<MemoryEffects::Read, MemoryEffects::Write>(effect.getEffect()))
        continue;
      DenseSet<Value> roots;
      if (op->getBlock() != forOp.getBody() ||
          inInterval(dotOps[0], memStart0) ||
          inInterval(dotOps[1], memStart1) || !effect.getValue() ||
          !getSharedMemoryRoots(effect.getValue(), roots))
        return WalkResult::interrupt();
      unsigned segment = inInterval(memStart0, dotOps[1]) ? 0 : 1;
      for (Value root : roots) {
        if (writes[segment].contains(root))
          return WalkResult::interrupt();
        if (isa<MemoryEffects::Write>(effect.getEffect())) {
          if (reads[segment].contains(root))
            return WalkResult::interrupt();
          writes[segment].insert(root);
        } else {
          reads[segment].insert(root);
        }
      }
      if (auto copy = dyn_cast<ttg::AsyncCopyGlobalToLocalOp>(op))
        asyncWrites[segment].emplace_back(copy, std::move(roots));
      else if (auto load = dyn_cast<ttg::LocalLoadOp>(op))
        localReads[segment].emplace_back(load, std::move(roots));
    }
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return false;

  // Cross-segment async RAW: if segment `s` issues an async copy into an LDS
  // root that segment `1 - s` reads, asymmetric sync only remains sound when:
  //   1. `copy` writes a multi-buffered ring slot (`numBuffers >= 2`) whose
  //      index strictly advances `(prevIdx + 1) % numBuffers` from a
  //      loop-carried counter initialized in `[0, numBuffers)` and `load`
  //      reads the previous slot (`prevIdx`), proving readSlot != writeSlot on
  //      every iteration; and
  //   2. `copy` feeds an AsyncCommitGroupOp yielded into a loop-carried token
  //      that `otherWait` explicitly waits on before `load`.
  auto *yield = forOp.getBody()->getTerminator();
  auto getConstInt = [](Value v) -> std::optional<int64_t> {
    if (auto cst = v.getDefiningOp<arith::ConstantOp>())
      if (auto intAttr = dyn_cast<IntegerAttr>(cst.getValue()))
        return intAttr.getInt();
    return std::nullopt;
  };
  auto matchAddOneOfIterArg = [&](Value v, BlockArgument &arg) -> bool {
    auto add = v.getDefiningOp<arith::AddIOp>();
    if (!add || add->getBlock() != forOp.getBody())
      return false;
    auto checkPair = [&](Value lhs, Value rhs) {
      auto ba = dyn_cast<BlockArgument>(lhs);
      auto c = getConstInt(rhs);
      if (ba && ba.getOwner() == forOp.getBody() &&
          ba.getArgNumber() >= forOp.getNumInductionVars() && c && *c == 1) {
        arg = ba;
        return true;
      }
      return false;
    };
    return checkPair(add.getLhs(), add.getRhs()) ||
           checkPair(add.getRhs(), add.getLhs());
  };
  auto matchRotatingRingStep = [&](Value writeIdx, int64_t numBuffers,
                                   BlockArgument &prevIdxArg) -> bool {
    if (numBuffers < 2)
      return false;
    Operation *def = writeIdx.getDefiningOp();
    if (!def || def->getBlock() != forOp.getBody())
      return false;
    bool matched = false;
    if (auto sel = dyn_cast<arith::SelectOp>(def)) {
      auto cmp = sel.getCondition().getDefiningOp<arith::CmpIOp>();
      if (cmp && cmp->getBlock() == forOp.getBody()) {
        auto pred = cmp.getPredicate();
        auto cN = getConstInt(cmp.getRhs());
        auto cTrue = getConstInt(sel.getTrueValue());
        auto cFalse = getConstInt(sel.getFalseValue());
        if (cN && *cN == numBuffers) {
          if ((pred == arith::CmpIPredicate::slt ||
               pred == arith::CmpIPredicate::ult ||
               pred == arith::CmpIPredicate::ne) &&
              sel.getTrueValue() == cmp.getLhs() && cFalse && *cFalse == 0) {
            matched = matchAddOneOfIterArg(cmp.getLhs(), prevIdxArg);
          } else if ((pred == arith::CmpIPredicate::sge ||
                      pred == arith::CmpIPredicate::uge ||
                      pred == arith::CmpIPredicate::eq) &&
                     sel.getFalseValue() == cmp.getLhs() && cTrue &&
                     *cTrue == 0) {
            matched = matchAddOneOfIterArg(cmp.getLhs(), prevIdxArg);
          }
        }
      }
    } else if (auto remS = dyn_cast<arith::RemSIOp>(def)) {
      auto cN = getConstInt(remS.getRhs());
      if (cN && *cN == numBuffers)
        matched = matchAddOneOfIterArg(remS.getLhs(), prevIdxArg);
    } else if (auto remU = dyn_cast<arith::RemUIOp>(def)) {
      auto cN = getConstInt(remU.getRhs());
      if (cN && *cN == numBuffers)
        matched = matchAddOneOfIterArg(remU.getLhs(), prevIdxArg);
    } else if (auto xorOp = dyn_cast<arith::XOrIOp>(def);
               xorOp && numBuffers == 2) {
      auto checkXor = [&](Value lhs, Value rhs) {
        auto ba = dyn_cast<BlockArgument>(lhs);
        auto c = getConstInt(rhs);
        if (ba && ba.getOwner() == forOp.getBody() &&
            ba.getArgNumber() >= forOp.getNumInductionVars() && c && *c == 1) {
          prevIdxArg = ba;
          return true;
        }
        return false;
      };
      matched = checkXor(xorOp.getLhs(), xorOp.getRhs()) ||
                checkXor(xorOp.getRhs(), xorOp.getLhs());
    }
    if (!matched)
      return false;
    unsigned idxIter = prevIdxArg.getArgNumber() - forOp.getNumInductionVars();
    if (idxIter >= yield->getNumOperands() ||
        yield->getOperand(idxIter) != writeIdx)
      return false;
    auto initConst = getConstInt(forOp.getInitArgs()[idxIter]);
    return initConst && *initConst >= 0 && *initConst < numBuffers;
  };

  for (unsigned s = 0; s < 2; ++s) {
    unsigned other = 1 - s;
    auto otherWait = dyn_cast<ttg::AsyncWaitOp>(starts[other]);
    for (auto &[copy, writeRoots] : asyncWrites[s]) {
      for (auto &[load, readRoots] : localReads[other]) {
        bool overlaps = llvm::any_of(
            readRoots, [&](Value root) { return writeRoots.contains(root); });
        if (!overlaps)
          continue;
        if (load.getSrc() == copy.getResult())
          return false;
        auto writeSlot = copy.getResult().getDefiningOp<ttg::MemDescIndexOp>();
        if (!writeSlot || writeSlot->getBlock() != forOp.getBody() ||
            !forOp.isDefinedOutsideOfLoop(writeSlot.getSrc()))
          return false;
        int64_t numBuffers = writeSlot.getSrc().getType().getShape().front();
        BlockArgument prevIdxArg;
        if (!matchRotatingRingStep(writeSlot.getIndex(), numBuffers,
                                   prevIdxArg))
          return false;
        unsigned idxIter =
            prevIdxArg.getArgNumber() - forOp.getNumInductionVars();
        int64_t initIdx = *getConstInt(forOp.getInitArgs()[idxIter]);

        bool slotProvenDisjoint = false;
        if (auto viewArg = dyn_cast<BlockArgument>(load.getSrc())) {
          if (viewArg.getOwner() == forOp.getBody() &&
              viewArg.getArgNumber() >= forOp.getNumInductionVars()) {
            unsigned viewIter =
                viewArg.getArgNumber() - forOp.getNumInductionVars();
            if (viewIter < yield->getNumOperands() &&
                yield->getOperand(viewIter) == writeSlot.getResult()) {
              if (auto initView = forOp.getInitArgs()[viewIter]
                                      .getDefiningOp<ttg::MemDescIndexOp>()) {
                auto initViewIdx = getConstInt(initView.getIndex());
                if (initView.getSrc() == writeSlot.getSrc() && initViewIdx &&
                    *initViewIdx == initIdx)
                  slotProvenDisjoint = true;
              }
            }
          }
        } else if (auto readSlot =
                       load.getSrc().getDefiningOp<ttg::MemDescIndexOp>()) {
          if (readSlot.getSrc() == writeSlot.getSrc() &&
              readSlot.getIndex() == prevIdxArg)
            slotProvenDisjoint = true;
        }
        if (!slotProvenDisjoint)
          return false;

        if (!otherWait || otherWait->getNumOperands() == 0 ||
            !otherWait->isBeforeInBlock(load))
          return false;
        if (load.getToken() != otherWait.getResult())
          return false;
        for (Value tok : otherWait->getOperands()) {
          auto tokArg = dyn_cast<BlockArgument>(tok);
          if (!tokArg || tokArg.getOwner() != forOp.getBody() ||
              tokArg.getArgNumber() < forOp.getNumInductionVars())
            return false;
        }
        bool tokenProven = false;
        for (Operation *copyUser : copy->getResult(0).getUsers()) {
          auto commit = dyn_cast<ttg::AsyncCommitGroupOp>(copyUser);
          if (!commit || commit->getBlock() != forOp.getBody())
            continue;
          for (OpOperand &use : commit.getAsyncToken().getUses()) {
            if (use.getOwner() != yield)
              continue;
            BlockArgument tokArg =
                forOp.getRegionIterArg(use.getOperandNumber());
            if (llvm::is_contained(otherWait.getAsyncToken(), tokArg)) {
              tokenProven = true;
              break;
            }
          }
          if (tokenProven)
            break;
        }
        if (!tokenProven)
          return false;
      }
    }
  }
  return true;
}

bool hasSafeAsyncSharedMemSchedule(
    scf::ForOp forOp, ArrayRef<ttg::AsyncCopyGlobalToLocalOp> copies) {
  DenseSet<Value> destinations;
  for (auto copy : copies)
    destinations.insert(copy.getResult());
  auto result = forOp.getBody()->walk([&](Operation *op) -> WalkResult {
    if (auto load = dyn_cast<ttg::LocalLoadOp>(op);
        load && destinations.contains(load.getSrc()))
      return WalkResult::interrupt();
    if (op->getBlock() == forOp.getBody())
      return WalkResult::advance();
    if (auto iface = dyn_cast<MemoryEffectOpInterface>(op)) {
      SmallVector<MemoryEffects::EffectInstance> effects;
      iface.getEffectsOnResource(ttg::SharedMemory::get(), effects);
      if (!effects.empty())
        return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return !result.wasInterrupted();
}

// This pass transforms a for-loop calculating a GEMM. Main purpose of the
// transform is improve the efficiency of the GPU dot instruction (mfma)
// by interleaving the execution of two warps on each SIMD. Especially it groups
// instructions into Dot and Memory clusters so they can efficiently run in
// parallel. Also this pass inserts `rocdl.s.setprio` operation and
// `hcug.cond_barrier` to run two parallel warps in synchronization.
// This scheduling doesn't help improving the memory latency itself but it
// relies on software-pipelining to hide the global latency. Likely to improve
// the performance of compute-bound cases.
class Pingponger {
  scf::ForOp forOp;
  SmallVector<tt::LoadOp> gLoadOps;
  SmallVector<ttg::LocalLoadOp> lLoadOps;
  SmallVector<ttg::LocalStoreOp> lStoreOps;
  SmallVector<ttg::AsyncCopyGlobalToLocalOp> asyncCopyOps;
  SmallVector<ttg::AsyncWaitOp> asyncWaitOps;
  SmallVector<ttg::AsyncCommitGroupOp> asyncCommitOps;
  SmallVector<tt::DotOp> dotOps;
  SmallVector<tt::DotScaledOp> scaledDotOps;
  SmallVector<SmallVector<Operation *>> subViewOps;
  SmallVector<SmallVector<Operation *>> loadSliceOps;
  SmallVector<Operation *> dotSliceOps;
  SmallVector<int64_t> constOffsets;
  Operation *lastInsertedOp;
  DenseMap<Operation *, SmallVector<Operation *>> movePredecessors;

  // rocdl.s.setprio will be mapped to `s_setprio` instruction which set the
  // priority of the warp within a SIMD, determines which warp to occupy the
  // instruction unit when they compete on the same instruction.
  // We use this instruction in the pingpong scheduling to prevent warps from
  // entering into the dot cluster while the other warp is still busy in the dot
  // cluster. Otherwise pingpong pattern can be broken and performance drops.
  // Currently pingpong only handles two warps, we only need 0/1 priorities.
  int lowPriority = 0;
  int highPriority = 1;
  int32_t kWidth;
  int32_t numWarps;
  int32_t threadsPerWarp;
  int32_t numStages;
  bool isGfx936;
  bool useAsyncCopy;

public:
  Pingponger(scf::ForOp forOp, int32_t numWarps, int32_t threadsPerWarp,
             int32_t numStages, bool isGfx936)
      : forOp(forOp), numWarps(numWarps), threadsPerWarp(threadsPerWarp),
        numStages(numStages), isGfx936(isGfx936) {}
  void getDotPingponged();

private:
  void genOffsetConstants(Location loc, OpBuilder &builder, unsigned numSlices,
                          int64_t sliceWidth);
  void genLocalSlice(OpBuilder &builder, Value v, Attribute dotEncoding,
                     unsigned opIdx, unsigned numSlices, int64_t sliceWidth);
  LogicalResult sliceDot(OpBuilder &builder, Location loc, tt::DotOp op,
                         unsigned numSlices);
  LogicalResult transformOnePPClusters(OpBuilder &builder, Location loc);
  LogicalResult transformFourPPClusters(OpBuilder &builder, Location loc);
  LogicalResult transformTwoPPClusters(OpBuilder &builder, Location loc);
  LogicalResult transformTwoClusterWithLocalLoadAndAll(OpBuilder &builder,
                                                       Location loc);
  LogicalResult transformTwoClusterWithAsyncAndAll(OpBuilder &builder,
                                                   Location loc);
  LogicalResult transformChainedDotSchedule(OpBuilder &builder, Location loc);
  LogicalResult
  waitForOwnPreviousAsyncGroups(ArrayRef<Operation *> memoryClusterStarts);
  void addAsymmetricSyncToLoop(OpBuilder &builder, Location loc);
  void updateOpInsertion(Operation *Op);
  void appendOp(Operation *Op);
  void prependOp(Operation *Op, bool moveBackwards);
  LogicalResult planMoves(Operation *anchor, ArrayRef<Operation *> order,
                          ArrayRef<Operation *> withPredecessors = {});
  void moveOpAndPredecessorsUpSameBlock(Operation *op);
  void appendSlicedLoadAB(int slice);
  SmallVector<Operation *> genClusterBarrier(OpBuilder &builder, Location loc);
  void appendClusterBarrier(OpBuilder &builder, Location loc);
  void prependClusterBarrier(OpBuilder &builder, Location loc);
  void appendOpWithPrio(OpBuilder &builder, Operation *Op, Location loc);
  bool isPersistentGemm(size_t num_dots);
  template <typename T>
  size_t countIfMemoryOps(scf::IfOp ifOp, bool assumeNotTaken);
  template <typename T>
  size_t estimateNonDotMemoryImpact(T *start, T *end, bool assumeNotTaken);
  void determineDotMemoryOps(tt::DotOp dotOp,
                             DenseSet<tt::LoadOp> &dotGlobalLoads,
                             DenseSet<ttg::LocalLoadOp> &dotLocalLoads,
                             DenseSet<ttg::LocalStoreOp> &dotLocalStores);
  template <typename T>
  void findClosestPredOps(Value v, DenseSet<T> &matchingOps);
};

void Pingponger::updateOpInsertion(Operation *op) { lastInsertedOp = op; }
void Pingponger::appendOp(Operation *op) {
  assert(lastInsertedOp != nullptr);
  op->moveAfter(lastInsertedOp);
  lastInsertedOp = op;
}
void Pingponger::prependOp(Operation *op, bool moveBackwards) {
  assert(lastInsertedOp != nullptr);
  op->moveBefore(lastInsertedOp);
  if (moveBackwards)
    lastInsertedOp = op;
}

bool mayAliasLocalAlloc(Value value, Value alloc) {
  SmallVector<Value> pending{value};
  DenseSet<Value> visited;
  while (!pending.empty()) {
    Value v = pending.pop_back_val();
    if (!visited.insert(v).second)
      continue;
    if (v == alloc)
      return true;
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      Operation *parent = arg.getOwner()->getParentOp();
      if (isa<tt::FuncOp>(parent) && arg.getOwner()->isEntryBlock())
        continue;
      auto loop = dyn_cast<scf::ForOp>(parent);
      if (!loop || arg.getArgNumber() < loop.getNumInductionVars())
        return true;
      unsigned idx = arg.getArgNumber() - loop.getNumInductionVars();
      auto *yield = loop.getBody()->getTerminator();
      if (idx >= loop.getInitArgs().size() || idx >= yield->getNumOperands())
        return true;
      pending.push_back(loop.getInitArgs()[idx]);
      pending.push_back(yield->getOperand(idx));
    } else if (v.getDefiningOp<ttg::LocalAllocOp>()) {
      continue;
    } else if (auto *def = v.getDefiningOp();
               isa_and_nonnull<ttg::MemDescIndexOp, ttg::MemDescSubsliceOp,
                               ttg::MemDescTransOp, ttg::MemDescReinterpretOp>(
                   def)) {
      pending.push_back(def->getOperand(0));
    } else {
      return true;
    }
  }
  return false;
}

bool canCrossLocalLoad(ttg::LocalLoadOp load, Operation *other,
                       scf::ForOp forOp, bool movingLoadBeforeOther) {
  // A commit groups copies and has no LDS access of its own.
  if (isa<ttg::AsyncCommitGroupOp>(other))
    return true;
  auto copy = dyn_cast<ttg::AsyncCopyGlobalToLocalOp>(other);
  if (!copy || load.getSrc() == copy.getResult())
    return false;
  DenseSet<Value> reads, writes;
  if (getSharedMemoryRoots(load.getSrc(), reads) &&
      getSharedMemoryRoots(copy.getResult(), writes) &&
      llvm::none_of(reads, [&](Value root) { return writes.contains(root); }))
    return true;
  auto slot = copy.getResult().getDefiningOp<ttg::MemDescIndexOp>();
  if (!slot || slot.getSrc().getType().getShape().front() < 2)
    return false;
  if (movingLoadBeforeOther) {
    // Moving a loop-carried read before an async copy already issued earlier
    // without an intervening wait preserves slot disjointness.
    auto arg = dyn_cast<BlockArgument>(load.getSrc());
    return arg && arg.getOwner() == forOp.getBody() &&
           arg.getArgNumber() >= forOp.getNumInductionVars();
  }
  // Hoisting a copy before a read requires proving the target ring cannot
  // alias.
  return slot.getSrc().getDefiningOp<ttg::LocalAllocOp>() &&
         !mayAliasLocalAlloc(load.getSrc(), slot.getSrc());
}

// Check the final order before changing any IR. Moving a load down to the
// cluster can cross a write just as hoisting a store can cross a read.
LogicalResult Pingponger::planMoves(Operation *anchor,
                                    ArrayRef<Operation *> order,
                                    ArrayRef<Operation *> withPredecessors) {
  movePredecessors.clear();
  Block *body = forOp.getBody();
  DenseMap<Operation *, unsigned> positions;
  for (Operation *op : order) {
    if (anchor->isBeforeInBlock(op) &&
        (withPredecessors.empty() ||
         llvm::is_contained(withPredecessors, op))) {
      SetVector<Operation *> slice;
      BackwardSliceOptions opt;
      opt.omitBlockArguments = true;
      opt.filter = [&](Operation *pred) {
        return pred->getBlock() == body && anchor->isBeforeInBlock(pred) &&
               !positions.contains(pred);
      };
      if (failed(getBackwardSlice(op, &slice, opt)))
        return failure();
      for (Operation *pred : slice) {
        if (llvm::is_contained(order, pred) || pred->getNumRegions() ||
            maySynchronize(pred) ||
            (!isMemoryEffectFree(pred) &&
             !isa<tt::LoadOp, ttg::LocalLoadOp, ttg::AsyncCopyGlobalToLocalOp>(
                 pred)))
          return failure();
        positions.try_emplace(pred, positions.size() + 1);
        movePredecessors[op].push_back(pred);
      }
    }
    positions.try_emplace(op, positions.size() + 1);
  }

  // Unscheduled operations stay on their original side of the anchor.
  auto position = [&](Operation *op) -> unsigned {
    auto it = positions.find(op);
    if (it != positions.end())
      return it->second;
    return anchor->isBeforeInBlock(op) ? positions.size() + 1 : 0;
  };
  for (auto [op, pos] : positions) {
    for (Value operand : op->getOperands()) {
      auto *def = operand.getDefiningOp();
      if (def && def->getBlock() == body && position(def) >= pos)
        return failure();
    }
    for (Operation *user : op->getUsers()) {
      auto *parent = body->findAncestorOpInBlock(*user);
      if (!parent || position(parent) <= pos)
        return failure();
    }
    if (isMemoryEffectFree(op))
      continue;
    for (Operation &other : body->without_terminator()) {
      if (op == &other)
        continue;
      bool wasBefore = op->isBeforeInBlock(&other);
      if (wasBefore == (pos < position(&other)))
        continue;
      // The SSA checks on every moved def and use preserve transitive token
      // dependencies. Only a planned token wait may pass an unrelated group.
      Operation *earlier = wasBefore ? op : &other;
      Operation *later = wasBefore ? &other : op;
      if (isa<ttg::AsyncWaitOp>(later) && later->getNumOperands() &&
          llvm::is_contained(order, later) &&
          isa<ttg::AsyncCopyGlobalToLocalOp, ttg::AsyncCommitGroupOp>(earlier))
        continue;
      if (other.getNumRegions() || maySynchronize(&other))
        return failure();
      if (auto load = dyn_cast<ttg::LocalLoadOp>(later);
          load && canCrossLocalLoad(load, earlier, forOp,
                                    /*movingLoadBeforeOther=*/true))
        continue;
      if (auto load = dyn_cast<ttg::LocalLoadOp>(earlier);
          load && canCrossLocalLoad(load, later, forOp,
                                    /*movingLoadBeforeOther=*/false))
        continue;
      if (isMemoryEffectFree(&other) ||
          (hasSingleEffect<MemoryEffects::Read>(op) &&
           hasSingleEffect<MemoryEffects::Read>(&other)))
        continue;
      return failure();
    }
  }
  return success();
}

void Pingponger::moveOpAndPredecessorsUpSameBlock(Operation *op) {
  for (Operation *pred : movePredecessors[op])
    appendOp(pred);
  appendOp(op);
}

void Pingponger::appendSlicedLoadAB(int slice) {
  appendOp(subViewOps[0][slice]);
  appendOp(loadSliceOps[0][slice]);
  appendOp(subViewOps[1][slice]);
  appendOp(loadSliceOps[1][slice]);
}
// Asymmetrically synchronized loop in the pingpong scheduling synchronizes all
// the warps at the end of each instruction cluster. Since cond_barrier
// triggered a barrier for only half of the warps in a block, at the point
// this clusterBarrier is called, half warps are at dot cluster and the others
// are at the memory cluster.
// Also, SchedBarrier with `0` is set here to tell compiler backend not to
// reorder any instruction across this point.
SmallVector<Operation *> Pingponger::genClusterBarrier(OpBuilder &builder,
                                                       Location loc) {
  //  MembarAnalysis can recognize gpu::BarrierOp and skip inserting additional
  auto barrierOp = gpu::BarrierOp::create(builder, loc);
  auto schedBarrierOp = ROCDL::SchedBarrier::create(builder, loc, 0);
  return {barrierOp, schedBarrierOp};
}
void Pingponger::appendClusterBarrier(OpBuilder &builder, Location loc) {
  for (auto &&op : genClusterBarrier(builder, loc))
    appendOp(op);
}
void Pingponger::prependClusterBarrier(OpBuilder &builder, Location loc) {
  for (auto &&op : genClusterBarrier(builder, loc))
    prependOp(op, false);
}
void Pingponger::appendOpWithPrio(OpBuilder &builder, Operation *op,
                                  Location loc) {
  appendOp(ROCDL::SetPrioOp::create(builder, loc, highPriority));
  appendOp(op);
  appendOp(ROCDL::SetPrioOp::create(builder, loc, lowPriority));
}

// Determine if the given loop matches the basic pattern of a persistent GEMM.
// Here we define a persistent GEMM as containing a single dot product, and two
// if statements inside the body of the loop. While canonically these should be
// var == 0 and var == other_var - 1, we approximate this check to just check
// for a comparison equality. This will miss legal variant like >= var and we
// can adjust this with example kernels that fail.
//
// Note: That while ideally we would check that these are the same variable
// and that they change per loop iteration, the persistent GEMM cannot depend
// directly on the loop bounds, we will avoid matching an exact pattern which
// may be quite flexible in general.
bool Pingponger::isPersistentGemm(size_t num_dots) {
  if (num_dots != 1)
    return false;
  bool seenIfSection = false;
  bool seenDot = false;
  for (auto &op : *forOp.getBody()) {
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      if (seenIfSection) {
        // Violate our two if statement assumption.
        return false;
      }
      auto cond = ifOp.getCondition().getDefiningOp();
      if (!cond) {
        return false;
      }
      bool matchesPattern = false;
      if (auto cmpIOp = dyn_cast<arith::CmpIOp>(cond)) {
        matchesPattern =
            cmpIOp.getPredicate() == mlir::arith::CmpIPredicate::eq;
      }
      if (!matchesPattern) {
        return false;
      }
      seenIfSection = true;
    } else if (auto dotOp = dyn_cast<tt::DotOp>(op)) {
      if (seenDot || !seenIfSection) {
        // Violate structure of the persistent GEMM
        // assumption.
        return false;
      }
      seenDot = true;
      // Reset the if section flag.
      seenIfSection = false;
    }
  }
  return seenIfSection && seenDot;
}

// Find all of the "closest" operations that are of a given type T
// in the same basic block. Here "closest" means along any path P,
// the first operation of type T that is encountered when traversing
// P from the given value v. This also includes "later" operations
// for block arguments. Note: That we find all T for every path P.
template <typename T>
void Pingponger::findClosestPredOps(Value v, DenseSet<T> &matchingOps) {
  // Create a cache so we can traverse across block arguments.
  DenseSet<Value> visitedValues;
  std::function<void(Value)> impl;
  impl = [&matchingOps, &visitedValues, &impl](Value v) {
    if (!visitedValues.insert(v).second)
      return;
    // If we encounter a block argument we only look at the terminators of the
    // current block
    if (auto blockArg = dyn_cast<BlockArgument>(v)) {
      auto operandNumber = blockArg.getArgNumber();
      auto block = blockArg.getOwner();
      if (auto yield = dyn_cast<scf::YieldOp>(block->getTerminator())) {
        auto parentOp = block->getParentOp();
        // Skip the induction variables to find the yield position
        if (auto forOp = dyn_cast<scf::ForOp>(parentOp)) {
          if (operandNumber < forOp.getNumInductionVars())
            return;
          operandNumber -= forOp.getNumInductionVars();
        }
        if (operandNumber < yield->getNumOperands())
          impl(yield->getOperand(operandNumber));
      }
    } else {
      auto definingOp = v.getDefiningOp();
      if (!definingOp)
        return;
      if (auto matchOp = dyn_cast<T>(definingOp))
        matchingOps.insert(matchOp);
      else
        for (auto predValue : definingOp->getOperands())
          impl(predValue);
    }
  };
  impl(v);
}

// Determine the number of memory operations of type T that are expected
// to execute each iteration of the outermost for loop for the ifOp.
template <typename T>
size_t Pingponger::countIfMemoryOps(scf::IfOp ifOp, bool assumeNotTaken) {
  // Don't do a nested traversal as we are only estimating the "same level"
  auto thenOps = ifOp.thenBlock()->getOps<T>();
  size_t thenCount = std::distance(thenOps.begin(), thenOps.end());
  size_t elseCount = 0;
  if (ifOp.elseBlock()) {
    auto elseOps = ifOp.elseBlock()->getOps<T>();
    elseCount = std::distance(elseOps.begin(), elseOps.end());
  }
  // Estimate the worst case unless we have assumeNotTaken == true.
  return assumeNotTaken ? elseCount : std::max(thenCount, elseCount);
}

// Estimate the expected number of memory operations of type T
// rounded to an integer. This is used to determine any possible
// influence on cluster setup.
template <typename T>
size_t Pingponger::estimateNonDotMemoryImpact(T *start, T *end,
                                              bool assumeNotTaken) {
  DenseSet<Operation *> visitedParents;
  size_t count = 0;
  for (auto it = start; it != end; it++) {
    auto parent = (*it)->getParentOp();
    if (parent == nullptr)
      continue;
    if (parent == forOp)
      count += 1;
    else {
      if (visitedParents.contains(parent))
        continue;
      visitedParents.insert(parent);
      if (auto ifOp = dyn_cast<scf::IfOp>(parent))
        count += countIfMemoryOps<T>(ifOp, assumeNotTaken);
      else {
        // Default to counting every memory access as a
        // single access.
        count += 1;
      }
    }
  }
  return count;
}

// Populate the dotGlobalLoads, dotLocalLoads, and dotLocalStores set with
// any loads that are generated by the current dot product. This occurs in
// steps to:
// 1. Determine which loads are generated by the dot product via getA()
//    and getB().
// 2. Determine which local stores are used to populate the inputs to
//    the local loads.
// 3. Determine which global loads are used to populate the inputs to
//    the local stores.
void Pingponger::determineDotMemoryOps(
    tt::DotOp dotOp, DenseSet<tt::LoadOp> &dotGlobalLoads,
    DenseSet<ttg::LocalLoadOp> &dotLocalLoads,
    DenseSet<ttg::LocalStoreOp> &dotLocalStores) {
  // Find the locals loads used to compute the dot inputs. These
  // must come before the dot op.
  findClosestPredOps<ttg::LocalLoadOp>(dotOp.getA(), dotLocalLoads);
  findClosestPredOps<ttg::LocalLoadOp>(dotOp.getB(), dotLocalLoads);

  // Determine the local stores from the local loads.
  // With pipelining we expect this to be a single local
  // store within the loop based on a block argument after routing through
  // a ttg.MemDescIndexOp.
  DenseSet<ttg::MemDescIndexOp> subviews;
  for (auto &&localLoad : dotLocalLoads)
    findClosestPredOps<ttg::MemDescIndexOp>(localLoad.getSrc(), subviews);

  for (auto &&subview : subviews)
    for (auto &&user : subview->getUsers())
      if (auto localStore = dyn_cast<ttg::LocalStoreOp>(user))
        dotLocalStores.insert(localStore);

  // Determine the global loads from the local stores.
  // We expect this to just be a global load
  // within the loop.
  for (auto &&localStore : dotLocalStores)
    findClosestPredOps<tt::LoadOp>(localStore.getSrc(), dotGlobalLoads);
}

// Transform a loop into one Dot - Memory (ping - pong) clusters
// Each cluster, especially the Dot cluster is guarded with setprio(1->0) so
// each warp can complete the execution of the cluster without being
// interrupted. This is also supposed to be used with the numWarps=4 case where
// each SIMD runs two warps from different blocks and those two warps don't need
// to be synchronized together.
// Splitting loading A/B and interleave global/local load in order to prevent
// the stalls.
// sched.barriers with 0 mask were used to enforce the boundary of the
// high-level operations, inserting `setPrio` also has a same effect of
// instruction scheduling boundary, too.
LogicalResult Pingponger::transformOnePPClusters(OpBuilder &builder,
                                                 Location loc) {
  if (failed(planMoves(lLoadOps[0], {gLoadOps[0], lLoadOps[1], gLoadOps[1]})))
    return failure();
  builder.setInsertionPoint(dotOps[0]);
  // sched barrier to prevent memory ops from cross but leave other ops to be
  // scheduled across the barrier.
  auto preDotBar = ROCDL::SchedBarrier::create(builder, loc, 1);

  // Memory cluster #0
  updateOpInsertion(lLoadOps[0]);
  appendOp(ROCDL::SetPrioOp::create(builder, loc, highPriority));
  moveOpAndPredecessorsUpSameBlock(gLoadOps[0]);
  appendOp(ROCDL::SchedBarrier::create(builder, loc, 0));
  moveOpAndPredecessorsUpSameBlock(lLoadOps[1]);
  appendOp(ROCDL::SetPrioOp::create(builder, loc, lowPriority));
  moveOpAndPredecessorsUpSameBlock(gLoadOps[1]);

  // Dot cluster #0
  updateOpInsertion(preDotBar);
  appendOpWithPrio(builder, dotOps[0], loc);
  // Add a remark for user feedback
  dotOps[0]->emitRemark() << "Performed one ping pong cluster transformation\n";
  return success();
}

void Pingponger::genOffsetConstants(Location loc, OpBuilder &builder,
                                    unsigned numSlices, int64_t sliceWidth) {
  for (int i = 0; i < numSlices; i++) {
    int64_t offset = sliceWidth * i;
    constOffsets.push_back(offset);
  }
}

void Pingponger::genLocalSlice(OpBuilder &builder, Value v,
                               Attribute dotEncoding, unsigned opIdx,
                               unsigned numSlices, int64_t sliceWidth) {
  SmallVector<Operation *> slices;
  SmallVector<Operation *> subviews;
  auto localLoad = v.getDefiningOp<ttg::LocalLoadOp>();
  auto memDesc = localLoad.getSrc();
  auto type = cast<ttg::MemDescType>(memDesc.getType());
  SmallVector<int64_t> shape = llvm::to_vector(type.getShape());
  Type elementType = type.getElementType();
  int64_t kIdx = opIdx == 0 ? 1 : 0;
  shape[kIdx] = sliceWidth;
  auto dotOperandEnc = ttg::DotOperandEncodingAttr::get(
      builder.getContext(), opIdx, dotEncoding, kWidth);
  auto subviewDescType = ttg::MemDescType::get(
      shape, elementType, type.getEncoding(), type.getMemorySpace(),
      type.getMutableMemory(), type.getAllocShape());
  for (int i = 0; i < numSlices; i++) {
    SmallVector<int32_t> logicalOffsets;
    SmallVector<int64_t> offsets = {0, 0};
    offsets[kIdx] = i;
    for (int64_t off : offsets) {
      logicalOffsets.push_back(constOffsets[off]);
    }
    Value newSmem = ttg::MemDescSubsliceOp::create(
        builder, v.getLoc(), subviewDescType, memDesc, logicalOffsets);
    Value prefetchSlice = ttg::LocalLoadOp::create(
        builder, v.getLoc(),
        RankedTensorType::get(shape, elementType, dotOperandEnc), newSmem);
    subviews.push_back(newSmem.getDefiningOp());
    slices.push_back(prefetchSlice.getDefiningOp());
  }
  subViewOps.push_back(subviews);
  loadSliceOps.push_back(slices);
}

// Mirror MemDescSubsliceOp::verify() swizzling split checks before mutating IR.
bool canSubsliceMemDesc(ttg::MemDescType srcTy, unsigned splitDim,
                        int64_t sliceWidth) {
  if (srcTy.getRank() != 2 || splitDim >= 2 || sliceWidth <= 0 ||
      srcTy.getDimSize(splitDim) % sliceWidth != 0)
    return false;
  MLIRContext *ctx = srcTy.getContext();
  tt::LinearLayout ll;
  if (auto padded =
          dyn_cast<ttg::PaddedSharedEncodingAttr>(srcTy.getEncoding())) {
    if (padded.getRank() < srcTy.getRank())
      return false;
    ll = padded.getLinearComponent();
  } else {
    ll = ttg::toLinearLayout(srcTy);
  }
  auto kBlock = StringAttr::get(ctx, "block");
  if (ll.getInDimSize(kBlock) != 1)
    return false;
  auto llInv = ll.invert();
  auto kDim = StringAttr::get(ctx, "dim" + llvm::Twine(splitDim));
  SmallVector<std::pair<StringAttr, int32_t>> namedOffsets;
  for (auto d : tt::standardOutDimNames(ctx, srcTy.getRank()))
    namedOffsets.push_back({d, 0});
  for (int64_t dimSize = sliceWidth; dimSize < srcTy.getDimSize(splitDim);
       dimSize *= 2) {
    namedOffsets[splitDim] = {kDim, static_cast<int32_t>(dimSize)};
    if (!llvm::isPowerOf2_32(llInv.apply(namedOffsets)[0].second))
      return false;
  }
  return true;
}

// Split dot into 'numSlices' pieces. This is required by pingpong scheduling
// when it needs to schedule multiple dot clusters. Calls genLocalSlice to
// create corresponding local_load slices.
LogicalResult Pingponger::sliceDot(OpBuilder &builder, Location loc,
                                   tt::DotOp op, unsigned numSlices) {
  // Both original loads are erased. Neither may feed another user or
  // depend on a wait token that the sliced loads would drop.
  for (Value v : {op.getA(), op.getB()}) {
    auto load = v.getDefiningOp<ttg::LocalLoadOp>();
    if (!load || !llvm::is_contained(lLoadOps, load) || !v.hasOneUse() ||
        load->getNumOperands() != 1)
      return failure();
  }
  if (numSlices == 4) {
    // transformFourPPClusters emits dotSliceOps[0] (consuming op.getC())
    // before gLoadOps[1]. Reject if op.getC() is defined at/after gLoadOps[1]
    // or by one of the erased original local loads.
    if (Operation *cDef = op.getC().getDefiningOp()) {
      if (cDef->getBlock() == forOp.getBody() &&
          (!cDef->isBeforeInBlock(gLoadOps[1]) || cDef == lLoadOps[0] ||
           cDef == lLoadOps[1]))
        return failure();
    }
  }
  SmallVector<Operation *> order{lLoadOps[0], lLoadOps[1]};
  if (numSlices == 2)
    order.push_back(gLoadOps[0]);
  order.append({gLoadOps[1], lStoreOps[0], lStoreOps[1], op});
  if (failed(planMoves(gLoadOps[1], order, {lStoreOps[0], lStoreOps[1]})))
    return failure();
  auto typeB = op.getB().getType();
  auto shapeB = typeB.getShape();
  int64_t sliceWidth = shapeB[0] / numSlices;
  // Each slice must cover at least the smallest supported MFMA width, and both
  // shared-memory operand layouts must allow subview splitting along K.
  if (shapeB[0] % numSlices != 0 || sliceWidth < 16)
    return failure();
  auto loadA = op.getA().getDefiningOp<ttg::LocalLoadOp>();
  auto loadB = op.getB().getDefiningOp<ttg::LocalLoadOp>();
  if (!canSubsliceMemDesc(cast<ttg::MemDescType>(loadA.getSrc().getType()),
                          /*splitDim=*/1, sliceWidth) ||
      !canSubsliceMemDesc(cast<ttg::MemDescType>(loadB.getSrc().getType()),
                          /*splitDim=*/0, sliceWidth))
    return failure();
  genOffsetConstants(loc, builder, numSlices, sliceWidth);
  builder.setInsertionPointAfter(gLoadOps[0]);
  auto dotEncoding = op.getType().getEncoding();
  genLocalSlice(builder, op.getA(), dotEncoding, 0, numSlices, sliceWidth);
  genLocalSlice(builder, op.getB(), dotEncoding, 1, numSlices, sliceWidth);

  // Clone dots to consume all the slices
  Operation *prevDot = op;
  for (int i = 0; i < numSlices; i++) {
    IRMapping mapping;
    mapping.map(op.getA(), loadSliceOps[0][i]->getResult(0));
    mapping.map(op.getB(), loadSliceOps[1][i]->getResult(0));
    if (i > 0)
      mapping.map(op.getC(), prevDot->getResult(0));
    auto newOp = builder.clone(*op, mapping);
    prevDot = newOp;
    dotSliceOps.push_back(newOp);
  }
  op->replaceAllUsesWith(prevDot);
  op->erase();
  for (auto loads : lLoadOps)
    loads->erase();
  return success();
}

// Transform a loop into four Dot - Memory (ping - pong) clusters
// This transform is useful when the original dot tile is too large that there's
// not enough registers to hold data for a Dot cluster. This path slices the dot
// into four pieces and pair with four clusters of reordered memory operations.
// There are multiple guards at the boundary of each cluster.
// (1) sched.barrier : with mask0 to prevent compiler backed from reordering
//  instructions across the boundary
// (2) gpu.barrier : ensures asymmetric synchronization at each point
// (3) setprio (1->0) : in order to avoid incoming warp overtaking resource
//  while the other warp is actively using it.
//
// Here's overview of the instruction clusters
// mem0: global load A, local load A(1/4), local load B(1/4)
// dot0: dot A(1/4) * B(1/4)
// mem1: global load B, local load A(2/4), local load B(2/4)
// dot1: dot A(2/4) * B(2/4)
// mem2: local load A(3/4, 4/4), local load B(3/4, 4/4)
// dot2: dot A(3/4) * B(3/4)
// mem3: local store A and B
// dot3: dot A(4/4) * B(4/4)

LogicalResult Pingponger::transformFourPPClusters(OpBuilder &builder,
                                                  Location loc) {
  // First, slice local_loads and dot into 4 parts
  if (sliceDot(builder, loc, dotOps[0], 4).failed())
    return failure();
  builder.setInsertionPointAfter(gLoadOps[1]);
  // Reorder operations into four mem/dot clusters

  // mem0: global load A, local load A(1/4), local load B(1/4)
  // set insertion point at the last global_load where all the addresses are
  // ready to be used.
  updateOpInsertion(gLoadOps[1]);
  appendSlicedLoadAB(/*slice=*/0);
  appendClusterBarrier(builder, loc);

  // dot0 (1/4)
  appendOpWithPrio(builder, dotSliceOps[0], loc);
  appendClusterBarrier(builder, loc);

  // mem1: global load B, local load A(2/4), local load B(2/4)
  appendOp(gLoadOps[1]);
  appendSlicedLoadAB(/*slice=*/1);
  appendClusterBarrier(builder, loc);

  // dot1 (2/4)
  appendOpWithPrio(builder, dotSliceOps[1], loc);
  appendClusterBarrier(builder, loc);

  // mem2: local load A(3/4, 4/4), local load B(3/4, 4/4)
  appendSlicedLoadAB(/*slice=*/2);
  appendSlicedLoadAB(/*slice=*/3);
  appendClusterBarrier(builder, loc);

  // dot2 (3/4)
  appendOpWithPrio(builder, dotSliceOps[2], loc);
  appendClusterBarrier(builder, loc);

  // mem3: local store A and B
  // Matmul kernels may use the output of the dot product in another operation
  // before the local store (e.g. persistent matmul epilogue). To accommodate
  // such cases, we need to move the local store up in the loop.
  moveOpAndPredecessorsUpSameBlock(lStoreOps[0]);
  moveOpAndPredecessorsUpSameBlock(lStoreOps[1]);
  appendClusterBarrier(builder, loc);

  // dot3 (4/4)
  appendOpWithPrio(builder, dotSliceOps[3], loc);

  // Move the cluster barrier to the end of the main loop.
  // This helps ensure that with persistent GEMMs the epilogue
  // and prologue aren't grouped into the same long cluster.
  updateOpInsertion(lastInsertedOp->getBlock()->getTerminator());
  prependClusterBarrier(builder, loc);

  // Add a remark for user feedback
  dotSliceOps[0]->emitRemark()
      << "Performed four ping pong cluster transformation\n";
  return success();
}

// Transform a loop into two Dot - Memory (ping - pong) clusters
// This is useful for the medium sized tile which doesn't fit to either one/four
// cluster scheduling.
LogicalResult Pingponger::transformTwoPPClusters(OpBuilder &builder,
                                                 Location loc) {
  // First, slice local_loads and dot into 2 parts
  if (sliceDot(builder, loc, dotOps[0], 2).failed())
    return failure();
  builder.setInsertionPointAfter(gLoadOps[1]);
  // Reorder operations into two mem/dot clusters

  // Memory cluster #0
  // interleave local_loads and global_loads to minimize the stalling
  // cycles, sched.barrier prevents backend from canceling the interleaved order
  updateOpInsertion(gLoadOps[1]);
  appendSlicedLoadAB(/*slice=*/0);
  appendOp(ROCDL::SchedBarrier::create(builder, loc, 0));
  appendOp(gLoadOps[0]);
  appendOp(ROCDL::SchedBarrier::create(builder, loc, 0));
  appendSlicedLoadAB(/*slice=*/1);
  appendOp(ROCDL::SchedBarrier::create(builder, loc, 0));
  appendOp(gLoadOps[1]);
  // The first cluster just fits into the two cluster pingpong and cannot
  // include wait of the local_load inserted by the gpu.barrier, using s.barrier
  // instead. backend will schedule the local memory fences later in the dot0
  // cluster.
  appendOp(ROCDL::SBarrierOp::create(builder, loc));
  appendOp(ROCDL::SchedBarrier::create(builder, loc, 0));

  // dot0 (1/2)
  appendOpWithPrio(builder, dotSliceOps[0], loc);
  appendClusterBarrier(builder, loc);

  // mem1: local store A and B
  // Matmul kernels may use the output of the dot product in another operation
  // before the local store (e.g. persistent matmul epilogue). To accommodate
  // such cases, we need to move the local store up in the loop.
  moveOpAndPredecessorsUpSameBlock(lStoreOps[0]);
  moveOpAndPredecessorsUpSameBlock(lStoreOps[1]);
  appendClusterBarrier(builder, loc);

  // dot1 (2/2)
  appendOpWithPrio(builder, dotSliceOps[1], loc);

  // Move the cluster barrier to the end of the main loop.
  // This helps ensure that with persistent GEMMs the epilogue
  // and prologue aren't grouped into the same long cluster.
  updateOpInsertion(lastInsertedOp->getBlock()->getTerminator());
  prependClusterBarrier(builder, loc);

  // Add a remark for user feedback
  dotSliceOps[0]->emitRemark()
      << "Performed two ping pong cluster transformation\n";
  return success();
}

// This transform schedules instructions into two clusters, the first cluster
// with async copy only and the second cluster with all the other ops. This
// requires additional second step in lowering mfma to llvm that splits dot into
// two groups of mfmas, so ds_read instructions can only reside together with
// the first mfma group.
LogicalResult Pingponger::transformTwoClusterWithAsyncAndAll(OpBuilder &builder,
                                                             Location loc) {
  if (asyncCopyOps.empty() || asyncCommitOps.empty() ||
      asyncWaitOps.size() != 1 || hasCrossWarpSyncOp(forOp, {asyncWaitOps[0]}))
    return failure();
  SmallVector<Operation *> order(asyncCommitOps.begin(), asyncCommitOps.end());
  llvm::append_range(order, gLoadOps);
  if (failed(planMoves(asyncWaitOps[0], order)))
    return failure();
  builder.setInsertionPointAfter(asyncWaitOps[0]);
  updateOpInsertion(asyncWaitOps[0]);

  // mem cluster contains async_copies and tt.load if LDS bypassed.
  for (auto cop : asyncCommitOps)
    moveOpAndPredecessorsUpSameBlock(cop);
  for (auto glop : gLoadOps)
    moveOpAndPredecessorsUpSameBlock(glop);

  appendOp(ROCDL::SchedBarrier::create(builder, loc, 0));
  appendOp(ROCDL::SBarrierOp::create(builder, loc));
  appendOp(ROCDL::SchedBarrier::create(builder, loc, 0));

  // all other ops are placed in the second cluster
  // set unit attr, so it can trigger the second step in the ttg to llvm
  // lowering pass.
  scaledDotOps[0]->setAttr("pingpong_2step", builder.getUnitAttr());

  return success();
}

// The other warp group may read this cluster's previous copies before its
// next wait. Include the corresponding loop-carried commit tokens here.
LogicalResult Pingponger::waitForOwnPreviousAsyncGroups(
    ArrayRef<Operation *> memoryClusterStarts) {
  SmallVector<std::pair<ttg::AsyncWaitOp, Value>> pending;
  for (size_t idx = 0; idx < memoryClusterStarts.size(); ++idx) {
    Operation *start = memoryClusterStarts[idx];
    auto waitOp = dyn_cast_or_null<ttg::AsyncWaitOp>(start);
    // Tokens override the count. Zero already waits for every group.
    if (waitOp && waitOp->getNumOperands() == 0) {
      if (waitOp.getNum() != 0)
        return failure();
      continue;
    }
    auto recordCommit = [&](Operation *op, bool prefixBeforeDot0) {
      auto commit = dyn_cast<ttg::AsyncCommitGroupOp>(op);
      if (!commit)
        return success();
      if (!waitOp)
        return failure();
      if (prefixBeforeDot0) {
        // Pre-dot0 commits run in the current iteration before waitOp.
        pending.emplace_back(waitOp, commit.getAsyncToken());
        return success();
      }
      bool carried = false;
      for (OpOperand &use : commit.getAsyncToken().getUses()) {
        auto yield = dyn_cast<scf::YieldOp>(use.getOwner());
        if (!yield || yield->getParentOp() != forOp)
          continue;
        carried = true;
        pending.emplace_back(waitOp,
                             forOp.getRegionIterArg(use.getOperandNumber()));
      }
      return success(carried);
    };
    for (Operation *op = start ? start->getNextNode() : nullptr;
         op && !op->hasTrait<OpTrait::IsTerminator>() && !isa<tt::DotOp>(op);
         op = op->getNextNode()) {
      if (failed(recordCommit(op, /*prefixBeforeDot0=*/false)))
        return failure();
    }
    if (idx == 1) {
      // Ops before dotOps[0] sit in M1 across the loop backedge.
      for (Operation &op : *forOp.getBody()) {
        if (&op == dotOps[0])
          break;
        if (failed(recordCommit(&op, /*prefixBeforeDot0=*/true)))
          return failure();
      }
    }
  }
  for (auto [wait, token] : pending)
    if (!llvm::is_contained(wait.getAsyncToken(), token))
      wait.getAsyncTokenMutable().append(token);
  return success();
}

// For ChainedDots with num_stage==4 the pipeliner already places ops in the
// correct order to allow for efficient pingpong. The loop contains 2 pairs of
// compute and memory clusters so we only have to place barriers/sched.barriers
// at the bounaries and give higher priority to memory clusters.
// See ScheduleLoops.cpp:ChainedDotSchedule for details about the schedule.
//
// Notes
//
// 1. Memory Cluster Priority
// --------------------------
// We assign higher priority to the memory cluster than the compute cluster.
//
// Priority determines which warp issues its next instruction when two warps on
// the same execution unit both have ready instructions of the same type. In
// FAv3, we expect two warps to co-execute — one running the compute cluster,
// and the other running the memory cluster. Both clusters contain `v_xxx`
// (VALU) instructions.
//
// If the compute cluster has higher priority, then its warp will monopolize the
// issue slots for all `v_xxx` instructions, forcing the memory-cluster warp to
// wait. This eliminates the overlap between compute and memory phases — exactly
// what ping-pong scheduling is meant to achieve.
//
// By assigning *higher priority* to the memory cluster, we ensure that the warp
// executing memory instructions can always issue its `v_xxx` operations (for
// address updates) even when another warp is busy in the compute cluster. This
// allows true overlap of memory and compute activity.
//
// This choice does not significantly stall the compute-cluster warp, since the
// memory cluster only contains a few `v_xxx` instructions and its memory ops
// can still co-issue with VALU instructions in the compute cluster.
//
// Note: We currently need this priority scheme because the memory cluster
// contains `v_xxx` instructions for address updates. Ongoing optimizations aim
// to either remove these instructions or move them into the compute cluster,
// which would make this priority adjustment unnecessary.
//
//
// 2. Placement of `s_xxx` Instructions in the Memory Cluster
// ----------------------------------------------------------
// We place scalar (`s_xxx`) instructions in the memory cluster rather than the
// compute cluster.
//
// The reason is that `s_xxx` and `v_xxx` instructions can only co-issue when
// they come from *different warps*. Since compute clusters are dominated by
// VALU instructions, placing `s_xxx` in the memory cluster maximizes co-issue
// opportunities — the scalar instructions from one warp can execute
// concurrently with the VALU instructions from another warp.
//
// Typical `s_xxx` instructions include:
//   - Control flow: `s_cbranch`
//   - Priority control: `s_setprio`
//   - Synchronization and dependency: `s_waitcnt`
//
// These are usually inserted near `s_barrier` boundaries, and the current
// implementation carefully places them to ensure they belong to the memory
// cluster, improving overall overlap and utilization.
//
//
// 3. Placement of `s_waitcnt lgkmcnt(0)`
// --------------------------------------
// We place `s_waitcnt lgkmcnt(0)` at the *end* of the memory cluster to ensure
// that all shared-memory load (`ds_read`) instructions have completed before
// entering the compute cluster.
//
// This placement prevents the LLVM backend from inserting additional
// `s_waitcnt lgkmcnt()` instructions inside the compute cluster based on
// inferred dependencies between `mfma` and `ds_read` operations.
//
// This approach is consistent with the previous design goal: to eliminate all
// `s_xxx` instructions from the compute cluster so it can run uninterrupted
// MFMA and VALU operations. Keeping `s_waitcnt lgkmcnt(0)` at the cluster
// boundary enforces data dependency correctness while preserving the clean
// separation between memory and compute phases.
LogicalResult Pingponger::transformChainedDotSchedule(OpBuilder &builder,
                                                      Location loc) {
  assert(dotOps.size() == 2);

  // Memory clusters start with either ttg.async_wait or ttg.local_store
  auto findNextMemoryCluster = [](Operation *op) {
    while (op && !llvm::isa<ttg::AsyncWaitOp, ttg::LocalStoreOp>(op)) {
      op = op->getNextNode();
    }
    return op;
  };

  std::array memoryClusterStartOps = {findNextMemoryCluster(dotOps[0]),
                                      findNextMemoryCluster(dotOps[1])};

  if (llvm::is_contained(memoryClusterStartOps, nullptr) ||
      !dotOps[0]->isBeforeInBlock(memoryClusterStartOps[0]) ||
      !memoryClusterStartOps[0]->isBeforeInBlock(dotOps[1]) ||
      !dotOps[1]->isBeforeInBlock(memoryClusterStartOps[1])) {
    LDBG("ChainedDot pingpong requires memory operations in both memory "
         "clusters");
    return failure();
  }

  // On gfx936 UpdateAsyncWaitCount may replace non-buffer copies and waits
  // with synchronous stores and extra local barriers.
  // Bail out before mutating the loop when asymmetric sync cannot be applied
  // safely so non-pingpongable loops do not pay extra CTA barriers /
  // lgkmcnt(0).
  bool canAddAsymmetricSync =
      numWarps >= 2 && numWarps % 2 == 0 &&
      !(isGfx936 && !asyncCopyOps.empty()) &&
      !hasCrossWarpSyncOp(
          forOp, {memoryClusterStartOps[0], memoryClusterStartOps[1]}) &&
      hasSafeChainedDotSharedMemSchedule(forOp, dotOps, memoryClusterStartOps);
  if (!canAddAsymmetricSync ||
      failed(waitForOwnPreviousAsyncGroups(memoryClusterStartOps)))
    return failure();

  builder.setInsertionPointToStart(forOp.getBody());
  // ComputeCluster 1
  updateOpInsertion(dotOps[0]);
  prependOp(ROCDL::SBarrierOp::create(builder, loc), false);
  prependOp(ROCDL::SchedBarrier::create(builder, loc, 0), false);

  // MemoryCluster 1
  updateOpInsertion(memoryClusterStartOps[0]);
  prependOp(ROCDL::SchedBarrier::create(builder, loc, 0), false);
  if (llvm::isa<ttg::AsyncWaitOp>(memoryClusterStartOps[0])) {
    // Only append a sched barrier because membar adds a barrier after asyncwait
    appendOp(ROCDL::SchedBarrier::create(builder, loc, 0));
  } else {
    prependOp(gpu::BarrierOp::create(builder, loc), false);
  }
  // Ideally we want the memory cluster to start with
  //
  // s_barrier
  // s_waitcnt vmcnt(x) lgkmcnt(0)
  // s_setprio 1
  //
  // However, the membar pass will put s_waitcnt before s_barrier.
  // But we can at least put s_setprio in the memory cluster.
  prependOp(ROCDL::SetPrioOp::create(builder, loc, highPriority), false);

  // ComputeCluster 2
  // We want the 2nd compute cluster to start with
  //
  // s_setprio 0
  // s_waitcnt lgkmcnt(0)
  // s_barrier
  //
  // Check note 2 and 3 for details.
  updateOpInsertion(dotOps[1]);
  prependOp(ROCDL::SchedBarrier::create(builder, loc, 0), false);
  prependOp(ROCDL::SetPrioOp::create(builder, loc, lowPriority), false);
  auto dsAttr = builder.getI32IntegerAttr(0);
  prependOp(tt::hcugpu::MemoryCounterWaitOp::create(
                builder, loc, /* load= */ nullptr, /* store= */ nullptr,
                /* ds= */ dsAttr),
            false);
  prependOp(ROCDL::SBarrierOp::create(builder, loc), false);
  prependOp(ROCDL::SchedBarrier::create(builder, loc, 0), false);

  // MemoryCluster2
  updateOpInsertion(memoryClusterStartOps[1]);
  prependOp(ROCDL::SchedBarrier::create(builder, loc, 0), false);
  if (llvm::isa<ttg::AsyncWaitOp>(memoryClusterStartOps[1])) {
    // Only append a sched barrier because membar adds a barrier after asyncwait
    appendOp(ROCDL::SchedBarrier::create(builder, loc, 0));
  } else {
    prependOp(gpu::BarrierOp::create(builder, loc), false);
  }
  prependOp(ROCDL::SetPrioOp::create(builder, loc, highPriority), false);

  // We want the loop to end with the following s.t. s_xxx instructions
  // stays in the memory cluster.
  //
  // s_setprio 0
  // s_waitcnt lgkmcnt(0)
  // s_cbranch
  // s_barrier
  //
  // Note that we don't insert s_barrier at the end of the loop, since
  // the llvm backend may schedule the s_xxx instructions used for
  // loop induction variables after the s_barrier and effectively put
  // them into the compute cluster. Instead, we insert s_barrier
  // at the beginning of the loop.
  updateOpInsertion(lastInsertedOp->getBlock()->getTerminator());
  prependOp(ROCDL::SchedBarrier::create(builder, loc, 0), false);
  prependOp(ROCDL::SetPrioOp::create(builder, loc, lowPriority), false);
  prependOp(tt::hcugpu::MemoryCounterWaitOp::create(
                builder, loc, /* load= */ nullptr, /* store= */ nullptr,
                /* ds= */ dsAttr),
            false);

  addAsymmetricSyncToLoop(builder, loc);
  return success();
}

// This pingpong variant tries to construct one memory cluster and one
// dot cluster. Instead of slice the tile, it is supposed to use half
// sized tile_K and use num_stages=3 to prefetch and hide the buffer
// loading cycles. Suitable for large LDS using async copy.
LogicalResult
Pingponger::transformTwoClusterWithLocalLoadAndAll(OpBuilder &builder,
                                                   Location loc) {
  if (asyncCopyOps.size() != 2 || asyncCommitOps.size() != 2 ||
      asyncWaitOps.empty() || lLoadOps.size() != 2)
    return failure();
  DenseSet<Operation *> allowedAsyncWaits(asyncWaitOps.begin(),
                                          asyncWaitOps.end());
  if (hasCrossWarpSyncOp(forOp, allowedAsyncWaits))
    return failure();
  Operation *gLoadRhs = asyncCopyOps[1];
  SmallVector<Operation *> order{lLoadOps[0], lLoadOps[1], asyncCopyOps[0],
                                 asyncCommitOps[0]};
  llvm::append_range(order, asyncWaitOps);
  order.append({asyncCopyOps[1], asyncCommitOps[1], dotOps[0]});
  if (failed(planMoves(gLoadRhs, order, {lLoadOps[0], lLoadOps[1]})))
    return failure();
  // The op following the second copy can be erased while merging waits.
  builder.setInsertionPoint(forOp.getBody()->getTerminator());
  updateOpInsertion(gLoadRhs);

  // Combine asyncWaitOps.
  // FIXME: This can be done in the ScheduleLoops pass but currently there's a
  // know issue with combineRedundantWaitOps that produces incorrect IR. Can be
  // removed once the issue is fixed.
  auto newAsyncWaitOp = asyncWaitOps[0];
  if (asyncWaitOps.size() > 1) {
    SmallVector<Value> tokens;
    bool countOnly = newAsyncWaitOp->getNumOperands() == 0;
    for (auto asyncWaitOp : asyncWaitOps) {
      if ((asyncWaitOp->getNumOperands() == 0) != countOnly ||
          (countOnly && asyncWaitOp.getNum() != 0))
        return failure();
      for (auto token : asyncWaitOp.getAsyncToken()) {
        // Merging dependent waits would make the new wait consume itself.
        if (auto wait = token.getDefiningOp<ttg::AsyncWaitOp>();
            wait && wait->getBlock() == forOp.getBody())
          return failure();
        tokens.push_back(token);
      }
    }
    newAsyncWaitOp = ttg::AsyncWaitOp::create(builder, loc, tokens, 0);
    for (auto asyncWaitOp : asyncWaitOps) {
      asyncWaitOp.getResult().replaceAllUsesWith(newAsyncWaitOp.getResult());
      asyncWaitOp->erase();
    }
  }
  assert(newAsyncWaitOp != nullptr);

  moveOpAndPredecessorsUpSameBlock(lLoadOps[0]);
  moveOpAndPredecessorsUpSameBlock(lLoadOps[1]);
  appendOp(ROCDL::SchedBarrier::create(builder, loc, 0));

  appendOp(asyncCopyOps[0]);
  appendOp(asyncCommitOps[0]);

  // The last point we need to guarantee async_copy has been completed.
  // w0 : local_load 0 - Dot 0                 - local_load 1
  // w1 :              - local_load 0 (*wait 1)- Dot 0
  appendOp(ROCDL::SchedBarrier::create(builder, loc, 0));
  appendOp(newAsyncWaitOp);
  appendOp(ROCDL::SchedBarrier::create(builder, loc, 0));

  // Give hint to backend so it can interleave instructions better.
  // This tries to interleave 3 SALU instructions per each MFMA
  appendOp(ROCDL::SchedGroupBarrier::create(builder, loc, 8, 1, 0));
  appendOp(ROCDL::SchedGroupBarrier::create(builder, loc, 4, 3, 0));
  appendOp(ROCDL::SchedGroupBarrier::create(builder, loc, 8, 1, 0));
  appendOp(ROCDL::SchedGroupBarrier::create(builder, loc, 4, 3, 0));
  appendOp(ROCDL::SchedGroupBarrier::create(builder, loc, 8, 1, 0));

  appendOp(asyncCopyOps[1]);
  appendOp(asyncCommitOps[1]);
  appendOp(dotOps[0]);

  appendOp(ROCDL::SchedBarrier::create(builder, loc, 0));
  appendOp(ROCDL::SBarrierOp::create(builder, loc));
  appendOp(ROCDL::SchedBarrier::create(builder, loc, 0));

  return success();
}

// This function wraps forOp with cond_barrier. First, hold half of the warps
// (warpHigh) in a block before the loop so the barriers in the loop synchronize
// warps at the different point per the warp groups. After the loop, hold
// proceeding warps (warpLow) by calling cond_barrier on them.
void Pingponger::addAsymmetricSyncToLoop(OpBuilder &builder, Location loc) {
  builder.setInsertionPointAfter(forOp);
  // Set barrier before starting the loop. This resolves any remaining required
  // synchronization before beginning the specialized asymmetric
  // synchronization.
  auto preBarrier = gpu::BarrierOp::create(builder, loc);
  preBarrier->moveBefore(forOp);
  builder.setInsertionPointAfter(preBarrier);

  // Insert condbarrier::second_half before starting the loop
  assert(numWarps >= 2 && (numWarps % 2 == 0) &&
         "asymmetric sync requires an even number of warps >= 2");
  int32_t halfThreads = (numWarps * threadsPerWarp) / 2;
  auto i32ty = builder.getIntegerType(32);
  auto workIDX = ROCDL::ThreadIdXOp::create(builder, loc, i32ty);
  auto constZero = arith::ConstantIntOp::create(builder, loc, 0, 32);
  auto constHalfThreads =
      arith::ConstantIntOp::create(builder, loc, halfThreads, 32);
  auto warpIDX =
      arith::DivSIOp::create(builder, loc, workIDX, constHalfThreads);
  auto warpLow = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::eq,
                                       warpIDX, constZero);
  auto warpHigh = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ne,
                                        warpIDX, constZero);
  auto condBarrierHigh =
      tt::hcugpu::CondBarrierOp::create(builder, loc, warpHigh);

  // Insert condbarrier::first_half after the end of the loop
  builder.setInsertionPointAfter(forOp);
  auto condBarrierLow =
      tt::hcugpu::CondBarrierOp::create(builder, loc, warpLow);
}

void Pingponger::getDotPingponged() {
  if (numStages <= 1) {
    LDBG("Pingpong pass expect a loop transformed by pipeliner that prefetches "
         "memory and reduces dependencies among the operations in the same "
         "iteration.");
    return;
  }

  OpBuilder builder(forOp);
  Location loc = forOp.getLoc();

  forOp->walk([&](Operation *op) {
    llvm::TypeSwitch<Operation *>(op)
        .Case<tt::LoadOp>([&](auto gLoadOp) { gLoadOps.push_back(gLoadOp); })
        .Case<ttg::AsyncCopyGlobalToLocalOp>(
            [&](auto asyncCopyOp) { asyncCopyOps.push_back(asyncCopyOp); })
        .Case<ttg::LocalLoadOp>([&](auto lLoad) {
          // This scheduling doesn't help hiding intra-warp latency. So, we only
          // collect local_load ops that are software pipelined, which means
          // their source is from loop carried values
          auto src = lLoad.getSrc();
          if (auto arg = mlir::dyn_cast<BlockArgument>(src))
            if (arg.getOwner() == forOp.getBody() &&
                arg.getArgNumber() >= forOp.getNumInductionVars())
              lLoadOps.push_back(lLoad);
        })
        .Case<ttg::LocalStoreOp>(
            [&](auto lStore) { lStoreOps.push_back(lStore); })
        .Case<tt::DotOp>(
            [&](auto pingpongDot) { dotOps.push_back(pingpongDot); })
        .Case<tt::DotScaledOp>(
            [&](auto pingpongDot) { scaledDotOps.push_back(pingpongDot); })
        .Case<ttg::AsyncCommitGroupOp>([&](auto asyncCommitGroupOp) {
          asyncCommitOps.push_back(asyncCommitGroupOp);
        })
        .Case<ttg::AsyncWaitOp>(
            [&](auto asyncOp) { asyncWaitOps.push_back(asyncOp); });
  });

  // Currently, pingpong scheduling is known as helpful under limited condition.
  // Individual conditions are checked while collecting each operation such as
  // software pipelining and dot rank=2. Also only accept the for-loop with
  // supported combination of operations because this transformation is very
  // tightly scheduling the latencies.

  int64_t numOfDotLikeOps = scaledDotOps.size() + dotOps.size();

  if (numOfDotLikeOps < 1 || numOfDotLikeOps > 2) {
    LDBG("Only handle one or two dotlike ops");
    return;
  }

  if (numOfDotLikeOps == 2) {
    if (numStages != 4 || dotOps.size() != 2)
      return;
    if (dotOps[0]->getBlock() != forOp.getBody() ||
        dotOps[1]->getBlock() != forOp.getBody())
      return;

    if (transformChainedDotSchedule(builder, loc).failed()) {
      LDBG("Encountered failure when trying the ChainedDot ping pong "
           "cluster transformation");
      return;
    }
    return;
  }

  // gfx936 has only one CTA per CU for eight-warp tiles and does not benefit
  // from intra-CTA single-dot ping-pong (sync sliced clusters regress on 64
  // KiB LDS and async copies may fall back to sync barriers).
  bool skipSingleDotNw8PP = isGfx936 && numWarps == 8;
  if (skipSingleDotNw8PP)
    return;

  auto direct = [&](Operation *op) {
    return op->getBlock() == forOp.getBody();
  };
  auto supportedDot = [&](auto dot) {
    return direct(dot) && dot.getType().getRank() == 2 &&
           dot.getA().getType().getRank() == 2 &&
           dot.getB().getType().getRank() == 2;
  };
  auto directMemoryOps = [&] {
    return llvm::all_of(gLoadOps, direct) && llvm::all_of(lLoadOps, direct) &&
           llvm::all_of(lStoreOps, direct) &&
           llvm::all_of(asyncCopyOps, direct) &&
           llvm::all_of(asyncCommitOps, direct) &&
           llvm::all_of(asyncWaitOps, direct);
  };
  useAsyncCopy = !asyncCopyOps.empty();
  if (!llvm::all_of(dotOps, supportedDot) ||
      !llvm::all_of(scaledDotOps, supportedDot) ||
      (useAsyncCopy && (!directMemoryOps() || !lStoreOps.empty() ||
                        !hasSafeAsyncSharedMemSchedule(forOp, asyncCopyOps))) ||
      llvm::any_of(gLoadOps,
                   [](tt::LoadOp op) { return op.getIsVolatile(); }) ||
      llvm::any_of(asyncCopyOps, [](ttg::AsyncCopyGlobalToLocalOp op) {
        return op.getIsVolatile();
      }))
    return;

  int64_t gloadSize = useAsyncCopy ? asyncCopyOps.size() : gLoadOps.size();
  int64_t dotSize =
      scaledDotOps.size() > 0 ? scaledDotOps.size() : dotOps.size();
  if ((gloadSize < 2 || lLoadOps.size() < 2 || dotSize != 1)) {
    std::stringstream message;
    message << "Unable to match ping pong scheduling pattern. Details: "
            << gloadSize << " global loads, " << lLoadOps.size()
            << " local loads, " << dotSize << " dot products";
    LDBG(message.str());
    return;
  }

  // dot_scaled case

  if (scaledDotOps.size() == 1 && numWarps == 8 && numStages == 2 &&
      asyncCopyOps.size() > 0) {
    auto scaledDotType = scaledDotOps[0].getType();
    auto scaledDotShape = scaledDotType.getShape();
    auto aType = scaledDotOps[0].getA().getType();
    auto elemWidth = aType.getElementTypeBitWidth();

    // MxN = 256x256
    if (scaledDotShape[0] == 256 && scaledDotShape[1] == 256 &&
        elemWidth == 8) {
      if (transformTwoClusterWithAsyncAndAll(builder, scaledDotOps[0]->getLoc())
              .failed()) {
        LDBG("Encountered failure when trying to execute the"
             "TwoClusterWithAsyncAndAll transformation");
        return;
      }
      addAsymmetricSyncToLoop(builder, loc);
    }
    return;
  } else if (scaledDotOps.size() == 1)
    return;

  // dot case

  // Determine if we have a persistent GEMM. This will decide how we interpret
  // any memory operations that we find in conditionals.
  auto assumeNotTaken = isPersistentGemm(dotOps.size());
  // Compute tile size, kWidth, and mfma type.
  auto dotType = dotOps[0].getType();
  auto dotShape = dotType.getShape();
  auto aType = dotOps[0].getA().getType();
  auto aShape = aType.getShape();
  auto elemWidth = aType.getElementTypeBitWidth();
  int64_t tileSize = dotShape[0] * dotShape[1] * aShape[1] * elemWidth;

  const int64_t minTile = 262144;      // e.g. 32x128x64x16bit
  const int64_t smallTile = 16777216;  // e.g. 128x128x64x16bit
  const int64_t mediumTile = 33554432; // smallTile x 2
  const int64_t largeTile = 67108864;  // e.g. 256x256x64x16bit

  auto encoding = cast<RankedTensorType>(aType).getEncoding();
  auto srcEncoding = dyn_cast_or_null<ttg::DotOperandEncodingAttr>(encoding);
  if (!srcEncoding) {
    LDBG("Encountered non-DotOperand layout");
    return;
  }
  kWidth = srcEncoding.getKWidth();
  // A dot not lowered to MFMA (e.g., FMA fallback) has no MFMA parent layout.
  auto mfmaEncoding =
      dyn_cast<ttg::AMDMfmaEncodingAttr>(srcEncoding.getParent());
  if (!mfmaEncoding) {
    LDBG("Encountered non-MFMA layout");
    return;
  }
  auto intShape = mfmaEncoding.getInstrShape();

  if (useAsyncCopy) {
    if (numWarps != 8) {
      LDBG("Currently only support num_warp=8 for async PP");
      return;
    }
    if (numStages > 2 && dotShape[0] > 64 && dotShape[1] > 64 &&
        (elemWidth == 16 || elemWidth == 8)) {
      if (transformTwoClusterWithLocalLoadAndAll(builder, loc).failed()) {
        LDBG("Encountered failure when trying to execute the "
             "TwoClusterWithLocalLoadAndAll transformation");
        return;
      }
      addAsymmetricSyncToLoop(builder, loc);
    }
    return;
  }
  // The existing code depends on the loads being targeted being safe to move,
  // which will not hold if we do not properly have a GEMM. As a result, we
  // filter the associated load operations to only those that are associated
  // // with the GEMM.
  DenseSet<tt::LoadOp> dotGlobalLoads;
  DenseSet<ttg::LocalLoadOp> dotLocalLoads;
  DenseSet<ttg::LocalStoreOp> dotLocalStores;
  determineDotMemoryOps(dotOps[0], dotGlobalLoads, dotLocalLoads,
                        dotLocalStores);

  // Prune Memory operations that may be moved to only those involved in dot
  // computation. To understand the "cluster assumptions" we also estimate
  // the impact of any additional loads/stores.
  auto gLoadIt = std::stable_partition(
      gLoadOps.begin(), gLoadOps.end(),
      [&dotGlobalLoads](tt::LoadOp op) { return dotGlobalLoads.contains(op); });
  auto lLoadIt = std::stable_partition(lLoadOps.begin(), lLoadOps.end(),
                                       [&dotLocalLoads](ttg::LocalLoadOp op) {
                                         return dotLocalLoads.contains(op);
                                       });
  auto lStoreIt =
      std::stable_partition(lStoreOps.begin(), lStoreOps.end(),
                            [&dotLocalStores](ttg::LocalStoreOp op) {
                              return dotLocalStores.contains(op);
                            });
  if (estimateNonDotMemoryImpact<tt::LoadOp>(gLoadIt, gLoadOps.end(),
                                             assumeNotTaken) != 0) {
    std::stringstream message;
    message << "Unable to match ping pong scheduling pattern. Details: "
            << "Non-dot global loads found in non-persistent GEMM";
    LDBG(message.str());
    return;
  }
  if (estimateNonDotMemoryImpact<ttg::LocalLoadOp>(lLoadIt, lLoadOps.end(),
                                                   assumeNotTaken) != 0) {
    std::stringstream message;
    message << "Unable to match ping pong scheduling pattern. Details: "
            << "Non-dot local loads found in non-persistent GEMM";
    LDBG(message.str());
    return;
  }
  if (estimateNonDotMemoryImpact<ttg::LocalStoreOp>(lStoreIt, lStoreOps.end(),
                                                    assumeNotTaken) != 0) {
    std::stringstream message;
    message << "Unable to match ping pong scheduling pattern. Details: "
            << "Non-dot local stores found in non-persistent GEMM";
    LDBG(message.str());
    return;
  }

  // Remove non-dot memory operations.
  gLoadOps.erase(gLoadIt, gLoadOps.end());
  lLoadOps.erase(lLoadIt, lLoadOps.end());
  lStoreOps.erase(lStoreIt, lStoreOps.end());
  // All PingPong Scheduler assumes there are 2 movable global loads and 2
  // movable local loads.
  if (gLoadOps.size() != 2 || lLoadOps.size() != 2 || !directMemoryOps()) {
    std::stringstream message;
    message << "Unable to match ping pong slicing pattern. Details: "
            << gLoadOps.size() << " global loads in dot computation, "
            << lLoadOps.size() << " local loads in dot computation";
    LDBG(message.str());
    return;
  }

  // Pingpong scheduling tries to form two different types of the instruction
  // clusters, i.e., Dot clusters and Memory clusters. While each SIMD has
  // two concurrent warps, both warps can execute a different type of
  // instruction cluster in parallel. Here are currently available patterns,
  // more patterns could be added later.
  //
  // (1) One Dot-Memory (ping-pong) cluster
  //  :Ideal to support small tile size e.g., 128x128x64_FP16. Where amount
  //   of the data used per each iteration is small enough and not causing
  //   local_load waiting or register spilling. Currently used for numWarps=4
  //   case where SIMD can hold two warps from different blocks.
  //
  // (2) Four Dot-Memory (ping-pongx4) clusters
  //  :Useful for the larger tile size e.g., 256x256x64_FP16. Clustering
  //   the Dot instruction (mfma) all together without fetching data requires
  //   GPU to hold all the data for the calculation. Such large tile size
  //   exceeds the amount of register GPU has so, we need to split the dot
  //   into several pieces.
  //
  // (3) Two Dot-Memory (ping-pongx2) clusters
  //  :Covers medium sized tile e.g., 256x128x64_FP16. Different tile size may
  //  require different scheduling pattern because the loop consists of
  //  different amount of memory transfer and dot operation. This scheduling
  //  support the tile sizes not supported by above two methods.
  //
  // N.B., Tile size smaller than 128x128x64_FP16 is likely not compute-bound
  // that pingpong scheduling doesn't help much.

  // For any numStages >= 2, four warps use inter-block ping-pong without
  // asymmetric synchronization.
  if (numWarps == 4) {
    // Transform a loop with small tile size.
    // We've observed that this small tile size spent almost equivalent cycle
    // times for issuing the memory operations and issuing dot operations,
    // smaller tile sizes are not likely to get any advantage from current dot
    // centric pingpong scheduling.
    if (tileSize <= smallTile && tileSize >= minTile &&
        failed(transformOnePPClusters(builder, loc)))
      LDBG("Unsafe single-cluster memory reordering");
    // numWarps=4 doesn't need asymmetric sync, return.
    return;
  } else if (numWarps == 8 && numStages == 2) {
    if (hasCrossWarpSyncOp(forOp))
      return;
    // Pingpong between warps from the same block
    if (lStoreOps.size() != 2) {
      std::stringstream message;
      message << "Unable to match ping pong slicing pattern. Details: "
              << lStoreOps.size() << " local stores in dot computation ";
      LDBG(message.str());
      return;
    }
    // Transform a loop where the tile size requires dots to be sliced
    if (tileSize == mediumTile) {
      if (transformTwoPPClusters(builder, dotOps[0]->getLoc()).failed()) {
        LDBG("Encountered failure when trying to execute the two ping pong "
             "cluster transformation");
        return;
      }
    } else if (tileSize >= largeTile) {
      // Avoid known register spilling. i.e., mfma16x16x16 & largetile & kpack>1
      if (intShape[0] == 16 && intShape[1] == 16 && kWidth == 8) {
        LDBG("Reached known register spilling case, skip pingpong scheduling");
        return;
      }
      if (transformFourPPClusters(builder, dotOps[0]->getLoc()).failed()) {
        LDBG("Encountered failure when trying to execute the four ping pong "
             "cluster transformation");
        return;
      }
    } else
      return;

    // Let half of the warps start the loop first and the others follow later
    // but in the synchronized way. This can be accomplished by calling
    // cond_barrier for the second half before the beginning of the loop so they
    // can wait until the first half hit the first barrier in the loop. Also
    // need to call cond_barrier for the first_half after exiting the loop, so
    // all warps can converge again.
    addAsymmetricSyncToLoop(builder, loc);
  }
}

} // anonymous namespace

struct TritonHCUGPUBlockPingpongPass
    : impl::TritonHCUGPUBlockPingpongBase<TritonHCUGPUBlockPingpongPass> {
  using Base::Base;

  void runOnOperation() override {
    ModuleOp m = getOperation();
    int32_t threadsPerWarp = ttg::TritonGPUDialect::getThreadsPerWarp(m);
    auto arch = getHCUArch(m);
    bool isGfx936 = arch && arch->split(':').first == "gfx936";
    for (auto funcOp : m.getOps<tt::FuncOp>()) {
      funcOp.walk([&](scf::ForOp forOp) {
        int32_t loopNumStages = tt::getNumStagesOrDefault(forOp, numStages);
        Pingponger pingponger(forOp, ttg::lookupNumWarps(forOp), threadsPerWarp,
                              loopNumStages, isGfx936);
        pingponger.getDotPingponged();
      });
    }
  }
};

} // namespace mlir
