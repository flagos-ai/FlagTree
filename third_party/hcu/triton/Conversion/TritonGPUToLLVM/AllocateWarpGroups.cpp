#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "triton/Conversion/TritonGPUToLLVM/Passes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir::triton::gpu {
#define GEN_PASS_DEF_HCUPRESERVEWSBARRIERS
#define GEN_PASS_DEF_TRITONGPUALLOCATEWARPGROUPS
#include "triton/Conversion/TritonGPUToLLVM/Passes.h.inc"
} // namespace mlir::triton::gpu

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;

// Given a `ttg.warp_specialize` with a certain number of existing warps, pad it
// with extra warps until it has the same number of full warp groups as the
// largest partitioning. This ensures that all threads can be present to
// surrender registers.
static void padToMaxWarpGroups(WarpSpecializeOp op, int numExtraWarpGroups) {
  int numExtraWarps = op.getTotalPartitionWarps();
  int warpsToAdd = numExtraWarpGroups * 4 - numExtraWarps;
  assert(warpsToAdd >= 0);

  // Fill it with powers of 2.
  SmallVector<int> paddingPartitionSizes;
  while (warpsToAdd > 0) {
    int paddingSize = llvm::NextPowerOf2(warpsToAdd) / 2;
    paddingPartitionSizes.push_back(paddingSize);
    warpsToAdd -= paddingSize;
  }

  auto partitions = cast<WarpSpecializePartitionsOp>(
      op.getPartitionOpHolder().front().front());
  OperationState state(partitions.getLoc(), partitions.getOperationName());
  for (Region *region : partitions.getRegions())
    state.addRegion()->takeBody(*region);

  SmallVector<int32_t> partitionNumWarps(op.getPartitionNumWarps());
  for (int paddingSize : paddingPartitionSizes) {
    partitionNumWarps.push_back(paddingSize);

    Block &body = state.addRegion()->emplaceBlock();
    for (Value capture : op.getExplicitCaptures())
      body.addArgument(capture.getType(), capture.getLoc());
    OpBuilder b(op.getContext());
    b.setInsertionPointToStart(&body);
    WarpReturnOp::create(b, op.getLoc());
  }
  op.setPartitionNumWarps(partitionNumWarps);

  // Set the requested registers to low for the padded partitions that do
  // nothing.
  if (auto reqRegs = op.getRequestedRegisters()) {
    SmallVector<int32_t> newReqRegs(*reqRegs);
    newReqRegs.append(paddingPartitionSizes.size(), 16);
    op.setRequestedRegisters(newReqRegs);
  }

  OpBuilder b(partitions);
  b.create(state);
  partitions.erase();
}

namespace {
struct PreserveWSBarriers
    : public mlir::triton::gpu::impl::HCUPreserveWSBarriersBase<
          PreserveWSBarriers> {
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    bool hasWS = false;
    mod.walk([&](WarpSpecializeOp) { hasWS = true; });
    if (!hasWS)
      return;
    // The inliner canonicalizes private functions before moving them into
    // their partitions. Adjacent barriers on one side of a hand-off are
    // distinct rendezvous even when there is no intervening local work.
    mod.walk([](mlir::gpu::BarrierOp op) {
      OpBuilder builder(op);
      auto bar = LocalBarrierOp::create(builder, op.getLoc());
      bar->setAttr("ttg.hcu.rendezvous", builder.getUnitAttr());
      op.erase();
    });
  }
};

// All barriers on gfx938 rendezvous the entire CTA. Require the same
// sequence of unconditional barriers with the same enclosing loop bounds.
// A worker block argument and the SSA value captured by it are equivalent.
struct BarrierLoop {
  Value lower, upper, step;
  unsigned ordinal;
};

static bool sameBound(Value a, Value b) {
  if (a == b)
    return true;
  Attribute lhs, rhs;
  return matchPattern(a, m_Constant(&lhs)) &&
         matchPattern(b, m_Constant(&rhs)) && lhs == rhs;
}

static Value capture(WarpSpecializeOp ws, Region *group, Value v) {
  if (auto arg = dyn_cast<BlockArgument>(v))
    if (group != &ws.getDefaultRegion() && arg.getOwner() == &group->front())
      return ws.getExplicitCaptures()[arg.getArgNumber()];
  return v;
}

static MemDescIndexOp slotIndex(Value desc) {
  while (Operation *view = desc.getDefiningOp()) {
    if (!isa<MemDescTransOp, MemDescSubsliceOp>(view))
      break;
    desc = view->getOperand(0);
  }
  return desc.getDefiningOp<MemDescIndexOp>();
}

// Matching barrier counts do not prove that a reader waits for publication
// or that the writer waits for release. Check statically indexed whole-slot
// copies against other partitions in the same interval between rendezvous.
// Do not assign epochs to nested control flow or assume dynamic slots alias.
static LogicalResult checkStaticSlotHazards(WarpSpecializeOp ws,
                                           ArrayRef<Region *> groups) {
  for (Region *group : groups)
    if (!group->hasOneBlock() ||
        llvm::any_of(group->front(), [](Operation &op) {
          return op.getNumRegions() != 0;
        }))
      return success();

  using Key = std::pair<unsigned, std::pair<Value, int64_t>>;
  DenseMap<Key, Region *> writers;
  for (bool writes : {true, false}) {
    for (Region *group : groups) {
      unsigned epoch = 0;
      for (Operation &op : group->front()) {
        if (isa<LocalBarrierOp>(op)) {
          ++epoch;
          continue;
        }
        MemDescIndexOp index;
        if (writes) {
          auto copy = dyn_cast<hcugpu::BufferLoadToLocalOp>(op);
          if (!copy || copy.getMask())
            continue;
          index = copy.getDest().getDefiningOp<MemDescIndexOp>();
        } else {
          auto read = dyn_cast<LocalLoadOp>(op);
          if (!read)
            continue;
          index = slotIndex(read.getSrc());
        }
        llvm::APInt slot;
        if (!index || !matchPattern(index.getIndex(), m_ConstantInt(&slot)))
          continue;
        Value ring = capture(ws, group, index.getSrc());
        if (!ring.getDefiningOp<LocalAllocOp>())
          continue;
        Key key{epoch, {ring, slot.getSExtValue()}};
        if (writes)
          writers.try_emplace(key, group);
        if (Region *owner = writers.lookup(key); owner && owner != group)
          return op.emitOpError("gfx938 WS conflicting cross-partition access "
                                "to LDS slot ")
                 << slot.getSExtValue() << " in CTA interval " << epoch
                 << "; separate the accesses with tl.debug_barrier()";
      }
    }
  }
  return success();
}

// Annotate an already unrolled ring without changing the number, order or
// placement of user CTA barriers. The kernel defines every handoff.
static void annotateStaticRing(WarpSpecializeOp ws, ArrayRef<Region *> groups) {
  struct Timeline {
    SmallVector<LocalBarrierOp> barriers;
    SmallVector<int32_t> slots;
    bool writer = false;
  };
  SmallVector<Timeline> timelines;
  Value ring;
  int producer = -1;
  for (Region *group : groups) {
    if (!group->hasOneBlock())
      return;
    Timeline t;
    bool pending = false;
    int32_t slot = -1;
    for (Operation &op : group->front().without_terminator()) {
      if (op.getNumRegions())
        return;
      if (auto bar = dyn_cast<LocalBarrierOp>(op)) {
        if (pending)
          return;
        t.barriers.push_back(bar);
        t.slots.push_back(slot);
        slot = -1;
        continue;
      }
      if (auto wait = dyn_cast<hcugpu::AsyncWaitOp>(op)) {
        if (wait.getNumInst() == 0)
          pending = false;
        continue;
      }
      Value desc;
      if (auto copy = dyn_cast<hcugpu::BufferLoadToLocalOp>(op)) {
        if (slot >= 0 || (!t.writer && !t.slots.empty()))
          return;
        t.writer = pending = true;
        desc = copy.getDest();
      } else if (auto read = dyn_cast<LocalLoadOp>(op)) {
        if (t.writer || t.slots.empty())
          return;
        desc = read.getSrc();
      } else if (isa<LocalStoreOp>(op)) {
        return;
      } else {
        continue;
      }
      auto index = slotIndex(desc);
      if (!index)
        return;
      Value src = capture(ws, group, index.getSrc());
      if (!src.getDefiningOp<LocalAllocOp>() || (ring && src != ring))
        return;
      ring = src;
      llvm::APInt idx;
      if (!matchPattern(index.getIndex(), m_ConstantInt(&idx)))
        return;
      int64_t s = idx.getSExtValue();
      if (s < 0 || s >= cast<MemDescType>(src.getType()).getShape().front() ||
          (slot >= 0 && slot != s))
        return;
      slot = s;
    }
    if (pending || t.barriers.empty())
      return;
    if (t.writer) {
      if (producer != -1 || slot >= 0 || llvm::is_contained(t.slots, -1))
        return;
      producer = timelines.size();
    } else {
      t.slots.push_back(slot);
    }
    timelines.push_back(std::move(t));
  }
  if (producer < 0)
    return;
  auto &ready = timelines[producer].slots;
  for (auto &t : timelines) {
    if (t.writer)
      continue;
    if (t.slots.size() != ready.size() + 1 || t.slots.front() != -1)
      return;
    for (unsigned i = 0; i < ready.size(); ++i)
      if (t.slots[i + 1] != ready[i] || (i && ready[i] == ready[i - 1]))
        return;
  }
  Builder b(ws.getContext());
  ws->setAttr("ttg.hcu.writer-group", b.getI32IntegerAttr(producer));
  ws->setAttr("ttg.hcu.ready-slots", b.getDenseI32ArrayAttr(ready));

  for (auto &t : timelines) {
    for (unsigned i = 0; i < ready.size(); ++i) {
      LocalBarrierOp bar = t.barriers[i];
      bar->setAttr("ttg.hcu.acquire-slot", b.getI32IntegerAttr(ready[i]));
      if (!i)
        continue;
      bar->setAttr("ttg.hcu.release-slot", b.getI32IntegerAttr(ready[i - 1]));
    }
  }
}

// A producer may have two consecutive CTA rendezvous after a direct
// transfer. If all peers read only the *other* slot until the second
// rendezvous, that second arrival is the publication deadline. Only move a
// compiler-inserted drain. Keep user waits and all CTA arrivals in place.
static void scheduleRingWaits(WarpSpecializeOp ws, ArrayRef<Region *> groups) {
  auto constant = [](Value v, int64_t n) {
    llvm::APInt x;
    return matchPattern(v, m_ConstantInt(&x)) && x == n;
  };
  auto slot = [&](Region *group, scf::ForOp loop, Value desc, bool next) {
    auto index = slotIndex(desc);
    if (!index)
      return Value();
    Value ring = capture(ws, group, index.getSrc());
    if (!ring.getDefiningOp<LocalAllocOp>() ||
        cast<MemDescType>(ring.getType()).getShape().front() != 2)
      return Value();
    auto rem = index.getIndex().getDefiningOp<arith::RemSIOp>();
    if (!rem || !constant(rem.getRhs(), 2))
      return Value();
    Value iv = rem.getLhs();
    if (next) {
      auto add = iv.getDefiningOp<arith::AddIOp>();
      if (!add || !constant(add.getRhs(), 1))
        return Value();
      iv = add.getLhs();
    }
    return iv == loop.getInductionVar() ? ring : Value();
  };

  // Pure address arithmetic and register work cannot publish or
  // consume another slot. Keep the allowlist independent of element type.
  auto localWork = [](Operation *op) {
    return isa<arith::ArithDialect>(op->getDialect()) ||
           isa<triton::SplatOp, triton::ExpandDimsOp, triton::BroadcastOp,
               triton::DotOp, ConvertLayoutOp, MemDescIndexOp,
               MemDescSubsliceOp, MemDescTransOp>(op);
  };
  // checkStaticGroups already matched loop bounds and barrier ordinals.
  // Restrict the proof to a single lockstep loop per partition, with an
  // ordinary prologue rendezvous. No unknown effects or nested control flow.
  Value ring;
  hcugpu::BufferLoadToLocalOp writer;
  hcugpu::AsyncWaitOp drain;
  LocalBarrierOp first, second;
  SmallVector<LocalBarrierOp> privateReads;
  for (Region *group : groups) {
    if (!group->hasOneBlock())
      return;
    auto loops = group->front().getOps<scf::ForOp>();
    if (!llvm::hasSingleElement(loops))
      return;
    scf::ForOp loop = *loops.begin();
    if (!constant(loop.getLowerBound(), 0) || !constant(loop.getStep(), 1) ||
        !isa_and_nonnull<LocalBarrierOp>(loop->getPrevNode()))
      return;
    // Before the epilogue can write global memory, require another
    // ordinary rendezvous to drain even an unused last private read.
    Operation *tail = loop->getNextNode();
    while (tail && !isa<LocalBarrierOp>(tail)) {
      if (!isa<hcugpu::BufferLoadOp, LocalLoadOp>(tail) && !localWork(tail))
        return;
      tail = tail->getNextNode();
    }
    if (!tail)
      return;
    SmallVector<LocalBarrierOp> bars;
    bool reads = false, writes = false, hasVM = false;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (auto bar = dyn_cast<LocalBarrierOp>(op)) {
        bars.push_back(bar);
        continue;
      }
      Value current;
      if (auto copy = dyn_cast<hcugpu::BufferLoadToLocalOp>(op)) {
        if (writer || !bars.empty() || copy.getMask() || copy.getOther())
          return;
        current = slot(group, loop, copy.getDest(), true);
        writer = copy;
        writes = true;
      } else if (auto load = dyn_cast<LocalLoadOp>(op)) {
        // Once released, the slot can be overwritten on the backedge.
        if (bars.size() >= 2)
          return;
        current = slot(group, loop, load.getSrc(), false);
        reads = true;
      } else if (auto wait = dyn_cast<hcugpu::AsyncWaitOp>(op)) {
        if (!writes || drain || wait.getNumInst() || !wait->use_empty() ||
            !wait->hasAttr("ttg.hcu.auto-wait"))
          return;
        drain = wait;
        continue;
      } else if (isa<hcugpu::BufferLoadOp>(op)) {
        hasVM = true;
        continue;
      } else if (isa<AsyncCommitGroupOp>(op)) {
        if (!writes)
          return;
        continue;
      } else if (localWork(&op)) {
        continue;
      } else {
        return;
      }
      if (!current || (ring && current != ring))
        return;
      ring = current;
    }
    if (bars.size() != 2 || reads == writes)
      return;
    // The delayed publication schedule targets MMAC consumers. Leave
    // ordinary copy/reduction rings on the original CTA wait sequence.
    if (reads && loop.getBody()->getOps<triton::DotOp>().empty())
      return;
    if (writes) {
      if (hasVM || !drain || drain->getNextNode() != bars[0] ||
          bars[0]->getNextNode() != bars[1])
        return;
      first = bars[0];
      second = bars[1];
    } else if (hasVM) {
      // Only read-only VM requests may stay live. Register dependencies
      // still get waits from the machine backend at their first use.
      privateReads.append(bars.begin(), bars.end());
    }
  }
  if (!writer)
    return;
  UnitAttr flag = UnitAttr::get(ws.getContext());
  drain->moveBefore(second);
  first->setAttr("ttg.hcu.inflight-lds", flag);
  for (auto bar : privateReads)
    bar->setAttr("ttg.hcu.private-vm", flag);
  writer->setAttr("ttg.hcu.ring-writer", flag);
}

static LogicalResult checkStaticGroups(WarpSpecializeOp ws) {
  SmallVector<Region *> groups{&ws.getDefaultRegion()};
  for (Region *r : ws.getPartitionRegions())
    groups.push_back(r);

  using Path = SmallVector<BarrierLoop, 2>;
  SmallVector<Path> reference;
  auto requests = ws.getRequestedRegisters();
  if (requests && (requests->size() + 1 != groups.size() ||
                   llvm::any_of(*requests, [](int n) { return n <= 0; })))
    return ws.emitOpError("expected a positive VGPR request for each worker");
  for (unsigned index = 0; index < groups.size(); ++index) {
    Region *group = groups[index];
    SmallVector<Path> paths;
    DenseMap<Operation *, unsigned> ordinals;
    auto resolve = [&](Value v) -> Value {
      if (auto arg = dyn_cast<BlockArgument>(v))
        if (group != groups.front() && arg.getOwner() == &group->front())
          return ws.getExplicitCaptures()[arg.getArgNumber()];
      return v;
    };
    auto result = group->walk([&](LocalBarrierOp barrier) {
      if (!barrier->hasAttr("ttg.hcu.rendezvous")) {
        barrier.emitError("unexpected implicit wave-group barrier");
        return WalkResult::interrupt();
      }
      Path path;
      for (Operation *parent = barrier->getParentOp();
           parent != group->getParentOp(); parent = parent->getParentOp()) {
        auto loop = dyn_cast<scf::ForOp>(parent);
        if (!loop) {
          barrier.emitError("gfx938 CTA barriers must be unconditional");
          return WalkResult::interrupt();
        }
        unsigned id =
            ordinals.try_emplace(parent, ordinals.size()).first->second;
        path.push_back({resolve(loop.getLowerBound()),
                        resolve(loop.getUpperBound()), resolve(loop.getStep()),
                        id});
      }
      paths.push_back(std::move(path));
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      return failure();
    if (group == groups.front()) {
      reference = std::move(paths);
      continue;
    }
    if (paths.size() != reference.size())
      return ws.emitOpError(
          "gfx938 wave groups have different CTA barrier counts");
    for (auto [a, b] : llvm::zip(reference, paths)) {
      if (a.size() != b.size())
        return ws.emitOpError("gfx938 CTA barriers have different loop depths");
      for (auto [x, y] : llvm::zip(a, b))
        if (x.ordinal != y.ordinal || !sameBound(x.lower, y.lower) ||
            !sameBound(x.upper, y.upper) || !sameBound(x.step, y.step))
          return ws.emitOpError(
              "gfx938 CTA barriers require identical loop bounds");
    }
  }
  if (failed(checkStaticSlotHazards(ws, groups)))
    return failure();
  annotateStaticRing(ws, groups);
  scheduleRingWaits(ws, groups);
  ws->setAttr("ttg.hcu.barrier-count",
              Builder(ws.getContext()).getI32IntegerAttr(reference.size()));
  return success();
}

struct AllocateWarpGroups
    : public mlir::triton::gpu::impl::TritonGPUAllocateWarpGroupsBase<
          AllocateWarpGroups> {
  void runOnOperation() override {
    ModuleOp mod = getOperation();

    // No padding: an idle wave would also have to execute every barrier.
    if (mod->hasAttr("ttg.hcu.explicit-ws")) {
      mod.walk([&](WarpSpecializeOp op) {
        if (failed(checkStaticGroups(op)))
          signalPassFailure();
      });
      return;
    }

    // First determine the maximum number of extra warps.
    int maxExtraWarps = 0;
    mod.walk([&](WarpSpecializeOp op) {
      maxExtraWarps = std::max<int>(maxExtraWarps, op.getTotalPartitionWarps());
    });

    // Round this up to the nearest warpgroup (multiple of 4) and then pad each
    // `ttg.warp_specialize` to the nearest warpgroup.
    int numExtraWarpGroups = llvm::divideCeil(maxExtraWarps, 4);
    mod.walk([&](WarpSpecializeOp op) {
      padToMaxWarpGroups(op, numExtraWarpGroups);
    });

    // Determine the maximum number of registers per thread. This may have
    // been set by the user.
    int threadsPerWarp = TritonGPUDialect::getThreadsPerWarp(mod);
    int baseNumWarps = lookupNumWarps(mod);
    int maxnreg;
    if (auto maxnregAttr =
            mod->getAttrOfType<IntegerAttr>(AttrMaxRegistersName)) {
      maxnreg = maxnregAttr.getInt();
    } else {
      // Assume the user wants to use all 64K registers.
      maxnreg = (64 * 1024) / (baseNumWarps + numExtraWarpGroups * 4) /
                threadsPerWarp;
      maxnreg = maxnreg / 8 * 8;
    }

    struct WarpGroupInfo {
      SmallVector<Region *> partitions;
      int maxRequestedRegs = 0;
      unsigned numWarps = 0;
    };
    struct WarpGroupPartition {
      int startId;
      Region *partition;
      int32_t estRegs;
      int numWarps;
    };

    // Compute the total number of warps required at any given time.
    mod.walk([&](WarpSpecializeOp op) {
      ArrayRef<int32_t> arr = op.getPartitionNumWarps();

      // Allocate the start IDs such that the largest warpgroups have lower
      // starting warp IDs.
      // FIXME: Handle aligning warp group IDs to 4 for TMEM.
      SmallVector<std::pair<unsigned, int32_t>> idxAndSize;
      for (auto [i, size] : llvm::enumerate(arr))
        idxAndSize.emplace_back(i, size);
      llvm::sort(idxAndSize,
                 [&](auto lhs, auto rhs) { return lhs.second > rhs.second; });

      SmallVector<int32_t> startIds(arr.size());
      int startId = baseNumWarps;
      for (auto [i, size] : idxAndSize) {
        startIds[i] = startId;
        startId += size;
      }
      op.setWarpGroupStartIds(startIds);

      // Require that an estimate has been set and that we have even warpgroups.
      auto regsAttr = op.getRequestedRegisters();
      if (!regsAttr || op.getTotalPartitionWarps() % 4 != 0)
        return;

      // Group the partitions into warpgroups.
      SmallVector<WarpGroupPartition> orderedPartitions;
      for (auto [startId, partition, estRegs, numWarps] :
           llvm::zip(startIds, op.getPartitionRegions(), *regsAttr, arr))
        orderedPartitions.push_back({startId, partition, estRegs, numWarps});
      llvm::sort(orderedPartitions,
                 [&](auto lhs, auto rhs) { return lhs.startId < rhs.startId; });

      // Iterate over the partitions and assign them to warp groups. Determine
      // the maximum number of requested registers per warp group.
      SmallVector<WarpGroupInfo> warpGroups;
      for (auto [startId, partition, estRegs, numWarps] : orderedPartitions) {
        if (startId % 4 == 0) {
          warpGroups.push_back(WarpGroupInfo{});
        }
        warpGroups.back().partitions.push_back(partition);
        // Round up the nearest multiple of 8.
        int estRegsCeil8 = llvm::divideCeil(estRegs, 8) * 8;
        warpGroups.back().maxRequestedRegs =
            std::max<int>(warpGroups.back().maxRequestedRegs, estRegsCeil8);
        warpGroups.back().numWarps += numWarps;
      }

      // Compute the register deficit over the partition warp groups.
      int registerBudget = maxnreg * baseNumWarps * threadsPerWarp;
      for (const WarpGroupInfo &wg : warpGroups) {
        assert(wg.numWarps % 4 == 0);
        registerBudget +=
            (maxnreg - wg.maxRequestedRegs) * wg.numWarps * threadsPerWarp;
      }
      if (registerBudget <= 0)
        return;

      // Determine the number of extra registers that we can distribute to the
      // default warp group.
      int leftover = registerBudget / (baseNumWarps * threadsPerWarp);
      // Round down to the nearest multiple of 8.
      leftover = leftover / 8 * 8;
      if (leftover < 24)
        return; // too few registers

      // Generate setmaxnreg in each partition according to its warp group.
      SmallVector<int32_t> maxnregsPerPartition(1 + arr.size());
      for (const WarpGroupInfo &wg : warpGroups) {
        for (Region *region : wg.partitions) {
          maxnregsPerPartition[1 + region->getRegionNumber()] =
              wg.maxRequestedRegs;
        }
      }
      // Set the register usage for the default warp group.
      maxnregsPerPartition.front() = leftover;
      op.setActualRegisters(maxnregsPerPartition);

      // Set the initial max number of registers. This is needed for PTXAS to
      // cooperate.
      mod->setAttr(AttrMaxRegistersName,
                   Builder(op.getContext()).getI32IntegerAttr(maxnreg));
    });

    Builder b(&getContext());
    mod->setAttr("ttg.total-num-warps",
                 b.getI32IntegerAttr(baseNumWarps + numExtraWarpGroups * 4));
  }
};
} // namespace
