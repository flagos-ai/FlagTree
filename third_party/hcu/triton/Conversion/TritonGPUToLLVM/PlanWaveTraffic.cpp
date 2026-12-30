#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "triton/Conversion/TritonGPUToLLVM/Passes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir::triton::gpu {
#define GEN_PASS_DEF_HCUPLANWAVECACHE
#define GEN_PASS_DEF_HCUPLANWAVESTREAMING
#define GEN_PASS_DEF_HCUPLANWAVECOMPUTE
#include "triton/Conversion/TritonGPUToLLVM/Passes.h.inc"
} // namespace mlir::triton::gpu

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;

namespace {
// Consume the verified partition and slot metadata. These profitability
// passes never create, erase or move a rendezvous or change its participants.
static SmallVector<Region *> regions(WarpSpecializeOp ws) {
  SmallVector<Region *> groups{&ws.getDefaultRegion()};
  for (Region *group : ws.getPartitionRegions())
    groups.push_back(group);
  return groups;
}

static void planStreaming(WarpSpecializeOp ws) {
  Builder b(ws.getContext());
  ws.walk([&](hcugpu::BufferLoadToLocalOp copy) {
    if (copy->hasAttr("ttg.hcu.ring-writer") && !copy.getMask() &&
        !copy.getOther() && copy.getCache() == CacheModifier::NONE)
      copy->setAttr("ttg.hcu.streaming-input", b.getUnitAttr());
  });
  auto ready = ws->getAttrOfType<DenseI32ArrayAttr>("ttg.hcu.ready-slots");
  auto id = ws->getAttrOfType<IntegerAttr>("ttg.hcu.writer-group");
  auto groups = regions(ws);
  if (!ready || !id || id.getInt() < 0 || id.getInt() >= groups.size())
    return;
  unsigned producer = id.getInt();
  // A repeated, statically verified ring stages data for reuse in LDS.
  // Only the direct writer is a streaming candidate. Respect explicit cache
  // hints and masks. The lowering checks the actual vector and burst sizes.
  if (ready.size() > 1) {
    Block &writer = groups[producer]->front();
    for (auto copy : writer.getOps<hcugpu::BufferLoadToLocalOp>())
      if (!copy.getMask() && !copy.getOther() &&
          copy.getCache() == CacheModifier::NONE)
        copy->setAttr("ttg.hcu.streaming-input", b.getUnitAttr());
  }

  // A terminal consumer can stream its last output after the ring drains.
  // Leave intermediate stores and explicit cache policies alone. The buffer
  // lowering checks the actual vector width and per-lane traffic.
  if (groups.size() == 2 && ready.size() > 1 &&
      isa_and_nonnull<triton::ReturnOp>(ws->getNextNode())) {
    Block &reader = groups[1 - producer]->front();
    auto store = dyn_cast_or_null<hcugpu::BufferStoreOp>(
        reader.getTerminator()->getPrevNode());
    if (store && !store.getMask() && store.getCache() == CacheModifier::NONE)
      store->setAttr("ttg.hcu.streaming-output", b.getUnitAttr());
  }
}

// Estimate how much of a vector LDS burst can overlap its dot. gfx938
// has four SIMDs per CU. With balanced wave placement a second reader
// on a SIMD can issue while its peer waits. Discount the overlap window
// in proportion to the SIMDs that have such a peer. This is a cost model,
// never a completion proof: DTK still waits on each register dependency.
static unsigned ldsOverlapBudget(unsigned readerWaves, unsigned registers) {
  constexpr unsigned simdsPerCU = 4;
  constexpr unsigned regsPerVector = 128 / 32;
  constexpr unsigned maxPartialWait = 14; // 15 disables LGKM waiting.
  if (!readerWaves || registers % regsPerVector)
    return 0;
  unsigned active = std::min(readerWaves, simdsPerCU);
  unsigned paired = std::min(readerWaves - active, active);
  unsigned vectors = registers / regsPerVector;
  unsigned window = (vectors / 2) * (active - paired) / active;
  return std::min(window, maxPartialWait);
}

// gfx938 has a single physical VGPR high-water mark. Use worker register
// requests as live-range budgets, not as fictitious per-wave register files.
// Annotate register-resident operands across existing handoffs. Barrier
// placement and ordering are independent of this profitability estimate.
static void planRegisterLifetimes(Region *group, unsigned budget,
                                  bool prioritizeBursts, unsigned readerWaves) {
  auto registers = [](Value value) {
    auto type = cast<RankedTensorType>(value.getType());
    return llvm::divideCeil(
        getTotalElemsPerThread(type) * type.getElementTypeBitWidth(), 32u);
  };
  // The static ring verifier in AllocateWarpGroups has already matched
  // each consumer acquire to a completed producer transfer. Only LDS
  // reads *after* the final acquire belong to the drain. A dot using an
  // earlier read can straddle that acquire and still needs its priority.
  LocalBarrierOp lastAcquire;
  if (prioritizeBursts && readerWaves && group->hasOneBlock())
    for (auto bar : group->front().getOps<LocalBarrierOp>())
      if (bar->hasAttr("ttg.hcu.acquire-slot"))
        lastAcquire = bar;

  group->walk([&](triton::DotOp dot) {
    auto load = dot.getB().getDefiningOp<LocalLoadOp>();
    Value privateOperand = dot.getA();
    if (!load) {
      load = dot.getA().getDefiningOp<LocalLoadOp>();
      privateOperand = dot.getB();
    }
    if (!load || load->getBlock() != dot->getBlock())
      return;
    // Preserve LDS-first scheduling when requested by the consumer.
    if (auto cvt = privateOperand.getDefiningOp<ConvertLayoutOp>())
      privateOperand = cvt.getSrc();
    Operation *issue = privateOperand.getDefiningOp();
    if (issue && issue->getBlock() == load->getBlock() &&
        load->isBeforeInBlock(issue) &&
        (isa<triton::LoadOp>(issue) ||
         issue->getName().getStringRef() == "hcug.buffer_load")) {
      OpBuilder b(issue);
      ROCDL::SchedBarrier::create(b, issue->getLoc(), 0);
    }
    // Keep full-width LDS fragments together for a vectorized dot operand.
    // This depends only on the hardware transfer width, never on role IDs,
    // phase order, matrix dimensions, or a particular swizzle period.
    auto fragment = cast<RankedTensorType>(load.getType());
    auto operand = dyn_cast<DotOperandEncodingAttr>(fragment.getEncoding());
    auto smem = dyn_cast<SwizzledSharedEncodingAttr>(
        load.getSrc().getType().getEncoding());
    unsigned bits = fragment.getElementTypeBitWidth();
    LocalBarrierOp handoff;
    for (Operation *op = load->getNextNode(); op != dot; op = op->getNextNode())
      if (op->hasAttr("ttg.hcu.rendezvous")) {
        handoff = cast<LocalBarrierOp>(op);
        break;
      }
    unsigned pending = 0;
    if (operand && smem && operand.getKWidth() * bits == 128 &&
        smem.getVec() * bits == 128) {
      OpBuilder b(dot);
      ROCDL::SchedBarrier::create(b, dot.getLoc(), 0);
      // The CTA handoff already waits for outstanding LDS reads.
      if (!handoff) {
        if (isa<AMDMfmaEncodingAttr>(operand.getParent()))
          pending = ldsOverlapBudget(readerWaves, registers(load.getResult()));
        triton::hcugpu::MemoryCounterWaitOp::create(
            b, dot.getLoc(), /*load=*/nullptr, /*store=*/nullptr,
            /*ds=*/b.getI32IntegerAttr(pending));
        // For a partial wait leave independent scalar setup schedulable
        // before the first MMAC. The preceding fence pins the LDS burst.
        if (!pending)
          ROCDL::SchedBarrier::create(b, dot.getLoc(), 0);
      }
    }
    unsigned live =
        registers(dot.getA()) + registers(dot.getB()) + registers(dot.getC());
    // Prioritize long register-bound bursts only in a single-reader
    // static ring. Existing MMAC lowering moves the raise after the first
    // instruction. Reset at the end of the dot, before any rendezvous.
    if (prioritizeBursts && operand && smem &&
        isa<AMDMfmaEncodingAttr>(operand.getParent()) &&
        operand.getKWidth() * bits == 128 && smem.getVec() * bits == 128 &&
        registers(dot.getC()) >= 128 && live <= budget) {
      bool draining = lastAcquire &&
                      lastAcquire->getBlock() == load->getBlock() &&
                      lastAcquire->isBeforeInBlock(load);
      OpBuilder b(dot);
      if (!draining) {
        ROCDL::SetPrioOp::create(b, dot.getLoc(), 1);
        b.setInsertionPointAfter(dot);
        ROCDL::SetPrioOp::create(b, dot.getLoc(), 0);
      } else if (pending && !llvm::any_of(dot->getUsers(), [](Operation *op) {
                   return isa<triton::DotOp>(op);
                 })) {
        // There is no more writer traffic to compete with. Let DTK
        // overlap independent work with the drain. With partial LDS
        // waits, bound the terminal accumulator lifetime so epilogue
        // temporaries do not compete with outstanding read destinations.
        b.setInsertionPointAfter(dot);
        ROCDL::SchedBarrier::create(b, dot.getLoc(), 0);
      }
    }
    if (handoff && live <= budget)
      handoff->setAttr("ttg.hcu.early-release",
                       UnitAttr::get(dot.getContext()));
  });
}

static void planCompute(WarpSpecializeOp ws) {
  auto groups = regions(ws);
  auto requests = ws.getRequestedRegisters();
  auto slots = ws->getAttrOfType<DenseI32ArrayAttr>("ttg.hcu.ready-slots");
  bool singleReaderRing = groups.size() == 2 && slots && slots.size() > 1;
  bool prioritizeBursts = singleReaderRing;
  if (prioritizeBursts)
    ws->getParentOfType<ModuleOp>().walk(
        [&](ROCDL::SetPrioOp) { prioritizeBursts = false; });
  auto target =
      ws->getParentOfType<ModuleOp>()->getAttrOfType<StringAttr>("ttg.target");
  auto waves = ws->getAttrOfType<IntegerAttr>("ttg.hcu.default-waves");
  for (auto [index, group] : llvm::enumerate(groups)) {
    unsigned budget = (index && requests) ? (*requests)[index - 1] : 256;
    unsigned readerWaves = index ? ws.getPartitionNumWarps()[index - 1]
                                 : (waves ? waves.getInt() : 0);
    if (!singleReaderRing || !target || target.getValue() != "hip:gfx938")
      readerWaves = 0;
    planRegisterLifetimes(group, budget, prioritizeBursts, readerWaves);
  }
}

static void planCache(WarpSpecializeOp ws) {
  // Mark WS candidates only. Lowering checks vector width and masks
  // before setting the descriptor stride. Preserve explicit policies.
  ws.walk([&](Operation *op) {
    if (isa<hcugpu::BufferLoadOp, hcugpu::BufferLoadToLocalOp>(op) &&
        !op->hasAttr("hcug.fp8_cache_stride"))
      op->setAttr("hcug.wave_cache", UnitAttr::get(ws.getContext()));
  });
}

struct PlanWaveCache
    : mlir::triton::gpu::impl::HCUPlanWaveCacheBase<PlanWaveCache> {
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    if (mod->hasAttr("ttg.hcu.explicit-ws"))
      mod.walk([](WarpSpecializeOp ws) { planCache(ws); });
  }
};

struct PlanWaveStreaming
    : mlir::triton::gpu::impl::HCUPlanWaveStreamingBase<PlanWaveStreaming> {
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    if (mod->hasAttr("ttg.hcu.explicit-ws"))
      mod.walk([](WarpSpecializeOp ws) { planStreaming(ws); });
  }
};

struct PlanWaveCompute
    : mlir::triton::gpu::impl::HCUPlanWaveComputeBase<PlanWaveCompute> {
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    if (mod->hasAttr("ttg.hcu.explicit-ws"))
      mod.walk([](WarpSpecializeOp ws) { planCompute(ws); });
  }
};

} // namespace
