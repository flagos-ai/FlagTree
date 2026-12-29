//===- TLEPipeline.cpp - software-pipeline TLE GM->LM/SM copies -----------===//
//
// Overlap a TLE loop's DMA fill with its compute by rotating the destination
// buffer through the loop's iter_args. See
// third_party/xpu/docs/XPUTLEPipelineDesignDoc.md.
//
// The XPU cluster ISA has no counting wait -- `mfence` is a bulk drain per
// memory space -- so depth is capped at one transfer per staged space and the
// body order must be `tle_wait ; issue prefetch(i+1) ; compute(i)`. Issuing
// before draining is a structural no-op that still looks correct in the IR.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonXPU/IR/Dialect.h"
#include "triton/Dialect/TritonXPU/Transforms/Passes.h"
#include "triton/Tools/Sys/GetEnv.hpp"
#include "llvm/Support/Debug.h"

#include <limits>
#include <set>
#include <string>

#define DEBUG_TYPE "tritonxpu-tle-pipeline"

namespace mlir {
namespace triton {
namespace xpu {

#define GEN_PASS_DEF_TRITONXPUTLEPIPELINE
#include "triton/Dialect/TritonXPU/Transforms/Passes.h.inc"

namespace {

using ::mlir::triton::gpu::LocalAllocOp;
using ::mlir::triton::gpu::MemDescType;

/// The memory spaces a staged half may use, in the order depth 2 alternates
/// them. The stage ceiling is DERIVED from this array: one bulk-drain channel
/// per space means depth 1 per space, hence `maxStages = spaces + 1`. Appending
/// a third space here is the only way to raise it -- never write the number.
constexpr llvm::StringLiteral kStagedSpaces[] = {"lm", "sm"};
constexpr unsigned kNumStagedSpaces =
    sizeof(kStagedSpaces) / sizeof(kStagedSpaces[0]);
constexpr unsigned kMaxStages = kNumStagedSpaces + 1;

/// mfence mask for the cluster-shared SM channel. The masks are not monotonic
/// in their bits (MB0 K5), so this is the bare bit 2, not SM|GM.
constexpr unsigned kSharedMemWaitMask = 2;

constexpr llvm::StringLiteral kPipelinedAttrName = "triton_xpu.tle_pipelined";
constexpr llvm::StringLiteral kNumStagesAttrName = "tt.num_stages";

/// Which space staged half `h` lives in. At depth 1 there is a single half and
/// it stays where the kernel put the buffer; from depth 2 on the halves
/// alternate through `kStagedSpaces` so that each one gets its own drain
/// channel.
bool slotIsShared(unsigned h, unsigned H, bool originIsShared) {
  if (H < 2)
    return originIsShared;
  return kStagedSpaces[h % kNumStagedSpaces] == "sm";
}

std::string localMemBudgetMessage(unsigned bytes, unsigned limit) {
  return (llvm::Twine("kernel's per-core local memory (") + llvm::Twine(bytes) +
          " B) exceeds the " + llvm::Twine(limit) +
          " B budget (min(XTDK stack limit, 8KB physical)); it will not launch."
          " Reduce the tile (shrink the tle.gpu.alloc shape / block).")
      .str();
}

std::string sharedMemBudgetMessage(unsigned perCoreBytes) {
  unsigned total = perCoreBytes * kCoresPerCluster;
  return (llvm::Twine("per-cluster shared memory ") + llvm::Twine(total) +
          " bytes (" + llvm::Twine(perCoreBytes) + " per core x " +
          llvm::Twine(kCoresPerCluster) + " cores) exceeds the " +
          llvm::Twine(kSharedMemBudgetBytes) + " byte budget (" +
          llvm::Twine(kSharedMemTotalBytes) + " physical minus " +
          llvm::Twine(kSharedMemAmoReserveBytes) +
          " reserved at the top for .sh.amo)")
      .str();
}

/// `t` moved to LM or SM. Only the memory space changes -- shape, encoding and
/// allocShape have to survive verbatim or the allocator re-cuts the tile.
MemDescType memDescWithSpace(MemDescType t, bool shared) {
  MLIRContext *ctx = t.getContext();
  Attribute space =
      shared ? Attribute(xpu::SharedMemorySpaceAttr::get(ctx))
             : Attribute(triton::gpu::SharedMemorySpaceAttr::get(ctx));
  return MemDescType::get(t.getShape(), t.getElementType(), t.getEncoding(),
                          space, t.getMutableMemory(), t.getAllocShape());
}

/// A `tle_local_ptr` cloned onto a slot in a different space still carries the
/// origin's pointer address space in its result type. Fix it up, but only on an
/// actual space change: an unannotated kernel may legitimately use a generic
/// `!tt.ptr<f32>` here and rewriting that would be a gratuitous type change.
void retypeLocalPtr(Operation *orig, Operation *clone) {
  auto lp = dyn_cast<TLELocalPtrOp>(clone);
  if (!lp)
    return;
  bool wasShared = isSharedMemDesc(orig->getOperand(0).getType());
  bool nowShared = isSharedMemDesc(lp.getBuffer().getType());
  if (wasShared == nowShared)
    return;
  auto tensorTy = dyn_cast<RankedTensorType>(lp.getResult().getType());
  if (!tensorTy)
    return;
  auto ptrTy = dyn_cast<triton::PointerType>(tensorTy.getElementType());
  if (!ptrTy)
    return;
  unsigned as = nowShared ? kSharedMemAddrSpace : kLocalMemAddrSpace;
  lp.getResult().setType(RankedTensorType::get(
      tensorTy.getShape(), triton::PointerType::get(ptrTy.getPointeeType(), as),
      tensorTy.getEncoding()));
}

/// The in-body ops `root` transitively depends on, in body order, or failure if
/// the address is not a pure function of the induction variable and of values
/// defined outside the loop. Anything loop-carried disqualifies the copy: the
/// prefetch runs one iteration early, when the carried value does not exist
/// yet.
LogicalResult collectAddressSlice(ArrayRef<Value> roots, Block *body, Value iv,
                                  SmallVectorImpl<Operation *> &slice) {
  DenseSet<Operation *> inSlice;
  DenseSet<Value> seen;
  SmallVector<Value> worklist(roots.begin(), roots.end());
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (!seen.insert(v).second || v == iv)
      continue;
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      if (arg.getOwner() == body)
        return failure(); // loop-carried
      continue;           // defined outside
    }
    Operation *def = v.getDefiningOp();
    if (def->getBlock() != body)
      continue; // loop invariant, reuse as is
    if (!isMemoryEffectFree(def))
      return failure();
    inSlice.insert(def);
    worklist.append(def->getOperands().begin(), def->getOperands().end());
  }
  for (Operation &op : *body)
    if (inSlice.contains(&op))
      slice.push_back(&op);
  return success();
}

/// True if anything other than the staged fill writes `buf`, or if its contents
/// leave through a copy-out. Rotating a buffer that is also a destination would
/// silently send the write to the wrong half.
///
/// [in-place rotation relaxation, allowInPlace =
/// TRITONXPU_TLE_PIPELINE_INPLACE] Two writer shapes are in fact safe under
/// rewriteLoop and may be admitted:
///   * `tt.store` through an out-of-loop `tle_local_ptr` (C8 rematerializes the
///     local_ptr per slot, so the store, cloned with the compute half, lands in
///     the correct slot);
///   * `tle_copy_l2g` (descriptor-form LM->GM) reading buf -- the clone goes
///     through IRMapping so buf->slot[h] is already mapped, and the l2g keeps
///     is_sync=true, i.e. it carries its own mfence, so the slot is drained
///     before the next prefetch overwrites it -- no race.
/// Any other (unrecognized) writer is rejected as before.
///
/// The in/out fold asks with allowInPlace=false: the input slot it aliases onto
/// must be a pure input, or the write-back would be ordered against its own
/// reads (see findInPlaceAlias).
bool bufferIsWrittenOrCopiedOut(Value buf, bool allowInPlace) {
  for (Operation *user : buf.getUsers()) {
    if (isa<TLENormCopyGlobalToLocalOp, TLECopyGlobalToLocalOp>(user))
      continue; // the fill itself
    if (auto lp = dyn_cast<TLELocalPtrOp>(user)) {
      for (Operation *u : lp.getResult().getUsers()) {
        if (isa<triton::LoadOp>(u))
          continue;
        if (allowInPlace && (isa<TLEVStoreOp>(u) || isa<triton::StoreOp>(u)))
          continue; // in-place store (tt.store / tle_vstore): C8 remaps the
                    // local_ptr per half
        return true;
      }
      continue;
    }
    if (isa<TLEVLoadOp, triton::gpu::LocalLoadOp>(user))
      continue;
    if (allowInPlace && isa<TLEVStoreOp>(user))
      continue; // in-place tle_vstore reading the memdesc directly
    if (allowInPlace && isa<TLECopyLocalToGlobalOp>(user) &&
        llvm::is_contained(user->getOperands(), buf))
      continue; // sync copy-out reading the staged buffer: self-draining
    return true;
  }
  return false;
}

/// Where `op` sits in `body` when it is a direct child, else -1. The in/out
/// fold orders reads against the write-back through these indices; a nested op
/// (inside an scf.if, say) has no position in that order, and callers treat -1
/// as "cannot reason about this use" rather than guessing.
int64_t bodyIndex(Operation *op, Block *body) {
  if (op->getBlock() != body)
    return -1;
  int64_t idx = 0;
  for (Operation &o : *body) {
    if (&o == op)
      return idx;
    ++idx;
  }
  return -1;
}

/// Every op that reads or writes a staged buffer, in no particular order.
/// `unsupported` marks a use this pass cannot place: a nested op, a local_ptr
/// with a use other than load/store, or an op kind the pipeline does not model.
/// The in/out fold refuses to fold on an unsupported use -- a write-back that
/// overwrites a live input is silent miscompilation, not a missed optimization.
struct BufferUses {
  SmallVector<Operation *, 4> reads;  // tt.load / tle_vload / local_load
  SmallVector<Operation *, 4> writes; // tt.store / tle_vstore / copy-out
  bool unsupported = false;
};

BufferUses summarizeBufferUses(Value buf, Block *body) {
  BufferUses uses;
  auto add = [&](Operation *op, bool isWrite) {
    if (op->getBlock() != body) {
      uses.unsupported = true;
      return;
    }
    (isWrite ? uses.writes : uses.reads).push_back(op);
  };
  for (Operation *user : buf.getUsers()) {
    if (isa<TLENormCopyGlobalToLocalOp, TLECopyGlobalToLocalOp>(user))
      continue; // the staged fill: producer, not ordered against the compute
    if (auto lp = dyn_cast<TLELocalPtrOp>(user)) {
      for (Operation *u : lp.getResult().getUsers())
        if (isa<triton::LoadOp>(u))
          add(u, false);
        else if (isa<triton::StoreOp, TLEVStoreOp>(u))
          add(u, true);
        else
          uses.unsupported = true;
      continue;
    }
    if (isa<TLEVLoadOp, triton::gpu::LocalLoadOp>(user)) {
      add(user, false);
      continue;
    }
    if (isa<TLEVStoreOp>(user)) {
      add(user, true);
      continue;
    }
    if (isa<TLECopyLocalToGlobalOp, TLENormCopyLocalToGlobalOp>(user)) {
      add(user, true); // the copy-out consumes the tile as its result
      continue;
    }
    uses.unsupported = true;
  }
  return uses;
}

/// The GM address inputs of a staged fill: the pointer tensor for a gather
/// (`tle_normcopy_g2l`) or the descriptor offsets for a TMA copy
/// (`tle_copy_g2l`). These are what must be a pure function of the induction
/// variable and of loop invariants.
SmallVector<Value> copyAddressRoots(Operation *op) {
  if (auto nc = dyn_cast<TLENormCopyGlobalToLocalOp>(op)) {
    SmallVector<Value> roots;
    roots.push_back(nc.getSrcPtrs());
    return roots;
  }
  auto cc = cast<TLECopyGlobalToLocalOp>(op);
  return {cc.getOffsets().begin(), cc.getOffsets().end()};
}

/// Operand index of the destination buffer. The gather copy keeps it fixed at
/// 1; the TMA copy has the variadic `offsets` in front of it.
unsigned copyDstOperandIdx(Operation *op) {
  if (isa<TLENormCopyGlobalToLocalOp>(op))
    return 1;
  return 1 + cast<TLECopyGlobalToLocalOp>(op).getOffsets().size();
}

Value copyDstBuffer(Operation *op) {
  if (auto nc = dyn_cast<TLENormCopyGlobalToLocalOp>(op))
    return nc.getDstBuffer();
  return cast<TLECopyGlobalToLocalOp>(op).getDstBuffer();
}

void copySetIsSync(Operation *op, bool value) {
  if (auto nc = dyn_cast<TLENormCopyGlobalToLocalOp>(op))
    nc.setIsSync(value);
  else
    cast<TLECopyGlobalToLocalOp>(op).setIsSync(value);
}

/// One GM->LM/SM fill selected for staging, plus everything needed to replay it
/// an iteration early.
struct Candidate {
  Operation *copyOp;
  LocalAllocOp allocOp;
  bool originIsShared = false;
  unsigned perCoreBytes = 0;
  /// Address computation inside the body, in body order.
  SmallVector<Operation *> addressSlice;
  /// `tle_local_ptr` ops on this buffer defined outside the loop. They have to
  /// be rematerialized per half, since each half reads a different slot (C8).
  SmallVector<Operation *> outerPtrOps;
  /// `2H` buffer handles: `[cur_0..cur_{H-1}, nxt_0..nxt_{H-1}]`.
  SmallVector<Value> slots;
  /// [output staging, TRITONXPU_TLE_PIPELINE_OUT=1] This candidate is a
  /// copy-OUT (l2g), not an input fill (g2l). The output l2g is not prefetched
  /// in the prologue and has no emitHalf prefetch; compute writes the result
  /// into the cur slot, the l2g copies it out and, staying is_sync=true, drains
  /// the slot before the next round reuses it.
  bool isOutput = false;
  /// The rotated LM buffer: the g2l's dst / the l2g's src. Used uniformly for
  /// the per-slot remapping.
  Value stagedBuffer;
  /// For output reuse, the index of the input candidate it aliases onto (the
  /// slot of cands[aliasIdx]).
  unsigned aliasIdx = 0;
};

} // namespace

struct TritonXPUTLEPipelinePass
    : public impl::TritonXPUTLEPipelineBase<TritonXPUTLEPipelinePass> {
  using impl::TritonXPUTLEPipelineBase<
      TritonXPUTLEPipelinePass>::TritonXPUTLEPipelineBase;

  TritonXPUTLEPipelinePass() = default;

  /// Everything pipelineLoop decides about a loop, in one place: whether it can
  /// be pipelined at all, at what depth, and whether its copy-out folds into an
  /// input rotation slot. Defined here because collectBaseFootprint (the budget
  /// pre-pass) replays the same decisions; keep the two in lockstep by going
  /// through planLoop, never by re-deriving a criterion.
  struct LoopPlan {
    SmallVector<Candidate> cands;
    int64_t step = 0;
    unsigned H = 1;
    bool hasOutReuse = false;
    Candidate outReuse;
  };

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    unsigned groupSize = triton::gpu::TritonGPUDialect::getThreadsPerWarp(mod);
    for (auto func : mod.getOps<triton::FuncOp>())
      runOnFunc(func, groupSize);
  }

  /// Baseline footprint of `func`, split by space. LM is replicated per core so
  /// it is charged per core; an SM region is a single cluster-wide block, so it
  /// is charged 64x. Mixing the two units up mis-budgets by 64x.
  /// Is this alloc destined for cluster shared memory?
  ///
  /// Two ways to tell, and at THIS point in the pipeline only the second one
  /// works: `tritonxpu-tle-sm-alloc` (which rewrites the memdesc's space to
  /// `#triton_xpu.smem`, so that `isSharedMemDesc` answers true) runs *after*
  /// `tritonxpu-tle-pipeline` -- see the pass order in `backend/compiler.py`
  /// (core-tiling -> pipeline -> legalize -> **sm-alloc**).  Until it does, a
  /// `scope=smem` buffer still carries the default shared space and is only
  /// identifiable by the discardable attribute the TLE frontend stamped on it
  /// (`xpu.mem_scope = "smem"`, same marker `TLESharedMemAlloc` itself keys
  /// on).
  ///
  /// Missing the attribute made `collectBaseFootprint` charge every SM weight
  /// buffer against the **LM** budget, using its pre-tiling (whole-array)
  /// shape.  Concrete consequence seen on a large dense LayerNorm kernel: it
  /// reports `per-core local memory (10240 B) exceeds the 8000 B budget` with
  /// its 2 weights in SM, while the very same kernel with both weights in
  /// LM needs only 5120 B and compiles -- i.e. moving a buffer *out* of LM made
  /// the LM budget check fail.
  static bool allocIsShared(LocalAllocOp alloc) {
    if (isSharedMemDesc(alloc.getType()))
      return true;
    auto scope = alloc->getAttrOfType<StringAttr>("xpu.mem_scope");
    return scope && scope.getValue() == "smem";
  }

  /// A `scope=smem` weight buffer is ONE cluster-wide copy of the whole array
  /// (`TLESharedMemAlloc` sizes it `align64(numElems * elemBytes)` and stacks
  /// it down from the top of SM), so it belongs in NEITHER accumulator here:
  /// this pass's `lmBytes` / `smPerCoreBytes` are *per-core slice* units --
  /// note the `sm * kCoresPerCluster` in `fitBudget` -- because they describe
  /// the staged slots the pipeline itself creates.  Charging a whole-array
  /// buffer into `smPerCoreBytes` and then multiplying by 64 over-counts it by
  /// ~64x (concretely: a dense LayerNorm kernel's two `[4096] fp32` weights, 32
  /// KB per cluster in reality, were reported as `per-cluster shared memory
  /// 524288 bytes (8192 per core x 64 cores)`).  These buffers already have
  /// their own authoritative check at the end of `TLESharedMemAlloc` (the 128
  /// KB staging window above the reduce/scan scratch), and they are never
  /// pipeline candidates, so skip them.
  ///
  /// WARNING consistency: `collectCandidates` must exclude these buffers too
  /// (it cannot skip them only here while still letting them reach
  /// `fitBudget`'s `sm -= perCoreBytes` -- `sm` is `unsigned`, so subtracting
  /// from 0 underflows); see the explicit `return` in `collectCandidates`.
  ///
  /// [in/out reuse, seed] Structurally fold-shaped output alloc: the loop has a
  /// single copy-out whose src is an out-of-loop LM buffer, and some staged
  /// input candidate shares that l2g's GM descriptor (in-place write-back of
  /// the same tensor). This is only the SEED for the budget discount below --
  /// every pipelineLoop early exit, including fitBudget, is replayed by
  /// planLoop in collectBaseFootprint, which drops the seed again unless the
  /// loop really pipelines with the fold. Deliberately budget-free: the seed
  /// must not depend on the footprint it feeds.
  LocalAllocOp foldShapedOutputAlloc(scf::ForOp forOp, unsigned groupSize) {
    static const bool reuseEn =
        mlir::triton::tools::getBoolEnv("TRITONXPU_TLE_PIPELINE_OUT");
    if (!reuseEn)
      return nullptr;
    Candidate oc;
    if (!findOutputCandidate(forOp, groupSize, oc))
      return nullptr;
    SmallVector<Candidate> cands;
    if (failed(collectCandidates(forOp, groupSize, cands,
                                 /*emitRemarks=*/false)))
      return nullptr;
    Value odesc = oc.copyOp->getOperand(0);
    for (const Candidate &c : cands)
      if (c.copyOp->getOperand(0) == odesc && c.allocOp != oc.allocOp)
        return oc.allocOp;
    return nullptr;
  }

  /// One full-function footprint walk, charging every alloc except the ones in
  /// `folded` (which rewriteLoop will erase).
  ///
  /// A `scope=smem` weight buffer is ONE cluster-wide copy of the whole array
  /// (`TLESharedMemAlloc` sizes it `align64(numElems * elemBytes)` and stacks
  /// it down from the top of SM), so it belongs in NEITHER accumulator here:
  /// this pass's `lmBytes` / `smPerCoreBytes` are *per-core slice* units --
  /// note the `sm * kCoresPerCluster` in `fitBudget` -- because they describe
  /// the staged slots the pipeline itself creates.  Charging a whole-array
  /// buffer into `smPerCoreBytes` and then multiplying by 64 over-counts it by
  /// ~64x (measured: the 32768x2544 kernel's two `[4096] fp32` weights, 32 KB
  /// per cluster in reality, were reported as `per-cluster shared memory 524288
  /// bytes (8192 per core x 64 cores)`).  These buffers already have their own
  /// authoritative check at the end of `TLESharedMemAlloc` (the 128 KB staging
  /// window above the reduce/scan scratch), and they are never pipeline
  /// candidates, so skip them.
  ///
  /// WARNING consistency: `collectCandidates` must exclude these buffers too
  /// (it cannot skip them only here while still letting them reach
  /// `fitBudget`'s `sm -= perCoreBytes` -- `sm` is `unsigned`, so subtracting
  /// from 0 underflows); see the explicit `return` in `collectCandidates`.
  static void computeBaseFootprint(triton::FuncOp func, unsigned groupSize,
                                   const DenseSet<Operation *> &folded,
                                   unsigned &lmBytes,
                                   unsigned &smPerCoreBytes) {
    lmBytes = 0;
    smPerCoreBytes = 0;
    func.walk([&](LocalAllocOp alloc) {
      if (allocIsShared(alloc) && !isSharedMemDesc(alloc.getType()))
        return; // cluster-wide `scope=smem` buffer -- different unit, see above
      if (folded.contains(alloc.getOperation()))
        return; // folded into an input slot: no separate LM, not budgeted
      unsigned bytes = getPerCoreBytes(alloc, groupSize);
      if (isSharedMemDesc(alloc.getType()))
        smPerCoreBytes += bytes;
      else
        lmBytes += bytes;
    });
  }

  /// Baseline footprint of `func`, split by space, used by the hard gate in
  /// runOnFunc and threaded into every fitBudget.
  ///
  /// [in/out reuse] A folded output alloc is erased by rewriteLoop, so charging
  /// it would reject kernels that only fit after the fold -- but the discount
  /// is only valid for a loop that actually pipelines AND folds, and that
  /// decision
  /// (`planLoop`) needs the footprint being computed. Iterate to a fixed point:
  /// seed with every fold-shaped output (the widest possible set) and drop the
  /// loops the planner rejects. Dropping a discount only raises the footprint,
  /// which can only make other loops fail, so the iteration is monotone and
  /// terminates. The surviving set is exactly the folds the rewrite applies --
  /// every early exit (pipelined attr, `enable`, stages, step, nested, raw,
  /// candidate collection, depth fallback, fitBudget) is replayed by planLoop
  /// -- so the hard gate in runOnFunc never under-counts a buffer that will
  /// still be allocated at runtime.
  void collectBaseFootprint(triton::FuncOp func, unsigned groupSize,
                            unsigned &lmBytes, unsigned &smPerCoreBytes) {
    static const bool reuseEn =
        mlir::triton::tools::getBoolEnv("TRITONXPU_TLE_PIPELINE_OUT");
    if (!enable || !reuseEn) {
      // No rewrite runs (or no fold is enabled), so every alloc is real.
      DenseSet<Operation *> none;
      computeBaseFootprint(func, groupSize, none, lmBytes, smPerCoreBytes);
      return;
    }

    SmallVector<std::pair<scf::ForOp, Operation *>> foldCandidates;
    func.walk([&](scf::ForOp forOp) {
      if (LocalAllocOp a = foldShapedOutputAlloc(forOp, groupSize))
        foldCandidates.emplace_back(forOp, a.getOperation());
    });
    DenseSet<Operation *> folded;
    for (auto &p : foldCandidates)
      folded.insert(p.second);

    while (true) {
      computeBaseFootprint(func, groupSize, folded, lmBytes, smPerCoreBytes);
      bool dropped = false;
      for (auto &p : foldCandidates) {
        if (!folded.contains(p.second))
          continue;
        std::optional<LoopPlan> plan = planLoop(
            p.first, groupSize, lmBytes, smPerCoreBytes, /*emitRemarks=*/false);
        if (!plan || !plan->hasOutReuse ||
            plan->outReuse.allocOp.getOperation() != p.second) {
          folded.erase(p.second);
          dropped = true;
        }
      }
      if (!dropped)
        return;
    }
  }

  void runOnFunc(triton::FuncOp func, unsigned groupSize) {
    // Baseline footprint is computed once here and threaded into fitBudget;
    // recomputing it per loop is a full-function walk on every iteration.
    unsigned lmBase = 0, smBase = 0;
    collectBaseFootprint(func, groupSize, lmBase, smBase);

    // Budget checks run even with `enable=false`: this is the XRE/allocator's
    // hard limit on the kernel as written, not a pipeline artifact. A kernel
    // whose baseline does not fit cannot be rescued by staging (the rotated
    // slots only ADD memory), so fail loudly regardless of the pass being off.
    if (lmBase > lmBytesLimit) {
      func.emitError() << localMemBudgetMessage(lmBase, lmBytesLimit);
      signalPassFailure();
      return;
    }
    if (smBase * kCoresPerCluster > kSharedMemBudgetBytes) {
      func.emitError() << sharedMemBudgetMessage(smBase);
      signalPassFailure();
      return;
    }

    if (!enable)
      return;

    // Post-order: inner loops first, so an outer loop still sees valid bodies.
    SmallVector<scf::ForOp> loops;
    func.walk([&](scf::ForOp forOp) { loops.push_back(forOp); });
    for (scf::ForOp forOp : loops)
      pipelineLoop(forOp, groupSize, lmBase, smBase);
  }

  /// All of pipelineLoop's decisions, without touching the IR. `emitRemarks`
  /// keeps the budget pre-pass in collectBaseFootprint quiet; the real run
  /// emits the remarks exactly once. Returns nullopt when the loop is left
  /// alone.
  std::optional<LoopPlan> planLoop(scf::ForOp forOp, unsigned groupSize,
                                   unsigned lmBase, unsigned smBase,
                                   bool emitRemarks) {
    if (!enable)
      return std::nullopt;
    if (forOp->hasAttr(kPipelinedAttrName))
      return std::nullopt;

    unsigned stages = numStages;
    if (auto attr = forOp->getAttrOfType<IntegerAttr>(kNumStagesAttrName))
      stages = attr.getInt();
    if (stages < 2)
      return std::nullopt; // pipelining off for this loop, and that is not
                           // worth a remark

    std::optional<int64_t> step = getConstantIntValue(forOp.getStep());
    if (!step || *step <= 0) {
      if (emitRemarks)
        forOp.emitRemark() << "loop step is not a positive constant";
      return std::nullopt;
    }

    Block *body = forOp.getBody();
    bool nested = false, hasRaw = false;
    body->walk([&](Operation *op) {
      if (isa<LoopLikeOpInterface>(op))
        nested = true;
      if (isa<RawOp>(op))
        hasRaw = true;
    });
    if (nested) {
      if (emitRemarks)
        forOp.emitRemark() << "loop body contains a nested loop";
      return std::nullopt;
    }
    if (hasRaw) {
      if (emitRemarks)
        forOp.emitRemark() << "loop body contains triton_xpu.raw, whose memory "
                              "effects are unknown (C21)";
      return std::nullopt;
    }

    if (stages > kMaxStages) {
      if (emitRemarks)
        forOp.emitRemark() << "num_stages " << stages << " exceeds the "
                           << kMaxStages
                           << " stages this pass can honour: mfence is a bulk "
                              "drain, so each of the "
                           << kNumStagedSpaces
                           << " staged memory space(s) supports depth 1; "
                              "clamping to "
                           << kMaxStages;
      stages = kMaxStages;
    }

    LoopPlan plan;
    plan.step = *step;
    if (failed(collectCandidates(forOp, groupSize, plan.cands, emitRemarks)))
      return std::nullopt;

    unsigned H = stages - 1;
    if (H >= 2 && llvm::any_of(plan.cands, [](const Candidate &c) {
          return c.originIsShared;
        })) {
      if (emitRemarks)
        forOp.emitRemark()
            << "depth 2 alternates memory spaces, so every "
               "staged buffer must start in lm; this loop stages "
               "one from sm, falling back to depth 1";
      H = 1;
    }

    // [in/out reuse, TRITONXPU_TLE_PIPELINE_OUT=1, off by default] Alias the
    // output l2g's source buffer onto the rotation slot of the input it writes
    // back in place, so no separate output LM is allocated; the store and the
    // l2g are redirected onto that slot and the now-dead output alloc is
    // erased. findInPlaceAlias owns the full eligibility rule (desc match,
    // LM-only, input dead before the write-back).
    plan.hasOutReuse =
        findInPlaceAlias(forOp, groupSize, plan.cands, plan.outReuse);
    if (plan.hasOutReuse && H > 1) {
      // Depth 2 alternates halves through SM, but the write-back is an LM->GM
      // copy through the aliased input slot -- the fold's eligibility check and
      // the l2g assume LM. A folded loop therefore runs at depth 1, where every
      // slot stays in its origin space (LM). This costs no LM: depth 1 and
      // depth 2 both keep two LM slots per candidate.
      if (emitRemarks)
        forOp.emitRemark() << "in/out reuse writes back through an lm slot, so "
                              "the folded loop runs at depth 1";
      H = 1;
    }

    if (failed(fitBudget(forOp, plan.cands, H, lmBase, smBase, emitRemarks)))
      return std::nullopt;
    plan.H = H;
    return plan;
  }

  void pipelineLoop(scf::ForOp forOp, unsigned groupSize, unsigned lmBase,
                    unsigned smBase) {
    std::optional<LoopPlan> plan =
        planLoop(forOp, groupSize, lmBase, smBase, /*emitRemarks=*/true);
    if (!plan)
      return;
    rewriteLoop(forOp, plan->cands, plan->H, plan->step,
                plan->hasOutReuse ? &plan->outReuse : nullptr);
    LLVM_DEBUG(llvm::dbgs() << "[tle-pipeline] pipelined loop @" << forOp
                            << ": H=" << plan->H
                            << ", staged=" << plan->cands.size() << "\n");
  }

  /// Find the loop body's single copy-out (l2g) whose src buffer is an
  /// out-of-loop LM alloc used only by an out-of-loop local_ptr (for the store)
  /// plus this l2g. Builds an isOutput Candidate. Returns false when that does
  /// not hold (more than one l2g / src is not an out-of-loop LM alloc / some
  /// other user / the buffer is not write-only in the loop).
  bool findOutputCandidate(scf::ForOp forOp, unsigned groupSize,
                           Candidate &oc) {
    Block *body = forOp.getBody();
    TLECopyLocalToGlobalOp l2g;
    unsigned n = 0;
    body->walk([&](TLECopyLocalToGlobalOp op) {
      if (op->getBlock() == body) {
        l2g = op;
        ++n;
      }
    });
    if (!l2g || n != 1)
      return false;
    Value src = l2g.getSrcBuffer();
    auto alloc = src.getDefiningOp<LocalAllocOp>();
    if (!alloc || forOp->isAncestor(alloc))
      return false;
    if (isSharedMemDesc(alloc.getType()))
      return false; // the output slot must live in LM
    for (Operation *user : src.getUsers()) {
      if (user == l2g.getOperation())
        continue;
      if (forOp->isAncestor(user)) {
        // A second fill into the staging buffer would be redirected onto the
        // alias slot along with the store and the l2g (the fold remaps the
        // buffer wholesale), so the loop would load the wrong tensor into the
        // input slot. Only result stores may touch the buffer in the loop.
        if (isa<TLENormCopyGlobalToLocalOp, TLECopyGlobalToLocalOp>(user))
          return false;
        continue;
      }
      auto lp = dyn_cast<TLELocalPtrOp>(user);
      if (!lp)
        return false;
      for (Operation *u : lp.getResult().getUsers())
        if (!forOp->isAncestor(u))
          return false; // local_ptr may only be used by stores inside the loop
      oc.outerPtrOps.push_back(lp);
    }
    // The staging buffer is write-only inside the loop: result stores and then
    // the one copy-out. A load would observe whatever the previous iteration
    // left in the buffer, and a store after the copy-out would be copied out a
    // round late (or never) -- the fold would change what the l2g reads in both
    // cases because the slot carries this iteration's input tile. Reject.
    BufferUses uses = summarizeBufferUses(src, body);
    if (uses.unsupported || !uses.reads.empty())
      return false;
    int64_t l2gIdx = bodyIndex(l2g.getOperation(), body);
    int64_t firstStoreIdx = -1;
    int64_t lastStoreIdx = -1;
    unsigned copiesOut = 0;
    for (Operation *w : uses.writes) {
      int64_t idx = bodyIndex(w, body);
      if (idx < 0)
        return false;
      if (isa<TLECopyLocalToGlobalOp, TLENormCopyLocalToGlobalOp>(w)) {
        ++copiesOut;
        continue;
      }
      if (firstStoreIdx < 0)
        firstStoreIdx = idx;
      lastStoreIdx = idx;
    }
    // Exactly the one l2g, at least one store, and the copy-out after all of
    // them: the l2g must carry this iteration's result.
    if (copiesOut != 1 || firstStoreIdx < 0 || lastStoreIdx > l2gIdx)
      return false;
    oc.isOutput = true;
    oc.copyOp =
        l2g.getOperation(); // in an output candidate, copyOp holds the l2g
    oc.allocOp = alloc;
    oc.stagedBuffer = src;
    oc.originIsShared = false;
    oc.perCoreBytes = getPerCoreBytes(alloc, groupSize);
    return true;
  }

  /// [in/out reuse, TRITONXPU_TLE_PIPELINE_OUT] Whether this loop's copy-out
  /// can be folded into an input rotation slot. Owns the whole eligibility rule
  /// so that pipelineLoop (which rewrites) and collectBaseFootprint (which
  /// discounts the erased output alloc) cannot drift apart:
  ///   * one write-only output buffer whose stores all precede the copy-out
  ///     (findOutputCandidate);
  ///   * a staged input candidate on the same GM descriptor, a distinct buffer,
  ///     and LM-origin: depth-1 slots keep the origin space, and the write-back
  ///     store/l2g is only defined for LM;
  ///   * every read of that input precedes the first redirected write. The slot
  ///     is dead as an input the moment compute writes the result into it; a
  ///     read after that point would observe the result instead of the input
  ///     tile, so a fold with a live input slot is rejected outright (silent
  ///     miscompilation, not a missed optimization).
  bool findInPlaceAlias(scf::ForOp forOp, unsigned groupSize,
                        ArrayRef<Candidate> cands, Candidate &outReuse) {
    static const bool reuseEn =
        mlir::triton::tools::getBoolEnv("TRITONXPU_TLE_PIPELINE_OUT");
    if (!reuseEn || cands.empty())
      return false;
    if (!findOutputCandidate(forOp, groupSize, outReuse))
      return false;
    Block *body = forOp.getBody();
    BufferUses outUses = summarizeBufferUses(outReuse.stagedBuffer, body);
    if (outUses.unsupported || !outUses.reads.empty())
      return false;
    int64_t firstWrite = std::numeric_limits<int64_t>::max();
    for (Operation *w : outUses.writes) {
      int64_t idx = bodyIndex(w, body);
      if (idx < 0)
        return false;
      firstWrite = std::min(firstWrite, idx);
    }
    Value odesc = outReuse.copyOp->getOperand(0);
    for (unsigned i = 0; i < cands.size(); ++i) {
      const Candidate &in = cands[i];
      if (in.copyOp->getOperand(0) != odesc || in.allocOp == outReuse.allocOp)
        continue; // not an in-place write-back of the same tensor
      if (in.originIsShared)
        continue; // the write-back slot must stay in LM
      BufferUses inUses = summarizeBufferUses(in.stagedBuffer, body);
      if (inUses.unsupported || !inUses.writes.empty())
        continue; // the alias slot must be a pure input buffer
      int64_t lastRead = -1;
      bool ordered = true;
      for (Operation *r : inUses.reads) {
        int64_t idx = bodyIndex(r, body);
        if (idx < 0) {
          ordered = false;
          break;
        }
        lastRead = std::max(lastRead, idx);
      }
      if (!ordered || lastRead >= firstWrite)
        continue; // a read would observe the write-back
      outReuse.aliasIdx = i;
      return true;
    }
    return false;
  }

  /// Every GM->LM/SM fill in `forOp` that can be moved an iteration early, with
  /// a remark on each one that cannot. Fails only when nothing is stageable.
  LogicalResult collectCandidates(scf::ForOp forOp, unsigned groupSize,
                                  SmallVectorImpl<Candidate> &cands,
                                  bool emitRemarks = true) {
    Block *body = forOp.getBody();
    Value iv = forOp.getInductionVar();
    static const bool inplaceAllowed =
        mlir::triton::tools::getBoolEnv("TRITONXPU_TLE_PIPELINE_INPLACE");

    auto isStagedFill = [](Operation *op) {
      return isa<TLENormCopyGlobalToLocalOp, TLECopyGlobalToLocalOp>(op);
    };

    DenseMap<Value, unsigned> fillCount;
    body->walk([&](Operation *op) {
      if (isStagedFill(op)) {
        ++fillCount[copyDstBuffer(op)];
      }
    });

    body->walk([&](Operation *op) {
      if (!isStagedFill(op))
        return;
      if (op->getBlock() != body) {
        if (emitRemarks)
          op->emitRemark() << "copy is nested inside a region (predicated "
                              "copies are not staged)";
        return;
      }
      Value dst = copyDstBuffer(op);
      auto alloc = dst.getDefiningOp<LocalAllocOp>();
      if (!alloc || forOp->isAncestor(alloc)) {
        if (emitRemarks)
          op->emitRemark()
              << "destination buffer is not a ttg.local_alloc outside the loop";
        return;
      }
      // A cluster-wide `scope=smem` buffer (see `allocIsShared`) is ONE copy of
      // the whole array, charged by `TLESharedMemAlloc` in **cluster** units,
      // so it is not a budget participant here at all: `collectBaseFootprint`
      // skips it (both accumulators) and `fitBudget` must therefore never see
      // it either -- otherwise `sm` starts at 0 and `sm -= perCoreBytes`
      // underflows (both are `unsigned`).  Exclude it explicitly rather than
      // relying on the current shapes never staging an SM fill.
      if (allocIsShared(alloc) && !isSharedMemDesc(alloc.getType())) {
        if (emitRemarks)
          op->emitRemark()
              << "cluster-wide scope=smem buffer is not a pipeline "
                 "candidate";
        return;
      }
      if (fillCount.lookup(dst) > 1) {
        if (emitRemarks)
          op->emitRemark()
              << "destination buffer is filled more than once in the loop body";
        return;
      }
      if (bufferIsWrittenOrCopiedOut(dst, inplaceAllowed)) {
        if (emitRemarks)
          op->emitRemark()
              << "destination buffer is also written or copied out";
        return;
      }
      Candidate c;
      if (failed(collectAddressSlice(copyAddressRoots(op), body, iv,
                                     c.addressSlice))) {
        if (emitRemarks)
          op->emitRemark() << "copy address does not depend only on the "
                              "induction variable and loop invariants";
        return;
      }
      for (Operation *user : dst.getUsers()) {
        if (user == op || forOp->isAncestor(user))
          continue;
        auto lp = dyn_cast<TLELocalPtrOp>(user);
        if (!lp || llvm::any_of(lp.getResult().getUsers(), [&](Operation *u) {
              return !forOp->isAncestor(u);
            })) {
          if (emitRemarks)
            op->emitRemark() << "destination buffer is used outside the loop";
          return;
        }
        c.outerPtrOps.push_back(lp);
      }
      c.copyOp = op;
      c.allocOp = alloc;
      c.stagedBuffer = dst;
      // Only count buffers whose space has been rewritten to `#triton_xpu.smem`
      // (= a true per-core slice, in the same unit as `fitBudget`). A
      // cluster-wide buffer carrying only the `xpu.mem_scope` attribute already
      // returned at the explicit exclusion above and never reaches this line.
      c.originIsShared = isSharedMemDesc(alloc.getType());
      c.perCoreBytes = getPerCoreBytes(alloc, groupSize);
      cands.push_back(std::move(c));
    });

    if (cands.empty()) {
      if (emitRemarks)
        forOp.emitRemark() << "no stageable GM->LM copy in the loop";
      return failure();
    }
    return success();
  }

  /// Shrink `H` until the staged slots fit both budgets. Fails when even depth
  /// 1 does not fit, in which case the loop is left alone. `lmBase`/`smBase`
  /// are the function's baseline footprint, computed once in runOnFunc.
  LogicalResult fitBudget(scf::ForOp forOp, ArrayRef<Candidate> cands,
                          unsigned &H, unsigned lmBase, unsigned smBase,
                          bool emitRemarks) {
    while (true) {
      unsigned lm = lmBase, sm = smBase;
      for (const Candidate &c : cands) {
        (c.originIsShared ? sm : lm) -= c.perCoreBytes;
        for (unsigned k = 0, e = 2 * H; k < e; ++k)
          (slotIsShared(k % H, H, c.originIsShared) ? sm : lm) +=
              c.perCoreBytes;
      }
      if (lm <= lmBytesLimit && sm * kCoresPerCluster <= kSharedMemBudgetBytes)
        return success();

      bool canDowngrade = H > 1;
      std::string msg = lm > lmBytesLimit
                            ? localMemBudgetMessage(lm, lmBytesLimit)
                            : sharedMemBudgetMessage(sm);
      msg += " after double buffering";
      if (canDowngrade)
        msg += "; falling back to depth " + std::to_string(H - 1);
      if (emitRemarks)
        forOp.emitRemark() << msg;
      if (!canDowngrade)
        return failure();
      --H;
    }
  }

  void rewriteLoop(scf::ForOp forOp, SmallVectorImpl<Candidate> &cands,
                   unsigned H, int64_t stepConst, Candidate *outReuse) {
    MLIRContext *ctx = forOp.getContext();
    Location loc = forOp.getLoc();
    Value lb = forOp.getLowerBound(), ub = forOp.getUpperBound();
    Value origStep = forOp.getStep();
    Value origIV = forOp.getInductionVar();
    Type ivType = origIV.getType();
    // The prologue's arith::AddIOp and the scaled-step arith::constant below
    // both require an integer induction variable. scf.for also permits index,
    // which would trip a cast deep inside Builder::getIntegerAttr -- fail
    // early and mention what actually broke.
    assert(isa<IntegerType>(ivType) &&
           "TLE pipeline requires an integer scf.for induction variable");
    Block *body = forOp.getBody();
    unsigned nSlots = 2 * H;
    unsigned numOrig = forOp.getInitArgs().size();

    OpBuilder b(forOp);

    // Slots. Slot 0 reuses the kernel's own alloc; the rest are clones, not
    // fresh `create<>`s, so that the discardable `xpu.tile_layout` survives
    // (C18) -- losing it silently falls back to the legacy flat cut.
    for (Candidate &c : cands) {
      c.slots.assign({c.allocOp.getResult()});
      Operation *prev = c.allocOp;
      for (unsigned k = 1; k < nSlots; ++k) {
        Operation *clone = c.allocOp->clone();
        b.setInsertionPointAfter(prev);
        b.insert(clone);
        bool shared = slotIsShared(k % H, H, c.originIsShared);
        if (shared != c.originIsShared) {
          auto t = cast<MemDescType>(clone->getResult(0).getType());
          clone->getResult(0).setType(memDescWithSpace(t, shared));
        }
        c.slots.push_back(clone->getResult(0));
        prev = clone;
      }
    }
    b.setInsertionPoint(forOp);

    // Address computations feeding only a staged copy would land in the compute
    // half as dead code; the prefetch clones them itself with a shifted offset.
    DenseSet<Operation *> skipInCompute;
    for (Candidate &c : cands)
      if (!c.isOutput)
        skipInCompute.insert(
            c.copyOp); // the output l2g must stay in the body to be cloned
    for (Operation &op : llvm::reverse(*body)) {
      if (skipInCompute.contains(&op) || op.getNumResults() == 0 ||
          op.use_empty() || !isMemoryEffectFree(&op))
        continue;
      if (llvm::all_of(op.getUsers(),
                       [&](Operation *u) { return skipInCompute.contains(u); }))
        skipInCompute.insert(&op);
    }

    // Replay one round of fills at offset `off` into `dsts`, asynchronously.
    auto issue = [&](OpBuilder &ib, Value off, ArrayRef<Value> dsts) {
      IRMapping map;
      map.map(origIV, off);
      for (unsigned ci = 0; ci < cands.size(); ++ci) {
        if (cands[ci].isOutput)
          continue; // outputs are not prefetched: compute writes them, then
                    // they copy out asynchronously
        for (Operation *op : cands[ci].addressSlice)
          if (!map.lookupOrNull(op->getResult(0)))
            ib.clone(*op, map);
        Operation *nc = ib.clone(*cands[ci].copyOp, map);
        nc->setOperand(copyDstOperandIdx(cands[ci].copyOp), dsts[ci]);
        copySetIsSync(nc, false);
      }
    };

    // Prologue: fill `cur_h` for every half, each guarded so a short trip count
    // cannot read past the end.
    for (unsigned h = 0; h < H; ++h) {
      Value off = h == 0 ? lb : b.create<arith::AddIOp>(loc, lb, origStep);
      Value guard =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, off, ub);
      auto ifOp = b.create<scf::IfOp>(loc, guard, /*withElseRegion=*/false);
      OpBuilder ib(ifOp.thenYield());
      SmallVector<Value> dsts;
      for (Candidate &c : cands)
        dsts.push_back(c.slots[h]);
      issue(ib, off, dsts);
    }

    // Step multiples the body needs. Only `H <= 2` is reachable, so the
    // prologue never needs anything past 1x.
    std::set<unsigned> mults;
    for (unsigned h = 1; h < H; ++h)
      mults.insert(h);
    mults.insert(H);
    for (unsigned h = 0; h < H; ++h)
      mults.insert(H + h);
    DenseMap<unsigned, Value> scaled;
    for (unsigned m : mults) {
      if (m == 1)
        continue;
      scaled[m] = b.create<arith::ConstantOp>(
          loc, b.getIntegerAttr(ivType, (int64_t)m * stepConst));
    }
    auto scaledStep = [&](unsigned m) -> Value {
      return m == 1 ? origStep : scaled.lookup(m);
    };

    SmallVector<Value> initArgs(forOp.getInitArgs());
    for (Candidate &c : cands)
      initArgs.append(c.slots.begin(), c.slots.end());
    auto newFor = b.create<scf::ForOp>(loc, lb, ub, scaledStep(H), initArgs);
    Block *nb = newFor.getBody();
    Value newIV = newFor.getInductionVar();

    SmallVector<SmallVector<Value>> slotArgs(cands.size());
    unsigned argIdx = 1 + numOrig;
    for (unsigned ci = 0; ci < cands.size(); ++ci)
      for (unsigned k = 0; k < nSlots; ++k)
        slotArgs[ci].push_back(nb->getArgument(argIdx++));

    // One half: drain, then prefetch, then compute. Draining first is not a
    // style choice -- `tle_wait` is a bulk drain, so a prefetch issued before
    // it would be swallowed by the very wait meant to cover the previous fill.
    auto emitHalf = [&](OpBuilder &hb, unsigned h, Value computeOff,
                        ArrayRef<Value> in) -> SmallVector<Value> {
      std::set<unsigned> masks;
      for (Candidate &c : cands) {
        if (c.isOutput)
          continue; // the output's drain is on GM and sits before the l2g, not
                    // in the top-of-body input drain
        masks.insert(slotIsShared(h, H, c.originIsShared)
                         ? kSharedMemWaitMask
                         : static_cast<unsigned>(waitMask));
      }
      for (unsigned m : masks)
        hb.create<TLEWaitOp>(loc, hb.getI32IntegerAttr(m));

      Value poff = hb.create<arith::AddIOp>(loc, newIV, scaledStep(H + h));
      Value pguard =
          hb.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, poff, ub);
      auto pif = hb.create<scf::IfOp>(loc, pguard, /*withElseRegion=*/false);
      SmallVector<Value> dsts;
      for (unsigned ci = 0; ci < cands.size(); ++ci)
        dsts.push_back(slotArgs[ci][H + h]);
      OpBuilder ib(pif.thenYield());
      issue(ib, poff, dsts);

      IRMapping map;
      map.map(origIV, computeOff);
      for (unsigned i = 0; i < in.size(); ++i)
        map.map(body->getArgument(1 + i), in[i]);
      for (unsigned ci = 0; ci < cands.size(); ++ci)
        map.map(cands[ci].stagedBuffer, slotArgs[ci][h]);
      // in/out reuse: the output buffer aliases onto the input's current slot
      // (in-place write-back). The store and the l2g (both in the body) are
      // redirected to the input slot through this map; the l2g stays sync and
      // opens no separate output LM. planLoop keeps a folded loop at depth 1
      // and only aliases an LM-origin input, so every slot this can land on is
      // LM
      // -- which is what the write-back's store/l2g lowering requires.
      if (outReuse) {
        assert(!slotIsShared(h, H, cands[outReuse->aliasIdx].originIsShared) &&
               "in/out reuse assumes the aliased slot stays in lm");
        map.map(outReuse->stagedBuffer, slotArgs[outReuse->aliasIdx][h]);
      }
      // C8: `tle_local_ptr` discards its indices and lowers to a constant gep,
      // so there is one per slot and the loop-invariant ones must come back in.
      for (Candidate &c : cands)
        for (Operation *lp : c.outerPtrOps)
          retypeLocalPtr(lp, hb.clone(*lp, map));
      if (outReuse)
        for (Operation *lp : outReuse->outerPtrOps)
          retypeLocalPtr(
              lp,
              hb.clone(*lp, map)); // the output's local_ptr -> the input slot
      for (Operation &op : body->without_terminator())
        if (!skipInCompute.contains(&op))
          retypeLocalPtr(&op, hb.clone(op, map));

      SmallVector<Value> out;
      for (Value v : body->getTerminator()->getOperands())
        out.push_back(map.lookupOrDefault(v));
      return out;
    };

    // Halves 1..H-1 run one original iteration further along, so they need
    // their own guard. When the loop carries values the guard has to forward
    // them through an else branch.
    OpBuilder bb = OpBuilder::atBlockBegin(nb);
    SmallVector<Value> carried(nb->getArguments().begin() + 1,
                               nb->getArguments().begin() + 1 + numOrig);
    SmallVector<Type> carriedTypes(forOp.getResultTypes());
    for (unsigned h = 0; h < H; ++h) {
      if (h == 0) {
        carried = emitHalf(bb, 0, newIV, carried);
        continue;
      }
      Value off = bb.create<arith::AddIOp>(loc, newIV, scaledStep(h));
      Value guard =
          bb.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, off, ub);
      if (carried.empty()) {
        auto ifOp = bb.create<scf::IfOp>(loc, guard, /*withElseRegion=*/false);
        OpBuilder ib(ifOp.thenYield());
        emitHalf(ib, h, off, carried);
        continue;
      }
      // Non-empty result types means scf::IfOp::build creates no terminators.
      auto ifOp = bb.create<scf::IfOp>(loc, carriedTypes, guard,
                                       /*withElseRegion=*/true);
      OpBuilder ib = OpBuilder::atBlockEnd(ifOp.thenBlock());
      SmallVector<Value> inner = emitHalf(ib, h, off, carried);
      ib.create<scf::YieldOp>(loc, inner);
      OpBuilder eb = OpBuilder::atBlockEnd(ifOp.elseBlock());
      eb.create<scf::YieldOp>(loc, carried);
      carried.assign(ifOp.getResults().begin(), ifOp.getResults().end());
    }

    SmallVector<Value> yieldVals(carried);
    for (unsigned ci = 0; ci < cands.size(); ++ci)
      for (unsigned k = 0; k < nSlots; ++k)
        yieldVals.push_back(slotArgs[ci][(k + H) % nSlots]);
    bb.setInsertionPointToEnd(nb);
    bb.create<scf::YieldOp>(loc, yieldVals);

    newFor->setDiscardableAttrs(forOp->getDiscardableAttrDictionary());
    newFor->setAttr(kPipelinedAttrName, UnitAttr::get(ctx));
    forOp->replaceAllUsesWith(
        llvm::to_vector(newFor.getResults().take_front(numOrig)));
    forOp.erase();
    for (Candidate &c : cands)
      for (Operation *lp : c.outerPtrOps)
        if (lp->use_empty())
          lp->erase();
    // in/out reuse: the output's local_ptr and alloc are now dead (the
    // store/l2g were redirected to the input slot), so erase them to actually
    // reclaim that output LM -- this is where the post-reuse budget reduction
    // comes from.
    if (outReuse) {
      for (Operation *lp : outReuse->outerPtrOps)
        if (lp->use_empty())
          lp->erase();
      if (outReuse->allocOp->use_empty())
        outReuse->allocOp->erase();
    }
  }
};

} // namespace xpu
} // namespace triton
} // namespace mlir
