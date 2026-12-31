// Consumer scheduling after LLVM O3, independent of the producer protocol.
#include "TritonHCUGPUToLLVM/FP8Consumer.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"

using namespace llvm;
using namespace mlir::triton::HCU::fp8;

namespace {
static LoadInst *getLDSFragment(Value *value) {
  if (auto *slice = dyn_cast<ShuffleVectorInst>(value)) {
    if (!isa<FixedVectorType>(slice->getType()))
      return nullptr;
    auto mask = slice->getShuffleMask();
    if (mask.size() != 2 || (mask[0] != 0 && mask[0] != 2) ||
        mask[1] != mask[0] + 1 ||
        cast<FixedVectorType>(slice->getOperand(0)->getType())
                ->getNumElements() <= unsigned(mask[1]))
      return nullptr;
    value = slice->getOperand(0);
  }
  auto *load = dyn_cast<LoadInst>(value);
  return load && load->isSimple() && load->getPointerAddressSpace() == 3
             ? load
             : nullptr;
}
} // namespace

// A new LDS source on the same accumulator chain advances the K step.
// Independent accumulators sharing a load must agree on that step.
SmallVector<IssueGroup, 4>
mlir::triton::HCU::fp8::planIssueGroups(BasicBlock &block) {
  struct Step {
    LoadInst *source;
    unsigned group;
  };
  DenseMap<Value *, Step> steps;
  DenseMap<LoadInst *, unsigned> assigned;
  SmallVector<IssueGroup, 4> groups;
  DenseMap<LoadInst *, SmallVector<CallInst *, 4>> uses;
  for (auto &inst : block) {
    auto *call = dyn_cast<CallInst>(&inst);
    if (!call || !call->getCalledFunction() ||
        call->getCalledFunction()->getName() != fp8Mmac)
      continue;
    auto *a = getLDSFragment(call->getArgOperand(0));
    auto *b = getLDSFragment(call->getArgOperand(1));
    if (!!a == !!b)
      return {};
    auto *source = a ? a : b;
    if (source->getParent() != &block)
      return {};
    unsigned index = 0;
    auto prev = steps.find(call->getArgOperand(2));
    if (prev != steps.end())
      index = prev->second.group + (prev->second.source != source);
    if (assigned.try_emplace(source, index).first->second != index)
      return {};
    if (index == groups.size())
      groups.emplace_back();
    uses[source].push_back(call);
    groups[index].mmacs.push_back(call);
    steps.try_emplace(call, Step{source, index});
  }
  // Preserve the actual load order, not DenseMap iteration order.
  for (auto &inst : block)
    if (auto *load = dyn_cast<LoadInst>(&inst)) {
      auto found = assigned.find(load);
      if (found != assigned.end())
        groups[found->second].fragments.push_back(
            {load, std::move(uses[load])});
    }
  return groups;
}

namespace {
// On gfx938 this waits for LDS (lgkmcnt = 0), without draining VM/EXP.
// Only split an existing scheduler-fenced LDS wait with exactly this encoding.
constexpr unsigned waitLDS = 0xc07f;
static bool immediate(Instruction *inst, Intrinsic::ID id, unsigned imm) {
  auto *c = dyn_cast_or_null<CallInst>(inst);
  if (!c || c->getIntrinsicID() != id)
    return false;
  auto *v = dyn_cast<ConstantInt>(c->getArgOperand(0));
  return v && v->equalsInt(imm);
}

struct ReadBatch {
  SmallVector<LoadInst *, 4> reads;
  SmallVector<CallInst *, 16> uses;
  unsigned lead;
};

// Subdivide each K layer by independent reuse. One read's worth of MMACs
// leads the next read batch. Never split a load across batches or permute
// K layers, even when the shared operand changes sides.
static SmallVector<ReadBatch, 4> partition(ArrayRef<IssueGroup> groups) {
  SmallVector<ReadBatch, 4> batches;
  for (const auto &group : groups) {
    unsigned reuse = group.fragments.front().consumers.size();
    if (reuse < 2)
      return {};
    DenseMap<CallInst *, unsigned> owner;
    // A two-batch split has only fill and drain, with no steady state.
    // Keep a short layer intact and overlap it with the next K layer
    // if present. A lone unsplit layer keeps the original ordering.
    unsigned width = reuse;
    if (group.fragments.size() <= 2 * reuse)
      width = group.fragments.size();
    for (auto &fragment : group.fragments) {
      if (fragment.consumers.size() != reuse)
        return {};
      if (owner.empty() || batches.back().reads.size() == width)
        batches.push_back({{}, {}, width});
      batches.back().reads.push_back(fragment.load);
      for (auto *c : fragment.consumers)
        owner[c] = batches.size() - 1;
    }
    for (auto *c : group.mmacs)
      batches[owner.lookup(c)].uses.push_back(c);
  }
  return batches;
}

// Phase order within a batch: private/slice preparation, first independent
// MMACs, next reads, remaining MMACs. A wait separates consecutive batches.
struct Window {
  Instruction *first, *end, *wait;
  SmallVector<SmallVector<Instruction *, 8>, 16> phases;
  DenseMap<Instruction *, unsigned> phase;

  bool plan(ArrayRef<ReadBatch> batches) {
    first = batches.front().reads.front();
    wait = nullptr;
    phases.resize(4 * batches.size() + 1);
    // Multiple K steps can be interleaved in original address order.
    // The read-only window below proves they are safe to separate.
    auto *last = first;
    for (auto [n, batch] : enumerate(batches)) {
      for (auto *ld : batch.reads) {
        auto *ty = dyn_cast<FixedVectorType>(ld->getType());
        if (!ty || !ty->getElementType()->isIntegerTy(32) ||
            (ty->getNumElements() != 4 && ty->getNumElements() != 2) ||
            ld->getAlign().value() < 4 * ty->getNumElements())
          return false;
        if (ld->comesBefore(first))
          first = ld;
        if (last->comesBefore(ld))
          last = ld;
        phase[ld] = n ? 4 * n - 1 : 0;
      }
      for (auto [j, c] : enumerate(batch.uses))
        phase[c] = 4 * n + (j < batch.lead ? 2 : 4);
    }
    // Require one contiguous read-only window. Exclude stores, volatile
    // operations, unrelated calls, extra loads and existing schedules.
    for (end = first;; end = end->getNextNode()) {
      if (phase.count(end) ||
          isa<GetElementPtrInst, ShuffleVectorInst, InsertElementInst,
              ExtractElementInst, BitCastInst>(end))
        continue;
      if (!wait && immediate(end, Intrinsic::amdgcn_sched_barrier, 0) &&
          immediate(end->getNextNode(), Intrinsic::amdgcn_s_waitcnt, waitLDS) &&
          immediate(end->getNextNode()->getNextNode(),
                    Intrinsic::amdgcn_sched_barrier, 0)) {
        wait = end->getNextNode();
        end = wait->getNextNode();
        continue;
      }
      break;
    }
    // A narrow fragment may rely on the ISA dependency tracker. Only
    // introduce explicit group waits if a full LDS drain already follows
    // the final use, before the next handoff.
    if (!wait &&
        (!immediate(end, Intrinsic::amdgcn_s_waitcnt, waitLDS) ||
         !immediate(end->getNextNode(), Intrinsic::amdgcn_sched_barrier, 0)))
      return false;
    if (wait &&
        (!last->comesBefore(wait) || wait->getMetadata("hcu.fp8.lds.complete")))
      return false;
    for (auto [inst, p] : phase)
      if (!inst->comesBefore(end) || inst->comesBefore(first) ||
          (isa<CallInst>(inst) && inst->comesBefore(wait ? wait : last)))
        return false;
    // Compute the latest legal phase for every pure SSA dependency. All
    // assigned phases must respect every edge, including accumulator edges.
    // Leave the IR untouched if there is an unmodelled dependency.
    auto *stop = first->getPrevNode();
    for (auto *inst = end->getPrevNode(); inst != stop;
         inst = inst->getPrevNode()) {
      if (wait && inst == wait->getNextNode()) {
        inst = wait->getPrevNode();
        continue;
      }
      unsigned limit = phases.size() - 1;
      for (auto *user : inst->users()) {
        auto *u = dyn_cast<Instruction>(user);
        if (!u)
          return false;
        auto found = phase.find(u);
        if (found != phase.end())
          limit = std::min(limit, found->second);
        else if (!isa<ExtractElementInst, CallInst>(inst))
          return false;
      }
      auto p = phase.try_emplace(inst, limit).first->second;
      if (p > limit)
        return false;
      phases[p].push_back(inst);
    }
    return true;
  }

  void emit(ArrayRef<ReadBatch> batches) {
    auto *fence = wait ? wait->getPrevNode() : end->getNextNode();
    auto *after = wait ? wait->getNextNode() : fence;
    auto copy = [&](Instruction *inst) {
      auto *dup = inst->clone();
      dup->insertBefore(end->getIterator());
      return dup;
    };
    auto append = [&](unsigned index) {
      for (auto *inst : reverse(phases[index]))
        inst->moveBefore(*end->getParent(), end->getIterator());
    };
    append(0);
    for (unsigned n = 0; n < batches.size(); ++n) {
      append(4 * n + 1);
      copy(fence);
      auto *complete = copy(wait ? wait : end);
      copy(after);
      if (n + 1 == batches.size()) {
        auto &ctx = end->getContext();
        auto *mark = MDNode::get(ctx, {});
        batches.back().reads.back()->setMetadata("hcu.fp8.lds.last", mark);
        complete->setMetadata("hcu.fp8.lds.complete", mark);
      }
      append(4 * n + 2);
      if (n + 1 < batches.size()) {
        copy(fence);
        append(4 * n + 3);
        copy(fence);
      }
      append(4 * n + 4);
      if (n + 1 < batches.size())
        copy(fence);
    }
    if (wait) {
      after->eraseFromParent();
      wait->eraseFromParent();
      fence->eraseFromParent();
    }
  }
};
} // namespace

unsigned mlir::triton::HCU::scheduleFP8Consumers(Function &fn) {
  unsigned scheduled = 0;
  for (auto &block : fn) {
    auto *branch = dyn_cast<BranchInst>(block.getTerminator());
    if (!branch || !branch->isConditional() ||
        (branch->getSuccessor(0) != &block &&
         branch->getSuccessor(1) != &block))
      continue;
    auto groups = planIssueGroups(block);
    auto batches = partition(groups);
    Window window;
    if (batches.size() < 2 || !window.plan(batches))
      continue;
    window.emit(batches);
    ++scheduled;
    // For multi-step K chains the peeled last iteration can otherwise
    // keep all K layers live at once and set the register peak. Schedule
    // its local read window separately, without touching the handoff.
    if (groups.size() > 1) {
      auto *exit = branch->getSuccessor(branch->getSuccessor(0) == &block);
      if (exit != &block && exit->getSinglePredecessor() == &block) {
        auto tail = planIssueGroups(*exit);
        auto drains = partition(tail);
        Window drain;
        if (tail.size() == groups.size() && drains.size() == batches.size() &&
            drain.plan(drains))
          drain.emit(drains);
      }
    }
  }
  assert(!verifyFunction(fn) && "invalid FP8 consumer schedule");
  return scheduled;
}
