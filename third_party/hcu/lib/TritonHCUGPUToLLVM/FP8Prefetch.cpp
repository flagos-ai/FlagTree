// LLVM-level FP8 prefetch transforms. The first hook protects eligible
// loops through O3. The second recognizes the optimized operand dataflow
// and emits schedules only when the LDS handoff is proven.
#include "TritonHCUGPUToLLVM/Passes.h"
#include "mlir/Dialect/AMDGPU/IR/AMDGPUDialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"

using llvm::SmallVector;

namespace {
// This metadata belongs only to our pre-O3 guard. Never consume an
// unrelated loop's unroll policy, even when the same kernel contains both.
constexpr llvm::StringLiteral prefetchGuard = "hcug.prefetch.protected";
constexpr llvm::StringLiteral fp8Mmac = "llvm.hcu.mmac.f32.16x16x32.fp8.fp8";

// Before SROA the private operand is carried as a struct of FP8 bytes.
// Reject unrelated loops in a kernel with multiple contractions.
static bool hasPrefetchTraffic(llvm::Loop &loop) {
  bool fragment = false, shared = false, direct = false, mmac = false;
  for (auto &phi : loop.getHeader()->phis()) {
    auto *ty = llvm::dyn_cast<llvm::StructType>(phi.getType());
    if (ty && ty->getNumElements() && ty->getNumElements() % 16 == 0 &&
        llvm::all_of(ty->elements(), [](llvm::Type *element) {
          return element->isIntegerTy(8);
        }))
      fragment = true;
  }
  if (!fragment)
    return false;
  for (auto *block : loop.blocks())
    for (auto &inst : *block) {
      auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
      if (!call || !call->getCalledFunction())
        continue;
      shared |= call->getIntrinsicID() ==
                llvm::Intrinsic::amdgcn_raw_ptr_buffer_load_lds;
      direct |=
          call->getIntrinsicID() ==
              llvm::Intrinsic::amdgcn_raw_ptr_buffer_load &&
          call->getType() == llvm::FixedVectorType::get(
                                 llvm::Type::getInt32Ty(call->getContext()), 4);
      mmac |= call->getCalledFunction()->getName() == fp8Mmac;
    }
  return shared && direct && mmac;
}

// O3 can expose a loop-carried FP8 fragment as four-byte slices of a
// raw dwordx4 load. Carry those exact dwords through the backedge. DTK
// otherwise legalizes the <4 x i8> PHIs with byte shifts and repacking.
struct PackedFragment {
  llvm::PHINode *phi;
  llvm::Value *vectors[2];
  unsigned lanes[2];
};

static bool matchPackedFragment(llvm::PHINode &phi, PackedFragment &match) {
  if (phi.getNumIncomingValues() != 2 ||
      phi.getType() != llvm::FixedVectorType::get(
                           llvm::Type::getInt8Ty(phi.getContext()), 4) ||
      phi.use_empty() || !llvm::all_of(phi.users(), [](llvm::User *user) {
        return llvm::isa<llvm::BitCastInst>(user) &&
               user->getType()->isIntegerTy(32);
      }))
    return false;
  match.phi = &phi;
  for (unsigned i = 0; i < 2; ++i) {
    auto *shuffle =
        llvm::dyn_cast<llvm::ShuffleVectorInst>(phi.getIncomingValue(i));
    if (!shuffle)
      return false;
    auto *cast = llvm::dyn_cast<llvm::BitCastInst>(shuffle->getOperand(0));
    if (!cast)
      return false;
    auto *vec = llvm::dyn_cast<llvm::CallInst>(cast->getOperand(0));
    if (!vec ||
        vec->getIntrinsicID() != llvm::Intrinsic::amdgcn_raw_ptr_buffer_load ||
        vec->getType() != llvm::FixedVectorType::get(
                              llvm::Type::getInt32Ty(phi.getContext()), 4) ||
        cast->getType() != llvm::FixedVectorType::get(
                               llvm::Type::getInt8Ty(phi.getContext()), 16))
      return false;
    auto mask = shuffle->getShuffleMask();
    if (mask[0] < 0 || mask[0] > 12 || mask[0] % 4 != 0)
      return false;
    for (int j = 1; j < 4; ++j)
      if (mask[j] != mask[0] + j)
        return false;
    match.vectors[i] = vec;
    match.lanes[i] = mask[0] / 4;
  }
  return true;
}

static void carryDword(const PackedFragment &fragment) {
  auto *phi = fragment.phi;
  llvm::IRBuilder<> builder(phi);
  auto *packed = builder.CreatePHI(builder.getInt32Ty(), 2);
  for (unsigned i = 0; i < 2; ++i) {
    auto *pred = phi->getIncomingBlock(i);
    builder.SetInsertPoint(pred->getTerminator());
    packed->addIncoming(
        builder.CreateExtractElement(fragment.vectors[i], fragment.lanes[i]),
        pred);
  }
  while (!phi->use_empty()) {
    auto *cast = llvm::cast<llvm::BitCastInst>(*phi->user_begin());
    cast->replaceAllUsesWith(packed);
    cast->eraseFromParent();
  }
  phi->eraseFromParent();
}
// One LDS read may feed several consecutive K steps and several output
// accumulators. Keep its consumers in the same issue group. A new read on
// the accumulator chain starts the next group, independent of the tile BK.
struct IssueGroup {
  unsigned reads = 0;
  unsigned mmacs = 0;
};

static llvm::LoadInst *getLDSFragment(llvm::Value *value) {
  if (auto *slice = llvm::dyn_cast<llvm::ShuffleVectorInst>(value)) {
    auto mask = slice->getShuffleMask();
    if (mask.size() != 2 || (mask[0] != 0 && mask[0] != 2) ||
        mask[1] != mask[0] + 1)
      return nullptr;
    value = slice->getOperand(0);
  }
  auto *load = llvm::dyn_cast<llvm::LoadInst>(value);
  return load && load->getPointerAddressSpace() == 3 ? load : nullptr;
}

static SmallVector<IssueGroup, 4> planIssueGroups(llvm::BasicBlock &block,
                                                  unsigned reads,
                                                  bool singleSlot,
                                                  llvm::CallInst *&release) {
  struct Step {
    llvm::LoadInst *source;
    unsigned group;
  };
  llvm::DenseMap<llvm::Value *, Step> steps;
  llvm::DenseMap<llvm::LoadInst *, unsigned> assigned;
  SmallVector<IssueGroup, 4> groups;
  bool started = false, ready = false;
  for (auto &inst : block) {
    if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
      if (ld->getPointerAddressSpace() == 3) {
        if (singleSlot && (!ready || release))
          return {};
        started = true;
      }
    }
    auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
    if (!call)
      continue;
    // Only accept the canonical single-slot protocol. Data must be read
    // between ready and release, with all refills after release.
    if (!call->getCalledFunction())
      return {};
    auto name = call->getCalledFunction()->getName();
    if (singleSlot && name == "llvm.amdgcn.s.barrier") {
      if (!ready && !started)
        ready = true;
      else if (ready && started && !release)
        release = call;
      else
        return {};
      continue;
    }
    if (name.contains("barrier") || name.contains("waitcnt")) {
      if (name.contains("sched") || started)
        return {};
      continue;
    }
    if (singleSlot && !release &&
        (name.contains("buffer.load") || name == fp8Mmac))
      return {};
    started |= name.contains("buffer.load");
    if (name != fp8Mmac)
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
    auto [it, added] = assigned.try_emplace(source, index);
    if (it->second != index)
      return {};
    if (index == groups.size())
      groups.emplace_back();
    groups[index].reads += added;
    ++groups[index].mmacs;
    steps.try_emplace(call, Step{source, index});
  }
  if (assigned.size() != reads || (singleSlot && !release))
    return {};
  return groups;
}

// Expand only the canonical, fixed-trip, single-block pipeline. Keep the
// original body as the last iteration of a group so its exit values and the
// drain stay intact. Clone each round with its own complete scheduling hints
// and retain every ready wait/barrier. No later DTK unroll is permitted.
static bool unrollScheduledRounds(llvm::BasicBlock &block, unsigned factor) {
  auto *branch = llvm::cast<llvm::BranchInst>(block.getTerminator());
  auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(branch->getCondition());
  if (!cmp || cmp->getPredicate() != llvm::ICmpInst::ICMP_EQ ||
      branch->getSuccessor(1) != &block || branch->getSuccessor(0) == &block)
    return false;
  auto *limit = llvm::dyn_cast<llvm::ConstantInt>(cmp->getOperand(1));
  auto *inc = llvm::dyn_cast<llvm::BinaryOperator>(cmp->getOperand(0));
  if (!limit || !limit->getType()->isIntegerTy(32) ||
      limit->getSExtValue() < 2 || !inc || inc->getParent() != &block ||
      inc->getOpcode() != llvm::Instruction::Add)
    return false;
  auto *iv = llvm::dyn_cast<llvm::PHINode>(inc->getOperand(0));
  auto *step = llvm::dyn_cast<llvm::ConstantInt>(inc->getOperand(1));
  if (!iv || iv->getParent() != &block || iv->getNumIncomingValues() != 2 ||
      iv->getIncomingValueForBlock(&block) != inc || !step || !step->isOne())
    return false;
  auto *pre = iv->getIncomingBlock(iv->getIncomingBlock(0) == &block ? 1 : 0);
  auto *entry = llvm::dyn_cast<llvm::BranchInst>(pre->getTerminator());
  auto *start =
      llvm::dyn_cast<llvm::ConstantInt>(iv->getIncomingValueForBlock(pre));
  if (!entry || entry->isConditional() || !start || !start->isZero())
    return false;

  for (auto &phi : block.phis()) {
    // Require a real update, and no direct live-out of an old loop input.
    auto *next =
        llvm::dyn_cast<llvm::Instruction>(phi.getIncomingValueForBlock(&block));
    if (!next || next->getParent() != &block || llvm::isa<llvm::PHINode>(next))
      return false;
    for (auto *user : phi.users())
      if (llvm::cast<llvm::Instruction>(user)->getParent() != &block)
        return false;
  }
  SmallVector<llvm::Instruction *> body;
  unsigned barriers = 0;
  for (auto &inst : block) {
    if (llvm::isa<llvm::PHINode>(inst) || &inst == branch)
      continue;
    if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
      if (call->cannotDuplicate() || call->hasOperandBundles() ||
          call->isMustTailCall() || !call->getCalledFunction())
        return false;
      barriers +=
          call->getCalledFunction()->getName() == "llvm.amdgcn.s.barrier";
    }
    body.push_back(&inst);
  }
  if (barriers != 1)
    return false;

  const unsigned trips = limit->getZExtValue();
  if (factor > trips)
    return false;

  // Reuse only a disjointness proof already supplied by HCU lowering.
  // A later round reads what an earlier round wrote. Never propagate the
  // original, module-wide scope across cloned slot transitions.
  SmallVector<llvm::Instruction *> writes, reads;
  llvm::MDNode *proof = nullptr;
  for (auto *inst : body) {
    if (auto *call = llvm::dyn_cast<llvm::CallInst>(inst)) {
      if (call->getIntrinsicID() !=
          llvm::Intrinsic::amdgcn_raw_ptr_buffer_load_lds)
        continue;
      auto *scope = inst->getMetadata(llvm::LLVMContext::MD_alias_scope);
      if (!scope || scope->getNumOperands() != 1 || (proof && scope != proof))
        return false;
      proof = scope;
      writes.push_back(inst);
    } else if (auto *load = llvm::dyn_cast<llvm::LoadInst>(inst)) {
      if (load->getPointerAddressSpace() == 3)
        reads.push_back(inst);
    }
  }
  if (!proof || reads.empty())
    return false;
  for (auto *read : reads)
    if (read->getMetadata(llvm::LLVMContext::MD_noalias) != proof)
      return false;

  auto localize = [&](auto lookup) {
    llvm::MDBuilder md(block.getContext());
    auto *domain = md.createAnonymousAliasScopeDomain("hcug.round");
    auto *scope = md.createAnonymousAliasScope(domain, "hcug.next.slot");
    auto *list = llvm::MDNode::get(block.getContext(), {scope});
    llvm::IRBuilder<> builder(lookup(body.front()));
    builder.CreateNoAliasScopeDeclaration(list);
    for (auto *write : writes)
      lookup(write)->setMetadata(llvm::LLVMContext::MD_alias_scope, list);
    for (auto *read : reads) {
      lookup(read)->setMetadata(llvm::LLVMContext::MD_alias_scope, nullptr);
      lookup(read)->setMetadata(llvm::LLVMContext::MD_noalias, list);
    }
  };

  llvm::DenseMap<llvm::Value *, llvm::Value *> carry;
  for (auto &phi : block.phis())
    carry[&phi] = &phi;
  auto cloneRound = [&](llvm::Instruction *before, bool peel) {
    llvm::DenseMap<llvm::Value *, llvm::Value *> map;
    for (auto &phi : block.phis())
      map[&phi] = peel ? phi.getIncomingValueForBlock(pre) : carry.lookup(&phi);
    auto remap = [&](llvm::Instruction *inst) {
      for (llvm::Use &operand : inst->operands())
        if (auto *value = map.lookup(operand.get()))
          operand.set(value);
    };
    llvm::IRBuilder<> b(before);
    auto *fence = llvm::Intrinsic::getOrInsertDeclaration(
        block.getModule(), llvm::Intrinsic::amdgcn_sched_barrier);
    if (peel)
      b.CreateCall(fence, {b.getInt32(0)});
    for (auto *inst : body) {
      auto *copy = inst->clone();
      remap(copy);
      copy->insertBefore(before->getIterator());
      // Original alias scopes are local to a single slot transition.
      copy->setMetadata(llvm::LLVMContext::MD_alias_scope, nullptr);
      copy->setMetadata(llvm::LLVMContext::MD_noalias, nullptr);
      map[inst] = copy;
    }
    localize([&](llvm::Instruction *inst) {
      return llvm::cast<llvm::Instruction>(map.lookup(inst));
    });
    b.CreateCall(fence, {b.getInt32(0)});
    for (auto &phi : block.phis()) {
      auto *next = map.lookup(phi.getIncomingValueForBlock(&block));
      if (peel)
        phi.setIncomingValue(phi.getBasicBlockIndex(pre), next);
      else
        carry[&phi] = next;
    }
  };
  for (unsigned i = 0; i < trips % factor; ++i)
    cloneRound(entry, true);
  for (unsigned i = 1; i < factor; ++i)
    cloneRound(body.front(), false);
  localize([](llvm::Instruction *inst) { return inst; });
  for (auto *inst : body)
    for (llvm::Use &operand : inst->operands())
      if (auto *phi = llvm::dyn_cast<llvm::PHINode>(operand.get()))
        if (phi->getParent() == &block)
          operand.set(carry.lookup(phi));
  // Peeling the remainder can also leave just one group (e.g. 9 / 5).
  if (trips / factor == 1) {
    // Removing the backedge joins the last scheduled group with the drain.
    // End that group explicitly so DTK cannot hoist the epilogue release
    // barrier above the final LDS reads. This is a scheduler fence only.
    llvm::IRBuilder<> builder(branch);
    auto *fence = llvm::Intrinsic::getOrInsertDeclaration(
        block.getModule(), llvm::Intrinsic::amdgcn_sched_barrier);
    builder.CreateCall(fence, {builder.getInt32(0)});
    branch->setCondition(builder.getTrue());
  }
  return true;
}
} // namespace

unsigned mlir::triton::HCU::protectFP8Prefetch(llvm::Function &fn) {
  llvm::DominatorTree dom(fn);
  llvm::LoopInfo loops(dom);
  llvm::MDBuilder md(fn.getContext());
  unsigned guarded = 0;
  for (auto *loop : loops.getLoopsInPreorder()) {
    if (!loop->isInnermost() || !loop->getLoopLatch() || loop->getLoopID() ||
        !hasPrefetchTraffic(*loop))
      continue;
    auto *disable = llvm::MDNode::get(
        fn.getContext(), md.createString("llvm.loop.unroll.disable"));
    auto *tag =
        llvm::MDNode::get(fn.getContext(), md.createString(prefetchGuard));
    auto *id =
        llvm::MDNode::getDistinct(fn.getContext(), {nullptr, disable, tag});
    id->replaceOperandWith(0, id);
    loop->setLoopID(id);
    ++guarded;
  }
  assert(!llvm::verifyFunction(fn) && "invalid FP8 prefetch guard");
  return guarded;
}

std::pair<unsigned, unsigned>
mlir::triton::HCU::scheduleFP8Prefetch(llvm::Function &fn, unsigned unroll,
                                       bool singleSlot) {
  unsigned scheduled = 0, paired = 0;
  if (!fn.getParent()->getDataLayout().isLittleEndian())
    return {};
  for (auto &block : fn) {
    auto *branch = llvm::dyn_cast<llvm::BranchInst>(block.getTerminator());
    if (!branch || !branch->isConditional() ||
        (branch->getSuccessor(0) != &block &&
         branch->getSuccessor(1) != &block))
      continue;
    SmallVector<PackedFragment> fragments;
    for (auto &phi : block.phis()) {
      PackedFragment fragment;
      if (matchPackedFragment(phi, fragment))
        fragments.push_back(fragment);
    }
    if (fragments.empty())
      continue;

    unsigned shared = 0, direct = 0, reads = 0, mmacs = 0;
    for (auto &inst : block) {
      if (auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst))
        reads += load->getPointerAddressSpace() == 3 &&
                 load->getType()->getPrimitiveSizeInBits() == 128;
      auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
      if (!call || !call->getCalledFunction())
        continue;
      shared += call->getIntrinsicID() ==
                llvm::Intrinsic::amdgcn_raw_ptr_buffer_load_lds;
      direct +=
          call->getIntrinsicID() == llvm::Intrinsic::amdgcn_raw_ptr_buffer_load;
      mmacs += call->getCalledFunction()->getName() == fp8Mmac;
    }
    if (!shared || !direct || fragments.size() != 4 * direct || !reads ||
        !mmacs)
      continue;
    // Each group below describes exactly one loop iteration. A later
    // DTK unroll can combine those groups across a slot boundary and
    // issue the last direct-to-LDS load after its consumer. Respect loops
    // that already carry explicit loop policy by leaving them untouched.
    auto *policy = branch->getMetadata(llvm::LLVMContext::MD_loop);
    if (policy && !llvm::findOptionMDForLoopID(policy, prefetchGuard))
      continue;
    // Validate the entire schedule before rewriting PHIs or loop policy.
    llvm::CallInst *release = nullptr;
    auto groups = planIssueGroups(block, reads, singleSlot, release);
    if (groups.empty())
      continue;

    auto &ctx = fn.getContext();
    auto *disable = llvm::MDNode::get(
        ctx, llvm::MDString::get(ctx, "llvm.loop.unroll.disable"));
    auto *loopID = llvm::MDNode::getDistinct(ctx, {nullptr, disable});
    loopID->replaceOperandWith(0, loopID);
    branch->setMetadata(llvm::LLVMContext::MD_loop, loopID);

    for (auto &fragment : fragments)
      carryDword(fragment);

    // Issue the next panel after the final LDS read group. A VMEM-to-LDS
    // load between two DS groups can force a premature full VM wait on gfx938.
    // These scheduler hints are not execution barriers or memory fences.
    llvm::IRBuilder<> b(branch);
    auto *hint = llvm::Intrinsic::getOrInsertDeclaration(
        fn.getParent(), llvm::Intrinsic::amdgcn_sched_group_barrier);
    using Mask = mlir::amdgpu::sched_barrier_opt_enum;
    auto group = [&](Mask mask, unsigned size) {
      b.CreateCall(hint, {b.getInt32(static_cast<unsigned>(mask)),
                          b.getInt32(size), b.getInt32(0)});
    };
    if (release) {
      // Issue the early groups together to avoid keeping the whole LDS
      // panel live in VGPRs. Only the last group overlaps the next refill.
      b.SetInsertPoint(release);
      for (const IssueGroup &issue : groups) {
        group(Mask::ds_read, issue.reads);
        if (&issue != &groups.back())
          group(Mask::mfma_wmma, issue.mmacs);
      }
      // Group hints alone can sink DS reads past the hardware barrier.
      // Pin memory operations on both sides, allowing independent MMACs.
      auto *fence = llvm::Intrinsic::getOrInsertDeclaration(
          block.getModule(), llvm::Intrinsic::amdgcn_sched_barrier);
      auto *allowMmac = b.getInt32(static_cast<unsigned>(Mask::mfma_wmma));
      b.CreateCall(fence, {allowMmac});
      b.SetInsertPoint(release->getNextNode());
      b.CreateCall(fence, {allowMmac});
      b.SetInsertPoint(branch);
      group(Mask::vmem_read, direct + shared);
      group(Mask::mfma_wmma, groups.back().mmacs);
    } else {
      for (const IssueGroup &issue : groups) {
        group(Mask::ds_read, issue.reads);
        if (&issue == &groups.back())
          group(Mask::vmem_read, direct + shared);
        group(Mask::mfma_wmma, issue.mmacs);
      }
    }
    ++scheduled;
    if (!release && unroll > 1 && unrollScheduledRounds(block, unroll))
      ++paired;
  }
  assert(!llvm::verifyFunction(fn) && "invalid FP8 prefetch schedule");
  return {scheduled, paired};
}
