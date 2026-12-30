#include "TritonHCUGPUToLLVM/Passes.h"
#include "Utility.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "mlir/Dialect/AMDGPU/IR/AMDGPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Pass/Pass.h"
#include "third_party/hcu/include/Dialect/TritonHCUGPU/IR/Dialect.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"

namespace mlir::triton {
#define GEN_PASS_DEF_TRITONHCUGPUINSERTINSTRUCTIONSCHEDHINTS
#define GEN_PASS_DEF_TRITONHCUGPULOWERINSTRUCTIONSCHEDHINTS
#include "TritonHCUGPUToLLVM/Passes.h.inc"
} // namespace mlir::triton

#undef DEBUG_TYPE
#define DEBUG_TYPE "lower-insert-instruction-sched-hints"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
using ::mlir::LLVM::HCU::isChainDotHead;

// TODO: The following passes/algorithms are applicable only for a single
// `tt.dot` op in a `scf.for` block -i.e., a single schedule hint op per block.
// Note, we need to relax this assumption in the future and extend the current
// implementation.

namespace {

// Insert intrinsic that controls the types of instructions that may be
// allowed to cross the intrinsic during instruction scheduling.
Operation *createSchedBarrier(PatternRewriter &rewriter, Location loc,
                              mlir::amdgpu::sched_barrier_opt_enum maskValue) {
  IntegerAttr mask =
      rewriter.getI32IntegerAttr(static_cast<int32_t>(maskValue));
  return ROCDL::SchedBarrier::create(rewriter, loc, mask);
}

// Insert an experimental intrinsic for instruction group level parallelism.
// The intrinsic takes a value that specifies the strategy.
Operation *createIglpOpt(PatternRewriter &rewriter, Location loc, int value) {
  IntegerAttr iglpValue =
      rewriter.getI32IntegerAttr(static_cast<int32_t>(value));
  return ROCDL::IglpOpt::create(rewriter, loc, iglpValue);
}

struct InstructionSchedHintsRewriter
    : public OpRewritePattern<triton::hcugpu::InstructionSchedHint> {

  InstructionSchedHintsRewriter(MLIRContext *ctx, StringRef arch,
                                int32_t numStages)
      : OpRewritePattern(ctx), numStages(numStages) {}

  LogicalResult
  matchAndRewrite(triton::hcugpu::InstructionSchedHint instructionSchedHint,
                  PatternRewriter &rewriter) const override {
    auto schedVariant = instructionSchedHint.getVariant();
    if (schedVariant == mlir::triton::hcugpu::SchedHint::none) {
      rewriter.eraseOp(instructionSchedHint);
      return success();
    }

    // The switch controls whether instructions are allowed to cross the basic
    // block boundaries at the very top and at the very bottom. Note, this is
    // not supposed to be used together with IGLP OPT according to the HCUGPU
    // backend documentation.
    const bool limitSchedulingRange =
        schedVariant == mlir::triton::hcugpu::SchedHint::attention;
    ;
    Location loc = instructionSchedHint->getLoc();
    Block *block = instructionSchedHint->getBlock();
    if (limitSchedulingRange) {
      rewriter.setInsertionPointToStart(block);
      createSchedBarrier(rewriter, loc,
                         mlir::amdgpu::sched_barrier_opt_enum::none);
    }

    rewriter.setInsertionPoint(block, std::prev(block->end()));

    switch (schedVariant) {
    case mlir::triton::hcugpu::SchedHint::attention:
      createIglpOpt(rewriter, loc, 2);
      break;
    case mlir::triton::hcugpu::SchedHint::none:
    default:
      break;
    }

    if (limitSchedulingRange)
      createSchedBarrier(rewriter, loc,
                         mlir::amdgpu::sched_barrier_opt_enum::none);

    rewriter.eraseOp(instructionSchedHint);
    return success();
  }

private:
  int32_t numStages;
};

struct TritonHCUGPULowerInstructionSchedHints
    : public triton::impl::TritonHCUGPULowerInstructionSchedHintsBase<
          TritonHCUGPULowerInstructionSchedHints> {

  explicit TritonHCUGPULowerInstructionSchedHints(StringRef arch,
                                                  int32_t numStages) {
    this->arch = std::move(arch.str());
    this->numStages = numStages;
  }

  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    ModuleOp mod = getOperation();

    ConversionTarget target(*ctx);
    target.addLegalDialect<LLVM::LLVMDialect>();
    target.addIllegalOp<triton::hcugpu::InstructionSchedHint>();
    target.addLegalOp<ROCDL::SchedBarrier>();
    target.addLegalOp<ROCDL::IglpOpt>();
    target.addLegalOp<ROCDL::SchedGroupBarrier>();

    RewritePatternSet patterns(ctx);

    patterns.add<InstructionSchedHintsRewriter>(ctx, this->arch,
                                                this->numStages);

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns)))) {

      signalPassFailure();
    }
  }
};

struct TritonHCUGPUInsertInstructionSchedHints
    : public triton::impl::TritonHCUGPUInsertInstructionSchedHintsBase<
          TritonHCUGPUInsertInstructionSchedHints> {

  explicit TritonHCUGPUInsertInstructionSchedHints(StringRef variant) {
    this->variant = std::move(variant.str());
  }

  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    ModuleOp mod = getOperation();

    auto schedHint = mlir::triton::hcugpu::SchedHint::none;
    std::transform(variant.begin(), variant.end(), variant.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (auto maybeSchedHint = triton::hcugpu::symbolizeSchedHint(variant))
      schedHint = maybeSchedHint.value();
    else {
      LDBG("ignoring instruction scheduling because "
           "unknown instruction scheduling variant has been provided");
      return;
    }

    switch (schedHint) {
    case mlir::triton::hcugpu::SchedHint::attention:
      mod.walk([&](scf::ForOp forOp) {
        // The attention schedule hint is inserted to the beginning of a
        // for-loop with chained dots.
        auto result = forOp->walk([](triton::DotOp op) {
          if (isChainDotHead(op))
            return WalkResult::interrupt();
          return WalkResult::advance();
        });

        if (result.wasInterrupted()) {
          OpBuilder rewriter(ctx);
          rewriter.setInsertionPointToStart(forOp.getBody());
          triton::hcugpu::InstructionSchedHint::create(
              rewriter, forOp->getLoc(), schedHint);
        }
      });
      break;
    case mlir::triton::hcugpu::SchedHint::none:
    default:
      break;
    }
  }
};
} // namespace

namespace mlir::triton {
std::unique_ptr<OperationPass<ModuleOp>>
createTritonHCUGPULowerInstructionSchedHintsPass(StringRef arch,
                                                 int32_t numStages) {
  return std::make_unique<TritonHCUGPULowerInstructionSchedHints>(arch,
                                                                  numStages);
}

std::unique_ptr<OperationPass<ModuleOp>>
createTritonHCUGPUInsertInstructionSchedHintsPass(StringRef variant) {
  return std::make_unique<TritonHCUGPUInsertInstructionSchedHints>(variant);
}
} // namespace mlir::triton

namespace {
llvm::StringRef wsCallee(llvm::Instruction *inst) {
  auto *call = llvm::dyn_cast_or_null<llvm::CallInst>(inst);
  return call && call->getCalledFunction()
             ? call->getCalledFunction()->getName()
             : llvm::StringRef();
}

bool wsImmediate(llvm::Instruction *inst, llvm::StringRef name, unsigned n) {
  if (wsCallee(inst) != name)
    return false;
  auto *arg = llvm::dyn_cast<llvm::ConstantInt>(
      llvm::cast<llvm::CallInst>(inst)->getArgOperand(0));
  return arg && arg->equalsInt(n);
}

bool isWideLDSRead(llvm::Instruction *inst) {
  auto *load = llvm::dyn_cast<llvm::LoadInst>(inst);
  return load && load->isSimple() && load->getPointerAddressSpace() == 3 &&
         load->getAlign().value() >= 16 &&
         llvm::isa<llvm::FixedVectorType>(load->getType()) &&
         load->getType()->getPrimitiveSizeInBits() == 128;
}

// Loads on the release side must feed packed register operands of a
// later dot in this block, not a store, a loop-carried value or an escape.
bool feedsMMACAfter(llvm::Instruction *load, llvm::Instruction &bar) {
  return !load->use_empty() &&
         llvm::all_of(load->users(), [&](llvm::User *user) {
           auto *slice = llvm::dyn_cast<llvm::ShuffleVectorInst>(user);
           return slice && slice->getOperand(0) == load &&
                  !slice->use_empty() &&
                  llvm::all_of(slice->users(), [&](llvm::User *use) {
                    auto *call = llvm::dyn_cast<llvm::CallInst>(use);
                    return call && call->getParent() == bar.getParent() &&
                           bar.comesBefore(call) &&
                           wsCallee(call).starts_with("llvm.hcu.mmac.");
                  });
         });
}

// Look back from an ordinary CTA handoff, after LLVM has exposed vector
// loads and actual MMAC uses. Never cross the handoff, its wait, or a
// memory operation. Only move an in-order prefix of the final LDS reads
// over register-only MMACs and their priority reset.
void overlapReleaseReads(llvm::Instruction &bar) {
  auto *fence = bar.getPrevNode();
  if (!wsImmediate(fence, "llvm.amdgcn.sched.barrier", 0))
    return;
  auto *wait = fence->getPrevNode();
  // gfx9: drain LGKM, leave VM and EXP counters alone.
  if (!wsImmediate(wait, "llvm.amdgcn.s.waitcnt", 0xc07f))
    return;

  llvm::SmallVector<llvm::Instruction *> loads;
  llvm::Instruction *reset = wait->getPrevNode();
  while (reset) {
    if (isWideLDSRead(reset) && feedsMMACAfter(reset, bar))
      loads.push_back(reset);
    else if (!llvm::isa<llvm::GetElementPtrInst, llvm::BinaryOperator>(reset))
      break;
    reset = reset->getPrevNode();
  }
  if (loads.size() < 2 || !wsImmediate(reset, "llvm.amdgcn.s.setprio", 0))
    return;
  std::reverse(loads.begin(), loads.end());

  // Count each 128-bit source only once, even when both packed halves
  // occur repeatedly in the dot. Exclude sources also needed by later dots.
  llvm::SmallVector<llvm::Instruction *> burst;
  llvm::DenseMap<llvm::Instruction *, unsigned> last;
  for (auto *op = reset->getPrevNode();
       wsCallee(op).starts_with("llvm.hcu.mmac."); op = op->getPrevNode()) {
    auto *mmac = llvm::cast<llvm::CallInst>(op);
    for (unsigned i : {0u, 1u}) {
      auto *slice =
          llvm::dyn_cast<llvm::ShuffleVectorInst>(mmac->getArgOperand(i));
      if (!slice)
        continue;
      auto *src = llvm::dyn_cast<llvm::LoadInst>(slice->getOperand(0));
      if (src && isWideLDSRead(src))
        last.try_emplace(src, burst.size());
    }
    burst.push_back(op);
  }
  // The priority raise after the first MMAC terminates the backward walk.
  if (burst.empty() ||
      !wsImmediate(burst.back()->getPrevNode(), "llvm.amdgcn.s.setprio", 1))
    return;
  auto *head = burst.back()->getPrevNode()->getPrevNode();
  if (!wsCallee(head).starts_with("llvm.hcu.mmac."))
    return;
  llvm::SmallVector<unsigned> dead;
  for (auto &entry : last) {
    auto *src = entry.first;
    if (src->getParent() != bar.getParent())
      continue;
    if (llvm::all_of(src->users(), [&](llvm::User *u) {
          auto *slice = llvm::dyn_cast<llvm::ShuffleVectorInst>(u);
          return slice && slice->getOperand(0) == src &&
                 llvm::all_of(slice->users(), [&](llvm::User *user) {
                   auto *use = llvm::dyn_cast<llvm::CallInst>(user);
                   return use && use->getParent() == bar.getParent() &&
                          !use->comesBefore(head) && use->comesBefore(reset) &&
                          wsCallee(use).starts_with("llvm.hcu.mmac.");
                 });
        }))
      dead.push_back(entry.second);
  }
  // Reuse at most half a burst of freed register storage. Reserve the
  // rest for the back end's scheduling and address temporaries.
  unsigned count = std::min(loads.size(), dead.size()) / 2;
  if (!count)
    return;
  llvm::sort(dead, std::greater<unsigned>());
  unsigned remaining = dead[count - 1];
  if (remaining < count)
    return;
  // Reverse indices count the MMACs still to execute after the cut.
  auto *insert = burst[remaining - 1];
  auto *first = reset->getNextNode();
  auto *end = loads[count - 1]->getNextNode();
  // All address operands must dominate the new issue point or be part
  // of the prefix itself. Reject division and other trapping arithmetic.
  for (auto *op = first; op != end; op = op->getNextNode()) {
    if (llvm::isa<llvm::BinaryOperator>(op) &&
        !llvm::isSafeToSpeculativelyExecute(op))
      return;
    for (auto &arg : op->operands()) {
      auto *def = llvm::dyn_cast<llvm::Instruction>(arg.get());
      if (def && def->getParent() == bar.getParent() &&
          !def->comesBefore(insert) && def->comesBefore(first))
        return;
    }
  }
  // Scheduler fences only: no new hardware wait or workgroup barrier.
  fence->clone()->insertBefore(insert->getIterator());
  while (first != end) {
    auto *next = first->getNextNode();
    first->moveBefore(insert->getIterator());
    first = next;
  }
  fence->clone()->insertBefore(insert->getIterator());
}
} // namespace

void mlir::triton::HCU::scheduleWSHandoffs(llvm::Module &module) {
  for (auto &fn : module)
    for (auto &block : fn)
      for (auto &inst : block)
        if (wsCallee(&inst) == "llvm.amdgcn.s.barrier" &&
            wsImmediate(inst.getNextNode(), "llvm.amdgcn.sched.barrier", 0))
          overlapReleaseReads(inst);
}
