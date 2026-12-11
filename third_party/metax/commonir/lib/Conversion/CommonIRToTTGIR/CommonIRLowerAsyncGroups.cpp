#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/CommonIRToTTGIR/Passes.h"
#include "triton/Dialect/TritonGPU/IR/AsyncGroup.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "llvm/ADT/DenseMap.h"
#include <optional>

namespace mlir::triton::metax {
namespace ttg = mlir::triton::gpu;
#define GEN_PASS_DEF_COMMONIRLOWERASYNCGROUPS
#include "triton/Conversion/CommonIRToTTGIR/Passes.h.inc"

namespace {
// Mirror AsyncCopyGlobalToLocalOpConversion: the mask is an operand of the
// zero-filling LDG. It does not guard the instruction or select its width.
unsigned guaranteedRequests(ttg::AsyncCopyGlobalToLocalOp copy,
                            ModuleAxisInfoAnalysis &axisInfo) {
  if (!copy->hasAttr(kExplicitAsyncGroup))
    return 0;
  auto src = copy.getSrc().getType();
  auto dst = copy.getResult().getType();
  auto shared = dyn_cast<ttg::SwizzledSharedEncodingAttr>(dst.getEncoding());
  if (!isa<ttg::BlockedEncodingAttr>(src.getEncoding()) || !shared)
    return 0;
  auto layout = ttg::toLinearLayout(src);
  for (auto [dim, bits] : layout.getFreeVariableMasks())
    if (bits)
      return 0;
  unsigned maxVec = std::min(axisInfo.getContiguity(copy.getSrc()),
                             128u / dst.getElementTypeBitWidth());
  if (shared.getMaxPhase() > 1)
    maxVec = std::min(maxVec, shared.getVec());
  return ttg::getTotalElemsPerThread(src) / maxVec;
}

// Take the smallest guaranteed request count over all paths to the wait.
unsigned pendingRequests(ttg::AsyncWaitOp wait,
                         ModuleAxisInfoAnalysis &axisInfo) {
  struct State {
    Operation *before;
    unsigned commits;
    unsigned requests;
  };
  SmallVector<State> pending{{wait, 0, 0}};
  llvm::DenseMap<std::pair<Operation *, unsigned>, unsigned> seen;
  unsigned minimum = 63; // ARRIVE encodes the GVM count in six bits.
  while (!pending.empty() && minimum) {
    auto [before, commits, requests] = pending.pop_back_val();
    if (requests >= minimum)
      continue;
    // Revisiting the same point and group count with more requests cannot
    // lower the minimum. This also closes loops that do not commit a group.
    auto [it, inserted] = seen.try_emplace({before, commits}, requests);
    if (!inserted && it->second <= requests)
      continue;
    it->second = requests;
    auto follow = [&](Operation *point) {
      pending.push_back({point, commits, requests});
    };
    Operation *op = before->getPrevNode();
    // Both the header and the exit may come from before the loop (first
    // iteration or zero trips), or from the end of its body.
    if (auto loop = dyn_cast<scf::ForOp>(op ? op : before->getParentOp())) {
      follow(loop);
      follow(loop.getBody()->getTerminator());
      continue;
    }
    if (!op) {
      Operation *parent = before->getParentOp();
      if (isa<scf::IfOp>(parent))
        follow(parent);
      else
        minimum = requests;
      continue;
    }
    if (auto branch = dyn_cast<scf::IfOp>(op)) {
      follow(branch.thenYield());
      follow(branch.elseBlock() ? branch.elseYield().getOperation() : op);
      continue;
    }
    if (isa<ttg::AsyncCommitGroupOp>(op) && op->hasAttr(kExplicitAsyncGroup)) {
      if (++commits > wait.getNum()) {
        minimum = requests;
        continue;
      }
    } else if (auto copy = dyn_cast<ttg::AsyncCopyGlobalToLocalOp>(op)) {
      if (commits)
        requests = std::min(63u, requests + guaranteedRequests(copy, axisInfo));
    } else if ((isa<ttg::AsyncWaitOp>(op) &&
                op->hasAttr(kExplicitAsyncGroup)) ||
               isa<ttg::IGLPOp, ttg::SchedBoundOp, ttg::LocalLoadOp,
                   ttg::BarrierOp, ttg::BarrierSharedOp, ttg::GVMArriveOp>(
                   op)) {
      // These operations do not issue copies or change group membership.
    } else if (op->getNumRegions() || !isMemoryEffectFree(op)) {
      minimum = requests;
      continue;
    }
    follow(op);
  }
  return minimum;
}

struct CommonIRLowerAsyncGroups
    : impl::CommonIRLowerAsyncGroupsBase<CommonIRLowerAsyncGroups> {
  void runOnOperation() override {
    std::optional<ModuleAxisInfoAnalysis> axisInfo;
    SmallVector<ttg::AsyncCommitGroupOp> commits;
    WalkResult result = getOperation().walk([&](Operation *op) {
      if (!op->hasAttr(kExplicitAsyncGroup))
        return WalkResult::advance();
      if (isa<ttg::AsyncCopyGlobalToLocalOp>(op))
        return WalkResult::advance();
      if (!op->use_empty()) {
        op->emitOpError("explicit TLE groups cannot produce a consumed token");
        return WalkResult::interrupt();
      }
      if (auto wait = dyn_cast<ttg::AsyncWaitOp>(op)) {
        OpBuilder builder(wait);
        unsigned requests = 0;
        if (wait.getNum()) {
          if (!axisInfo)
            axisInfo.emplace(getOperation());
          requests = pendingRequests(wait, *axisInfo);
        }
        builder.create<ttg::GVMArriveOp>(wait.getLoc(), requests);
        wait.erase();
      } else if (auto commit = dyn_cast<ttg::AsyncCommitGroupOp>(op))
        commits.push_back(commit);
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      return signalPassFailure();
    for (auto commit : commits)
      commit.erase();
  }
};
} // namespace
} // namespace mlir::triton::metax
