#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/CommonIRToTTGIR/Passes.h"
#include "triton/Dialect/TritonGPU/IR/AsyncGroup.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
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

// Count only the committed suffix. A group can start in the preceding loop
// iteration. At its header both the initial and backedge counts must be safe.
unsigned pendingRequests(Operation *before, unsigned groups, unsigned commits,
                         ModuleAxisInfoAnalysis &axisInfo, bool followLoop) {
  unsigned requests = 0;
  for (auto *op = before->getPrevNode(); op; op = op->getPrevNode()) {
    if (isa<ttg::AsyncCommitGroupOp>(op) && op->hasAttr(kExplicitAsyncGroup)) {
      if (++commits > groups)
        return requests;
    } else if (auto copy = dyn_cast<ttg::AsyncCopyGlobalToLocalOp>(op)) {
      // ARRIVE encodes the GVM request count in its low six bits.
      if (commits)
        requests = std::min(63u, requests + guaranteedRequests(copy, axisInfo));
    } else if (isa<ttg::AsyncWaitOp>(op) && op->hasAttr(kExplicitAsyncGroup)) {
      continue;
    } else if (isa<ttg::IGLPOp, ttg::SchedBoundOp, ttg::LocalLoadOp,
                   ttg::BarrierOp, ttg::BarrierSharedOp, ttg::GVMArriveOp>(
                   op)) {
      // These operations do not issue copies or change group membership.
      continue;
    } else if (op->getNumRegions() || !isMemoryEffectFree(op)) {
      return requests;
    }
  }
  auto loop = dyn_cast<scf::ForOp>(before->getParentOp());
  if (!followLoop || !loop)
    return requests;
  // Bound the lookback to one iteration. Older history contributes zero.
  unsigned initial = pendingRequests(loop, groups, commits, axisInfo, false);
  unsigned backedge = pendingRequests(loop.getBody()->getTerminator(), groups,
                                      commits, axisInfo, false);
  return std::min(63u, requests + std::min(initial, backedge));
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
        if (unsigned groups = wait.getNum()) {
          if (!axisInfo)
            axisInfo.emplace(getOperation());
          requests = pendingRequests(wait, groups, 0, *axisInfo, true);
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
