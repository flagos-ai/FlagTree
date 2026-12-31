#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#ifdef __FLAGTREE_REORDER_LOOP_LOADS__
#include "tle/dialect/include/Transforms/ReorderLoopLoads.h"
#endif // __FLAGTREE_REORDER_LOOP_LOADS__
#include "llvm/Support/Debug.h"

namespace mlir::triton {

#define GEN_PASS_DEF_TRITONLOOPUNROLL
#include "triton/Dialect/Triton/Transforms/Passes.h.inc"

#define DEBUG_TYPE "triton-loop-unroll"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

class LoopUnrollPass : public impl::TritonLoopUnrollBase<LoopUnrollPass> {

  int getUnrollFactorOrDefault(scf::ForOp forOp) {
    // Use the attribute attached to the loop if it exists otherwise set the
    // factor to 1 to suppress the unrolling.
    if (auto factor =
            forOp->getAttrOfType<IntegerAttr>(loopUnrollFactorAttrName))
      return factor.getInt();
    return 1;
  }

  const char *loopUnrollFactorAttrName = "tt.loop_unroll_factor";
  const char *pipelineStagesAttrName = "tt.num_stages";

public:
  void runOnOperation() override {
    LDBG("Loop unroll pass");
    SmallVector<scf::ForOp, 4> loops;
    getOperation()->walk([&](scf::ForOp forOp) {
      // Bail out for loops with unroll factor <= 1.
      if (getUnrollFactorOrDefault(forOp) > 1)
        loops.push_back(forOp);
    });

    auto ctx = getOperation()->getContext();
    for (auto loop : loops) {
      auto unrollFactor = getUnrollFactorOrDefault(loop);
#ifdef __FLAGTREE_REORDER_LOOP_LOADS__
      std::optional<int64_t> reorderDistance =
          tle::getReorderLoopLoadsDistance(loop);
      tle::removeReorderLoopLoadsAttr(loop);
      Block *parentBlock = loop->getBlock();
      Operation *opBeforeLoop = loop->getPrevNode(); // may be nullptr
      Operation *opAfterLoop = loop->getNextNode();  // at worst the terminator
#endif // __FLAGTREE_REORDER_LOOP_LOADS__
      loop->removeAttr(loopUnrollFactorAttrName);
      LDBG("Unrolling loop by " << unrollFactor << " times\n" << loop);
#ifdef __FLAGTREE_REORDER_LOOP_LOADS__
      auto annotate = [](unsigned i, Operation *op, OpBuilder b) {
        tle::annotateUnrolledIteration(i, op, b);
      };
      auto resultLoops = reorderDistance
                             ? loopUnrollByFactor(loop, unrollFactor, annotate)
                             : loopUnrollByFactor(loop, unrollFactor);
      if (reorderDistance)
        tle::reorderLoopLoadsAfterUnroll(parentBlock, opBeforeLoop, opAfterLoop,
                                         *reorderDistance);
#else
      auto resultLoops = loopUnrollByFactor(loop, unrollFactor);
#endif // __FLAGTREE_REORDER_LOOP_LOADS__
      // Do not pipeline the epilog loop.
      if (succeeded(resultLoops) && resultLoops->epilogueLoopOp) {
        (*resultLoops->epilogueLoopOp)
            ->setAttr(pipelineStagesAttrName,
                      mlir::IntegerAttr::get(IntegerType::get(ctx, 32), 1));
      }
    }
  }
};

} // namespace mlir::triton
