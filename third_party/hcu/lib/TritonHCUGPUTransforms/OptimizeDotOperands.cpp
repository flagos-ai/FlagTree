#include "TritonHCUGPUToLLVM/TargetUtils.h"
#include "TritonHCUGPUTransforms/Passes.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/LayoutUtils.h"
#include "triton/Tools/LinearLayout.h"
#include <memory>
#include <optional>

#define DEBUG_TYPE "tritonhcugpu-optimize-dot-operands"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace mlir::triton::hcugpu {

namespace {

// This pattern creates LocalAllocOp and LocalLoadOp with unswizzled shared
// layout for the scale operand used in ScaledUpcastFp4Op/ScaledUpcastFp8Op.
// StreamPipeliner will respect the layout created here and pipeline ops
// according to the need.
//
// It matches
// tt.load -> ... -> hcug.scaled_upcast_x
//
// And rewrites it to
// tt.load -> ttg.local_alloc -> ttg.local_load -> ... -> hcug.scaled_upcast_x
template <typename OpTy>
class AllocSharedMemForUpcastedScales : public OpRewritePattern<OpTy> {
public:
  using OpRewritePattern<OpTy>::OpRewritePattern;

  AllocSharedMemForUpcastedScales(MLIRContext *context,
                                  triton::HCU::ISAFamily isaFamily)
      : OpRewritePattern<OpTy>(context), isaFamily(isaFamily) {}

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    if (isaFamily != mlir::triton::HCU::ISAFamily::CDNA4)
      return rewriter.notifyMatchFailure(op, "NYI: Only supported on CDNA4");

    auto forOp = op->template getParentOfType<scf::ForOp>();
    if (!forOp)
      return rewriter.notifyMatchFailure(op,
                                         "Don't alloc lds outside for loop");

    BackwardSliceOptions options;
    options.omitBlockArguments = true;
    SetVector<Operation *> slice;
    (void)getBackwardSlice(op.getOperand(1), &slice, options);
    tt::LoadOp loadOp;
    unsigned cnt = 0;
    bool hasAllocatedLDS = false;
    for (auto &op : slice) {
      if (isa<tt::LoadOp>(op)) {
        loadOp = dyn_cast<tt::LoadOp>(op);
        cnt++;
      } else if (isa<ttg::LocalLoadOp>(op)) {
        hasAllocatedLDS = true;
        break;
      }
    }

    if (hasAllocatedLDS)
      return rewriter.notifyMatchFailure(
          op, "There's already lds allocation in the def chain.");

    if (!loadOp || cnt != 1)
      return rewriter.notifyMatchFailure(
          op, "Require exactly 1 load in the def chain.");

    LDBG("Found load of scale: " << loadOp << " for ScaleUpcast: " << op);
    auto srcTy = dyn_cast<RankedTensorType>(loadOp.getType());
    auto sharedOrder = ttg::getOrderForMemory(srcTy);
    auto ctaLayout = ttg::getCTALayout(srcTy.getEncoding());

    auto ctx = loadOp.getContext();
    auto attr = ttg::SwizzledSharedEncodingAttr::get(ctx, 1, 1, 1, sharedOrder,
                                                     ctaLayout);
    Location loc = loadOp.getLoc();
    auto sharedMemorySpace = ttg::SharedMemorySpaceAttr::get(ctx);
    rewriter.setInsertionPointAfter(loadOp);
    auto alloc = ttg::LocalAllocOp::create(
        rewriter, loc,
        ttg::MemDescType::get(srcTy.getShape(), srcTy.getElementType(), attr,
                              sharedMemorySpace),
        loadOp.getResult());
    LDBG("Create alloc: " << alloc);

    auto localLoad = ttg::LocalLoadOp::create(rewriter, loc, srcTy, alloc);
    LDBG("Create localload: " << localLoad);

    rewriter.replaceAllUsesExcept(loadOp.getResult(), localLoad, alloc);
    return success();
  }

private:
  triton::HCU::ISAFamily isaFamily;
};

// A global load that feeds a dot operand is staged through shared memory only
// to change its register layout, which a global load gets for free.
//
// It matches
// tt.load : #blocked -> ttg.convert_layout -> #ttg.dot_op<opIdx = 0>
//
// And rewrites it to
// tt.load in the dot operand's own linear layout, whose conversion folds away.
//
// Only operand 0 qualifies: its K dimension is the one a lane reads in
// kWidth-sized contiguous runs. Opt-in, because a wider K extent (a rope tail
// block) makes the operand's layout unreadable and the fold a net loss.
class FoldLoadIntoDotOperand : public OpRewritePattern<ttg::ConvertLayoutOp> {
public:
  FoldLoadIntoDotOperand(MLIRContext *context,
                         tt::ModuleAxisInfoAnalysis &axisInfo)
      : OpRewritePattern<ttg::ConvertLayoutOp>(context), axisInfo(axisInfo) {}

  LogicalResult matchAndRewrite(ttg::ConvertLayoutOp cvt,
                                PatternRewriter &rewriter) const override {
    auto dstTy = dyn_cast<RankedTensorType>(cvt.getType());
    if (!dstTy)
      return failure();
    auto dstEnc =
        dyn_cast_or_null<ttg::DotOperandEncodingAttr>(dstTy.getEncoding());
    if (!dstEnc || dstEnc.getOpIdx() != 0)
      return failure();

    auto load = cvt.getSrc().getDefiningOp<tt::LoadOp>();
    if (!load)
      return failure();
    auto srcTy = dyn_cast<RankedTensorType>(load.getType());
    if (!srcTy || !isa<ttg::BlockedEncodingAttr>(srcTy.getEncoding()))
      return failure();
    // 16-bit is the only width whose dot operand keeps a contiguous lane read.
    if (srcTy.getElementTypeBitWidth() != 16)
      return failure();
    // The source layout's order says nothing about the addresses the load
    // actually computes: a stride or a gather keeps order [1, 0] and still
    // leaves K non-contiguous. Ask the axis analysis instead, and require a
    // run long enough for a lane to keep its kWidth-wide read.
    auto *ptrInfo = axisInfo.getAxisInfo(load.getPtr());
    if (!ptrInfo || ptrInfo->getContiguity(srcTy.getRank() - 1) <
                        static_cast<int64_t>(dstEnc.getKWidth()))
      return failure();
    // Otherwise the blocked form is still needed somewhere and nothing is
    // saved.
    if (!load->hasOneUse())
      return failure();

    auto linearEnc = ttg::LinearEncodingAttr::get(
        rewriter.getContext(), triton::gpu::toLinearLayout(dstTy));
    auto newTy = RankedTensorType::get(srcTy.getShape(), srcTy.getElementType(),
                                       linearEnc);

    rewriter.setInsertionPoint(load);
    // tt.load requires its result to carry the pointee's exact type, so the
    // address operands are re-typed too; the conversion folds into per-lane
    // offset arithmetic rather than staging through shared memory.
    SmallVector<Value, 4> newArgs;
    for (Value operand : load->getOperands()) {
      auto ty = dyn_cast<RankedTensorType>(operand.getType());
      if (!ty) {
        newArgs.push_back(operand);
        continue;
      }
      auto retyped =
          RankedTensorType::get(ty.getShape(), ty.getElementType(), linearEnc);
      newArgs.push_back(ttg::ConvertLayoutOp::create(rewriter, load.getLoc(),
                                                     retyped, operand));
    }
    auto newLoad = tt::LoadOp::create(rewriter, load.getLoc(), newTy, newArgs,
                                      load->getAttrs());
    rewriter.replaceOpWithNewOp<ttg::ConvertLayoutOp>(cvt, dstTy,
                                                      newLoad.getResult());
    rewriter.eraseOp(load);
    return success();
  }

private:
  tt::ModuleAxisInfoAnalysis &axisInfo;
};
} // namespace

#define GEN_PASS_DEF_TRITONHCUGPUOPTIMIZEDOTOPERANDS
#include "TritonHCUGPUTransforms/Passes.h.inc"

class TritonHCUGPUOptimizeDotOperands
    : public impl::TritonHCUGPUOptimizeDotOperandsBase<
          TritonHCUGPUOptimizeDotOperands> {
public:
  using Base::Base;

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();

    mlir::RewritePatternSet patterns(context);
    auto isaFamily = triton::HCU::deduceISAFamily(archGenerationName);
    patterns
        .add<AllocSharedMemForUpcastedScales<tt::hcugpu::ScaledUpcastFp8Op>,
             AllocSharedMemForUpcastedScales<tt::hcugpu::ScaledUpcastFp4Op>>(
            context, isaFamily);
    // Only pay for the analysis when the fold is enabled; the pattern holds a
    // reference, so it has to outlive applyPatternsGreedily either way.
    std::optional<tt::ModuleAxisInfoAnalysis> axisInfo;
    if (foldLoadToDotOperand) {
      axisInfo.emplace(m);
      patterns.add<FoldLoadIntoDotOperand>(context, *axisInfo);
    }
    ttg::ConvertLayoutOp::getCanonicalizationPatterns(patterns, context);
    if (failed(applyPatternsGreedily(m, std::move(patterns))))
      signalPassFailure();
  }
};

void registerTritonHCUGPUOptimizeDotOperands() {
  ::mlir::registerPass([]() -> std::unique_ptr<::mlir::Pass> {
    return createTritonHCUGPUOptimizeDotOperands();
  });
}

} // namespace mlir::triton::hcugpu
