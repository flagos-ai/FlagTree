#include "TritonHCUGPUToLLVM/TargetUtils.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/RegionUtils.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/TritonGPUConversion.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/LayoutUtils.h"

namespace mlir {
namespace triton {
namespace gpu {

#ifdef __TLE__
static bool isLikelyRemotePtr(Value ptr) {
  SmallVector<Value> worklist{ptr};
  DenseSet<Value> visited;
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    if (!visited.insert(cur).second)
      continue;
    Operation *def = cur.getDefiningOp();
    if (!def)
      continue;
    if (def->getName().getStringRef() == "tle.remote_pointers")
      return true;
    if (auto addPtr = dyn_cast<triton::AddPtrOp>(def)) {
      worklist.push_back(addPtr.getPtr());
      worklist.push_back(addPtr.getOffset());
      continue;
    }
    if (auto cvt = dyn_cast<triton::gpu::ConvertLayoutOp>(def)) {
      worklist.push_back(cvt.getSrc());
      continue;
    }
    if (auto bcast = dyn_cast<triton::BroadcastOp>(def)) {
      worklist.push_back(bcast.getSrc());
      continue;
    }
    if (auto expand = dyn_cast<triton::ExpandDimsOp>(def)) {
      worklist.push_back(expand.getSrc());
      continue;
    }
    if (auto reshape = dyn_cast<triton::ReshapeOp>(def)) {
      worklist.push_back(reshape.getSrc());
      continue;
    }
  }
  return false;
}

static bool comesFromRemoteLoad(Value value, DenseSet<Value> &visited) {
  if (!visited.insert(value).second)
    return false;
  Operation *def = value.getDefiningOp();
  if (!def)
    return false;

  if (auto load = dyn_cast<triton::LoadOp>(def))
    return isLikelyRemotePtr(load.getPtr());

  if (auto ifOp = dyn_cast<scf::IfOp>(def)) {
    auto result = dyn_cast<OpResult>(value);
    if (!result)
      return false;
    unsigned idx = result.getResultNumber();
    return comesFromRemoteLoad(ifOp.thenYield().getOperand(idx), visited) ||
           comesFromRemoteLoad(ifOp.elseYield().getOperand(idx), visited);
  }

  for (Value operand : def->getOperands()) {
    if (comesFromRemoteLoad(operand, visited))
      return true;
  }
  return false;
}
#endif

#define GEN_PASS_DEF_TRITONGPUREDUCEDATADUPLICATION
#include "triton/Dialect/TritonGPU/Transforms/Passes.h.inc"

class TritonGPUReduceDataDuplicationPass
    : public impl::TritonGPUReduceDataDuplicationBase<
          TritonGPUReduceDataDuplicationPass> {
public:
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    auto arch = getHCUArch(mod);
    bool supportsHcuTrans =
        arch && triton::HCU::supportsHcuMatrixTransLoadB8(*arch);
    size_t hcuLdsLimit =
        arch ? static_cast<size_t>(triton::HCU::getSharedMemorySize(*arch))
             : 64 * 1024;
    // Skip in warp-specialized modules so Membar never inserts an unrewritten
    // CTA-wide s_barrier for a subset of waves.
    bool hasWarpSpec =
        mod->hasAttr("ttg.total-num-warps") ||
        mod.walk([](Operation *op) {
             return isa<triton::gpu::WarpSpecializeOp,
                        triton::gpu::WarpSpecializePartitionsOp>(op)
                        ? WalkResult::interrupt()
                        : WalkResult::advance();
           })
            .wasInterrupted();
    bool enableHcuTrans = supportsHcuTrans && !hasWarpSpec;
    SmallVector<triton::gpu::ConvertLayoutOp> cvtOps;
    mod.walk(
        [&](triton::gpu::ConvertLayoutOp cvtOp) { cvtOps.push_back(cvtOp); });
    for (triton::gpu::ConvertLayoutOp cvtOp : cvtOps) {
      OpBuilder builder(cvtOp);
      auto srcType = cast<RankedTensorType>(cvtOp.getSrc().getType());
      auto dstType = cast<RankedTensorType>(cvtOp.getType());
      auto srcEncoding = srcType.getEncoding();
      if (isa<triton::gpu::SharedEncodingTrait>(srcEncoding))
        continue;
      auto dstDotOp =
          dyn_cast<triton::gpu::DotOperandEncodingAttr>(dstType.getEncoding());
      if (!dstDotOp) {
        // Rewrite gfx936 wave64 non-K-contiguous 8-bit HCU legacy MMAC
        // convert_layout(%src) -> tt.trans {order=[1,0]} -> #dot_op into
        // local_alloc -> memdesc_trans -> local_load for ds_read_m32x32_b8.
        if (!enableHcuTrans || triton::gpu::lookupThreadsPerWarp(builder) != 64)
          continue;
        if (!cvtOp->hasOneUse() || srcType.getRank() != 2 ||
            getIntOrFloatOrPtrBitWidth(srcType.getElementType()) != 8)
          continue;
        auto transOp = dyn_cast<triton::TransOp>(*cvtOp->user_begin());
        if (!transOp || transOp.use_empty() ||
            transOp.getOrder() != ArrayRef<int32_t>{1, 0})
          continue;
        auto transDstType = cast<RankedTensorType>(transOp.getType());
        auto transDotOp = dyn_cast<triton::gpu::DotOperandEncodingAttr>(
            transDstType.getEncoding());
        if (!transDotOp)
          continue;
        auto mfmaEnc =
            dyn_cast<triton::gpu::AMDMfmaEncodingAttr>(transDotOp.getParent());
        if (!mfmaEnc || !mfmaEnc.isHCUMmac() || mfmaEnc.getVersion() != 3 ||
            mfmaEnc.getMmacLayout() != triton::gpu::MmacLayout::LEGACY ||
            mfmaEnc.getInstrShape()[0] != 16 ||
            mfmaEnc.getInstrShape()[1] != 16)
          continue;
        auto order = getOrderForMemory(srcType);
        int kDimIndex = transDotOp.getOpIdx() == 0 ? 0 : 1; // needTrans = true
        if (order[0] == kDimIndex || srcType.getShape()[order[0]] < 16)
          continue;
#ifdef __TLE__
        DenseSet<Value> visited;
        if (comesFromRemoteLoad(cvtOp.getSrc(), visited))
          continue;
#endif
        if (!isa<triton::gpu::DistributedEncodingTrait>(srcEncoding) ||
            !isa<triton::gpu::DistributedEncodingTrait>(
                dstType.getEncoding()) ||
            !cvtNeedsSharedMemory(srcType, dstType))
          continue;
        auto func = cvtOp->getParentOfType<FunctionOpInterface>();
        // Avoid widening a wave-local convert_layout sync to a CTA s_barrier
        // inside potentially divergent control flow in multi-warp CTAs.
        if (triton::gpu::lookupNumWarps(cvtOp) > 1 &&
            mlir::isCvtWarpSync(toLinearLayout(srcType),
                                toLinearLayout(dstType))) {
          if (!func || !triton::isKernel(func) ||
              cvtOp->getParentOp() != func.getOperation() ||
              !cvtOp->getBlock()->isEntryBlock())
            continue;
        }
        auto sharedMemorySpace =
            triton::gpu::SharedMemorySpaceAttr::get(srcType.getContext());
        auto newCTALayout = triton::gpu::CTAEncodingAttr::get(
            mod.getContext(),
            transposeLinearLayout(
                triton::gpu::getCTALayout(srcEncoding).getLinearLayout(),
                transOp.getOrder()));
        auto sharedEnc = triton::gpu::SwizzledSharedEncodingAttr::get(
            mod.getContext(), transDotOp, srcType.getShape(), order,
            newCTALayout, srcType.getElementType(), /*needTrans=*/true,
            /*enableHcuTransLoadB8=*/true);
        size_t allocBytes = 1;
        bool exceedsLimit = false;
        for (int64_t dim : triton::gpu::getAllocationShapePerCTA(
                 sharedEnc, srcType.getShape())) {
          if (dim <= 0 || allocBytes > hcuLdsLimit / static_cast<size_t>(dim))
            exceedsLimit = true;
          else
            allocBytes *= static_cast<size_t>(dim);
        }
        if (exceedsLimit)
          continue;
        // Mark mutable to stop CSE from extending the temp buffer's lifetime
        // onto an earlier read-only allocation; emit all 3 ops at cvtOp.
        auto tmpType = triton::gpu::MemDescType::get(
            srcType.getShape(), srcType.getElementType(), sharedEnc,
            sharedMemorySpace, /*mutableMemory=*/true);
        Operation *cvtAnchor = (cvtOp->getNextNode() == transOp.getOperation())
                                   ? transOp->getNextNode()
                                   : cvtOp->getNextNode();
        Operation *transAnchor = transOp->getNextNode();
        Value origSrc = cvtOp.getSrc();
        Location cvtLoc = cvtOp.getLoc(), transLoc = transOp.getLoc();
        DictionaryAttr cvtAttrs = cvtOp->getDiscardableAttrDictionary();
        DictionaryAttr transAttrs = transOp->getDiscardableAttrDictionary();
        SmallVector<int32_t> transOrder(transOp.getOrder());
        auto tmp = triton::gpu::LocalAllocOp::create(builder, cvtLoc, tmpType,
                                                     origSrc);
        auto transTmp = triton::gpu::MemDescTransOp::create(builder, transLoc,
                                                            tmp, transOrder);
        auto newLoad = triton::gpu::LocalLoadOp::create(builder, transLoc,
                                                        transDstType, transTmp);
        transOp.replaceAllUsesWith(newLoad.getResult());
        transOp.erase();
        cvtOp.erase();
        ModuleAllocation afterAlloc(mod);
        size_t peak = (func && triton::isKernel(func))
                          ? afterAlloc.getSharedMemorySize(func)
                          : afterAlloc.getSharedMemorySize();
        if (peak > hcuLdsLimit) {
          OpBuilder rb(cvtAnchor);
          auto rCvt = triton::gpu::ConvertLayoutOp::create(rb, cvtLoc, dstType,
                                                           origSrc);
          if (cvtAttrs && !cvtAttrs.empty())
            rCvt->setDiscardableAttrs(cvtAttrs);
          rb.setInsertionPoint(transAnchor);
          auto rTrans = triton::TransOp::create(rb, transLoc, transDstType,
                                                rCvt, transOrder);
          if (transAttrs && !transAttrs.empty())
            rTrans->setDiscardableAttrs(transAttrs);
          newLoad.replaceAllUsesWith(rTrans.getResult());
          newLoad.erase();
          transTmp.erase();
          tmp.erase();
        }
        continue;
      }
#ifdef __TLE__
      DenseSet<Value> visited;
      if (comesFromRemoteLoad(cvtOp.getSrc(), visited))
        continue;
#endif
      if (!cvtNeedsSharedMemory(srcType, dstType))
        continue;
      auto order = getOrderForMemory(srcType);
      auto sharedMemorySpace =
          triton::gpu::SharedMemorySpaceAttr::get(srcType.getContext());
      auto tmpType = triton::gpu::MemDescType::get(
          dstType.getShape(), dstType.getElementType(),
          triton::gpu::SwizzledSharedEncodingAttr::get(
              mod.getContext(), dstDotOp, srcType.getShape(), order,
              triton::gpu::getCTALayout(srcEncoding), srcType.getElementType(),
              /*needTrans=*/false, supportsHcuTrans),
          sharedMemorySpace);
      auto tmp = triton::gpu::LocalAllocOp::create(builder, cvtOp.getLoc(),
                                                   tmpType, cvtOp.getSrc());
      auto newConvert = triton::gpu::LocalLoadOp::create(
          builder, cvtOp.getLoc(), dstType, tmp);
      cvtOp.replaceAllUsesWith(newConvert.getResult());
      cvtOp.erase();
    }
  }
};

} // namespace gpu
} // namespace triton
} // namespace mlir
