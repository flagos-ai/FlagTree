/*
 * Copyright 2018-2020 Philippe Tillet
 * Copyright 2020-2022 OpenAI
 * Copyright 2025-     FlagOS Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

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
#include "triton/Analysis/Utility.h"
#ifdef __TLE__
#include "triton/Dialect/Triton/IR/Dialect.h"
#endif
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/TritonGPUConversion.h"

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
    bool thenRemote =
        comesFromRemoteLoad(ifOp.thenYield().getOperand(idx), visited);
    Block *elseBlock = ifOp.elseBlock();
    if (!elseBlock)
      return thenRemote;
    return thenRemote ||
           comesFromRemoteLoad(ifOp.elseYield().getOperand(idx), visited);
  }

  for (Value operand : def->getOperands()) {
    if (comesFromRemoteLoad(operand, visited))
      return true;
  }
  return false;
}

static bool isYieldedToRemoteLoadMergedIf(Value value) {
  for (OpOperand &use : value.getUses()) {
    auto yield = dyn_cast<scf::YieldOp>(use.getOwner());
    if (!yield)
      continue;

    auto ifOp = dyn_cast<scf::IfOp>(yield->getParentOp());
    if (!ifOp)
      continue;

    unsigned idx = use.getOperandNumber();
    if (idx >= ifOp.getNumResults())
      continue;

    DenseSet<Value> remoteVisited;
    if (comesFromRemoteLoad(ifOp.getResult(idx), remoteVisited))
      return true;
  }
  return false;
}

static bool mergedWithRemoteLoadThroughIf(Value value,
                                          DenseSet<Value> &visited) {
  if (!visited.insert(value).second)
    return false;

  if (isYieldedToRemoteLoadMergedIf(value))
    return true;

  for (OpOperand &use : value.getUses()) {
    auto cast = dyn_cast<UnrealizedConversionCastOp>(use.getOwner());
    if (!cast)
      continue;
    for (Value result : cast->getResults())
      if (mergedWithRemoteLoadThroughIf(result, visited))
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
    mod.walk([&](triton::gpu::ConvertLayoutOp cvtOp) -> void {
      OpBuilder builder(cvtOp);
      auto srcType = cast<RankedTensorType>(cvtOp.getSrc().getType());
      auto dstType = cast<RankedTensorType>(cvtOp.getType());
      auto srcEncoding = srcType.getEncoding();
      if (isa<triton::gpu::SharedEncodingTrait>(srcEncoding))
        return;
      auto dstDotOp =
          dyn_cast<triton::gpu::DotOperandEncodingAttr>(dstType.getEncoding());
      // The shared-memory dot operand path builds a swizzle for matrix data.
      // Address tensors use the ordinary convert_layout lowering.
      if (!dstDotOp || !srcType.getElementType().isIntOrFloat())
        return;
#ifdef __TLE__
      DenseSet<Value> visited;
      if (comesFromRemoteLoad(cvtOp.getSrc(), visited))
        return;
      DenseSet<Value> resultVisited;
      // A cluster-local branch and a cluster-remote branch can merge into the
      // same dot operand. If any arm comes from a remote load, keep all arms on
      // the direct register conversion path instead of staging only one arm.
      if (mergedWithRemoteLoadThroughIf(cvtOp.getResult(), resultVisited))
        return;
#endif
      if (!cvtNeedsSharedMemory(srcType, dstType))
        return;
      auto order = getOrderForMemory(srcType);
      auto sharedMemorySpace =
          triton::gpu::SharedMemorySpaceAttr::get(srcType.getContext());
      auto tmpType = triton::gpu::MemDescType::get(
          dstType.getShape(), dstType.getElementType(),
          triton::gpu::SwizzledSharedEncodingAttr::get(
              mod.getContext(), dstDotOp, srcType.getShape(), order,
              triton::gpu::getCTALayout(srcEncoding), srcType.getElementType()),
          sharedMemorySpace);
      auto tmp = triton::gpu::LocalAllocOp::create(builder, cvtOp.getLoc(),
                                                   tmpType, cvtOp.getSrc());
      auto newConvert = triton::gpu::LocalLoadOp::create(
          builder, cvtOp.getLoc(), dstType, tmp);
      cvtOp.replaceAllUsesWith(newConvert.getResult());
      cvtOp.erase();
    });
  }
};

} // namespace gpu
} // namespace triton
} // namespace mlir
