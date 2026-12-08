/*
 * Copyright (c) 2026, Shanghai Iluvatar CoreX Semiconductor Co., Ltd.
 * All Rights Reserved.
 *
 *    Licensed under the Apache License, Version 2.0 (the "License"); you may
 *    not use this file except in compliance with the License. You may obtain
 *    a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 *    Unless required by applicable law or agreed to in writing, software
 *    distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *    WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *    License for the specific language governing permissions and limitations
 *    under the License.
 */

#include "TritonILUVATARGPUTransforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include <memory>

namespace mlir {
namespace triton {
namespace gpu {

// Hoist convert_layout out of the loop if the src is defined out of the loop.
// This is a heuristic driven by optimizing fused attention kernels, in which
// we want to load Q tensor and keep it in register, instead of loading it
// (neither from global or shared memory) at every iteration of the loop.
static void hoistCvtDotOpOutOfLoop(ConvertLayoutOp cvtOp) {
  // Check the dst of cvt has dotOperand layout
  RankedTensorType rtType = dyn_cast<RankedTensorType>(cvtOp.getType());
  if (!rtType)
    return;
  Attribute encoding = rtType.getEncoding();
  if (!encoding)
    return;
  if (!isa<DotOperandEncodingAttr>(encoding))
    return;
  // Check the src of cvt is defined out of the loop
  auto srcDefOp = cvtOp.getSrc().getDefiningOp();
  if (srcDefOp) {
    scf::ForOp parentForOp = cvtOp->getParentOfType<scf::ForOp>();
    if (parentForOp && !parentForOp->isAncestor(srcDefOp)) {
      cvtOp->moveAfter(srcDefOp);
    }
  }
}

#define GEN_PASS_DECL_TRITONILUVATARGPUHOISTLAYOUTCONVERSIONS
#define GEN_PASS_DEF_TRITONILUVATARGPUHOISTLAYOUTCONVERSIONS
#include "TritonILUVATARGPUTransforms/Passes.h.inc"

struct TritonILUVATARGPUHoistLayoutConversionsPass
    : public impl::TritonILUVATARGPUHoistLayoutConversionsBase<
          TritonILUVATARGPUHoistLayoutConversionsPass> {
  using Base = impl::TritonILUVATARGPUHoistLayoutConversionsBase<
      TritonILUVATARGPUHoistLayoutConversionsPass>;

  TritonILUVATARGPUHoistLayoutConversionsPass() = default;
  explicit TritonILUVATARGPUHoistLayoutConversionsPass(int computeCapability) {
    this->computeCapability = computeCapability;
  }

  void runOnOperation() override {
    // Only MR and CQ keep a hoisted dot operand resident in registers; on the
    // other generations the operand would be re-materialized anyway, so the
    // hoist only lengthens its live range.
    if (this->computeCapability != 71 && this->computeCapability != 81)
      return;

    ModuleOp m = getOperation();
    SmallVector<ConvertLayoutOp> cvtOps;
    m.walk([&](ConvertLayoutOp cvtOp) { cvtOps.push_back(cvtOp); });

    for (auto cvtOp : cvtOps)
      hoistCvtDotOpOutOfLoop(cvtOp);
  }
};

} // namespace gpu
} // namespace triton
} // namespace mlir

namespace mlir {

std::unique_ptr<Pass>
createTritonILUVATARGPUHoistLayoutConversionsPass(int computeCapability) {
  return std::make_unique<
      triton::gpu::TritonILUVATARGPUHoistLayoutConversionsPass>(
      computeCapability);
}

} // namespace mlir
