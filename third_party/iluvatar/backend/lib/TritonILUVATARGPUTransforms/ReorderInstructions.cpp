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
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dominance.h"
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
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/TritonGPUConversion.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include <memory>

// Fork of lib/Dialect/TritonGPU/Transforms/ReorderInstructions.cpp, kept
// otherwise verbatim so the two can be diffed. Both deviations exist to stop a
// shared-to-register load from being moved into the loop that consumes it:
// tritoniluvatargpu-hoist-layout-conversions deliberately lifts the s2r of a
// loop-invariant dot operand out of the loop, and putting it back costs
// one s2r per iteration and keeps that operand's shared buffer live across
// the whole loop.
//
//   - willIncreaseRegisterPressure no longer reports LocalLoadOp.
//   - The opIdx=1-after-opIdx=0 reordering is restricted to loads in the same
//     block. crossWriteSideEffectingOp does not stop it from crossing a loop
//     boundary: it resolves an `end` inside the loop to the enclosing scf.for
//     and only scans up to that, so a hoisted opIdx=1 load whose opIdx=0
//     partner sits in the loop gets moved in next to it.

namespace mlir {
namespace triton {
namespace gpu {

static bool willIncreaseRegisterPressure(Operation *op) {
  auto cvt = dyn_cast<triton::gpu::ConvertLayoutOp>(op);
  if (!cvt)
    return false;
  if (mlir::isa<triton::gpu::DotOperandEncodingAttr>(
          cvt.getType().getEncoding()))
    return true;
  return false;
}

// Return true if it has side effects that are either unknown or writes.
static bool hasWriteSideEffect(Operation *op) {
  auto effects = getEffectsRecursively(op);
  if (!effects)
    return false;
  return llvm::any_of(*effects, [](MemoryEffects::EffectInstance effect) {
    return !isa<MemoryEffects::Read, MemoryEffects::Allocate,
                MemoryEffects::Free>(effect.getEffect());
  });
}

// Return true if there is a write side effect on any path between start and end
// ops. This assumes start dominates end.
static bool crossWriteSideEffectingOp(Operation *start, Operation *end) {
  auto ancestor = start->getBlock()->findAncestorOpInBlock(*end);
  // Couldn't find an ancestor in the same block, conservatively assume true.
  if (!ancestor)
    return true;
  Operation *nextOp = start->getNextNode();
  while (nextOp) {
    if ((hasWriteSideEffect(nextOp)))
      return true;
    if (nextOp == ancestor)
      return false;
    nextOp = nextOp->getNextNode();
  }
  assert(false && "op doesn't dominate other");
  return true;
}

#define GEN_PASS_DECL_TRITONILUVATARGPUREORDERINSTRUCTIONS
#define GEN_PASS_DEF_TRITONILUVATARGPUREORDERINSTRUCTIONS
#include "TritonILUVATARGPUTransforms/Passes.h.inc"

class TritonILUVATARGPUReorderInstructionsPass
    : public impl::TritonILUVATARGPUReorderInstructionsBase<
          TritonILUVATARGPUReorderInstructionsPass> {
public:
  TritonILUVATARGPUReorderInstructionsPass() = default;

  Operation *getFirstUse(Operation *op) {
    std::vector<Operation *> users;
    for (auto user : op->getUsers()) {
      if (Operation *ancestor = op->getBlock()->findAncestorOpInBlock(*user))
        users.push_back(ancestor);
    }
    auto minOpIt =
        llvm::min_element(users, [](mlir::Operation *a, mlir::Operation *b) {
          return a->isBeforeInBlock(b);
        });
    return minOpIt != users.end() ? *minOpIt : nullptr;
  }

  void runOnOperation() override {
    ModuleOp m = getOperation();
    mlir::DominanceInfo dom(m);
    // sink conversion after the last dealloc
    // before the first use ancestor in its block
    m.walk([&](triton::gpu::ConvertLayoutOp op) {
      auto curr = mlir::Block::iterator(op);
      auto end = op->getBlock()->end();
      for (; curr != end && &*curr != getFirstUse(op); curr++)
        if (isa<triton::gpu::LocalDeallocOp>(&*curr))
          op->moveAfter(&*curr);
    });
    // Sink conversions into loops when they will increase
    // register pressure
    DenseMap<Operation *, Operation *> opToMove;
    auto moveAfter = [](Operation *lhs, Operation *rhs) {
      lhs->moveAfter(rhs);
    };
    m.walk([&](Operation *op) {
      if (!willIncreaseRegisterPressure(op))
        return;
      auto user_begin = op->user_begin();
      auto user_end = op->user_end();
      if (std::distance(user_begin, user_end) != 1)
        return;
      if (user_begin->getParentOfType<scf::ForOp>() ==
          op->getParentOfType<scf::ForOp>())
        return;
      opToMove.insert({op, *user_begin});
    });
    for (auto &kv : opToMove)
      kv.first->moveBefore(kv.second);
    // Move alloc(load) immediately after dependent load
    m.walk([&](triton::gpu::LocalAllocOp op) {
      if (!op.getSrc())
        return;
      Operation *argOp = op.getSrc().getDefiningOp();
      if (!argOp)
        return;
      // Don't hoist alloc if the src is a scalar as this may increase smem
      // pressure for no benefits.
      if (isa<arith::ConstantOp, triton::SplatOp>(argOp))
        return;
      moveAfter(op, argOp);
    });
    // Move transpositions just after their definition
    opToMove.clear();
    m.walk([&](triton::TransposeOpInterface op) {
      Operation *argOp = op.getSrc().getDefiningOp();
      if (!argOp)
        return;
      moveAfter(op, argOp);
    });
    // Move `dot` operand so that conversions to opIdx=1 happens after
    // conversions to opIdx=0
    m.walk([&](triton::gpu::LocalLoadOp op) {
      auto dstEncoding = mlir::dyn_cast<triton::gpu::DotOperandEncodingAttr>(
          op.getType().getEncoding());
      if (!dstEncoding)
        return;
      int opIdx = dstEncoding.getOpIdx();
      if (opIdx != 1)
        return;
      if (!op->hasOneUse())
        return;
      auto dotUser = dyn_cast<triton::DotOp>(*op->user_begin());
      if (!dotUser)
        return;
      auto AOp =
          dotUser.getOperand(0).getDefiningOp<triton::gpu::LocalLoadOp>();
      if (!AOp)
        return;
      if (op->getBlock() != AOp->getBlock())
        return;
      // Check that the conversion to OpIdx=1 happens before and can be moved
      // after the conversion to OpIdx=0.
      if (!dom.dominates(op.getOperation(), AOp.getOperation()))
        return;
      if (crossWriteSideEffectingOp(op, AOp))
        return;
      moveAfter(op, AOp);
    });
    return;
  }
};

} // namespace gpu
} // namespace triton
} // namespace mlir

namespace mlir {

std::unique_ptr<Pass> createTritonILUVATARGPUReorderInstructionsPass() {
  return std::make_unique<
      triton::gpu::TritonILUVATARGPUReorderInstructionsPass>();
}

} // namespace mlir
