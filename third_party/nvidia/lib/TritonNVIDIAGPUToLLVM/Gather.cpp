/*
 * Copyright 2026 FlagOS Contributors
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

#include "Allocation.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "triton/Analysis/ValueBounds.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::triton::nvidia_gpu {

// Aligned lanes agree on the column. They can send a single selected
// value only if its index is constant along the gather axis. Prove the
// invariant over every input of a recurrence, including the zero-trip case.
static bool isConstantAlong(Value index, unsigned axis) {
  using Item = std::pair<Value, unsigned>;
  DenseSet<Item> seen;
  SmallVector<Item> pending{{index, axis}};
  while (!pending.empty()) {
    auto [v, dim] = pending.pop_back_val();
    if (!seen.insert({v, dim}).second)
      continue;
    auto type = dyn_cast<RankedTensorType>(v.getType());
    if (!type) {
      if (!isUniformBranch(v))
        return false;
      continue;
    }
    if (dim >= type.getRank())
      return false;
    if (type.getDimSize(dim) == 1)
      continue;
    if (auto edge = getForwardedValue(v)) {
      pending.emplace_back(edge->condition, dim);
      pending.emplace_back(edge->source, dim);
      continue;
    }
    if (auto loop = getLoopValues(v)) {
      if (!llvm::all_of(loop->controls, isUniformBranch))
        return false;
      pending.emplace_back(loop->initial, dim);
      pending.emplace_back(loop->update, dim);
      continue;
    }
    if (auto choice = getConditionalValues(v)) {
      pending.emplace_back(choice->condition, dim);
      pending.emplace_back(choice->onTrue, dim);
      pending.emplace_back(choice->onFalse, dim);
      continue;
    }
    auto *op = v.getDefiningOp();
    if (!op)
      return false;
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      auto dense = dyn_cast<DenseElementsAttr>(c.getValue());
      if (!dense || !dense.isSplat())
        return false;
    } else if (auto expand = dyn_cast<ExpandDimsOp>(op)) {
      pending.emplace_back(expand.getSrc(), dim - (dim > expand.getAxis()));
    } else if (auto trans = dyn_cast<TransOp>(op)) {
      pending.emplace_back(trans.getSrc(), trans.getOrder()[dim]);
    } else if (auto reshape = dyn_cast<ReshapeOp>(op)) {
      if (reshape.getAllowReorder())
        return false;
      // Only follow a dimension preserved at the same linear stride.
      auto src = reshape.getSrc().getType();
      int64_t stride = 1, srcStride = 1;
      for (int64_t d = type.getRank() - 1; d > dim; --d)
        stride *= type.getDimSize(d);
      int64_t d = src.getRank() - 1;
      for (; d >= 0; --d) {
        if (stride == srcStride && src.getDimSize(d) == type.getDimSize(dim))
          break;
        srcStride *= src.getDimSize(d);
      }
      if (d < 0)
        return false;
      pending.emplace_back(reshape.getSrc(), d);
    } else if (isa<gpu::ConvertLayoutOp, BroadcastOp, BitcastOp, SplatOp>(op) ||
               (isa<arith::ArithDialect>(op->getDialect()) &&
                op->hasTrait<OpTrait::Elementwise>() && op->getNumOperands())) {
      for (Value operand : op->getOperands())
        pending.emplace_back(operand, dim);
    } else {
      return false;
    }
  }
  return true;
}

// Budget only the newly eligible routes. An aligned, undistributed
// gather already avoided scratch before the NVIDIA optimization.
static bool fitsRegisterBudget(RankedTensorType src, RankedTensorType idx,
                               unsigned candidates, bool local, bool uniform) {
  auto reg = StringAttr::get(src.getContext(), "register");
  auto layout = gpu::toLinearLayout(src);
  unsigned sourceSlots = layout.removeZeroBasesAlongDim(reg).getInDimSize(reg);
  // Estimate expansion in 32-bit words, not cycles. Each extra candidate
  // adds a select. A uniform column only sends the selected value.
  // For varying queries charge the unpacked upper bound, since packing
  // still needs extra extraction operations.
  uint64_t words = llvm::divideCeil(getBitwidth(src), 32u);
  uint64_t queries = gpu::getTotalElemsPerThread(idx);
  uint64_t resultWords = queries * words;
  uint64_t indexWords = queries * llvm::divideCeil(getBitwidth(idx), 32u);
  // Even single-candidate gathers can retain a long vector of indices
  // across the shuffles. Do not extend the register path when indices and
  // results alone could consume the full-occupancy register budget.
  constexpr unsigned registersPerThread = 65536 / 2048;
  if (indexWords + resultWords >= registersPerThread)
    return false;
  if (candidates == 1)
    return true;
  uint64_t selects = resultWords * (candidates - 1);
  uint64_t shuffles = local ? 0 : resultWords * (uniform ? 1 : candidates);
  // Local selects pay no cross-lane cost. Bound them in words so larger
  // single-query columns need not be staged just because they have many slots.
  bool localColumn = local && candidates * resultWords <= registersPerThread;
  if ((!localColumn && candidates > 16) || std::max(selects, shuffles) > 64)
    return false;

  // Staging writes each distinct source once. Charge a conservative four
  // register operations per staged word for the store and addressing.
  // An indexed shared load can return a 64-bit value in one instruction,
  // whereas a shuffle needs two words. On a tie avoid the CTA barrier.
  // Shared memory stores the actual bits, with subword values sharing
  // the same bank word. Counting a full register per byte overprices it.
  uint64_t sourceWords =
      llvm::divideCeil(uint64_t(sourceSlots) * getBitwidth(src), 32u);
  return shuffles + selects <= 4 * sourceWords + queries;
}

GatherPlan planGather(GatherOp op, RankedTensorType src, RankedTensorType idx) {
  auto access = getGatherAccess(src, idx, op.getAxis());
  bool aligned = access.scope != GatherScope::Shared;
  bool original = aligned && !access.distributedIndices;
  auto supported = [](RankedTensorType type) {
    return isa<gpu::BlockedEncodingAttr, gpu::LinearEncodingAttr,
               gpu::SliceEncodingAttr>(type.getEncoding());
  };
  if (!supported(src) || !supported(idx) || gpu::lookupNumCTAs(op) != 1 ||
      gpu::TritonGPUDialect::getThreadsPerWarp(
          op->getParentOfType<ModuleOp>()) != 32)
    return {original ? GatherScope::Warp : GatherScope::Shared, std::nullopt};

  GatherPlan plan{access.scope, std::nullopt};
  unsigned candidates;
  if (!aligned || !isa<gpu::BlockedEncodingAttr>(src.getEncoding()) ||
      !isa<gpu::BlockedEncodingAttr>(idx.getEncoding())) {
    // A linear layout may replicate a coordinate across lane and
    // register bits. Even aligned columns need the actual inverse.
    plan = remapGather(src, idx, op.getAxis());
    if (!plan.registerMask)
      return {};
    candidates = 1u << llvm::popcount(*plan.registerMask);
  } else {
    auto reg = StringAttr::get(op.getContext(), "register");
    candidates = gpu::toLinearEncoding(src).basesPerDim(
        reg, /*skipBroadcast=*/true)[op.getAxis()];
  }
  if (plan.scope == GatherScope::Warp) {
    // A newly introduced shuffle requires the entire warp. If the original
    // implementation already shuffled, leave it untouched in unknown control.
    if (!hasUniformControlFlow(op))
      return original ? plan : GatherPlan{};
    plan.selectAtSource = !plan.registerMask && candidates > 1 &&
                          isConstantAlong(op.getIndices(), op.getAxis());
  }
  if (!original && !fitsRegisterBudget(src, idx, candidates,
                                       plan.scope == GatherScope::Thread,
                                       plan.selectAtSource))
    return {};

  auto elem = src.getElementType();
  if (plan.scope == GatherScope::Warp && !plan.selectAtSource &&
      elem.isIntOrFloat() && (access.distributedIndices || plan.registerMask)) {
    unsigned bits = elem.getIntOrFloatBitWidth();
    if ((bits == 8 || bits == 16) && candidates % (32 / bits) == 0)
      plan.pack = 32 / bits;
  }
  return plan;
}

} // namespace mlir::triton::nvidia_gpu
