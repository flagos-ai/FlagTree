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

#include "triton/Analysis/Gather.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LayoutUtils.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::triton {
using namespace gpu;

unsigned getGatherScratchSize(RankedTensorType src) {
  return src.getNumElements() * llvm::divideCeil(getBitwidth(src), 8u);
}

GatherAccess getGatherAccess(RankedTensorType srcType, RankedTensorType idxType,
                             unsigned axis) {
  // Each output consumes its own index. Only the source column must be
  // available in its entirety in the querying warp (Triton #13139).
  LinearLayout srcLayout = toLinearLayout(srcType);
  LinearLayout idxLayout = toLinearLayout(idxType);

  Builder b(srcType.getContext());
  StringAttr kBlock = b.getStringAttr("block");
  StringAttr kWarp = b.getStringAttr("warp");
  StringAttr kLane = b.getStringAttr("lane");
  StringAttr kGatherDim = b.getStringAttr("dim" + Twine(axis));

  // With subpermutation layouts the source is complete in each querying
  // warp iff block and warp bits do not contribute to the gather axis.
  bool distributed = !idxLayout.sublayoutIsZero({kBlock, kWarp}, kGatherDim);
  if (!srcLayout.sublayoutIsZero({kBlock, kWarp}, kGatherDim))
    return {GatherScope::Shared, distributed};

  SmallVector<StringAttr> otherDims;
  for (unsigned dim = 0, rank = srcType.getRank(); dim < rank; ++dim) {
    if (dim != axis) {
      otherDims.push_back(b.getStringAttr("dim" + Twine(dim)));
    }
  }

  // The original aligned-column algorithm needs identical owners.
  // Backends can opt into remapGather for additional layouts.
  if (srcLayout.sublayout({kBlock, kWarp}, otherDims) !=
          idxLayout.sublayout({kBlock, kWarp}, otherDims) ||
      srcLayout.sublayout(kLane, otherDims) !=
          idxLayout.sublayout(kLane, otherDims))
    return {GatherScope::Shared, distributed};

  bool local = srcLayout.sublayoutIsZero(kLane, kGatherDim);
  return {local ? GatherScope::Thread : GatherScope::Warp, distributed};
}

// Compose the actual querying column with the source inverse. For a
// physical coordinate held fixed by the lowering, its contribution to
// the requested element must be reproducible by the current owner.
// This permits zero source bases and XORs of position bits.
GatherPlan remapGather(RankedTensorType src, RankedTensorType idx,
                       unsigned axis) {
  auto a = toLinearLayout(src);
  auto b = toLinearLayout(idx);
  Builder builder(src.getContext());
  auto reg = builder.getStringAttr("register");
  auto lane = builder.getStringAttr("lane");
  auto warp = builder.getStringAttr("warp");
  auto block = builder.getStringAttr("block");
  auto dims = standardOutDimNames(src.getContext(), src.getRank());
  auto gather = dims[axis];
  auto columns = dims;
  columns.erase(columns.begin() + axis);
  if (a.getInDimSize(block) != 1 || b.getInDimSize(block) != 1 ||
      a.getInDimSize(warp) != b.getInDimSize(warp) ||
      a.getInDimSize(lane) != b.getInDimSize(lane) ||
      !a.sublayoutIsZero(warp, gather))
    return {};

  auto inv = a.pseudoinvert();
  auto query = b.sublayout({reg, lane, warp}, columns)
                   .compose(inv.sublayout(columns, {reg, lane, warp}));
  auto sameOwner = [&](StringAttr owner, StringAttr other) {
    if (!inv.sublayoutIsZero(gather, owner))
      return false;
    auto physical = a.sublayout(owner, dims);
    auto needed = query.sublayout({reg, lane, warp}, owner).compose(physical);
    return needed.sublayout(owner, dims) == physical &&
           needed.sublayoutIsZero({reg, other}, dims);
  };
  if (!sameOwner(warp, lane))
    return {};
  // The query register fixes the base. Any other varying source-register
  // bit must be reached by the index, the lane or the warp. Correlated
  // bits can overestimate the candidate set, never omit a required slot.
  unsigned mask = 0;
  for (const auto &layout :
       {inv.sublayout(gather, reg), query.sublayout({lane, warp}, reg)})
    for (const auto &bases : llvm::make_second_range(layout.getBases()))
      for (const auto &basis : bases)
        mask |= basis.front();
  return {sameOwner(lane, warp) ? GatherScope::Thread : GatherScope::Warp,
          mask};
}

} // namespace mlir::triton
