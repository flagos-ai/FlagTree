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

// Subtract the physical coordinates we intend to hold fixed before
// inverting the source. A nonzero warp basis need not split a column:
// it can permute a complete replica within each warp. In that case the
// inverse must account for the permutation when computing the sender.
GatherPlan remapGather(RankedTensorType src, RankedTensorType idx,
                       unsigned axis) {
  auto source = toLinearLayout(src);
  auto query = toLinearLayout(idx);
  Builder b(src.getContext());
  auto reg = b.getStringAttr("register");
  auto lane = b.getStringAttr("lane");
  auto warp = b.getStringAttr("warp");
  auto block = b.getStringAttr("block");
  auto index = b.getStringAttr("dim" + Twine(axis));
  if (source.getInDimSize(block) != 1 || query.getInDimSize(block) != 1 ||
      source.getInDimSize(warp) != query.getInDimSize(warp) ||
      source.getInDimSize(lane) != query.getInDimSize(lane))
    return {};

  auto inverse = source.pseudoinvert();
  if (!inverse.sublayoutIsZero(index, warp))
    return {};

  auto solve = [&](bool local) -> GatherPlan {
    auto bases = query.getBases();
    for (auto &[dim, vectors] : bases) {
      for (auto [bit, vector] : llvm::enumerate(vectors)) {
        // The gather axis is supplied by the index, not by the query.
        vector[axis] = 0;
        if (dim == warp || (local && dim == lane))
          for (auto [v, fixed] : llvm::zip(vector, source.getBasis(dim, bit)))
            v ^= fixed;
      }
    }
    auto &indexBases = bases[index];
    for (int i = 0; i < source.getOutDimSizeLog2(index); ++i) {
      std::vector<int32_t> basis(src.getRank());
      basis[axis] = 1 << i;
      indexBases.push_back(std::move(basis));
    }
    LinearLayout residual(std::move(bases), source.getOutDims(),
                          /*requireSurjective=*/false);
    auto route = residual.compose(inverse);
    auto inputs = llvm::to_vector(route.getInDimNames());
    if (!route.sublayoutIsZero(inputs, warp) ||
        (local && !route.sublayoutIsZero(inputs, lane)))
      return {};

    // The query register fixes the base. Vary only the bits affected by
    // the other inputs. Correlated bits can overestimate the set safely.
    auto address = route.sublayout(inputs, {reg, lane});
    unsigned mask = 0;
    for (const auto &[dim, vectors] : address.getBases())
      if (dim != reg)
        for (const auto &basis : vectors)
          mask |= basis.front();
    return {local ? GatherScope::Thread : GatherScope::Warp,
            GatherRemapping{std::move(address), mask}};
  };
  if (inverse.sublayoutIsZero(index, lane)) {
    auto local = solve(true);
    if (local.remap)
      return local;
  }
  return solve(false);
}

} // namespace mlir::triton
