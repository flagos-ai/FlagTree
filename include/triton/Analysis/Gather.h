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

#ifndef TRITON_ANALYSIS_GATHER_H
#define TRITON_ANALYSIS_GATHER_H

#include "triton/Analysis/IntegerRelations.h"
#include "triton/Tools/LinearLayout.h"
#include "llvm/ADT/DenseMap.h"
#include <optional>

namespace mlir {
class Operation;
class RankedTensorType;
namespace triton {
class GatherOp;

enum class GatherScope { Shared, Thread, Warp };

struct GatherRemapping {
  // Map the physical query coordinates and dynamic index to a
  // source register and lane in the current warp.
  LinearLayout route;
  unsigned registerMask;
};

// A register path names all possible sources for a fixed result register.
// With aligned columns only the index varies. Otherwise the querying lane
// and warp can change the source register too, even for a constant index.
struct GatherPlan {
  GatherScope scope = GatherScope::Shared;
  std::optional<GatherRemapping> remap;
  unsigned pack = 1;
  bool selectAtSource = false;
  SmallVector<RegisterChoices, 0> slots = {};
};

// Only the target selects a cost model. Row locality is a separate,
// layout-independent proof and cannot be overridden by this policy.
struct GatherPolicy {
  GatherPlan (*plan)(GatherOp, RankedTensorType, RankedTensorType) = nullptr;
  bool (*useWarpRows)(GatherOp, unsigned) = nullptr;
};

using GatherPlans = llvm::DenseMap<Operation *, GatherPlan>;

struct GatherAccess {
  GatherScope scope;
  bool distributedIndices;
};

GatherAccess getGatherAccess(RankedTensorType src, RankedTensorType indices,
                             unsigned axis);

// Find a local copy in the querying warp by composing the column map with
// the source inverse. Failure to prove ownership requires scratch.
GatherPlan remapGather(RankedTensorType src, RankedTensorType indices,
                       unsigned axis);

// The caller checks the layout and extent before asking whether every
// observed index remains in its aligned group.
enum class GatherRowProof { Unknown, GuardedUse, WholeIndex };
GatherRowProof proveGatherRows(GatherOp op, unsigned width, unsigned vec);

unsigned getGatherScratchSize(RankedTensorType src);
} // namespace triton
} // namespace mlir
#endif
