/*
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

#ifndef TLE_DIALECT_TRANSFORMS_REORDERLOOPLOADS_H
#define TLE_DIALECT_TRANSFORMS_REORDERLOOPLOADS_H

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"

#include <optional>

namespace mlir::triton::tle {

// Prefetch distance requested by the `tt.reorder` hint on `forOp`:
// std::nullopt without a hint, -1 for reorder=True (every unrolled iteration's
// loads go first), k >= 1 for reorder=k.
std::optional<int64_t> getReorderLoopLoadsDistance(scf::ForOp forOp);

void removeReorderLoopLoadsAttr(scf::ForOp forOp);

// `annotateFn` for loopUnrollByFactor: tags `op` with the unrolled iteration
// `iteration` it was cloned for.
void annotateUnrolledIteration(unsigned iteration, Operation *op, OpBuilder b);

// Reorders the loads of a loop that loopUnrollByFactor unrolled with
// annotateUnrolledIteration. The ops that came out of the loop sit between
// `opBeforeLoop` (nullptr when the loop was the first op of `parentBlock`) and
// `opAfterLoop` in `parentBlock`: the inlined body of a fully unrolled loop, or
// the main (and epilogue) loop of a partially unrolled one. Removes the
// iteration tags in either case.
void reorderLoopLoadsAfterUnroll(Block *parentBlock, Operation *opBeforeLoop,
                                 Operation *opAfterLoop, int64_t distance);

} // namespace mlir::triton::tle

#endif // TLE_DIALECT_TRANSFORMS_REORDERLOOPLOADS_H
