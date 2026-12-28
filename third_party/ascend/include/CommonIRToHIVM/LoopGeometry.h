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

//===----------------------------------------------------------------------===//
// Make loops carry a tile's geometry instead of a pointer to it.
//
// A loop-carried block pointer hides the only number the lowering below
// TritonIR actually needs -- where the tile starts on this trip -- inside a
// pointer value that no arithmetic can read. Recovering it from outside the
// loop means guessing a closed form, and the only closed form that exists is
// `origin + trip * movement`: one fixed step per trip. A double-buffered loop
// breaks that immediately, because it puts one tt.advance under an scf.if and
// so moves one step on some trips and two on others.
//
// The loop itself has no such problem: it computes the right offsets already.
// This rewrite stops throwing them away. The pointer recurrence is replaced by
// an integer recurrence over the tile offsets, and each access rebuilds its own
// pointer from the loop-invariant frame plus the offsets carried to that trip.
// Nothing has to be predicted, so arbitrary control flow inside the body works.
//
// The rebuilt pointer is a plain tt.make_tensor_ptr with dynamic offsets, which
// is the form the geometry recovery already reads. That is deliberate: the hard
// case is turned into the case that is known to lower, rather than into a new
// one.
//===----------------------------------------------------------------------===//

#ifndef TRITON_ASCEND_COMMONIRTOHIVM_LOOPGEOMETRY_H
#define TRITON_ASCEND_COMMONIRTOHIVM_LOOPGEOMETRY_H

#include "mlir/IR/PatternMatch.h"

namespace mlir {
namespace triton {
namespace commonir {

/// Add the rewrite that turns a pointer recurrence in an scf.for into an
/// offset recurrence.
///
/// Must run before tile.copy is lowered: it works on the pointer operand the
/// copy still has. It is also idempotent -- a loop is only a candidate while
/// one of its copies still reads the carried pointer, which stops being true
/// as soon as the rewrite has run.
void populateLoopGeometryPatterns(RewritePatternSet &patterns);

} // namespace commonir
} // namespace triton
} // namespace mlir

#endif // TRITON_ASCEND_COMMONIRTOHIVM_LOOPGEOMETRY_H
