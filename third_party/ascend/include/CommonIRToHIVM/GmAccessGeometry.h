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
// Recover the global-memory geometry behind a pointer expression so a CommonIR
// access can be lowered straight to memref/HIVM ops.
//
// CommonIR sits below TritonIR: its lowering consumes the pointer value it was
// handed, and must not create a tt.* op to get the addressing done for it.
// Re-emitting tt.load/tt.store delegates the geometry to TritonToLinalg, which
// means the lowering depends on a pass above it. This header is how that
// dependency is paid off instead: the address expression is read once, turned
// into (base, offset, sizes, strides), and cut into a GM memref view.
//
// The arithmetic recovery itself is not reimplemented here. The incubated
// PtrAnalysis already derives a PtrState from an affine pointer expression and
// takes a plain OpBuilder, so it is used as a library.
//===----------------------------------------------------------------------===//

#ifndef TRITON_ASCEND_COMMONIRTOHIVM_GMACCESSGEOMETRY_H
#define TRITON_ASCEND_COMMONIRTOHIVM_GMACCESSGEOMETRY_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace triton {
namespace commonir {

/// The global-memory geometry of one tile access.
struct GmAccessGeometry {
  /// A memref in the GM address space that the tile view is cut out of.
  Value base;
  /// Tile extent per tile dimension.
  SmallVector<OpFoldResult> sizes;
  /// Element stride per tile dimension.
  SmallVector<OpFoldResult> strides;
  /// Flat element offset of the tile origin inside `base`.
  OpFoldResult offset;
};

/// Recover the GM geometry of `ptr` -- a tensor of pointers or a block pointer
/// -- for an access whose tile shape is `tileShape`.
///
/// Returns failure, leaving the IR untouched, when
///   - the address expression is not affine (a true gather/scatter),
///   - the recovered rank or extents do not match `tileShape`,
///   - a dimension is broadcast (stride 0), so the access is not a dense tile,
///   - or the base pointer has no GM memref to stand on.
///
/// The last case is a property of the kernel signature, not of the access: see
/// `commonir-tv-ptr-legalize`, which is what puts the memref there. Creating a
/// fresh pointer-to-memref materialization here instead is the direction that
/// nothing downstream resolves.
FailureOr<GmAccessGeometry> recoverGmGeometry(Value ptr,
                                              ArrayRef<int64_t> tileShape,
                                              OpBuilder &builder,
                                              Location loc);

/// Recover the in-bounds prefix length of every tile dimension that `mask`
/// describes, as index values clamped to [0, tileShape[d]].
///
/// Returns failure when the mask is not a per-dimension prefix: a mask whose
/// window starts away from zero, or one the mask analysis cannot read, has no
/// prefix to clip a DMA to. Predication is expressed structurally on this path
/// -- a clipped subview moves only the valid lanes -- so a mask that is not a
/// rectangle anchored at the tile origin is refused rather than approximated.
FailureOr<SmallVector<Value>> recoverMaskPrefix(Value mask,
                                                ArrayRef<int64_t> tileShape,
                                                OpBuilder &builder,
                                                Location loc);

/// Cut the tile described by `geom` out of its base as a GM memref.
Value emitGmTileView(OpBuilder &builder, Location loc,
                     const GmAccessGeometry &geom, ArrayRef<int64_t> tileShape,
                     Type elementType);

} // namespace commonir
} // namespace triton
} // namespace mlir

#endif // TRITON_ASCEND_COMMONIRTOHIVM_GMACCESSGEOMETRY_H
