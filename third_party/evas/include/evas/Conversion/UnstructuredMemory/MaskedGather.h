// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#ifndef EVAS_CONVERSION_UNSTRUCTUREDMEMORY_MASKEDGATHER_H
#define EVAS_CONVERSION_UNSTRUCTUREDMEMORY_MASKEDGATHER_H

#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseMap.h"
#include <utility>

namespace mlir::triton::evas {
/// Build a destination-style kernel.take. Indices must already be valid for
/// the source: this primitive does not apply masks or insert a control guard.
Value createKernelTake(OpBuilder &builder, Location loc,
                       RankedTensorType resultType, Value input, Value indices,
                       int64_t dimension);
/// Select tensor values after access; it does not make a preceding read safe.
Value createKernelWhere(OpBuilder &builder, Location loc, Value mask, Value yes,
                        Value no);

/// Local-only preparation shared by direct, tensor-pointer and byte-view loads.
struct MaskedGatherPlan {
  /// Scalar control flag. The caller must skip all source reads when false.
  Value anyActive;
  /// Disabled offsets reuse an enabled offset; bits and index type are
  /// retained. If all lanes are disabled these offsets must not be used for
  /// source reads.
  Value safeIndices;
};

/// Reusable mask-selection values for multiple masked gathers in one block.
struct MaskedGatherMaskInfo {
  Value selected;
  Value anyActive;
};

using MaskedGatherMaskCache =
    llvm::DenseMap<std::pair<Block *, Value>, MaskedGatherMaskInfo>;

// Indices and mask are nonempty one-dimensional local tensors of equal size.
// Replaces disabled indices with an actually enabled index, preserving bits.
// The caller must guard all source reads with anyActive (also for null bases).
// When maskCache is provided, repeated gathers sharing one mask in the same
// block reuse its argmax index and any-active predicate.
MaskedGatherPlan
prepareMaskedGather(OpBuilder &builder, Location loc, Value indices, Value mask,
                    MaskedGatherMaskCache *maskCache = nullptr);
} // namespace mlir::triton::evas

#endif // EVAS_CONVERSION_UNSTRUCTUREDMEMORY_MASKEDGATHER_H
