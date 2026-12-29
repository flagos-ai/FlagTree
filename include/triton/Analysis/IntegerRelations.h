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

#ifndef TRITON_ANALYSIS_INTEGERRELATIONS_H
#define TRITON_ANALYSIS_INTEGERRELATIONS_H

#include "mlir/IR/Value.h"
#include "llvm/ADT/APInt.h"
#include <optional>

namespace mlir::triton {

// Additional pointwise proofs when independent ranges lose correlations.
// Unknown input bits are arbitrary. Failure to prove a property says nothing
// about whether the property holds.
std::optional<llvm::APInt> getBitwiseUpperBound(Value value);

// True if every result bit depends only on the logical coordinate.
// The index may still cross groups; this is not a locality proof.
bool isStaticPositionFunction(Value value);

// Masks of possible source slots and of those that might require another
// lane, conditioned on the destination slot. The permutation maps
// physical bits (register then lane) to logical coordinate bits in a row.
// An empty result means the caller must keep the full set of candidates.
struct RegisterChoices {
  uint32_t possible = 0, remote = 0;
};
SmallVector<RegisterChoices> getRegisterChoices(Value index, unsigned slots,
                                                unsigned lanes,
                                                ArrayRef<unsigned> order);

// For a flat index (possibly with singleton dimensions) at position i, prove
// index / width == i / width. If a predicate is supplied, require the relation
// only where it is enabled. On success also report static position dependence
// when requested.
bool preservesAlignedGroup(Value index, unsigned width, Value predicate = {},
                           bool enabled = true, bool *staticPosition = nullptr);

} // namespace mlir::triton
#endif
