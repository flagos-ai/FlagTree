/*
 * Copyright 2018-2020 Philippe Tillet
 * Copyright 2020-2022 OpenAI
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

#ifndef TRITON_ANALYSIS_VALUEBOUNDS_H
#define TRITON_ANALYSIS_VALUEBOUNDS_H

#include "mlir/Interfaces/InferIntRangeInterface.h"
#include <optional>

namespace mlir::triton {

// Whether all lanes take the same arm of a scalar branch.
bool isUniformBranch(Value condition);

// Prove participation at a collective, including loop bounds and CFG edges.
bool hasUniformControlFlow(Operation *op);

// The two SSA values that may flow to a select or an scf.if result. This
// says nothing about whether different lanes take the same branch.
struct ConditionalValues {
  Value condition, onTrue, onFalse;
};
std::optional<ConditionalValues> getConditionalValues(Value result);

// Forwarding is exact for this edge. Lane-uniformity proofs must also
// check the condition, unlike a per-element range proof.
struct ForwardedValue {
  Value source, condition;
};
std::optional<ForwardedValue> getForwardedValue(Value value);

// Loop header recurrence. Entry covers the zero-trip case. Advances must be
// considered simultaneously, including swaps between carried arguments.
struct LoopValues {
  BlockArgument argument;
  Value initial, update;
  SmallVector<Value, 3> controls;
};
std::optional<LoopValues> getLoopValues(Value value);

// A bound valid for every scalar element, independent of tensor layout.
// Unknown integer values have the full range of the element type.
std::optional<ConstantIntRanges> getElementRange(Value value);

} // namespace mlir::triton
#endif
