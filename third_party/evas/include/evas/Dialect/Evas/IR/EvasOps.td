// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#ifndef EVAS_EVAS_OPS
#define EVAS_EVAS_OPS

include "mlir/Interfaces/SideEffectInterfaces.td"
include "triton/Dialect/Triton/IR/TritonTypes.td"
include "evas/Dialect/Evas/IR/EvasDialect.td"

//
// Op Base
//
class Evas_Op<string mnemonic, list<Trait> traits = []> :
    Op<Evas_Dialect, mnemonic, traits> {
}

//
// Compute Ops
//
def Evas_TopkOp : Evas_Op<"topk", [Pure]> {
  let summary = "top-k values and indices along a dimension";

  let description = [{
    Select the `k` largest elements of `input` along `dimension`, or the `k`
    smallest ones when `largest` is false. Both results are ordered, best
    element first. Ordering of NaNs and ties is unspecified; stability is not
    guaranteed.

    Both results have the shape of `input` with `dimension` replaced by `k`.
    `values` carries the element type of `input`; `indices` holds the position
    each selected element had in `input` along `dimension`, and its element
    type is signless i32, matching the Triton frontend. The input axis must
    fit this index range. SDK-specific narrower index limits are diagnosed
    when converting to kernel.topk.

    `k` must be a power of two: this op lives in TTIR, where tensor shapes are
    powers of two, so any other `k` would make the results illegal Triton
    tensors. Callers with a non-power-of-two `k` are expected to ask for the
    next power of two and slice the leading `k` elements — the results are
    ordered, so that prefix is the answer. EvoFC's `kernel.topk` does not
    enforce this; the constraint comes from the Triton level.

    The op is opaque to the Triton pipeline: it is `Pure`, carries no region,
    and survives TTIR untouched until `evas-triton-arith-to-linalg` constructs
    an unsigned-index `kernel.topk` and casts its indices back to i32 after
    checking capacity. Selection attributes mirror `kernel.topk`. `k` is an
    attribute rather than an operand because the EvoFC/VISA lowering below
    treats it as a compile-time constant.
  }];

  let arguments = (ins
    TT_FpIntTensor:$input,
    I64Attr:$k,
    I64Attr:$dimension,
    BoolAttr:$largest
  );

  let results = (outs
    TT_FpIntTensor:$values,
    TT_IntTensor:$indices
  );

  let builders = [
    // Derives both result types from `input`, `k` and `dimension`, so callers
    // cannot hand in shapes that disagree with the attributes.
    OpBuilder<(ins "Value":$input, "int64_t":$k, "int64_t":$dimension,
                   "bool":$largest, "Type":$indexElementType)>,
  ];

  let assemblyFormat = [{
    $input attr-dict `:` type($input) `->` type($values) `,` type($indices)
  }];

  let hasVerifier = 1;
}

#endif
