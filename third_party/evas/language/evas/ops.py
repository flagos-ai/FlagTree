# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""TopK values/indices wrapper for the EVAS native builder.

RoPE is ordinary Triton math in operator code. Dual-die scheduling and
local-window planning are handled automatically by the backend with no
kernel-side language intrinsic.
"""

import operator

from triton._C import libtriton
from triton.language import core

_INDEX_DTYPE = core.dtype("int32")


def _constexpr_int(value, name):
    value = core._unwrap_if_constexpr(value)
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a compile-time integer")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be a compile-time integer") from None


def _constexpr_bool(value, name):
    value = core._unwrap_if_constexpr(value)
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a compile-time bool")
    return value


@core.builtin
def topk(x, k, axis=0, largest=True, _semantic=None):
    """Return ordered values/i32 indices; k is a power of two, axis may be negative."""
    k = _constexpr_int(k, "evas.topk k")
    dimension = _constexpr_int(axis, "evas.topk axis")
    largest = _constexpr_bool(largest, "evas.topk largest")
    x = _semantic.to_tensor(x)
    if not x.type.is_block():
        raise ValueError("evas.topk expects a block tensor")
    shape = list(x.shape)
    dimension = core._wrap_axis(dimension, len(shape))
    if k <= 0 or k > shape[dimension]:
        raise ValueError(f"evas.topk k={k} invalid for dimension size {shape[dimension]}")
    if k & (k - 1):
        raise ValueError(f"evas.topk k={k} must be a power of two")
    out_shape = list(shape)
    out_shape[dimension] = k
    vals_ty = core.block_type(x.dtype, out_shape)
    idxs_ty = core.block_type(_INDEX_DTYPE, out_shape)
    b = _semantic.builder
    op = libtriton.evas.create_topk(
        b,
        x.handle,
        k,
        dimension,
        largest,
        _INDEX_DTYPE.to_ir(b),
    )
    return (
        core.tensor(op.get_result(0), vals_ty),
        core.tensor(op.get_result(1), idxs_ty),
    )
