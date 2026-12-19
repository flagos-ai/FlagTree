# Copyright 2025-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import triton.language as tl
from triton._flagtree_backend import FLAGTREE_BACKEND
from triton.experimental.tle.language.gpu import buffered_tensor
from triton.experimental.tle.language.gpu import semantic as gpu_semantic
from triton.language.core import base_type, base_value, builtin

if TYPE_CHECKING:
    from .. import TLESemantic


def _normalize_raw_arg(arg, semantic):
    arg = tl.core._unwrap_if_constexpr(arg)
    if isinstance(arg, (buffered_tensor, tensor_fragment)):
        return arg
    return semantic.to_tensor(arg)


def _raw_arg_kind(arg):
    if isinstance(arg, tensor_fragment):
        return "tensor_fragment"
    if isinstance(arg, buffered_tensor):
        return "buffered_tensor"
    if arg.type.is_block():
        return "tensor"
    return "scalar"


def _raw_operand_handle(arg, tile_builder, _semantic):
    if isinstance(arg, tensor_fragment):
        return arg.full_tensor.handle
    if tile_builder is not None and isinstance(arg, buffered_tensor):
        # Raw calls hand native memref descriptors to the LLVM function, so a
        # CommonIR tile buffer must be bridged back to a memdesc first.
        return gpu_semantic.get_memdesc(arg, _semantic)
    return arg.handle


def _wrap_results(results, args, output_indices, tile_builder):
    if not results:
        return None
    values = []
    for result, index in zip(results, output_indices):
        arg = args[index]
        if isinstance(arg, buffered_tensor):
            # Restore the original tile buffer type before wrapping the result.
            if tile_builder is not None:
                result = tile_builder.create_tile_buffer_from_memdesc(arg.handle.get_type(), result)
            value, _ = arg.type._unflatten_ir([result], 0)
        else:
            ty = arg.full_tensor.type if isinstance(arg, tensor_fragment) else arg.type
            value = tl.tensor(result, ty)
        values.append(value)
    if len(values) == 1:
        return values[0]
    return tl.tuple(values)


def _tle_raw_call(func, args, *, output_indices, hint, _semantic: TLESemantic | None, _generator):
    func = tl.core._unwrap_if_constexpr(func)
    output_indices = tl.core._unwrap_if_constexpr(output_indices)
    hint = str(tl.core._unwrap_if_constexpr(hint) or "")
    mark_kernel_init_hook = getattr(func, "mark_kernel_init_hook", None)
    if mark_kernel_init_hook is not None:
        mark_kernel_init_hook(_semantic, _generator)
    if output_indices is not None and any(idx < 0 or idx >= len(args) for idx in output_indices):
        raise RuntimeError("Using invalid output_indices in tle_raw.call")

    args = [_normalize_raw_arg(arg, _semantic) for arg in args]
    deferred = getattr(func, "deferred", False)
    if not deferred and any(isinstance(arg, tensor_fragment) for arg in args):
        warnings.warn(
            "Tensor fragment arguments require deferred compilation in tle_raw.call; "
            "continuing in deferred mode. Set deferred=True in @dialect to avoid this warning.",
            UserWarning,
            stacklevel=2,
        )
        deferred = True

    builder = _semantic.builder
    tile_builder = None
    if gpu_semantic.COMMON_IR_ENABLED and FLAGTREE_BACKEND in ("hcu", "iluvatar"):
        tile_builder = builder

    handles = [_raw_operand_handle(arg, tile_builder, _semantic) for arg in args]
    if deferred:
        if output_indices is None:
            raise RuntimeError("Deferred tle_raw.call requires explicit output_indices=")
        kinds = [_raw_arg_kind(arg) for arg in args]
        for index in output_indices:
            if kinds[index] == "scalar":
                raise TypeError(f"Argument {index} cannot be designated as an output. "
                                "Only block tensors, tensor fragments, and buffered tensors are allowed.")
        region = func.create_region_deferred(builder, handles, output_indices, hint=hint, arg_info_list=kinds)
    else:
        llvm = func.make_llvm(builder.get_context())
        name = getattr(func, "lowered_func_name", None) or getattr(func, "extern_func_name", None) or ""
        if output_indices is None:
            output_indices = builder.compute_alias_operand_indices(llvm, handles, name)
        region = func.create_region_by_llvm(builder, llvm, handles, output_indices, hint, name)
    return _wrap_results(region.get_results(), args, output_indices, tile_builder)


class tensor_fragment_type(base_type):

    def __init__(self, tensor_type):
        self.tensor_type = tensor_type

    def __eq__(self, other):
        return (isinstance(other, tensor_fragment_type) and self.tensor_type == other.tensor_type)

    def __repr__(self):
        return f"tensor_fragment_type({self.tensor_type!r})"

    def mangle(self):
        return f"fragment_{self.tensor_type.mangle()}"

    def _flatten_ir_types(self, builder, out):
        self.tensor_type._flatten_ir_types(builder, out)

    def _unflatten_ir(self, handles, cursor):
        tensor, cursor = self.tensor_type._unflatten_ir(handles, cursor)
        return tensor_fragment(tensor), cursor


class tensor_fragment(base_value):

    def __init__(self, tensor: tl.tensor):
        if not (isinstance(tensor, tl.tensor) and tensor.type.is_block()):
            actual_type = tensor.type if isinstance(tensor, tl.tensor) else type(tensor).__name__
            raise TypeError(f"The constructor of tensor_fragment expects a block tensor, got {actual_type}")
        self.full_tensor = tensor
        self.type = tensor_fragment_type(tensor.type)

    def _flatten_ir(self, handles):
        self.full_tensor._flatten_ir(handles)

    def __repr__(self):
        return f"tensor_fragment_({self.full_tensor!r})"


@builtin
def fragment(x: tl.tensor, _semantic=None):
    return tensor_fragment(x)


@builtin
def call(func, args, output_indices=None, hint="", _semantic: TLESemantic | None = None, _generator=None):
    return _tle_raw_call(func, args, output_indices=output_indices, hint=hint, _semantic=_semantic,
                         _generator=_generator)


@builtin
def call_smem(func, args, output_indices=None, hint="", _semantic: TLESemantic | None = None, _generator=None):
    return _tle_raw_call(func, args, output_indices=output_indices, hint=hint, _semantic=_semantic,
                         _generator=_generator)


# Ascend backend entry point.  String op names carry an ``<backend>_<op>``
# prefix which is stripped before dispatching to the custom op registered for
# that backend::
#
#     pair = tle.raw.call("ascend_sort32", src0, src1, repeat_times, out=pair)
#
# is equivalent to
#
#     pair = tle.dsa.ascend.raw("sort32", src0, src1, repeat_times, out=pair)
#
# with identical IR (the previous Ascend-only entry stays available).
if FLAGTREE_BACKEND == "ascend":
    from triton.experimental.tle.language.dsa.ascend.core import raw as _ascend_raw
    from triton.language.extra.cann.extension import builtin as _ascend_builtin

    @_ascend_builtin
    def call(op, *args, output_indices=None, out=(), _semantic=None):
        op = getattr(op, "value", op)
        if not isinstance(op, str):
            raise ValueError(f"tle.raw.call on Ascend expects an 'ascend_<op>' string, got {op!r}")
        backend, _, name = op.partition("_")
        if backend != "ascend" or not name:
            raise ValueError(f"unknown raw backend prefix in {op!r}")
        return _ascend_raw(name, *args, out=out, _semantic=_semantic)

    def call_smem(*args, **kwargs):
        raise NotImplementedError("tle.raw.call_smem is not supported on the Ascend backend")
