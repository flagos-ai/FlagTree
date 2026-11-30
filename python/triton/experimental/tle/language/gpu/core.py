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

# flagtree tle
from __future__ import annotations

import builtins
import triton.language.core as tl
from typing import Optional, Sequence, TYPE_CHECKING
from enum import Enum
from triton._C.libtriton import ir
from . import types as tle
from . import semantic as tle_semantic
from .mthreads import common as mthreads_common
from .mthreads import buffer as mthreads_buffer
from .mthreads import copy as mthreads_copy
from .mthreads import warp_specialize as mthreads_warp_specialize
from .mthreads import wgmma as mthreads_wgmma
from .iluvatar import copy as iluvatar_copy
from .iluvatar import layout as iluvatar_layout
from triton.compiler.code_generator import flatten_values_to_ir, unflatten_ir_values

from triton.language.core import (
    constexpr,
    tensor,
    range,
    range as _tl_range,
)

if TYPE_CHECKING:
    from .. import TLESemantic

# Address space 3 matches the shared-memory space used in TritonGPU lowering.
SHARED_MEMORY_ADDRESS_SPACE = 3

_WGMMA_PIPELINE_MODE_ATTR = "tle.wgmma_pipeline_mode"
_WGMMA_PIPELINE_MODE_USER_PROMISE = "user_promise"


def _mark_wgmma_user_promise(_semantic: TLESemantic | None, _generator):
    if _generator is None or _semantic is None:
        return
    # This module attribute is NVIDIA-specific and must not leak into mthreads IR.
    if mthreads_common.enabled():
        return
    _generator.module.set_attr(
        _WGMMA_PIPELINE_MODE_ATTR,
        _semantic.builder.get_string_attr(_WGMMA_PIPELINE_MODE_USER_PROMISE),
    )


def _is_wgmma_user_promise_marked(_generator):
    if _generator is None:
        return False
    mode = _generator.module.get_operation().get_str_attr(_WGMMA_PIPELINE_MODE_ATTR)
    return mode == _WGMMA_PIPELINE_MODE_USER_PROMISE


class pipeline(range):
    """
    Iterator that counts upward forever, with parallel execution semantics.

    This is a special iterator used to implement similar semantics to Python's :code:`range` in the context of
    :code:`triton.jit` functions. In addition, it allows user to pass extra attributes to the compiler.
    :param bind_sub_block: Tells the compiler if multiple vector cores participate in the loop.
        This is used in the mixed cube-vector kernel on 910B. The number of vector cores is determined by the number of
        iteration in this loop. Currently on 910B, max 2 vector cores could be used.
    """

    def __init__(self, arg1, arg2=None, step=None, num_stages=None, loop_unroll_factor=None):
        super().__init__(arg1, arg2, step, num_stages, loop_unroll_factor)


@tl.builtin
def set_layout(value, layout, _semantic=None):
    """tle.gpu.set_layout op"""
    layout = tl._unwrap_if_constexpr(layout)
    if not hasattr(layout, "to_ir"):
        raise ValueError(f"tle.gpu.set_layout expects a layout with to_ir(), got {type(layout)}")
    if not isinstance(value, tl.tensor):
        value = _semantic.to_tensor(value)
    if not value.type.is_block():
        raise ValueError("tle.gpu.set_layout only supports block tensors")
    if not hasattr(_semantic.builder, "ensure_ttg_layout_attrs"):
        raise RuntimeError("tle.gpu.set_layout requires a Triton build with __TLE__ explicit "
                           "layout support (ir.builder.ensure_ttg_layout_attrs is missing). "
                           "This backend likely uses its own TLE variant "
                           "(e.g. __ILUVATAR_TLE__/__MCTLE__) that does not implement this op.")
    options = _semantic.builder.options
    _semantic.builder.ensure_ttg_layout_attrs(
        int(getattr(options, "num_warps")),
        int(getattr(options, "warp_size", 32)),
        int(getattr(options, "num_ctas", 1)),
    )
    target_encoding = layout.to_ir(_semantic.builder)
    return tl.tensor(
        _semantic.builder.create_tle_gpu_set_layout(value.handle, target_encoding),
        value.type,
    )


@tl.builtin
def indexed32(value, src, _semantic=None):
    """Full-warp indexed U32 transport for the checked [4,32] E32 interface.

    All 32 lanes must reach each call, including inactive output rows. Callers
    initialize every source and supply indices in [0,31]; no index truncation
    or participation mask is inferred here. This operation is side effectful,
    convergent and non-duplicable in the owning NVIDIA lowering.
    """
    from .types import BlockEncoding
    for operand, dtype in ((value, tl.uint32), (src, tl.int32)):
        if not isinstance(operand, tl.tensor) or operand.type.shape != [4, 32] or operand.dtype != dtype:
            raise ValueError("indexed32 requires U32[4,32] and I32[4,32] E32 operands")
    options = _semantic.builder.options
    if (getattr(options, "num_warps", None) != 4 or getattr(options, "warp_size", 32) != 32
            or getattr(options, "num_ctas", 1) != 1):
        raise ValueError("indexed32 requires four full 32-lane warps and one CTA")
    if not hasattr(_semantic.builder, "create_tle_gpu_indexed32"):
        raise RuntimeError("indexed32 requires the checked __TLE__ NVIDIA lowering")
    layout = BlockEncoding([1, 1], [1, 32], [4, 1], [1, 0])
    value = set_layout(value, layout, _semantic=_semantic)
    src = set_layout(src, layout, _semantic=_semantic)
    result = tl.tensor(_semantic.builder.create_tle_gpu_indexed32(value.handle, src.handle), value.type)
    return set_layout(result, layout, _semantic=_semantic)


@tl.builtin
def fence_proxy_async_global(_semantic=None):
    """Order global-memory accesses between the generic and async proxies.

    This per-thread fence does not synchronize threads or acquire a tensor-map
    descriptor. Cross-thread synchronization must be established separately;
    reader-side placement requires acquiring publication before the fence.
    Requires NVIDIA SM90 / PTX 8.0.
    """
    builder = _semantic.builder
    if not hasattr(builder, "create_tle_gpu_fence_proxy_async_global"):
        raise RuntimeError(
            "fence_proxy_async_global requires a Triton build with "
            "__TLE__ global async-proxy fence support"
        )
    builder.create_tle_gpu_fence_proxy_async_global()


@tl.builtin
def tensor_map_fenceproxy_acquire(descriptor, _semantic=None):
    """Acquire host-written tensor-map data before its first TMA use."""
    if not isinstance(descriptor, tl.tensor) or not isinstance(
        descriptor.type, tl.pointer_type
    ):
        raise ValueError("tensor_map_fenceproxy_acquire expects a pointer")
    builder = _semantic.builder
    if not hasattr(builder, "create_tle_gpu_tensor_map_fenceproxy_acquire"):
        raise RuntimeError(
            "tensor_map_fenceproxy_acquire requires a Triton build with "
            "__TLE__ tensor-map support"
        )
    builder.create_tle_gpu_tensor_map_fenceproxy_acquire(descriptor.handle)


@tl.builtin
def reinterpret_tensor_map(descriptor, destination, _semantic=None):
    """Type a raw tensor-map entry for copies into ``destination``."""
    if not isinstance(descriptor, tl.tensor) or not isinstance(
        descriptor.type, tl.pointer_type
    ):
        raise ValueError("reinterpret_tensor_map descriptor must be a pointer")
    if not isinstance(destination, tle.buffered_tensor):
        raise ValueError(
            "reinterpret_tensor_map destination must be a buffered_tensor"
        )
    builder = _semantic.builder
    if not hasattr(builder, "create_tle_gpu_reinterpret_tensor_map"):
        raise RuntimeError(
            "reinterpret_tensor_map requires a Triton build with __TLE__ "
            "tensor-map support"
        )
    # Scope cloning restores buffered shapes as Python tuples; block_type
    # accepts lists or Triton tuples, so normalize at this TLE boundary.
    block_type = tle.physical_tensor_map_block_type(destination.dtype, list(destination.shape))
    handle = builder.create_tle_gpu_reinterpret_tensor_map(
        descriptor.handle,
        block_type.to_ir(builder),
        destination.dtype.is_int_signed(),
    )
    shape = [
        tl.full((), extent, tl.int32, _semantic=_semantic)
        for extent in destination.shape
    ]
    running_stride = 1
    stride_values = []
    for extent in reversed(destination.shape):
        stride_values.append(running_stride)
        running_stride *= extent
    strides = [
        tl.full((), stride, tl.int64, _semantic=_semantic)
        for stride in reversed(stride_values)
    ]
    return tl.tensor_descriptor(handle, shape, strides, block_type)


class range(_tl_range):
    """
    FlagTree/TLE extension of :func:`triton.language.range`.

    Behaves exactly like ``tl.range`` but adds the ``reorder`` hint, a TLE-specific
    extension that is intentionally kept out of the upstream Triton primitive.

    :param reorder: If ``True`` (and ``loop_unroll_factor`` is set), instructs the
        FlagTree ``reorder-loop-loads`` optimization to cluster loads produced by the
        unrolled loop body ahead of the remaining ops, improving memory-latency hiding.
        Requires a FlagTree build with ``__FLAGTREE_REORDER_LOOP_LOADS__`` enabled.
    :type reorder: bool
    """

    def __init__(self, arg1, arg2=None, step=None, num_stages=None, loop_unroll_factor=None,
                 disallow_acc_multi_buffer=False, flatten=False, warp_specialize=False, disable_licm=False,
                 reorder=False):
        super().__init__(arg1, arg2, step, num_stages, loop_unroll_factor, disallow_acc_multi_buffer, flatten,
                         warp_specialize, disable_licm)
        self.reorder = reorder


class WarpSpecializeCallerContext:

    def __init__(self, num_warps: int):
        self.num_warps = num_warps

    def mangle(self):
        return f"_TLEWSNW{self.num_warps}"

    def initialize_callee(self, fn, builder):
        fn.set_attr("ttg.num-warps", builder.get_int32_attr(self.num_warps))


def _is_distributed_rt_context(value):
    try:
        from triton.runtime import DistributedRtContext
    except ImportError:
        return False
    return isinstance(value, DistributedRtContext)


def _unwrap_warp_specialize_values(value):
    """Unwrap static values without losing distributed runtime handles.

    ``tl._unwrap_if_constexpr`` reconstructs every nested ``tl.tuple``.  A
    ``DistributedRtContext`` is deliberately a host-side static handle, so
    unwrapping it to the raw object makes tuple construction ask for a Triton
    ``.type`` that the handle does not have.  Keep that one value wrapped and
    let the TLE distributed builtins unwrap it at their boundary.
    """
    if isinstance(value, tl.constexpr):
        if _is_distributed_rt_context(value.value):
            return value
        return _unwrap_warp_specialize_values(value.value)
    if _is_distributed_rt_context(value):
        return tl.constexpr(value)
    if isinstance(value, tl.tuple):
        return tl.tuple(
            [_unwrap_warp_specialize_values(item) for item in value.values],
            value.type,
        )
    if isinstance(value, list):
        return [_unwrap_warp_specialize_values(item) for item in value]
    if isinstance(value, builtins.tuple):
        return builtins.tuple(_unwrap_warp_specialize_values(item) for item in value)
    return value


def _as_call_args(args):
    args = _unwrap_warp_specialize_values(args)
    if isinstance(args, tl.tuple):
        args = tuple(args.values)
    elif isinstance(args, tuple):
        args = args
    else:
        raise ValueError(f"warp_specialize function arguments must be a tuple, got {type(args).__name__}")

    def normalize(arg):
        if isinstance(arg, (tl.dtype, float, int, bool, str, tuple)) or isinstance(getattr(arg, "type", None),
                                                                                   tl.constexpr_type):
            return tl.constexpr(arg)
        # Distributed runtime contexts are host-side constexpr handles.  They
        # must not be captured as warp-specialize IR operands (they have no
        # ``type``/SSA value); wrapping them preserves the context for the
        # callee's TLE builtins while keeping the capture list empty.
        if _is_distributed_rt_context(arg):
            return tl.constexpr(arg)
        return arg

    return tuple(normalize(arg) for arg in args)


def _as_warp_specialize_entry(entry, index: int):
    entry = _unwrap_warp_specialize_values(entry)
    if isinstance(entry, tl.tuple):
        entry = tuple(entry.values)
    if not isinstance(entry, tuple):
        raise ValueError(f"warp_specialize entry {index} must be a tuple, got {type(entry).__name__}")
    if len(entry) != 2:
        raise ValueError(f"warp_specialize entry {index} must be (fn, args); pass cid as a normal constexpr arg")
    if not isinstance(_unwrap_warp_specialize_values(entry[1]), (tuple, tl.tuple)):
        raise ValueError(f"warp_specialize entry {index} args must be a tuple")
    return entry


def _as_result_values(results):
    if results is None:
        return tuple()
    if isinstance(results, tl.tuple):
        return tuple(results.values)
    if isinstance(results, tuple):
        return results
    return (results, )


def _warp_specialize_capture_key(handle):
    try:
        hash(handle)
    except TypeError:
        return id(handle)
    return handle


def _deduplicate_warp_specialize_captures(worker_items):
    capture_handles = []
    capture_indices = {}
    deduplicated_items = []
    for worker_fn, worker_args, flattened in worker_items:
        remapped = []
        for handle in flattened:
            key = _warp_specialize_capture_key(handle)
            index = capture_indices.get(key)
            if index is None:
                index = len(capture_handles)
                capture_indices[key] = index
                capture_handles.append(handle)
            remapped.append(index)
        deduplicated_items.append((worker_fn, worker_args, flattened, remapped))
    return capture_handles, deduplicated_items


@tl.builtin
def warp_specialize(
    functions_and_args,
    worker_num_warps,
    worker_num_regs,
    _semantic: TLESemantic | None = None,
    _generator=None,
):
    """
    Create an explicit GPU warp-specialized region.

    ``functions_and_args[0]`` is emitted into the default partition. Later
    entries are emitted into worker partitions, with their warp counts and
    requested register counts provided by ``worker_num_warps`` and
    ``worker_num_regs``.
    """
    if _generator is None:
        raise ValueError("warp_specialize requires a Triton code generator")
    functions_and_args = _unwrap_warp_specialize_values(functions_and_args)
    mthreads_enabled = mthreads_common.enabled()
    if mthreads_enabled:
        worker_num_warps, worker_num_regs = mthreads_warp_specialize.normalize_config(worker_num_warps, worker_num_regs)
    else:
        worker_num_warps = [tl._unwrap_if_constexpr(w) for w in tl._unwrap_if_constexpr(worker_num_warps)]
        worker_num_regs = [tl._unwrap_if_constexpr(r) for r in tl._unwrap_if_constexpr(worker_num_regs)]
    if len(functions_and_args) < 1:
        raise ValueError("warp_specialize requires at least a default partition function")
    num_partitions = len(functions_and_args) - 1
    if num_partitions != len(worker_num_warps):
        raise ValueError(
            f"warp_specialize got {num_partitions} worker functions but {len(worker_num_warps)} warp counts")
    if num_partitions != len(worker_num_regs):
        raise ValueError(
            f"warp_specialize got {num_partitions} worker functions but {len(worker_num_regs)} register counts")

    builder = _semantic.builder
    insert_pt = builder.get_insertion_point()
    if mthreads_enabled:
        call_jit_function = mthreads_warp_specialize.partition_function_caller(_generator)
    elif _is_wgmma_user_promise_marked(_generator):
        call_jit_function = _generator.inline_JitFunction
    else:
        call_jit_function = _generator.call_JitFunction

    default_fn, default_args = _as_warp_specialize_entry(functions_and_args[0], 0)
    default_args = _as_call_args(default_args)
    default_block = builder.create_block()
    builder.set_insertion_point_to_start(default_block)
    default_results = call_jit_function(default_fn, default_args, kwargs={})
    default_result_values = _as_result_values(default_results)
    default_result_handles = flatten_values_to_ir(default_result_values)
    builder.set_insertion_point_to_end(default_block)
    result_types = [result.get_type() for result in default_result_handles]

    worker_items = []
    for idx, entry in enumerate(functions_and_args[1:], start=1):
        worker_fn, worker_args = _as_warp_specialize_entry(entry, idx)
        worker_args = _as_call_args(worker_args)
        flattened = flatten_values_to_ir(worker_args)
        worker_items.append((worker_fn, worker_args, flattened))
    worker_arg_handles, worker_items = _deduplicate_warp_specialize_captures(worker_items)

    builder.restore_insertion_point(insert_pt)
    if mthreads_enabled:
        ws_op = mthreads_warp_specialize.create_op(builder, result_types, worker_num_warps)
    else:
        ws_op = builder.create_warp_specialize(result_types, worker_arg_handles, worker_num_warps)
    real_default_block = builder.create_block_with_parent(ws_op.get_default_region(), [])
    default_block.merge_block_before(real_default_block)
    default_block = real_default_block
    builder.set_insertion_point_to_end(default_block)
    builder.create_warp_yield(default_result_handles)
    ws_op.set_requested_registers(worker_num_regs)

    builder.create_block_with_parent(ws_op.get_partition_op_holder(), [])
    if mthreads_enabled:
        partitions_op = mthreads_warp_specialize.create_partitions(builder, worker_arg_handles, num_partitions)
    else:
        partitions_op = builder.create_warp_specialize_partitions(num_partitions)
    partition_arg_types = [arg.get_type() for arg in worker_arg_handles]
    for idx, (worker_fn, worker_args, flattened, remapped) in enumerate(worker_items):
        block = builder.create_block_with_parent(partitions_op.get_region(idx), partition_arg_types)
        block_args = [block.get_argument(remapped[j]) for j in builtins.range(len(flattened))]
        block_values = tuple(unflatten_ir_values(block_args, [arg.type for arg in worker_args]))
        caller_context = WarpSpecializeCallerContext(worker_num_warps[idx])
        call_jit_function(worker_fn, block_values, kwargs={}, caller_context=caller_context)
        builder.set_insertion_point_to_end(block)
        builder.create_warp_return()

    builder.set_insertion_point_after(ws_op.get_operation())
    if not default_result_values:
        return None
    result_handles = [ws_op.get_result(i) for i in builtins.range(len(result_types))]
    result_values = tuple(unflatten_ir_values(result_handles, [value.type for value in default_result_values]))
    if len(result_values) == 1:
        return result_values[0]
    return result_values


@tl.builtin
def memory_space(input, space, _builder=None, _semantic: TLESemantic | None = None):
    '''
    Assign a memory space to the tensor :code:`input`.

    :param input: the input tensor
    :type input: Tensor
    :param space: the memory space to assign. Can be one of "shared_memory", "tensor_memory", "register" or any other target-specific memory space.
    :type space: str
    '''
    space = tl._unwrap_if_constexpr(space)
    input.handle.set_attr("tt.memory_space", _semantic.builder.get_string_attr(space))
    return input


@tl.builtin
def alloc(
    shape: tuple,
    dtype: tl.dtype,
    layout: Optional[tle.shared_layout] = None,
    scope: tle.scope = tle.smem,
    init_value: Optional[tl.tensor] = None,
    alias: Optional[tle.buffered_tensor] = None,
    alias_offset_bytes: int = 0,
    nv_mma_shared_layout=True,
    alignment_bytes: Optional[int] = None,
    _semantic: TLESemantic | None = None,
) -> tle.buffered_tensor:
    """
    Allocate local memory buffer

    Args:
        shape: Complete logical buffer shape. A 2D shape describes one matrix;
            a 3D shape includes an explicit leading pipeline stage dimension.
            NVIDIA SMEM supports one non-power-of-two matrix dimension (a
            multiple of 16) through the logical-domain storage planner.
        dtype: Data type
        layout: Memory layout encoding (optional). An explicit shared encoding
            describes a physical MemDesc and preserves its leading extent;
            layout=None selects automatic logical-matrix storage planning for
            rank-2 matrices and rank-3 staged matrices. Higher-rank buffers
            preserve a physical leading extent and require power-of-two
            trailing dimensions under either automatic or explicit layouts.
        scope: Storage type (default to shared memory)
        init_value: Optional initial register tensor with the padded matrix shape.
            For a 3D allocation, a matrix initializes every slot with the same
            values. A tensor with a leading stage dimension initializes slots
            independently; it must contain at least as many stages as shape[0].
            Extra stages are ignored. Register tensors retain Triton's
            power-of-two shape requirements. Their logical payload domain
            must agree with the declared buffer.
        alias: Optional source shared-memory buffer to alias instead of allocating
        alias_offset_bytes: Static byte offset from alias source view base
        nv_mma_shared_layout: Select an MMA-consumer-defined shared layout when
            ``layout`` is None. On mthreads this is materialized by the SQMMA
            lowering rather than as an NVIDIA encoding.
            On iluvatar, ``True`` emits ``#ttg.swizzled_shared`` with ``useTcu``
            when the tile is a TCU-eligible 2D operand; otherwise it uses the
            generic swizzled encoding. An explicit ``nv_mma_shared_layout``
            object is still rejected.
        alignment_bytes: Additional power-of-two alignment for a new Shared
            allocation (for example, a byte arena containing aligned aliases).
            Does not weaken the layout alignment. Not valid for alias views.
        _semantic: Semantic analyzer (internal use)

    Returns:
        Allocated buffer tensor exposing the padded carrier shape. Logical
        matrix extents are recorded on the allocation for storage planning;
        an explicit leading stage count is never padded.

    Raises:
        ValueError: When parameters are invalid
        RuntimeError: When allocation fails
    """
    # Parameter validation
    if not isinstance(shape, (tuple, list)):
        # Try to handle Triton tuple-like objects
        if hasattr(shape, '__iter__'):
            shape = tuple(shape)
        else:
            raise ValueError(f"Shape parameter must be tuple or list, but got {type(shape)}")

    dtype = tl._unwrap_if_constexpr(dtype)
    if not isinstance(dtype, tl.dtype):
        raise ValueError(f"Data type must be tl.dtype, but got {type(dtype)}")

    if not isinstance(scope, tle.scope):
        raise ValueError(f"Storage type must be tle.scope, but got {type(scope)}")

    alias = tl._unwrap_if_constexpr(alias)
    alias_offset_bytes = tl._unwrap_if_constexpr(alias_offset_bytes)
    alignment_bytes = tl._unwrap_if_constexpr(alignment_bytes)
    if alignment_bytes is not None:
        if (isinstance(alignment_bytes, bool) or not isinstance(alignment_bytes, int)
                or alignment_bytes <= 0 or alignment_bytes & (alignment_bytes - 1)
                or alignment_bytes > (1 << 30)):
            raise ValueError("alignment_bytes must be a positive power of two fitting signed i32")
        if alias is not None or scope is not tle.smem:
            raise ValueError("alignment_bytes is valid only for a new Shared allocation, not an alias")
    if alias is not None:
        if init_value is not None:
            raise ValueError("alloc alias mode cannot be combined with init_value")
        if not isinstance(alias, tle.buffered_tensor):
            raise ValueError(f"alias must be a tle.buffered_tensor, but got {type(alias)}")
        if scope is not tle.smem or alias.type.storage is not tle.smem:
            raise ValueError("alloc alias mode currently supports only smem buffers")
        if isinstance(alias_offset_bytes, bool) or not isinstance(alias_offset_bytes, int):
            raise ValueError("alias_offset_bytes must be a compile-time integer")
        if alias_offset_bytes < 0:
            raise ValueError("alias_offset_bytes must be non-negative")

    layout = tl._unwrap_if_constexpr(layout)
    if layout is not None and not isinstance(layout, tle.shared_layout):
        # Handle constexpr None
        if hasattr(layout, 'value') and layout.value is None:
            layout = None
        else:
            raise ValueError(f"Layout must be tle.shared_layout or None, but got {type(layout)}")

    # Semantic analysis
    try:
        from .semantic import TLESemantic
        if isinstance(_semantic, TLESemantic):
            shape, dtype = _semantic.analyze_alloc_operation(shape, dtype, layout, scope)
    except ImportError:
        # If semantic analysis module is not available, continue with warning
        import warnings
        warnings.warn("TLE semantic analysis module not available, skipping validation", UserWarning)

    # Map scope to storage (backward compatibility)
    storage = scope
    if tle_semantic.COMMON_IR_ENABLED:
        if storage is not tle.smem:
            raise ValueError("GPU CommonIR currently supports only shared-memory buffers")
        if alias is not None:
            raise ValueError("GPU CommonIR alloc does not yet support alias buffers")
    mthreads_auto_sqmma_shared_layout = (mthreads_common.enabled() and storage == tle.smem
                                         and mthreads_wgmma.use_auto_shared_layout(layout, nv_mma_shared_layout))

    try:
        unwrapped_shape = [tl._unwrap_if_constexpr(dim) for dim in shape]
        if not unwrapped_shape or any(
                isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 for dim in unwrapped_shape):
            raise ValueError("tle.gpu.alloc shape must contain positive compile-time integers")
        # Only a rank-3 allocation has a stage dimension for a 2D matrix.
        # Existing power-of-two allocations, including [STAGES, BLOCK], keep
        # their original slot semantics.
        payload_offset = 1 if len(unwrapped_shape) == 3 else 0
        payload_shape = unwrapped_shape[payload_offset:]
        if payload_offset and unwrapped_shape[0] > (1 << 31) - 1:
            raise ValueError("tle.gpu.alloc stage count must fit a positive i32 index")
        use_mthreads_buffer = (mthreads_common.enabled() and mthreads_buffer.needs_non_power_of_two_leading_dim(
            _semantic.builder, unwrapped_shape))
        if use_mthreads_buffer:
            mthreads_buffer.validate_shape(unwrapped_shape)
        # Linear arenas and higher-rank staging buffers are physical MemDescs,
        # not logical matrices. Automatic and explicit shared encodings must
        # preserve the same leading allocation extent for these buffers.
        physical_layout = isinstance(layout, tle.shared_layout) or (layout is None and len(unwrapped_shape) > 3)
        physical_buffer = (len(unwrapped_shape) == 1 and not nv_mma_shared_layout) or (
            physical_layout and (all(dim & (dim - 1) == 0 for dim in unwrapped_shape[1:]) or unwrapped_shape[1:] in ([1, 592, 16], [1, 176, 16], [2, 176, 16], [4, 176, 16], [8, 176, 16])))
        non_power_payload_axes = ([] if use_mthreads_buffer or physical_buffer else
                                  [axis for axis, dim in enumerate(payload_shape, payload_offset) if dim & (dim - 1)])
        if len(non_power_payload_axes) > 1:
            raise ValueError("tle.gpu.alloc permits at most one non-power-of-two matrix dimension")
        logical_candidate = bool(non_power_payload_axes)
        logical_non_power_axis = non_power_payload_axes[0] if logical_candidate else None
        if logical_candidate and unwrapped_shape[logical_non_power_axis] % 16 != 0:
            raise ValueError("tle.gpu.alloc non-power-of-two payload dimension must be a multiple of 16")
        if logical_candidate:
            from triton._flagtree_backend import FLAGTREE_BACKEND
            if FLAGTREE_BACKEND:
                raise ValueError(
                    f"logical non-power-of-two alloc requires the NVIDIA backend, but got {FLAGTREE_BACKEND!r}")
            if not hasattr(_semantic.builder, "mark_logical_alloc_candidate"):
                raise ValueError("non-power-of-two alloc requires a build with __TLE_TILED_SMEM__ enabled")
            if storage != tle.smem:
                raise ValueError("logical non-power-of-two alloc is supported only in NVIDIA SMEM")
            if alias is not None:
                raise ValueError("logical non-power-of-two alloc cannot alias another allocation")
        if logical_candidate:
            if len(payload_shape) != 2:
                raise ValueError("logical non-power-of-two alloc currently requires a rank-2 payload")
            if layout is not None:
                raise ValueError("logical non-power-of-two alloc requires layout=None")
            if not nv_mma_shared_layout:
                raise ValueError("logical non-power-of-two alloc requires nv_mma_shared_layout=True")
            logical_dtypes = (
                tl.float16,
                tl.bfloat16,
                tl.float32,
                tl.float8e4nv,
                tl.float8e5,
                tl.int8,
            )
            if dtype not in logical_dtypes:
                raise ValueError("logical non-power-of-two alloc requires a Hopper "
                                 "WGMMA-compatible dtype: tl.float16, tl.bfloat16, "
                                 "tl.float32 (TF32), tl.float8e4nv, tl.float8e5, or tl.int8")
        storage_shape = list(unwrapped_shape)
        if logical_candidate:
            logical_extent = storage_shape[logical_non_power_axis]
            storage_shape[logical_non_power_axis] = 1 << (logical_extent - 1).bit_length()
        elem_type = dtype.to_ir(_semantic.builder)

        if layout is None:
            if storage == tle.smem:
                if iluvatar_copy.enabled():
                    layout, layout_handle = iluvatar_layout.select_default_smem_layout(
                        _semantic.builder, unwrapped_shape, dtype, nv_mma_shared_layout)
                elif mthreads_auto_sqmma_shared_layout or not nv_mma_shared_layout:
                    layout = tle.swizzled_shared_layout.make_default(rank=len(unwrapped_shape))
                    layout_handle = _semantic.builder.make_swizzled_shared_encoding_attr(
                        layout.vectorSize,
                        layout.perPhase,
                        layout.maxPhase,
                        layout.order,
                        layout.numCTAsPerCGA,
                        layout.numCTASplit,
                        layout.numCTAOrder,
                    )
                else:
                    layout = tle.nv_mma_shared_layout.make_default(storage_shape, dtype)
                    if storage_shape[-3:] in ([1,592,16],[1,176,16],[2,176,16],[4,176,16],[8,176,16]):
                        layout.swizzled = False
                    layout_handle = _semantic.builder.make_nv_mma_shared_encoding_attr(
                        [int(x) for x in layout.shape],
                        layout.order,
                        layout.elemType.to_ir(_semantic.builder),
                        layout.numCTAsPerCGA,
                        layout.numCTASplit,
                        layout.numCTAOrder,
                        layout.fp4Padded,
                        layout.swizzled,
                    )
            else:
                layout = tle.tensor_memory_layout.make_default(shape)
                layout_handle = _semantic.builder.make_tensor_memory_encoding_attr(
                    layout.blockM,
                    layout.blockN,
                    layout.colStride,
                    layout.CTASplitM,
                    layout.CTASplitN,
                    layout.twoCTAs,
                )
        else:
            # Use provided layout
            layout_handle = layout.to_ir(_semantic.builder)

        if tle_semantic.COMMON_IR_ENABLED:
            return tle_semantic.alloc(
                unwrapped_shape,
                dtype,
                storage,
                layout,
                layout_handle,
                init_value,
                _semantic,
            )

        if storage == tle.smem:
            if alias is not None:
                alias_ty = _semantic.builder.get_memdesc_type(storage_shape, elem_type, layout_handle, "smem")
                tensor_handle = _semantic.builder.create_memdesc_alias(alias_ty, alias.handle, alias_offset_bytes)
            else:
                if init_value is None:
                    tensor_handle = _semantic.builder.create_local_alloc(storage_shape, elem_type, layout_handle)
                elif not isinstance(init_value, tl.tensor):
                    raise ValueError("init_value must be a register tensor")
                elif len(unwrapped_shape) != 3 or list(init_value.type.shape) == storage_shape:
                    mutable_ty = _semantic.builder.get_memdesc_type(storage_shape, elem_type, layout_handle, "smem")
                    tensor_handle = _semantic.builder.create_local_alloc(mutable_ty, init_value.handle)
                else:
                    initializer_shape = list(init_value.type.shape)
                    broadcast = initializer_shape == storage_shape[1:]
                    per_stage = (len(initializer_shape) == 3 and initializer_shape[1:] == storage_shape[1:]
                                 and initializer_shape[0] >= unwrapped_shape[0])
                    if init_value.dtype != dtype or not (broadcast or per_stage):
                        raise ValueError("init_value must match the dtype and padded matrix shape, "
                                         "with an optional leading dimension containing at least shape[0] stages")
                    tensor_handle = _semantic.builder.create_local_alloc(storage_shape, elem_type, layout_handle)
                    buffer = tle.buffered_tensor(tensor_handle, dtype, storage_shape, storage, layout, _semantic)
                    for stage in builtins.range(unwrapped_shape[0]):
                        value = init_value
                        if per_stage:
                            stage_shape = [1, *storage_shape[1:]]
                            handle = _semantic.builder.create_extract_tile(value.handle,
                                                                           _semantic.to_tensor(stage).handle,
                                                                           stage_shape)
                            value = tl.tensor(handle, tl.block_type(dtype, stage_shape))
                            value = _semantic.reshape(value, storage_shape[1:], False)
                        slot = buffer.slot(stage, _semantic=_semantic)
                        _semantic.builder.create_local_store(slot.handle, value.handle)
            if alignment_bytes is not None:
                # NVMMA's largest swizzle period is 1024 B; ordinary Swizzled
                # layouts require 16 B. An explicit arena requirement is a
                # lower bound, never an override that weakens either layout.
                layout_alignment = 1024 if isinstance(layout, tle.nv_mma_shared_layout) else 16
                tensor_handle.set_attr("alignment", _semantic.builder.get_int32_attr(
                    max(alignment_bytes, layout_alignment)))
            if mthreads_auto_sqmma_shared_layout and alias is None:
                mthreads_wgmma.mark_auto_shared_layout(_semantic.builder, tensor_handle)
            if logical_candidate:
                _semantic.builder.mark_logical_alloc_candidate(tensor_handle, unwrapped_shape, logical_non_power_axis)
        else:
            raise ValueError(f"Storage type {storage} not yet supported")

        if use_mthreads_buffer:
            return mthreads_buffer.create_buffered_tensor(
                tensor_handle,
                dtype,
                unwrapped_shape,
                storage,
                layout,
                _semantic,
            )
        return tle.buffered_tensor(tensor_handle, dtype, storage_shape, storage, layout, _semantic)

    except Exception as e:
        raise RuntimeError(f"Memory allocation failed: {str(e)}") from e


def _unwrap_barrier_constexpr(value):
    value = tl._unwrap_if_constexpr(value)
    if isinstance(value, tl.constexpr):
        return value.value
    return value


def _require_barrier_int(value, name: str) -> int:
    value = _unwrap_barrier_constexpr(value)
    if not isinstance(value, int):
        raise ValueError(f"{name} must be a compile-time integer")
    return value


def _normalize_barrier_init(init) -> str:
    init = _unwrap_barrier_constexpr(init)
    if isinstance(init, str):
        normalized = init.lower()
        if normalized in (tle.PENDING, "pending"):
            return tle.PENDING
        if normalized in (tle.READY, "ready"):
            return tle.READY
    raise ValueError("barrier init must be tle.gpu.PENDING or tle.gpu.READY")


# NVIDIA hardware named barriers are ids 0..15. TLE frontend assigns virtual
# ids from 16 upward so each source barrier is distinguishable until the late
# compiler pass remaps them to conflict-free physical ids.
_FIRST_VIRTUAL_NAMED_BARRIER_ID = 16


def _reserve_named_barrier_ids(_semantic: TLESemantic | None, count: int, _generator=None) -> int:
    # A CodeGenerator is created for every outlined @triton.jit helper, while
    # all generators participating in one compilation share the same Python
    # ModuleOp wrapper. Keep the counter on that wrapper so virtual ids are
    # unique across the complete codegen module, including helper-local
    # allocations. The semantic fallback keeps direct builtin tests working.
    owner = _generator.module if _generator is not None else _semantic
    next_id = getattr(owner, "_tle_next_named_barrier_id", _FIRST_VIRTUAL_NAMED_BARRIER_ID)
    last_id = next_id + count - 1
    setattr(owner, "_tle_next_named_barrier_id", last_id + 1)
    return next_id


def _barrier_handle_key(handle):
    try:
        hash(handle)
        return handle
    except TypeError:
        return id(handle)


def _ensure_named_barrier_ids(slot: tle.barrier, _semantic: TLESemantic | None, _generator=None) -> None:
    if slot.named_base_id > 0:
        return
    key = slot.allocation_key
    if key is None:
        key = _barrier_handle_key(slot.handle)
    named_bases = getattr(_semantic, "_tle_barrier_named_bases", None)
    if named_bases is None:
        named_bases = {}
        setattr(_semantic, "_tle_barrier_named_bases", named_bases)
    base_id = named_bases.get(key)
    if base_id is None:
        base_id = _reserve_named_barrier_ids(_semantic, slot.num_barriers, _generator)
        named_bases[key] = base_id
    slot.named_base_id = base_id
    slot.type.named_base_id = base_id


def _barrier_phase_tensor(phaseIdx, init: str, _semantic: TLESemantic | None) -> tl.tensor:
    init_polarity = 1 if init == tle.READY else 0
    raw_phase = _unwrap_barrier_constexpr(phaseIdx)
    if isinstance(raw_phase, int):
        return _semantic.to_tensor((raw_phase & 1) ^ init_polarity).to(tl.int32, _semantic=_semantic)

    phase = _semantic.to_tensor(phaseIdx)
    if getattr(phase.type, "is_block", lambda: False)():
        raise ValueError("barrier phaseIdx must be a scalar integer")
    if not getattr(phase.type, "is_int", lambda: False)():
        raise ValueError(f"barrier phaseIdx must be integer, got {phase.type}")
    if phase.dtype != tl.int32:
        phase = phase.to(tl.int32, _semantic=_semantic)
    phase = phase.__and__(1, _semantic=_semantic)
    if init_polarity:
        phase = phase.__xor__(1, _semantic=_semantic)
    return phase


def _barrier_slot(value: tle.barrier, _semantic: TLESemantic | None) -> tle.barrier:
    if not isinstance(value, tle.barrier):
        raise ValueError(f"barrier operation expects tle.gpu barrier, got {type(value).__name__}")
    if value.is_slot:
        return value
    return value.__getitem__(0, _semantic=_semantic)


def _record_barrier_backend(slot: tle.barrier, backend: str, _semantic: TLESemantic | None) -> None:
    if slot.allocation_key is not None and slot.static_index is not None:
        key = (slot.allocation_key, slot.static_index)
    elif slot.named_base_id > 0 and slot.static_index is not None:
        key = (slot.named_base_id, slot.static_index)
    else:
        key = _barrier_handle_key(slot.handle)
    uses = getattr(_semantic, "_tle_barrier_backend_uses", None)
    if uses is None:
        uses = {}
        setattr(_semantic, "_tle_barrier_backend_uses", uses)
    previous = uses.get(key)
    if previous is not None and previous != backend:
        raise ValueError("cannot mix named and mbarrier backends for the same barrier slot")
    uses[key] = backend


def _tma_completion_barrier_slot(value, _semantic: TLESemantic | None) -> tle.barrier:
    if not isinstance(value, tle.barrier):
        raise ValueError(f"TMA copy barrier expects tle.gpu barrier, got {type(value).__name__}")
    if not value.is_slot and value.num_barriers != 1:
        raise ValueError("TMA copy barrier arrays must be indexed, e.g. bars[i]")

    slot = _barrier_slot(value, _semantic)
    if slot.expect_bytes is None:
        raise ValueError("TMA copy barrier must be allocated with expect_bytes")
    if not isinstance(slot.expect_bytes, int) or slot.expect_bytes <= 0:
        raise ValueError("TMA copy barrier expect_bytes must be a positive compile-time integer")

    _record_barrier_backend(slot, "mbarrier", _semantic)
    return slot


@tl.builtin
def alloc_barriers(
    num_barriers,
    arrive_count=1,
    init=tle.PENDING,
    expect_bytes=None,
    _semantic: TLESemantic | None = None,
    _generator=None,
) -> tle.barrier:
    """Allocate a TLE GPU barrier array."""
    _mark_wgmma_user_promise(_semantic, _generator)

    num_barriers = _require_barrier_int(num_barriers, "num_barriers")
    arrive_count = _require_barrier_int(arrive_count, "arrive_count")
    init = _normalize_barrier_init(init)
    if num_barriers <= 0:
        raise ValueError("num_barriers must be positive")
    if arrive_count <= 0:
        raise ValueError("arrive_count must be positive")

    expect_bytes = _unwrap_barrier_constexpr(expect_bytes)
    if expect_bytes is not None:
        if not isinstance(expect_bytes, int):
            raise ValueError("expect_bytes must be a compile-time integer or None")
        if expect_bytes <= 0:
            raise ValueError("expect_bytes must be positive when provided")

    layout = tle.swizzled_shared_layout.make_default(rank=2)
    # Only PENDING barriers without transaction bytes can select the named
    # backend. Reserve their identity at allocation time and embed it in
    # barrier_type.mangle(), so distinct barriers passed to the same helper do
    # not share a helper specialization. Forced mbarriers keep the historical
    # type identity and do not consume virtual named-barrier ids.
    can_use_named_backend = expect_bytes is None and init == tle.PENDING
    named_base_id = (_reserve_named_barrier_ids(_semantic, num_barriers, _generator) if can_use_named_backend else 0)
    barrier_ty = tle.barrier_type(num_barriers, arrive_count, init, expect_bytes, layout, _semantic,
                                  shape=[num_barriers, 1], named_base_id=named_base_id)
    handle = _semantic.builder.create_barrier_alloc(
        barrier_ty.to_ir(_semantic.builder),
        num_barriers,
        arrive_count,
        1 if init == tle.READY else 0,
        -1 if expect_bytes is None else expect_bytes,
    )
    allocation_key = _barrier_handle_key(handle)
    barrier_ty.allocation_key = allocation_key
    return tle.barrier(handle, num_barriers, arrive_count, init, expect_bytes, layout, _semantic,
                       shape=[num_barriers, 1], named_base_id=named_base_id, allocation_key=allocation_key)


@tl.builtin
def alloc_barrier(
    arrive_count=1,
    init=tle.PENDING,
    expect_bytes=None,
    _semantic: TLESemantic | None = None,
    _generator=None,
) -> tle.barrier:
    """Allocate a single TLE GPU barrier."""
    return alloc_barriers(
        1,
        arrive_count,
        init,
        expect_bytes,
        _semantic=_semantic,
        _generator=_generator,
    )


@tl.builtin
def barrier_wait(barr, phaseIdx=None, _semantic: TLESemantic | None = None, _generator=None) -> None:
    """Wait on a TLE GPU barrier slot."""
    slot = _barrier_slot(barr, _semantic)
    if phaseIdx is None:
        if slot.expect_bytes is not None:
            raise ValueError("barrier_wait on a barrier with expect_bytes requires phaseIdx")
        if slot.init == tle.READY:
            raise ValueError("barrier_wait without phaseIdx selects named barrier, which does not support READY")
        if slot.static_index is None:
            raise ValueError("named barrier backend requires a static barrier slot index")
        _ensure_named_barrier_ids(slot, _semantic, _generator)
        _record_barrier_backend(slot, "named", _semantic)
        _semantic.builder.create_barrier_wait_named(slot.handle, slot.named_base_id + slot.static_index,
                                                    slot.arrive_count)
        return

    phase = _barrier_phase_tensor(phaseIdx, slot.init, _semantic)
    _record_barrier_backend(slot, "mbarrier", _semantic)
    _semantic.builder.create_barrier_wait_mbarrier(slot.handle, phase.handle)


@tl.builtin
def barrier_arrive(barr, arrive_count=1, phaseIdx=None, participant_count=None, _semantic: TLESemantic | None = None, _generator=None) -> None:
    """Arrive on a barrier; opt-in participants each release one credit."""
    slot = _barrier_slot(barr, _semantic)
    arrive_count = _require_barrier_int(arrive_count, "arrive_count")
    if arrive_count <= 0:
        raise ValueError("arrive_count must be positive")

    participant_count = _unwrap_barrier_constexpr(participant_count)
    if participant_count is not None:
        if (isinstance(participant_count, bool) or not isinstance(participant_count, int)
                or participant_count <= 0 or participant_count > 2147483647):
            raise ValueError("participant_count must be a positive compile-time int32")
        if arrive_count != 1:
            raise ValueError("participant arrival requires arrive_count = 1")
        if phaseIdx is None:
            raise ValueError("participant arrival requires an explicit mbarrier phaseIdx")
        if slot.expect_bytes is not None:
            raise ValueError("participant arrival does not support TX expect_bytes")
        if slot.arrive_count != participant_count or slot.allocation_key is None:
            raise ValueError("participant_count must match a known barrier allocation pending count")
        from triton._flagtree_backend import FLAGTREE_BACKEND
        if (mthreads_common.enabled() or iluvatar_copy.enabled()
                or tle_semantic.COMMON_IR_ENABLED or FLAGTREE_BACKEND):
            raise ValueError("participant arrival is supported only on the NVIDIA mbarrier route")

    if phaseIdx is None:
        if slot.expect_bytes is not None:
            raise ValueError("barrier_arrive on a barrier with expect_bytes requires phaseIdx")
        if slot.init == tle.READY:
            raise ValueError("barrier_arrive without phaseIdx selects named barrier, which does not support READY")
        if arrive_count != 1:
            raise ValueError("named barrier backend requires barrier_arrive arrive_count = 1")
        if slot.static_index is None:
            raise ValueError("named barrier backend requires a static barrier slot index")
        _ensure_named_barrier_ids(slot, _semantic, _generator)
        _record_barrier_backend(slot, "named", _semantic)
        _semantic.builder.create_barrier_arrive_named(slot.handle, slot.named_base_id + slot.static_index,
                                                      slot.arrive_count)
        return

    phase = _barrier_phase_tensor(phaseIdx, slot.init, _semantic)
    _record_barrier_backend(slot, "mbarrier", _semantic)
    if participant_count is None:
        _semantic.builder.create_barrier_arrive_mbarrier(slot.handle, arrive_count, phase.handle)
    else:
        _semantic.builder.create_barrier_arrive_mbarrier(slot.handle, arrive_count, phase.handle, participant_count)


def _require_wgmma_int(value, name: str) -> int:
    value = tl._unwrap_if_constexpr(value)
    if isinstance(value, tl.constexpr):
        value = value.value
    if not isinstance(value, int):
        raise ValueError(f"{name} must be a compile-time integer")
    return value


def _require_wgmma_smem_operand(value, name: str) -> tle.buffered_tensor:
    if not isinstance(value, tle.buffered_tensor):
        raise ValueError(f"{name} must be a tle.gpu buffered_tensor in shared memory")
    if value.type.storage is not tle.smem:
        raise ValueError(f"{name} must live in shared memory")
    if not isinstance(value.type.layout, tle.nv_mma_shared_layout):
        raise ValueError(f"{name} must use nv_mma_shared_layout; allocate it with the default tle.gpu.alloc layout")
    if len(value.type.shape) != 2:
        raise ValueError(f"{name} must be a rank-2 shared tile")
    return value


def _require_wgmma_bool(value, name: str) -> bool:
    value = tl._unwrap_if_constexpr(value)
    if isinstance(value, tl.constexpr):
        value = value.value
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a compile-time bool")
    return value


def _require_rank2_wgmma_operand(value, name: str):
    if len(value.type.shape) != 2:
        raise ValueError(f"{name} transpose currently supports only rank-2 operands")


def _require_transpose_order(order, rank: int, name: str):
    if len(order) != rank or sorted(order) != list(builtins.range(rank)):
        raise ValueError(f"{name} transpose order must be a permutation of rank {rank}")


def _transpose_wgmma_smem_operand(value: tle.buffered_tensor, name: str,
                                  _semantic: TLESemantic | None) -> tle.buffered_tensor:
    _require_rank2_wgmma_operand(value, name)
    order = [1, 0]
    _require_transpose_order(order, len(value.type.shape), name)
    shape = [value.type.shape[i] for i in order]

    alloc_shape = value.type.alloc_shape
    leading_rank = len(alloc_shape) - len(value.type.shape)
    alloc_tail = alloc_shape[leading_rank:]
    transposed_alloc_shape = alloc_shape[:leading_rank] + [alloc_tail[i] for i in order]

    layout = value.type.layout.make_permute(order)
    handle = _semantic.builder.create_memdesc_trans(tle_semantic.get_memdesc(value, _semantic), order)
    return tle.buffered_tensor(
        handle,
        value.dtype,
        shape,
        value.type.storage,
        layout,
        _semantic,
        alloc_shape=transposed_alloc_shape,
    )


_WGMMA_ALLOWED_OPERAND_TYPE_PAIRS = (
    (tle.buffered_tensor, tle.buffered_tensor),
    (tl.tensor, tle.buffered_tensor),
)


def _canonicalize_wgmma_operands(a, b, trans_a: bool, trans_b: bool, _semantic: TLESemantic | None):
    a = tl._unwrap_if_constexpr(a)
    b = tl._unwrap_if_constexpr(b)

    if not any(isinstance(a, a_ty) and isinstance(b, b_ty) for a_ty, b_ty in _WGMMA_ALLOWED_OPERAND_TYPE_PAIRS):
        if isinstance(b, tl.tensor):
            raise ValueError(
                "wgmma b currently supports only shared-memory buffered_tensor operands; tensor B is unsupported")
        raise ValueError("wgmma operands must be one of: "
                         "(shared-memory buffered_tensor, shared-memory buffered_tensor) or "
                         "(tl.tensor, shared-memory buffered_tensor)")

    if isinstance(a, tle.buffered_tensor):
        a = _require_wgmma_smem_operand(a, "wgmma a")
        if trans_a:
            a = _transpose_wgmma_smem_operand(a, "wgmma a", _semantic)
    elif trans_a:
        _require_rank2_wgmma_operand(a, "wgmma a")
        a = tl.trans(a, _semantic=_semantic)

    b = _require_wgmma_smem_operand(b, "wgmma b")
    if trans_b:
        b = _transpose_wgmma_smem_operand(b, "wgmma b", _semantic)
    return a, b


def _wgmma_ret_scalar_ty(lhs_dtype, out_dtype):
    if lhs_dtype.is_int():
        if lhs_dtype != tl.int8:
            raise ValueError("wgmma integer operands currently support only tl.int8")
        return tl.int32
    if out_dtype.is_bf16():
        raise ValueError("wgmma out_dtype=bfloat16 is unsupported; use float32/float16 and cast afterward")
    if lhs_dtype.is_fp32() or lhs_dtype.is_bf16():
        return tl.float32
    return out_dtype


def _wgmma_zero_value(builder, scalar_ty):
    if scalar_ty.is_int():
        return builder.get_int32(0)
    if scalar_ty.is_fp64():
        return builder.get_fp64(0)
    if scalar_ty.is_fp16():
        return builder.get_fp16(0)
    return builder.get_fp32(0)


@tl.builtin
def wgmma(
    a,
    b,
    acc=None,
    input_precision=None,
    max_num_imprecise_acc=None,
    out_dtype=tl.float32,
    trans_a: tl.constexpr = False,
    trans_b: tl.constexpr = False,
    _semantic: TLESemantic | None = None,
) -> tl.tensor:
    """
    Issue an asynchronous Hopper WGMMA.

    A may be a shared-memory TLE buffer or a register tensor. B must currently
    be a shared-memory TLE buffer. ``trans_a`` and ``trans_b`` are rank-2
    descriptor/tensor transpose requests; shared-memory transposes are emitted
    as descriptor-only views.

    The returned accumulator is an async WGMMA dependency value. Use
    ``tle.gpu.wgmma_wait(pendings, acc)`` before consuming it with ordinary
    tensor operations or storing it.

    Logical N/K extents are not user-facing WGMMA parameters. The early
    logical-domain planner derives them from fragment dataflow and attaches
    the internal active extent attributes required by lowering.
    """
    trans_a = _require_wgmma_bool(trans_a, "trans_a")
    trans_b = _require_wgmma_bool(trans_b, "trans_b")
    mthreads_enabled = mthreads_common.enabled()

    if mthreads_enabled:
        a, b = mthreads_wgmma.prepare_operands(a, b, acc, trans_a, trans_b, _semantic)
    else:
        a, b = _canonicalize_wgmma_operands(a, b, trans_a, trans_b, _semantic)

    m, k = [int(tl._unwrap_if_constexpr(dim)) for dim in a.type.shape]
    k_b, n = [int(tl._unwrap_if_constexpr(dim)) for dim in b.type.shape]
    if k != k_b:
        raise ValueError(f"wgmma shape mismatch: a is {a.type.shape}, b is {b.type.shape}")
    if mthreads_enabled:
        mthreads_wgmma.validate_dimensions(m, n)
    else:
        if m < 64 or m % 64 != 0:
            raise ValueError("wgmma result M dimension must be divisible by 64")
        if n < 8 or n % 8 != 0:
            raise ValueError("wgmma result N dimension must be divisible by 8")
    # The instruction's K quantum depends on dtype, not on whether operand B
    # came from a logical allocation. In particular TF32 permits a K=8 carrier.
    min_k = 16 if mthreads_enabled else 256 // a.dtype.primitive_bitwidth
    if k < min_k:
        raise ValueError(f"wgmma K dimension must be at least {min_k}")

    if not (a.dtype.is_fp8() and b.dtype.is_fp8()):
        if a.dtype != b.dtype:
            raise ValueError(f"wgmma operands must have the same dtype, got {a.dtype} and {b.dtype}")
        if a.dtype not in (tl.int8, tl.float16, tl.bfloat16, tl.float32):
            raise ValueError(f"unsupported wgmma operand dtype {a.dtype}")

    out_dtype = tl._unwrap_if_constexpr(out_dtype)
    if not isinstance(out_dtype, tl.dtype):
        raise ValueError(f"wgmma out_dtype must be a Triton dtype, got {type(out_dtype).__name__}")

    if input_precision is None:
        input_precision = _semantic.builder.options.default_dot_input_precision
    input_precision = _semantic._str_to_dot_input_precision(tl._unwrap_if_constexpr(input_precision))

    max_num_imprecise_acc = tl._unwrap_if_constexpr(max_num_imprecise_acc)
    if isinstance(max_num_imprecise_acc, tl.constexpr):
        max_num_imprecise_acc = max_num_imprecise_acc.value
    if max_num_imprecise_acc is None:
        if a.dtype.is_fp8() and b.dtype.is_fp8():
            max_num_imprecise_acc = _semantic.builder.options.max_num_imprecise_acc_default
        else:
            max_num_imprecise_acc = 0
    else:
        max_num_imprecise_acc = _require_wgmma_int(max_num_imprecise_acc, "max_num_imprecise_acc")
        if max_num_imprecise_acc < 0:
            raise ValueError("max_num_imprecise_acc must be non-negative")

    if mthreads_enabled:
        mthreads_wgmma.validate_options(max_num_imprecise_acc, out_dtype)

    ret_scalar_ty = _wgmma_ret_scalar_ty(a.dtype, out_dtype)
    ret_ty = tl.block_type(ret_scalar_ty, [m, n])
    builder = _semantic.builder

    acc = tl._unwrap_if_constexpr(acc)
    if acc is None:
        zero = _wgmma_zero_value(builder, ret_scalar_ty)
        acc_handle = builder.create_splat(ret_ty.to_ir(builder), zero)
    else:
        if not isinstance(acc, tl.tensor):
            raise ValueError(f"wgmma acc must be a tl.tensor or None, got {type(acc).__name__}")
        if tuple(int(tl._unwrap_if_constexpr(dim)) for dim in acc.type.shape) != (m, n):
            raise ValueError(f"wgmma acc shape must be {(m, n)}, got {acc.type.shape}")
        if acc.dtype != ret_scalar_ty:
            raise ValueError(f"wgmma acc dtype must be {ret_scalar_ty}, got {acc.dtype}")
        acc_handle = acc.handle

    # A transposed shared operand already holds a native descriptor view.
    a_handle = tle_semantic.get_memdesc(a,
                                        _semantic) if isinstance(a, tle.buffered_tensor) and not trans_a else a.handle
    b_handle = b.handle if trans_b else tle_semantic.get_memdesc(b, _semantic)
    result = builder.create_tle_wgmma(
        a_handle,
        b_handle,
        acc_handle,
        input_precision,
        max_num_imprecise_acc,
        True,
    )
    return tensor(result, ret_ty)


@tl.builtin
def wgmma_wait(pendings, acc=None, _semantic: TLESemantic | None = None, _generator=None) -> tl.tensor:
    """Wait until ``pendings`` or fewer async WGMMA groups remain outstanding."""
    _mark_wgmma_user_promise(_semantic, _generator)
    if acc is None and isinstance(pendings, tl.tensor):
        acc = pendings
        pendings = 0
    pendings = _require_wgmma_int(pendings, "pendings")
    if pendings < 0:
        raise ValueError("wgmma_wait pendings must be non-negative")
    if mthreads_common.enabled():
        mthreads_wgmma.validate_wait_pendings(pendings)
    if not isinstance(acc, tl.tensor):
        raise ValueError(f"wgmma_wait acc must be a tl.tensor, got {type(acc).__name__}")
    result = _semantic.builder.create_tle_wgmma_wait(acc.handle, pendings)
    return tensor(result, acc.type)


class CopyDirection(Enum):
    """Copy direction enum for data transfer operations"""
    GM_TO_LOCAL = "GMTOLOCAL"  # Global memory to local memory
    LOCAL_TO_GM = "LOCALTOGM"  # Local memory to global memory


@tl.builtin
def copy(
    src,
    dst,
    shape,
    offsets: Sequence[constexpr | tensor] = None,
    barrier=None,
    mask=None,
    cache_policy=None,
    other=None,
    is_async: bool = False,
    eviction_policy: str = "",
    input_stride=None,
    expect_bytes=None,
    cache_modifier: str = "",
    _semantic: TLESemantic | None = None,
) -> None:
    """
    High-performance data copy operation supporting TMA (Tensor Memory Accelerator) transfers.

    This function provides efficient data movement between different memory spaces, with support for:
    - TMA descriptor-based transfers (for NVIDIA Hopper architecture and later)
    - Standard global ↔ local memory transfers
    - Bidirectional data movement with automatic direction detection

    Transfer Direction Modes:
    - GM_TO_LOCAL: Global memory → Local memory (shared memory)
    - LOCAL_TO_GM: Local memory → Global memory

    Direction is automatically determined based on operand types:
    - If src is tl.tensor/tensor_descriptor and dst is tle.buffered_tensor: GM_TO_LOCAL
    - If src is tle.buffered_tensor and dst is tl.tensor/tensor_descriptor: LOCAL_TO_GM

    Args:
        src: Source data - can be:
            - tl.tensor (global memory tensor)
            - tl.tensor_descriptor (TMA descriptor for global memory)
            - tle.buffered_tensor (local memory buffer)
        dst: Destination - can be:
            - tle.buffered_tensor (local memory buffer)
            - tl.tensor (global memory tensor)
            - tl.tensor_descriptor (TMA descriptor for global memory)
        shape: Tuple specifying the dimensions of the data to copy
        offsets: Sequence of offsets for multi-dimensional addressing. Used with TMA operations
            to specify the starting coordinates within the tensor. Required for TMA copy.
        barrier: Optional TLE GPU mbarrier completion barrier for global-to-shared TMA copy.
            The barrier must come from ``tle.gpu.alloc_barrier(s)(expect_bytes=...)``.
        expect_bytes: Optional positive compile-time byte count for this explicit
            NVIDIA descriptor-to-shared TMA copy. It must equal the complete
            typed descriptor and destination tile payload. None uses the
            barrier's allocation-time default without changing legacy routes.
            Each copy contributes its own transaction bytes and one arrival;
            a shared completion barrier must be initialized for all arrivals.
        mask: Optional elementwise mask for standard pointer-tensor copies. For
            global-to-local copies, masked elements are written to local memory
            as ``other`` (zero by default). For local-to-global copies, masked
            elements are not stored. TMA descriptor copies do not accept a
            mask.
        cache_policy: Optional backend-specific compile-time policy object.
            None preserves the backend's default behavior. MThreads accepts
            ``tle.gpu.mthreads.TMECachePolicy(inner, outer)`` for
            descriptor-to-shared copies; both fields default to ``"normal"``
            and accept ``"none"``, ``"once"``, ``"normal"``, or ``"persist"``.
            Other backends and CommonIR currently reject explicit policies.
            Hints apply to this copy only and do not change synchronization.
            Benchmark non-default policies on the target workload. Streaming
            access alone does not justify ``inner="none"``, which can severely
            degrade GEMM performance.
        other: Optional fill value for the local-memory elements a
            global-to-local copy does not read, i.e. the lanes the ``mask``
            excludes. It is passed as the ``other`` operand of the generated
            masked load, so it is cast to the destination element type
            (``float("-inf")``, ``float("nan")`` and integers are all
            accepted) and it reaches the pad operand of the backend's copy.
            ``None`` keeps the historical zero fill. Requires ``mask`` -
            Triton has no fill value without one - and is only valid for
            global-to-local copies; the whole destination is always written,
            so its content is deterministic.
        is_async: Emit a transport-level global-to-shared asynchronous copy.
            The copy is not implicitly committed or waited. Call
            :func:`async_commit_group` after issuing a group and
            :func:`async_wait_group` before consuming its destination.
            Only a tensor of global pointers copied to a shared-memory
            ``buffered_tensor`` is supported. Defaults to ``False`` so the
            existing synchronous behavior is unchanged.
        eviction_policy: L2 eviction policy for global-memory reads. Supported
            values are ``""``, ``"evict_first"``, and ``"evict_last"``.
        _semantic: Internal semantic analyzer for validation and compilation (user-provided)

    Raises:
        ValueError: When parameter types are incompatible or offsets missing for TMA operations
        RuntimeError: When copy operation fails during execution or compilation

    Examples:
        Standard global → local copy:
            local_buf = tle.alloc([256, 256], dtype=tl.float32, scope=tle.smem)
            tle.copy(global_tensor, local_buf, [256, 256])

        TMA copy with offsets:
            tle.copy(tma_desc, local_buf, [64, 64], [x_offset, y_offset])

        TMA copy with explicit completion barrier:
            bar = tle.gpu.alloc_barrier(expect_bytes=64 * 64 * 2)
            tle.copy(tma_desc, local_buf, [64, 64], [x_offset, y_offset], barrier=bar)
            tle.gpu.barrier_wait(bar, phaseIdx=0)

        Masked global -> local copy with zero fill:
            tle.copy(global_ptrs, local_buf, [64, 128], mask=valid)

        Short row with a deterministic -inf tail:
            tle.copy(x_ptr + on, local_buf.slot(stage), [N], mask=on < row_len,
                     other=float("-inf"))

        MUSA TME load with explicit default cache persistence:
            tle.gpu.copy(tma_desc, local_buf, [64, 64], [x_offset, y_offset],
                         barrier=bar, cache_policy=tle.gpu.mthreads.TMECachePolicy(inner="normal", outer="normal"))

        Logical tensor-descriptor -> automatic exact tiled buffer:
            local_buf = tle.alloc([80, 256], dtype=tl.float16, scope=tle.smem)
            tle.copy(desc_80x256, local_buf, [80, 256], [0, 0])
    """
    mthreads_enabled = mthreads_common.enabled()
    iluvatar_enabled = iluvatar_copy.enabled()
    copy_expect_bytes = tl._unwrap_if_constexpr(expect_bytes)
    if copy_expect_bytes is not None:
        if (isinstance(copy_expect_bytes, builtins.bool)
                or not isinstance(copy_expect_bytes, builtins.int)
                or not 0 < copy_expect_bytes <= 2147483647):
            raise ValueError("copy expect_bytes must be a positive compile-time int32 integer")
        from triton._flagtree_backend import FLAGTREE_BACKEND
        if mthreads_enabled or iluvatar_enabled or tle_semantic.COMMON_IR_ENABLED or FLAGTREE_BACKEND:
            raise ValueError("copy expect_bytes is supported only by NVIDIA TMA")
        if (not isinstance(src, tl.tensor_descriptor)
                or isinstance(src, tle._logical_tensor_descriptor)
                or not isinstance(dst, tle.buffered_tensor)
                or dst.type.storage is not tle.smem or barrier is None
                or tl._unwrap_if_constexpr(is_async)
                or input_stride is not None):
            raise ValueError("copy expect_bytes requires a complete typed descriptor-to-shared TMA copy with an explicit barrier")
        static_shape = tl._unwrap_if_constexpr(shape)
        if isinstance(static_shape, tl.tuple):
            static_shape = static_shape.values
        if not isinstance(static_shape, (tuple, list)):
            raise ValueError("copy expect_bytes requires a complete static tile shape")
        static_shape = tuple(tl._unwrap_if_constexpr(dim) for dim in static_shape)
        if any(isinstance(dim, builtins.bool) or not isinstance(dim, builtins.int) or dim <= 0
               for dim in static_shape):
            raise ValueError("copy expect_bytes requires positive static tile dimensions")
        if static_shape != tuple(src.block_shape) or static_shape != tuple(dst.shape):
            raise ValueError("copy expect_bytes shape must exactly match descriptor.block_shape and destination.shape")
        if src.dtype != dst.dtype or src.dtype.is_ptr() or src.dtype.primitive_bitwidth % 8:
            raise ValueError("copy expect_bytes requires matching byte-addressable scalar element types")
        tile_bytes = src.dtype.primitive_bitwidth // 8
        for extent in static_shape:
            tile_bytes *= extent
        if copy_expect_bytes != tile_bytes:
            raise ValueError(f"copy expect_bytes must equal the complete typed tile payload ({tile_bytes})")
    cache_policy = tl._unwrap_if_constexpr(cache_policy)
    if mthreads_enabled:
        cache_policy = mthreads_copy.normalize_cache_policy(cache_policy)
    elif cache_policy is not None:
        raise ValueError("copy cache_policy is not supported by this backend")
    is_async = tl._unwrap_if_constexpr(is_async)
    if not isinstance(is_async, builtins.bool):
        raise ValueError(f"copy is_async must be a compile-time bool, got {type(is_async).__name__}")

    def normcopy(
        src: tl.tensor,
        dst: tle.buffered_tensor,
        shape: tuple,
        direction,
        mask=None,
        other=None,
        _semantic: TLESemantic | None = None,
    ) -> None:
        if mthreads_enabled:
            mthreads_copy.validate_normal_copy(src, dst, shape, direction)

        # Semantic analysis
        try:
            from .semantic import TLESemantic
            if isinstance(_semantic, TLESemantic):
                _semantic.analyze_copy_operation(src, dst, shape)
        except ImportError:
            # If semantic analysis module is not available, continue with warning
            import warnings
            warnings.warn("TLE semantic analysis module not available, skipping validation", UserWarning)

        mask = tl._unwrap_if_constexpr(mask)
        if mask is not None:
            mask = _semantic.to_tensor(mask)
        # The mask decides which lanes are actually read; everything else is
        # filled with `other`. A masked global-to-local copy therefore passes
        # `other` as the load's fill value (zero by default, which is the
        # contract NVIDIA cp.async implements directly). `other` needs the
        # mask: the load builder rejects a fill value without one, and `copy()`
        # rejects `other` without a mask before reaching here.
        if direction == CopyDirection.GM_TO_LOCAL and mask is not None:
            other = _semantic.to_tensor(0.0 if other is None else other)
        # The SME row stride, as a value the Iluvatar load path can consume.
        # It is only meaningful on that path: every other backend's `load` has
        # no stride slot to put it in, and an asynchronous copy lowers through
        # `create_async_copy_global_to_local`, which takes no stride either.
        sme_stride = None
        if input_stride is not None:
            if not iluvatar_enabled:
                raise RuntimeError(
                    "copy(input_stride=...) selects the Iluvatar SME load path, "
                    "which this backend does not provide")
            stride_value = tl._unwrap_if_constexpr(input_stride)
            sme_stride = (
                stride_value if hasattr(stride_value, "handle")
                else _semantic.to_tensor(stride_value)
            )

        boundary_check = ()
        padding_option = ""
        load_cache_modifier = tl._unwrap_if_constexpr(cache_modifier)
        volatile = False

        try:
            if direction == CopyDirection.GM_TO_LOCAL:
                if is_async:
                    if not hasattr(_semantic.builder, "create_async_copy_global_to_local"):
                        raise RuntimeError(
                            "copy(is_async=True) requires a Triton build with explicit TLE async-copy support")
                    mask_handle = ir.value() if mask is None else mask.handle
                    other_handle = (
                        ir.value() if mask is None
                        else _semantic.broadcast_impl_shape(
                            other.to(dst.dtype, _semantic=_semantic), list(src.type.shape)).handle
                    )
                    if sme_stride is not None:
                        if not hasattr(
                                _semantic.builder,
                                "create_async_copy_global_to_local_with_stride"):
                            raise RuntimeError(
                                "copy(input_stride=..., is_async=True) requires a "
                                "Triton build with strided TLE async-copy support")
                        _semantic.builder.create_async_copy_global_to_local_with_stride(
                            dst.handle,
                            src.handle,
                            mask_handle,
                            other_handle,
                            sme_stride.handle,
                            _semantic._str_to_load_cache_modifier(load_cache_modifier),
                            _semantic._str_to_eviction_policy(eviction_policy),
                            volatile,
                        )
                    else:
                        _semantic.builder.create_async_copy_global_to_local(
                            dst.handle,
                            src.handle,
                            mask_handle,
                            other_handle,
                            _semantic._str_to_load_cache_modifier(load_cache_modifier),
                            _semantic._str_to_eviction_policy(eviction_policy),
                            volatile,
                        )
                elif iluvatar_enabled:
                    # Iluvatar's semantic.load carries an extra `stride` (SME)
                    # slot right after `other`. A caller that passes
                    # `input_stride` is asking for exactly that path: the
                    # source rows are `input_stride` elements apart, which is
                    # what `create_sme_load` needs and what a plain load
                    # cannot express.
                    tt_load = _semantic.load(src, mask, other, sme_stride, boundary_check, padding_option,
                                             cache_modifier, eviction_policy, volatile)
                else:
                    # None fills the FlagTree hints slot; TLE copy has no hints to pass.
                    load_extra_args = () if mthreads_enabled else (None, )
                    tt_load = _semantic.load(src, mask, other, boundary_check, padding_option, load_cache_modifier,
                                             eviction_policy, volatile, *load_extra_args)
                if not is_async:
                    local_ptrs = local_ptr(dst, _make_full_indices(dst, _semantic), _semantic=_semantic)
                    # Every local element is initialized. A false source mask is
                    # represented by the loaded other value rather than by suppressing
                    # the shared-memory store.
                    _semantic.store(local_ptrs, tt_load, None, boundary_check, cache_modifier, eviction_policy)
                    if hasattr(_semantic.builder, "mark_logical_pointer_copy"):
                        # Preserve the requested copy extent independently of the
                        # Python value type. TTIR checks it against the destination
                        # domain after inlining and plans the actual storage tiles.
                        _semantic.builder.mark_logical_pointer_copy(local_ptrs.handle,
                                                                    [int(tl._unwrap_if_constexpr(dim)) for dim in shape])
            else:
                local_ptrs = local_ptr(src, _make_full_indices(src, _semantic), _semantic=_semantic)
                load = tl.load(local_ptrs, _semantic=_semantic)
                _semantic.store(dst, load, mask, boundary_check, cache_modifier, eviction_policy)
        except Exception as e:
            raise RuntimeError(f"copy operation failed: {str(e)}") from e

    # this api is use for tma copy
    def tmacopy(
        src: tle.buffered_tensor | tl.tensor_descriptor,
        dst: tle.buffered_tensor | tl.tensor_descriptor,
        direction,
        shape: tuple,
        offsets: Sequence[constexpr | tensor],
        barrier=None,
        _semantic: TLESemantic | None = None,
    ) -> None:
        # Parameter validation
        valid_types = (tle.buffered_tensor, tl.tensor_descriptor)

        if not isinstance(src, valid_types):
            raise ValueError(
                f"Source parameter must be tle.buffered_tensor or tl.tensor_descriptor, but got {type(src).__name__}")

        if not isinstance(dst, valid_types):
            raise ValueError(
                f"Destination parameter must be tle.buffered_tensor or tl.tensor_descriptor, but got {type(dst).__name__}"
            )

        # Auto-determine copy direction based on operand types
        if isinstance(src, tle.buffered_tensor) and isinstance(dst, tl.tensor_descriptor):
            desc = dst
        elif isinstance(src, tl.tensor_descriptor) and isinstance(dst, tle.buffered_tensor):
            desc = src
        else:
            raise ValueError(
                f"Invalid copy combination: src={type(src).__name__}, dst={type(dst).__name__}. "
                "One operand must be tl.tensor_descriptor (global memory) and the other must be tle.buffered_tensor (local memory)"
            )

        if not isinstance(shape, (tuple, list)):
            # Try to handle Triton tuple-like objects
            if hasattr(shape, '__iter__'):
                shape = tuple(shape)
            else:
                raise ValueError(f"Shape parameter must be tuple or list, but got {type(shape)}")

        if not isinstance(offsets, (tuple, list)):
            # Try to handle Triton tuple-like objects
            if hasattr(offsets, '__iter__'):
                offsets = tuple(offsets)
            else:
                raise ValueError(f"Shape parameter must be tuple or list, but got {type(shape)}")

        barrier_slot = None
        expect_bytes = -1
        if barrier is not None:
            if direction != CopyDirection.GM_TO_LOCAL:
                raise ValueError("TMA copy barrier is only supported for global-to-shared TMA copy")
            barrier_slot = _tma_completion_barrier_slot(barrier, _semantic)
            expect_bytes = (barrier_slot.expect_bytes if copy_expect_bytes is None
                            else copy_expect_bytes)

        logical_desc = isinstance(desc, tle._logical_tensor_descriptor)
        copy_shape_args = ()
        if logical_desc and (not isinstance(src, tle._logical_tensor_descriptor)
                             or not isinstance(dst, tle.buffered_tensor)):
            raise ValueError("logical TMA descriptors are only supported as global-memory sources")
        if logical_desc:
            shape = [int(tl._unwrap_if_constexpr(dim)) for dim in shape]
            if shape != list(desc.block_shape):
                raise ValueError("TMA copy shape must match descriptor.block_shape; "
                                 "declare the full logical block in the descriptor")
            _semantic.builder.mark_logical_tensor_descriptor(desc.handle, shape)
            copy_shape_args = (shape, )
        assert len(offsets) == len(desc.shape), "Offsets and shape must have the same length"
        offsets = _semantic._convert_to_ir_values(offsets, require_i64=False)
        _semantic.builder.create_tma_copy(
            src.handle,
            dst.handle,
            offsets,
            None if barrier_slot is None else barrier_slot.handle,
            expect_bytes,
            _semantic._str_to_eviction_policy(eviction_policy),
            *copy_shape_args,
        )
        return

    # Parameter validation
    valid_types = (tl.tensor, tle.buffered_tensor, tl.tensor_descriptor)

    if not isinstance(src, valid_types):
        raise ValueError(
            f"Source parameter must be tl.tensor or tle.buffered_tensor  tl.tensor_descriptor , but got {type(src).__name__}"
        )

    if not isinstance(dst, valid_types):
        raise ValueError(
            f"Destination parameter must be tl.tensor or tle.buffered_tensor  tl.tensor_descriptor, but got {type(dst).__name__}"
        )

    # Auto-determine copy direction based on operand types
    if isinstance(src, tle.buffered_tensor) and isinstance(dst, tl.tensor):
        direction = CopyDirection.LOCAL_TO_GM
        is_normcopy = True
    elif isinstance(src, tl.tensor) and isinstance(dst, tle.buffered_tensor):
        direction = CopyDirection.GM_TO_LOCAL
        is_normcopy = True
    elif isinstance(src, tle.buffered_tensor) and isinstance(dst, tl.tensor_descriptor):
        direction = CopyDirection.LOCAL_TO_GM
        is_normcopy = False
    elif isinstance(src, tl.tensor_descriptor) and isinstance(dst, tle.buffered_tensor):
        direction = CopyDirection.GM_TO_LOCAL
        is_normcopy = False
    else:
        raise ValueError(
            f"Invalid copy combination: src={type(src).__name__}, dst={type(dst).__name__}. "
            "One operand must be tl.tensor (global memory) and the other must be tle.buffered_tensor (local memory)")

    if cache_policy is not None and (is_normcopy or direction != CopyDirection.GM_TO_LOCAL):
        raise ValueError("copy cache_policy is only supported for descriptor-to-shared copies")
    if is_async:
        # Iluvatar implements this: its builder exposes
        # `create_async_copy_global_to_local{,_with_stride}`, and the SME G2S
        # engine is precisely an asynchronous global-to-shared copy. The
        # strided form is what an `input_stride` caller needs, because the SME
        # source rows are a fixed element stride apart.
        if mthreads_enabled:
            raise ValueError(
                "copy(is_async=True) is currently supported only by the NVIDIA "
                "and Iluvatar TLE backends")
        if not is_normcopy or direction != CopyDirection.GM_TO_LOCAL:
            raise ValueError(
                "copy(is_async=True) supports only a tl.tensor of global pointers copied to a shared-memory "
                "tle.buffered_tensor")
        if dst.type.storage is not tle.smem:
            raise ValueError("copy(is_async=True) destination must use tle.gpu.smem storage")
        if barrier is not None:
            raise ValueError("copy(is_async=True) does not accept a TMA completion barrier")
        if offsets is not None:
            raise ValueError("copy(is_async=True) does not accept descriptor offsets")
        if not src.type.is_block() or not src.type.element_ty.is_ptr():
            raise ValueError("copy(is_async=True) source must be a tensor of global pointers")
        pointer_type = src.type.element_ty
        if pointer_type.address_space != 1:
            raise ValueError(
                f"copy(is_async=True) source pointer must use global address space 1, got {pointer_type.address_space}")
        if pointer_type.element_ty != dst.dtype:
            raise ValueError(
                f"copy(is_async=True) element type mismatch: source points to {pointer_type.element_ty}, "
                f"destination stores {dst.dtype}")

        async_shape = tl._unwrap_if_constexpr(shape)
        if isinstance(async_shape, tl.tuple):
            async_shape = tuple(async_shape.values)
        if not isinstance(async_shape, (tuple, list)):
            raise ValueError("copy(is_async=True) shape must be a tuple/list of positive static integers")
        async_shape = tuple(tl._unwrap_if_constexpr(dim) for dim in async_shape)
        if any(isinstance(dim, builtins.bool) or not isinstance(dim, builtins.int) or dim <= 0
               for dim in async_shape):
            raise ValueError("copy(is_async=True) shape must contain only positive static integers")
        src_shape = tuple(src.type.shape)
        dst_shape = tuple(int(tl._unwrap_if_constexpr(dim)) for dim in dst.type.shape)
        if async_shape != src_shape or async_shape != dst_shape:
            raise ValueError(
                "copy(is_async=True) requires shape to exactly match both operands: "
                f"shape={async_shape}, source={src_shape}, destination={dst_shape}")
        if mask is not None:
            mask = _semantic.to_tensor(mask)
            if mask.dtype != tl.int1:
                raise ValueError("copy mask must have boolean elements")
            mask = _semantic.broadcast_impl_shape(mask, list(src_shape))
    elif mask is not None and not is_normcopy:
        raise ValueError("copy mask is only supported for standard pointer-tensor copies")

    if not isinstance(shape, (tuple, list)):
        # Try to handle Triton tuple-like objects
        if hasattr(shape, '__iter__'):
            shape = tuple(shape)
        else:
            raise ValueError(f"Shape parameter must be tuple or list, but got {type(shape)}")

    other = tl._unwrap_if_constexpr(other)
    if other is not None:
        if not is_normcopy or direction != CopyDirection.GM_TO_LOCAL:
            raise ValueError("copy other is only supported for standard pointer-tensor "
                             f"global-to-local copies, got direction={direction.value} "
                             f"src={type(src).__name__} dst={type(dst).__name__}")

    if other is not None and mask is None:
        raise ValueError("copy other requires a mask: it is the fill value of the lanes the mask excludes")

    if tle_semantic.COMMON_IR_ENABLED:
        if other is not None:
            raise ValueError("GPU CommonIR copy does not yet support other")
        if mask is not None:
            raise ValueError("GPU CommonIR copy does not yet support masks")
        descriptor = src if isinstance(
            src, tl.tensor_descriptor) else (dst if isinstance(dst, tl.tensor_descriptor) else None)
        barrier_slot = None
        if barrier is not None:
            if descriptor is None or direction != CopyDirection.GM_TO_LOCAL:
                raise ValueError("TMA copy barrier is only supported for global-to-shared TMA copy")
            barrier_slot = _tma_completion_barrier_slot(barrier, _semantic)
        if descriptor is not None:
            if offsets is None:
                raise ValueError("TMA copy requires offsets")
            if not isinstance(offsets, (tuple, list)):
                if hasattr(offsets, '__iter__'):
                    offsets = tuple(offsets)
                else:
                    raise ValueError(f"Offsets must be tuple or list, but got {type(offsets)}")
            if len(offsets) != len(descriptor.shape):
                raise ValueError("Offsets and descriptor shape must have the same rank")
        elif tl._unwrap_if_constexpr(offsets) is not None:
            raise ValueError("GPU CommonIR normal copy does not support offsets; offset the global pointers instead")
        return tle_semantic.copy(
            src,
            dst,
            shape,
            offsets if descriptor is not None else None,
            direction,
            _semantic,
            completion_barrier=barrier_slot,
        )
    if is_normcopy:
        if barrier is not None:
            raise ValueError("copy barrier is only supported for TMA global-to-shared copy")
        return normcopy(src, dst, shape, direction, mask, other, _semantic)
    if mask is not None:
        raise ValueError("copy mask is only supported for standard pointer-tensor copies")
    if mthreads_enabled:
        if eviction_policy:
            raise ValueError("TMA eviction policies are not supported by the mthreads backend")
        barrier_slot = None
        if barrier is not None:
            if direction != CopyDirection.GM_TO_LOCAL:
                raise ValueError("TMA copy barrier is only supported for global-to-shared TMA copy")
            barrier_slot = _tma_completion_barrier_slot(barrier, _semantic)
        return mthreads_copy.tmacopy(src, dst, direction, shape, offsets, barrier_slot, cache_policy=cache_policy,
                                     _semantic=_semantic)
    else:
        return tmacopy(src, dst, direction, shape, offsets, barrier, _semantic)


@tl.builtin
def async_commit_group(_semantic=None) -> None:
    """Commit all transport-level asynchronous copies issued since the previous commit."""
    if not hasattr(_semantic.builder, "create_async_commit_group"):
        raise RuntimeError("async_commit_group requires a Triton build with explicit TLE async-copy support")
    _semantic.builder.create_async_commit_group()


@tl.builtin
def async_wait_group(max_pending: int = 0, _semantic=None) -> None:
    """Wait until at most ``max_pending`` committed asynchronous-copy groups remain.

    The explicit group bound belongs to the caller's transport schedule and
    is preserved during automatic pipeline token inference. Required data
    dependencies may still introduce additional waits.
    """
    max_pending = tl._unwrap_if_constexpr(max_pending)
    if isinstance(max_pending, builtins.bool) or not isinstance(max_pending, builtins.int):
        raise ValueError(
            f"async_wait_group max_pending must be a compile-time integer in [0, 7], "
            f"got {type(max_pending).__name__}")
    if max_pending < 0 or max_pending > 7:
        raise ValueError(f"async_wait_group max_pending must be in [0, 7], got {max_pending}")
    if not hasattr(_semantic.builder, "create_async_wait_group"):
        raise RuntimeError("async_wait_group requires a Triton build with explicit TLE async-copy support")
    _semantic.builder.create_async_wait_group(max_pending)


def _expand_index_to_shape(index: tl.tensor, shape: Sequence[int], axis: int,
                           _semantic: TLESemantic | None) -> tl.tensor:
    idx = index
    for _ in builtins.range(axis):
        idx = tl.expand_dims(idx, 0, _semantic=_semantic)
    for _ in builtins.range(len(shape) - axis - 1):
        idx = tl.expand_dims(idx, len(idx.shape), _semantic=_semantic)
    return tl.broadcast_to(idx, *shape, _semantic=_semantic)


def _make_full_indices(buffer: tle.buffered_tensor, _semantic: TLESemantic | None) -> tuple[tl.tensor, ...]:
    shape = tuple(int(tl._unwrap_if_constexpr(dim)) for dim in buffer.type.shape)
    indices = []
    for axis, dim in enumerate(shape):
        idx = tl.arange(0, dim, _semantic=_semantic)
        idx = _expand_index_to_shape(idx, shape, axis, _semantic)
        indices.append(idx)
    return tuple(indices)


@tl.builtin
def local_ptr(
    buffer: tle.buffered_tensor,
    indices: Optional[Sequence] = None,
    shape: Optional[Sequence[int]] = None,
    _semantic: TLESemantic | None = None,
    _generator=None,
) -> tl.tensor:
    """
    Materialize shared-memory pointers that cover the given buffered tensor.

    Args:
        buffer: Local memory buffer tensor returned by ``tle.alloc``.
        indices: Optional tuple of integer index tensors. If provided, tuple
            length must equal ``rank(buffer)`` and every tensor must have the
            same shape. If ``None``, emit a full-view pointer tensor over
            ``buffer`` shape (or scalar pointer for rank-0 buffer).
        shape: Optional explicit result tensor shape. Indices are broadcast to
            this shape; their values are not reshaped. With ``indices=None``,
            it must match the full buffer shape.
        _semantic: Semantic analyzer (internal use).
        _generator: Triton code generator (internal use).

    Returns:
        Tensor of pointers suitable for ``tl.load``/``tl.store``.
    """
    if not isinstance(buffer, tle.buffered_tensor):
        raise ValueError(f"Buffer parameter must be tle.buffered_tensor, but got {type(buffer)}")
    # Preferred metadata source: buffered_tensor.type (survives JIT value
    # reconstruction). Keep value attrs as backward-compatibility fallback.
    remote_shard_id = getattr(buffer.type, "_tle_remote_shard_id", None)
    remote_scope = getattr(buffer.type, "_tle_remote_scope", None)
    if remote_shard_id is None:
        remote_shard_id = getattr(buffer, "_tle_remote_shard_id", None)
        remote_scope = getattr(buffer, "_tle_remote_scope", None)
    remote_buffer_marker = remote_shard_id is not None

    buffer_shape = tuple(int(tl._unwrap_if_constexpr(dim)) for dim in buffer.type.shape)
    requested_shape = tl._unwrap_if_constexpr(shape)
    if requested_shape is not None:
        if isinstance(requested_shape, tl.tuple):
            requested_shape = tuple(requested_shape.values)
        elif isinstance(requested_shape, (tuple, list)):
            requested_shape = tuple(requested_shape)
        else:
            raise ValueError("local_ptr shape must be a tuple/list of compile-time integers or None")
        requested_shape = tuple(int(tl._unwrap_if_constexpr(dim)) for dim in requested_shape)
        if any(dim <= 0 for dim in requested_shape):
            raise ValueError("local_ptr shape dimensions must be positive")
    indices = tl._unwrap_if_constexpr(indices)
    no_indices = indices is None
    if no_indices:
        indices_tuple = tuple()
    elif isinstance(indices, tl.tuple):
        indices_tuple = tuple(indices.values)
    elif isinstance(indices, (tuple, list)):
        indices_tuple = tuple(indices)
    else:
        raise ValueError("local_ptr indices must be a tuple/list of tensors or None")
    if not no_indices and len(indices_tuple) != len(buffer_shape):
        raise ValueError(f"local_ptr indices must provide {len(buffer_shape)} tensors, got {len(indices_tuple)}")

    idx_tensors: list[tensor] = []
    view_shape: Optional[tuple[int, ...]] = None
    scalar_index_flags: list[bool] = []
    if not no_indices:
        for idx in indices_tuple:
            idx_tensor = idx if isinstance(idx, tensor) else _semantic.to_tensor(idx)
            if not idx_tensor.dtype.is_int():
                raise ValueError("local_ptr indices must use integer dtypes")
            if requested_shape is not None:
                idx_tensor = tl.broadcast_to(idx_tensor, *requested_shape, _semantic=_semantic)
                idx_tensors.append(idx_tensor)
                scalar_index_flags.append(False)
                view_shape = requested_shape
                continue
            is_scalar_index = not idx_tensor.type.is_block()
            scalar_index_flags.append(is_scalar_index)
            if is_scalar_index:
                idx_tensors.append(idx_tensor)
                continue
            if view_shape is None:
                view_shape = tuple(idx_tensor.shape)
            elif tuple(idx_tensor.shape) != view_shape:
                raise ValueError("local_ptr indices must have identical shapes")
            idx_tensors.append(idx_tensor)

        if not idx_tensors:
            raise ValueError("local_ptr indices cannot be empty")
        all_scalar_indices = all(scalar_index_flags)
        any_scalar_indices = any(scalar_index_flags)
        if any_scalar_indices and not all_scalar_indices:
            raise ValueError("local_ptr indices must be either all scalar or all tensors with identical shapes")
        if not all_scalar_indices and view_shape is None:
            view_shape = tuple()
    else:
        all_scalar_indices = len(buffer_shape) == 0
        if not all_scalar_indices:
            view_shape = buffer_shape
        if requested_shape is not None and tuple(view_shape or ()) != requested_shape:
            raise ValueError(
                f"local_ptr explicit shape {requested_shape} does not match full buffer shape {view_shape}")

    try:
        from .semantic import TLESemantic
        if isinstance(_semantic, TLESemantic):
            _semantic.analyze_local_pointer_operation(buffer, idx_tensors)
    except ImportError:
        import warnings
        warnings.warn("TLE semantic analysis module not available, skipping validation", UserWarning)

    ptr_dtype = tl.pointer_type(buffer.type.element_ty, SHARED_MEMORY_ADDRESS_SPACE)
    insert_block = _semantic.builder.get_insertion_block()
    if insert_block is None:
        raise RuntimeError("TLE local_ptr called without an insertion block")
    if no_indices:
        if len(buffer_shape) == 0:
            result_ty = ptr_dtype
            result_ir = ptr_dtype.to_ir(_semantic.builder)
        else:
            result_ty = tl.block_type(ptr_dtype, list(buffer_shape))
            result_ir = result_ty.to_ir(_semantic.builder)
    elif all_scalar_indices:
        result_ty = ptr_dtype
        result_ir = ptr_dtype.to_ir(_semantic.builder)
    else:
        result_ty = tl.block_type(ptr_dtype, list(view_shape))
        result_ir = result_ty.to_ir(_semantic.builder)
    if tle_semantic.COMMON_IR_ENABLED and remote_buffer_marker:
        raise ValueError("GPU CommonIR local_ptr does not yet support remote buffers")
    local_ptr_op = tle_semantic.local_ptr(result_ir, buffer, idx_tensors, _semantic)

    result_tensor = tl.tensor(local_ptr_op.get_result(0), result_ty)

    if remote_buffer_marker:
        # Keep remote semantics attached to the source buffered tensor and
        # materialize them only when pointer view is requested. This applies
        # to both block and scalar pointer views so remote/local_ptr semantics
        # stay aligned with local shared-memory local_ptr.
        from triton.experimental.tle.language import distributed as _tle_distributed
        result_tensor = _tle_distributed._remote_pointer(
            result_tensor,
            remote_shard_id,
            scope=remote_scope,
            _semantic=_semantic,
        )

    return result_tensor
