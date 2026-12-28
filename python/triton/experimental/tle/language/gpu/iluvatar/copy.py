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

import os

import triton.language.core as tl

from .. import types as tle

try:
    from triton._flagtree_backend import FLAGTREE_BACKEND
except ModuleNotFoundError:
    FLAGTREE_BACKEND = os.environ.get("FLAGTREE_BACKEND", "")


def _has_iluvatar_libtriton() -> bool:
    try:
        from triton._C import libtriton
    except ImportError:
        return False
    return hasattr(libtriton, "iluvatar")


def enabled() -> bool:
    return FLAGTREE_BACKEND == "iluvatar" or _has_iluvatar_libtriton()


@tl.builtin
def copy(src, dst, shape, *args, stride=None, mask=None, other=None, eviction_policy="", _semantic=None,
         **kwargs) -> None:
    """
    :func:`tle.gpu.copy` plus the row stride it has no way to express.

    ``stride`` is the declaration ``tl.load(ptr, stride=s)`` makes: the distance
    between consecutive rows of ``src``. It may be a runtime scalar, and it is
    what lets a pointer the loop carries forward still name its stride, which
    the alignment lattice only knows when specialization recorded it.

    Everything else is forwarded to :func:`tle.gpu.copy`, so a call site can
    move over by adding ``stride=`` and nothing else. Without a stride this is
    :func:`tle.gpu.copy`. With one, only a pointer tensor copied into a shared
    buffer is supported: a tensor descriptor, the local-to-global direction and
    ``is_async=True`` never reach the transfer the stride describes.
    """
    # Imported lazily: gpu.core imports this module for its enabled() check.
    from ..core import CopyDirection, _make_full_indices, copy as tle_copy, local_ptr

    if stride is None:
        return tle_copy(src, dst, shape, *args, mask=mask, other=other, eviction_policy=eviction_policy,
                        _semantic=_semantic, **kwargs)

    if not enabled():
        raise ValueError("tle.gpu.iluvatar.copy stride is only supported by the Iluvatar TLE backend")
    if args or kwargs:
        rejected = sorted(kwargs) if kwargs else ["offsets"]
        raise ValueError(f"copy stride cannot be combined with {', '.join(rejected)}: a stride describes the "
                         "global-to-shared transfer, which those options route around")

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
    # A stride only describes the global-to-shared pointer transfer.
    if not is_normcopy or direction != CopyDirection.GM_TO_LOCAL:
        raise ValueError("copy stride is only supported for standard pointer-tensor "
                         f"global-to-local copies, got direction={direction.value} "
                         f"src={type(src).__name__} dst={type(dst).__name__}")

    # Semantic analysis
    try:
        from ..semantic import TLESemantic
        if isinstance(_semantic, TLESemantic):
            _semantic.analyze_copy_operation(src, dst, shape)
    except ImportError:
        # If semantic analysis module is not available, continue with warning
        import warnings
        warnings.warn("TLE semantic analysis module not available, skipping validation", UserWarning)

    other = tl._unwrap_if_constexpr(other)
    if other is not None and mask is None:
        raise ValueError("copy other requires a mask: it is the fill value of the lanes the mask excludes")

    stride = tl._unwrap_if_constexpr(stride)
    if stride is not None:
        stride = _semantic.to_tensor(stride)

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
    boundary_check = ()
    padding_option = ""
    cache_modifier = ""
    volatile = False

    try:
        if direction == CopyDirection.GM_TO_LOCAL:
            # Iluvatar's semantic.load carries an extra stride slot after other.
            # tle.gpu.copy leaves it unset; this entry fills it when one was given.
            tt_load = _semantic.load(src, mask, other, stride, boundary_check, padding_option, cache_modifier,
                                     eviction_policy, volatile)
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
    except Exception as e:
        raise RuntimeError(f"copy operation failed: {str(e)}") from e
