# flagtree tle
import builtins

import triton.language.core as tl


class range(tl.range):
    """
    FlagTree/TLE extension of :func:`triton.language.range`.

    Behaves exactly like ``tl.range`` but adds the ``reorder`` hint, a
    TLE-specific extension that is intentionally kept out of the upstream
    Triton primitive.

    ``reorder`` only takes effect together with ``loop_unroll_factor``. It
    instructs the FlagTree ``reorder-loop-loads`` optimization to issue the
    loads of later unrolled iterations ahead of the compute of earlier ones, so
    that more loads are in flight. ``True`` moves the loads of every unrolled
    iteration to the front, which is the same as ``k = loop_unroll_factor - 1``.
    An integer ``k >= 1`` keeps the loads at most ``k`` iterations ahead of the
    compute that consumes them, which bounds the registers that hold the
    prefetched values. ``reorder=1`` is usually the right choice when the
    unrolled body is large or ``num_warps`` is small.

    When ``reorder`` is a ``tl.constexpr`` argument, ``True`` and ``1`` are
    compiled separately although ``True == 1`` in Python: Triton's launch key
    keeps a bool apart from an int.

    The hint asserts that the loads of one unrolled iteration do not alias the
    stores of another one. Loads that follow a write of their own iteration,
    volatile loads, and loads that depend on a side effect are never moved, and
    no load is moved across an atomic or another op with unknown side effects.
    A barrier orders the loads and stores of its own iteration only: a load
    after it stays after it, while the loads of later iterations may still be
    issued ahead of it. On Ascend, both ``tl.debug_barrier`` and
    ``al.debug_barrier`` provide this ordering.

    The optimization requires a FlagTree build with
    ``__FLAGTREE_REORDER_LOOP_LOADS__`` enabled.
    ``FLAGTREE_REORDER_LOOP_LOADS=0``
    (``knobs.language.reorder_loop_loads``) drops the hint at run time.
    """

    def __init__(self, arg1, arg2=None, step=None, num_stages=None, loop_unroll_factor=None,
                 disallow_acc_multi_buffer=False, flatten=False, warp_specialize=False, disable_licm=False,
                 reorder=False):
        super().__init__(arg1, arg2, step, num_stages, loop_unroll_factor, disallow_acc_multi_buffer, flatten,
                         warp_specialize, disable_licm)
        reorder = tl._unwrap_if_constexpr(reorder)
        if not (isinstance(reorder, builtins.bool) or (isinstance(reorder, builtins.int) and reorder >= 1)):
            raise ValueError(f"tle.range: reorder must be a bool or an int >= 1, got {reorder!r}")
        self.reorder = reorder


# -----------------------
# Non-Atomic Memory Operations
# -----------------------


@tl.builtin
def load(pointer, mask=None, other=None, boundary_check=(), padding_option="", cache_modifier="", eviction_policy="",
         volatile=False, is_async=False, _semantic=None):
    """
    Return a tensor of data whose values are loaded from memory at location defined by `pointer`:

        (1) If `pointer` is a single element pointer, a scalar is be loaded.  In
            this case:

            - `mask` and `other` must also be scalars,
            - `other` is implicitly typecast to `pointer.dtype.element_ty`, and
            - `boundary_check` and `padding_option` must be empty.

        (2) If `pointer` is an N-dimensional tensor of pointers, an
            N-dimensional tensor is loaded.  In this case:

            - `mask` and `other` are implicitly broadcast to `pointer.shape`,
            - `other` is implicitly typecast to `pointer.dtype.element_ty`, and
            - `boundary_check` and `padding_option` must be empty.

        (3) If `pointer` is a block pointer defined by `make_block_ptr`, a
            tensor is loaded.  In this case:

            - `mask` and `other` must be `None`, and
            - `boundary_check` and `padding_option` can be specified to control the behavior of out-of-bound access.

    :param pointer: Pointer to the data to be loaded
    :type pointer: `triton.PointerType`, or block of `dtype=triton.PointerType`
    :param mask: if `mask[idx]` is false, do not load the data at address `pointer[idx]`
        (must be `None` with block pointers)
    :type mask: Block of `triton.int1`, optional
    :param other: if `mask[idx]` is false, return `other[idx]`
    :type other: Block, optional
    :param boundary_check: tuple of integers, indicating the dimensions which should do the boundary check
    :type boundary_check: tuple of ints, optional
    :param padding_option: should be one of {"", "zero", "nan"}, the padding value to use while out of bounds. "" means an undefined value.
    :param cache_modifier: changes cache option in NVIDIA PTX
    :type cache_modifier: str, optional, should be one of {"", ".ca", ".cg", ".cv"}, where ".ca" stands for
        cache at all levels, ".cg" stands for cache at global level (cache in L2 and below, not L1),
        and ".cv" means don’t cache and fetch again. see
        `cache operator <https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#cache-operators>`_ for more details.
    :param eviction_policy: changes eviction policy in NVIDIA PTX
    :type eviction_policy: str, optional
    :param volatile: changes volatile option in NVIDIA PTX
    :type volatile: bool, optional
    """
    x = tl.load(pointer, mask=mask, other=other, boundary_check=boundary_check, padding_option=padding_option,
                cache_modifier=cache_modifier, eviction_policy=eviction_policy, volatile=volatile, _semantic=_semantic)
    x.handle.set_attr("tt.load.async", _semantic.builder.get_bool_attr(is_async))
    return x
