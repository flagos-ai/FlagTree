# flagtree tle
import builtins

import triton.language.core as tl


class range(tl.range):
    """FlagTree/TLE extension of :func:`triton.language.range`.

    Behaves exactly like ``tl.range`` but adds the ``reorder`` and
    ``loop_vectorize_factor`` hints, TLE-specific extensions that are
    intentionally kept out of the upstream Triton primitive.

    :param reorder: Controls whether loads from later unrolled iterations are
        issued ahead of earlier compute. ``False`` disables the hint. ``True``
        issues the loads of every unrolled iteration as early as possible. An
        integer ``k >= 1`` keeps them at most ``k`` iterations ahead of the
        compute that consumes them. The hint only takes effect together with
        ``loop_unroll_factor``. Values that are not a bool or an integer
        greater than or equal to ``1`` raise ``ValueError``. Only Python's
        built-in ``bool`` and ``int`` types are accepted; NumPy scalar types
        such as ``numpy.bool_`` and ``numpy.int32`` are not accepted.
        The hint instructs FlagTree's ``reorder-loop-loads`` step in the
        ``LoopUnroll`` pass to issue loads from later unrolled iterations ahead
        of the compute of earlier iterations, so that more loads are in flight.
        For an unroll factor ``U > 1``, ``reorder=True`` requests the full
        prefetch distance and is equivalent to ``k = U - 1``, clamped to the
        actual number of unrolled iterations. Smaller integer values bound the
        number of prefetched values that remain live and therefore reduce
        register pressure.

        When ``reorder`` is a ``tl.constexpr`` argument, ``True`` and ``1`` are
        compiled separately although ``True == 1`` in Python: Triton's launch
        key keeps a bool apart from an int.

        The hint asserts that the loads of one unrolled iteration do not alias
        the stores of another one. Loads that follow a write of their own
        iteration, volatile loads, and loads that depend on a side effect are
        never moved, and no load is moved across an atomic or another op with
        unknown side effects. A barrier orders the loads and stores of its own
        iteration only: a load after it stays after it, while the loads of later
        iterations may still be issued ahead of it. On Ascend, both
        ``tl.debug_barrier`` and ``al.debug_barrier`` provide this ordering.

        The optimization requires a FlagTree build with
        ``__FLAGTREE_REORDER_LOOP_LOADS__`` enabled.
        ``FLAGTREE_REORDER_LOOP_LOADS=0``
        (``knobs.language.reorder_loop_loads``) drops the hint at run time.
    :type reorder: bool or int

    :param loop_vectorize_factor: Number of independent iterations to vectorize
        together. Must be a compile-time integer and a positive power of two.
        Defaults to ``None``, which disables loop vectorization. A value of
        ``1`` is also accepted but disables vectorization.

        Choose the factor so that the vectorized tile footprint
        (``loop_vectorize_factor * tile size per iteration``, measured in
        bytes), together with other live buffers, fits in the Ascend Unified
        Buffer (UB). The vectorization pass does not account for UB capacity;
        the user must choose a suitable factor. A large factor can cause
        compilation to fail with a UB overflow even when the scalar kernel
        compiles successfully.

        When vectorization is enabled, cross-iteration memory dependencies are
        not allowed, including dependencies through aliased pointers. The
        compiler does not check this requirement, and violating it can silently
        produce incorrect results. For example, a recurrence such as
        ``tl.store(Y + i + 1, tl.load(Y + i) + 1.0)`` must not be vectorized.

        Supported loop-carried values are limited to overwrite assignments whose
        previous value is not read (``value = expression``) and integer or
        floating-point ``+`` accumulation (``total += expression``).
        Intermediate accumulator values cannot otherwise be used inside the
        loop. Other loop-carried forms fall back to the original loop with a
        diagnostic message on stderr.

        Floating-point accumulation is reassociated, so rounding and results
        can differ from the scalar loop. Use ``loop_vectorize_factor=None``
        when the original sequential floating-point evaluation order is
        required.

        When vectorization produces a vector loop and a scalar tail, both
        inherit ``loop_unroll_factor`` and ``reorder``. With
        ``loop_unroll_factor=k`` and ``reorder=True``, load reordering in the
        vector loop covers ``k`` vector groups, corresponding to
        ``k * loop_vectorize_factor`` original iterations. In the scalar tail,
        ``k`` still counts original iterations.
    """

    def __init__(self, arg1, arg2=None, step=None, num_stages=None, loop_unroll_factor=None,
                 disallow_acc_multi_buffer=False, flatten=False, warp_specialize=False, disable_licm=False,
                 loop_vectorize_factor=None, reorder=False):
        super().__init__(arg1, arg2, step, num_stages, loop_unroll_factor, disallow_acc_multi_buffer, flatten,
                         warp_specialize, disable_licm)
        reorder = tl._unwrap_if_constexpr(reorder)
        if not (isinstance(reorder, builtins.bool) or (isinstance(reorder, builtins.int) and reorder >= 1)):
            raise ValueError(f"tle.range: reorder must be a bool or an int >= 1, got {reorder!r}")
        self.reorder = reorder
        self.loop_vectorize_factor = loop_vectorize_factor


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
