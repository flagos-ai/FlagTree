# flagtree tle
import triton.language.core as tl


class range(tl.range):
    """TLE extension of :func:`triton.language.range` for Ascend loops.

    :param loop_vectorize_factor: Number of independent iterations to vectorize
        together. Must be a compile-time integer and a positive power of two.
        Defaults to ``None``, which disables loop vectorization.

    Choose the factor so that the vectorized tile footprint
    (``loop_vectorize_factor * tile size per iteration``, measured in bytes),
    together with other live buffers, fits in the Ascend Unified Buffer (UB).
    The vectorization pass does not account for UB capacity; the user must
    choose a suitable factor. A large factor can cause compilation to fail
    with a UB overflow even when the scalar kernel compiles successfully.

    When vectorization is enabled, cross-iteration memory dependencies are not
    allowed, including dependencies through aliased pointers. The compiler does
    not check this requirement, and violating it can silently produce incorrect
    results. For example, a recurrence such as
    ``tl.store(Y + i + 1, tl.load(Y + i) + 1.0)`` must not be vectorized.

    Supported loop-carried values are limited to overwrite assignments whose
    previous value is not read (``value = expression``) and integer or
    floating-point ``+`` accumulation (``total += expression``).
    Intermediate accumulator values cannot otherwise be used inside the loop.
    Other loop-carried forms fall back to the original loop with a diagnostic message on stderr.

    Floating-point accumulation is reassociated, so rounding and results can
    differ from the scalar loop. Use ``loop_vectorize_factor=None`` when the
    original sequential floating-point evaluation order is required.
    """

    def __init__(self, arg1, arg2=None, step=None, num_stages=None, loop_unroll_factor=None,
                 disallow_acc_multi_buffer=False, flatten=False, warp_specialize=False, disable_licm=False,
                 loop_vectorize_factor=None):
        super().__init__(arg1, arg2, step, num_stages, loop_unroll_factor, disallow_acc_multi_buffer, flatten,
                         warp_specialize, disable_licm)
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
