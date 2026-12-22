"""Device-side runtime query builtins/externs for the GCU backend.

This module provides the three APIs that CUDA-written kernels reach through
``tl.extra.cuda``, so those kernels compile on GCU without any source change:

- ``num_warps()``   -- compile-time constant, the warp count of the launch.
- ``num_threads()`` -- compile-time constant, ``num_warps * threads_per_warp``.
- ``globaltimer()`` -- runtime read of a 64-bit, monotonically increasing
  device counter.

setup.py packages this directory as ``triton.language.extra.gcu`` through the
``backend.language_dir`` hook.  When ``tl.extra.cuda`` should expose the same
APIs, copy this directory to a sibling ``language/cuda`` and keep both copies
in sync.
"""

from triton.language import core

# The GCU SIMD backends (gcu300/gcu400/gcu410/gcu450) treat warp_size as a
# codegen parameter (default 1) rather than as the thread count of a warp.
# Under CUDA-compatible semantics one warp is 32 lanes.  GCU500 (SIMT) already
# reports a real 128 threads per warp, so its value is used as is.
_SIMD_THREADS_PER_WARP = 32


def _threads_per_warp(_semantic):
    warp_size = getattr(_semantic.builder.options, "warp_size", 1)
    return warp_size if warp_size > 1 else _SIMD_THREADS_PER_WARP


@core.builtin
def num_threads(_semantic=None):
    """Total number of threads in the CTA (compile-time constant)."""
    return core.constexpr(_semantic.builder.options.num_warps * _threads_per_warp(_semantic))


@core.builtin
def num_warps(_semantic=None):
    """Number of warps in the CTA (compile-time constant)."""
    return core.constexpr(_semantic.builder.options.num_warps)


@core.extern
def globaltimer(_semantic=None):
    """Read the monotonic device counter, matching ``tl.extra.cuda.globaltimer()``.

    GCU has no PTX ``%globaltimer`` (nanosecond timer) special register, and
    GCU400 rejects inline asm, so this lowers to the 64-bit devicelib clock
    ``__gcu_begin_clock`` (defined for both gcu300 and gcu400; it reads the
    device cycle counter).  The result is therefore a tick count rather than
    nanoseconds, but it is still monotonically increasing and usable for timing
    regions inside a kernel.

    ``is_pure=False`` keeps two consecutive calls from being CSE'd into one.
    """
    return core.extern_elementwise(
        "", "", [], {
            (): ("__gcu_begin_clock", core.dtype("int64")),
        }, is_pure=False, _semantic=_semantic)
