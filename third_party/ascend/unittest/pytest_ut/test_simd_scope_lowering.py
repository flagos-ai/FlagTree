#!/usr/bin/env python3
"""IR-level tests for lowering an explicit SIMD scope (no device required).

`tle.scope.simd()` becomes a `scope.scope` marked (tcore_type=VECTOR,
vf_mode=SIMD); `CommonIRToHIVM` rewrites the tensor chain inside it to vector
ops, which the shared AVE pipeline then turns into `ave.hir.*`. These tests pin
that rewrite, which is the half of M1 that can run without an Ascend 950.
"""
import os

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import json
import pathlib
import re

import pytest
import triton
import triton.language as tl
import triton.experimental.tle as tle
from triton.compiler.compiler import ASTSource
from triton.compiler.code_generator import ast_to_ttir
from triton._C.libtriton import ir
from triton._C.libtriton import passes as ir_passes
from triton._C.libtriton import tle as tle_ir
from triton._C.libtriton.ascend import ir as ascend_ir
from triton._C.libtriton.ascend import passes as ascend_passes

# pytest_ut/conftest.py declares an autouse, module-scoped `assign_npu` fixture
# that depends on `worker_id` (pytest-xdist) and binds an NPU device. This suite
# needs no NPU, so override it with a no-op for this module: the file then runs
# under a bare `pytest <file>` (no xdist) and in NPU-less CI, while the normal
# xdist harness and `python -m unittest` are unaffected. Guarded so unittest
# runs even when pytest is not installed.
try:
    import pytest as _pytest

    @_pytest.fixture(scope="module", autouse=True)
    def assign_npu():  # noqa: D401 - shadows conftest fixture of the same name
        yield
except ImportError:
    pass


class Options:
    num_warps = 4
    num_stages = 3
    num_ctas = 1
    cluster_dims = (1, 1, 1)
    enable_fp_fusion = True
    debug = False
    sanitize_overflow = True
    compile_on_910_95 = True
    compile_mode = "simd"
    enable_reduce_sum_strength = False
    enable_graph_optimize = False
    # Queried when a kernel uses a float8 type (tl.float8e5 et al).
    supported_fp8_dtypes = ("fp8e5", "fp8e5b16", "fp8e4nv", "fp8e4b8", "fp8e4b15")


def compile_and_lower(kernel, signature):
    """TTIR -> CommonIRToHIVM, the pass that owns the SIMD rewrite."""
    return compile_and_lower_impl(kernel, signature, add_inliner=True)


def compile_and_lower_no_inliner(kernel, signature):
    """Like compile_and_lower but skips the canonicalizing inliner.

    Constant-trip scf.for loops are unrolled/removed by canonicalization in the
    normal pipeline; skipping it lets barrier tests exercise the loop path.
    """
    return compile_and_lower_impl(kernel, signature, add_inliner=False)


def compile_and_lower_impl(kernel, signature, add_inliner):
    src = ASTSource(kernel, signature, {})
    context = ir.context()
    ir.load_dialects(context)
    tle_ir.load_dialects(context)
    tle_ir.load_tile_dialects(context)
    ascend_ir.load_dialects(context)
    module = ast_to_ttir(kernel, src, context, Options(), {}, {})
    assert module.verify(), "TTIR is not legal"

    pm = ir.pass_manager(context)
    if add_inliner:
        ir_passes.common.add_inliner(pm)
    ascend_passes.ttir.add_commonir_to_hivm(pm)
    pm.run(module, "commonir-to-hivm")
    assert module.verify(), "IR is not legal after the SIMD lowering"
    return str(module)


def compile_through_ttir_to_linalg(kernel, signature):
    """Run the real make_ttir + ttir_to_linalg pipeline (re-enters commonir)."""
    from triton.backends.ascend.compiler import make_ttir, ttir_to_linalg

    src = ASTSource(kernel, signature, {})
    context = ir.context()
    ir.load_dialects(context)
    tle_ir.load_dialects(context)
    tle_ir.load_tile_dialects(context)
    ascend_ir.load_dialects(context)
    module = ast_to_ttir(kernel, src, context, Options(), {}, {})
    metadata = {
        "compile_on_910_95": True,
        "enable_dynamic_cv_pipeline": False,
    }
    make_ttir(module, metadata, Options())
    assert module.verify(), "make_ttir produced illegal IR"
    return ttir_to_linalg(module, metadata, Options())


# ============== Kernels ==============


@triton.jit
def _combine_mul(a, b):
    return a * b


@triton.jit
def _combine_add_extra(a, b):
    return a + b + 1.0


@triton.jit
def _combine_and(a, b):
    return a & b


@triton.jit
def _combine_or(a, b):
    return a | b


@triton.jit(noinline=True)
def _nested_called(v):
    return v * 2.0


@triton.jit(noinline=True)
def _loop_callee(n):
    acc = n.to(tl.float32)
    for _ in range(n):
        acc = _nested_called(acc)
    return acc


@triton.jit
def kernel_add_mul(X, Y, O):
    """The design note's add_mul_bf16, as far as it can go without a device."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    y = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.bfloat16, tle.dsa.ascend.UB)
    with tle.scope.simd():
        a = tle.vload(x)
        b = tle.vload(y)
        c = a + b
        d = c * a
        tle.vstore(o, d.to(tl.bfloat16))


@triton.jit
def kernel_store_then_load(X, O):
    """A store followed by a load of the same buffer needs a VST->VLD barrier."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(x, v)
        w = tle.vload(x)
        tle.vstore(x, w * 2.0)


@triton.jit
def kernel_scalar_literal(X, O):
    """`v * 2.0` makes a tensor constant the inliner hoists out of the scope."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        tle.vstore(x, tle.vload(x) * 2.0)


@triton.jit
def kernel_math(X):
    """The math ops ArithToHIVMAVE has a register lowering for."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        tle.vstore(x, tl.sqrt(tle.vload(x)))


@triton.jit
def kernel_loop_accumulate(X, N):
    """A loop-carried register: the accumulator stays in the register file."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        acc = tle.vload(x)
        for _ in range(N):
            acc = acc + tle.vload(x)
        tle.vstore(x, acc)


@triton.jit
def kernel_loop_hoisted_constant_init(X, N):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    init = tl.zeros((64, ), tl.float32)
    with tle.scope.simd():
        acc = init
        for _ in range(N):
            acc = acc + tle.vload(x)
        tle.vstore(x, acc)


@triton.jit
def kernel_loop_hoisted_constant_yield(X, N):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    c = tl.zeros((64, ), tl.float32)
    with tle.scope.simd():
        acc = tle.vload(x)
        for _ in range(N):
            acc = c
        tle.vstore(x, acc)


@triton.jit
def kernel_loop_carried_subview(X, N):
    buf = tle.dsa.alloc((128, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        cur = tle.dsa.subview(buf, (0, ), (64, ), (1, ))
        for _ in range(N):
            v = tle.vload(cur)
            tle.vstore(cur, v)
            cur = tle.dsa.subview(buf, (64, ), (64, ), (1, ))


@triton.jit
def kernel_loop_carried_subview_barrier(X, N):
    a = tle.dsa.alloc((128, ), tl.float32, tle.dsa.ascend.UB)
    b = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        cur = tle.dsa.subview(a, (0, ), (64, ), (1, ))
        tle.vstore(cur, tle.vload(b))
        for _ in range(N):
            v = tle.vload(cur)
            tle.vstore(o, v)
            cur = tle.dsa.subview(a, (64, ), (64, ), (1, ))


@triton.jit
def kernel_loop_reassigned_subview_barrier(X, N):
    a = tle.dsa.alloc((128, ), tl.float32, tle.dsa.ascend.UB)
    b = tle.dsa.alloc((128, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        cur = tle.dsa.subview(a, (0, ), (64, ), (1, ))
        for _ in range(N):
            v = tle.vload(cur)
            cur = tle.dsa.subview(b, (64, ), (64, ), (1, ))
            tle.vstore(cur, v)
        v = tle.vload(cur)
        tle.vstore(tle.dsa.subview(a, (0, ), (64, ), (1, )), v)


@triton.jit
def kernel_strided_store(X):
    """A rank-2 tile whose rows are not contiguous: the vsstb case.

    The destination is a [8, 32] slice of an [16, 64] buffer, so its row pitch is
    the parent's 64 elements while only 32 are written per row. That is exactly
    what `isTransferWriteSuitForStoreWithStride` keys on: first dim <= 8, last
    dim one 32-byte block, leading stride not contiguous.

    Note the subview's `strides` are memref-subview multipliers, not element
    strides: the pitch comes from the parent buffer, so the slice is taken with
    stride 1.
    """
    src = tle.dsa.alloc((8, 32), tl.float8e5, tle.dsa.ascend.UB)
    dst = tle.dsa.alloc((16, 64), tl.float8e5, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(src)
        out = tle.dsa.subview(dst, (0, 0), (8, 32), (1, 1))
        tle.vstore(out, v)


@triton.jit
def kernel_rank2_elementwise(X):
    """Rank-2 tiles keep their shape at the boundary and flatten for arithmetic."""
    x = tle.dsa.alloc((8, 8), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(x, v + v)


@triton.jit
def kernel_masked_store(X, N):
    """A tail is stored by masking the store, not the load."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(x, v, mask=tl.arange(0, 64) < N)


@triton.jit
def kernel_reduce_max(X):
    """A whole-tile reduction to a scalar, stored back into one lane."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(o, tl.max(v, axis=0))


@triton.jit
def kernel_reduce_sum(X):
    """Sums map to a different combining kind."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(o, tl.sum(v, axis=0))


@triton.jit
def kernel_interleave(X):
    """tl.interleave is join + reshape: the flat register interleaves directly.

    The two 32-lane tiles are half a register each, so their allocations are
    padded to one register: a contiguous load still reads a whole register.
    """
    a_buf = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    b_buf = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        a = tle.vload(tle.dsa.subview(a_buf, (0, ), (32, ), (1, )))
        b = tle.vload(tle.dsa.subview(b_buf, (0, ), (32, ), (1, )))
        tle.vstore(o, tl.interleave(a, b))


@triton.jit
def kernel_subreg_tile_too_small(X):
    """A half-register tile must have a whole register readable behind it."""
    buf = tle.dsa.alloc((32, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        tle.vstore(buf, tle.vload(buf) * 2.0)


@triton.jit
def kernel_split(X):
    """tl.split is the matching deinterleave."""
    i = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((32, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(i)
        even, odd = tl.split(v.reshape(32, 2))
        tle.vstore(o, even)


@triton.jit
def kernel_gather(X, N):
    """An indexed read gathers: lane i takes the element at index[i]."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        index = tl.arange(0, 64) % 8
        v = tle.vload(x, index)
        tle.vstore(o, v)


@triton.jit
def kernel_dist_hint(X):
    """A dist hint forces the distribution, so the AVE ops are built directly."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x, dist="NORM")
        tle.vstore(o, v, dist="NORM_B32")


@triton.jit
def kernel_scatter(X):
    """An indexed store scatters value lane i to element index[i]."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        idx = tl.arange(0, 64)
        tle.vstore(o, v, idx)




@triton.jit
def kernel_scatter_hoisted_full(X):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    idx = tl.full((64, ), 1, tl.int32)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(o, v, idx)


@triton.jit
def kernel_scatter_hoisted_arange(X):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    idx = tl.arange(0, 64)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(o, v, idx)


@triton.jit
def kernel_loop_attribute(X, O, N):
    """Loop attributes (e.g. tt.num_stages) survive the loop rebuild."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        acc = tle.vload(x)
        for _ in tl.range(0, N, num_stages=2):
            acc = acc + tle.vload(x)
        tle.vstore(o, acc)


@triton.jit
def kernel_store_only_loop(X, N):
    """A loop with no tensor results and no iter_args is still a legal scf.for."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        for _ in range(N):
            tle.vstore(x, tle.vload(x))



@triton.jit
def kernel_nested_subview(X):
    """Chained tile.subview calls must lower without conversion-cast leftovers."""
    x = tle.dsa.alloc((128, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        a = tle.dsa.subview(x, (8, ), (120, ), (1, ))
        b = tle.dsa.subview(a, (0, ), (64, ), (1, ))
        v = tle.vload(b)
        tle.vstore(o, v)


@triton.jit
def kernel_subview_in_loop(X, O, N):
    """Address arithmetic/views in a loop body must be cloned into the new body."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        acc = tle.vload(x)
        for _ in range(N):
            t = tle.dsa.subview(x, (0, ), (64, ), (1, ))
            acc = acc + tle.vload(t)
        tle.vstore(o, acc)


@triton.jit
def kernel_scalar_loop_carried(X, N):
    """A loop-carried scalar must be remapped along with the tensor iter_arg."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        count = N
        for _ in range(N):
            count = count + 1
            v = v + 1.0
        tle.vstore(x, v, mask=tl.arange(0, 64) < count)


@triton.jit
def kernel_dist_store_then_load(X, O):
    """A dist-hinted store (AVE op) followed by a load needs a barrier too."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(x, v, dist="NORM_B32")
        w = tle.vload(x)
        tle.vstore(o, w)


@triton.jit
def kernel_scatter_then_load(X, O):
    """A scatter followed by a load of the same buffer needs a barrier too."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        idx = tl.arange(0, 64)
        tle.vstore(x, v, idx)
        w = tle.vload(x)
        tle.vstore(o, w)


@triton.jit
def kernel_store_before_loop(X, O, N):
    """A store before a loop must order a load inside the loop body."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        acc = tle.vload(x)
        tle.vstore(x, acc)
        for _ in range(N):
            acc = acc + tle.vload(x)
        tle.vstore(o, acc)


@triton.jit
def kernel_loop_backedge(X, O, N):
    """A store at the end of a loop body orders the next iteration's load."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        acc = tle.vload(x)
        for _ in range(N):
            acc = acc + tle.vload(x)
            tle.vstore(x, acc)
        tle.vstore(o, acc)


@triton.jit
def kernel_loop_store_then_load_after(X, O, N):
    """A store inside a loop must order a load after the loop."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        acc = tle.vload(x)
        for _ in range(N):
            tle.vstore(x, acc)
        w = tle.vload(x)
        tle.vstore(o, w)


@triton.jit
def kernel_rank2_dist(X):
    """Rank-2 dist-hinted ops pass one index per memref dimension."""
    x = tle.dsa.alloc((8, 8), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((8, 8), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x, dist="NORM")
        tle.vstore(o, v, dist="NORM_B32")


@triton.jit
def kernel_rank2_masked_dist_store(X):
    """A mask on a rank-2 dist-hinted store must be flattened for the AVE op."""
    x = tle.dsa.alloc((8, 8), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((8, 8), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        m = tl.reshape(tl.arange(0, 64) < 32, (8, 8))
        tle.vstore(o, v, mask=m, dist="NORM_B32")


@triton.jit
def kernel_rank2_gather(X):
    x = tle.dsa.alloc((8, 8), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((8, 8), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x, tl.arange(0, 64))
        tle.vstore(o, v)


@triton.jit
def kernel_rank2_scatter(X):
    x = tle.dsa.alloc((8, 8), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((8, 8), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(o, v, tl.arange(0, 64))


@triton.jit
def kernel_index_and_dist_load(X):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x, tl.arange(0, 64), dist="NORM")
        tle.vstore(x, v)


@triton.jit
def kernel_index_and_dist_store(X):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(x, v, tl.arange(0, 64), dist="NORM_B32")


@triton.jit
def kernel_strided_load(X):
    src = tle.dsa.alloc((8, 64), tl.float32, tle.dsa.ascend.UB)
    dst = tle.dsa.alloc((8, 8), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        # Stride 8 elements = 32 bytes, so V4 alignment passes and the
        # non-contiguous load diagnostic is exercised.
        t = tle.dsa.subview(src, (0, 0), (8, 8), (1, 8))
        v = tle.vload(t)
        tle.vstore(dst, v)


@triton.jit
def kernel_brc_tiny_tile(X):
    """BRC reads one element, so a one-element allocation is enough."""
    x = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x, dist="BRC_B32")
        tle.vstore(o, v)



@triton.jit
def kernel_partial_reduce_rank2(X):
    """A partial reduction on a rank-N tile is rejected, not lowered as a full one."""
    x = tle.dsa.alloc((8, 8), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((8, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        r = tl.max(v, axis=0)
        tle.vstore(o, r)


@triton.jit
def kernel_scalar_after_reduce(X):
    """Entry-block scalar arithmetic must see the rewritten reduction result."""
    x = tle.dsa.alloc((64, ), tl.int32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, ), tl.int32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        s = tl.sum(v, axis=0)
        tle.vstore(o, s + 1)



@triton.jit
def kernel_subview_after_loop(X, O, N):
    """A dynamic subview offset from a loop result must be remapped in place."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        idx = N
        for _ in range(N):
            idx = idx + 1
        t = tle.dsa.subview(x, (idx, ), (64, ), (1, ))
        v = tle.vload(t)
        tle.vstore(o, v)


@triton.jit
def kernel_scalar_after_loop(X, N):
    """Entry-block scalar arithmetic after a loop must use the rebuilt loop result."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        count = N
        for _ in range(N):
            count = count + 1
        count2 = count + 1
        tle.vstore(x, v, mask=tl.arange(0, 64) < count2)


@triton.jit
def kernel_dist_dtype_mismatch(X):
    """A NORM_B8 store hint on an f32 tile must be rejected before AVE emission."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(o, v, dist="NORM_B8")


@triton.jit
def kernel_brc64_mismatch(X):
    """BRC_B64 needs 64-bit elements; f32 must not be accepted as 32 readable bits."""
    x = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x, dist="BRC_B64")
        tle.vstore(o, v)


@triton.jit
def kernel_strided_dist_store(X):
    """A dist-hinted AVE store cannot follow a strided tile layout."""
    x = tle.dsa.alloc((8, 8), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((8, 16), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        out = tle.dsa.subview(o, (0, 0), (8, 8), (1, 1))
        tle.vstore(out, v, dist="NORM_B32")


@triton.jit
def kernel_ontept_scalar(X):
    """The shipped ONEPT form is a scalar into a one-element tile."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        s = tl.max(v, axis=0)
        tle.vstore(o, s, dist="ONEPT_B32")



@triton.jit
def kernel_v4_misaligned_offset(X):
    """A static subview offset that breaks 32-byte base alignment is rejected."""
    src = tle.dsa.alloc((128, ), tl.float32, tle.dsa.ascend.UB)
    dst = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        t = tle.dsa.subview(src, (1, ), (64, ), (1, ))
        v = tle.vload(t)
        tle.vstore(dst, v)


@triton.jit
def kernel_v4_aligned_offset(X):
    """An 8-element f32 offset is 32-byte aligned and remains legal."""
    src = tle.dsa.alloc((128, ), tl.float32, tle.dsa.ascend.UB)
    dst = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        t = tle.dsa.subview(src, (8, ), (64, ), (1, ))
        v = tle.vload(t)
        tle.vstore(dst, v)


@triton.jit
def kernel_v4_bad_stride(X):
    """A non-unit stride not a multiple of the 32-byte block is rejected."""
    src = tle.dsa.alloc((128, ), tl.float32, tle.dsa.ascend.UB)
    dst = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        t = tle.dsa.subview(src, (0, ), (64, ), (2, ))
        v = tle.vload(t)
        tle.vstore(dst, v)


@triton.jit
def kernel_strided_gather(X):
    """Gather on a rank-1 strided subview cannot use linear index offsets."""
    src = tle.dsa.alloc((512, ), tl.float32, tle.dsa.ascend.UB)
    dst = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        t = tle.dsa.subview(src, (0, ), (64, ), (8, ))
        idx = tl.arange(0, 64)
        v = tle.vload(t, idx)
        tle.vstore(dst, v)


@triton.jit
def kernel_strided_scatter(X):
    """Scatter on a rank-1 strided subview cannot use linear index offsets."""
    src = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    dst = tle.dsa.alloc((512, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(src)
        out = tle.dsa.subview(dst, (0, ), (64, ), (8, ))
        idx = tl.arange(0, 64)
        tle.vstore(out, v, idx)


@triton.jit
def kernel_dist_unsupported_store(X):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(o, v, dist="PK_B32")


@triton.jit
def kernel_dist_bad_block_shape(X):
    x = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x, dist="BLK")
        tle.vstore(o, v)



@triton.jit
def kernel_reduce_mul(X):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(o, tl.reduce(v, 0, _combine_mul))


@triton.jit
def kernel_reduce_and(X):
    x = tle.dsa.alloc((64, ), tl.int32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, ), tl.int32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(o, tl.reduce(v, 0, _combine_and))


@triton.jit
def kernel_reduce_or(X):
    x = tle.dsa.alloc((64, ), tl.int32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, ), tl.int32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(o, tl.reduce(v, 0, _combine_or))


@triton.jit
def kernel_reduce_xor(X):
    x = tle.dsa.alloc((64, ), tl.int32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, ), tl.int32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(o, tl.xor_sum(v, axis=0))


@triton.jit
def kernel_int_reduce_max_min(X):
    x = tle.dsa.alloc((64, ), tl.int32, tle.dsa.ascend.UB)
    o1 = tle.dsa.alloc((1, ), tl.int32, tle.dsa.ascend.UB)
    o2 = tle.dsa.alloc((1, ), tl.int32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(o1, tl.max(v, axis=0))
        tle.vstore(o2, tl.min(v, axis=0))


@triton.jit
def kernel_int_max_min(X):
    x = tle.dsa.alloc((64, ), tl.int32, tle.dsa.ascend.UB)
    y = tle.dsa.alloc((64, ), tl.int32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        a = tle.vload(x)
        b = tle.vload(y)
        tle.vstore(x, tl.maximum(a, b))
        tle.vstore(y, tl.minimum(a, b))


@triton.jit
def kernel_float_max_default(X):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    y = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        a = tle.vload(x)
        b = tle.vload(y)
        tle.vstore(x, tl.maximum(a, b))


@triton.jit
def kernel_float_max_propagate(X):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    y = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        a = tle.vload(x)
        b = tle.vload(y)
        tle.vstore(x, tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL))


@triton.jit
def kernel_rank2_ontept_scalar(X):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, 1), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        s = tl.max(v, axis=0)
        tle.vstore(o, s, dist="ONEPT_B32")



@triton.jit
def kernel_v4b_small_alloc(X):
    """A sub-register subview load still needs one readable register behind it."""
    src = tle.dsa.alloc((32, ), tl.float32, tle.dsa.ascend.UB)
    dst = tle.dsa.alloc((16, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        t = tle.dsa.subview(src, (0, ), (16, ), (1, ))
        v = tle.vload(t)
        tle.vstore(dst, v)


@triton.jit
def kernel_v4b_oob_full_tile(X):
    """A full-register subview past the root end would read out of bounds."""
    src = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    dst = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        t = tle.dsa.subview(src, (8, ), (64, ), (1, ))
        v = tle.vload(t)
        tle.vstore(dst, v)


@triton.jit
def kernel_v4b_tail_subview(X):
    """A non-zero static subview offset must account for the remaining UB."""
    src = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    dst = tle.dsa.alloc((32, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        t = tle.dsa.subview(src, (32, ), (32, ), (1, ))
        v = tle.vload(t)
        tle.vstore(dst, v)


@triton.jit
def kernel_broadcast_brc(X):
    """BRC one-element load followed by tl.broadcast_to."""
    s = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        a = tle.vload(s, dist="BRC_B32")
        b = tl.broadcast_to(a, (64, ))
        tle.vstore(o, b)


@triton.jit
def kernel_broadcast_rank2(X):
    """Rank-2 implicit broadcasting [8,8] + [1,8]."""
    x = tle.dsa.alloc((8, 8), tl.float32, tle.dsa.ascend.UB)
    y = tle.dsa.alloc((8, 8), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((8, 8), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        a = tle.vload(x)
        b = tle.vload(tle.dsa.subview(y, (0, 0), (1, 8), (1, 1)))
        tle.vstore(o, a + b)


@triton.jit
def kernel_float_scalar_after_reduce(X):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(o, tl.sum(v, axis=0) * 2.0)


@triton.jit
def kernel_scalar_cast_after_reduce(X):
    x = tle.dsa.alloc((64, ), tl.int32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        s = tl.sum(v, axis=0)
        tle.vstore(o, s.to(tl.float32))



@triton.jit
def kernel_hoisted_const_broadcast(X):
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        a = tl.full((1, ), 2.0, tl.float32)
        tle.vstore(o, tl.broadcast_to(a, (64, )))


@triton.jit
def kernel_hoisted_const_reduce(X):
    o = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        a = tl.full((64, ), 2.0, tl.float32)
        tle.vstore(o, tl.sum(a, axis=0))


@triton.jit
def kernel_hoisted_const_join(X):
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        a = tl.full((32, ), 2.0, tl.float32)
        b = tl.full((32, ), 3.0, tl.float32)
        tle.vstore(o, tl.interleave(a, b))


@triton.jit
def kernel_hoisted_const_gather_index(X):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        idx = tl.full((64, ), 1, tl.int32)
        v = tle.vload(x, idx)
        tle.vstore(o, v)


@triton.jit
def kernel_hoisted_const_mask(X):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        m = tl.full((64, ), True, tl.int1)
        tle.vstore(x, v, mask=m)


@triton.jit
def kernel_const_loop_zero_trip(X):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        acc = tle.vload(x)
        tle.vstore(x, acc)
        for _ in tl.range(0, 0, num_stages=2):
            tle.vstore(o, tle.vload(x))
        w = tle.vload(x)
        tle.vstore(o, w)


@triton.jit
def kernel_const_loop_one_trip(X):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        acc = tle.vload(x)
        tle.vstore(x, acc)
        for _ in tl.range(0, 1, num_stages=2):
            tle.vstore(o, tle.vload(x))
        w = tle.vload(x)
        tle.vstore(o, w)


@triton.jit
def kernel_const_loop_body_store_load_after(X):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        acc = tle.vload(x)
        tle.vstore(x, acc)
        for _ in tl.range(0, 1, num_stages=2):
            tle.vstore(x, acc)
        w = tle.vload(x)
        tle.vstore(o, w)


@triton.jit
def kernel_const_loop_store_before_load_inside(X):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        acc = tle.vload(x)
        tle.vstore(x, acc)
        for _ in tl.range(0, 1, num_stages=2):
            w = tle.vload(x)
            tle.vstore(o, w)


@triton.jit
def kernel_predicate_loadstore_256(X):
    """Predicate tiles round-trip through direct pld/pst with pb8 density."""
    m = tle.dsa.alloc((256, ), tl.int1, tle.dsa.ascend.UB)
    with tle.scope.simd():
        p = tle.vload(m)
        tle.vstore(m, p)


@triton.jit
def kernel_predicate_widths(X):
    """Lane count picks the predicate density: 64 -> pb32, 128 -> pb16."""
    a = tle.dsa.alloc((256, ), tl.int1, tle.dsa.ascend.UB)
    b = tle.dsa.alloc((256, ), tl.int1, tle.dsa.ascend.UB)
    with tle.scope.simd():
        a64 = tle.dsa.subview(a, (0, ), (64, ), (1, ))
        p64 = tle.vload(a64)
        tle.vstore(a64, p64)
        b128 = tle.dsa.subview(b, (0, ), (128, ), (1, ))
        p128 = tle.vload(b128, dist="US")
        tle.vstore(b128, p128)


@triton.jit
def kernel_predicate_ds_offset(X):
    """DS predicate loads read 64 bytes; a 32-byte-offset subview is valid in a 96-byte root."""
    m = tle.dsa.alloc((768, ), tl.int1, tle.dsa.ascend.UB)
    with tle.scope.simd():
        sub = tle.dsa.subview(m, (256, ), (256, ), (1, ))
        p = tle.vload(sub, dist="DS")
        tle.vstore(sub, p, dist="NORM_B8")


@triton.jit
def kernel_predicate_mask_use(X):
    """A predicate tile loaded from UB can be consumed as a masked-store mask."""
    m = tle.dsa.alloc((256, ), tl.int1, tle.dsa.ascend.UB)
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        p = tle.vload(tle.dsa.subview(m, (0, ), (64, ), (1, )))
        v = tle.vload(x)
        tle.vstore(x, v, mask=p)


@triton.jit
def kernel_predicate_small_alloc(X):
    """A 64-bit predicate tile in an 8-byte allocation is too small for a 32-byte pld."""
    m = tle.dsa.alloc((64, ), tl.int1, tle.dsa.ascend.UB)
    with tle.scope.simd():
        p = tle.vload(m)
        tle.vstore(m, p)


@triton.jit
def kernel_predicate_misaligned_subview(X):
    m = tle.dsa.alloc((512, ), tl.int1, tle.dsa.ascend.UB)
    with tle.scope.simd():
        sub = tle.dsa.subview(m, (64, ), (256, ), (1, ))
        p = tle.vload(sub)
        tle.vstore(sub, p)


@triton.jit
def kernel_predicate_bad_width(X):
    m = tle.dsa.alloc((32, ), tl.int1, tle.dsa.ascend.UB)
    with tle.scope.simd():
        p = tle.vload(m)
        tle.vstore(m, p)


@triton.jit
def kernel_predicate_load_index(X):
    m = tle.dsa.alloc((256, ), tl.int1, tle.dsa.ascend.UB)
    with tle.scope.simd():
        idx = tl.arange(0, 256)
        p = tle.vload(m, idx)
        tle.vstore(m, p)


@triton.jit
def kernel_predicate_bad_load_dist(X):
    m = tle.dsa.alloc((256, ), tl.int1, tle.dsa.ascend.UB)
    with tle.scope.simd():
        p = tle.vload(m, dist="BRC_B32")
        tle.vstore(m, p)


@triton.jit
def kernel_predicate_store_mask(X):
    m = tle.dsa.alloc((256, ), tl.int1, tle.dsa.ascend.UB)
    with tle.scope.simd():
        p = tle.vload(m)
        tle.vstore(m, p, mask=p)


@triton.jit
def kernel_predicate_bad_store_dist(X):
    m = tle.dsa.alloc((256, ), tl.int1, tle.dsa.ascend.UB)
    with tle.scope.simd():
        p = tle.vload(m)
        tle.vstore(m, p, dist="ONEPT_B8")


@triton.jit
def kernel_nested_inlined_call(X, N):
    """A callee loop that calls another helper must inline inside the loop."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        scale = _loop_callee(N)
        tle.vstore(x, v + scale)


@triton.jit
def _simd_helper(x, y):
    v = tle.vload(x)
    tle.vstore(y, v * 2.0)


@triton.jit
def kernel_helper_in_simd_scope(X):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    y = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        _simd_helper(x, y)


@triton.jit
def kernel_reduce_multi_op(X):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        v = tle.vload(x)
        tle.vstore(o, tl.reduce(v, 0, _combine_add_extra))


@triton.jit
def kernel_unsupported(X, O):
    """An op outside the register whitelist must be rejected, not miscompiled."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with tle.scope.simd():
        tle.vstore(x, tl.sin(tle.vload(x)))


# ============== Tests ==============


def test_lowering_rewrites_the_register_chain():
    """The region ends up as vector ops: the hardware minimum for add+mul+cast."""
    mlir = compile_and_lower(kernel_add_mul, {"X": "*fp32", "Y": "*fp32", "O": "*bf16"})
    # The boundary ops became transfer ops, the arithmetic stayed elementwise.
    assert mlir.count("vector.transfer_read") == 2
    assert mlir.count("vector.transfer_write") == 1
    assert "arith.addf" in mlir
    assert "arith.mulf" in mlir
    assert "arith.truncf" in mlir
    # Register types, not tensor types.
    assert "vector<64xf32>" in mlir
    assert "vector<64xbf16>" in mlir
    assert "tensor<64xf32>" not in mlir
    # Nothing of the frontend's boundary survives.
    assert "tile.vload" not in mlir
    assert "tile.vstore" not in mlir
    # The scope is outlined as a SIMD vector function.
    for attr in ("outline", "hivm.vector_function", "hivm.vf_mode", "SIMD"):
        assert attr in mlir


def test_lowering_inserts_store_load_barrier():
    """A store then a load of one buffer is ordered explicitly."""
    mlir = compile_and_lower(kernel_store_then_load, {"X": "*fp32", "O": "*fp32"})
    assert "ave.hir.membar" in mlir
    # VST_VLD is membar kind 1 in the AVE encoding.
    assert "arith.constant 1 : i32" in mlir
    # The barrier must sit between the write and the read it orders.
    body = mlir[mlir.index("vector.transfer_write"):]
    assert body.index("ave.hir.membar") < body.index("vector.transfer_read")


def test_lowering_materializes_hoisted_constants():
    """A tensor constant hoisted to the function entry still reaches the register."""
    mlir = compile_and_lower(kernel_scalar_literal, {"X": "*fp32", "O": "*fp32"})
    assert "arith.mulf" in mlir
    assert "vector<64xf32>" in mlir
    # The constant is rebuilt as a register value inside the region.
    assert "dense<2.000000e+00> : vector<64xf32>" in mlir


def test_lowering_math_ops():
    """math.* with an AVE lowering stays elementwise on the register."""
    mlir = compile_and_lower(kernel_math, {"X": "*fp32"})
    assert "math.sqrt" in mlir
    assert "vector<64xf32>" in mlir
    assert "tensor<64xf32>" not in mlir


def test_lowering_loop_carried_register():
    """A loop-carried accumulator becomes an scf.for with vector iter_args."""
    mlir = compile_and_lower(kernel_loop_accumulate, {"X": "*fp32", "N": "i32"})
    assert "scf.for" in mlir
    assert "iter_args" in mlir
    # The carried value is a register, not a tensor.
    assert "vector<64xf32>" in mlir
    assert "tensor<64xf32>" not in mlir
    assert "vector.transfer_read" in mlir


def test_lowering_rank2_elementwise():
    """A rank-2 tile is shape-cast to the flat register for the arithmetic."""
    mlir = compile_and_lower(kernel_rank2_elementwise, {"X": "*fp32"})
    # The boundary keeps the tile's rank, the arithmetic is flat.
    assert "vector.transfer_read" in mlir
    assert "vector<8x8xf32>" in mlir
    assert "vector<64xf32>" in mlir
    assert "vector.shape_cast" in mlir
    assert "arith.addf" in mlir
    assert "tensor<" not in mlir


def test_lowering_strided_store():
    """The strided store keeps the memref strides the vsstb gate needs."""
    mlir = compile_and_lower(kernel_strided_store, {"X": "*fp8e5"})
    assert mlir.count("vector.transfer_write") == 1
    # Row stride 64 over a [8, 32] slice: not contiguous, 8 rows, one block wide.
    assert "strided<[64, 1]" in mlir
    # A copy with no arithmetic keeps the tile's rank: the flat form only
    # appears when something has to happen between the boundary ops, and the
    # shape-cast pair folds away otherwise.
    assert "vector<8x32xf8E5M2>" in mlir
    assert "tile.vstore" not in mlir


def test_lowering_masked_store():
    """The mask becomes a real transfer_write operand."""
    mlir = compile_and_lower(kernel_masked_store, {"X": "*fp32", "N": "i32"})
    write = [line for line in mlir.splitlines() if "vector.transfer_write" in line]
    assert len(write) == 1
    # The mask is an operand of the transfer ("tile[indices], mask"), so inactive
    # lanes are not written; its type is the comparison's predicate vector.
    # (The transfer's own verifier checks that the mask is an i1 vector of the
    # right lane count, and compile_and_lower asserts the module verifies.)
    assert "], %" in write[0]
    assert "arith.cmpi " in mlir
    # The lane index is a constant vector and the bound is a broadcast scalar.
    assert "dense<[0, 1, 2" in mlir
    assert "vector.broadcast" in mlir
    assert "arith.cmpi" in mlir


def test_lowering_reduce_to_scalar():
    """A reduction changes the lane count, so it is a real translation."""
    mlir = compile_and_lower(kernel_reduce_max, {"X": "*fp32"})
    # tl.max's outlined helper is inlined so the reduce is visible.
    assert "tt.call" not in mlir
    assert "vector.reduction <maxnumf>" in mlir
    # The scalar result is broadcast into the one-lane store, which is ONEPT
    # downstream (a one-element transfer).
    assert "vector.broadcast" in mlir
    assert "vector<1xf32>" in mlir
    assert "tensor<" not in mlir


def test_lowering_reduce_sum_kind():
    """The combining kind comes from the reduction's combiner op."""
    mlir = compile_and_lower(kernel_reduce_sum, {"X": "*fp32"})
    assert "vector.reduction <add>" in mlir


def test_lowering_interleave():
    """Interleaving two registers is one vector op, not a data movement."""
    mlir = compile_and_lower(kernel_interleave, {"X": "*fp32"})
    assert "vector.interleave" in mlir
    assert "tt.join" not in mlir
    assert "vector<64xf32>" in mlir


def test_lowering_split():
    """Splitting a register deinterleaves it; the reshape costs nothing."""
    mlir = compile_and_lower(kernel_split, {"X": "*fp32"})
    assert "vector.deinterleave" in mlir
    assert "tt.split" not in mlir
    assert "tt.reshape" not in mlir


def test_lowering_gather():
    """An indexed read becomes a vector.gather with a zero passthrough."""
    mlir = compile_and_lower(kernel_gather, {"X": "*fp32", "N": "i32"})
    assert "vector.gather" in mlir
    assert "vector.transfer_read" not in mlir
    # The passthrough must be a zero splat: the AVE gather lowering rejects a
    # select, so a non-zero passthrough would need an explicit vsel.
    assert "dense<0.000000e+00> : vector<64xf32>" in mlir


def test_lowering_dist_hint_forces_ave_op():
    """A hint bypasses the classifier and fixes the AVE pattern."""
    mlir = compile_and_lower(kernel_dist_hint, {"X": "*fp32"})
    assert "ave.hir.vload <NORM>" in mlir
    assert "ave.hir.masked_store <NORM_B32>" in mlir
    # The hint path builds the AVE ops directly, not transfer ops.
    assert mlir.count("vector.transfer_read") == 0
    assert mlir.count("vector.transfer_write") == 0


def test_lowering_subreg_tile_bounds(capfd):
    """A sub-register tile whose allocation is too small is rejected.

    The load reads a whole register, so a 128-byte allocation behind a 32-lane
    tile would read past its end. The diagnostic goes to stderr.
    """
    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_subreg_tile_too_small, {"X": "*fp32"})
    assert "readable bits remain" in capfd.readouterr().err


def test_lowering_scatter():
    """An indexed store lowers to the AVE scatter (vector.scatter has no pattern)."""
    mlir = compile_and_lower(kernel_scatter, {"X": "*fp32"})
    assert "ave.hir.vscatter" in mlir
    assert "vector.transfer_write" not in mlir
    assert "vector.scatter" not in mlir



def test_lowering_store_only_loop():
    """A loop with no tensor iter_args lowers instead of being rejected."""
    mlir = compile_and_lower(kernel_store_only_loop, {"X": "*fp32", "N": "i32"})
    assert "scf.for" in mlir
    assert "iter_args" not in mlir
    assert "tile.vload" not in mlir and "tile.vstore" not in mlir



def test_lowering_loop_preserves_attributes():
    mlir = compile_and_lower(kernel_loop_attribute, {"X": "*fp32", "O": "*fp32", "N": "i32"})
    assert "scf.for" in mlir
    assert "tt.num_stages = 2" in mlir



def test_lowering_nested_subviews():
    mlir = compile_and_lower(kernel_nested_subview, {"X": "*fp32"})
    assert mlir.count("memref.subview") == 2
    assert "unrealized_conversion_cast" not in mlir
    assert "vector.transfer_read" in mlir


def test_lowering_subview_in_loop():
    """A subview in a rebuilt loop body is cloned and remapped, not left dangling."""
    mlir = compile_and_lower(kernel_subview_in_loop, {"X": "*fp32", "O": "*fp32", "N": "i32"})
    assert "scf.for" in mlir
    assert "memref.subview" in mlir
    assert "tensor<" not in mlir


def test_lowering_scalar_loop_carried():
    """A scalar loop-carried value is remapped to the rebuilt loop's result."""
    mlir = compile_and_lower(kernel_scalar_loop_carried, {"X": "*fp32", "N": "i32"})
    assert "scf.for" in mlir
    assert "iter_args" in mlir
    assert "vector<64xf32>" in mlir
    assert "tensor<" not in mlir


def test_lowering_barrier_for_dist_store_then_load():
    mlir = compile_and_lower(kernel_dist_store_then_load, {"X": "*fp32", "O": "*fp32"})
    start = mlir.index("ave.hir.masked_store <NORM_B32>")
    barrier = mlir.index("ave.hir.membar", start)
    load = mlir.index("vector.transfer_read", barrier)
    assert start < barrier < load


def test_lowering_barrier_for_scatter_then_load():
    mlir = compile_and_lower(kernel_scatter_then_load, {"X": "*fp32", "O": "*fp32"})
    start = mlir.index("ave.hir.vscatter")
    barrier = mlir.index("ave.hir.membar", start)
    load = mlir.index("vector.transfer_read", barrier)
    assert start < barrier < load


def test_lowering_barrier_store_before_loop():
    mlir = compile_and_lower(kernel_store_before_loop, {"X": "*fp32", "O": "*fp32", "N": "i32"})
    loop = mlir.index("scf.for")
    body = mlir[loop:]
    assert "ave.hir.membar" in body
    assert body.index("ave.hir.membar") < body.index("vector.transfer_read")


def test_lowering_barrier_loop_backedge():
    mlir = compile_and_lower(kernel_loop_backedge, {"X": "*fp32", "O": "*fp32", "N": "i32"})
    loop = mlir.index("scf.for")
    body = mlir[loop:]
    assert "ave.hir.membar" in body
    assert body.index("ave.hir.membar") < body.index("vector.transfer_read")


def test_lowering_barrier_loop_store_then_load_after():
    mlir = compile_and_lower(kernel_loop_store_then_load_after,
                             {"X": "*fp32", "O": "*fp32", "N": "i32"})
    o_write = mlir.rindex("vector.transfer_write")
    after_read = mlir.rindex("vector.transfer_read", 0, o_write)
    barrier = mlir.rindex("ave.hir.membar", 0, after_read)
    assert mlir.index("scf.for") < barrier < after_read < o_write


def test_lowering_rank2_dist_indices():
    mlir = compile_and_lower(kernel_rank2_dist, {"X": "*fp32"})
    assert "ave.hir.vload <NORM>" in mlir
    assert "ave.hir.masked_store <NORM_B32>" in mlir
    # Each AVE op takes one index per memref dimension.
    import re
    assert re.search(r"ave\.hir\.vload <NORM> %x\[[^,\]]+, [^\]]+\]", mlir)
    assert re.search(r"ave\.hir\.masked_store <NORM_B32> %o\[[^,\]]+, [^\]]+\]", mlir)


def test_lowering_rank2_masked_dist_store():
    mlir = compile_and_lower(kernel_rank2_masked_dist_store, {"X": "*fp32"})
    assert "ave.hir.masked_store <NORM_B32>" in mlir
    assert "vector<64xi1>" in mlir
    assert "vector<8x8xi1>" not in mlir


def test_lowering_rejects_rank2_indexed_ops():
    for kernel in (kernel_rank2_gather, kernel_rank2_scatter):
        with pytest.raises(Exception, match="rank-1 tile"):
            compile_and_lower(kernel, {"X": "*fp32"})


def test_lowering_rejects_index_with_dist():
    for kernel in (kernel_index_and_dist_load, kernel_index_and_dist_store):
        with pytest.raises(Exception, match="cannot combine index with dist"):
            compile_and_lower(kernel, {"X": "*fp32"})


def test_lowering_rejects_strided_load(capfd):
    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_strided_load, {"X": "*fp32"})
    assert "strided tile loads are not supported" in capfd.readouterr().err


def test_lowering_brc_small_read_extent():
    """A BRC hint only reads one element, so a tiny tile is not rejected."""
    mlir = compile_and_lower(kernel_brc_tiny_tile, {"X": "*fp32"})
    assert "ave.hir.vload <BRC_B32>" in mlir



def test_lowering_rejects_partial_reduce(capfd):
    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_partial_reduce_rank2, {"X": "*fp32"})
    assert "partial reductions are not implemented" in capfd.readouterr().err


def test_lowering_scalar_after_reduce():
    mlir = compile_and_lower(kernel_scalar_after_reduce, {"X": "*fp32"})
    assert "vector.reduction" in mlir
    assert "arith.addi" in mlir
    assert "tile.vstore" not in mlir



def test_lowering_subview_after_loop():
    mlir = compile_and_lower(kernel_subview_after_loop,
                             {"X": "*fp32", "O": "*fp32", "N": "i32"})
    assert "scf.for" in mlir
    assert "memref.subview" in mlir
    assert "vector.transfer_read" in mlir


def test_lowering_scalar_after_loop():
    mlir = compile_and_lower(kernel_scalar_after_loop, {"X": "*fp32", "N": "i32"})
    assert "scf.for" in mlir
    assert "tensor<" not in mlir


def test_lowering_rejects_dist_dtype_mismatch(capfd):
    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_dist_dtype_mismatch, {"X": "*fp32"})
    assert "requires 8-bit elements" in capfd.readouterr().err


def test_lowering_rejects_brc64_on_f32(capfd):
    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_brc64_mismatch, {"X": "*fp32"})
    assert "requires 64-bit elements" in capfd.readouterr().err


def test_lowering_rejects_strided_dist_store(capfd):
    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_strided_dist_store, {"X": "*fp32"})
    assert "dist-hinted stores are not supported on strided tiles" in capfd.readouterr().err


def test_lowering_ontept_scalar_store():
    mlir = compile_and_lower(kernel_ontept_scalar, {"X": "*fp32"})
    assert "ave.hir.masked_store <ONEPT_B32>" in mlir
    assert "vector<1xf32>" in mlir



def test_lowering_rejects_v4_misaligned_offset(capfd):
    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_v4_misaligned_offset, {"X": "*fp32"})
    err = capfd.readouterr().err
    assert "not 32-byte aligned (rule V4)" in err


def test_lowering_accepts_v4_aligned_offset():
    mlir = compile_and_lower(kernel_v4_aligned_offset, {"X": "*fp32"})
    assert "vector.transfer_read" in mlir


def test_lowering_rejects_v4_bad_stride(capfd):
    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_v4_bad_stride, {"X": "*fp32"})
    assert "not a multiple of 32 bytes (rule V4)" in capfd.readouterr().err


def test_lowering_rejects_strided_gather(capfd):
    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_strided_gather, {"X": "*fp32"})
    assert "indexed load (gather) on a strided tile" in capfd.readouterr().err


def test_lowering_rejects_strided_scatter(capfd):
    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_strided_scatter, {"X": "*fp32"})
    assert "indexed store (scatter) on a strided tile" in capfd.readouterr().err


def test_lowering_rejects_unsupported_dist_hint(capfd):
    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_dist_unsupported_store, {"X": "*fp32"})
    assert "not supported by TLE's direct hint path" in capfd.readouterr().err


def test_lowering_rejects_bad_block_hint_shape(capfd):
    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_dist_bad_block_shape, {"X": "*fp32"})
    assert "whole number of 32-byte blocks" in capfd.readouterr().err



def test_lowering_rejects_unsupported_reduce_combiner(capfd):
    for kernel, sig in (
        (kernel_reduce_mul, {"X": "*fp32"}),
        (kernel_reduce_and, {"X": "*i32"}),
        (kernel_reduce_or, {"X": "*i32"}),
        (kernel_reduce_multi_op, {"X": "*fp32"}),
    ):
        with pytest.raises(RuntimeError):
            compile_and_lower(kernel, sig)
        assert "unsupported reduction" in capfd.readouterr().err


def test_lowering_reduce_xor_and_int_max_min():
    mlir = compile_and_lower(kernel_reduce_xor, {"X": "*i32"})
    assert "vector.reduction <xor>" in mlir

    mlir = compile_and_lower(kernel_int_reduce_max_min, {"X": "*i32"})
    assert "vector.reduction <maxsi>" in mlir
    assert "vector.reduction <minsi>" in mlir


def test_lowering_elementwise_integer_and_float_max_min(capfd):
    mlir = compile_and_lower(kernel_int_max_min, {"X": "*i32"})
    assert "arith.maxsi" in mlir
    assert "arith.minsi" in mlir

    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_float_max_default, {"X": "*fp32"})
    assert "maxnumf/minnumf is not supported" in capfd.readouterr().err

    mlir = compile_and_lower(kernel_float_max_propagate, {"X": "*fp32"})
    assert "arith.maximumf" in mlir


def test_lowering_rank2_one_element_ontept_scalar():
    mlir = compile_and_lower(kernel_rank2_ontept_scalar, {"X": "*fp32"})
    assert "ave.hir.masked_store <ONEPT_B32>" in mlir
    assert "memref<1x1xf32" in mlir



def test_lowering_v4b_subregister_subviews(capfd):
    for kernel, sig in (
        (kernel_v4b_small_alloc, {"X": "*fp32"}),
        (kernel_v4b_tail_subview, {"X": "*fp32"}),
    ):
        with pytest.raises(RuntimeError):
            compile_and_lower(kernel, sig)
        assert "readable bits remain" in capfd.readouterr().err


def test_lowering_broadcast_brc_and_rank2():
    mlir = compile_and_lower(kernel_broadcast_brc, {"X": "*fp32"})
    assert "ave.hir.vload <BRC_B32>" in mlir
    assert "vector.broadcast" in mlir
    assert "vector.transfer_write" in mlir

    mlir = compile_and_lower(kernel_broadcast_rank2, {"X": "*fp32"})
    assert "vector.broadcast" in mlir
    assert "vector<8x8xf32>" in mlir
    assert "vector<64xf32>" in mlir


def test_lowering_scalar_float_and_cast_after_reduce():
    mlir = compile_and_lower(kernel_float_scalar_after_reduce, {"X": "*fp32"})
    assert "vector.reduction <add>" in mlir
    assert "arith.mulf" in mlir

    mlir = compile_and_lower(kernel_scalar_cast_after_reduce, {"X": "*i32"})
    assert "arith.sitofp" in mlir



def test_lowering_materializes_hoisted_tensor_constants():
    mlir = compile_and_lower(kernel_hoisted_const_broadcast, {"X": "*fp32"})
    assert "vector<64xf32>" in mlir
    assert "vector.transfer_write" in mlir

    mlir = compile_and_lower(kernel_hoisted_const_reduce, {"X": "*fp32"})
    assert "vector.reduction <add>" in mlir

    mlir = compile_and_lower(kernel_hoisted_const_join, {"X": "*fp32"})
    assert "vector.interleave" in mlir

    mlir = compile_and_lower(kernel_hoisted_const_gather_index, {"X": "*fp32"})
    assert "vector.gather" in mlir

    mlir = compile_and_lower(kernel_hoisted_const_mask, {"X": "*fp32"})
    assert "vector.transfer_write" in mlir


def test_lowering_constant_loop_barriers():
    mlir = compile_and_lower_no_inliner(kernel_const_loop_zero_trip,
                                        {"X": "*fp32"})
    assert "scf.for" in mlir
    # Zero-trip is not proven to execute: the pre-loop write is not ordered by
    # a barrier that only runs inside the body, so both barriers remain.
    assert mlir.count("ave.hir.membar") == 2

    mlir = compile_and_lower_no_inliner(kernel_const_loop_one_trip,
                                        {"X": "*fp32"})
    assert "scf.for" in mlir
    # One-trip loop: the body barrier definitely runs, so no extra post-loop
    # barrier is needed for the store-before-loop/read-after-loop case.
    assert mlir.count("ave.hir.membar") == 1

    mlir = compile_and_lower_no_inliner(
        kernel_const_loop_body_store_load_after, {"X": "*fp32"})
    assert "scf.for" in mlir
    # The body writes the buffer, so the load after the loop needs a barrier.
    assert mlir.count("ave.hir.membar") == 1

    mlir = compile_and_lower_no_inliner(
        kernel_const_loop_store_before_load_inside, {"X": "*fp32"})
    assert "scf.for" in mlir
    # A store before the loop orders a load inside the body via a body barrier.
    assert mlir.count("ave.hir.membar") == 1


def test_tile_simd_dist_table_matches_flir_whitelists():
    root = pathlib.Path(__file__).resolve().parents[4]
    flir_src = (root / "third_party/flir/lib/Dialect/CommonIR/IR/CommonIROps.cpp").read_text()
    dist_src = (root / "third_party/ascend/lib/CommonIRToHIVM/TileSimdDist.cpp").read_text()

    def body(text, marker):
        start = text.index(marker)
        end = text.index("\n}\n", start)
        return text[start:end]

    def names(text, marker):
        return set(re.findall(r'"([A-Z][A-Za-z0-9_]*)"', body(text, marker)))

    load_table = set(re.findall(r'LOAD_DIST_(?:FULL|UNSUPPORTED)\("([^"]+)"', dist_src))
    store_table = set(re.findall(r'STORE_DIST_(?:FULL|UNSUPPORTED)\("([^"]+)"', dist_src))
    load_flir = names(flir_src, "static bool isKnownLoadDist")
    load_flir |= names(flir_src, "static bool isMultiResultLoadDist")
    store_flir = names(flir_src, "static bool isKnownStoreDist")
    assert load_table == load_flir
    assert store_table == store_flir


def test_lowering_predicate_tile_roundtrip():
    """Predicate tiles lower directly to ave.hir vload/masked_store with pb8."""
    mlir = compile_and_lower(kernel_predicate_loadstore_256, {"X": "*fp32"})
    assert "ave.hir.vload <NORM>" in mlir
    assert "ave.hir.masked_store <NORM_B8>" in mlir
    assert "functionType = #ave.func_dist_type<pb8>" in mlir
    assert "vector<256xi1>" in mlir
    assert "tensor<" not in mlir
    assert "vector.transfer_read" not in mlir
    assert "vector.transfer_write" not in mlir


def test_lowering_predicate_tile_widths_and_hints():
    """Lane count selects pb32/pb16 and US/DS map onto the plds mask dist."""
    mlir = compile_and_lower(kernel_predicate_widths, {"X": "*fp32"})
    assert "ave.hir.vload <NORM>" in mlir
    assert "ave.hir.vload <US>" in mlir
    assert "functionType = #ave.func_dist_type<pb32>" in mlir
    assert "functionType = #ave.func_dist_type<pb16>" in mlir
    assert "vector<64xi1>" in mlir
    assert "vector<128xi1>" in mlir

    mlir = compile_and_lower(kernel_predicate_ds_offset, {"X": "*fp32"})
    assert "ave.hir.vload <DS>" in mlir
    assert "functionType = #ave.func_dist_type<pb8>" in mlir
    assert "ave.hir.masked_store <NORM_B8>" in mlir
    assert "memref.subview" in mlir


def test_lowering_predicate_tile_as_mask():
    """A predicate tile loaded from UB feeds a normal masked store as a mask."""
    mlir = compile_and_lower(kernel_predicate_mask_use, {"X": "*fp32"})
    assert "ave.hir.vload <NORM>" in mlir
    assert "functionType = #ave.func_dist_type<pb32>" in mlir
    assert "vector.transfer_write" in mlir
    assert "tile.vload" not in mlir and "tile.vstore" not in mlir


def test_lowering_predicate_tile_validation(capfd):
    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_predicate_small_alloc, {"X": "*fp32"})
    err = capfd.readouterr().err
    assert "load needs 256 readable bits behind the tile base" in err
    assert "only 64 readable bits remain" in err

    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_predicate_misaligned_subview, {"X": "*fp32"})
    assert "not 32-byte aligned (rule V4)" in capfd.readouterr().err

    with pytest.raises(Exception, match="predicate tile must have 64, 128, or 256"):
        compile_and_lower(kernel_predicate_bad_width, {"X": "*fp32"})
    with pytest.raises(Exception, match="predicate tile takes no index"):
        compile_and_lower(kernel_predicate_load_index, {"X": "*fp32"})
    with pytest.raises(Exception, match="predicate tile only supports NORM, US, or DS"):
        compile_and_lower(kernel_predicate_bad_load_dist, {"X": "*fp32"})
    with pytest.raises(Exception, match="predicate tile is unmasked"):
        compile_and_lower(kernel_predicate_store_mask, {"X": "*fp32"})
    with pytest.raises(Exception, match="predicate tile only supports dist='NORM_B8'"):
        compile_and_lower(kernel_predicate_bad_store_dist, {"X": "*fp32"})


def test_lowering_scatter_hoisted_index():
    """A scatter index hoisted out of the SIMD scope still materializes."""
    for kernel in (kernel_scatter_hoisted_full, kernel_scatter_hoisted_arange):
        mlir = compile_and_lower(kernel, {"X": "*fp32"})
        assert "ave.hir.vscatter" in mlir
        assert "vector<64xf32>" in mlir
        assert "tensor<" not in mlir


def test_lowering_loop_materializes_hoisted_constants():
    """Loop-carried hoisted constants materialize for both init and yield."""
    for kernel in (kernel_loop_hoisted_constant_init,
                   kernel_loop_hoisted_constant_yield):
        mlir = compile_and_lower(kernel, {"X": "*fp32", "N": "i32"})
        assert "scf.for" in mlir
        assert "iter_args" in mlir
        assert "vector<64xf32>" in mlir
        assert "tensor<" not in mlir


def test_lowering_loop_carried_subview_types_and_barrier():
    """Loop-carried subviews use a common dynamic-offset type and alias roots."""
    mlir = compile_and_lower(kernel_loop_carried_subview,
                             {"X": "*fp32", "N": "i32"})
    assert "scf.for" in mlir
    assert "iter_args" in mlir
    assert "memref.subview" in mlir
    assert "offset: ?" in mlir
    assert "tensor<" not in mlir

    mlir = compile_and_lower(kernel_loop_carried_subview_barrier,
                             {"X": "*fp32", "N": "i32"})
    loop = mlir.index("scf.for")
    body = mlir[loop:]
    assert "ave.hir.membar" in body
    assert body.index("ave.hir.membar") < body.index("vector.transfer_read")


def test_lowering_loop_reassigned_subview_aliases():
    """A yielded subview of a new buffer must contribute to loop-carried aliases."""
    mlir = compile_and_lower(kernel_loop_reassigned_subview_barrier,
                             {"X": "*fp32", "N": "i32"})
    loop = mlir.index("scf.for")
    body = mlir[loop:]
    assert "ave.hir.membar" in body
    assert body.index("ave.hir.membar") < body.index("vector.transfer_read")
    last_read = mlir.rindex("vector.transfer_read")
    last_bar = mlir.rindex("ave.hir.membar", 0, last_read)
    assert loop < last_bar < last_read
    assert mlir.count("ave.hir.membar") >= 2


def test_lowering_nested_inlined_call_in_loop():
    """Inlining a callee walks its nested regions for further calls."""
    mlir = compile_and_lower(kernel_nested_inlined_call,
                             {"X": "*fp32", "N": "i32"})
    scope_body = mlir[mlir.index("scope.scope"):mlir.index("hivm.func_core_type")]
    assert "tt.call" not in scope_body
    assert "scf.for" in scope_body
    assert "arith.mulf" in scope_body
    assert "vector<64xf32>" in scope_body
    assert "tensor<" not in scope_body


def test_lowering_scalar_store_no_dead_broadcast():
    """Plain scalar ONEPT stores materialize only the tile-shaped broadcast."""
    mlir = compile_and_lower(kernel_reduce_max, {"X": "*fp32"})
    assert mlir.count("vector.broadcast") == 1
    mlir = compile_and_lower(kernel_ontept_scalar, {"X": "*fp32"})
    assert mlir.count("vector.broadcast") == 1


def test_lowering_rejects_oob_full_register_subview(capfd):
    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_v4b_oob_full_tile, {"X": "*fp32"})
    err = capfd.readouterr().err
    assert "out of bounds" in err
    assert "64-element allocation" in err


def test_full_ttir_to_linalg_pipeline_lowers_simd_once():
    mlir = compile_through_ttir_to_linalg(kernel_scalar_literal,
                                          {"X": "*fp32", "O": "*fp32"})
    assert "tle.simd.lowered" in mlir


def test_lowering_helper_inside_simd_scope():
    mlir = compile_and_lower(kernel_helper_in_simd_scope, {"X": "*fp32"})
    assert "vector.transfer_read" in mlir
    assert "vector.transfer_write" in mlir
    assert "tle.vload" not in mlir
    assert "tle.vstore" not in mlir


def test_lowering_rejects_unsupported_ops():
    """Anything outside the register whitelist is a compile error."""
    with pytest.raises(RuntimeError):
        compile_and_lower(kernel_unsupported, {"X": "*fp32", "O": "*fp32"})


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
