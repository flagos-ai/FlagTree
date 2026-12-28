#!/usr/bin/env python3
import os

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import pytest
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton.experimental.tle as tle
from triton.compiler.compiler import ASTSource
from triton.compiler.code_generator import ast_to_ttir
from triton.compiler.errors import CompilationError
from triton._C.libtriton import ir
from triton._C.libtriton import tle as tle_ir
from triton._C.libtriton.ascend import ir as ascend_ir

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
    # Read by the SIMD scope path only (tle.scope.simd()).
    compile_on_910_95 = True
    compile_mode = "simd"


def compile_kernel(kernel, signature, constants):
    """Helper to compile a kernel to MLIR.

    Loads the tile/TLE dialects too, so kernels that allocate UB buffers and use
    ``tle.vload``/``tle.vstore`` compile. The module is verified, which is what
    exercises the ``tile.vload``/``tile.vstore`` verifiers.
    """
    src = ASTSource(kernel, signature, constants)
    context = ir.context()
    ir.load_dialects(context)
    tle_ir.load_dialects(context)
    tle_ir.load_tile_dialects(context)
    ascend_ir.load_dialects(context)
    module = ast_to_ttir(kernel, src, context, Options(), {}, {})
    assert module.verify(), "generated TTIR is not legal"
    return str(module)


# ============== Kernel definitions ==============


@triton.jit
def kernel_nested_scope(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """Test nested scopes."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    with al.scope(core_mode="vector"):
        with al.scope(core_mode="vector"):
            with al.scope(core_mode="cube"):
                x = tl.load(x_ptr + i, mask=i < n)
                y = tl.load(y_ptr + i, mask=i < n)
                result = x + y
                tl.store(out_ptr + i, result, mask=i < n)


@triton.jit
def kernel_scope_escape(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """Test variable defined inside scope, used outside."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    with al.scope(core_mode="vector"):
        x = tl.load(x_ptr + i, mask=i < n)
    # Use x outside of the scope
    a = x + 1.0
    tl.store(out_ptr + i, a, mask=i < n)


@triton.jit
def kernel_scope_cube(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """Test cube core mode."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    with al.scope(core_mode="cube"):
        x = tl.load(x_ptr + i, mask=i < n)
        y = tl.load(y_ptr + i, mask=i < n)
        result = x + y
        tl.store(out_ptr + i, result, mask=i < n)


@triton.jit
def kernel_scope_vector(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """Test vector core mode."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    with al.scope(core_mode="vector"):
        x = tl.load(x_ptr + i, mask=i < n)
        y = tl.load(y_ptr + i, mask=i < n)
        result = x + y
        tl.store(out_ptr + i, result, mask=i < n)


@triton.jit
def kernel_scope_disable_auto_sync(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """Test disable auto sync."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    with al.scope(core_mode="vector", disable_auto_sync=True):
        x = tl.load(x_ptr + i, mask=i < n)
        y = tl.load(y_ptr + i, mask=i < n)
        result = x + y
        tl.store(out_ptr + i, result, mask=i < n)


@triton.jit
def kernel_scope_cube_attr(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """Test the attribute spelling: with al.scope.cube()."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    with al.scope.cube():
        x = tl.load(x_ptr + i, mask=i < n)
        y = tl.load(y_ptr + i, mask=i < n)
        result = x + y
        tl.store(out_ptr + i, result, mask=i < n)


@triton.jit
def kernel_scope_vector_attr(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """Test the attribute spelling: with al.scope.vector()."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    with al.scope.vector():
        x = tl.load(x_ptr + i, mask=i < n)
        y = tl.load(y_ptr + i, mask=i < n)
        result = x + y
        tl.store(out_ptr + i, result, mask=i < n)


@triton.jit
def kernel_scope_vector_attr_extra_attr(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """The attribute spelling composes with the other scope attributes."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    with al.scope.vector(disable_auto_sync=True):
        x = tl.load(x_ptr + i, mask=i < n)
        y = tl.load(y_ptr + i, mask=i < n)
        result = x + y
        tl.store(out_ptr + i, result, mask=i < n)


@triton.jit
def kernel_scope_positional_vector(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """Compatibility alias: with al.scope("vector")."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    with al.scope("vector"):
        x = tl.load(x_ptr + i, mask=i < n)
        y = tl.load(y_ptr + i, mask=i < n)
        result = x + y
        tl.store(out_ptr + i, result, mask=i < n)


@triton.jit
def kernel_scope_attr_conflict(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """Contradictory spellings must be rejected."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    with al.scope.cube(core_mode="vector"):
        x = tl.load(x_ptr + i, mask=i < n)
        tl.store(out_ptr + i, x, mask=i < n)


@triton.jit
def kernel_scope_simd(x_ptr, n, BLOCK: tl.constexpr):
    """SIMD is a mode on the same scope.scope op, not a dedicated op.

    The body is empty on purpose: this test pins the op and its attributes, not
    the AVE lowering (which needs tle.vload/vstore and a 950 target).
    """
    with al.scope.simd():
        pass


@triton.jit
def kernel_scope_simd_rebind(x_ptr, n, BLOCK: tl.constexpr):
    """A SIMD scope may not rebind an outer name (the outer value would vanish)."""
    x = tl.load(x_ptr + tl.arange(0, BLOCK), mask=tl.arange(0, BLOCK) < n)
    with al.scope.simd():
        x = x + 1.0
    tl.store(x_ptr + tl.arange(0, BLOCK), x, mask=tl.arange(0, BLOCK) < n)



@triton.jit
def kernel_scope_simd_positional_alias(x_ptr, n, BLOCK: tl.constexpr):
    """The call-form compatibility alias tle.scope("simd") still works."""
    with al.scope("simd"):
        pass


@triton.jit
def kernel_scope_simd_positional_bad(x_ptr, n, BLOCK: tl.constexpr):
    with al.scope.simd("simd"):
        pass


@triton.jit
def kernel_scope_multi_positional(x_ptr, n, BLOCK: tl.constexpr):
    with al.scope("vector", "cube"):
        pass


@triton.jit
def kernel_scope_bad_positional_value(x_ptr, n, BLOCK: tl.constexpr):
    with al.scope("bogus"):
        pass


@triton.jit
def kernel_scope_no_mode(x_ptr, n, BLOCK: tl.constexpr):
    with al.scope():
        pass


@triton.jit
def kernel_scope_bad_core_mode(x_ptr, n, BLOCK: tl.constexpr):
    with al.scope(core_mode="bogus"):
        pass



@triton.jit
def kernel_scope_simd_dintlv_hint(X, O):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with al.scope.simd():
        v = tle.vload(x, dist="DINTLV_B32")
        tle.vstore(o, v)


@triton.jit
def kernel_scope_simd_scalar_scatter(X, O):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    with al.scope.simd():
        v = tle.vload(x)
        s = tl.sum(v, axis=0)
        tle.vstore(o, s, tl.arange(0, 1))


@triton.jit
def kernel_scope_simd_f16_scatter(X, O):
    x = tle.dsa.alloc((128, ), tl.float16, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((128, ), tl.float16, tle.dsa.ascend.UB)
    with al.scope.simd():
        v = tle.vload(x)
        tle.vstore(o, v, tl.arange(0, 128).to(tl.int16))




@triton.jit
def kernel_scope_vf_mode_bypass(x_ptr, n, BLOCK: tl.constexpr):
    with al.scope(core_mode="vector", vf_mode="simd"):
        pass


@triton.jit
def kernel_scope_core_mode_simd(x_ptr, n, BLOCK: tl.constexpr):
    with al.scope(core_mode="simd"):
        pass


@triton.jit
def kernel_scope_simd_scalar_mask(X, O):
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((1, ), tl.float32, tle.dsa.ascend.UB)
    with al.scope.simd():
        v = tle.vload(x)
        s = tl.sum(v, axis=0)
        tle.vstore(o, s, mask=tl.arange(0, 1) < 1)


@triton.jit
def kernel_scope_simd_subvl_gather(X, O):
    x = tle.dsa.alloc((32, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((32, ), tl.float32, tle.dsa.ascend.UB)
    with al.scope.simd():
        v = tle.vload(x, tl.arange(0, 32))
        tle.vstore(o, v)



@triton.jit
def kernel_scope_simd_subvl_scatter(X, O):
    o = tle.dsa.alloc((32, ), tl.float32, tle.dsa.ascend.UB)
    with al.scope.simd():
        v = tl.arange(0, 32).to(tl.float32)
        tle.vstore(o, v, tl.arange(0, 32))


@triton.jit
def kernel_scope_simd_i8_gather(X, O):
    x = tle.dsa.alloc((256, ), tl.int8, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((256, ), tl.int8, tle.dsa.ascend.UB)
    with al.scope.simd():
        v = tle.vload(x, tl.arange(0, 256))
        tle.vstore(o, v)



@triton.jit
def kernel_scope_nested_non_simd_in_simd(x_ptr, n, BLOCK: tl.constexpr):
    with al.scope.simd():
        with al.scope.vector():
            pass


@triton.jit
def kernel_scope_zero_tile(X):
    x = tle.dsa.alloc((0, ), tl.float32, tle.dsa.ascend.UB)
    with al.scope.simd():
        tle.vstore(x, tle.vload(x))


@triton.jit
def kernel_scope_simd_vload(X, O, N: tl.constexpr):
    """The M1 shape: tile.vload -> tensor ops -> tile.vstore inside one scope.scope."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with al.scope.simd():
        v = tle.vload(x)
        tle.vstore(o, v * 2.0)


@triton.jit
def kernel_scope_simd_dist(X, O):
    """The optional dist hint reaches the boundary ops."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with al.scope.simd():
        v = tle.vload(x, dist="NORM")
        tle.vstore(o, v, dist="NORM_B32")



@triton.jit
def kernel_scope_simd_load_dist_on_store(X, O):
    """A load distribution is not a valid store hint."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with al.scope.simd():
        v = tle.vload(x)
        tle.vstore(o, v, dist="NORM")


@triton.jit
def kernel_scope_simd_store_dist_on_load(X, O):
    """A store distribution is not a valid load hint."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with al.scope.simd():
        v = tle.vload(x, dist="NORM_B32")
        tle.vstore(o, v)


@triton.jit
def kernel_scope_simd_too_wide(X, O):
    """A tile wider than one register is rejected."""
    x = tle.dsa.alloc((128, ), tl.float32, tle.dsa.ascend.UB)
    o = tle.dsa.alloc((128, ), tl.float32, tle.dsa.ascend.UB)
    with al.scope.simd():
        tle.vstore(o, tle.vload(x))


@triton.jit
def kernel_scope_simd_bad_dist(X, O):
    """An unknown dist hint is rejected by the verifier."""
    x = tle.dsa.alloc((64, ), tl.float32, tle.dsa.ascend.UB)
    with al.scope.simd():
        tle.vstore(x, tle.vload(x, dist="NOT_A_DIST"))


# ============== Pytest tests ==============


def test_nested_scope():
    """Test nested scopes compile successfully."""
    mlir = compile_kernel(kernel_nested_scope, {"x_ptr": "*fp32", "y_ptr": "*fp32", "out_ptr": "*fp32", "n": "i32"},
                          {"BLOCK": 256})
    assert "scope.scope" in mlir
    assert len(mlir) > 0


def test_scope_escape():
    """Test variable escaping from scope."""
    mlir = compile_kernel(kernel_scope_escape, {"x_ptr": "*fp32", "out_ptr": "*fp32", "n": "i32"}, {"BLOCK": 256})
    assert "scope.scope" in mlir
    assert len(mlir) > 0


def test_scope_cube_mode():
    """Test cube core mode generates correct attributes."""
    mlir = compile_kernel(kernel_scope_cube, {"x_ptr": "*fp32", "y_ptr": "*fp32", "out_ptr": "*fp32", "n": "i32"},
                          {"BLOCK": 256})
    assert "scope.scope" in mlir
    assert "hivm.tcore_type = #hivm.tcore_type<CUBE>" in mlir


def test_scope_vector_mode():
    """Test vector core mode generates correct attributes."""
    mlir = compile_kernel(kernel_scope_vector, {"x_ptr": "*fp32", "y_ptr": "*fp32", "out_ptr": "*fp32", "n": "i32"},
                          {"BLOCK": 256})
    assert "scope.scope" in mlir
    assert "hivm.tcore_type = #hivm.tcore_type<VECTOR>" in mlir


def test_scope_disable_auto_sync():
    """Test disable auto sync generates correct attributes."""
    mlir = compile_kernel(
        kernel_scope_disable_auto_sync,
        {"x_ptr": "*fp32", "y_ptr": "*fp32", "out_ptr": "*fp32", "n": "i32"},
        {"BLOCK": 256},
    )
    assert "scope.scope" in mlir
    # Check for disable auto sync attribute
    assert "hivm.disable_auto_sync" in mlir


SCOPE_SIG = {"x_ptr": "*fp32", "y_ptr": "*fp32", "out_ptr": "*fp32", "n": "i32"}


@pytest.mark.parametrize(
    "kernel, expected",
    [
        (kernel_scope_cube_attr, "CUBE"),
        (kernel_scope_vector_attr, "VECTOR"),
        (kernel_scope_vector_attr_extra_attr, "VECTOR"),
        (kernel_scope_positional_vector, "VECTOR"),
    ],
)
def test_scope_attribute_spelling(kernel, expected):
    """`scope.cube()` / `scope.vector()` match the keyword form's IR."""
    mlir = compile_kernel(kernel, SCOPE_SIG, {"BLOCK": 256})
    assert "scope.scope" in mlir
    assert f"hivm.tcore_type = #hivm.tcore_type<{expected}>" in mlir


def test_scope_attribute_spelling_matches_keyword_form():
    """The attribute spelling must produce the same core-type attribute."""
    attr_mlir = compile_kernel(kernel_scope_vector_attr, SCOPE_SIG, {"BLOCK": 256})
    keyword_mlir = compile_kernel(kernel_scope_vector, SCOPE_SIG, {"BLOCK": 256})
    marker = "hivm.tcore_type = #hivm.tcore_type<VECTOR>"
    assert marker in attr_mlir
    assert marker in keyword_mlir


def test_scope_attribute_spelling_extra_attr():
    """`scope.vector(disable_auto_sync=True)` keeps the other attributes."""
    mlir = compile_kernel(kernel_scope_vector_attr_extra_attr, SCOPE_SIG, {"BLOCK": 256})
    assert "hivm.disable_auto_sync" in mlir
    assert "hivm.tcore_type = #hivm.tcore_type<VECTOR>" in mlir


def test_scope_attribute_spelling_conflict_rejected():
    """`scope.cube(core_mode="vector")` is contradictory and must not compile."""
    with pytest.raises(CompilationError, match="conflicting scope modes"):
        compile_kernel(kernel_scope_attr_conflict, {"x_ptr": "*fp32", "out_ptr": "*fp32", "n": "i32"},
                       {"BLOCK": 256})


def test_scope_simd_is_the_same_op():
    """`scope.simd()` emits scope.scope marked vf_mode=SIMD, not a dedicated op."""
    mlir = compile_kernel(kernel_scope_simd, {"x_ptr": "*fp32", "n": "i32"}, {"BLOCK": 256})
    assert "scope.scope" in mlir
    assert "tile.simd_scope" not in mlir
    assert "hivm.vf_mode" in mlir
    assert "SIMD" in mlir
    # SIMD implies the vector core.
    assert "VECTOR" in mlir.upper()


def test_scope_simd_vload_vstore():
    """tile.vload/vstore cross the UB/register boundary inside the SIMD scope."""
    mlir = compile_kernel(kernel_scope_simd_vload, {"X": "*fp32", "O": "*fp32"}, {"N": 64})
    assert "scope.scope" in mlir
    assert "tile.simd_scope" not in mlir
    assert "tile.vload" in mlir
    assert "tile.vstore" in mlir
    # The value is a logical tensor between the two boundary ops, so the
    # elementwise work stays ordinary tensor IR.
    assert "tensor<64xf32>" in mlir
    assert "arith.mulf" in mlir
    # SIMD implies the vector core and the SIMD vector-function mode.
    assert "hivm.vf_mode" in mlir
    assert "SIMD" in mlir


def test_scope_simd_dist_hint():
    """`dist` is carried through to the boundary ops as a string hint."""
    mlir = compile_kernel(kernel_scope_simd_dist, {"X": "*fp32", "O": "*fp32"}, {})
    assert mlir.count('dist = "NORM"') == 1
    assert mlir.count('dist = "NORM_B32"') == 1


def test_scope_simd_too_wide_rejected():
    """A tile wider than one register is rejected by the frontend."""
    with pytest.raises((RuntimeError, CompilationError)) as ei:
        compile_kernel(kernel_scope_simd_too_wide, {"X": "*fp32", "O": "*fp32"}, {})
    assert "one SIMD register holds 2048" in str(ei.value)



@pytest.mark.parametrize(
    "kernel, operation",
    [
        (kernel_scope_simd_load_dist_on_store, "tile.vstore"),
        (kernel_scope_simd_store_dist_on_load, "tile.vload"),
    ],
)
def test_scope_simd_wrong_side_dist_rejected(kernel, operation, capfd):
    """Load/store dist sets are distinct; the verifier rejects cross-side hints."""
    with pytest.raises((RuntimeError, CompilationError)):
        compile_kernel(kernel, {"X": "*fp32", "O": "*fp32"}, {})
    err = capfd.readouterr().err
    assert "unknown dist hint" in err
    assert f"for {operation}" in err



def test_scope_simd_dintlv_hint_rejected(capfd):
    """DINTLV is a two-result load; the single-result hint path must reject it."""
    with pytest.raises((RuntimeError, CompilationError)):
        compile_kernel(kernel_scope_simd_dintlv_hint, {"X": "*fp32", "O": "*fp32"}, {})
    assert "two-register deinterleaving" in capfd.readouterr().err


@pytest.mark.parametrize(
    "kernel, match",
    [
        (kernel_scope_simd_scalar_scatter, "a scalar store takes no index|takes no index"),
        (kernel_scope_simd_f16_scatter, "supports 32-bit element types only"),
    ],
)
def test_scope_simd_vstore_index_validation(kernel, match):
    """vstore index validation agrees between frontend, verifier and lowering."""
    with pytest.raises((ValueError, CompilationError, RuntimeError), match=match):
        compile_kernel(kernel, {"X": "*fp32", "O": "*fp32"}, {})




def test_scope_vf_mode_kwarg_rejected():
    with pytest.raises((CompilationError, ValueError), match="vf_mode is internal"):
        compile_kernel(kernel_scope_vf_mode_bypass, {"x_ptr": "*fp32", "n": "i32"},
                       {"BLOCK": 256})


def test_scope_core_mode_simd_rejected():
    with pytest.raises((CompilationError, ValueError), match="scope kind, not a core mode"):
        compile_kernel(kernel_scope_core_mode_simd, {"x_ptr": "*fp32", "n": "i32"},
                       {"BLOCK": 256})


def test_scope_simd_scalar_mask_rejected():
    with pytest.raises((ValueError, CompilationError), match="takes no mask"):
        compile_kernel(kernel_scope_simd_scalar_mask, {"X": "*fp32", "O": "*fp32"}, {})


@pytest.mark.parametrize(
    "kernel, match",
    [
        (kernel_scope_simd_subvl_gather, "requires a full-register tile"),
        (kernel_scope_simd_i8_gather, "supports 16- and 32-bit element types only"),
    ],
)
def test_scope_simd_gather_constraints(kernel, match):
    with pytest.raises((ValueError, CompilationError, RuntimeError), match=match):
        compile_kernel(kernel, {"X": "*fp32", "O": "*fp32"}, {})



def test_scope_simd_subvl_scatter_rejected():
    with pytest.raises((ValueError, CompilationError, RuntimeError),
                       match="requires a full-register tile"):
        compile_kernel(kernel_scope_simd_subvl_scatter, {"X": "*fp32", "O": "*fp32"}, {})



def test_scope_nested_non_simd_in_simd_rejected():
    with pytest.raises((CompilationError, ValueError),
                       match="cannot nest a non-SIMD scope inside a SIMD scope"):
        compile_kernel(kernel_scope_nested_non_simd_in_simd,
                       {"x_ptr": "*fp32", "n": "i32"}, {"BLOCK": 256})


def test_scope_zero_tile_rejected():
    with pytest.raises((ValueError, CompilationError, RuntimeError),
                       match="positive dimensions"):
        compile_kernel(kernel_scope_zero_tile, {"X": "*fp32"}, {})


def test_scope_simd_bad_dist_rejected(capfd):
    """An unknown dist hint is rejected by the tile.vload verifier.

    MLIR verifier diagnostics go to stderr, so the message is captured there
    rather than from the exception.
    """
    with pytest.raises((RuntimeError, CompilationError)):
        compile_kernel(kernel_scope_simd_bad_dist, {"X": "*fp32", "O": "*fp32"}, {})
    assert "unknown dist hint" in capfd.readouterr().err



def test_scope_simd_positional_alias():
    mlir = compile_kernel(kernel_scope_simd_positional_alias, {"x_ptr": "*fp32", "n": "i32"},
                          {"BLOCK": 256})
    assert "VECTOR" in mlir.upper()
    assert "SIMD" in mlir


@pytest.mark.parametrize(
    "kernel, match",
    [
        (kernel_scope_simd_positional_bad, "takes no positional arguments"),
        (kernel_scope_multi_positional, "at most one positional"),
        (kernel_scope_bad_positional_value, "must be one of"),
        (kernel_scope_no_mode, "requires a core mode"),
        (kernel_scope_bad_core_mode, "core_mode must be one of"),
    ],
)
def test_scope_malformed_calls_rejected(kernel, match):
    with pytest.raises((CompilationError, ValueError), match=match):
        compile_kernel(kernel, {"x_ptr": "*fp32", "n": "i32"}, {"BLOCK": 256})


def test_scope_simd_tensor_escape_rejected():
    """A SIMD scope may not rebind an outer name."""
    with pytest.raises(CompilationError, match="would rebind an outer name"):
        compile_kernel(kernel_scope_simd_rebind, {"x_ptr": "*fp32", "n": "i32"}, {"BLOCK": 256})


# ============== Main for manual testing ==============

if __name__ == "__main__":
    print("=" * 60)
    print("Test 1: Nested Scopes")
    print("=" * 60)
    mlir = compile_kernel(kernel_nested_scope, {"x_ptr": "*fp32", "y_ptr": "*fp32", "out_ptr": "*fp32", "n": "i32"},
                          {"BLOCK": 256})
    print(f"✅ Generated MLIR ({len(mlir)} chars):\n")
    print(mlir)

    print("\n" + "=" * 60)
    print("Test 2: Scope Escape")
    print("=" * 60)
    mlir = compile_kernel(kernel_scope_escape, {"x_ptr": "*fp32", "out_ptr": "*fp32", "n": "i32"}, {"BLOCK": 256})
    print(f"✅ Generated MLIR ({len(mlir)} chars):\n")
    print(mlir)
