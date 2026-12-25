"""tle.range(..., reorder=...) frontend and compile regression tests."""

import pytest
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton import knobs
from triton._C.libtriton import ir, tle as tle_ir
from triton._C.libtriton import get_cache_invalidating_env_vars
from triton.compiler.code_generator import ast_to_ttir
from triton.compiler.compiler import ASTSource
from triton.runtime import driver
from triton.runtime.jit import create_function_from_signature

al = pytest.importorskip("triton.language.extra.cann.extension")
ascend_ir = pytest.importorskip("triton._C.libtriton.ascend.ir")

pytestmark = pytest.mark.skip_if_tle_unsupported("range")


class Options:
    num_stages = 3
    enable_fp_fusion = True
    debug = False


@pytest.mark.parametrize("reorder", [False, True, 1, 2, 8])
def test_range_accepts_bool_and_positive_int(reorder):
    iterator = tle.range(0, 8, loop_unroll_factor=4, reorder=reorder)
    assert iterator.reorder == reorder


@pytest.mark.parametrize("reorder", [0, -1, 1.0, 1.5, "1", None])
def test_range_rejects_invalid_reorder(reorder):
    with pytest.raises(ValueError, match="reorder must be a bool or an int >= 1"):
        tle.range(0, 8, loop_unroll_factor=4, reorder=reorder)


@triton.jit
def _copy_loop(src, dst, REORDER: tl.constexpr, UNROLL: tl.constexpr):
    for i in tle.range(0, 16, 1, loop_unroll_factor=UNROLL, reorder=REORDER):
        tl.store(dst + i, tl.load(src + i))


@triton.jit
def _copy_loop_without_unroll(src, dst, REORDER: tl.constexpr):
    for i in tle.range(0, 16, 1, reorder=REORDER):
        tl.store(dst + i, tl.load(src + i))


def _ttir(kernel, signature, constants):
    source = ASTSource(kernel, signature, constants)
    context = ir.context()
    ir.load_dialects(context)
    tle_ir.load_dialects(context)
    ascend_ir.load_dialects(context)
    return str(ast_to_ttir(kernel, source, context, Options(), {}, {}))


def _emit(reorder, unroll=4):
    return _ttir(
        _copy_loop,
        {"src": "*fp32", "dst": "*fp32", "REORDER": "constexpr", "UNROLL": "constexpr"},
        {"REORDER": reorder, "UNROLL": unroll},
    )


def test_true_emits_bool_attribute():
    assert "tt.reorder = true" in _emit(True)


@pytest.mark.parametrize("distance", [1, 3])
def test_int_emits_i32_attribute(distance):
    assert f"tt.reorder = {distance} : i32" in _emit(distance)


def test_false_emits_no_attribute():
    assert "tt.reorder" not in _emit(False)


def test_no_unroll_factor_emits_no_attribute():
    ttir = _ttir(
        _copy_loop_without_unroll,
        {"src": "*fp32", "dst": "*fp32", "REORDER": "constexpr"},
        {"REORDER": True},
    )
    assert "tt.reorder" not in ttir


def test_runtime_knob_off_emits_no_attribute():
    with knobs.language.scope():
        knobs.language.reorder_loop_loads = False
        assert "tt.reorder" not in _emit(True)


def test_runtime_knob_invalidates_cache(monkeypatch):
    monkeypatch.setenv("FLAGTREE_REORDER_LOOP_LOADS", "0")
    assert get_cache_invalidating_env_vars()["FLAGTREE_REORDER_LOOP_LOADS"] == "false"


@triton.jit
def _barrier_loop(src, dst):
    for i in tle.range(0, 4, 1, loop_unroll_factor=2, reorder=True):
        a = tl.load(src + i)
        tl.debug_barrier()
        b = tl.load(src + 4 + i)
        tl.store(dst + i, a + b)


@triton.jit
def _ascend_barrier_loop(src, dst):
    with al.scope(core_mode="vector"):
        for i in tle.range(0, 4, 1, loop_unroll_factor=2, reorder=True):
            a = tl.load(src + i)
            al.debug_barrier(al.SYNC_IN_VF.VV_ALL)
            b = tl.load(src + 4 + i)
            tl.store(dst + i, a + b)


def test_triton_debug_barrier_is_visible_to_reorder():
    ttir = _ttir(_barrier_loop, {"src": "*fp32", "dst": "*fp32"}, {})
    assert "tt.reorder = true" in ttir
    assert "gpu.barrier" in ttir


def test_ascend_debug_barrier_emits_memory_effect_fence():
    ttir = _ttir(_ascend_barrier_loop, {"src": "*fp32", "dst": "*fp32"}, {})
    assert "tt.reorder = true" in ttir
    assert "annotation.mark" in ttir


# `reorder` is usually a constexpr argument of a kernel. Triton keys constexprs by value, and
# True == 1 with the same hash, so without the bool-aware key a launch with reorder=1 and one
# with reorder=True would share the first compiled binary although they are different schedules.
@triton.jit
def _copy_loop_launch_key(src, dst, REORDER: tl.constexpr):
    for i in tle.range(0, 16, 1, loop_unroll_factor=4, reorder=REORDER):
        tl.store(dst + i, tl.load(src + i))


class _BinderBackend:

    @staticmethod
    def get_arg_specialization(arg, ty, **kwargs):
        return ""


def test_launch_key_keeps_bool_and_int_constexprs_apart():
    binder = create_function_from_signature(_copy_loop_launch_key.signature, _copy_loop_launch_key.params,
                                            _BinderBackend())

    def key(reorder):
        return tuple(binder(None, None, REORDER=reorder)[1])

    assert key(True) != key(1)
    assert key(False) != key(0)
    assert key(1) == key(1)
    assert key(2) != key(1)


def _compile(reorder):
    source = ASTSource(
        _copy_loop,
        {"src": "*fp32", "dst": "*fp32", "REORDER": "constexpr", "UNROLL": "constexpr"},
        {"REORDER": reorder, "UNROLL": 4},
    )
    return triton.compile(source, target=driver.active.get_current_target())


def test_ascend_compiles_bool_and_int_reorder_separately():
    all_out = _compile(True)
    distance_one = _compile(1)

    assert "npubin" in all_out.asm
    assert "npubin" in distance_one.asm
    assert all_out.hash != distance_one.hash
