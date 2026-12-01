"""tle.range(..., reorder=...) frontend: argument checking and the tt.reorder hint."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import triton
import triton.experimental.tle as tle
import triton.experimental.tle.language as tle_lang
import triton.language as tl
from triton import knobs
from triton._C.libtriton import ir
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler import code_generator
from triton.compiler.compiler import ASTSource, make_backend

_TARGETS = [
    target for target in (GPUTarget("cuda", 90, 32), GPUTarget("hip", "gfx1100", 32)) if any(
        backend.compiler.supports_target(target) for backend in backends.values())
]


@pytest.mark.parametrize("reorder", [False, True, 1, 2, 8])
def test_range_accepts_bool_and_positive_int(reorder):
    assert tle_lang.range(0, 8, loop_unroll_factor=4, reorder=reorder).reorder == reorder


@pytest.mark.parametrize("reorder", [0, -1, 1.0, 1.5, "1", None])
def test_range_rejects_anything_else(reorder):
    with pytest.raises(ValueError, match="reorder must be a bool or an int >= 1"):
        tle_lang.range(0, 8, loop_unroll_factor=4, reorder=reorder)


def _reorder_module(monkeypatch, binding):
    extension = ModuleType("triton._C")
    extension.libtriton = binding
    monkeypatch.setitem(sys.modules, "triton._C", extension)
    path = Path(__file__).resolve().parents[3] / "triton" / "_reorder_loop_loads.py"
    spec = importlib.util.spec_from_file_location("_test_reorder_loop_loads_capability", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("binding", [SimpleNamespace(), SimpleNamespace(tle=SimpleNamespace())])
def test_missing_capability_query_reads_as_off(monkeypatch, binding):
    assert _reorder_module(monkeypatch, binding).ENABLED is False


@pytest.mark.parametrize("enabled", [False, True])
def test_capability_is_queried_once(monkeypatch, enabled):
    calls = []

    def query():
        calls.append(True)
        return enabled

    module = _reorder_module(monkeypatch, SimpleNamespace(tle=SimpleNamespace(is_reorder_loop_loads_enabled=query)))
    assert module.ENABLED is enabled
    assert module.ENABLED is enabled
    assert len(calls) == 1


def test_capability_query_errors_are_not_hidden(monkeypatch):

    def query():
        raise RuntimeError("broken reorder-loop-loads query")

    with pytest.raises(RuntimeError, match="broken reorder-loop-loads query"):
        _reorder_module(monkeypatch, SimpleNamespace(tle=SimpleNamespace(is_reorder_loop_loads_enabled=query)))


@pytest.fixture(params=_TARGETS, ids=lambda target: target.backend)
def target(request):
    return request.param


def _ttir(kernel, signature, constexprs, target):
    backend = make_backend(target)
    options = backend.parse_options({"num_warps": 4})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    source = ASTSource(kernel, signature, constexprs=constexprs, attrs={})
    module = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(),
                            context)
    return module.str_nodebug()


@triton.jit
def _copy_loop(src, dst, REORDER: tl.constexpr, UNROLL: tl.constexpr):
    for i in tle_lang.range(0, 16, 1, loop_unroll_factor=UNROLL, reorder=REORDER):
        tl.store(dst + i, tl.load(src + i))


@triton.jit
def _copy_loop_without_unroll(src, dst, REORDER: tl.constexpr):
    for i in tle_lang.range(0, 16, 1, reorder=REORDER):
        tl.store(dst + i, tl.load(src + i))


def _loop_line(ttir):
    return next(line for line in ttir.splitlines()
                if "tt.loop_unroll_factor" in line or "tt.reorder" in line or line.strip().startswith("} {"))


_SIGNATURE = {"src": "*fp32", "dst": "*fp32", "REORDER": "constexpr", "UNROLL": "constexpr"}


def _emit(target, reorder, unroll=4):
    return _loop_line(_ttir(_copy_loop, _SIGNATURE, {"REORDER": reorder, "UNROLL": unroll}, target))


@pytest.fixture
def hint_enabled(monkeypatch):
    monkeypatch.setattr(code_generator, "REORDER_LOOP_LOADS_ENABLED", True)
    with knobs.language.scope():
        knobs.language.reorder_loop_loads = True
        yield


@pytest.mark.skipif(not hasattr(ir.builder, "ensure_ttg_layout_attrs"), reason="requires __TLE__ build")
@pytest.mark.skip_if_tle_unsupported("range")
class TestHintEmission:

    def test_true_is_a_bool_attribute(self, hint_enabled, target):
        assert "tt.reorder = true" in _emit(target, True)

    @pytest.mark.parametrize("distance", [1, 3])
    def test_int_is_an_i32_attribute(self, hint_enabled, target, distance):
        assert f"tt.reorder = {distance} : i32" in _emit(target, distance)

    def test_false_emits_nothing(self, hint_enabled, target):
        assert "tt.reorder" not in _emit(target, False)

    def test_no_unroll_factor_emits_nothing(self, hint_enabled, target):
        ttir = _ttir(_copy_loop_without_unroll, {"src": "*fp32", "dst": "*fp32", "REORDER": "constexpr"},
                     {"REORDER": True}, target)
        assert "tt.reorder" not in ttir

    def test_build_without_the_step_emits_nothing(self, hint_enabled, target, monkeypatch):
        monkeypatch.setattr(code_generator, "REORDER_LOOP_LOADS_ENABLED", False)
        assert "tt.reorder" not in _emit(target, True)

    def test_runtime_knob_off_emits_nothing(self, hint_enabled, target):
        knobs.language.reorder_loop_loads = False
        assert "tt.reorder" not in _emit(target, True)


def test_is_range_reorder_supported_follows_build_and_knob(monkeypatch):
    import triton._reorder_loop_loads as capability

    with knobs.language.scope():
        for build in (False, True):
            for knob in (False, True):
                monkeypatch.setattr(capability, "ENABLED", build)
                knobs.language.reorder_loop_loads = knob
                assert tle.is_range_reorder_supported() is (build and knob)


# `reorder` is usually a constexpr argument of a kernel. Triton keys constexprs by value, and
# True == 1 with the same hash, so without the bool-aware key a launch with reorder=1 and one
# with reorder=True would share the first compiled binary although they are different schedules.
@triton.jit
def _copy_loop_binary(src, dst, REORDER: tl.constexpr):
    for i in tle_lang.range(0, 16, 1, loop_unroll_factor=4, reorder=REORDER):
        tl.store(dst + i, tl.load(src + i))


def _binary_schedule(reorder):
    x = torch.arange(16, dtype=torch.float32, device="cuda")
    y = torch.empty_like(x)
    kernel = _copy_loop_binary[(1, )](x, y, REORDER=reorder)
    assert torch.equal(y, x)
    return "".join("L" if "ld.global" in line else "S"
                   for line in kernel.asm["ptx"].splitlines()
                   if "ld.global" in line or "st.global" in line)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.skipif(not hasattr(ir.builder, "ensure_ttg_layout_attrs"), reason="requires __TLE__ build")
@pytest.mark.skip_if_tle_unsupported("range")
@pytest.mark.parametrize("order", [(True, 1), (1, True)])
def test_true_and_one_are_compiled_separately(order):
    if not (code_generator.REORDER_LOOP_LOADS_ENABLED and knobs.language.reorder_loop_loads):
        pytest.skip("the build or the environment turns the reorder-loop-loads hint off")
    # A list, not a dict: True and 1 are the same dict key.
    schedules = [(value, _binary_schedule(value)) for value in order]
    for value, schedule in schedules:
        # True issues all four loads first, k = 1 interleaves one iteration ahead.
        expected = "LLLLSSSS" if value is True else "LLSLSLSS"
        assert schedule.startswith(expected), (order, schedules)
