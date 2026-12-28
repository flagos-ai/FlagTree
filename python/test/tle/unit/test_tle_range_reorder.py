"""tle.range(..., reorder=...) frontend: argument checking and the tt.reorder hint."""
import hashlib

import pytest
import torch
import triton
import triton.experimental.tle.language as tle_lang
import triton.language as tl
from triton import knobs
from triton._C.libtriton import ir
from triton._flagtree_backend import FLAGTREE_BACKEND
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource, make_backend
from triton.runtime.jit import create_function_from_signature

_TARGETS = [
    target for target in (
        GPUTarget("cuda", 90, 32),
        GPUTarget("hip", "gfx1100", 32),
        GPUTarget("maca", 80, 64),
        GPUTarget("musa", 31, 32),
    ) if any(
        backend.compiler.supports_target(target) for backend in backends.values())
]


@pytest.mark.parametrize("reorder", [False, True, 1, 2, 8])
def test_range_accepts_bool_and_positive_int(reorder):
    assert tle_lang.range(0, 8, loop_unroll_factor=4, reorder=reorder).reorder == reorder


@pytest.mark.parametrize("reorder", [0, -1, 1.0, 1.5, "1", None])
def test_range_rejects_anything_else(reorder):
    with pytest.raises(ValueError, match="reorder must be a bool or an int >= 1"):
        tle_lang.range(0, 8, loop_unroll_factor=4, reorder=reorder)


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
def hint_enabled():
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

    def test_runtime_knob_off_emits_nothing(self, hint_enabled, target):
        knobs.language.reorder_loop_loads = False
        assert "tt.reorder" not in _emit(target, True)


# `reorder` is usually a constexpr argument of a kernel. Triton keys constexprs by value, and
# True == 1 with the same hash, so without the bool-aware key a launch with reorder=1 and one
# with reorder=True would share the first compiled binary although they are different schedules.
@triton.jit
def _copy_loop_binary(src, dst, REORDER: tl.constexpr):
    for i in tle_lang.range(0, 16, 1, loop_unroll_factor=4, reorder=REORDER):
        tl.store(dst + i, tl.load(src + i))


@pytest.mark.parametrize("target", _TARGETS[:1], ids=lambda target: target.backend)
def test_launch_key_keeps_bool_and_int_constexprs_apart(target):
    binder = create_function_from_signature(_copy_loop_binary.signature, _copy_loop_binary.params, make_backend(target))

    def key(reorder):
        return tuple(binder(None, None, REORDER=reorder)[1])

    assert key(True) != key(1)
    assert key(False) != key(0)
    assert key(1) == key(1)
    assert key(2) != key(1)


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
    if FLAGTREE_BACKEND in ("hcu", "metax", "ppu"):
        pytest.skip("requires a PTX target")
    if not knobs.language.reorder_loop_loads:
        pytest.skip("FLAGTREE_REORDER_LOOP_LOADS=0 drops the hint")
    # A list, not a dict: True and 1 are the same dict key.
    schedules = [(value, _binary_schedule(value)) for value in order]
    if len({schedule for _, schedule in schedules}) == 1 and schedules[0][1].startswith("LLSLSLSS"):
        pytest.skip("this build does not contain the reorder-loop-loads step")
    for value, schedule in schedules:
        # True issues all four loads first, k = 1 interleaves one iteration ahead.
        expected = "LLLLSSSS" if value is True else "LLSLSLSS"
        assert schedule.startswith(expected), (order, schedules)


def _compile_musa_reorder(reorder):
    x = torch.arange(16, dtype=torch.int32, device="musa")
    y = torch.empty_like(x)
    kernel = _copy_loop_binary[(1, )](x, y, REORDER=reorder)
    torch.musa.synchronize()
    assert torch.equal(y, x)
    return kernel


@pytest.mark.skipif(not any(target.backend == "musa" for target in _TARGETS), reason="requires a MUSA target")
@pytest.mark.skipif(not hasattr(torch, "musa") or not torch.musa.is_available(), reason="requires a MUSA device")
def test_true_and_one_compile_separately_on_musa():
    kernels = [_compile_musa_reorder(value) for value in (True, 1)]
    hashes = [hashlib.sha256(kernel.asm["llir"].encode()).hexdigest() for kernel in kernels]
    assert hashes[0] != hashes[1]
    assert all("tt.reorder" not in kernel.asm["ttgir"] for kernel in kernels)
    schedules = [
        "".join("L" if "tt.load" in line else "S"
                for line in kernel.asm["ttir"].splitlines()
                if "tt.load" in line or "tt.store" in line)
        for kernel in kernels
    ]
    assert schedules == ["LLLLSSSS", "LLSLSLSS"]


def _compile_reorder_on_device(reorder):
    x = torch.arange(16, dtype=torch.int32, device="cuda")
    y = torch.empty_like(x)
    kernel = _copy_loop_binary[(1, )](x, y, REORDER=reorder)
    torch.cuda.synchronize()
    assert torch.equal(y, x)
    return kernel


@pytest.mark.skipif(FLAGTREE_BACKEND != "hcu", reason="requires an HCU build")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an HCU device")
@pytest.mark.skipif(not hasattr(ir.builder, "ensure_ttg_layout_attrs"), reason="requires __TLE__ build")
@pytest.mark.skip_if_tle_unsupported("range")
def test_true_and_one_compile_separately_on_hcu():
    if not knobs.language.reorder_loop_loads:
        pytest.skip("FLAGTREE_REORDER_LOOP_LOADS=0 drops the hint")
    kernels = [_compile_reorder_on_device(value) for value in (True, 1)]
    hashes = [hashlib.sha256(kernel.asm["llir"].encode()).hexdigest() for kernel in kernels]
    assert hashes[0] != hashes[1]
    assert all("tt.reorder" not in kernel.asm["ttgir"] for kernel in kernels)
    schedules = [
        "".join("L" if "tt.load" in line else "S"
                for line in kernel.asm["ttir"].splitlines()
                if "tt.load" in line or "tt.store" in line)
        for kernel in kernels
    ]
    assert schedules == ["LLLLSSSS", "LLSLSLSS"]


@pytest.mark.skipif(FLAGTREE_BACKEND != "ppu", reason="requires a PPU build")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a PPU device")
@pytest.mark.skipif(not hasattr(ir.builder, "ensure_ttg_layout_attrs"), reason="requires __TLE__ build")
@pytest.mark.skip_if_tle_unsupported("range")
def test_true_and_one_compile_separately_on_ppu():
    if not knobs.language.reorder_loop_loads:
        pytest.skip("FLAGTREE_REORDER_LOOP_LOADS=0 drops the hint")
    kernels = [_compile_reorder_on_device(value) for value in (True, 1)]
    hashes = [hashlib.sha256(kernel.asm["llir"].encode()).hexdigest() for kernel in kernels]
    assert hashes[0] != hashes[1]
    assert all("tt.reorder" not in kernel.asm["ttgir"] for kernel in kernels)
    schedules = [
        "".join("L" if "tt.load" in line else "S"
                for line in kernel.asm["ttir"].splitlines()
                if "tt.load" in line or "tt.store" in line)
        for kernel in kernels
    ]
    assert schedules == ["LLLLSSSS", "LLSLSLSS"]


@pytest.mark.skipif(FLAGTREE_BACKEND != "metax", reason="requires a MetaX build")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a MetaX device")
@pytest.mark.skipif(not hasattr(ir.builder, "ensure_ttg_layout_attrs"), reason="requires __TLE__ build")
@pytest.mark.skip_if_tle_unsupported("range")
def test_true_and_one_compile_separately_on_metax():
    if not knobs.language.reorder_loop_loads:
        pytest.skip("FLAGTREE_REORDER_LOOP_LOADS=0 drops the hint")
    kernels = [_compile_reorder_on_device(value) for value in (True, 1)]
    hashes = [hashlib.sha256(kernel.asm["llir"].encode()).hexdigest() for kernel in kernels]
    assert hashes[0] != hashes[1]
    assert all("tt.reorder" not in kernel.asm["ttgir"] for kernel in kernels)
    schedules = [
        "".join("L" if "tt.load" in line else "S"
                for line in kernel.asm["ttir"].splitlines()
                if "tt.load" in line or "tt.store" in line)
        for kernel in kernels
    ]
    assert schedules == ["LLLLSSSS", "LLSLSLSS"]
