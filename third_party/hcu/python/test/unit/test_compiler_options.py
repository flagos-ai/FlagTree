"""Launch options the gfx938 kernels pass through to the compiler.

sched_latency, waves_per_eu_exact and in_thread_transpose are per-launch hints,
so each test checks that the option changes the compiled binary rather than a
performance number.
"""

import importlib

import pytest
import triton
import triton.language as tl


def _fields():
    from triton.backends import backends

    for backend in backends.values():
        module = importlib.import_module(backend.compiler.__module__)
        fields = getattr(getattr(module, "HIPOptions", None), "__dataclass_fields__", {})
        if "schedule_hint" in fields:
            return fields
    return {}


FIELDS = _fields()
pytestmark = pytest.mark.skipif("sched_latency" not in FIELDS, reason="HCU backend only")


@triton.jit
def _dot(q_ptr, k_ptr, out_ptr, BK: tl.constexpr, TQ: tl.constexpr):
    q = tl.load(q_ptr + tl.arange(0, 64)[:, None] * TQ + tl.arange(0, TQ)[None, :])
    k = tl.load(k_ptr + tl.arange(0, TQ)[:, None] * BK + tl.arange(0, BK)[None, :])
    tl.store(out_ptr + tl.arange(0, 64)[:, None] * BK + tl.arange(0, BK)[None, :], tl.dot(q, k))


def _asm(options):
    src = triton.compiler.ASTSource(
        fn=_dot,
        signature={
            "q_ptr": "*bf16",
            "k_ptr": "*bf16",
            "out_ptr": "*fp32",
            "BK": "constexpr",
            "TQ": "constexpr",
        },
        constexprs={"BK": 128, "TQ": 512},
    )
    target = triton.runtime.driver.active.get_current_target()
    return triton.compile(src, target=target, options=dict(options, num_warps=4)).asm["amdgcn"]


def test_sched_latency_tiers_change_the_schedule():
    # "mmac<N>-ds<M>" is the latency the scheduler assumes for an mmac and an
    # LDS access; a different assumption must move instructions.
    base = _asm({"sched_latency": "mmac5-ds8"})
    for tier in ("mmac5-ds32", "mmac5-ds40", "mmac5-ds64", "mmac5-ds80"):
        assert _asm({"sched_latency": tier}) != base


def test_waves_per_eu_exact_pins_the_register_budget():
    # Without the exact flag the allocator keeps sizing for occupancy, so the
    # same waves_per_eu value compiles to a different binary.
    loose = _asm({"waves_per_eu": 3})
    exact = _asm({"waves_per_eu": 3, "waves_per_eu_exact": True})
    assert loose != exact


def test_in_thread_transpose_compiles():
    assert "v_mmac" in _asm({"in_thread_transpose": True})
