"""Cache key isolation tests for Small-C periodic modulo LICM knobs."""

from triton.backends.compiler import GPUTarget
from triton.backends.xpu.compiler import XPUBackend


def _make_backend():
    return XPUBackend(GPUTarget("xpu", 3, 64))


def test_smallc_licm_hash_disabled_unchanged(monkeypatch):
    monkeypatch.delenv("TRITONXPU_SMALLC_LICM", raising=False)
    monkeypatch.delenv("TRITONXPU_SMALLC_LICM_LM_BUDGET", raising=False)
    monkeypatch.delenv("TRITONXPU_SMALLC_LICM_FORCE_SM", raising=False)
    h_unset = _make_backend().hash()

    monkeypatch.setenv("TRITONXPU_SMALLC_LICM", "0")
    monkeypatch.setenv("TRITONXPU_SMALLC_LICM_LM_BUDGET", "1024")
    monkeypatch.setenv("TRITONXPU_SMALLC_LICM_FORCE_SM", "1")
    h_off = _make_backend().hash()
    assert h_off == h_unset
    assert "smallclicm" not in h_off


def test_smallc_licm_hash_varies_with_knobs(monkeypatch):
    monkeypatch.setenv("TRITONXPU_SMALLC_LICM", "0")
    h_off = _make_backend().hash()

    monkeypatch.setenv("TRITONXPU_SMALLC_LICM", "1")
    monkeypatch.delenv("TRITONXPU_SMALLC_LICM_LM_BUDGET", raising=False)
    monkeypatch.delenv("TRITONXPU_SMALLC_LICM_FORCE_SM", raising=False)
    h_default = _make_backend().hash()
    assert h_default != h_off
    assert "smallclicm=1:budget=7200:fsm=0" in h_default

    monkeypatch.setenv("TRITONXPU_SMALLC_LICM_LM_BUDGET", "4096")
    h_budget = _make_backend().hash()
    assert h_budget != h_default
    assert "smallclicm=1:budget=4096:fsm=0" in h_budget

    monkeypatch.setenv("TRITONXPU_SMALLC_LICM_FORCE_SM", "1")
    h_fsm = _make_backend().hash()
    assert h_fsm != h_budget
    assert "smallclicm=1:budget=4096:fsm=1" in h_fsm
