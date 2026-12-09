"""Check Ascend runtime helpers without loading a hardware SDK."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

BACKEND = Path(__file__).resolve().parents[2] / "backend"


def load_source(monkeypatch, name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def runtime_helpers(monkeypatch):
    for name in ("triton", "triton.runtime", "triton.knobs", "triton.tools", "triton.backends",
                 "triton.backends.ascend", "pybind11"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setattr(sys.modules["triton.knobs"], "cache", object(), raising=False)
    monkeypatch.setitem(sys.modules, "triton.tools.get_ascend_devices",
                        SimpleNamespace(is_compile_on_910_95=lambda: False))
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    monkeypatch.setitem(sys.modules, "mspti", None)
    monkeypatch.delenv("TRITON_BACKEND", raising=False)
    load_source(monkeypatch, "triton.backends.ascend.backend_register", BACKEND / "backend_register.py")
    utils = load_source(monkeypatch, "triton.backends.ascend.utils", BACKEND / "utils.py")
    testing = load_source(monkeypatch, "triton.backends.ascend.testing", BACKEND / "testing.py")
    return utils, testing


def test_flagos_benchmark_uses_device_events_without_mspti(runtime_helpers, monkeypatch):
    _, testing = runtime_helpers
    calls = []

    class Event:

        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            calls.append("record")

        def synchronize(self):
            calls.append("wait")

        def elapsed_time(self, end):
            return 2.5

    device = SimpleNamespace(Event=Event)
    torch = SimpleNamespace(_C=SimpleNamespace(_get_privateuse1_backend_name=lambda: "flagos"),
                            get_device_module=lambda name: device)
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert testing.do_bench_npu(lambda: calls.append("kernel"), warmup=1, active=2) == 2.5
    assert calls == ["kernel", "record", "kernel", "record", "record", "kernel", "record", "wait"]
    with pytest.raises(RuntimeError, match="require CANN profiling"):
        testing.do_bench_npu(lambda: None, keep_res=True)


def test_explicit_flagos_requires_registered_device(runtime_helpers, monkeypatch):
    utils, _ = runtime_helpers
    monkeypatch.setenv("TRITON_BACKEND", "flagos")
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    with pytest.raises(RuntimeError, match="register torch.flagos"):
        utils.get_flagos_device_interface()
