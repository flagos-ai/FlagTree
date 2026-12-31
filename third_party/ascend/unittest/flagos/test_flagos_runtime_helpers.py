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


@pytest.fixture
def flagos_testing(runtime_helpers, monkeypatch):
    _, testing = runtime_helpers
    device = SimpleNamespace()
    torch = SimpleNamespace(_C=SimpleNamespace(_get_privateuse1_backend_name=lambda: "flagos"), flagos=device)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch_fl", SimpleNamespace(flagos=device, _build_accelerator=lambda: "ascend"))
    return testing, device


def test_flagos_benchmark_uses_device_events_without_mspti(flagos_testing):
    testing, device = flagos_testing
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

    device.Event = Event
    assert testing.do_bench_npu(lambda: calls.append("kernel"), warmup=1, active=2) == 2.5
    assert calls == ["kernel", "record", "kernel", "record", "record", "kernel", "record", "wait"]
    with pytest.raises(RuntimeError, match="require CANN profiling"):
        testing.do_bench_npu(lambda: None, keep_res=True)


@pytest.mark.parametrize("monitor", ["missing", "failed", "available"])
def test_flagos_autotune_preserves_kernel_filter(flagos_testing, monkeypatch, monitor):
    testing, _ = flagos_testing
    monkeypatch.setenv("TRITON_BENCH_METHOD", "npu")
    funcs = [lambda: pytest.fail("Event timing cannot isolate a kernel")]

    def bench(*args):
        assert args[-1] == "target"
        if monitor == "failed":
            raise RuntimeError("MSPTI unavailable")
        return 1.25

    if monitor != "missing":
        monkeypatch.setattr(testing, "KernelMonitor", object())
        monkeypatch.setattr(testing, "do_bench_npu_mspti", bench)
    if monitor == "available":
        assert testing.do_bench_npu(funcs, target_kernel_name="target") == 1.25
    else:
        with pytest.raises(RuntimeError, match="require CANN profiling"):
            testing.do_bench_npu(funcs, target_kernel_name="target")


def test_explicit_flagos_requires_registered_device(runtime_helpers, monkeypatch):
    utils, _ = runtime_helpers
    monkeypatch.setenv("TRITON_BACKEND", "flagos")
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    with pytest.raises(RuntimeError, match="Ascend Torch-FL"):
        utils.get_flagos_device_interface()
