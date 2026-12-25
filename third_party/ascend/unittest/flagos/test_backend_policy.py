"""CPU tests for the Ascend launcher framework policy."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def backend_policy(monkeypatch):
    backend_dir = Path(__file__).resolve().parents[2] / "backend"

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    load("triton.backends.ascend.backend_register", backend_dir / "backend_register.py")
    monkeypatch.setitem(sys.modules, "triton.tools.get_ascend_devices",
                        SimpleNamespace(is_compile_on_910_95=lambda: False))
    monkeypatch.setitem(sys.modules, "pybind11", ModuleType("pybind11"))
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    monkeypatch.delenv("TRITON_BACKEND", raising=False)
    monkeypatch.delenv("TRITON_ENABLE_TASKQUEUE", raising=False)
    return load("ascend_policy_utils", backend_dir / "utils.py")


@pytest.fixture
def flagos(monkeypatch):

    def set_device(index):
        selected.index = index

    selected = SimpleNamespace(index=1)
    device_module = SimpleNamespace(current_device=lambda: selected.index, set_device=set_device)
    torch_fl = SimpleNamespace(flagos=device_module, _build_accelerator=lambda: "ascend")
    torch = SimpleNamespace(
        _C=SimpleNamespace(_get_privateuse1_backend_name=lambda: "flagos", _GLIBCXX_USE_CXX11_ABI=True),
        __file__="/official/torch/__init__.py", flagos=device_module)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch_fl", torch_fl)
    monkeypatch.setitem(sys.modules, "torch_fl.flagos._streams",
                        SimpleNamespace(get_raw_stream=lambda device: 170 + device))
    return device_module


def test_selects_registered_torch_fl_and_uses_its_device_and_stream(backend_policy, flagos):
    assert backend_policy.get_backend_policy() == "flagos"
    assert backend_policy.get_backend_func("get_device_interface") is flagos
    assert backend_policy.get_backend_func("get_current_device") == 1
    backend_policy.get_backend_func("set_current_device", 2)
    assert backend_policy.get_backend_func("get_current_device") == 2
    assert backend_policy.get_backend_func("get_current_stream", 2) == 172
    assert backend_policy.is_taskqueue_enabled() is False


def test_flagos_launcher_uses_aten_and_retains_workspace_tensors(backend_policy, flagos):
    flags = backend_policy.get_backend_func("get_cc_cmd", build_pch=False)
    assert "-ltorch_cpu" in flags
    assert "-lc10" in flags
    assert "-ltorch_cpu" not in backend_policy.get_backend_func("get_cc_cmd", build_pch=True)
    assert all("torch_npu" not in flag for flag in flags)
    assert backend_policy.get_backend_func("header_file", False) == "#include <ATen/ATen.h>"
    workspace = backend_policy.get_backend_func("allocate_memory", "size", "stream")
    sync_lock = backend_policy.get_backend_func("allocate_sync_block_lock", "size", "stream")
    assert "workspace_addr_ptr = workspace_tensor.data_ptr()" in workspace
    assert "syncBlockLock_ptr = sync_block_lock_tensor.data_ptr()" in sync_lock
    for code in (workspace, sync_lock):
        assert "at::kPrivateUse1" in code
        assert "PyErr_SetString" in code
        assert "at_npu::" not in code


def test_flagos_rejects_explicit_taskqueue(backend_policy, flagos, monkeypatch):
    monkeypatch.setenv("TRITON_ENABLE_TASKQUEUE", "true")
    with pytest.raises(RuntimeError, match="TRITON_ENABLE_TASKQUEUE"):
        backend_policy.is_taskqueue_enabled()


def test_explicit_native_policy_keeps_its_taskqueue_default(backend_policy, flagos, monkeypatch):
    monkeypatch.setenv("TRITON_BACKEND", "mindspore")
    assert backend_policy.get_backend_policy() == "mindspore"
    assert backend_policy.is_taskqueue_enabled() is True


def test_explicit_flagos_requires_an_ascend_build(backend_policy, flagos, monkeypatch):
    monkeypatch.setattr(sys.modules["torch_fl"], "_build_accelerator", lambda: "hygon")
    monkeypatch.setenv("TRITON_BACKEND", "flagos")
    with pytest.raises(RuntimeError, match="Ascend Torch-FL build"):
        backend_policy.get_backend_policy()
