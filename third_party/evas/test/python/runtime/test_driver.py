# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Driver contracts with Python 3.10+ and pytest, without a runtime installation.

Load the real DriverBase/GPUTarget and EVAS launcher from source under isolated
packages. PyTorch, NumPy, native Triton, torch-lpu and SDK imports are unnecessary.
Device APIs and clocks are injected; test_runtime_protocol.py additionally exercises
the real CompiledKernel initialization protocol.
"""

import importlib
import importlib.util
import sys
from types import ModuleType, SimpleNamespace

import pytest
from evas_test_support import FLAGTREE_ROOT


@pytest.fixture
def driver(monkeypatch):
    root = FLAGTREE_ROOT
    for name in ("triton", "triton.backends", "triton.runtime", "_evas_driver_test"):
        package = ModuleType(name)
        package.__path__ = [str(root / "third_party/evas/backend")] if name == "_evas_driver_test" else []
        monkeypatch.setitem(sys.modules, name, package)
    for suffix in ("backends.driver", "backends.compiler", "_flagtree_backend"):
        name = "triton." + suffix
        spec = importlib.util.spec_from_file_location(name, root / "python/triton" / (suffix.replace(".", "/") + ".py"))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
    cache = ModuleType("triton.runtime.cache")
    cache.get_cache_manager = lambda _: pytest.fail("driver performed SDK/launcher compilation")
    monkeypatch.setitem(sys.modules, cache.__name__, cache)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "numpy", None)
    monkeypatch.delenv("FLAGTREE_BACKEND", raising=False)
    monkeypatch.delenv("EVAS_SDK_ROOT", raising=False)
    module = importlib.import_module("_evas_driver_test.driver")
    monkeypatch.setattr(module, "FLAGTREE_BACKEND", "evas")
    yield module
    for name in list(sys.modules):
        if name.startswith("_evas_driver_test."):
            monkeypatch.delitem(sys.modules, name)


@pytest.fixture
def torch(monkeypatch):
    module = ModuleType("torch")
    state = SimpleNamespace(index=0)
    module.lpu = SimpleNamespace(current_device=lambda: state.index, is_available=lambda: True,
                                 set_device=lambda index: setattr(state, "index", index))
    module.device = lambda kind, index: SimpleNamespace(type=kind, index=index)
    monkeypatch.setitem(sys.modules, "torch", module)
    return module


def test_explicit_backend_remains_usable_offline(driver):
    instance = driver.EvasDriver()
    assert instance.is_active()
    assert instance.get_current_device() == 0
    assert instance.get_current_stream(0) is None
    target = instance.get_current_target()
    assert (target.backend, target.arch, target.warp_size) == ("evaca", "epoch100", 0)
    assert instance.binary_ext == "elf"
    assert instance.launcher_cls is driver.EvasLauncher
    assert instance.get_device_capability() == ("evaca", "epoch100")


@pytest.mark.parametrize("built,selected,expected", [
    ("evas", "nvidia", False),
    ("nvidia", "evas", True),
    ("evas", "", True),
    ("nvidia", "", False),
])
def test_backend_selection_uses_common_override(driver, monkeypatch, built, selected, expected):
    monkeypatch.setattr(driver, "FLAGTREE_BACKEND", built)
    monkeypatch.setenv("FLAGTREE_BACKEND", selected)
    assert driver.EvasDriver.is_active() is expected


def test_unselected_backend_is_inactive_without_torch(driver, monkeypatch):
    monkeypatch.setattr(driver, "FLAGTREE_BACKEND", "")
    assert not driver.EvasDriver.is_active()


@pytest.mark.parametrize("available", [False, True])
def test_unselected_backend_requires_available_lpu(driver, torch, monkeypatch, available):
    monkeypatch.setattr(driver, "FLAGTREE_BACKEND", "")
    torch.lpu.is_available = lambda: available
    assert driver.EvasDriver.is_active() is available


def test_cpu_only_torch_does_not_activate_backend(driver, torch, monkeypatch):
    monkeypatch.setattr(driver, "FLAGTREE_BACKEND", "")
    del torch.lpu
    assert not driver.EvasDriver.is_active()
    assert driver.EvasDriver().get_current_device() == 0
    with pytest.raises(RuntimeError, match="require torch-lpu"):
        driver.EvasDriver().get_device_interface()


def test_device_selection_and_active_torch_device_follow_framework(driver, torch):
    instance = driver.EvasDriver()
    assert instance.get_device_interface() is torch.lpu
    instance.set_current_device(2)
    assert instance.get_current_device() == 2
    assert instance.get_current_target() == driver.GPUTarget("evaca", "epoch100", 0)
    assert instance.get_device_capability() == ("evaca", "epoch100")
    active = instance.get_active_torch_device()
    assert (active.type, active.index) == ("lpu", 2)
    assert instance.get_current_stream(2) is None
    args = [object()]
    assert instance.assemble_tensormap_to_arg(None, args) is args


def test_framework_initialization_errors_are_not_hidden(driver, torch):

    def fail():
        raise RuntimeError("device initialization failed")

    torch.lpu.current_device = fail
    with pytest.raises(RuntimeError, match="initialization failed"):
        driver.EvasDriver().get_current_device()


@pytest.mark.parametrize("dtype,expected", [
    ("i1", "int32_t"),
    ("u1", "uint32_t"),
    ("i8", "int8_t"),
    ("u8", "uint8_t"),
    ("i16", "int16_t"),
    ("u16", "uint16_t"),
    ("i32", "int32_t"),
    ("u32", "uint32_t"),
    ("i64", "int64_t"),
    ("u64", "uint64_t"),
    ("fp16", "float"),
    ("f16", "float"),
    ("bf16", "float"),
    ("fp32", "float"),
    ("f32", "float"),
    ("fp64", "double"),
    ("f64", "double"),
    ("*fp16", "void*"),
    ("*u32", "void*"),
    ("*fp8e4nv", "void*"),
])
def test_aot_types_match_launcher_abi(driver, dtype, expected):
    assert driver.EvasDriver().map_python_to_cpp_type(dtype) == expected


def test_unsupported_scalar_does_not_silently_become_a_pointer(driver):
    with pytest.raises(ValueError, match="Unsupported EVAS argument type"):
        driver.EvasDriver().map_python_to_cpp_type("fp128")


def test_binary_token_preserves_elf_and_reports_unknown_metrics(driver):
    image = b"\x7fELFtest"
    module, function, registers, spills, threads = driver.EvasUtils.load_binary("kernel", image, 0, 0)
    assert module is image and function is image
    assert registers is None and spills is None
    assert threads > 0
    props = driver.EvasUtils.get_device_properties(0)
    assert props["max_shared_mem"] == 0
    assert all(value is None for name, value in props.items() if name != "max_shared_mem")


def test_no_unverified_cache_flush_scratch_allocation(driver, torch):
    torch.empty = lambda *_args, **_kwargs: pytest.fail("allocated cache-flush scratch")
    instance = driver.EvasDriver()
    assert instance.get_empty_cache_for_benchmark() is None
    assert instance.clear_cache(None) is None


def clocked_kernel(driver, monkeypatch, durations, *, gradient=None):
    state = SimpleNamespace(now=0, calls=0, gradients=[])
    durations = iter(durations)
    monkeypatch.setattr(driver, "perf_counter_ns", lambda: state.now)

    def kernel():
        if gradient is not None:
            state.gradients.append(gradient.grad)
            gradient.grad = "computed"
        state.now += next(durations) * 1_000_000
        state.calls += 1

    return state, kernel


def test_benchmark_excludes_initialization_and_warmup_and_resets_gradients(driver, monkeypatch):
    gradient = SimpleNamespace(grad="initial")
    state, kernel = clocked_kernel(driver, monkeypatch, [100, 2, 2, 1, 3, 2], gradient=gradient)
    benchmark = driver.EvasDriver().get_benchmarker()
    result = benchmark(kernel, warmup=3, rep=6, grad_to_none=iter([gradient]),
                       quantiles=(q for q in (0, 0.25, 0.5, 0.75, 1)))
    assert result == [1, 1.5, 2, 2.5, 3]
    assert state.calls == 6 and state.gradients == ["initial", None, None, None, None, None]


@pytest.mark.parametrize("options,expected", [
    ({}, 2),
    ({"return_mode": "min"}, 1),
    ({"return_mode": "max"}, 3),
    ({"return_mode": "mean"}, 2),
    ({"return_mode": "median"}, 2),
    ({"return_mode": "all"}, [1, 3, 2]),
    ({"quantiles": [0.25]}, 1.5),
    ({"quantiles": [0, 1], "return_mode": "max"}, [1, 3]),
    ({"quantiles": []}, []),
])
def test_benchmark_statistics_and_result_shape(driver, monkeypatch, options, expected):
    state, kernel = clocked_kernel(driver, monkeypatch, [100, 1, 3, 2])
    assert driver.do_bench(kernel, warmup=0, rep=6, **options) == expected
    assert state.calls == 4


def test_tiny_positive_budget_still_returns_one_sample(driver, monkeypatch):
    state, kernel = clocked_kernel(driver, monkeypatch, [100, 1])
    assert driver.do_bench(kernel, warmup=0, rep=1e-9, quantiles=[0, 0.5, 1]) == [1, 1, 1]
    assert state.calls == 2


@pytest.mark.parametrize("options,diagnostic", [
    ({"warmup": -1}, "warmup"),
    ({"warmup": float("inf")}, "warmup"),
    ({"rep": 0}, "rep"),
    ({"rep": -1}, "rep"),
    ({"rep": float("nan")}, "rep"),
    ({"return_mode": "sum"}, "return_mode"),
    ({"quantiles": [-0.1]}, "Quantiles"),
    ({"quantiles": [1.1]}, "Quantiles"),
    ({"quantiles": [float("nan")]}, "Quantiles"),
])
def test_invalid_benchmark_options_fail_before_kernel_call(driver, options, diagnostic):
    with pytest.raises(ValueError, match=diagnostic):
        driver.do_bench(lambda: pytest.fail("invalid benchmark called the kernel"), **options)


def test_unknown_benchmark_options_are_not_kernel_arguments(driver):
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        driver.do_bench(lambda: pytest.fail("options reached the kernel"), unknown=True)


@pytest.mark.parametrize("failure_call", [0, 1, 2])
def test_benchmark_propagates_setup_warmup_and_measurement_failures(driver, monkeypatch, failure_call):
    state = SimpleNamespace(now=0, calls=0)
    monkeypatch.setattr(driver, "perf_counter_ns", lambda: state.now)

    def kernel():
        if state.calls == failure_call:
            raise RuntimeError("kernel failure")
        state.calls += 1
        state.now += 1_000_000

    with pytest.raises(RuntimeError, match="kernel failure"):
        driver.do_bench(kernel, warmup=1, rep=1)
