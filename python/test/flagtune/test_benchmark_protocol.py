import sys
from functools import wraps
from types import SimpleNamespace

import pytest
import torch
import triton.testing as triton_testing

from triton.flagtune.runtime import benchmark_protocol as benchmark_module


class _FakeDriver:

    def __init__(self, backend="npu"):
        self.backend = backend
        self.device_interface = object()
        self.observed = {}

    def get_current_target(self):
        return SimpleNamespace(backend=self.backend)

    def replay_benchmark(self, kernel_call, n_retries=10, **kwargs):
        self.observed = dict(kwargs, n_retries=n_retries)
        kernel_call()
        return [1.0, 0.8, 1.2]

    def get_benchmarker(self):

        def benchmark(kernel_call, **kwargs):
            self.observed = dict(kwargs)
            kernel_call()
            return [2.0, 1.8, 2.2]

        return benchmark

    def get_device_interface(self):
        return self.device_interface


@pytest.fixture
def replay_driver(monkeypatch):
    active = _driver_for("triton.backends.ascend.driver", "npu")
    calls = []
    active.device_interface = SimpleNamespace(
        NPUGraph=object,
        graph=lambda: None,
        Event=object,
        Stream=object,
        stream=lambda: None,
        synchronize=lambda: None,
        current_stream=lambda: SimpleNamespace(synchronize=lambda: calls.append("synchronize")),
    )
    monkeypatch.setattr(benchmark_module, "driver", SimpleNamespace(active=active))
    monkeypatch.setattr(benchmark_module, "_NPU_GRAPH_COMPAT_READY", False)
    monkeypatch.setattr(benchmark_module, "_NPU_GRAPH_COMPAT_ERROR", None)
    monkeypatch.delenv("FLAGTUNE_BENCHMARK_MODE", raising=False)
    monkeypatch.delitem(sys.modules, benchmark_module._NPU_GRAPH_COMPAT_MODULE, raising=False)
    return active, calls


def _driver_for(module_name, backend):
    driver_type = type("FakeDriver", (_FakeDriver, ), {"__module__": module_name})
    return driver_type(backend)


@pytest.mark.parametrize(
    ("env_value", "explicit", "expected"),
    [
        (None, None, "event"),
        ("event", None, "event"),
        ("replay", None, "replay"),
        ("replay", "event", "event"),
    ],
)
def test_resolve_requested_mode_honors_explicit_or_environment(monkeypatch, env_value, explicit, expected):
    if env_value is None:
        monkeypatch.delenv("FLAGTUNE_BENCHMARK_MODE", raising=False)
    else:
        monkeypatch.setenv("FLAGTUNE_BENCHMARK_MODE", env_value)
    assert benchmark_module.resolve_requested_mode(explicit).value == expected


def test_resolve_requested_mode_rejects_unknown_environment_value(monkeypatch):
    monkeypatch.setenv("FLAGTUNE_BENCHMARK_MODE", "protocol")
    with pytest.raises(ValueError):
        benchmark_module.resolve_requested_mode()


def test_flagtuner_defaults_to_npu_event_timing(monkeypatch):
    from triton.flagtune.runtime.autotuner import Flagtuner
    monkeypatch.delenv("FLAGTUNE_BENCHMARK_MODE", raising=False)
    monkeypatch.setattr(benchmark_module, "driver", SimpleNamespace(active=_FakeDriver()))
    tuner = Flagtuner(fn=lambda: None, arg_names=[], configs=[], key=[], reset_to_zero=None, restore_value=None)
    assert tuner.benchmark_protocol.requested_mode.value == "event"
    assert tuner.benchmark_protocol.resolved_mode.value == "event"


@pytest.mark.parametrize("n_retries", [0, -1, True, 1.5])
def test_replay_rejects_invalid_retry_count(monkeypatch, n_retries):
    monkeypatch.setattr(benchmark_module, "driver", SimpleNamespace(active=_FakeDriver()))
    with pytest.raises(ValueError, match="n_retries"):
        benchmark_module.resolve_benchmarker(
            "replay",
            warmup_ms=5,
            measurement_ms=20,
            n_retries=n_retries,
        )


@pytest.mark.parametrize("mode", ["event", "replay"])
def test_ascend_uses_driver_event_benchmarker(monkeypatch, mode):
    from triton.flagtune.runtime.autotuner import Flagtuner

    active = _driver_for("triton.backends.ascend.driver", "npu")
    monkeypatch.setattr(benchmark_module, "driver", SimpleNamespace(active=active))
    monkeypatch.delenv("FLAGTUNE_BENCHMARK_MODE", raising=False)

    def no_cuda_graph(*args, **kwargs):
        pytest.fail("Ascend must not call the CUDA graph helper")

    monkeypatch.setattr(triton_testing, "do_bench_cudagraph", no_cuda_graph)

    tuner = Flagtuner(fn=lambda: None, arg_names=[], configs=[], key=[], reset_to_zero=None, restore_value=None,
                      benchmark_mode=mode, warmup=5, rep=20)
    if mode == "replay":
        with pytest.warns(RuntimeWarning, match="falling back to event"):
            benchmark = tuner.do_bench
    else:
        benchmark = tuner.do_bench
    calls = []
    assert benchmark(lambda: calls.append(True), (0.5, 0.2, 0.8)) == [2.0, 1.8, 2.2]
    assert calls == [True]
    assert active.observed == {"warmup": 5, "rep": 20, "quantiles": (0.5, 0.2, 0.8)}
    assert tuner.benchmark_protocol.requested_mode.value == mode
    assert tuner.benchmark_protocol.resolved_mode.value == "event"


def test_ascend_strict_replay_request_is_rejected(monkeypatch):
    active = _driver_for("triton.backends.ascend.driver", "npu")
    monkeypatch.setattr(benchmark_module, "driver", SimpleNamespace(active=active))
    with pytest.raises(RuntimeError, match="does not provide a registered replay"):
        benchmark_module.resolve_benchmarker("replay", warmup_ms=5, measurement_ms=20, allow_fallback=False)


def test_ascend_replay_uses_cudagraph_with_torchnpu_and_preserves_budget(monkeypatch, replay_driver):
    from triton.flagtune.runtime.autotuner import Flagtuner

    active, calls = replay_driver
    quantiles = (0.5, 0.2, 0.8)
    original_cuda = torch.cuda

    def install_compat(module):
        assert module == "torch_npu.contrib.transfer_to_npu"
        calls.append("import")
        cuda = SimpleNamespace(**vars(active.device_interface))
        cuda.CUDAGraph = cuda.NPUGraph

        @wraps(cuda.synchronize)
        def sync():
            active.device_interface.synchronize()

        cuda.synchronize = sync
        monkeypatch.setattr(torch, "cuda", cuda)

    def graph_benchmark(kernel_call, *, rep, quantiles):
        assert (rep, quantiles) == (2.0, (0.5, 0.2, 0.8))
        kernel_call()
        return [1.0, 0.8, 1.2]

    monkeypatch.setattr(benchmark_module, "import_module", install_compat)
    monkeypatch.setattr(benchmark_module, "_npu_graph_compat_available", lambda: True)
    monkeypatch.setattr(triton_testing, "do_bench_cudagraph", graph_benchmark)
    tuner = Flagtuner(fn=lambda: None, arg_names=[], configs=[], key=[], reset_to_zero=None, restore_value=None,
                      benchmark_mode="replay", warmup=5, rep=20)
    with pytest.warns(RuntimeWarning, match="uses 10 replays, requested 4"):
        resolved = benchmark_module.resolve_benchmarker("replay", warmup_ms=5, measurement_ms=20, n_retries=4,
                                                        allow_fallback=False)
    assert torch.cuda is original_cuda
    assert calls == []
    assert tuner.do_bench(lambda: calls.append("kernel"), quantiles) == [1.0, 0.8, 1.2]
    assert resolved.benchmark(lambda: calls.append("kernel"), quantiles) == [1.0, 0.8, 1.2]
    assert calls == ["import", "synchronize", "kernel", "synchronize", "kernel"]
    assert not active.observed
    assert resolved.protocol.as_dict() == {
        "requested_mode": "replay",
        "resolved_mode": "replay",
        "implementation": "triton_ascend_transfer_to_npu_graph_replay_v2",
        "cache_policy": "warm_l2",
        "warmup_ms": 0,
        "measurement_ms": 20,
        "n_retries": 10,
        "per_replay_ms": 2.0,
        "fallback_reason": None,
    }


def test_ascend_graph_missing_compat_falls_back_before_import(monkeypatch, replay_driver):
    original_cuda = torch.cuda
    monkeypatch.setattr(benchmark_module, "_npu_graph_compat_available", lambda: False)
    monkeypatch.setattr(benchmark_module, "import_module", lambda _: pytest.fail("Unexpected compatibility import"))
    with pytest.warns(RuntimeWarning, match="compatibility module .* is unavailable"):
        resolved = benchmark_module.resolve_benchmarker("replay", warmup_ms=5, measurement_ms=20)
    assert resolved.protocol.resolved_mode is benchmark_module.BenchmarkMode.EVENT
    assert resolved.protocol.cache_key() == ("triton_do_bench", 5, 20)
    assert resolved.benchmark(lambda: None, (0.5, 0.2, 0.8)) == [2.0, 1.8, 2.2]
    assert torch.cuda is original_cuda
    with pytest.raises(RuntimeError, match="compatibility module .* is unavailable"):
        benchmark_module.resolve_benchmarker("replay", warmup_ms=5, measurement_ms=20, allow_fallback=False)


@pytest.mark.parametrize("import_fails", [False, True])
def test_ascend_graph_init_failure_is_not_retried_or_fallback(monkeypatch, replay_driver, import_fails):
    active, calls = replay_driver
    monkeypatch.setattr(benchmark_module, "_npu_graph_compat_available", lambda: True)
    incomplete_cuda = SimpleNamespace(CUDAGraph=active.device_interface.NPUGraph)

    def partially_install_compat(module):
        calls.append("import")
        monkeypatch.setattr(torch, "cuda", incomplete_cuda)
        if import_fails:
            raise ImportError("failed after changing CUDA aliases")

    monkeypatch.setattr(benchmark_module, "import_module", partially_install_compat)
    resolved = benchmark_module.resolve_benchmarker("replay", warmup_ms=5, measurement_ms=20)
    assert calls == []
    match = "failed after changing CUDA aliases" if import_fails else r"did not redirect torch.cuda.graph"
    with pytest.raises(RuntimeError, match=match) as error:
        resolved.benchmark(lambda: pytest.fail("Unexpected kernel call"), (0.5, ))
    assert isinstance(error.value.__cause__, ImportError if import_fails else RuntimeError)
    assert "Restart the process" in str(error.value)
    assert torch.cuda is incomplete_cuda

    # Even if the first attempt removed a capability, another tuner surfaces the same failure.
    active.device_interface = None
    subsequent = benchmark_module.resolve_benchmarker("replay", warmup_ms=5, measurement_ms=20)
    assert subsequent.protocol == resolved.protocol
    with pytest.raises(RuntimeError, match=match):
        subsequent.benchmark(lambda: pytest.fail("Unexpected kernel call"), (0.5, ))
    assert calls == ["import"]
    assert not active.observed


def test_ascend_graph_compat_detection_does_not_import_parents(monkeypatch, tmp_path, replay_driver):
    package = tmp_path / "torch_npu"
    contrib = package / "contrib"
    contrib.mkdir(parents=True)
    for directory in (package, contrib):
        (directory / "__init__.py").write_text("raise AssertionError('package was imported')\n")
    (contrib / "transfer_to_npu.py").write_text("raise AssertionError('compatibility module was imported')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    names = ("torch_npu", "torch_npu.contrib", benchmark_module._NPU_GRAPH_COMPAT_MODULE)
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    resolved = benchmark_module.resolve_benchmarker("replay", warmup_ms=5, measurement_ms=20)
    assert resolved.protocol.resolved_mode is benchmark_module.BenchmarkMode.REPLAY
    assert not any(name in sys.modules for name in names)


@pytest.mark.parametrize("backend", ["cuda", "hip", "maca", "musa"])
@pytest.mark.parametrize("mode", ["event", "replay"])
def test_non_npu_benchmarkers_are_rejected(monkeypatch, backend, mode):
    from triton.flagtune.runtime.device import UnsupportedFlagTuneDeviceError
    monkeypatch.setattr(benchmark_module, "driver", SimpleNamespace(active=_FakeDriver(backend)))
    with pytest.raises(UnsupportedFlagTuneDeviceError, match="only Ascend"):
        benchmark_module.resolve_benchmarker(mode, warmup_ms=5, measurement_ms=20)


@pytest.mark.parametrize("enabled", [False, True], ids=["disabled", "enabled"])
def test_named_flagtune_on_non_npu(monkeypatch, enabled):
    import triton
    import triton.flagtune as ft
    from triton.flagtune.runtime.device import UnsupportedFlagTuneDeviceError
    from triton.runtime.driver import driver

    monkeypatch.setenv("FLAGTUNE_ENABLE", "1" if enabled else "0")
    monkeypatch.setattr(ft, "_ENABLED", None)
    configs = [triton.Config({"BLOCK": size}) for size in (16, 32)]
    hooks = []
    with monkeypatch.context() as decorate:
        decorate.setattr(type(driver), "active", property(lambda _: pytest.fail("driver probed during decoration")))

        @ft.flagtune(configs=configs, key=["N"], op_id="test/add", variant="general",
                     prune_configs_by={"early_config_prune": lambda candidates, args, **kw: candidates[1:]},
                     pre_hook=lambda args, reset_only=False: hooks.append(reset_only))
        @triton.jit
        def kernel(N, BLOCK):
            pass

    active = _FakeDriver("cuda")
    monkeypatch.setattr(type(driver), "active", property(lambda _: active))
    monkeypatch.setattr(kernel.fn, "run", lambda *args, **kw: kw["BLOCK"])
    kernel.cache_results = False
    if enabled:
        with pytest.raises(UnsupportedFlagTuneDeviceError, match="cuda.*npu"):
            kernel.run(64)
        assert not hooks
    else:
        assert kernel.run(64) == 32
        assert kernel.best_config is configs[1]
        assert hooks == [False, True]
        assert active.observed == {"quantiles": (0.5, 0.2, 0.8)}
        assert kernel.benchmark_protocol is None
