# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT

import sys
from collections import namedtuple
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

BACKEND = Path(__file__).resolve().parents[2] / "backend"
Target = namedtuple("Target", ["backend", "arch", "warp_size"])


def load_module(monkeypatch, name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


class FakeCANN:

    def __init__(self):
        self.current = 0
        self.offline_arch = "Ascend910B"
        self.core_reads = []
        self.arch_reads = []
        self.switches = []
        self.fail_core_read = False

    def get_current_device(self):
        return self.current

    def set_current_device(self, device):
        self.switches.append(device)
        self.current = device

    def get_aicore_num(self):
        self.core_reads.append(self.current)
        if self.fail_core_read:
            raise RuntimeError("CANN core query failed")
        return {0: 12, 1: 24}[self.current]

    def get_arch(self):
        self.arch_reads.append(self.current)
        return {None: self.offline_arch, 0: "Ascend910B", 1: "Ascend950"}[self.current]


@pytest.fixture
def device_runtime(monkeypatch):
    native = FakeCANN()

    def get_backend_func(name, *args):
        return getattr(native, name)(*args)

    monkeypatch.setitem(sys.modules, "flagtree", SimpleNamespace(_flagprism=None))
    monkeypatch.setitem(sys.modules, "triton.runtime.cache",
                        SimpleNamespace(get_cache_manager=None, get_dump_manager=None))
    monkeypatch.setitem(sys.modules, "triton.backends.driver", SimpleNamespace(DriverBase=object))
    monkeypatch.setitem(sys.modules, "triton.backends.compiler", SimpleNamespace(GPUTarget=Target))
    utils = SimpleNamespace(_precompile_npu_hash=None, _precompile_npu_ext=None, _build_npu_ext=None,
                            _check_cxx11_abi=None, convert_sigtype_to_int=None,
                            _is_auto_map_parallel_blocks_enabled=None, get_ascend_arch_from_env=lambda: None,
                            is_ffts_supported=None, force_disable_ffts=None, get_backend_func=get_backend_func,
                            get_backend_policy=None, is_taskqueue_enabled=None, is_ascend_910b_arch=None,
                            is_ascend_950_arch=None)
    monkeypatch.setitem(sys.modules, "triton.backends.ascend.utils", utils)
    driver = load_module(monkeypatch, "_ascend_metadata_driver", BACKEND / "driver.py")
    runtime = object.__new__(driver.NPUUtils)
    runtime.npu_utils_mod = native
    return runtime, native


def test_core_counts_use_the_requested_device_and_share_its_cache(device_runtime):
    runtime, native = device_runtime
    assert runtime.get_device_properties(0) == {"max_shared_mem": 1, "num_aicore": 12, "num_vectorcore": 24}
    assert runtime.get_device_properties(1)["num_aicore"] == 24
    assert runtime.get_device_properties("npu:1")["num_vectorcore"] == 48
    assert runtime.get_device_properties(SimpleNamespace(index=1))["num_aicore"] == 24
    assert native.current == 0
    assert native.switches == [1, 0]
    native.current = 1
    assert runtime.get_device_properties("npu")["num_aicore"] == 24
    assert runtime.get_aivector_core_num() == 48
    assert native.core_reads == [0, 1]


def test_failed_core_query_restores_the_original_device_and_can_retry(device_runtime):
    runtime, native = device_runtime
    native.fail_core_read = True
    with pytest.raises(RuntimeError, match="CANN core query failed"):
        runtime.get_device_properties(1)
    assert native.current == 0
    native.fail_core_read = False
    assert runtime.get_device_properties(1)["num_aicore"] == 24
    assert native.switches == [1, 0, 1, 0]
    assert native.core_reads == [1, 1]


def test_arch_uses_the_runtime_context_and_preserves_offline_detection(device_runtime):
    runtime, native = device_runtime
    native.current = None
    assert runtime.get_arch() == "Ascend910B"
    native.offline_arch = "Ascend950"
    assert runtime.get_arch() == "Ascend950"
    for device, arch in [(0, "Ascend910B"), (1, "Ascend950"), (0, "Ascend910B")]:
        native.current = device
        assert runtime.get_arch() == arch
    assert native.arch_reads == [None, None, 0, 1]


def test_runtime_parameters_follow_the_current_device(device_runtime, monkeypatch):
    runtime, native = device_runtime

    class ActiveDriver:
        utils = runtime
        get_current_device = native.get_current_device

        def get_current_target(self):
            return Target("npu", runtime.get_arch(), 0)

    monkeypatch.setitem(sys.modules, "triton.runtime.driver",
                        SimpleNamespace(driver=SimpleNamespace(active=ActiveDriver())))
    dtypes = ("float32", "float64", "float16", "bfloat16", "int32", "int64", "int16", "int8", "uint8", "bool",
              "complex32", "complex64", "complex128")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(dtype=str, **{dtype: dtype for dtype in dtypes}))
    load_module(monkeypatch, "triton.backends.ascend.backend_register", BACKEND / "backend_register.py")
    params = load_module(monkeypatch, "_ascend_metadata_runtime", BACKEND / "runtime/utils.py")
    assert (params.device, params.num_cube_core, params.num_vector_core, params.ub_size_in_kbytes) == (0, 12, 24, 192)
    native.current = 1
    assert (params.device, params.num_cube_core, params.num_vector_core, params.ub_size_in_kbytes) == (1, 24, 48, 256)
