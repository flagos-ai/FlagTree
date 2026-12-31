"""MUSA FlagCX discovery is a pure file probe; no MUSA device is needed."""

import importlib.util
import os
from pathlib import Path
import sys

import pytest

DISABLE_FLAGS = ("USE_FLAGCX", "USE_DIST", "USE_DISTRIBUTED", "USE_TLE_DIST", "USE_TLE_DISTRIBUTED")
PATH_FLAGS = ("FLAGCX_MODULE_PATH", "FLAGCX_PATH", "FLAGCX_BITCODE_PATH", "FLAGCX_LIB_PATH", "FLAGCX_INCLUDE_PATH")


@pytest.fixture
def discovery(monkeypatch, tmp_path):
    for key in DISABLE_FLAGS + PATH_FLAGS:
        monkeypatch.delenv(key, raising=False)

    # Load the actual backend source without importing Triton or a device SDK.
    source = Path(__file__).resolve().parents[4] / "backend" / "distributed.py"
    spec = importlib.util.spec_from_file_location("_test_musa_flagcx_discovery", source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)

    triton_path = tmp_path / "triton"
    backend = triton_path / "backends" / "mthreads"
    (backend / "lib").mkdir(parents=True)
    monkeypatch.setattr(module, "__file__", str(backend / "distributed.py"))
    monkeypatch.setattr(module.FlagcxRuntimeConfig, "triton_path", triton_path)
    monkeypatch.setattr(module.FlagcxRuntimeConfig, "flagcx_cache_dir", tmp_path / "cache")

    wheel = tmp_path / "flagcx"
    (wheel / "lib").mkdir(parents=True)
    (wheel / "__init__.py").touch()
    monkeypatch.syspath_prepend(str(tmp_path))
    return module, backend, wheel


def bundle(root):
    (root / "lib").mkdir(parents=True, exist_ok=True)
    (root / "include").mkdir(exist_ok=True)
    bitcode = root / "lib" / "libflagcx_device.bc"
    library = root / "lib" / "libflagcx.so"
    bitcode.touch()
    library.touch()
    return bitcode, library, root / "include"


def bindings(module, backend):
    (backend / "flagcx_wrapper.py").touch()
    language = module.FlagcxRuntimeConfig.triton_path / "experimental" / "tle" / "language"
    language.mkdir(parents=True)
    (language / "flagcx_wrapper.py").touch()


def extern_libs(monkeypatch, module, config):
    monkeypatch.setattr(module, "flagcx_rt_conf", config)
    runtime = module.Distributed()
    assert runtime.is_available == config.is_available
    return runtime.get_extern_libs()


@pytest.mark.parametrize("flag", DISABLE_FLAGS)
@pytest.mark.parametrize("value", ["OFF", "0", " False "])
def test_disabled_does_not_discover_implicit_bitcode(monkeypatch, discovery, flag, value):
    module, backend, wheel = discovery
    bundle(wheel)
    (backend / "lib" / "libflagcx_device.bc").touch()
    bindings(module, backend)
    monkeypatch.setenv(flag, value)

    def unexpected_wheel_probe(self):
        pytest.fail("disabled discovery must not probe installed wheels")

    monkeypatch.setattr(module.FlagcxRuntimeConfig, "_get_flagcx_wheel_path", unexpected_wheel_probe)
    before = dict(os.environ)
    config = module.FlagcxRuntimeConfig()
    assert not config.is_available
    assert config.bitcode_path is None
    assert config.shared_lib_path is None and config.include_path is None
    assert extern_libs(monkeypatch, module, config) == {}
    assert dict(os.environ) == before


@pytest.mark.parametrize("key", ["FLAGCX_BITCODE_PATH", "FLAGCX_MODULE_PATH", "FLAGCX_PATH"])
def test_explicit_bitcode_without_host_bindings(monkeypatch, tmp_path, discovery, key):
    module, backend, wheel = discovery
    bitcode, _, _ = bundle(tmp_path / "build")
    bundle(wheel)
    bindings(module, backend)
    monkeypatch.setenv("USE_FLAGCX", "off")
    monkeypatch.setenv(key, str(bitcode if key == "FLAGCX_BITCODE_PATH" else bitcode.parent.parent))

    before = dict(os.environ)
    config = module.FlagcxRuntimeConfig()
    assert not config.is_available
    assert config.shared_lib_path is None and config.include_path is None
    assert extern_libs(monkeypatch, module, config) == {"flagcx": str(bitcode)}
    assert dict(os.environ) == before


def test_enabled_discovery_keeps_device_only_wheel(monkeypatch, discovery):
    module, _, wheel = discovery
    bitcode, _, _ = bundle(wheel)
    config = module.FlagcxRuntimeConfig()
    assert not config.is_available  # No Python host bindings.
    assert extern_libs(monkeypatch, module, config) == {"flagcx": str(bitcode)}


def test_enabled_build_tree_and_individual_override(monkeypatch, tmp_path, discovery):
    module, backend, wheel = discovery
    root = tmp_path / "build"
    bitcode, library, include = bundle(root)
    fallback, _, _ = bundle(wheel)
    override, _, _ = bundle(tmp_path / "override")
    bindings(module, backend)
    monkeypatch.setenv("FLAGCX_MODULE_PATH", str(root))
    monkeypatch.setenv("FLAGCX_PATH", str(tmp_path / "not-selected"))
    monkeypatch.setenv("FLAGCX_BITCODE_PATH", str(override))
    before = dict(os.environ)

    config = module.FlagcxRuntimeConfig()
    assert config.is_available
    assert config.bitcode_path == override
    assert config.shared_lib_path == library
    assert config.include_path == include
    assert dict(os.environ) == before

    monkeypatch.delenv("FLAGCX_BITCODE_PATH")
    assert module.FlagcxRuntimeConfig().bitcode_path == bitcode
    monkeypatch.delenv("FLAGCX_MODULE_PATH")
    monkeypatch.delenv("FLAGCX_PATH")
    assert module.FlagcxRuntimeConfig().bitcode_path == fallback
    assert not any(key in os.environ for key in PATH_FLAGS)


def test_disabled_invalid_override_does_not_fall_back(monkeypatch, tmp_path, discovery):
    module, backend, wheel = discovery
    bundle(wheel)
    (backend / "lib" / "libflagcx_device.bc").touch()
    monkeypatch.setenv("USE_DIST", "false")
    monkeypatch.setenv("FLAGCX_BITCODE_PATH", str(tmp_path))  # Directory, not a bitcode file.
    config = module.FlagcxRuntimeConfig()
    assert config.bitcode_path is None
    assert not config.is_available
    assert extern_libs(monkeypatch, module, config) == {}
