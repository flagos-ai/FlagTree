"""CommonIR capability discovery must also work with vendor-only bindings."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from triton import knobs


def _load_capability(monkeypatch, binding):
    extension = ModuleType("triton._C")
    extension.libtriton = binding
    monkeypatch.setitem(sys.modules, "triton._C", extension)
    path = Path(__file__).resolve().parents[2] / "triton" / "_common_ir.py"
    spec = importlib.util.spec_from_file_location("_test_common_ir_capability", path)
    module = importlib.util.module_from_spec(spec)
    with knobs.compilation.scope():
        knobs.compilation.common_ir = knobs.env
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("binding", [
    SimpleNamespace(),
    SimpleNamespace(tle=SimpleNamespace()),
    SimpleNamespace(iluvatar=SimpleNamespace()),
])
def test_missing_common_ir_capability_is_disabled(monkeypatch, binding):
    assert _load_capability(monkeypatch, binding).ENABLED is False


@pytest.mark.parametrize("plugin", ["tle", "iluvatar"])
@pytest.mark.parametrize("enabled", [False, True])
def test_common_ir_capability_is_queried_once(monkeypatch, plugin, enabled):
    monkeypatch.setenv("FLAGTREE_COMMON_IR", "1")
    calls = []

    def query():
        calls.append(True)
        return enabled

    module = _load_capability(monkeypatch, SimpleNamespace(**{plugin: SimpleNamespace(is_common_ir_enabled=query)}))
    assert module.ENABLED is enabled
    assert module.ENABLED is enabled
    assert len(calls) == 1


def test_tle_capability_is_preferred_over_vendor(monkeypatch):
    monkeypatch.setenv("FLAGTREE_COMMON_IR", "1")

    def tle_query():
        return True

    def vendor_query():
        raise AssertionError("vendor query should not run when tle is present")

    module = _load_capability(
        monkeypatch,
        SimpleNamespace(tle=SimpleNamespace(is_common_ir_enabled=tle_query),
                        iluvatar=SimpleNamespace(is_common_ir_enabled=vendor_query)))
    assert module.ENABLED is True


@pytest.mark.parametrize("plugin", ["tle", "iluvatar"])
def test_common_ir_query_errors_are_not_hidden(monkeypatch, plugin):

    def query():
        raise RuntimeError("broken CommonIR capability query")

    with pytest.raises(RuntimeError, match="broken CommonIR capability query"):
        _load_capability(monkeypatch, SimpleNamespace(**{plugin: SimpleNamespace(is_common_ir_enabled=query)}))


@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("value", [None, "0", "", "off", "false", "1", "on", "yes", "true"])
def test_common_ir_effective_mode(monkeypatch, available, value):
    if value is None:
        monkeypatch.delenv("FLAGTREE_COMMON_IR", raising=False)
    else:
        monkeypatch.setenv("FLAGTREE_COMMON_IR", value)
    binding = SimpleNamespace(tle=SimpleNamespace(is_common_ir_enabled=lambda: available))
    module = _load_capability(monkeypatch, binding)
    expected = available and value in (None, "1", "on", "yes", "true")
    assert module.AVAILABLE is available
    assert module.ENABLED is expected
    monkeypatch.setenv("FLAGTREE_COMMON_IR", "0" if expected else "1")
    assert module.ENABLED is expected
