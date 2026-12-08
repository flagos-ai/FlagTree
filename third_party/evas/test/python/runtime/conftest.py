# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Load a fresh backend namespace for each launcher test; no installed Triton required."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
from evas_test_support import BACKEND_ROOT


@pytest.fixture
def launcher(monkeypatch):
    package_name = "_evas_launcher_test"
    package = ModuleType(package_name)
    package.__path__ = [str(BACKEND_ROOT)]
    monkeypatch.setitem(sys.modules, package_name, package)
    cache = ModuleType("triton.runtime.cache")
    cache.get_cache_manager = lambda _: SimpleNamespace(get_file=lambda _: "unused.so")
    monkeypatch.setitem(sys.modules, "triton.runtime.cache", cache)
    module = importlib.import_module(f"{package_name}.launcher")
    yield module
    for name in list(sys.modules):
        if name.startswith(package_name + "."):
            monkeypatch.delitem(sys.modules, name)
