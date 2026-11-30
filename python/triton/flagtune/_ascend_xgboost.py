# Copyright (c) 2026, The FlagOS Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Isolate XGBoost from CANN's globally visible C++ symbols on Linux Ascend."""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
import tempfile
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from threading import RLock
from types import ModuleType
from typing import Optional

from ._dependencies import FlagTuneDependencyError

_XGBOOST_LIBRARY = None
_XGBOOST_MODULE = None
_XGBOOST_STORAGE = None
_XGBOOST_LOAD_LOCK = RLock()


def _load_private_xgboost(origin: str, feature: str) -> None:
    """Give FlagTune a separate native image when another caller loaded XGBoost."""
    global _XGBOOST_LIBRARY, _XGBOOST_MODULE, _XGBOOST_STORAGE
    storage = tempfile.TemporaryDirectory(prefix="flagtune-xgboost-")
    alias = "_" + Path(storage.name).name.replace("-", "_")
    original = Path(origin).parent
    package = Path(storage.name) / alias
    try:
        shutil.copytree(original, package, ignore=shutil.ignore_patterns("__pycache__"))
        bundled = original.parent / "xgboost.libs"
        if bundled.is_dir():
            (package.parent / "xgboost.libs").symlink_to(bundled, target_is_directory=True)
        library = ctypes.CDLL(str(package / "lib" / "libxgboost.so"), mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)
        spec = spec_from_file_location(alias, package / "__init__.py", submodule_search_locations=[str(package)])
        module = module_from_spec(spec)
        sys.modules[alias] = module
        spec.loader.exec_module(module)
        # A private module may be finalized before a caller's last model. Keep
        # the C API alive in the destructor instead of looking it up in globals.
        free_booster = sys.modules[alias + ".core"]._LIB.XGBoosterFree

        def release_booster(booster, free=free_booster):
            handle = getattr(booster, "handle", None)
            if handle is not None:
                free(handle)
                booster.handle = None

        module.Booster.__del__ = release_booster
    except Exception as exc:
        for name in list(sys.modules):
            if name == alias or name.startswith(alias + "."):
                del sys.modules[name]
        storage.cleanup()
        raise FlagTuneDependencyError(f"{feature}: cannot create isolated private XGBoost runtime: {exc}") from exc
    _XGBOOST_STORAGE = storage
    _XGBOOST_LIBRARY = library
    _XGBOOST_MODULE = module


def _isolate_xgboost_library(feature: str) -> None:
    """Bind XGBoost before import, avoiding CANN's exported std::regex symbols."""
    global _XGBOOST_LIBRARY
    if _XGBOOST_LIBRARY is not None:
        return
    spec = find_spec("xgboost")
    if spec is None:
        return  # Preserve the ordinary missing optional dependency diagnostic.
    if not spec.origin:
        raise FlagTuneDependencyError(f"{feature}: cannot locate the XGBoost package for Ascend symbol isolation")
    library_path = Path(spec.origin).parent / "lib" / "libxgboost.so"
    if not library_path.is_file():
        raise FlagTuneDependencyError(f"{feature}: cannot locate {library_path} for Ascend symbol isolation; "
                                      "install a wheel containing xgboost/lib/libxgboost.so")
    if not hasattr(os, "RTLD_DEEPBIND"):
        raise FlagTuneDependencyError(f"{feature}: Ascend XGBoost symbol isolation requires Linux RTLD_DEEPBIND")
    if "xgboost" in sys.modules:
        _load_private_xgboost(spec.origin, feature)
        return
    try:
        library = ctypes.CDLL(str(library_path), mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)
    except OSError as exc:
        raise FlagTuneDependencyError(f"{feature}: cannot load isolated XGBoost library {library_path}: {exc}") from exc
    # ctypes releases the GIL in dlopen. An ordinary import may have started
    # loading the public library before our deep-bound handle was obtained.
    if "xgboost" in sys.modules:
        _load_private_xgboost(spec.origin, feature)
    else:
        _XGBOOST_LIBRARY = library


def isolate_xgboost(feature: str) -> Optional[ModuleType]:
    """Preload the native library, returning a private package if public import raced or preceded us."""
    with _XGBOOST_LOAD_LOCK:
        _isolate_xgboost_library(feature)
        return _XGBOOST_MODULE
