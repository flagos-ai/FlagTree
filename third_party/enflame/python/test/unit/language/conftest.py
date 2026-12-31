# content of conftest.py
import os

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "interpreter: indicate whether interpreter supports the test")


# --- test_core first/even/odd scenario split ---------------------------------
# test_core.py parametrizes many scenarios per function.  The ctest registrations
# under infra/triton3x/ctest_test_core_{first,even,odd}.cmake run each function
# once with TRITON_TEST_CORE_SPLIT=<mode> in the environment; this hook then
# deselects scenarios by their per-function collection index:
#
#   first -> 1
#   odd   -> 1, 3, 5, ...
#   even  -> 2, 4, 6, ...
#   all   -> everything (no-op)
#
# The hook is inert unless the env var is set, and it only ever touches
# test_core.py, so the other test files in this directory are unaffected.

_SPLIT_MODES = ("first", "even", "odd", "all")


def _test_core_split_mode():
    mode = os.environ.get("TRITON_TEST_CORE_SPLIT", "").strip()
    return mode if mode in _SPLIT_MODES else None


def _is_test_core_item(item):
    path = getattr(item, "path", None) or getattr(item, "fspath", None)
    return path is not None and os.path.basename(str(path)) == "test_core.py"


def pytest_collection_modifyitems(config, items):
    mode = _test_core_split_mode()
    if mode is None or mode == "all":
        return

    # Group test_core items by function, preserving collection order.
    by_function = {}
    for item in items:
        if not _is_test_core_item(item):
            continue
        name = getattr(item, "originalname", None) or item.name.split("[", 1)[0]
        by_function.setdefault(name, []).append(item)

    keep = set()
    for func_items in by_function.values():
        for idx, item in enumerate(func_items, start=1):
            if (mode == "first" and idx == 1) or (mode == "odd" and idx % 2 == 1) or (mode == "even" and idx % 2 == 0):
                keep.add(id(item))

    items[:] = [item for item in items if not _is_test_core_item(item) or id(item) in keep]
