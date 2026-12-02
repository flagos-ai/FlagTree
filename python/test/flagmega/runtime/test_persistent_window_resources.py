# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Persistent communication storage must survive scratch reuse in one window."""

import ctypes
from types import SimpleNamespace

import torch
import pytest

import triton.experimental.tle.language as tle
import flagtree.flagmega.runtime.module as runtime_module
from flagtree.flagmega.runtime.module import GeneratedTirCallGraphModule
from flagtree.flagmega.ir.persistent_window import plan_window_resources, validate_window_resources
from flagtree.flagmega.errors import IRVerificationError


def _request():
    return {
        "storage":
        "workspace", "resources": [
            {
                "name": "channel", "nbytes": 8448, "alignment": 256, "initialization": "zero", "programs":
                ["first", "second"]
            },
        ]
    }


def test_channel_range_follows_whole_scratch_and_reuses_only_ordered_actors():
    pools = [{"storage": "workspace", "nbytes": 4097}]
    programs = [{"symbol": "first", "depends_on": []}, {"symbol": "second", "depends_on": ["first"]}]
    plan = plan_window_resources(_request(), pools, programs, "workspace")
    assert plan["resources"][0]["offset"] == 4352
    assert plan["allocation_nbytes"] == 16384
    assert validate_window_resources(plan, pools) == plan
    with pytest.raises(IRVerificationError, match="ordered by dependencies"):
        plan_window_resources(_request(), pools, [{**p, "depends_on": []} for p in programs], "workspace")


@pytest.mark.parametrize("field,value", [("offset", 4096), ("nbytes", 20000), ("alignment", 3),
                                         ("initialization", "uninitialized")])
def test_invalid_or_unprotected_persistent_range_is_rejected(field, value):
    pools = [{"storage": "workspace", "nbytes": 4097}]
    programs = [{"symbol": "first", "depends_on": []}, {"symbol": "second", "depends_on": ["first"]}]
    plan = plan_window_resources(_request(), pools, programs, "workspace")
    plan["resources"][0][field] = value
    with pytest.raises(IRVerificationError):
        validate_window_resources(plan, pools)


def test_load_reserves_and_initializes_persistent_window_tail(monkeypatch):
    runtime = object.__new__(GeneratedTirCallGraphModule)
    runtime.codegen = {
        "device_window_storage": "workspace",
        "persistent_window_resources": {
            "schema":
            "flagmega.persistent-window-resources/v1",
            "storage":
            "workspace",
            "scratch_nbytes":
            4096,
            "allocation_nbytes":
            4352,
            "resources": [{
                "name": "channel", "offset": 4096, "nbytes": 256, "alignment": 256, "initialization": "zero",
                "programs": ["first", "second"]
            }],
        },
    }
    runtime.manifest = {"target": "nvidia-sm90"}
    runtime.runtime_binding = {"pools": [{"name": "workspace", "storage": "workspace", "nbytes": 4096}]}
    runtime.buffer_plan = SimpleNamespace(
        memory_space_map={
            "workspace": SimpleNamespace(kind="global", allocation_scope=SimpleNamespace(value="function")),
        })
    runtime._needs_device_dptr = True
    runtime._device_window = None
    runtime._function_offset_specs = ()
    runtime._mark_loaded = lambda device: None
    monkeypatch.setattr(runtime_module, "_torch", lambda: torch)
    monkeypatch.setattr(runtime_module, "_validate_artifact_device", lambda *args: None)
    monkeypatch.setattr(tle, "allocate_dist_tensor", lambda shape, **kwargs: torch.full(shape, 165, dtype=torch.uint8))

    runtime.load("cpu")
    assert runtime._device_window.numel() == 4352
    scratch = runtime._pool_values["workspace"]
    assert scratch.numel() == 4096
    assert scratch.data_ptr() == runtime._device_window.data_ptr()
    assert (scratch == 165).all()
    assert (runtime._device_window[4096:] == 0).all()
    scratch.fill_(77)
    assert (runtime._device_window[4096:] == 0).all()


@pytest.mark.skipif(torch.version.cuda is None or not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.gpu
def test_symmetric_window_starts_at_the_cuda_allocation_base(monkeypatch):
    monkeypatch.setattr(tle.communication, "enabled", True)
    initialized = []
    monkeypatch.setattr(tle.communication, "init_communicator", lambda: initialized.append(True))
    _live_allocations = [torch.empty(size, dtype=torch.uint8, device="cuda") for size in (257, 513)]
    window = tle.allocate_dist_tensor((3, 64), dtype=torch.float32, device="cuda")

    query = ctypes.CDLL("libcuda.so.1").cuMemGetAddressRange_v2
    query.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t), ctypes.c_uint64]
    query.restype = ctypes.c_int
    base, size = ctypes.c_uint64(), ctypes.c_size_t()
    assert query(ctypes.byref(base), ctypes.byref(size), window.data_ptr()) == 0
    assert window.data_ptr() == base.value
    assert tuple(window.shape) == (3, 64)
    assert window.dtype == torch.float32
    assert initialized == [True]
