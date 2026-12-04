# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Standalone eager.py contracts: grids, bindings, preparation and write guards.

Requires Python 3.10+ and pytest, without a native frontend, launcher, NumPy,
PyTorch, torch-lpu, SDK or device. Eager, read-only cache and descriptor code are
real. Binding and scope tests record the planning boundary; prewarming and
plan-entry guards use the real LocalBufferPlan. test_eager_launcher.py
retains launcher integration checks with real planning and queued copies.
"""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
from evas_test_support import BACKEND_ROOT
from evas_test_support.buffer_runtime import Device, Runtime, Tensor

I32_MAX = 2**31 - 1


@pytest.fixture
def env(monkeypatch):
    package_name = "_evas_eager_unit_test"
    package = ModuleType(package_name)
    package.__path__ = [str(BACKEND_ROOT)]
    monkeypatch.setitem(sys.modules, package_name, package)
    modules = {
        name: importlib.import_module(f"{package_name}.{name}")
        for name in ("buffer_bridge", "readonly_data", "eager")
    }
    runtime = Runtime(modules["buffer_bridge"])
    monkeypatch.setattr(Tensor, "runtime", runtime)
    monkeypatch.setitem(sys.modules, "torch", runtime.torch)
    monkeypatch.delenv("EVAS_SDK_ROOT", raising=False)
    plans = []

    class RecordingPlan:

        def __init__(self, signature, values, effects, graph, grid, *, runtime):
            self.signature, self.values = signature, values
            self.effects, self.graph, self.grid, self.runtime = effects, graph, grid, runtime
            self.local_report = {"mode": "local", "prepared_arguments": []}
            self.prepared_cache = None
            plans.append(self)

        def prepare_registered(self):
            self.prepared_cache = modules["readonly_data"].active_cache()
            self.local_report["prepared_arguments"] = list(self.signature)[:1]

        def __enter__(self):
            pytest.fail("preparation must not enter the launch/materialization context")

    local = ModuleType(package_name + ".local_shards")
    local.LocalBufferPlan = RecordingPlan
    monkeypatch.setitem(sys.modules, local.__name__, local)
    try:
        yield SimpleNamespace(**modules, runtime=runtime, local_shards=local, plans=plans)
        assert modules["readonly_data"].active_cache() is None
        assert not modules["readonly_data"]._quarantined
        assert not modules["buffer_bridge"]._quarantined
        assert not runtime.pending
    finally:
        for name in list(sys.modules):
            if name.startswith(package_name + "."):
                sys.modules.pop(name)


@pytest.fixture
def real_planner(env, monkeypatch):
    """Exercise actual prewarming without importing the launcher or an SDK."""
    name = env.local_shards.__name__
    monkeypatch.delitem(sys.modules, name)
    env.local_shards = importlib.import_module(name)
    yield
    assert not env.local_shards._quarantined


@pytest.fixture
def cache(env):
    result = env.readonly_data.ReadonlyDataCache(max_bytes=0)
    try:
        yield result
    finally:
        result.close()


def compiled():
    source = SimpleNamespace(signature={0: "constexpr", 1: "*fp32", 2: "constexpr", 3: "*fp32"},
                             fn=SimpleNamespace(arg_names=["BLOCK", "weight", "SCALE", "out"]))
    # Each program reads the same four weights and writes its own four outputs.
    graph = dict(
        supported=True, abi=True, element_bytes=[4, 4], nodes=[
            dict(op="tt.make_range", start=0, end=4, shape=[4], bits=32),
            dict(op="pid", axis=0, shape=[], bits=32),
            dict(op="const", value=4, shape=[], bits=32),
            dict(op="arith.muli", args=[1, 2], shape=[], bits=32),
            dict(op="tt.splat", args=[3], shape=[4], bits=32),
            dict(op="arith.addi", args=[0, 4], shape=[4], bits=32)
        ], accesses=[
            dict(argument=0, offset=0, mask=-1, write=False, contexts=[]),
            dict(argument=1, offset=5, mask=-1, write=True, contexts=[])
        ])
    metadata = SimpleNamespace(local_access=graph, buffer_access={"supported": True, "roles": ["r", "w"]})
    return SimpleNamespace(src=source, metadata=metadata)


@pytest.mark.parametrize("grid,expected", [
    ((2, ), (2, 1, 1)),
    ((2, 3), (2, 3, 1)),
    ((2, 3, 4), (2, 3, 4)),
    ((0, ), (0, 1, 1)),
    ((2, 0, 3), (2, 0, 3)),
    ((0, I32_MAX), (0, I32_MAX, 1)),
    ((I32_MAX - 16, ), (I32_MAX - 16, 1, 1)),
])
def test_grid_normalization_and_scheduling_boundaries(env, grid, expected):
    assert env.eager.canonical_grid(grid) == expected


def test_grid_accepts_integer_index_protocol_and_single_pass_iterables(env):

    class Dimension:

        def __index__(self):
            return 2

    assert env.eager.canonical_grid(iter((Dimension(), 3))) == (2, 3, 1)


@pytest.mark.parametrize("grid,error,diagnostic", [
    ((), ValueError, "one to three"),
    ((1, 1, 1, 1), ValueError, "one to three"),
    ((-1, ), ValueError, "non-negative"),
    ((1, -1), ValueError, "non-negative"),
    ((I32_MAX + 1, ), OverflowError, "exceeds i32"),
    ((0, I32_MAX + 1), OverflowError, "exceeds i32"),
    ((I32_MAX - 15, ), OverflowError, "scheduling range"),
    ((65536, 32768), OverflowError, "scheduling range"),
    ((1.0, ), TypeError, None),
    (("1", ), TypeError, None),
])
def test_invalid_grids_are_rejected(env, grid, error, diagnostic):
    with pytest.raises(error, match=diagnostic):
        env.eager.canonical_grid(grid)


@pytest.mark.parametrize("overrides,diagnostic", [
    ({"to_ttsharedir": True}, "Frontend-only IR"),
    ({"local_access": None}, "verified local access"),
    ({"local_access": {"abi": False}}, "verified local access"),
    ({"buffer_access": None}, "verified local access"),
    ({"buffer_access": {"supported": False}}, "verified local access"),
])
def test_invalid_preparation_metadata_fails_before_planning(env, cache, overrides, diagnostic):
    artifact = compiled()
    artifact.metadata.__dict__.update(overrides)
    with pytest.raises(ValueError, match=diagnostic):
        env.eager.prepare_for_kernel(artifact, [object(), object()], grid=(2, ), cache=cache)
    assert not env.plans and not env.runtime.allocations and not env.runtime.copies


@pytest.mark.parametrize("form", ["full", "compact", "names", "indices", "mixed"])
@pytest.mark.parametrize("named_signature", [False, True])
def test_preparation_binds_original_indices_across_interleaved_constexprs(env, cache, form, named_signature):
    weight, out = object(), object()
    artifact = compiled()
    if named_signature:
        artifact.src.signature = dict(zip(artifact.src.fn.arg_names, artifact.src.signature.values()))
    arguments = {
        "full": [128, weight, 2, out],
        "compact": [weight, out],
        "names": {"BLOCK": 128, "weight": weight, "SCALE": 2, "out": out},
        "indices": {1: weight, 3: out},
        "mixed": {1: object(), "weight": weight, 3: out},
    }[form]
    report = env.eager.prepare_for_kernel(artifact, arguments, grid=(2, 3), cache=cache, runtime=env.runtime)
    plan, = env.plans
    assert plan.signature == {1: "*fp32", 3: "*fp32"}
    assert plan.values == [weight, out]
    assert plan.effects is artifact.metadata.buffer_access
    assert plan.graph is artifact.metadata.local_access
    assert plan.grid == (2, 3, 1) and plan.runtime is env.runtime
    assert plan.prepared_cache is cache
    assert report == {"mode": "local", "prepared_arguments": [1]}
    assert not env.runtime.allocations and not env.runtime.copies


def test_indexed_ir_source_needs_no_python_function(env, cache):
    weight, out = object(), object()
    artifact = compiled()
    artifact.src = SimpleNamespace(signature={0: "*fp32", 1: "*fp32"})
    report = env.eager.prepare_for_kernel(artifact, {0: weight, 1: out}, grid=(2, ), cache=cache)
    assert env.plans[0].values == [weight, out]
    assert report["prepared_arguments"] == [0]


def test_runtime_scalars_keep_zero_false_and_original_argument_positions(env, cache):
    weight, out = object(), object()
    artifact = compiled()
    artifact.src.signature = {0: "constexpr", 1: "*fp32", 2: "i32", 3: "*fp32", 4: "i1"}
    artifact.src.fn.arg_names = ["BLOCK", "weight", "n", "out", "enabled"]
    artifact.metadata.buffer_access["roles"] = ["r", "none", "w", "none"]
    env.eager.prepare_for_kernel(artifact, [weight, 0, out, False], grid=(2, ), cache=cache)
    plan, = env.plans
    assert plan.signature == {1: "*fp32", 2: "i32", 3: "*fp32", 4: "i1"}
    assert plan.values == [weight, 0, out, False]
    assert plan.values[1] is not plan.values[3]


@pytest.mark.parametrize("arguments,error", [({1: object()}, KeyError), ([object()], IndexError)])
def test_missing_runtime_arguments_fail_before_planning(env, cache, arguments, error):
    with pytest.raises(error):
        env.eager.prepare_for_kernel(compiled(), arguments, grid=(2, ), cache=cache)
    assert not env.plans and not env.runtime.allocations


def test_preparation_requires_an_explicit_or_active_cache(env):
    with pytest.raises(ValueError, match="Provide or activate"):
        env.eager.prepare_for_kernel(compiled(), [object(), object()], grid=(2, ))
    assert not env.plans


@pytest.mark.parametrize("explicit", [False, True])
def test_cache_selection_and_parent_scope_restoration(env, cache, explicit):
    parent = env.readonly_data.ReadonlyDataCache(max_bytes=0)
    with parent.activate():
        env.eager.prepare_for_kernel(compiled(), [object(), object()], grid=(2, ), cache=cache if explicit else None)
        assert env.plans[0].prepared_cache is (cache if explicit else parent)
        assert env.readonly_data.active_cache() is parent
    assert env.readonly_data.active_cache() is None
    parent.close()


def test_preparation_failure_restores_the_parent_cache(env, cache, monkeypatch):
    parent = env.readonly_data.ReadonlyDataCache(max_bytes=0)

    def fail(plan):
        assert env.readonly_data.active_cache() is cache
        raise RuntimeError("injected preparation failure")

    monkeypatch.setattr(env.local_shards.LocalBufferPlan, "prepare_registered", fail)
    with parent.activate():
        with pytest.raises(RuntimeError, match="injected preparation failure"):
            env.eager.prepare_for_kernel(compiled(), [object(), object()], grid=(2, ), cache=cache)
        assert env.readonly_data.active_cache() is parent
    parent.close()


def test_empty_grid_does_not_construct_or_prepare_a_plan(env, cache):
    report = env.eager.prepare_for_kernel(compiled(), [object(), object()], grid=(0, ), cache=cache)
    assert report == {"mode": "empty", "prepared_arguments": []}
    assert not env.plans and not env.runtime.allocations and not env.runtime.copies


def test_invalid_grid_fails_before_planning(env, cache):
    with pytest.raises(ValueError, match="non-negative"):
        env.eager.prepare_for_kernel(compiled(), [object(), object()], grid=(-1, ), cache=cache)
    assert not env.plans and not env.runtime.allocations


def test_no_cache_or_no_registrations_needs_no_pointer_inspection(env, cache):
    normal = SimpleNamespace(raw_pointers=[123])
    assert env.eager.validate_registered_writes(normal) is None
    with cache.activate():
        assert env.eager.validate_registered_writes(normal) is cache


@pytest.mark.parametrize("begin,end,overlaps", [
    (-8, 8, True),
    (8, 24, True),
    (-16, 0, False),
    (16, 32, False),
    (24, 32, False),
    (8, 8, False),
])
def test_registered_write_ranges_use_half_open_byte_intervals(env, cache, begin, end, overlaps):
    root = Tensor(range(4))
    cache.register(root, immutable=True)
    address = root.data_ptr()
    descriptor = SimpleNamespace(physical_ranges=((address + begin, address + end), ))
    normal = SimpleNamespace(device=root.device, raw_pointers=[], roles=["w"], runtime=env.runtime,
                             groups={0: {"write": True, "descriptor": descriptor}})
    with cache.activate():
        if overlaps:
            with pytest.raises(ValueError, match="registered immutable"):
                env.eager.validate_registered_writes(normal)
        else:
            assert env.eager.validate_registered_writes(normal) is cache
    assert not env.runtime.allocations and not env.runtime.copies


@pytest.mark.parametrize("role", ["r", "w"])
def test_raw_pointers_are_rejected_before_the_readonly_shortcut(env, cache, role):
    root = Tensor(range(4))
    cache.register(root, immutable=True)
    normal = SimpleNamespace(raw_pointers=[root.data_ptr()], roles=[role], groups={})
    with cache.activate(), pytest.raises(ValueError, match="Raw-pointer"):
        env.eager.validate_registered_writes(normal)


def test_readonly_checks_skip_registered_descriptors_when_all_groups_are_readonly(env, monkeypatch):
    weight = Tensor(range(4), split=0)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=32).register(weight, immutable=True)
    normal = env.buffer_bridge.AutoBufferPlan({0: "*fp32"}, [weight], {"supported": True, "roles": ["r"]}, env.runtime)
    monkeypatch.setattr(env.runtime, "describe", lambda _: pytest.fail("read-only groups need no alias query"))
    with cache.activate():
        assert env.eager.validate_registered_writes(normal) is cache
    assert not env.runtime.allocations and not env.runtime.copies and not env.runtime.waits
    cache.close()


def test_unknown_effects_cannot_skip_registered_write_protection(env):
    weight = Tensor(range(4))
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=0).register(weight, immutable=True)
    normal = env.buffer_bridge.AutoBufferPlan({0: "*fp32"}, [weight], None, env.runtime)
    with cache.activate(), pytest.raises(ValueError, match="registered immutable"):
        env.eager.validate_registered_writes(normal)
    assert not env.runtime.allocations and not env.runtime.copies
    cache.close()


def test_virtual_addresses_on_distinct_devices_are_not_aliases(env, monkeypatch):
    weight, out = Tensor(range(4)), Tensor([0] * 8)
    registered = Tensor(out, device=Device(index=1))
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64).register(registered, immutable=True)
    effects = {"supported": True, "roles": ["r", "w"]}
    normal = env.buffer_bridge.AutoBufferPlan({0: "*fp32", 1: "*fp32"}, [weight, out], effects, env.runtime)
    monkeypatch.setattr(env.runtime, "describe", lambda _: pytest.fail("unrelated devices need no alias query"))
    with cache.activate():
        assert env.eager.validate_registered_writes(normal) is cache
    cache.close()


@pytest.mark.usefixtures("real_planner")
def test_prewarm_accepts_indexed_ir_source_without_a_python_function(env):
    weight, out = Tensor(range(4), split=0), Tensor([-1] * 8)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=32).register(weight, immutable=True)
    artifact = compiled()
    artifact.src = SimpleNamespace(signature={0: "*fp32", 1: "*fp32"})
    report = env.eager.prepare_for_kernel(artifact, {0: weight, 1: out}, grid=(2, ), cache=cache, runtime=env.runtime)
    assert report["prepared_arguments"] == [0]
    assert [replica.logical() for replica in cache.acquire(weight)] == [list(range(4))] * 2
    assert out.logical() == [-1] * 8
    assert not any(source is out for _, source in env.runtime.copies)
    cache.close()


@pytest.mark.usefixtures("real_planner")
def test_prewarm_shared_fallback_does_not_prepare_registered_inputs_or_outputs(env):
    weight, out = Tensor(range(4), split=0), Tensor([-1] * 8)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=32).register(weight, immutable=True)
    artifact = compiled()
    artifact.metadata.local_access["supported"] = False
    artifact.metadata.local_access["reason"] = "unsupported address expression"
    report = env.eager.prepare_for_kernel(artifact, [weight, out], grid=(2, ), cache=cache, runtime=env.runtime)
    assert report["mode"] == "shared" and report["prepared_arguments"] == []
    assert "unsupported address expression" in report["reason"]
    assert not env.runtime.allocations and not env.runtime.copies and not env.runtime.waits
    assert out.logical() == [-1] * 8
    assert cache.stats["resident_bytes"] == 0
    cache.close()


@pytest.mark.usefixtures("real_planner")
@pytest.mark.parametrize("role", ["r", "w"])
def test_raw_pointers_cannot_bypass_registered_data_checks(env, role):
    weight = Tensor(range(4))
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64).register(weight, immutable=True)
    effects = dict(supported=True, roles=[role])
    with cache.activate(), pytest.raises(ValueError, match="Raw-pointer"):
        env.local_shards.make_buffer_plan({0: "*fp32"}, [weight.data_ptr()], effects)
    cache.close()
