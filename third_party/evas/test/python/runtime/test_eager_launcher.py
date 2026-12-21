# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""SDK-free eager launcher checks with queued copies and two physical CPU shards.

Load the backend Python files directly so these tests also run on Python 3.10
without a native Triton build. The SDK entry point is simulated, not the planner
or generated argument bindings. These tests do not establish hardware accuracy.
Cache-only contracts are covered independently in test_readonly_data.py.
Independent eager API, prewarming and write-guard checks live in test_eager.py.
"""

import importlib
import math
import sys
from types import ModuleType, SimpleNamespace

import pytest
from evas_test_support import BACKEND_ROOT
from evas_test_support.buffer_runtime import Runtime, Tensor, array


@pytest.fixture
def env(monkeypatch, tmp_path):
    sdk = tmp_path / "sdk"
    for relative in ("base_env/hgss/bin", "base_env/hgss/include", "base_env/hgss/dev/include/devrt",
                     "base_env/hgss/misc/include", "application/visa/include"):
        (sdk / relative).mkdir(parents=True)
    (sdk / "base_env/hgss/bin/evcc").write_text("#!/bin/sh\nexit 0\n")
    (sdk / "base_env/hgss/bin/evcc").chmod(0o700)
    monkeypatch.setenv("EVAS_SDK_ROOT", str(sdk))
    package_name = "_evas_eager_runtime_test"
    package = ModuleType(package_name)
    package.__path__ = [str(BACKEND_ROOT)]
    monkeypatch.setitem(sys.modules, package_name, package)
    cache_module = ModuleType("triton.runtime.cache")
    cache_module.get_cache_manager = lambda _: SimpleNamespace(get_file=lambda _: "/unused")
    monkeypatch.setitem(sys.modules, "triton.runtime.cache", cache_module)
    modules = {
        name: importlib.import_module(f"{package_name}.{name}")
        for name in ("buffer_bridge", "local_shards", "readonly_data", "eager", "launcher")
    }
    runtime = Runtime(modules["buffer_bridge"])
    monkeypatch.setattr(Tensor, "runtime", runtime)
    monkeypatch.setitem(sys.modules, "torch", runtime.torch)
    result = SimpleNamespace(**modules, runtime=runtime)
    yield result
    assert not modules["readonly_data"]._quarantined
    assert not modules["local_shards"]._quarantined
    assert not modules["buffer_bridge"]._quarantined
    for name in list(sys.modules):
        if name.startswith(package_name + "."):
            del sys.modules[name]


def contract():
    # Each program reads all four weights, then writes its own four output values.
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
    effects = dict(supported=True, roles=["r", "w"])
    return effects, graph


def compiled():
    effects, graph = contract()
    src = SimpleNamespace(signature={0: "constexpr", 1: "*fp32", 2: "*fp32"},
                          fn=SimpleNamespace(arg_names=["BLOCK", "weight", "out"]), constants={0: 4})
    metadata = SimpleNamespace(buffer_access=effects, local_access=graph)
    return SimpleNamespace(src=src, metadata=metadata)


def bind_launcher(env, monkeypatch):
    effects, graph = contract()
    metadata = (0, 0, 0, 1, 1, 1, "kernel", effects, graph)
    launch = env.launcher.compile_module({1: "*fp32", 2: "*fp32"}, {0: 4},
                                         "MODULE_NAME_PLACEHOLDER DEVICE_INDEX_PLACEHOLDER KERNEL",
                                         ["BLOCK", "weight", "out"], "KERNEL", use_local_abi=True)
    original = env.local_shards.make_buffer_plan
    monkeypatch.setattr(env.launcher, "make_buffer_plan",
                        lambda *args, **kwargs: original(*args, runtime=env.runtime, **kwargs))
    calls = []

    def device_launch(key, name, path, elf, packed, device_index):
        assert not env.runtime.pending, "kernel started before copy completion"
        grid = packed[:3]
        values = packed[8:]
        assert len(values) == 8  # two original pointers plus six hidden ABI values
        b0, c0, b1, bo0, bo1, c1, co0, co1 = values
        total = math.prod(grid)
        split = (total + 1) // 2
        for pid in range(total):
            die = int(pid >= split)
            weights = array((b0, b1)[die], 4)
            origin = (co0, co1)[die]
            output = array((c0, c1)[die], (pid + 1) * 4 - origin)
            output[pid * 4 - origin:(pid + 1) * 4 - origin] = [value + pid * 100 for value in weights]
        calls.append(values)

    monkeypatch.setattr(env.launcher, "_launch_cached_module", device_launch)

    def run(weight, out, grid=2, enter=None):
        launch(grid, 1, 1, None, b"elf", metadata, None, enter, None, 4, weight, out)

    return run, calls


def check_result(out, weight, programs):
    expected = [value + p * 100 for p in range(programs) for value in weight.logical()]
    assert out.logical()[:programs * 4] == expected


def test_eager_cold_then_hot_reuses_both_ddr_copies(env, monkeypatch):
    weight, out = Tensor(range(4), split=0), Tensor([-1] * 8)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64)
    cache.register(weight, immutable=True)
    assert not env.runtime.allocations
    run, calls = bind_launcher(env, monkeypatch)
    with cache.activate():
        run(weight, out)
        check_result(out, weight, 2)
        ready = cache.stats
        first = (calls[-1][0].data_ptr(), calls[-1][2].data_ptr())
        run(weight, out)
        check_result(out, weight, 2)
        assert first == (calls[-1][0].data_ptr(), calls[-1][2].data_ptr())
    assert ready["copies"] == cache.stats["copies"] == 2
    assert sum(source is weight for _, source in env.runtime.copies) == 2
    assert cache.stats["resident_bytes"] == 32
    cache.close()


def test_unregistered_dynamic_data_is_refreshed_on_every_launch(env, monkeypatch):
    weight, out = Tensor(range(4), split=0), Tensor([0] * 8)
    run, _ = bind_launcher(env, monkeypatch)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64)
    with cache.activate():
        run(weight, out)
        check_result(out, weight, 2)
        weight.assign(range(9, 13))
        run(weight, out)
        check_result(out, weight, 2)
    assert cache.stats["copies"] == 0
    cache.close()


def test_grid_change_prepares_only_the_new_consumer_die(env, monkeypatch):
    weight, out = Tensor(range(4), split=0), Tensor([0] * 8)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64).register(weight, immutable=True)
    run, calls = bind_launcher(env, monkeypatch)
    with cache.activate():
        run(weight, out, grid=1)
        check_result(out, weight, 1)
        assert cache.stats["copies"] == 1
        assert calls[-1][0].data_ptr() == calls[-1][2].data_ptr()
        run(weight, out, grid=2)
        check_result(out, weight, 2)
        assert cache.stats["copies"] == 2
    cache.close()


@pytest.mark.parametrize("form", ["full", "compact", "names", "indices"])
@pytest.mark.parametrize("named_signature", [False, True])
def test_explicit_prewarm_keeps_constexpr_indices_and_does_not_touch_outputs(env, monkeypatch, form, named_signature):
    weight, out = Tensor(range(4), split=0), Tensor([-1] * 8)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64).register(weight, immutable=True)
    args = {
        "full": [4, weight, out], "compact": [weight, out], "names": {"weight": weight, "out": out}, "indices":
        {1: weight, 2: out}
    }[form]
    artifact = compiled()
    if named_signature:
        artifact.src.signature = dict(zip(artifact.src.fn.arg_names, artifact.src.signature.values()))
    report = env.eager.prepare_for_kernel(artifact, args, grid=(2, ), cache=cache, runtime=env.runtime)
    assert report["prepared_arguments"] == [1]
    assert len(env.runtime.allocations) == 2
    assert not any(source is out for _, source in env.runtime.copies)
    assert out.logical() == [-1] * 8
    run, _ = bind_launcher(env, monkeypatch)
    with cache.activate():
        run(weight, out)
    check_result(out, weight, 2)
    assert cache.stats["copies"] == 2
    cache.close()


def test_mutation_requires_invalidation_and_register_again(env, monkeypatch):
    weight, out = Tensor(range(4), split=0), Tensor([0] * 8)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64).register(weight, immutable=True)
    run, calls = bind_launcher(env, monkeypatch)
    with cache.activate():
        run(weight, out)
        weight.assign(range(30, 34))
        with pytest.raises(RuntimeError, match="changed"):
            run(weight, out)
        assert len(calls) == 1
        cache.invalidate(weight)
        cache.register(weight, immutable=True)
        run(weight, out)
        check_result(out, weight, 2)
    cache.close()


def test_writable_alias_of_registration_rejected_before_any_copy(env, monkeypatch):
    weight, out = Tensor(range(4)), Tensor([0] * 8)
    alias = Tensor(out, base=out)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64).register(alias, immutable=True)
    run, calls = bind_launcher(env, monkeypatch)
    with cache.activate(), pytest.raises(ValueError, match="registered immutable"):
        run(weight, out)
    assert not env.runtime.copies and not calls
    cache.close()


def test_native_owner_is_borrowed_without_extra_die1_copy(env, monkeypatch):
    weight, out = Tensor(range(4), die=1), Tensor([0] * 8)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64).register(weight, immutable=True)
    run, calls = bind_launcher(env, monkeypatch)
    with cache.activate():
        run(weight, out)
    check_result(out, weight, 2)
    assert cache.stats["copies"] == 1
    assert calls[0][2].data_ptr() == weight.data_ptr()
    cache.close()


def test_budget_failure_precedes_all_launch_materialization(env, monkeypatch):
    weight, out = Tensor(range(4), split=0), Tensor([0] * 8, split=0)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=31).register(weight, immutable=True)
    run, calls = bind_launcher(env, monkeypatch)
    with cache.activate(), pytest.raises(MemoryError):
        run(weight, out)
    assert not env.runtime.allocations and not calls
    cache.close()


def test_kernel_failure_quarantines_cached_bindings_even_after_cache_close(env, monkeypatch):
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64)
    weight, out = Tensor(range(4), split=0), Tensor([0] * 8)
    cache.register(weight, immutable=True)
    run, _ = bind_launcher(env, monkeypatch)

    def fail(*args, **kwargs):
        env.runtime.fail_sync = True
        raise RuntimeError("kernel failed")

    monkeypatch.setattr(env.launcher, "_launch_cached_module", fail)
    with cache.activate(), pytest.raises(RuntimeError, match="completion failure"):
        run(weight, out)
    cache.close()
    assert env.local_shards._quarantined
    assert any("prepared" in g for g in env.local_shards._quarantined[0].normal.groups.values())
    env.runtime.fail_sync = None
    env.buffer_bridge.recover_buffer_temporaries()
    assert not env.local_shards._quarantined


def test_empty_grid_does_no_work(env, monkeypatch):
    weight, out = Tensor(range(4), split=0), Tensor([0] * 8)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64).register(weight, immutable=True)
    run, calls = bind_launcher(env, monkeypatch)
    with cache.activate():
        run(weight, out, grid=0)
    assert not calls and not env.runtime.allocations
    cache.close()


@pytest.mark.parametrize("register_view", [False, True])
def test_registered_base_preserves_offsets_for_input_views(env, monkeypatch, register_view):
    root = Tensor(range(8), split=0)
    view, out = root[2:6], Tensor([0] * 8)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64).register(view if register_view else root, immutable=True)
    run, calls = bind_launcher(env, monkeypatch)
    with cache.activate():
        run(view, out)
        check_result(out, view, 2)
        replicas = cache.acquire(root)
        assert calls[0][0].data_ptr() == replicas[0].data_ptr() + 8
        assert calls[0][2].data_ptr() == replicas[1].data_ptr() + 8
    assert cache.stats["resident_bytes"] == 64
    cache.close()


def test_registering_a_view_protects_the_whole_root_from_kernel_writes(env, monkeypatch):
    weight, root = Tensor(range(4)), Tensor([0] * 12)
    registered, out = root[:4], root[4:12]
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64).register(registered, immutable=True)
    run, calls = bind_launcher(env, monkeypatch)
    with cache.activate(), pytest.raises(ValueError, match="registered immutable"):
        run(weight, out)
    assert not env.runtime.allocations and not env.runtime.copies and not calls
    cache.close()
