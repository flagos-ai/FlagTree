# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Standalone local-window execution tests with queued copies and real bindings.

Requires Python 3.10+ and pytest, without Triton, NumPy, torch-lpu, an SDK or a
launcher. The production planner and buffer adapter run on the shared simulator;
ctypes kernels check both die pointers, origins, exact writes and copy lifetimes.
"""

import importlib
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest
from evas_test_support import BACKEND_ROOT
from evas_test_support.buffer_runtime import Runtime, Tensor, array


@pytest.fixture
def env(monkeypatch):
    package_name = "_evas_local_shards_test"
    package = ModuleType(package_name)
    package.__path__ = [str(BACKEND_ROOT)]
    monkeypatch.setitem(sys.modules, package_name, package)
    modules = {
        name: importlib.import_module(f"{package_name}.{name}")
        for name in ("access_regions", "buffer_bridge", "local_shards", "readonly_data")
    }
    runtime = Runtime(modules["buffer_bridge"])
    monkeypatch.setattr(Tensor, "runtime", runtime)
    monkeypatch.setitem(sys.modules, "torch", runtime.torch)
    monkeypatch.delenv("EVAS_SDK_ROOT", raising=False)
    try:
        yield SimpleNamespace(**modules, runtime=runtime)
        assert not modules["local_shards"]._quarantined
        assert not modules["buffer_bridge"]._quarantined
        assert not modules["readonly_data"]._quarantined
        assert modules["readonly_data"].active_cache() is None
        assert not runtime.pending
    finally:
        for name in list(sys.modules):
            if name.startswith(package_name + "."):
                sys.modules.pop(name)


def pointwise_graph(stride=1):
    # Four lanes per program; stride=2 leaves holes that must survive write-back.
    return dict(
        supported=True, abi=True, element_bytes=[4, 4], nodes=[
            dict(op="tt.make_range", start=0, end=4, shape=[4], bits=32),
            dict(op="pid", axis=0, shape=[], bits=32),
            dict(op="const", value=4, shape=[], bits=32),
            dict(op="arith.muli", args=[1, 2], shape=[], bits=32),
            dict(op="arith.addi", args=[0, 3], shape=[4], bits=32),
            dict(op="const", value=stride, shape=[], bits=32),
            dict(op="arith.muli", args=[4, 5], shape=[4], bits=32),
        ], accesses=[
            dict(argument=0, offset=6, mask=-1, write=False, contexts=[]),
            dict(argument=1, offset=6, mask=-1, write=True, contexts=[]),
        ])


def plan_for(env, source, out, *, stride=1, graph=None, roles=("r", "w"), grid=(2, 1, 1)):
    return env.local_shards.LocalBufferPlan({1: "*fp32", 3: "*fp32"}, [source, out], dict(supported=True, roles=roles),
                                            pointwise_graph(stride) if graph is None else graph, grid,
                                            runtime=env.runtime)


def execute(plan, *, stride=1, programs=2):
    x0, y0, x1, xo0, xo1, y1, yo0, yo1 = plan.bindings
    split = (programs + 1) // 2
    for pid in range(programs):
        die = int(pid >= split)
        xo, yo = (xo0, xo1)[die], (yo0, yo1)[die]
        last = ((pid + 1) * 4 - 1) * stride
        source = array((x0, x1)[die], last - xo + 1)
        out = array((y0, y1)[die], last - yo + 1)
        for offset in range(pid * 4 * stride, (pid + 1) * 4 * stride, stride):
            out[offset - yo] = source[offset - xo] + 100


def placed(values, placement):
    return Tensor(values, split=0) if placement == "split" else Tensor(values, die=placement)


@pytest.mark.parametrize("source_placement", [0, 1, "split"])
@pytest.mark.parametrize("output_placement", [0, 1, "split"])
def test_each_die_borrows_native_windows_and_only_missing_reads_are_copied(env, source_placement, output_placement):
    source, out = placed(range(8), source_placement), placed([-1] * 8, output_placement)
    plan = plan_for(env, source, out)
    assert plan.local_report["mode"] == "local" and not env.runtime.allocations
    with plan:
        assert not env.runtime.pending
        execute(plan)
        owned = int(source_placement != "split") + int(output_placement != "split")
        assert len(env.runtime.allocations) == owned
    assert out.logical() == [value + 100 for value in range(8)]
    assert len(env.runtime.copies) == owned  # one read copy and/or one output copy-back
    assert not any(s._base is out or s is out for _, s in env.runtime.copies)
    assert not plan.local_temporaries and plan.bindings == [source, out]


def test_proven_writeonly_windows_preserve_holes_without_pre_copy(env):
    source, out = Tensor(range(16)), Tensor([-1] * 16)
    plan = plan_for(env, source, out, stride=2)
    with plan:
        execute(plan, stride=2)
    assert out.logical() == [i + 100 if i % 2 == 0 else -1 for i in range(16)]
    assert not any(s._base is out or s is out for _, s in env.runtime.copies)
    assert len(env.runtime.copies) == 2  # one input window and one strided store copy
    assert env.runtime.copies[-1][0].stride() == (2, )
    assert [tensor.numel() for tensor in env.runtime.allocations] == [7, 7]


def test_views_of_one_root_share_windows_and_keep_each_pointer_origin(env):
    root = Tensor(range(16))
    source, out = root[:8], root[8:16]
    plan = plan_for(env, source, out)
    with plan:
        execute(plan)
    assert root.logical() == list(range(8)) + [value + 100 for value in range(8)]
    assert len(env.runtime.allocations) == 1
    assert len(env.runtime.copies) == 2
    assert env.runtime.allocations[0].numel() == 12


@pytest.mark.parametrize("programs,stride", [(1, 1), (2, 1), (2, 2)])
@pytest.mark.parametrize("root_position", ["source", "output"])
def test_independent_aliases_keep_storage_offsets_in_borrowed_and_owned_windows(env, programs, stride, root_position):
    root = Tensor(range(40))
    alias = Tensor(root[16:])  # detach-like alias: same storage, no Python _base
    source, out = (root, alias) if root_position == "source" else (alias, root)
    assert source._base is out._base is None
    descriptions = [env.runtime.describe(value) for value in (source, out)]
    assert descriptions[0].storage_key == descriptions[1].storage_key
    assert [view.offset_bytes for view in descriptions] == [0, 0]
    plan = plan_for(env, source, out, stride=stride, grid=(programs, ))
    assert plan.local_report["mode"] == "local", plan.local_report
    assert not env.runtime.allocations and not env.runtime.copies
    expected = root.logical()
    for offset in range(0, programs * 4 * stride, stride):
        expected[(16 if root_position == "source" else 0) + offset] = source[offset] + 100
    with plan:
        execute(plan, stride=stride, programs=programs)
    assert root.logical() == expected
    assert len(env.runtime.allocations) == int(programs > 1)
    assert len(env.runtime.copies) == 2 * int(programs > 1)
    assert not plan.local_temporaries and plan.bindings == [source, out]


def test_detached_tail_at_eight_elements_writes_its_own_slice(env):
    root = Tensor(range(16))
    out = Tensor(root[8:])
    plan = plan_for(env, root, out, grid=(1, ))
    with plan:
        execute(plan, programs=1)
    assert root.logical() == list(range(8)) + [100, 101, 102, 103, 12, 13, 14, 15]
    assert not env.runtime.allocations and not env.runtime.copies


@pytest.mark.parametrize("alias_offset,diagnostic", [(4, "cross-die read/write"), (12, "outside the logical root")])
def test_independent_alias_offsets_participate_in_dependency_and_bounds_checks(env, alias_offset, diagnostic):
    root = Tensor(range(16))
    with pytest.raises(ValueError, match=diagnostic):
        plan_for(env, root, Tensor(root[alias_offset:]))
    assert not env.runtime.allocations and not env.runtime.copies


def test_independent_partial_roots_fall_back_without_rebinding(env):
    root = Tensor(range(24))
    source, out = Tensor(root[4:12]), Tensor(root[16:])
    plan = plan_for(env, source, out, grid=(1, ))
    assert plan.local_report["mode"] == "shared"
    with plan:
        assert plan.bindings[:2] == [source, out]
        execute(plan, programs=1)
    assert root.logical() == list(range(16)) + [104, 105, 106, 107, 20, 21, 22, 23]
    assert not env.runtime.allocations and not env.runtime.copies


def test_unverifiable_alias_coordinates_fall_back_without_guessing(env, monkeypatch):
    root = Tensor(range(16))
    out = Tensor(root[8:])
    # Model a runtime whose logical offset cannot be related to its pointer.
    monkeypatch.setattr(out, "storage_offset", lambda: 0)
    plan = plan_for(env, root, out, grid=(1, ))
    assert plan.local_report["mode"] == "shared"
    assert "common root offset" in plan.local_report["reason"]
    with plan:
        execute(plan, programs=1)
    assert root.logical() == list(range(8)) + [100, 101, 102, 103, 12, 13, 14, 15]
    assert not env.runtime.allocations and not env.runtime.copies


def test_later_group_fallback_keeps_original_alias_descriptors(env):
    root = Tensor(range(16))
    out = Tensor(root[8:])
    strided = Tensor(Tensor(range(8))[::2])
    graph = pointwise_graph()
    graph["element_bytes"].append(4)
    graph["accesses"].append(dict(argument=2, offset=6, mask=-1, write=False, contexts=[]))
    plan = env.local_shards.LocalBufferPlan({0: "*fp32", 1: "*fp32", 2: "*fp32"}, [root, out, strided],
                                            dict(supported=True, roles=["r", "w", "r"]), graph, (1, ), env.runtime)
    assert plan.local_report["mode"] == "shared"
    original_view = next(iter(plan.normal.groups.values()))["positions"][1][1]
    assert original_view.root is out and original_view.offset_bytes == 0
    assert not plan.windows and not plan.read_groups
    with plan:
        xs, ys = (array(pointer, 4) for pointer in plan.bindings[:2])
        for lane in range(4):
            ys[lane] = xs[lane] + 100
    assert root.logical() == list(range(8)) + [100, 101, 102, 103, 12, 13, 14, 15]
    assert not env.runtime.allocations and not env.runtime.copies


def test_prepared_independent_read_aliases_keep_offsets_on_both_dies(env):
    root = Tensor(range(40))
    alias = Tensor(root[16:])
    graph = pointwise_graph()
    graph["accesses"][1]["write"] = False
    plan = plan_for(env, alias, root, graph=graph, roles=("r", "r"))
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=160).register(root, immutable=True)
    try:
        with cache.activate():
            for _ in range(2):
                with plan:
                    x0, y0, x1, xo0, xo1, y1, yo0, yo1 = plan.bindings
                    assert (xo0, xo1, yo0, yo1) == (0, 0, 0, 0)
                    for die, (xs, ys) in enumerate(((x0, y0), (x1, y1))):
                        assert xs.data_ptr() - ys.data_ptr() == 16 * root.element_size()
                        begin = die * 4
                        assert list(array(xs, 8))[begin:begin + 4] == list(range(16 + begin, 20 + begin))
                        assert list(array(ys, 8))[begin:begin + 4] == list(range(begin, begin + 4))
        assert len(env.runtime.allocations) == len(env.runtime.copies) == 1
    finally:
        cache.close()


def test_native_torch_detached_alias_keeps_its_actual_storage_offset(monkeypatch, request):
    # Import genuine CPU PyTorch before env installs the SDK-free simulation.
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    torch = pytest.importorskip("torch")
    env = request.getfixturevalue("env")
    monkeypatch.setitem(sys.modules, "torch", torch)
    placement = SimpleNamespace(type="lpu", index=0)

    class PlacedTensor(torch.Tensor):

        @property
        def device(self):
            return placement

        def split_dim(self):
            return -1

        def die_affinity(self):
            return 0

    root = torch.Tensor._make_subclass(PlacedTensor, torch.arange(16, dtype=torch.float32), False)
    # _make_subclass supplies placement while retaining detach's actual storage.
    out = torch.Tensor._make_subclass(PlacedTensor, root[8:].detach(), False)
    assert root._base is out._base is None
    assert out.storage_offset() == 8
    env.runtime.adapter.torch = torch
    monkeypatch.setattr(env.runtime, "synchronize", lambda device: env.runtime.waits.append(device))
    plan = plan_for(env, root, out, grid=(1, ))
    assert plan.local_report["mode"] == "local", plan.local_report
    with plan:
        execute(plan, programs=1)
    assert root.tolist() == list(range(8)) + [100, 101, 102, 103, 12, 13, 14, 15]
    assert not env.runtime.allocations and not env.runtime.copies


def test_single_program_needs_no_die1_window_or_copy(env):
    source, out = Tensor(range(8), split=0), Tensor([-1] * 8, split=0)
    plan = plan_for(env, source, out, grid=(1, 1, 1))
    with plan:
        execute(plan, programs=1)
    assert out.logical() == [100, 101, 102, 103, -1, -1, -1, -1]
    assert not env.runtime.allocations and not env.runtime.copies
    assert all(window["affinity"] == 0 for window in plan.local_report["windows"])


def test_unregistered_inputs_are_refreshed_when_reusing_a_completed_plan(env):
    source, out = Tensor(range(8)), Tensor([-1] * 8)
    plan = plan_for(env, source, out)
    with plan:
        execute(plan)
    source.assign(range(10, 18))
    with plan:
        execute(plan)
    assert out.logical() == list(range(110, 118))
    assert len(env.runtime.copies) == 4
    assert len(plan.local_report["windows"]) == 4


@pytest.mark.parametrize("roles", [("none", "w"), ("r", "r"), ("none", "none")])
def test_access_graph_cannot_bypass_verified_argument_effects(env, roles):
    with pytest.raises(ValueError, match="disagree with argument access roles"):
        plan_for(env, Tensor(range(8)), Tensor([-1] * 8), roles=roles)
    assert not env.runtime.allocations and not env.runtime.copies


@pytest.mark.parametrize("case", ["bounds", "dependence"])
def test_unsafe_local_access_is_an_error_before_any_allocation(env, case):
    root = Tensor(range(8))
    source, out = (root, Tensor([-1] * 4)) if case == "bounds" else (root[:6], root[2:8])
    with pytest.raises(ValueError, match="outside the logical root|cross-die read/write"):
        plan_for(env, source, out)
    assert not env.runtime.allocations and not env.runtime.copies


def test_unsupported_proof_retains_full_buffer_fallback_and_hidden_abi(env):
    source, out = Tensor(range(8), split=0), Tensor([-1] * 8, split=0)
    graph = pointwise_graph()
    graph.update(supported=False, reason="unsupported address expression")
    plan = plan_for(env, source, out, graph=graph)
    assert plan.local_report["mode"] == "shared"
    assert "unsupported address" in plan.local_report["reason"]
    with plan:
        execute(plan)
    assert out.logical() == list(range(100, 108))
    assert len(env.runtime.allocations) == 2 and len(env.runtime.copies) == 3


@pytest.mark.parametrize("phase", ["copy-in", "write-back"])
def test_enqueued_copy_failure_retains_windows_until_recovery(env, monkeypatch, phase):
    source, out = Tensor(range(8)), Tensor([-1] * 8)
    plan = plan_for(env, source, out)
    original = env.runtime.copy

    def enqueue_then_fail(target, value):
        original(target, value)
        is_writeback = target._base is out
        if is_writeback == (phase == "write-back"):
            env.runtime.fail_sync = True
            raise RuntimeError("copy failed after enqueue")

    monkeypatch.setattr(env.runtime, "copy", enqueue_then_fail)
    with pytest.raises(RuntimeError, match="completion failure"):
        with plan:
            execute(plan)
    assert env.local_shards._quarantined == [plan]
    assert plan.local_temporaries and env.runtime.pending
    with pytest.raises(RuntimeError, match="awaiting recovery"):
        plan.__enter__()
    with pytest.raises(RuntimeError, match="completion failure"):
        env.local_shards.recover_local_temporaries()
    assert env.local_shards._quarantined == [plan]
    env.runtime.fail_sync = None
    env.buffer_bridge.recover_buffer_temporaries()
    assert not env.local_shards._quarantined and not plan.local_temporaries
    assert not env.runtime.pending and plan.bindings == [source, out]


def test_borrowed_windows_are_retained_if_kernel_completion_cannot_be_confirmed(env):
    source, out = Tensor(range(8), split=0), Tensor([-1] * 8, split=0)
    plan = plan_for(env, source, out)
    with pytest.raises(RuntimeError, match="completion failure"):
        with plan:
            execute(plan)
            env.runtime.fail_sync = True
            raise RuntimeError("kernel failed")
    assert env.local_shards._quarantined == [plan]
    assert not plan.local_temporaries
    assert all("temporary" in window for window in plan.windows)
    env.runtime.fail_sync = None
    env.local_shards.recover_local_temporaries()
    assert all("temporary" not in window for window in plan.windows)


def test_kernel_failure_skips_owned_output_writeback(env):
    source, out = Tensor(range(8)), Tensor([-1] * 8, die=1)
    plan = plan_for(env, source, out)
    with pytest.raises(RuntimeError, match="kernel failed"):
        with plan:
            execute(plan)
            raise RuntimeError("kernel failed")
    assert out.logical() == [-1] * 4 + list(range(104, 108))
    assert len(env.runtime.copies) == 1  # only the missing input window
    assert not plan.local_temporaries


def test_active_plan_rejects_recursive_entry_without_losing_bindings(env):
    plan = plan_for(env, Tensor(range(8)), Tensor([-1] * 8))
    with plan:
        pointers = list(plan.bindings)
        with pytest.raises(RuntimeError, match="plan is active"):
            plan.__enter__()
        assert plan.bindings == pointers
        execute(plan)


def test_singleton_split_borrows_native_window_without_calling_unzip(env, monkeypatch):
    # Native singleton split storage has one logical extent on die 0 rather
    # than two unzip-able pieces; model that placement directly.
    source, out = Tensor([7]), Tensor([-1])
    source._split = out._split = 0
    graph = pointwise_graph()
    graph["nodes"].extend([
        dict(op="const", value=1, shape=[], bits=32),
        dict(op="arith.cmpi", args=[6, 7], predicate="slt", shape=[4], bits=1),
    ])
    for access in graph["accesses"]:
        access["mask"] = 8

    def reject_unzip(_):
        raise RuntimeError("split_dim's size of source tensor to be unziped must >= 2")

    monkeypatch.setattr(env.runtime.torch.ops.lpu, "unzip_double_die_tensor", reject_unzip)
    plan = plan_for(env, source, out, graph=graph)
    with plan:
        assert not env.runtime.pending
        x0, y0 = plan.bindings[:2]
        array(y0, 1)[0] = array(x0, 1)[0] + 100
    assert out.logical() == [107]
    assert not env.runtime.allocations and not env.runtime.copies
    assert all(window["borrowed"] for window in plan.local_report["windows"])


def test_shared_fallback_cannot_reenter_before_full_buffer_recovery(env, monkeypatch):
    graph = pointwise_graph()
    graph.update(supported=False, reason="unsupported address expression")
    plan = plan_for(env, Tensor(range(8), split=0), Tensor([-1] * 8, split=0), graph=graph)
    original = env.runtime.copy

    def fail(target, source):
        original(target, source)
        env.runtime.fail_sync = True
        raise RuntimeError("copy failed after enqueue")

    monkeypatch.setattr(env.runtime, "copy", fail)
    with pytest.raises(RuntimeError, match="completion failure"):
        plan.__enter__()
    allocations = len(env.runtime.allocations)
    with pytest.raises(RuntimeError, match="awaiting recovery"):
        plan.__enter__()
    assert len(env.runtime.allocations) == allocations
    assert env.buffer_bridge._quarantined == [plan.normal]
    env.runtime.fail_sync = None
    env.buffer_bridge.recover_buffer_temporaries()
    assert not plan.normal.temporaries


def test_window_outside_its_die_shard_writes_only_its_logical_slice(env):
    source, out = Tensor(range(8)), Tensor([-1] * 16, split=0)
    plan = plan_for(env, source, out)
    with plan:
        execute(plan)
    assert out.logical() == list(range(100, 108)) + [-1] * 8
    assert len(env.runtime.allocations) == 2 and len(env.runtime.copies) == 2
    target, _ = env.runtime.copies[-1]
    assert target.storage_offset() == 4 and target.numel() == 4


def test_hundreds_of_fragmented_stores_use_one_strided_copy(env):
    block = 600
    source, out = Tensor(range(block * 4)), Tensor([-1] * (block * 4))
    graph = pointwise_graph(stride=2)
    graph["nodes"][0].update(end=block, shape=[block])
    graph["nodes"][2]["value"] = block
    for index in (4, 6):
        graph["nodes"][index]["shape"] = [block]
    plan = plan_for(env, source, out, graph=graph)
    assert plan.local_report["mode"] == "local"
    with plan:
        x0, y0, x1, xo0, xo1, y1, yo0, yo1 = plan.bindings
        for die in (0, 1):
            origin = die * block * 2
            xs = array((x0, x1)[die], origin + block * 2 - (xo0, xo1)[die] - 1)
            ys = array((y0, y1)[die], origin + block * 2 - (yo0, yo1)[die] - 1)
            for offset in range(origin, origin + block * 2, 2):
                ys[offset - (yo0, yo1)[die]] = xs[offset - (xo0, xo1)[die]] + 100
    assert out.logical() == [i + 100 if i % 2 == 0 else -1 for i in range(block * 4)]
    assert len(env.runtime.copies) == 2
    assert env.runtime.copies[-1][0].shape == (block, )
    assert env.runtime.copies[-1][0].stride() == (2, )


def test_interleaved_die_writes_keep_each_other_values_with_strided_copyback(env):
    block = 600
    source, out = Tensor(range(block * 2)), Tensor([-1] * (block * 2))
    graph = dict(
        supported=True, abi=True, element_bytes=[4, 4], nodes=[
            dict(op='tt.make_range', start=0, end=block, shape=[block], bits=32),
            dict(op='pid', axis=0, shape=[], bits=32),
            dict(op='const', value=2, shape=[], bits=32),
            dict(op='arith.muli', args=[0, 2], shape=[block], bits=32),
            dict(op='arith.addi', args=[3, 1], shape=[block], bits=32),
        ], accesses=[
            dict(argument=0, offset=4, mask=-1, write=False, contexts=[]),
            dict(argument=1, offset=4, mask=-1, write=True, contexts=[])
        ])
    plan = plan_for(env, source, out, graph=graph)
    assert plan.local_report['mode'] == 'local'
    with plan:
        x0, y0, x1, xo0, xo1, y1, yo0, yo1 = plan.bindings
        for die in (0, 1):
            xs = array((x0, x1)[die], block * 2 - 1)
            ys = array((y0, y1)[die], block * 2 - 1)
            for lane in range(block):
                offset = 2 * lane + die
                ys[offset - (yo0, yo1)[die]] = xs[offset - (xo0, xo1)[die]] + 100
    assert out.logical() == list(range(100, block * 2 + 100))
    assert len(env.runtime.copies) == 2
    assert env.runtime.copies[-1][0].stride() == (2, )


def test_access_footprints_memoizes_by_scalar_args_and_isolates_copies(env, monkeypatch):
    graph = {
        "supported":
        True,
        "abi":
        True,
        "element_bytes": [4, 4, 0],
        "nodes": [
            {"op": "tt.make_range", "start": 0, "end": 4, "shape": [4], "bits": 32},
            {"op": "pid", "axis": 0, "shape": [], "bits": 32},
            {"op": "arg", "index": 2, "shape": [], "bits": 32},
            {"op": "arith.muli", "args": [1, 2], "shape": [], "bits": 32},
            {"op": "arith.addi", "args": [0, 3], "shape": [4], "bits": 32},
        ],
        "accesses": [
            {"argument": 0, "offset": 4, "mask": -1, "write": False, "contexts": []},
            {"argument": 1, "offset": 4, "mask": -1, "write": True, "contexts": []},
        ],
    }
    calls = 0
    original = env.local_shards._box_footprints

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(env.local_shards, "_box_footprints", counted)
    first = env.local_shards.access_footprints(graph, [Tensor(range(16)), Tensor(range(16)), 4], (2, 1, 1))
    assert calls == 2
    # Different pointer tensors with the same scalar arguments & grid hit cache.
    second = env.local_shards.access_footprints(graph, [Tensor(range(32)), Tensor(range(32)), 4], (2, 1, 1))
    assert calls == 2
    assert set(second[0][0]["read"]) == {0, 1, 2, 3}
    assert set(second[1][1]["write"]) == {4, 5, 6, 7}
    # Mutating a returned Footprint must not corrupt cached entries.
    first[0][0]["read"].spans.clear()
    third = env.local_shards.access_footprints(graph, [Tensor(range(16)), Tensor(range(16)), 4], (2, 1, 1))
    assert calls == 2 and set(third[0][0]["read"]) == {0, 1, 2, 3}
    # Changing the scalar stride argument misses and recomputes.
    fourth = env.local_shards.access_footprints(graph, [Tensor(range(32)), Tensor(range(32)), 8], (2, 1, 1))
    assert calls == 4 and set(fourth[1][1]["write"]) == {8, 9, 10, 11}


def test_access_footprints_cache_eviction_grid_and_error_isolation(env, monkeypatch):
    graph = {
        "supported":
        True,
        "abi":
        True,
        "element_bytes": [4, 0],
        "nodes": [
            {"op": "tt.make_range", "start": 0, "end": 4, "shape": [4], "bits": 32},
            {"op": "pid", "axis": 0, "shape": [], "bits": 32},
            {"op": "arg", "index": 1, "shape": [], "bits": 32},
            {"op": "arith.muli", "args": [1, 2], "shape": [], "bits": 32},
            {"op": "arith.addi", "args": [0, 3], "shape": [4], "bits": 32},
        ],
        "accesses": [{"argument": 0, "offset": 4, "mask": -1, "write": False, "contexts": []}],
    }
    calls = 0
    original = env.local_shards._box_footprints

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(env.local_shards, "_box_footprints", counted)
    monkeypatch.setattr(env.local_shards, "_FOOTPRINT_CACHE_MAX", 2)
    env.local_shards._FOOTPRINT_CACHE.clear()

    buf = Tensor(range(64))
    # Populate two entries (stride 4 and stride 8) at grid (2, 1, 1).
    env.local_shards.access_footprints(graph, [buf, 4], (2, 1, 1))
    env.local_shards.access_footprints(graph, [buf, 8], (2, 1, 1))
    assert calls == 4 and len(env.local_shards._FOOTPRINT_CACHE) == 2

    # Touch stride 4 so stride 8 becomes LRU, then insert grid (4, 1, 1) which evicts stride 8.
    env.local_shards.access_footprints(graph, [buf, 4], (2, 1, 1))
    assert calls == 4
    env.local_shards.access_footprints(graph, [buf, 4], (4, 1, 1))
    assert calls == 6 and len(env.local_shards._FOOTPRINT_CACHE) == 2

    # Stride 4 @ (2, 1, 1) is still cached, while evicted stride 8 recomputes.
    env.local_shards.access_footprints(graph, [buf, 4], (2, 1, 1))
    assert calls == 6
    env.local_shards.access_footprints(graph, [buf, 8], (2, 1, 1))
    assert calls == 8

    # Different argument count (extra trailing unused arg) must not collide.
    extra = env.local_shards.access_footprints(graph, [buf, 8, 99], (2, 1, 1))
    assert len(extra[0]) == 3 and calls == 10

    # Unsupported graphs and non-integer scalar args bypass cache and raise every time.
    for _ in range(2):
        with pytest.raises(env.local_shards.UnsupportedLocalAccess, match="non-integer"):
            env.local_shards.access_footprints(graph, [buf, "bad"], (2, 1, 1))
        with pytest.raises(env.local_shards.UnsupportedLocalAccess, match="disabled"):
            env.local_shards.access_footprints({"supported": False, "reason": "disabled"}, [buf, 4], (2, 1, 1))


def test_negative_proof_cache_memoizes_evaluator_failures_without_polluting_positive_cache(env, monkeypatch):
    # Non-affine division triggers UnsupportedLocalAccess inside _box_footprints.
    graph = {
        "supported":
        True,
        "abi":
        True,
        "element_bytes": [4],
        "nodes": [
            {"op": "pid", "axis": 0, "shape": [], "bits": 32},
            {"op": "const", "value": 3, "shape": [], "bits": 32},
            {"op": "arith.divsi", "args": [0, 1], "shape": [], "bits": 32},
        ],
        "accesses": [{"argument": 0, "offset": 2, "mask": -1, "write": False, "contexts": []}],
    }
    calls = 0
    original = env.local_shards._box_footprints

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(env.local_shards, "_box_footprints", counted)
    env.local_shards._FOOTPRINT_CACHE.clear()
    env.local_shards._NEGATIVE_FOOTPRINT_CACHE.clear()
    buf = Tensor(range(32))
    for _ in range(3):
        with pytest.raises(env.local_shards.UnsupportedLocalAccess, match="non-affine integer division"):
            env.local_shards.access_footprints(graph, [buf], (8, 1, 1))
    assert calls == 1
    assert len(env.local_shards._FOOTPRINT_CACHE) == 0
    assert len(env.local_shards._NEGATIVE_FOOTPRINT_CACHE) == 1


def test_column_split_wide_block_compacts_to_contiguous_row_spans(env):
    # Models fill_neg_inf_kernel: grid=(8, 2), BLOCK=1024, stride_row=2048.
    rows, cols, block = 8, 2048, 1024
    graph = {
        "supported":
        True,
        "abi":
        True,
        "element_bytes": [4],
        "nodes": [
            {"op": "pid", "axis": 0, "shape": [], "bits": 32},
            {"op": "pid", "axis": 1, "shape": [], "bits": 32},
            {"op": "const", "value": cols, "shape": [], "bits": 32},
            {"op": "const", "value": block, "shape": [], "bits": 32},
            {"op": "tt.make_range", "start": 0, "end": block, "shape": [block], "bits": 32},
            {"op": "arith.muli", "args": [0, 2], "shape": [], "bits": 32},
            {"op": "arith.muli", "args": [1, 3], "shape": [], "bits": 32},
            {"op": "arith.addi", "args": [6, 4], "shape": [block], "bits": 32},
            {"op": "arith.addi", "args": [5, 7], "shape": [block], "bits": 32},
        ],
        "accesses": [{"argument": 0, "offset": 8, "mask": -1, "write": True, "contexts": []}],
    }
    out = Tensor([-1] * (rows * cols))
    plan = env.local_shards.LocalBufferPlan({0: "*fp32"}, [out], {"supported": True, "roles": ("w", )}, graph,
                                            (rows, 2, 1), runtime=env.runtime)
    assert plan.local_report["mode"] == "local"
    # Each die should compact 1024 strided spans into 8 contiguous row spans (step=1, count=1024).
    for window in plan.windows:
        assert len(window["segments"]) == rows
        assert all(seg.step == 1 and seg.count == block for seg in window["segments"])


def test_2d_tiled_gemm_folds_static_lanes_into_local_windows(env):
    # Models mm_bf16 / w8a8_block_fp8_matmul 2D output tile C[pid_m*BM + lm, pid_n*BN + ln]:
    # grid=(num_n=4, num_m=4), BM=4, BN=4 => M=16, N=16.
    bm, bn, num_m, num_n = 4, 4, 4, 4
    m, n = bm * num_m, bn * num_n
    graph = {
        "supported":
        True,
        "abi":
        True,
        "element_bytes": [4, 0],
        "nodes": [{"op": "pid", "axis": 0, "shape": [], "bits": 32},  # 0: pid_n
                  {"op": "pid", "axis": 1, "shape": [], "bits": 32},  # 1: pid_m
                  {"op": "const", "value": bn, "shape": [], "bits": 32},  # 2: BN
                  {"op": "const", "value": bm, "shape": [], "bits": 32},  # 3: BM
                  {"op": "const", "value": n, "shape": [], "bits": 32},  # 4: stride_cm=N
                  {"op": "tt.make_range", "start": 0, "end": bm, "shape": [bm], "bits": 32},  # 5: lm
                  {"op": "tt.make_range", "start": 0, "end": bn, "shape": [bn], "bits": 32},  # 6: ln
                  {"op": "arith.muli", "args": [1, 3], "shape": [], "bits": 32},  # 7: pid_m * BM
                  {"op": "arith.addi", "args": [7, 5], "shape": [bm], "bits": 32},  # 8: rm
                  {"op": "arith.muli", "args": [0, 2], "shape": [], "bits": 32},  # 9: pid_n * BN
                  {"op": "arith.addi", "args": [9, 6], "shape": [bn], "bits": 32},  # 10: rn
                  {"op": "tt.expand_dims", "args": [8], "axis": 1, "shape": [bm, 1], "bits": 32},  # 11: rm[:, None]
                  {"op": "tt.expand_dims", "args": [10], "axis": 0, "shape": [1, bn], "bits": 32},  # 12: rn[None, :]
                  {"op": "arith.muli", "args": [11, 4], "shape": [bm, 1], "bits": 32},  # 13: rm[:, None] * N
                  {"op": "arith.addi", "args": [13, 12], "shape": [bm, bn], "bits": 32},  # 14: rm*N + rn
                  {"op": "arg", "index": 1, "shape": [], "bits": 32},  # 15: M
                  {"op": "arith.cmpi", "predicate": "slt", "args": [11, 15], "shape": [bm, 1], "bits": 1},  # 16: rm < M
                  ],
        "accesses": [{"argument": 0, "offset": 14, "mask": 16, "write": True, "contexts": []}],
    }
    # Full multiple M=16 -> single contiguous span per die.
    out_full = Tensor([0] * (m * n), split=0)
    plan_full = env.local_shards.LocalBufferPlan({0: "*fp32", 1: "i32"}, [out_full, m],
                                                 {"supported": True, "roles":
                                                  ("w", "none")}, graph, (num_n, num_m, 1), runtime=env.runtime)
    assert plan_full.local_report["mode"] == "local", plan_full.local_report
    assert [(w["begin"], w["end"]) for w in plan_full.windows] == [(0, 128), (128, 256)]
    # Partial tail M=14 -> die 0 gets [0, 128), die 1 gets [128, 224) with zero over-write.
    out_tail = Tensor([0] * (14 * n), split=0)
    plan_tail = env.local_shards.LocalBufferPlan({0: "*fp32", 1: "i32"}, [out_tail, 14],
                                                 {"supported": True, "roles":
                                                  ("w", "none")}, graph, (num_n, num_m, 1), runtime=env.runtime)
    assert plan_tail.local_report["mode"] == "local", plan_tail.local_report
    assert [(w["begin"], w["end"]) for w in plan_tail.windows] == [(0, 128), (128, 224)]


def test_multi_slice_row_loads_merge_into_single_contiguous_span(env):
    # Models D=576 MLA Q loads ([2, 4] + [2, 4] + [2, 2] -> row width 10) where the
    # narrowest slice has width == height (w2=2, height=2) so premature strided-block
    # transposition would otherwise leave unmergeable row+column fragments.
    rows_per_tile, w0, w1, w2 = 2, 4, 4, 2
    row_stride = w0 + w1 + w2
    tile_stride = rows_per_tile * row_stride
    num_tiles = 4  # 2 per die -> height=2 == w2=2
    graph = {
        "supported":
        True,
        "abi":
        True,
        "element_bytes": [4],
        "nodes": [{"op": "pid", "axis": 0, "shape": [], "bits": 32},  # 0
                  {"op": "const", "value": tile_stride, "shape": [], "bits": 32},  # 1
                  {"op": "arith.muli", "args": [0, 1], "shape": [], "bits": 32},  # 2: tile_base
                  {"op": "tt.make_range", "start": 0, "end": rows_per_tile, "shape": [rows_per_tile], "bits": 32},  # 3
                  {"op": "const", "value": row_stride, "shape": [], "bits": 32},  # 4
                  {"op": "arith.muli", "args": [3, 4], "shape": [rows_per_tile], "bits": 32},  # 5
                  {"op": "arith.addi", "args": [2, 5], "shape": [rows_per_tile], "bits": 32},  # 6: row_base
                  {"op": "tt.expand_dims", "args": [6], "axis": 1, "shape": [rows_per_tile, 1], "bits": 32},  # 7
                  {"op": "tt.make_range", "start": 0, "end": w0, "shape": [w0], "bits": 32},  # 8
                  {"op": "tt.expand_dims", "args": [8], "axis": 0, "shape": [1, w0], "bits": 32},  # 9
                  {"op": "arith.addi", "args": [7, 9], "shape": [rows_per_tile, w0], "bits": 32},  # 10: slice0 [0:4]
                  {"op": "const", "value": w0, "shape": [], "bits": 32},  # 11
                  {"op": "arith.addi", "args": [10, 11], "shape": [rows_per_tile, w1], "bits": 32},  # 12: slice1 [4:8]
                  {"op": "const", "value": w0 + w1, "shape": [], "bits": 32},  # 13
                  {"op": "tt.make_range", "start": 0, "end": w2, "shape": [w2], "bits": 32},  # 14
                  {"op": "tt.expand_dims", "args": [14], "axis": 0, "shape": [1, w2], "bits": 32},  # 15
                  {"op": "arith.addi", "args": [15, 13], "shape": [1, w2], "bits": 32},  # 16
                  {"op": "arith.addi", "args": [7, 16], "shape": [rows_per_tile, w2], "bits": 32},  # 17: slice2 [8:9]
                  ],
        "accesses": [
            {"argument": 0, "offset": 10, "mask": -1, "write": False, "contexts": []},
            {"argument": 0, "offset": 12, "mask": -1, "write": False, "contexts": []},
            {"argument": 0, "offset": 17, "mask": -1, "write": False, "contexts": []},
        ],
    }
    buf = Tensor(range(num_tiles * tile_stride), split=0)
    footprints = env.local_shards.access_footprints(graph, [buf], (num_tiles, 1, 1))
    for die in (0, 1):
        spans = footprints[die][0]["read"].spans
        assert len(spans) == 1, spans
        assert (spans[0].start, spans[0].step, spans[0].count) == (die * 2 * tile_stride, 1, 2 * tile_stride)


def test_subsumed_strided_overwrite_collapses_into_enclosing_contiguous_span(env):
    # Models a full contiguous store [0, 64) followed by a strided tail overwrite
    # inside each 16-element row; the strided subset must collapse into one span.
    Footprint, Span = env.access_regions.Footprint, env.access_regions.Span
    fp = Footprint([Span(0, 1, 64)] + [Span(r * 16 + 12, 16, 1) for r in range(4)] + [Span(12, 16, 4)])
    fp.compact()
    assert fp.spans == [Span(0, 1, 64)]


def test_strided_loop_tail_peeling_uses_aligned_step_and_equivalent_domain_key(env):
    # Unaligned range stops with identical element sets must produce identical domain keys.
    assert env.local_shards._domain_key({"k": range(0, 10, 4)}) == env.local_shards._domain_key({"k": range(0, 12, 4)})
    # Loop for k in range(0, 10, 4) with vector lanes [0, 1, 2, 3] masked by k + lane < 10
    # accesses exact elements [0, 10) per pid without off-by-step corruption on the tail k=8.
    graph = {
        "supported":
        True,
        "abi":
        True,
        "element_bytes": [4],
        "nodes": [{"op": "pid", "axis": 0, "shape": [], "bits": 32},  # 0
                  {"op": "const", "value": 0, "shape": [], "bits": 32},  # 1: loop lo
                  {"op": "const", "value": 10, "shape": [], "bits": 32},  # 2: loop hi (unaligned to step 4)
                  {"op": "const", "value": 4, "shape": [], "bits": 32},  # 3: loop step
                  {"op": "iv", "index": 0, "shape": [], "bits": 32},  # 4: k
                  {"op": "tt.make_range", "start": 0, "end": 4, "shape": [4], "bits": 32},  # 5: lane
                  {"op": "arith.addi", "args": [4, 5], "shape": [4], "bits": 32},  # 6: k + lane
                  {"op": "arith.cmpi", "predicate": "slt", "args": [6, 2], "shape": [4], "bits": 1},  # 7: k + lane < 10
                  {"op": "arith.muli", "args": [0, 2], "shape": [], "bits": 32},  # 8: pid * 10
                  {"op": "arith.addi", "args": [8, 6], "shape": [4], "bits": 32},  # 9: pid * 10 + k + lane
                  ],
        "accesses": [{
            "argument": 0,
            "offset": 9,
            "mask": 7,
            "write": True,
            "contexts": [{"kind": "for", "id": 0, "lower": 1, "upper": 2, "step": 3}],
        }],
    }
    buf = Tensor([0] * 20)
    footprints = env.local_shards.access_footprints(graph, [buf], (2, 1, 1))
    assert set(footprints[0][0]["write"]) == set(range(0, 10))
    assert set(footprints[1][0]["write"]) == set(range(10, 20))


def test_local_windows_only_reject_singleton_split_broadcast_roots(env):
    descriptor = env.runtime.describe(Tensor(range(2), split=0))
    assert descriptor.materialize and len(descriptor.pieces) == 2
    broadcast = replace(descriptor, shape=(2, 8), strides=(1, 0))
    assert env.local_shards._is_local_root(broadcast)
    assert not env.local_shards._unwindowable_broadcast(broadcast)
    # Singleton split storage keeps one piece: the SDK cannot split its extent.
    singleton = replace(broadcast, pieces=(descriptor.root, ))
    assert env.local_shards._unwindowable_broadcast(singleton)
    assert not env.local_shards._unwindowable_broadcast(replace(broadcast, shape=(2, 8), strides=(8, 1)))
    assert not env.local_shards._unwindowable_broadcast(replace(singleton, split_dim=-1, affinity=0))


def test_local_plan_rejects_singleton_split_broadcast_during_planning(env):
    source, out = Tensor(range(8), split=0), Tensor([-1] * 8, split=0)
    plan = plan_for(env, source, out)
    descriptor = env.runtime.describe(source)
    merged = [{"read": env.local_shards.Footprint(), "write": env.local_shards.Footprint()} for _ in range(2)]
    broadcast = replace(descriptor, shape=(2, 8), strides=(1, 0))
    singleton = replace(broadcast, pieces=(descriptor.root, ))
    # 82c makes the die-0-only case borrowable without flattening the root.
    merged[0]["read"] = env.access_regions.Footprint([env.access_regions.Span(0, 1, 1)])
    plan._plan_group({"descriptor": singleton, "positions": [(0, singleton)], "write": False}, merged)

    # Writes remain on the shared path even when they are confined to die 0.
    with pytest.raises(env.local_shards.UnsupportedLocalAccess):
        plan._plan_group({"descriptor": singleton, "positions": [(0, singleton)], "write": True}, merged)

    # A die-1 access still needs the shared fallback because singleton storage
    # has no physical die-1 piece.
    merged[1]["read"] = env.access_regions.Footprint([env.access_regions.Span(0, 1, 1)])
    with pytest.raises(env.local_shards.UnsupportedLocalAccess):
        plan._plan_group({"descriptor": singleton, "positions": [(0, singleton)], "write": False}, merged)
    # Ordinary two-shard split broadcasts keep their proven local windows.
    plan._plan_group({"descriptor": broadcast, "positions": [(0, broadcast)], "write": False}, merged)


def test_local_plan_rejects_broadcast_hidden_behind_group_descriptor(env):
    source, out = Tensor(range(8), split=0), Tensor([-1] * 8, split=0)
    plan = plan_for(env, source, out)
    descriptor = env.runtime.describe(source)
    merged = [{"read": env.local_shards.Footprint(), "write": env.local_shards.Footprint()} for _ in range(2)]
    # The group descriptor is the non-broadcast base; the broadcast is position 1.
    base = replace(descriptor, shape=(2, 8), strides=(8, 1), pieces=(descriptor.root, ))
    broadcast = replace(base, strides=(1, 0))
    merged[1]["read"] = env.access_regions.Footprint([env.access_regions.Span(0, 1, 1)])
    with pytest.raises(env.local_shards.UnsupportedLocalAccess):
        plan._plan_group({"descriptor": base, "positions": [(0, base), (1, broadcast)], "write": False}, merged)
