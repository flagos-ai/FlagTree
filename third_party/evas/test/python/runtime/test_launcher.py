# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Launcher routing and resource contracts without Triton, torch-lpu or an SDK."""

import sys
from collections import OrderedDict
from dataclasses import replace
from types import SimpleNamespace

import pytest
from evas_test_support.buffer_runtime import Device, Tensor
from evas_test_support.launcher import metadata


def test_zero_grid_does_not_compile_load_or_call_hooks(launcher, monkeypatch):
    monkeypatch.setattr(launcher, "compile_mod_command", lambda *_: pytest.fail("empty grid compiled a launcher"))
    launch = launcher.compile_module({0: "i32"}, {}, "unused", ["n"], "KERNEL")
    hook = lambda _: pytest.fail("empty grid called a hook")
    assert launch(0, 1, 1, None, b"ELF", metadata(), None, hook, hook, 4) is None


def test_frontend_only_artifact_cannot_create_an_executable_launcher(launcher):
    with pytest.raises(ValueError, match="Frontend-only IR"):
        launcher.EvasLauncher(SimpleNamespace(), SimpleNamespace(to_ttsharedir=True))


@pytest.mark.parametrize("arguments", [(), (1, ), (1, 2, 3, 4)])
def test_argument_count_is_validated_before_sdk_work(launcher, monkeypatch, arguments):
    monkeypatch.setattr(launcher, "compile_mod_command", lambda *_: pytest.fail("invalid arguments reached SDK"))
    launch = launcher.compile_module({1: "*fp32", 2: "*fp32"}, {0: 4}, "unused", ["BLOCK", "x", "result"], "KERNEL")
    with pytest.raises(ValueError, match="argument"):
        launch(1, 1, 1, None, b"ELF", metadata(), None, None, None, *arguments)


def test_failed_module_load_cleans_up_partial_sdk_state(launcher, monkeypatch):
    events = []

    def load(_):
        events.append("load")
        raise RuntimeError("entry lookup failed")

    module = SimpleNamespace(load=load, unload=lambda: events.append("unload"))
    spec = SimpleNamespace(loader=SimpleNamespace(exec_module=lambda _: None))
    monkeypatch.setattr(launcher.importlib.util, "spec_from_file_location", lambda *_: spec)
    monkeypatch.setattr(launcher.importlib.util, "module_from_spec", lambda _: module)
    monkeypatch.setattr(launcher, "_module_cache", OrderedDict())
    with pytest.raises(RuntimeError, match="entry lookup failed"):
        launcher._launch_cached_module("key", "module", "unused.so", b"ELF", ())
    assert events == ["load", "unload"]
    assert not launcher._module_cache and not launcher._active_modules


@pytest.mark.parametrize("during_load", [False, True])
def test_failed_cleanup_preserves_primary_error_and_is_recoverable(launcher, monkeypatch, during_load):
    state = {"cleanup_fails": True}

    def fail(*_):
        raise ValueError("original SDK failure")

    def unload():
        if state["cleanup_fails"]:
            raise RuntimeError("cleanup failed")

    module = SimpleNamespace(load=fail if during_load else lambda _: None, launch=fail, unload=unload)
    monkeypatch.setattr(launcher, "_import_launcher", lambda *_: module)
    with pytest.raises(ValueError, match="original SDK failure"):
        launcher._launch_cached_module("key", "module", "unused.so", b"ELF", (), device_index=1)
    assert not launcher._active_modules and launcher._quarantined_modules
    state["cleanup_fails"] = False
    launcher.recover_launcher_modules()
    assert not launcher._quarantined_modules


def test_nested_load_pressure_evicts_idle_modules_and_keeps_outer_alive(launcher, monkeypatch):
    events = []

    def load_inner(_):
        events.append("load inner")
        if "unload idle" not in events:
            raise MemoryError("device module memory exhausted")

    inner = SimpleNamespace(load=load_inner, launch=lambda: events.append("inner"),
                            unload=lambda: events.append("unload inner"))

    def outer_launch():
        launcher._launch_cached_module("inner", "inner", "unused.so", b"ELF", ())
        assert "unload outer" not in events

    outer = SimpleNamespace(load=lambda _: None, launch=outer_launch, unload=lambda: events.append("unload outer"))
    launcher._module_cache["idle"] = SimpleNamespace(unload=lambda: events.append("unload idle"))
    monkeypatch.setattr(launcher, "_import_launcher", lambda name, _: {"outer": outer, "inner": inner}[name])
    launcher._launch_cached_module("outer", "outer", "unused.so", b"ELF", ())
    assert events == ["load inner", "unload idle", "load inner", "inner"]
    assert list(launcher._module_cache) == ["outer", "inner"] and not launcher._active_modules
    launcher._evict_module()
    launcher._evict_module()


def test_cache_retains_more_than_32_modules_and_evicts_by_recent_use_under_pressure(launcher, monkeypatch):
    live, unloaded = set(), []

    def import_module(key, _):

        def load(_):
            if len(live) == 40:
                raise MemoryError("simulated device code memory exhausted")
            live.add(key)

        def unload():
            live.remove(key)
            unloaded.append(key)

        return SimpleNamespace(load=load, launch=lambda: key, unload=unload)

    monkeypatch.setattr(launcher, "_import_launcher", import_module)
    for key in range(40):
        assert launcher._launch_cached_module(key, key, "unused.so", b"ELF", ()) == key
    assert not unloaded and len(live) == 40
    assert launcher._launch_cached_module(0, 0, "unused.so", b"ELF", ()) == 0
    assert launcher._launch_cached_module(40, 40, "unused.so", b"ELF", ()) == 40
    assert unloaded == [1] and live == set(range(41)) - {1}
    assert not launcher._active_modules
    while launcher._evict_module():
        pass
    assert not live


def test_same_key_recovery_does_not_touch_an_unrelated_failed_module(launcher, monkeypatch):
    bad = SimpleNamespace(unload=lambda: pytest.fail("unrelated module was recovered"))
    old = SimpleNamespace(unload=lambda: None)
    launcher._quarantined_modules.update({id(bad): ("bad", bad), id(old): ("good", old)})
    new = SimpleNamespace(load=lambda _: None, launch=lambda: "ok", unload=lambda: None)
    monkeypatch.setattr(launcher, "_import_launcher", lambda *_: new)
    assert launcher._launch_cached_module("good", "module", "unused.so", b"ELF", ()) == "ok"
    assert list(launcher._quarantined_modules.values()) == [("bad", bad)]
    bad.unload = lambda: None
    launcher.recover_launcher_modules()
    launcher._evict_module()


@pytest.mark.parametrize("unchanged_stat", [False, True])
def test_replacing_host_compiler_invalidates_extension_cache(launcher, monkeypatch, tmp_path, unchanged_stat):
    compiler = tmp_path / "evcc"
    compiler.write_text("first")
    if unchanged_stat:
        # Model filesystems whose rapid equal-sized writes share timestamps.
        tools = sys.modules[launcher.tool_digest.__module__]
        identity = compiler.stat()
        monkeypatch.setattr(tools, "os", SimpleNamespace(stat=lambda _: identity))
    monkeypatch.setattr(launcher, "compile_mod_command", lambda *_: [str(compiler), "-O2"])
    first, _, _ = launcher._launcher_extension("MODULE_NAME_PLACEHOLDER", b"ELF")
    compiler.write_text("other")
    second, _, _ = launcher._launcher_extension("MODULE_NAME_PLACEHOLDER", b"ELF")
    assert first != second


def test_explicit_tensor_device_precedes_current_selection(launcher, monkeypatch):
    torch = SimpleNamespace(lpu=SimpleNamespace(current_device=lambda: pytest.fail("queried unrelated current device")))
    monkeypatch.setitem(sys.modules, "torch", torch)
    used = SimpleNamespace(device=Device("lpu", 1))
    unused = SimpleNamespace(device=Device("lpu", 7))
    assert launcher._device_index({0: "*fp32", 1: "*fp32"}, [used, unused], ["r", "none"]) == 1


def test_epoch100_die_topology_and_total_resources(launcher):
    profile = launcher.hardware.EPOCH100
    assert profile.die_count == 2 and profile.die_ids == (0, 1)
    assert profile.total_clusters == 8 and profile.total_workers == 32
    # The scheduler advances by one die's workers, not by the whole card's count.
    assert profile.workers_per_die == 16 and profile.max_grid_programs == 2147483631
    simulated = replace(profile, clusters_per_die=3, cores_per_cluster=2)
    assert simulated.total_clusters == 6 and simulated.total_workers == 12
    assert simulated.workers_per_die == 6 and simulated.max_grid_programs == 2147483641


@pytest.mark.parametrize("dies", [1, 3, 4])
def test_other_die_counts_cannot_silently_reuse_the_dual_die_abi(launcher, monkeypatch, dies):
    profile = replace(launcher.hardware.EPOCH100, die_count=dies)
    monkeypatch.setattr(launcher.hardware, "EPOCH100", profile)
    with pytest.raises(ValueError, match="two-die hardware profile"):
        launcher._generate_launcher({}, {}, "KERNEL")


def test_nonzero_device_modules_have_isolated_per_device_lru_cache(launcher, monkeypatch):
    events = []
    dev0 = SimpleNamespace(load=lambda _: events.append("load0"), launch=lambda: events.append("launch0"),
                           unload=lambda: events.append("unload0"))
    dev1_a = SimpleNamespace(load=lambda _: events.append("load1a"), launch=lambda: events.append("launch1a"),
                             unload=lambda: events.append("unload1a"))

    def load1b(_):
        events.append("load1b")
        if "unload1a" not in events:
            raise MemoryError("device 1 module memory exhausted")

    dev1_b = SimpleNamespace(load=load1b, launch=lambda: events.append("launch1b"),
                             unload=lambda: events.append("unload1b"))
    modules = {"dev0": dev0, "dev1a": dev1_a, "dev1b": dev1_b}
    monkeypatch.setattr(launcher, "_import_launcher", lambda name, _: modules[name])
    monkeypatch.setattr(launcher, "_module_cache", OrderedDict())
    monkeypatch.setattr(launcher, "_device_module_caches", {})
    monkeypatch.setattr(launcher, "_active_modules", {})
    launcher._launch_cached_module("k", "dev0", "unused", b"ELF", (), device_index=0)
    launcher._launch_cached_module("k", "dev1a", "unused", b"ELF", (), device_index=1)
    launcher._launch_cached_module("k", "dev1a", "unused", b"ELF", (), device_index=1)
    launcher._launch_cached_module("k2", "dev1b", "unused", b"ELF", (), device_index=1)
    assert events == ["load0", "launch0", "load1a", "launch1a", "launch1a", "load1b", "unload1a", "load1b", "launch1b"]
    assert list(launcher._module_cache) == ["k"]
    assert list(launcher._device_module_caches[1]) == [(1, "k2")]
    assert not launcher._active_modules
    assert launcher._evict_module(0) and not launcher._evict_module(0)
    assert launcher._evict_module(1) and not launcher._evict_module(1)


def test_warm_launcher_reuses_extension_cache_without_re_hashing(launcher, monkeypatch):
    calls = []

    def fake_extension(source, image):
        calls.append((source, image))
        return ("key", "module", "unused.so")

    monkeypatch.setattr(launcher, "_launcher_extension", fake_extension)
    monkeypatch.setattr(launcher, "_launch_cached_module", lambda *a, **k: "ok")
    launch = launcher.compile_module({0: "i32"}, {}, "MODULE_NAME_PLACEHOLDER KERNEL DEVICE_INDEX_PLACEHOLDER", ["n"],
                                     "KERNEL")
    for i in range(3):
        assert launch(1, 1, 1, None, b"ELF", metadata(), None, None, None, i) == "ok"
    assert len(calls) == 1


def test_concurrent_launches_do_not_serialize_on_module_cache_lock(launcher, monkeypatch):
    import threading

    barrier = threading.Barrier(2, timeout=5)
    errors = []

    def make_module(name, _):
        return SimpleNamespace(load=lambda _: None, launch=lambda: barrier.wait(), unload=lambda: None)

    monkeypatch.setattr(launcher, "_import_launcher", make_module)
    monkeypatch.setattr(launcher, "_module_cache", OrderedDict())
    monkeypatch.setattr(launcher, "_device_module_caches", {})
    monkeypatch.setattr(launcher, "_active_modules", {})

    def worker(dev):
        try:
            launcher._launch_cached_module(f"k{dev}", f"m{dev}", "unused", b"ELF", (), device_index=dev)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(0, )), threading.Thread(target=worker, args=(1, ))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=6)
    assert not errors
    assert all(not t.is_alive() for t in threads)
    assert not launcher._active_modules
    launcher._evict_module(0)
    launcher._evict_module(1)


def test_extension_cache_invalidates_on_env_device_kernel_elf_and_topology(launcher, monkeypatch):
    calls = []
    current_device = [0]

    def fake_extension(source, image):
        calls.append((source, image))
        return (f"key{len(calls)}", f"mod{len(calls)}", "unused.so")

    monkeypatch.setattr(launcher, "_launcher_extension", fake_extension)
    monkeypatch.setattr(launcher, "_launch_cached_module", lambda *a, **k: "ok")
    monkeypatch.setattr(launcher, "_wait_for_input_stream", lambda _: None)
    monkeypatch.setattr(launcher, "_current_device", lambda: current_device[0])
    monkeypatch.delenv("EVAS_SDK_ROOT", raising=False)
    monkeypatch.delenv("EVAS_GCC_INSTALL_DIR", raising=False)
    template = "MODULE_NAME_PLACEHOLDER KERNEL DEVICE_INDEX_PLACEHOLDER HOST_TO_DEVICE_PLACE_HOLDER DEVICE_TO_HOST_PLACE_HOLDER"
    launch = launcher.compile_module({0: "*fp32", 1: "*fp32"}, {}, template, ["x", "y"], "KERNEL")
    a, b = Tensor(range(4), device=Device("cpu", None)), Tensor(range(4), device=Device("cpu", None))
    effects = dict(supported=True, roles=["r", "w"])
    meta = lambda name: (0, 0, 0, 1, 1, 1, name, effects, None)

    launch(1, 1, 1, None, b"ELF1", meta("k1"), None, None, None, a, b)
    launch(1, 1, 1, None, b"ELF1", meta("k1"), None, None, None, a, b)
    assert len(calls) == 1

    current_device[0] = 1
    launch(1, 1, 1, None, b"ELF1", meta("k1"), None, None, None, a, b)
    assert len(calls) == 2

    monkeypatch.setenv("EVAS_SDK_ROOT", "/sdk/v2")
    launch(1, 1, 1, None, b"ELF1", meta("k1"), None, None, None, a, b)
    assert len(calls) == 3

    monkeypatch.setenv("EVAS_GCC_INSTALL_DIR", "/gcc/13")
    launch(1, 1, 1, None, b"ELF1", meta("k1"), None, None, None, a, b)
    assert len(calls) == 4

    launch(1, 1, 1, None, b"ELF1", meta("k2"), None, None, None, a, b)
    assert len(calls) == 5

    launch(1, 1, 1, None, b"ELF2", meta("k2"), None, None, None, a, b)
    assert len(calls) == 6

    # Aliasing both pointers to one backing storage changes CPU staging topology.
    launch(1, 1, 1, None, b"ELF2", meta("k2"), None, None, None, a, a[1:])
    assert len(calls) == 7

    # Returning to a previously seen combination hits the warm cache again.
    launch(1, 1, 1, None, b"ELF2", meta("k2"), None, None, None, a, b)
    assert len(calls) == 7


def test_device_quarantine_and_recovery_stay_isolated_across_devices(launcher, monkeypatch):
    events = []
    dev0 = SimpleNamespace(load=lambda _: events.append("load0"), launch=lambda: "ok0",
                           unload=lambda: events.append("unload0"))

    def fail_launch():
        raise RuntimeError("device 1 launch failed")

    dev1 = SimpleNamespace(load=lambda _: events.append("load1"), launch=fail_launch,
                           unload=lambda: events.append("unload1"))
    monkeypatch.setattr(launcher, "_import_launcher", lambda name, _: {"m0": dev0, "m1": dev1}[name])
    monkeypatch.setattr(launcher, "_module_cache", OrderedDict())
    monkeypatch.setattr(launcher, "_device_module_caches", {})
    monkeypatch.setattr(launcher, "_active_modules", {})
    monkeypatch.setattr(launcher, "_quarantined_modules", {})

    assert launcher._launch_cached_module("shared_key", "m0", "unused", b"ELF", (), device_index=0) == "ok0"
    with pytest.raises(RuntimeError, match="device 1 launch failed"):
        launcher._launch_cached_module("shared_key", "m1", "unused", b"ELF", (), device_index=1)
    assert list(launcher._quarantined_modules.values()) == [((1, "shared_key"), dev1)]

    launcher.recover_launcher_modules()
    assert not launcher._quarantined_modules
    assert not launcher._device_module_caches[1]
    assert list(launcher._module_cache) == ["shared_key"]
    assert events == ["load0", "load1", "unload1"]
    launcher._evict_module(0)


def test_pending_native_work_keeps_module_quarantined_after_sibling_success(launcher, monkeypatch):
    state = {"pending": True}
    module = SimpleNamespace(has_pending_work=lambda: state["pending"], unload=lambda: None)
    monkeypatch.setattr(launcher, "_active_modules", {"k": 2})
    monkeypatch.setattr(launcher, "_quarantined_modules", {id(module): ("k", module)})

    # Sibling thread finishing cleanly must NOT clear quarantine while another
    # invocation's failed cleanup is still queued inside the native extension.
    launcher._finish_module_use("k", module, failed=False)
    assert id(module) in launcher._quarantined_modules
    assert launcher._active_modules == {"k": 1}

    state["pending"] = False
    launcher._finish_module_use("k", module, failed=False)
    assert id(module) not in launcher._quarantined_modules
    assert not launcher._active_modules


@pytest.mark.parametrize("recover", [False, True])
def test_module_load_exhaustion_evicts_only_idle_modules(launcher, monkeypatch, recover):
    events = []

    def load(image):
        assert image == b"ELF"
        events.append("load")
        if not recover or "unload idle" not in events:
            raise MemoryError("device module memory exhausted")

    active = SimpleNamespace(unload=lambda: pytest.fail("active module must remain loaded"))
    idle = SimpleNamespace(unload=lambda: events.append("unload idle"))
    modules = OrderedDict((("active", active), ("idle", idle)))
    new = SimpleNamespace(load=load, launch=lambda: "launched", unload=lambda: None)
    spec = SimpleNamespace(loader=SimpleNamespace(exec_module=lambda _: None))
    monkeypatch.setattr(launcher, "_module_cache", modules)
    monkeypatch.setattr(launcher, "_active_modules", {"active": 1})
    monkeypatch.setattr(launcher.importlib.util, "spec_from_file_location", lambda *args: spec)
    monkeypatch.setattr(launcher.importlib.util, "module_from_spec", lambda _: new)
    if recover:
        assert launcher._launch_cached_module("new", "unused", "unused", b"ELF", ()) == "launched"
        assert list(modules) == ["active", "new"]
    else:
        with pytest.raises(MemoryError, match="device module memory exhausted"):
            launcher._launch_cached_module("new", "unused", "unused", b"ELF", ())
        assert list(modules) == ["active"]
    assert events == ["load", "unload idle", "load"]
    assert launcher._active_modules == {"active": 1}


def test_automatic_launch_bridges_logical_tensors(launcher, monkeypatch):
    monkeypatch.setattr(launcher, "_launcher_extension", lambda *_: ("key", "module", "unused.so"))
    events = []
    tensor = SimpleNamespace(device=SimpleNamespace(type="lpu", index=0))
    contract = {"roles": ["rw"]}

    class Plan:

        def __init__(self, signature, arguments, access, graph, dimensions):
            assert signature == {0: "*fp32"}
            assert arguments == [tensor] and access is contract and graph is None and dimensions == (1, 1, 1)
            self.bindings = [123]

        def __enter__(self):
            events.append("gather")
            return self

        def __exit__(self, *args):
            events.append("scatter")

    monkeypatch.setattr(launcher, "make_buffer_plan", Plan)
    monkeypatch.setattr(launcher, "get_cache_manager", lambda _: SimpleNamespace(get_file=lambda _: "unused.so"))
    monkeypatch.setattr(launcher, "_wait_for_input_stream", lambda _: None)

    def run(*args, **kwargs):
        bindings = args[4]
        assert bindings[-1] == 123
        events.append("launch")
        return "result"

    monkeypatch.setattr(launcher, "_launch_cached_module", run)
    launch = launcher.compile_module({0: "*fp32"}, {}, "MODULE_NAME_PLACEHOLDER", ["x"], "unused")
    metadata = (0, 0, 0, 1, 1, 1, "kernel", contract, None)
    result = launch(1, 1, 1, None, b"ELF", metadata, None, lambda _: events.append("enter"),
                    lambda _: events.append("exit"), tensor)
    assert result == "result"
    assert events == ["enter", "gather", "launch", "scatter", "exit"]


@pytest.mark.parametrize("copy_fails", [False, True])
def test_sdk_launch_consumes_completed_torch_copies(launcher, monkeypatch, copy_fails):
    monkeypatch.setattr(launcher, "_launcher_extension", lambda *_: ("key", "module", "unused.so"))
    import sys

    events = []
    copied = False
    tensor = SimpleNamespace(device=SimpleNamespace(type="lpu", index=3), dtype="float32", numel=lambda: 1,
                             element_size=lambda: 4, data_ptr=lambda: 128)

    class Event:

        def synchronize(self):
            nonlocal copied
            events.append("complete copy")
            if copy_fails:
                raise RuntimeError("producer copy failed")
            copied = True

    def record():
        events.append("record producer")
        return Event()

    def current(device):
        assert device == 3
        return SimpleNamespace(record_event=record)

    runtime = SimpleNamespace(current_stream=current,
                              synchronize=lambda *a: pytest.fail("must not synchronize the entire device"))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(lpu=runtime))

    class Plan:

        def __init__(self, *args):
            self.bindings = [tensor]

        def __enter__(self):
            events.append("enqueue gather")
            return self

        def __exit__(self, *args):
            events.append("release gather")

    def run(*args, **kwargs):
        assert copied, "SDK must not read a pending tensor copy"
        events.append("SDK launch")

    monkeypatch.setattr(launcher, "make_buffer_plan", Plan)
    monkeypatch.setattr(launcher, "get_cache_manager", lambda _: SimpleNamespace(get_file=lambda _: "unused.so"))
    monkeypatch.setattr(launcher, "_launch_cached_module", run)
    launch = launcher.compile_module({0: "*fp32"}, {}, "MODULE_NAME_PLACEHOLDER", ["x"], "unused")
    metadata = (0, 0, 0, 1, 1, 1, "kernel", {"roles": ["r"]}, None)
    if copy_fails:
        with pytest.raises(RuntimeError, match="producer copy failed"):
            launch(1, 1, 1, None, b"ELF", metadata, None, None, None, tensor)
    else:
        launch(1, 1, 1, None, b"ELF", metadata, None, None, None, tensor)
    expected = ["enqueue gather", "record producer", "complete copy"
                ] + ([] if copy_fails else ["SDK launch"]) + ["release gather"]
    assert events == expected


@pytest.mark.parametrize("cpu_only,grid", [(True, 1), (False, 0)])
def test_sdk_launch_does_not_wait_without_device_work(launcher, monkeypatch, cpu_only, grid):
    monkeypatch.setattr(launcher, "_launcher_extension", lambda *_: ("key", "module", "unused.so"))
    from evas_test_support.buffer_runtime import Device
    tensor = SimpleNamespace(device=SimpleNamespace(type="cpu" if cpu_only else "lpu", index=0), dtype="float32",
                             numel=lambda: 1, element_size=lambda: 4, data_ptr=lambda: 128)
    if cpu_only:
        tensor = Tensor([1], device=Device("cpu", 0))
    monkeypatch.setattr(launcher, "_wait_for_input_stream", lambda _: pytest.fail("no device work to wait for"))
    monkeypatch.setattr(launcher, "get_cache_manager", lambda _: SimpleNamespace(get_file=lambda _: "unused.so"))
    monkeypatch.setattr(launcher, "_launch_cached_module", lambda *a, **k: None)
    launch = launcher.compile_module({0: "*fp32"}, {}, "MODULE_NAME_PLACEHOLDER", ["x"], "unused")
    metadata = (0, 0, 0, 1, 1, 1, "kernel", None, None)
    launch(grid, 1, 1, None, b"ELF", metadata, None, None, None, tensor)


def test_sdk_launch_skips_redundant_input_wait_when_plan_synchronized(launcher, monkeypatch):
    monkeypatch.setattr(launcher, "_launcher_extension", lambda *_: ("key", "module", "unused.so"))
    tensor = SimpleNamespace(device=SimpleNamespace(type="lpu", index=0), dtype="float32", numel=lambda: 1,
                             element_size=lambda: 4, data_ptr=lambda: 128)
    state = {"kernel_synced": False}

    class Plan:

        def __init__(self, *args):
            self.bindings = [tensor]
            self._input_synchronized = False
            self._kernel_synchronized = False

        def __enter__(self):
            self._input_synchronized = True
            return self

        def __exit__(self, *args):
            state["kernel_synced"] = self._kernel_synchronized

    monkeypatch.setattr(launcher, "make_buffer_plan", Plan)
    monkeypatch.setattr(launcher, "_wait_for_input_stream", lambda _: pytest.fail("redundant stream wait"))
    monkeypatch.setattr(launcher, "_launch_cached_module", lambda *a, **k: "ok")
    launch = launcher.compile_module({0: "*fp32"}, {}, "MODULE_NAME_PLACEHOLDER", ["x"], "unused")
    metadata = (0, 0, 0, 1, 1, 1, "kernel", {"roles": ["r"]}, None)
    assert launch(1, 1, 1, None, b"ELF", metadata, None, None, None, tensor) == "ok"
    assert state["kernel_synced"] is True


def test_module_pool_footprint_matches_two_mib_power_of_two_buddy_rounding(launcher):
    two_mib = 2 * 1024 * 1024
    assert launcher._module_pool_footprint(b"ELF") == two_mib
    assert launcher._module_pool_footprint(bytes(two_mib)) == two_mib
    assert launcher._module_pool_footprint(bytes(two_mib + 1)) == 2 * two_mib
    assert launcher._module_pool_footprint(bytes(2 * two_mib)) == 2 * two_mib


def test_proactive_module_budget_evicts_lru_before_load_without_hitting_oom(launcher, monkeypatch):
    two_mib = launcher._MODULE_POOL_MIN_ALLOC_BYTES
    monkeypatch.setattr(launcher, "_MAX_MODULE_CACHE_BYTES", 3 * two_mib)
    monkeypatch.setattr(launcher, "_module_cache", OrderedDict())
    monkeypatch.setattr(launcher, "_device_module_caches", {})
    monkeypatch.setattr(launcher, "_active_modules", {})
    monkeypatch.setattr(launcher, "_module_footprints", {})

    events = []
    live = set()

    def import_module(key, _):

        def load(_):
            assert len(live) < 3, "proactive budget must evict before hitting pool ceiling"
            events.append(f"load {key}")
            live.add(key)

        def unload():
            events.append(f"unload {key}")
            live.remove(key)

        return SimpleNamespace(load=load, launch=lambda: key, unload=unload)

    monkeypatch.setattr(launcher, "_import_launcher", import_module)
    for key in ("m0", "m1", "m2"):
        assert launcher._launch_cached_module(key, key, "unused.so", b"ELF", ()) == key
    assert list(launcher._module_cache) == ["m0", "m1", "m2"]
    # Touch m0 so m1 becomes least recently used.
    assert launcher._launch_cached_module("m0", "m0", "unused.so", b"ELF", ()) == "m0"
    assert launcher._launch_cached_module("m3", "m3", "unused.so", b"ELF", ()) == "m3"
    assert events == ["load m0", "load m1", "load m2", "unload m1", "load m3"]
    assert list(launcher._module_cache) == ["m2", "m0", "m3"]
    while launcher._evict_module():
        pass
    assert not live and not launcher._module_footprints
