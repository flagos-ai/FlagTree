# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Execute production-generated launchers against an instrumented queued SDK stub.

Requires a host C++ compiler and Python headers, without an SDK or device.
"""

import importlib
import shutil
import subprocess
import sys
import sysconfig
from dataclasses import replace
from types import SimpleNamespace

import pytest
from evas_test_support import TEST_ROOT
from evas_test_support.buffer_runtime import Device, Runtime, Tensor
from evas_test_support.launcher import metadata


@pytest.fixture
def native(launcher, monkeypatch, tmp_path):
    """Compile the real generated C++ against an instrumented queued SDK."""
    cxx = shutil.which("g++")
    if cxx is None:
        pytest.skip("g++ is required to check the generated extension")
    header = TEST_ROOT / "python/evas_test_support/launcher_sdk.h"
    (tmp_path / "hpe.h").write_text(header.read_text())
    env = SimpleNamespace(launcher=launcher, modules=[], mode=0, failure="", fail_count=1)

    def command(source, target):
        return [
            cxx, "-O2", "-Wall", "-Werror", "-Wno-unused-variable", "-shared", "-fPIC", "-std=c++17", "-I",
            sysconfig.get_path("include"), "-I",
            str(tmp_path),
            str(source), "-o",
            str(target)
        ]

    def compile_source(source):
        source = source.decode().replace("  return m;", "  PyModule_AddFunctions(m, test_methods);\n  return m;")
        path = tmp_path / "launcher.cc"
        path.write_text(source)
        target = path.with_suffix(".so")
        result = subprocess.run(command(path, target), text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        return target.read_bytes()

    class Cache:

        def __init__(self, key):
            self.root = tmp_path / "cache" / key
            self.root.mkdir(parents=True, exist_ok=True)

        def get_file(self, filename):
            path = self.root / filename
            return str(path) if path.exists() else None

        def put(self, data, filename, binary=False):
            path = self.root / filename
            path.write_bytes(data if isinstance(data, bytes) else data.encode())
            return str(path)

    original = launcher._import_launcher

    def load(name, path):
        module = original(name, path)
        module.test_configure(env.mode, env.failure, env.fail_count)
        env.modules.append(module)
        return module

    monkeypatch.setattr(launcher, "compile_mod_command", command)
    monkeypatch.setattr(launcher, "compile_module_from_src", compile_source)
    monkeypatch.setattr(launcher, "get_cache_manager", Cache)
    monkeypatch.setattr(launcher, "_import_launcher", load)
    yield env
    for module in env.modules:
        module.test_configure(0, "", 1)
    launcher.recover_launcher_modules()
    launcher.release_die_streams()
    for module in env.modules:
        module.unload()
        stats = module.test_stats()
        assert stats["live"] == 0
        assert stats["pending"] == 0
        assert stats["unsafe_frees"] == 0
        assert stats["stream_creates"] == stats["stream_destroys"]


def cpu(values):
    return Tensor(values, device=Device("cpu", None))


def test_cpu_and_scalar_launches_follow_current_lpu_device(native, monkeypatch):
    torch = SimpleNamespace(lpu=SimpleNamespace(current_device=lambda: 2))
    monkeypatch.setitem(sys.modules, "torch", torch)
    native.mode = 1
    source, result = cpu(range(4)), cpu([-1] * 4)
    bind(native)(1, 1, 1, None, b"ELF", metadata(effects=dict(supported=True, roles=["r", "w"])), None, None, None,
                 source, result)
    assert list(result) == [100, 101, 102, 103]
    assert native.modules[0].test_stats()["launch_device"] == 2
    native.mode = 0
    launch = bind(native, {}, names=[], constants={})
    launch(1, 1, 1, None, b"ELF", metadata(), None, None, None)
    assert native.modules[-1].test_stats()["launch_device"] == 2


def bind(native, signature=None, *, names=None, constants=None, local=False):
    signature = {1: "*fp32", 2: "*fp32"} if signature is None else signature
    names = ["BLOCK", "source", "result"] if names is None else names
    constants = {0: 4} if constants is None else constants
    effective = native.launcher.local_signature(signature) if local else signature
    source = native.launcher._generate_launcher({}, effective, "KERNEL")
    return native.launcher.compile_module(signature, constants, source, names, "KERNEL", local)


@pytest.mark.parametrize("profile", ["epoch100", "simulated"])
def test_hardware_profile_controls_python_and_native_scheduling(native, monkeypatch, profile):
    hardware = native.launcher.hardware
    if profile == "simulated":
        # Exercises data-driven host generation, not new device compiler support.
        monkeypatch.setattr(hardware, "EPOCH100",
                            replace(hardware.EPOCH100, name="simulated", clusters_per_die=3, cores_per_cluster=2))
    clusters, cores, margin = (4, 4, 16) if profile == "epoch100" else (3, 2, 6)
    limit = 2**31 - 1 - margin
    launch = bind(native, {}, names=[], constants={})
    contract = metadata()
    launch(limit, 1, 1, None, b"ELF", contract, None, None, None)
    module = native.modules[-1]
    stats = module.test_stats()
    assert (stats["clusters"], stats["cores"]) == (clusters * 2, cores)
    assert module.test_arguments() == [limit, 1, 1]
    with pytest.raises(OverflowError, match="scheduling range"):
        launch(limit + 1, 1, 1, None, b"ELF", contract, None, None, None)
    # Bypass Python normalization to check the generated extension's guard too.
    with pytest.raises(OverflowError, match="scheduling range"):
        module.launch(limit + 1, 1, 1, contract, None, None, None, 0)
    assert module.test_stats()["launches"] == 1


def test_cpu_constexpr_gaps_copy_back_by_effect_and_release_every_launch(native):
    native.mode = 1
    source, result = cpu(range(4)), cpu([-1] * 4)
    launch = bind(native)
    effects = dict(supported=True, roles=["r", "w"])
    for _ in range(3):
        launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, 4, source, result)
        assert list(result) == [100, 101, 102, 103]
    stats = native.modules[0].test_stats()
    assert stats["allocations"] == stats["frees"] == 6
    assert stats["copies"] == 9 and stats["loads"] == 1 and stats["live"] == 0


def test_cpu_aliases_share_storage_and_preserve_offsets(native):
    native.mode = 2
    source = cpu(range(4))
    result = source[1:]
    launch = bind(native)
    launch(1, 1, 1, None, b"ELF", metadata(effects=dict(supported=True, roles=["r", "w"])), None, None, None, source,
           result)
    assert list(source) == [0, 100, 101, 3]
    stats = native.modules[0].test_stats()
    assert stats["allocations"] == stats["frees"] == 1 and stats["copies"] == 2


def test_reentrant_pointer_callback_finishes_inner_work_before_outer_staging(native):
    native.mode = 1
    inner_source, inner_result = cpu(range(4)), cpu([-1] * 4)
    effects = dict(supported=True, roles=["r", "w"])
    launch = bind(native)

    class ReentrantTensor(Tensor):
        entered = False

        def data_ptr(self):
            # Enter from native getPointer(), after module use begins. Storage
            # queries need not invoke the Tensor pointer a fixed number of times.
            if not self.entered and native.launcher._active_modules:
                self.entered = True
                module = native.modules[0]
                module.test_configure(1, "sync", -1)
                with pytest.raises(RuntimeError, match="evDeviceSynchronize"):
                    launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, inner_source,
                           inner_result)
                module.test_configure(1, "", 1)
            return super().data_ptr()

    source, result = ReentrantTensor(range(4), device=Device("cpu", None)), cpu([-1] * 4)
    launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, source, result)
    assert source.entered
    assert list(result) == [100, 101, 102, 103] and list(inner_result) == [-1] * 4
    stats = native.modules[0].test_stats()
    assert stats["allocations"] == stats["frees"] == 4
    assert stats["live"] == stats["pending"] == stats["unsafe_frees"] == 0
    assert not native.launcher._quarantined_modules


def test_cpu_partial_writes_keep_unwritten_values(native):
    native.mode = 3
    source, result = cpu(range(4)), cpu([10, 20, 30, 40])
    bind(native)(1, 1, 1, None, b"ELF", metadata(effects=dict(supported=True, roles=["r", "w"])), None, None, None,
                 source, result)
    assert list(result) == [100, 20, 102, 40]


def test_cpu_strided_views_use_the_complete_backing_storage(native):
    native.mode = 5
    source, result = cpu(range(6)), cpu([-1] * 6)
    bind(native)(1, 1, 1, None, b"ELF", metadata(effects=dict(supported=True, roles=["r", "w"])), None, None, None,
                 source[::2], result[1::2])
    assert list(result) == [-1, 100, -1, 102, -1, 104]


def test_cpu_buffer_wrapper_preserves_negative_strides_without_tensor_flags(native):
    native.mode = 6
    source, result = cpu(range(4)), cpu([-1] * 4)
    wrapper = SimpleNamespace(_base=source, device=source.device, shape=(4, ), stride=lambda: (-1, ),
                              element_size=source.element_size, untyped_storage=source.untyped_storage,
                              data_ptr=lambda: source.data_ptr() + 12)
    bind(native)(1, 1, 1, None, b"ELF", metadata(effects=dict(supported=True, roles=["r", "w"])), None, None, None,
                 wrapper, result)
    assert list(result) == [103, 102, 101, 100]


@pytest.mark.parametrize("verified", [False, True])
def test_irsource_cpu_staging_uses_effects_or_conservative_copyback(native, verified):
    native.mode = 1
    source, result = cpu(range(4)), cpu([-1] * 4)
    signature = {0: "*fp32", 1: "*fp32"}
    text = native.launcher._generate_launcher({}, signature, "KERNEL")
    launch = native.launcher.compile_module(signature, {}, text, None, "KERNEL")
    effects = dict(supported=verified, roles=["r", "w"])
    launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, source, result)
    assert list(source) == list(range(4)) and list(result) == [100, 101, 102, 103]
    assert native.modules[0].test_stats()["copies"] == (3 if verified else 4)


@pytest.mark.parametrize("device_type", ["cpu", "lpu"])
def test_verified_unused_pointer_needs_no_description_copy_or_stream_wait(native, monkeypatch, device_type):
    native.mode = 1
    unused = SimpleNamespace(device=Device(device_type, 7), data_ptr=lambda: 0)
    monkeypatch.setattr(native.launcher, "_wait_for_input_stream", lambda _: pytest.fail("waited for unused data"))
    source, result = cpu(range(4)), cpu([-1] * 4)
    signature = {0: "*fp32", 1: "*fp32", 2: "*fp32"}
    bind(native, signature, names=["x", "result", "unused"],
         constants={})(1, 1, 1, None, b"ELF", metadata(effects=dict(supported=True, roles=["r", "w", "none"])), None,
                       None, None, source, result, unused)
    assert list(result) == [100, 101, 102, 103]
    assert native.modules[0].test_stats()["allocations"] == 2


def test_empty_cpu_storage_has_no_allocation_or_copy(native):
    source, result = cpu([]), cpu([])
    bind(native)(1, 1, 1, None, b"ELF", metadata(effects=dict(supported=True, roles=["r", "w"])), None, None, None,
                 source, result)
    stats = native.modules[0].test_stats()
    assert stats["allocations"] == stats["copies"] == 0


@pytest.mark.parametrize("failure", ["allocate", "copy", "configure", "launch"])
def test_cpu_failures_fence_and_release_without_copying_outputs(native, failure):
    native.mode, native.failure = 1, failure
    source, result = cpu(range(4)), cpu([-1] * 4)
    with pytest.raises(RuntimeError, match="ev"):
        bind(native)(1, 1, 1, None, b"ELF", metadata(effects=dict(supported=True, roles=["r", "w"])), None, None, None,
                     source, result)
    assert list(result) == [-1] * 4
    stats = native.modules[0].test_stats()
    assert stats["live"] == stats["pending"] == stats["unsafe_frees"] == 0


def test_failed_completion_retains_arguments_and_allocations_until_recovery(native):
    import weakref

    native.mode, native.failure, native.fail_count = 1, "sync", -1
    source, result = cpu(range(4)), cpu([-1] * 4)
    held = weakref.ref(source)
    with pytest.raises(RuntimeError, match="evDeviceSynchronize"):
        bind(native)(1, 1, 1, None, b"ELF", metadata(effects=dict(supported=True, roles=["r", "w"])), None, None, None,
                     source, result)
    del source
    assert held() is not None
    module = native.modules[0]
    assert module.test_stats()["live"] == 2
    assert module.test_stats()["frees"] == 0
    module.test_configure(0, "", 1)
    native.launcher.recover_launcher_modules()
    assert held() is None
    assert module.test_stats()["live"] == module.test_stats()["pending"] == 0
    assert list(result) == [-1] * 4


@pytest.mark.parametrize("failure,ordinal", [("copy", 3), ("free", -1)])
def test_copyback_and_release_failures_keep_completion_and_recovery_safe(native, failure, ordinal):
    native.mode, native.failure, native.fail_count = 1, failure, ordinal
    source, result = cpu(range(4)), cpu([-1] * 4)
    with pytest.raises(RuntimeError, match="ev"):
        bind(native)(1, 1, 1, None, b"ELF", metadata(effects=dict(supported=True, roles=["r", "w"])), None, None, None,
                     source, result)
    module = native.modules[0]
    assert list(result) == [100, 101, 102, 103]  # a failed copy can already have been submitted
    assert module.test_stats()["pending"] == module.test_stats()["unsafe_frees"] == 0
    module.test_configure(0, "", 1)
    native.launcher.recover_launcher_modules()
    assert module.test_stats()["live"] == 0 and module.test_stats()["launches"] == 1


def test_parameterless_launcher_and_narrow_scalar_slots(native):
    launch = bind(native, {}, names=[], constants={})
    launch(1, 1, 1, None, b"ELF", metadata(), None, None, None)
    assert native.modules[0].test_arguments() == [1, 1, 1]
    signature = {0: "i8", 1: "u16", 2: "i64", 3: "fp32"}
    launch = bind(native, signature, names=["a", "b", "c", "d"], constants={})
    launch(1, 1, 1, None, b"ELF", metadata(), None, None, None, -1, 65535, -3, 0.25)
    assert native.modules[-1].test_arguments() == [255, 65535, 2**64 - 3, 0x3e800000, 1, 1, 1]


def test_mixed_cpu_lpu_arguments_preserve_the_device_bridge(native, monkeypatch):
    native.mode = 1
    local = importlib.import_module(native.launcher.__package__ + ".local_shards")
    bridge = importlib.import_module(native.launcher.__package__ + ".buffer_bridge")
    runtime = Runtime(bridge)
    monkeypatch.setattr(Tensor, "runtime", runtime)
    monkeypatch.setattr(native.launcher, "make_buffer_plan", lambda *a: local.make_buffer_plan(*a, runtime=runtime))
    waits = []
    monkeypatch.setattr(native.launcher, "_wait_for_input_stream", waits.append)
    source, result = Tensor(range(4)), cpu([-1] * 4)
    bind(native)(1, 1, 1, None, b"ELF", metadata(effects=dict(supported=True, roles=["r", "w"])), None, None, None,
                 source, result)
    assert list(result) == [100, 101, 102, 103] and waits == [0]
    assert not runtime.allocations and native.modules[0].test_stats()["allocations"] == 1


def test_automatic_cpu_input_selects_shared_buffers_with_the_extended_abi(native, monkeypatch):
    native.mode = 1
    local = importlib.import_module(native.launcher.__package__ + ".local_shards")
    bridge = importlib.import_module(native.launcher.__package__ + ".buffer_bridge")
    runtime = Runtime(bridge)
    monkeypatch.setattr(Tensor, "runtime", runtime)
    reports = []

    def plan(*args):
        result = local.make_buffer_plan(*args, runtime=runtime)
        reports.append(result.local_report)
        return result

    monkeypatch.setattr(native.launcher, "make_buffer_plan", plan)
    monkeypatch.setattr(native.launcher, "_wait_for_input_stream", lambda _: None)
    source, result = Tensor(range(4)), cpu([-1] * 4)
    effects = dict(supported=True, roles=["r", "w"])
    graph = dict(supported=True, abi=True, element_bytes=[4, 4], nodes=[], accesses=[])
    bind(native, local=True)(2, 1, 1, None, b"ELF", metadata(effects=effects, graph=graph), None, None, None, source,
                             result)
    assert list(result) == [100, 101, 102, 103]
    slots = native.modules[0].test_arguments()
    assert slots[0] == slots[2] and slots[1] == slots[5]
    assert [slots[i] for i in (3, 4, 6, 7)] == [0] * 4
    assert reports[0]["mode"] == "shared" and "CPU" in reports[0]["reason"]
    assert native.modules[0].test_stats()["allocations"] == 1


@pytest.mark.parametrize("key", [(0, ), "BLOCK"])
def test_source_constant_indices_are_removed_before_slot_binding(native, key):
    native.mode = 1
    src = SimpleNamespace(signature={"result": "*fp32", "BLOCK": "i32", "x": "*fp32"}, constants={key: 4},
                          fn=SimpleNamespace(arg_names=["BLOCK", "x", "result"]))
    entry = native.launcher.EvasLauncher(src, SimpleNamespace(local_access=None))
    source, result = cpu(range(4)), cpu([-1] * 4)
    entry(1, 1, 1, None, b"ELF", metadata(effects=dict(supported=True, roles=["r", "w"])), None, None, None, 4, source,
          result)
    assert list(result) == [100, 101, 102, 103]
    assert len(native.modules[0].test_arguments()) == 5  # two pointers, then grid


def test_cpu_staging_reuses_single_extension_across_sizes_and_offsets(native):
    native.mode = 1
    launch = bind(native)
    effects = dict(supported=True, roles=["r", "w"])
    s4, r4 = cpu(range(4)), cpu([-1] * 4)
    launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, s4, r4)
    assert list(r4) == [100, 101, 102, 103]

    s8, r8 = cpu(range(10, 18)), cpu([-1] * 8)
    launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, s8, r8)
    assert list(r8)[:4] == [110, 111, 112, 113]

    launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, s8[2:6], r8[2:6])
    assert list(r8)[2:6] == [112, 113, 114, 115]

    assert len(native.modules) == 1
    stats = native.modules[0].test_stats()
    assert stats["loads"] == 1 and stats["launches"] == 3 and stats["live"] == 0


def test_cpu_alias_group_reuses_single_extension_across_sizes_and_offsets(native):
    native.mode = 2
    launch = bind(native)
    effects = dict(supported=True, roles=["r", "w"])

    a = cpu(range(4))
    launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, a, a[1:])
    assert list(a) == [0, 100, 101, 3]

    b = cpu(range(10, 18))
    launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, b, b[3:])
    assert list(b) == [10, 11, 12, 100, 12, 15, 16, 17]

    assert len(native.modules) == 1
    stats = native.modules[0].test_stats()
    assert stats["loads"] == 1 and stats["launches"] == 2
    assert stats["allocations"] == stats["frees"] == 2 and stats["live"] == 0


def test_has_pending_work_tracks_stashed_cleanup_until_recovery(native):
    native.mode, native.failure, native.fail_count = 1, "sync", -1
    source, result = cpu(range(4)), cpu([-1] * 4)
    with pytest.raises(RuntimeError, match="evDeviceSynchronize"):
        bind(native)(1, 1, 1, None, b"ELF", metadata(effects=dict(supported=True, roles=["r", "w"])), None, None, None,
                     source, result)
    module = native.modules[0]
    assert module.has_pending_work() is True
    module.test_configure(0, "", 1)
    native.launcher.recover_launcher_modules()
    assert module.has_pending_work() is False
    assert module.test_stats()["live"] == 0


def test_multithreaded_native_launches_on_distinct_devices_succeed_concurrently(native, monkeypatch):
    import threading

    tls = threading.local()
    torch = SimpleNamespace(lpu=SimpleNamespace(current_device=lambda: tls.device))
    monkeypatch.setitem(sys.modules, "torch", torch)
    native.mode = 1
    launch = bind(native)
    effects = dict(supported=True, roles=["r", "w"])
    # Pre-compile/warm per-device extensions before concurrent execution so the
    # fixture's single-file tmp_path compilation helper does not race on disk.
    for dev in (0, 1):
        tls.device = dev
        s, r = cpu(range(4)), cpu([-1] * 4)
        launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, s, r)
        assert list(r) == [100, 101, 102, 103]

    barrier = threading.Barrier(2, timeout=5)
    errors = []

    def worker(dev):
        try:
            tls.device = dev
            barrier.wait()
            for step in range(5):
                src = cpu(range(step, step + 4))
                dst = cpu([-1] * 4)
                launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, src, dst)
                assert list(dst) == [100 + step + i for i in range(4)]
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(0, )), threading.Thread(target=worker, args=(1, ))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not errors
    assert all(not t.is_alive() for t in threads)
    assert len(native.modules) == 2
    for module in native.modules:
        stats = module.test_stats()
        assert stats["loads"] == 1 and stats["launches"] == 6
        assert stats["live"] == 0 and stats["unsafe_frees"] == 0


def _install_mock_lpu_runtime(native, monkeypatch):
    local = importlib.import_module(native.launcher.__package__ + ".local_shards")
    bridge = importlib.import_module(native.launcher.__package__ + ".buffer_bridge")
    runtime = Runtime(bridge)
    monkeypatch.setattr(Tensor, "runtime", runtime)
    monkeypatch.setitem(sys.modules, "torch", runtime.torch)
    monkeypatch.setattr(native.launcher, "make_buffer_plan", lambda *a: local.make_buffer_plan(*a, runtime=runtime))
    monkeypatch.setattr(native.launcher, "_wait_for_input_stream", lambda _: None)
    return runtime


@pytest.mark.parametrize("target_die", [0, 1])
@pytest.mark.parametrize("local", [False, True])
def test_standalone_die_affinity_runs_synchronously_on_selected_die(native, monkeypatch, target_die, local):
    native.mode = 1
    runtime = _install_mock_lpu_runtime(native, monkeypatch)
    effects = dict(supported=True, roles=["r", "w"])
    graph = dict(supported=True, abi=True, element_bytes=[4, 4], nodes=[], accesses=[]) if local else None
    launch = bind(native, local=local)
    src = Tensor(range(4), die=target_die)
    dst = Tensor([-1] * 4, die=target_die)

    with native.launcher.die_affinity(target_die):
        launch(1, 1, 1, None, b"ELF", metadata(effects=effects, graph=graph), None, None, None, src, dst)

    assert dst.logical() == [100, 101, 102, 103]
    stats = native.modules[0].test_stats()
    assert stats["clusters"] == 4
    assert stats["affinity"] == (1 << target_die)
    assert stats["stream"] == 0
    assert stats["device_syncs"] >= 1
    assert stats["pending"] == 0 and stats["live"] == 0 and stats["unsafe_frees"] == 0
    assert not runtime.allocations

    # Leaving die_affinity restores the default 8-cluster dual-die launch path.
    dst2 = Tensor([-1] * 4, die=0)
    launch(1, 1, 1, None, b"ELF", metadata(effects=effects, graph=graph), None, None, None, src, dst2)
    assert dst2.logical() == [100, 101, 102, 103]
    stats2 = native.modules[0].test_stats()
    assert stats2["clusters"] == 8
    assert stats2["affinity"] == 0


@pytest.mark.parametrize("local", [False, True])
def test_dual_die_parallel_reuses_two_streams_and_drains_on_exit(native, monkeypatch, local):
    native.mode = 1
    runtime = _install_mock_lpu_runtime(native, monkeypatch)
    effects = dict(supported=True, roles=["r", "w"])
    graph = dict(supported=True, abi=True, element_bytes=[4, 4], nodes=[], accesses=[]) if local else None
    launch = bind(native, local=local)

    for step in range(3):
        s0 = Tensor(range(step, step + 4), die=0)
        d0 = Tensor([-1] * 4, die=0)
        s1 = Tensor(range(step + 10, step + 14), die=1)
        d1 = Tensor([-1] * 4, die=1)
        hook_events = []

        with native.launcher.dual_die_parallel(device=0):
            with native.launcher.die_affinity(0):
                launch(1, 1, 1, None, b"ELF", metadata(effects=effects, graph=graph), f"die0-{step}",
                       lambda m: hook_events.append(("enter", m)), lambda m: hook_events.append(("exit", m)), s0, d0)
            with native.launcher.die_affinity(1):
                launch(1, 1, 1, None, b"ELF", metadata(effects=effects, graph=graph), f"die1-{step}",
                       lambda m: hook_events.append(("enter", m)), lambda m: hook_events.append(("exit", m)), s1, d1)
            # Both launches are genuinely deferred onto per-die streams until exit barrier.
            mid_stats = native.modules[0].test_stats()
            assert mid_stats["pending"] == 2
            assert hook_events == [("enter", f"die0-{step}"), ("enter", f"die1-{step}")]

        assert d0.logical() == [100 + step + i for i in range(4)]
        assert d1.logical() == [110 + step + i for i in range(4)]
        assert hook_events == [
            ("enter", f"die0-{step}"),
            ("enter", f"die1-{step}"),
            ("exit", f"die0-{step}"),
            ("exit", f"die1-{step}"),
        ]

    stats = native.modules[0].test_stats()
    assert stats["launches"] == 6
    assert stats["stream_creates"] == 2
    assert stats["stream_syncs"] == 6
    assert stats["device_syncs"] == 3
    assert stats["pending"] == 0 and stats["unsafe_frees"] == 0
    assert not runtime.allocations
    assert not native.launcher._active_modules

    native.launcher.release_die_streams()
    stats_after = native.modules[0].test_stats()
    assert stats_after["stream_destroys"] == 2
    assert stats_after["stream_syncs"] == 8  # destroy_stream syncs each stream before destroying


def test_dual_die_parallel_rejects_unsafe_configurations_before_launch(native, monkeypatch):
    native.mode = 1
    _install_mock_lpu_runtime(native, monkeypatch)
    effects = dict(supported=True, roles=["r", "w"])
    launch = bind(native)
    s0, d0 = Tensor(range(4), die=0), Tensor([-1] * 4, die=0)

    with pytest.raises(ValueError, match="die"):
        with native.launcher.die_affinity(2):
            pass

    with native.launcher.dual_die_parallel(device=0):
        # Missing die_affinity inside dual_die_parallel
        with pytest.raises(RuntimeError, match="die_affinity"):
            launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, s0, d0)
        # Nested dual_die_parallel
        with pytest.raises(RuntimeError, match="Nested"):
            with native.launcher.dual_die_parallel(device=0):
                pass
        # CPU tensor inside dual_die_parallel
        with native.launcher.die_affinity(0):
            with pytest.raises(ValueError, match="CPU"):
                launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, cpu(range(4)), d0)
        # split_dim >= 0 tensor requiring staging
        split_src = Tensor(range(4), split=0)
        with native.launcher.die_affinity(0):
            with pytest.raises(ValueError, match="split_dim"):
                launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, split_src, d0)
        # Raw non-zero integer pointer
        with native.launcher.die_affinity(0):
            with pytest.raises(ValueError, match="raw integer"):
                launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, 0x1000, d0)

    # Device mismatch with enclosing parallel scope
    with native.launcher.dual_die_parallel(device=1):
        with native.launcher.die_affinity(0):
            with pytest.raises(ValueError, match="scope device"):
                launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, s0, d0)

    assert not native.modules

    # Also verify C++ extension guards directly on invalid cluster/affinity/async combinations.
    launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, s0, d0)
    mod = native.modules[0]
    with pytest.raises(ValueError, match="invalid cluster_num/affinitymap"):
        mod.launch_affinity(1, 1, 1, metadata(effects=effects), None, None, None, 0, 8, 1, 0, 1, s0, d0)
    with pytest.raises(ValueError, match="invalid cluster_num/affinitymap"):
        mod.launch_affinity(1, 1, 1, metadata(effects=effects), None, None, None, 0, 4, 0, 0, 1, s0, d0)
    with pytest.raises(ValueError, match="single-die affinity stream"):
        mod.launch_affinity(1, 1, 1, metadata(effects=effects), None, None, None, 0, 4, 1, 0, 0, s0, d0)
    assert mod.test_stats()["launches"] == 1


def test_dual_die_parallel_hazard_detection_allows_shared_reads_and_blocks_conflicts(native, monkeypatch):
    native.mode = 1
    _install_mock_lpu_runtime(native, monkeypatch)
    effects = dict(supported=True, roles=["r", "w"])
    launch = bind(native)

    # Shared read-only input across Die 0 and Die 1 is safe and allowed.
    shared_src = Tensor(range(4), die=0)
    d0 = Tensor([-1] * 4, die=0)
    d1 = Tensor([-1] * 4, die=1)
    with native.launcher.dual_die_parallel(device=0):
        with native.launcher.die_affinity(0):
            launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, shared_src, d0)
        with native.launcher.die_affinity(1):
            launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, shared_src, d1)
    assert d0.logical() == [100, 101, 102, 103]
    assert d1.logical() == [100, 101, 102, 103]

    # Write-write conflict blocks Die 1 before submission and still drains Die 0 on exit.
    conflict_out = Tensor([-1] * 4, die=0)
    launches_before = native.modules[0].test_stats()["launches"]
    with pytest.raises(ValueError, match="cross-die write conflict"):
        with native.launcher.dual_die_parallel(device=0):
            with native.launcher.die_affinity(0):
                launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, shared_src, conflict_out)
            with native.launcher.die_affinity(1):
                launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, shared_src, conflict_out)
    assert native.modules[0].test_stats()["launches"] == launches_before + 1
    assert native.modules[0].test_stats()["pending"] == 0
    assert conflict_out.logical() == [100, 101, 102, 103]

    # Read-after-write conflict blocks Die 1 before submission and drains Die 0.
    mid_buf = Tensor([-1] * 4, die=0)
    d1_raw = Tensor([-1] * 4, die=1)
    with pytest.raises(ValueError, match="read-after-write conflict"):
        with native.launcher.dual_die_parallel(device=0):
            with native.launcher.die_affinity(0):
                launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, shared_src, mid_buf)
            with native.launcher.die_affinity(1):
                launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, mid_buf, d1_raw)
    assert native.modules[0].test_stats()["pending"] == 0
    assert d1_raw.logical() == [-1] * 4

    # Write-after-read conflict blocks Die 1 before submission.
    d0_war = Tensor([-1] * 4, die=0)
    with pytest.raises(ValueError, match="cross-die write conflict"):
        with native.launcher.dual_die_parallel(device=0):
            with native.launcher.die_affinity(0):
                launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, shared_src, d0_war)
            with native.launcher.die_affinity(1):
                launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, d1, shared_src)
    assert native.modules[0].test_stats()["pending"] == 0

    # Unverified effects conservatively treat shared buffers as read+write.
    unverified = dict(supported=False, roles=["r", "w"])
    with pytest.raises(ValueError, match="conflict"):
        with native.launcher.dual_die_parallel(device=0):
            with native.launcher.die_affinity(0):
                launch(1, 1, 1, None, b"ELF", metadata(effects=unverified), None, None, None, shared_src, d0)
            with native.launcher.die_affinity(1):
                launch(1, 1, 1, None, b"ELF", metadata(effects=unverified), None, None, None, shared_src, d1)
    assert native.modules[0].test_stats()["pending"] == 0


def test_dual_die_parallel_sync_failure_quarantines_resources_until_recovery(native, monkeypatch):
    import weakref

    native.mode = 1
    _install_mock_lpu_runtime(native, monkeypatch)
    effects = dict(supported=True, roles=["r", "w"])
    launch = bind(native)
    s0, d0 = Tensor(range(4), die=0), Tensor([-1] * 4, die=0)
    s1, d1 = Tensor(range(10, 14), die=1), Tensor([-1] * 4, die=1)
    held0, held1 = weakref.ref(s0), weakref.ref(s1)

    native.failure, native.fail_count = "stream_sync", -1
    with pytest.raises(RuntimeError, match="evStreamSynchronize"):
        with native.launcher.dual_die_parallel(device=0):
            with native.launcher.die_affinity(0):
                launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, s0, d0)
            with native.launcher.die_affinity(1):
                launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, s1, d1)

    del s0, s1
    # Pinned arguments and active module count must stay retained until recovery succeeds.
    assert held0() is not None and held1() is not None
    assert native.launcher._active_modules
    assert (0, 0) in native.launcher._quarantined_streams
    assert (0, 1) in native.launcher._quarantined_streams

    # Quarantined streams refuse new parallel submissions before touching hardware.
    fresh_s, fresh_d = Tensor(range(4), die=0), Tensor([-1] * 4, die=0)
    with pytest.raises(RuntimeError, match="quarantined"):
        with native.launcher.dual_die_parallel(device=0):
            with native.launcher.die_affinity(0):
                launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, fresh_s, fresh_d)

    # Clear fault and recover; pinned tensors and quarantined streams must release cleanly.
    native.modules[0].test_configure(1, "", 1)
    native.launcher.recover_launcher_modules()
    assert held0() is None and held1() is None
    assert not native.launcher._active_modules
    assert not native.launcher._quarantined_streams
    assert native.modules[0].test_stats()["pending"] == 0

    # Subsequent dual_die_parallel run works cleanly after recovery.
    s0_ok, d0_ok = Tensor(range(4), die=0), Tensor([-1] * 4, die=0)
    s1_ok, d1_ok = Tensor(range(10, 14), die=1), Tensor([-1] * 4, die=1)
    with native.launcher.dual_die_parallel(device=0):
        with native.launcher.die_affinity(0):
            launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, s0_ok, d0_ok)
        with native.launcher.die_affinity(1):
            launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, s1_ok, d1_ok)
    assert d0_ok.logical() == [100, 101, 102, 103]
    assert d1_ok.logical() == [110, 111, 112, 113]


def test_graph_capture_submits_async_on_capture_stream_and_pins_module(native, monkeypatch):
    native.mode = 1
    runtime = _install_mock_lpu_runtime(native, monkeypatch)
    effects = dict(supported=True, roles=["r", "w"])
    launch = bind(native)
    capturing = {"active": False}
    capture_stream_handle = 0xCAFEBABE
    wait_calls = []

    class _FakeStream:
        lpu_stream = capture_stream_handle

    monkeypatch.setattr(runtime.torch.lpu, "is_current_stream_capturing", lambda: capturing["active"], raising=False)
    monkeypatch.setattr(runtime.torch.lpu, "current_stream", lambda _dev=0: _FakeStream(), raising=False)
    monkeypatch.setattr(native.launcher, "_wait_for_input_stream", lambda dev: wait_calls.append(dev))

    # Warm up eagerly so the SDK module is loaded outside capture.
    s_warm, d_warm = Tensor(range(4), die=0), Tensor([-1] * 4, die=0)
    launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, s_warm, d_warm)
    assert len(wait_calls) == 1
    mod = native.modules[0]
    syncs_before = mod.test_stats()["device_syncs"]

    # Enter LPU graph capture: full-chip launch submits async on capture stream with zero syncs.
    capturing["active"] = True
    s_cap, d_cap = Tensor(range(10, 14), die=0), Tensor([-1] * 4, die=0)
    launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, s_cap, d_cap)
    assert len(wait_calls) == 1  # skipped input stream wait during capture
    stats = mod.test_stats()
    assert stats["clusters"] == 8
    assert stats["affinity"] == 0
    assert stats["stream"] == capture_stream_handle
    assert stats["device_syncs"] == syncs_before
    assert stats["stream_syncs"] == 0
    assert len(native.launcher._graph_pinned_modules) == 1

    # Single-die launch inside capture targets the selected die on the same capture stream.
    s_die, d_die = Tensor(range(20, 24), die=1), Tensor([-1] * 4, die=1)
    with native.launcher.die_affinity(1):
        launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, s_die, d_die)
    stats_die = mod.test_stats()
    assert stats_die["clusters"] == 4
    assert stats_die["affinity"] == 2
    assert stats_die["stream"] == capture_stream_handle
    assert stats_die["device_syncs"] == syncs_before

    # CPU-staged tensors are rejected during graph capture.
    with pytest.raises(ValueError, match="CPU-staged"):
        launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, cpu(range(4)), cpu([-1] * 4))

    # Graph-pinned modules cannot be evicted by LRU until unpinned.
    capturing["active"] = False
    pinned_key = next(iter(native.launcher._graph_pinned_modules))
    with native.launcher._module_cache_lock:
        while native.launcher._evict_module(0):
            pass
        assert pinned_key in native.launcher._cache_for_device(0)
    native.launcher.unpin_graph_modules()
    with native.launcher._module_cache_lock:
        assert native.launcher._evict_module(0) is True
        assert pinned_key not in native.launcher._cache_for_device(0)


def test_dual_die_parallel_during_graph_capture_avoids_host_sync(native, monkeypatch):
    native.mode = 1
    runtime = _install_mock_lpu_runtime(native, monkeypatch)
    effects = dict(supported=True, roles=["r", "w"])
    launch = bind(native)
    capture_stream_handle = 0xDEADBEEF
    lpu_syncs = []

    class _FakeStream:
        lpu_stream = capture_stream_handle

    monkeypatch.setattr(runtime.torch.lpu, "is_current_stream_capturing", lambda: True, raising=False)
    monkeypatch.setattr(runtime.torch.lpu, "current_stream", lambda _dev=0: _FakeStream(), raising=False)
    monkeypatch.setattr(runtime.torch.lpu, "synchronize", lambda dev=0: lpu_syncs.append(dev), raising=False)

    s0, d0 = Tensor(range(4), die=0), Tensor([-1] * 4, die=0)
    s1, d1 = Tensor(range(10, 14), die=1), Tensor([-1] * 4, die=1)
    hook_events = []

    with native.launcher.dual_die_parallel(device=0):
        with native.launcher.die_affinity(0):
            launch(1, 1, 1, None, b"ELF", metadata(effects=effects), "d0", lambda m: hook_events.append(("enter", m)),
                   lambda m: hook_events.append(("exit", m)), s0, d0)
        with native.launcher.die_affinity(1):
            launch(1, 1, 1, None, b"ELF", metadata(effects=effects), "d1", lambda m: hook_events.append(("enter", m)),
                   lambda m: hook_events.append(("exit", m)), s1, d1)

    assert not lpu_syncs
    assert hook_events == [("enter", "d0"), ("enter", "d1"), ("exit", "d0"), ("exit", "d1")]
    stats = native.modules[0].test_stats()
    assert stats["launches"] == 2
    assert stats["stream_creates"] == 0
    assert stats["stream_syncs"] == 0
    assert stats["device_syncs"] == 0
    assert stats["stream"] == capture_stream_handle
    assert stats["flags"] == 0
    native.launcher.unpin_graph_modules()


def test_default_launch_paths_use_ev_kernel_flag_none(native, monkeypatch):
    native.mode = 1
    _install_mock_lpu_runtime(native, monkeypatch)
    effects = dict(supported=True, roles=["r", "w"])
    launch = bind(native)
    src = Tensor(range(4), die=0)
    dst = Tensor([-1] * 4, die=0)

    # Default full-chip evConfigureCall path
    launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, src, dst)
    assert native.modules[0].test_stats()["flags"] == 0

    # Die-affinity evLaunchKernelExC path
    with native.launcher.die_affinity(0):
        launch(1, 1, 1, None, b"ELF", metadata(effects=effects), None, None, None, src, dst)
    assert native.modules[0].test_stats()["flags"] == 0
