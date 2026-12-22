# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Synchronous Triton-to-SDK launch adapter and resource ownership for EVAS.

Entry points and call order
--------------------------
EvasLauncher is the driver-facing adapter for a compiled specialization. It
removes constexpr arguments, preserves original source indices, and builds a C++
template. compile_module returns the Python callable; neither step builds a host
extension or loads an ELF. Frontend-only IR is rejected as non-executable.

Each non-empty call validates/binds its grid and arguments, selects a buffer
plan, calls the enter hook, and enters that plan. Bound arguments determine CPU
staging code and the device-specific host extension. Used LPU pointers wait on
torch-lpu's current producer-stream event before SDK execution. The SDK path
loads code, stages CPU storage, launches, waits, copies CPU outputs back and
releases temporary buffers. Buffer-plan exit precedes the success-only exit hook.
The stream argument is accepted for Triton's ABI; SDK work uses its default
stream and completes synchronously. Empty grids skip hooks, preparation and SDK
work, including lazy extension compilation.

Arguments and data ownership
----------------------------
The packed compiler metadata supplies the entry name (6), verified effects (7)
and local-window graph/ABI (8). Automatic dual-die launches always delegate
local/shared selection to make_buffer_plan; non-local CPU-only calls need no
LPU buffer bridge. CPU pointers remain in host staging, including mixed CPU/LPU
calls. Each used, non-empty CPU storage gets one byte-addressed allocation per
launch, preserving aliases, offsets and strides. All such storage is copied in;
possible writes select copy-back, and unknown effects conservatively use
read/write. Staging allocations are not retained as a warm module-cache
optimization.

Caches and failure recovery
--------------------------
Disk keys include generated source, ELF, host options and compiler bytes.
Each device keeps an isolated SDK module LRU cache bounded by a proactive
device module-pool byte budget (evicting idle LRU modules before loading new
ones so the SDK runtime never hits module-pool OOM), with reactive eviction
retained as a fallback under external code-memory pressure. An RLock protects
cache/active-call updates and is released during native launch execution;
active-call counts protect nested and concurrent use.

The extension owns ELF bytes, pending call arguments and CPU allocations until
their SDK lifetime ends. Failed completion/cleanup retains them, and Python
retains their module for explicit recover_launcher_modules() or same-key
recovery. Recovery skips active calls and leaves normal idle entries alone; it
does not replay kernels/copy-back or roll back writes already made visible.
Buffer plans and immutable replicas keep their separate ownership/recovery APIs.
"""

import atexit
import hashlib
import importlib.util
import logging
import os
import re
import sys
import threading
import operator
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

from triton.runtime.cache import get_cache_manager
from . import hardware
from .utils import compile_cpp, evcc_command, tool_digest
from .local_shards import local_signature, make_buffer_plan, register_immutable_graph
from .buffer_bridge import AutoBufferPlan, _check_bounds, _verified_roles
from .eager import canonical_grid, validate_registered_writes

# Device 0 remains bound directly to `_module_cache` with plain `key` entries
# for backwards compatibility with inspection/recovery callers. Non-zero devices
# get isolated per-device LRU caches keyed by `(device_index, key)` so eviction
# under device-N code memory pressure never unloads modules on other devices.
_module_cache = OrderedDict()
_device_module_caches = {}
_active_modules = {}
_graph_pinned_modules = set()
_module_cache_lock = threading.RLock()
_quarantined_modules = {}

# Each loaded ELF reserves at least one 2 MiB buddy block (power-of-two rounded)
# from the fixed 512 MiB per-device kernel module VA arena shared with torch-lpu.
# Proactively evicting idle LRU modules before exceeding half that arena keeps
# evModuleLoadData out of its OOM path, which in the current SDK runtime frees
# the failed module descriptor without unlinking it from the global module list.
_MODULE_POOL_MIN_ALLOC_BYTES = 2 * 1024 * 1024
_MAX_MODULE_CACHE_BYTES = 256 * 1024 * 1024
_module_footprints = {}

# Per-device persistent die-affinity streams (at most one per physical die,
# i.e. 2 streams per device out of the fixed 32-stream device pool).
_die_streams = {}
_quarantined_streams = set()
_quarantined_parallel_scopes = []

_active_die_affinity = ContextVar("evas_die_affinity", default=None)
_active_parallel_scope = ContextVar("evas_parallel_scope", default=None)


def _cache_for_device(device_index):
    """Return the OrderedDict LRU cache owning SDK modules on ``device_index``."""
    if device_index == 0:
        return _module_cache
    return _device_module_caches.setdefault(device_index, OrderedDict())


def _device_cache_key(device_index, key):
    """Namespace non-zero device keys while keeping device-0 keys unadorned."""
    return key if device_index == 0 else (device_index, key)


def _module_pool_footprint(elf):
    """Return the SDK buddy-allocator byte reservation for ``elf``."""
    size = len(elf) if elf is not None else 0
    if size <= _MODULE_POOL_MIN_ALLOC_BYTES:
        return _MODULE_POOL_MIN_ALLOC_BYTES
    return 1 << (size - 1).bit_length()


def _cache_footprint(cache):
    """Return the estimated module-pool byte footprint of all entries in ``cache``."""
    return sum(_module_footprints.get(id(module), _MODULE_POOL_MIN_ALLOC_BYTES) for module in cache.values())


def _remove_from_cache(cache_key, module):
    """Delete ``module`` from its owning device cache only if still mapped there."""
    if _module_cache.get(cache_key) is module:
        del _module_cache[cache_key]
        _module_footprints.pop(id(module), None)
        return
    if isinstance(cache_key, tuple) and len(cache_key) == 2:
        cache = _device_module_caches.get(cache_key[0])
        if cache is not None and cache.get(cache_key) is module:
            del cache[cache_key]
            _module_footprints.pop(id(module), None)


def _active_capture_stream(device_index):
    """Return the active torch-lpu capture stream handle if capturing, else 0."""
    torch_mod = sys.modules.get("torch")
    lpu = getattr(torch_mod, "lpu", None)
    if lpu is None:
        return 0
    is_capturing = getattr(lpu, "is_current_stream_capturing", None)
    if not callable(is_capturing):
        return 0
    try:
        if not is_capturing():
            return 0
        stream = lpu.current_stream(device_index)
        return int(getattr(stream, "lpu_stream", 0) or 0)
    except Exception:
        return 0


def unpin_graph_modules():
    """Release LRU eviction pins placed on modules captured into LPU graphs."""
    with _module_cache_lock:
        _graph_pinned_modules.clear()


def _wait_for_input_stream(device_index):
    # Tensor copies are submitted through torch-lpu, while the SDK launcher
    # below submits to its own default stream. Establish that producer edge
    # before handing raw pointers to the SDK. Waiting on this event leaves
    # other streams alone; a device-wide synchronization is unnecessary.
    import torch

    producer = torch.lpu.current_stream(device_index)
    ready = producer.record_event()
    ready.synchronize()


def _unload_sdk_module(key, module):
    """Retain modules whose SDK resources cannot yet be safely released."""
    try:
        module.unload()
    except BaseException:
        _quarantined_modules[id(module)] = (key, module)
        raise
    _quarantined_modules.pop(id(module), None)
    _module_footprints.pop(id(module), None)


def _recover_parallel_scopes():
    for entry in list(_quarantined_parallel_scopes):
        device_index, sync_modules, pinned_args, pinned_modules, active_dies = entry
        for mod in sync_modules:
            mod.sync_device(device_index)
        for cache_key, module in pinned_modules:
            _finish_module_use(cache_key, module, failed=False)
        for die in active_dies:
            _quarantined_streams.discard((device_index, die))
        pinned_args.clear()
        _quarantined_parallel_scopes.remove(entry)


def _get_die_stream(device_index, die, module):
    """Lazily allocate at most one persistent SDK stream per (device, die)."""
    mask = hardware.EPOCH100.die_affinity_mask(die)
    stream_key = (device_index, die)
    with _module_cache_lock:
        if stream_key in _quarantined_streams:
            raise RuntimeError(
                f"EVAS die-{die} stream on device {device_index} is quarantined; call recover_launcher_modules() first")
        cached = _die_streams.get(stream_key)
        if cached is not None:
            return cached[0], cached[1]
        handle = module.create_stream(device_index, mask)
        _die_streams[stream_key] = (handle, module)
        return handle, module


def release_die_streams():
    """Synchronize and destroy idle persistent per-die streams.

    Skips quarantined streams so in-flight device work is never torn down
    unsafely. Safe to call repeatedly or during process shutdown.
    """
    with _module_cache_lock:
        for stream_key, (handle, owner) in list(_die_streams.items()):
            if stream_key in _quarantined_streams:
                continue
            device_index, _die = stream_key
            try:
                owner.destroy_stream(device_index, handle)
            except BaseException:
                _quarantined_streams.add(stream_key)
                raise
            _die_streams.pop(stream_key, None)


def _atexit_release_die_streams():
    try:
        release_die_streams()
    except BaseException:
        logging.getLogger(__name__).debug("Skipped EVAS die-stream cleanup during interpreter exit", exc_info=True)


atexit.register(_atexit_release_die_streams)


@contextmanager
def die_affinity(die):
    """Target EVAS Triton launches in this block to one physical die (0 or 1), or None for dual-die.

    When used standalone (outside ``dual_die_parallel``), each launch runs
    synchronously on the selected die's clusters (4 clusters) using the default
    stream and completes before returning. When nested inside
    ``dual_die_parallel``, launches execute on that die's dedicated affinity
    stream and synchronize at the enclosing parallel scope's exit barrier.
    """
    if die is not None:
        hardware.EPOCH100.die_affinity_mask(die)
    token = _active_die_affinity.set(die)
    try:
        yield die
    finally:
        _active_die_affinity.reset(token)


def _ranges_overlap(left, right):
    return any(max(a0, b0) < min(a1, b1) for a0, a1 in left for b0, b1 in right)


class _DualDieParallelScope:
    """Barrier-closed scope for concurrent Die-0 and Die-1 Triton execution.

    Safety invariants preventing synchronization mismatch and hardware hangs:
    1. Entry synchronizes torch-lpu on ``device`` before any per-die stream runs.
    2. Only complete single-die LPU buffers (no CPU staging, no split_dim >= 0
       temporaries, no raw integer pointers) are accepted inside the scope.
    3. Cross-die write-write and read-write physical range overlaps are rejected
       before kernel submission.
    4. All launched Python argument tuples and loaded SDK modules stay pinned
       until both active die streams and ``evDeviceSynchronize`` succeed.
    5. Exit unconditionally drains active streams (even on Python exception) and
       quarantines pinned resources + streams if any synchronization fails.
    """

    def __init__(self, device=None):
        self.device = _current_device() if device is None else operator.index(device)
        self._token = None
        self._capture_stream = 0
        self._active_dies = set()
        self._stream_sync_targets = OrderedDict()
        self._pinned_args = []
        self._pinned_modules = []
        self._pending_exit_hooks = []
        self._die_reads = {0: [], 1: []}
        self._die_writes = {0: [], 1: []}

    def __enter__(self):
        if _active_parallel_scope.get() is not None:
            raise RuntimeError("Nested EVAS dual_die_parallel scopes are not supported")
        self._capture_stream = _active_capture_stream(self.device)
        if not self._capture_stream:
            lpu = getattr(sys.modules.get("torch"), "lpu", None)
            if lpu is not None and callable(getattr(lpu, "synchronize", None)):
                lpu.synchronize(self.device)
        self._token = _active_parallel_scope.set(self)
        return self

    def check_hazards(self, die, read_ranges, write_ranges):
        other = 1 - die
        if write_ranges and (_ranges_overlap(write_ranges, self._die_reads[other])
                             or _ranges_overlap(write_ranges, self._die_writes[other])):
            raise ValueError(
                f"EVAS dual_die_parallel detected cross-die write conflict between die {die} and die {other}")
        if read_ranges and _ranges_overlap(read_ranges, self._die_writes[other]):
            raise ValueError(
                f"EVAS dual_die_parallel detected cross-die read-after-write conflict between die {die} and die {other}"
            )

    def record_launch(self, die, stream_handle, sync_module, cache_key, module, arguments, read_ranges, write_ranges,
                      exit_hook, launch_metadata):
        self._active_dies.add(die)
        self._stream_sync_targets[(die, id(sync_module))] = (die, stream_handle, sync_module)
        self._pinned_args.append(arguments)
        self._pinned_modules.append((cache_key, module))
        self._die_reads[die].extend(read_ranges)
        self._die_writes[die].extend(write_ranges)
        if exit_hook is not None:
            self._pending_exit_hooks.append((exit_hook, launch_metadata))

    def _clear_state(self):
        self._active_dies.clear()
        self._stream_sync_targets.clear()
        self._pinned_args.clear()
        self._pinned_modules.clear()
        self._pending_exit_hooks.clear()
        self._die_reads[0].clear()
        self._die_reads[1].clear()
        self._die_writes[0].clear()
        self._die_writes[1].clear()

    def synchronize(self, *, run_exit_hooks=True):
        if self._capture_stream:
            hooks = list(self._pending_exit_hooks)
            self._clear_state()
            if run_exit_hooks:
                for hook, launch_metadata in hooks:
                    hook(launch_metadata)
            return
        if not self._active_dies and not self._pinned_modules:
            self._clear_state()
            return
        sync_error = None
        sync_modules = OrderedDict()
        for _die, stream_handle, mod in sorted(self._stream_sync_targets.values(), key=lambda item: item[0]):
            sync_modules[id(mod)] = mod
            try:
                mod.sync_stream(self.device, stream_handle)
            except BaseException as exc:
                if sync_error is None:
                    sync_error = exc
        if sync_modules:
            owner_for_device = next(iter(sync_modules.values()))
            try:
                owner_for_device.sync_device(self.device)
            except BaseException as exc:
                if sync_error is None:
                    sync_error = exc
        if sync_error is not None:
            with _module_cache_lock:
                for die in self._active_dies:
                    _quarantined_streams.add((self.device, die))
                for cache_key, module in self._pinned_modules:
                    _quarantined_modules[id(module)] = (cache_key, module)
                _quarantined_parallel_scopes.append((
                    self.device,
                    list(sync_modules.values()),
                    list(self._pinned_args),
                    list(self._pinned_modules),
                    list(self._active_dies),
                ))
            self._clear_state()
            raise sync_error
        with _module_cache_lock:
            for cache_key, module in self._pinned_modules:
                _finish_module_use(cache_key, module, failed=False)
        hooks = list(self._pending_exit_hooks)
        self._clear_state()
        if run_exit_hooks:
            for hook, launch_metadata in hooks:
                hook(launch_metadata)

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self.synchronize(run_exit_hooks=(exc_type is None))
        finally:
            if self._token is not None:
                _active_parallel_scope.reset(self._token)
                self._token = None
        return False


def dual_die_parallel(device=None):
    """Return a barrier-closed context manager for concurrent Die-0 / Die-1 launches.

    Submit Triton kernels inside nested ``die_affinity(0)`` and ``die_affinity(1)``
    blocks; avoid submitting ``torch-lpu`` operations on shared tensors inside the
    scope until the exit barrier completes.
    """
    return _DualDieParallelScope(device=device)


def recover_launcher_modules():
    """Unload quarantined modules after completion; never replay failed kernels.

    The native unload path waits on the owning device and releases pending CPU
    allocations/argument references before code and ELF storage. Failed recovery
    keeps the module retained. Active calls are skipped; normal idle cache entries
    are unaffected. A later launch using the same key also attempts recovery.
    """
    with _module_cache_lock:
        _recover_parallel_scopes()
        _recover_modules()


def _recover_modules(selected=None):
    for key, module in list(_quarantined_modules.values()):
        if key in _active_modules or key in _graph_pinned_modules or (selected is not None and key != selected):
            continue
        _unload_sdk_module(key, module)
        _remove_from_cache(key, module)


def _evict_module(device_index=0):
    # Callers hold the lock; active, graph-pinned, and recursively used modules
    # cannot be evicted.
    cache = _cache_for_device(device_index)
    for key, module in cache.items():
        if key not in _active_modules and key not in _graph_pinned_modules:
            _unload_sdk_module(key, module)
            del cache[key]
            _module_footprints.pop(id(module), None)
            return True
    return False


def _evict_for_budget(device_index, needed_bytes):
    """Proactively unload idle LRU modules before exceeding the per-device pool budget."""
    cache = _cache_for_device(device_index)
    while _cache_footprint(cache) + needed_bytes > _MAX_MODULE_CACHE_BYTES:
        if not _evict_module(device_index):
            break


def _import_launcher(name, cache_path):
    spec = importlib.util.spec_from_file_location(name, cache_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_sdk_module(key, name, cache_path, elf, device_index=0):
    needed_bytes = _module_pool_footprint(elf)
    _evict_for_budget(device_index, needed_bytes)
    module = _import_launcher(name, cache_path)
    try:
        while True:
            try:
                module.load(elf)
                _module_footprints[id(module)] = needed_bytes
                return module
            except MemoryError:
                if not _evict_module(device_index):
                    raise
    except BaseException:
        _module_footprints.pop(id(module), None)
        try:
            _unload_sdk_module(key, module)
        except BaseException:
            logging.getLogger(__name__).debug("Retained a partially loaded EVAS module", exc_info=True)
        raise


def _finish_module_use(key, module, failed):
    # Clear quarantine only after a clean call when no failed sibling launch
    # still has deferred cleanups queued inside the native extension.
    if not failed and not getattr(module, "has_pending_work", lambda: False)():
        _quarantined_modules.pop(id(module), None)
    _active_modules[key] -= 1
    if not _active_modules[key]:
        del _active_modules[key]


def _acquire_cached_module(device_index, key, name, cache_path, elf, *, die=None, parallel_scope=None):
    """Look up or load a cached SDK module and pin it active under ``_module_cache_lock``."""
    cache_key = _device_cache_key(device_index, key)
    with _module_cache_lock:
        if parallel_scope is not None and (device_index, die) in _quarantined_streams:
            raise RuntimeError(
                f"EVAS die-{die} stream on device {device_index} is quarantined; call recover_launcher_modules() first")
        _recover_modules(cache_key)
        cache = _cache_for_device(device_index)
        module = cache.get(cache_key)
        if module is None:
            module = _load_sdk_module(cache_key, name, cache_path, elf, device_index=device_index)
            cache[cache_key] = module
        cache.move_to_end(cache_key)
        stream_handle = 0
        if parallel_scope is not None:
            stream_handle, _stream_owner = _get_die_stream(device_index, die, module)
        _active_modules[cache_key] = _active_modules.get(cache_key, 0) + 1
    return cache_key, module, stream_handle


def _run_sync_module_call(cache_key, module, fn, args):
    failed = True
    try:
        result = fn(*args)
        failed = False
        return result
    except BaseException:
        with _module_cache_lock:
            _quarantined_modules[id(module)] = (cache_key, module)
        raise
    finally:
        with _module_cache_lock:
            _finish_module_use(cache_key, module, failed)


def _launch_cached_module(key, name, cache_path, elf, args, device_index=0):
    """Load/reuse code per device, run once, and retain resources that failed cleanup.

    The lock covers cache lookup, recovery, eviction, and active-call tracking
    and is released around native launch so calls on distinct devices or
    threads do not serialize on a global lock. Active counts prevent eviction
    of in-flight and outer recursive calls. Only SDK module loading may be
    retried after idle-module eviction on the target device.
    """
    cache_key, module, _ = _acquire_cached_module(device_index, key, name, cache_path, elf)
    return _run_sync_module_call(cache_key, module, module.launch, args)


def _launch_cached_module_capture(
    key,
    name,
    cache_path,
    elf,
    dimensions,
    metadata,
    launch_metadata,
    bound_arguments,
    *,
    device_index=0,
    die=None,
    capture_stream=0,
):
    """Submit a cached SDK module asynchronously onto an active LPU capture stream."""
    config = hardware.EPOCH100
    if die is not None:
        cluster_num = config.clusters_per_die
        affinitymap = config.die_affinity_mask(die)
    else:
        cluster_num = config.total_clusters
        affinitymap = 0  # evAffinityMapDefault
    cache_key, module, _ = _acquire_cached_module(device_index, key, name, cache_path, elf)
    with _module_cache_lock:
        _graph_pinned_modules.add(cache_key)
    native_args = (
        *dimensions,
        metadata,
        launch_metadata,
        None,
        None,
        device_index,
        cluster_num,
        affinitymap,
        capture_stream,
        0,
        *bound_arguments,
    )
    return _run_sync_module_call(cache_key, module, module.launch_affinity, native_args)


def _launch_cached_module_affinity(
        key,
        name,
        cache_path,
        elf,
        dimensions,
        metadata,
        launch_metadata,
        bound_arguments,
        *,
        device_index=0,
        die=0,
        parallel_scope=None,
        pinned_arguments=None,
        read_ranges=(),
        write_ranges=(),
        launch_exit_hook=None,
):
    """Launch a cached module on a single physical die, synchronously or inside a parallel scope."""
    config = hardware.EPOCH100
    cluster_num = config.clusters_per_die
    affinitymap = config.die_affinity_mask(die)
    cache_key, module, stream_handle = _acquire_cached_module(device_index, key, name, cache_path, elf, die=die,
                                                              parallel_scope=parallel_scope)
    do_sync = 0 if parallel_scope is not None else 1
    native_args = (
        *dimensions,
        metadata,
        launch_metadata,
        None,
        None,
        device_index,
        cluster_num,
        affinitymap,
        stream_handle,
        do_sync,
        *bound_arguments,
    )
    if parallel_scope is None:
        return _run_sync_module_call(cache_key, module, module.launch_affinity, native_args)

    try:
        result = module.launch_affinity(*native_args)
    except BaseException:
        with _module_cache_lock:
            _quarantined_modules[id(module)] = (cache_key, module)
            if getattr(module, "has_pending_work", lambda: False)():
                _quarantined_streams.add((device_index, die))
            _finish_module_use(cache_key, module, failed=True)
        raise

    # Keep `_active_modules[cache_key]` and Python arguments pinned until
    # `parallel_scope.synchronize()` drains both streams and `evDeviceSynchronize`.
    parallel_scope.record_launch(
        die,
        stream_handle,
        module,
        cache_key,
        module,
        pinned_arguments if pinned_arguments is not None else bound_arguments,
        read_ranges,
        write_ranges,
        launch_exit_hook,
        launch_metadata,
    )
    return result


def _ty_to_cpp(ty):
    # Pointer payloads are opaque SDK addresses, independent of element dtype.
    if ty.startswith("*"):
        return "void*"
    ty = re.sub(r"^f(16|32|64)$", r"fp\1", ty)
    return {
        "i1": "int32_t", "u1": "uint32_t", "i8": "int8_t", "u8": "uint8_t", "i16": "int16_t", "u16": "uint16_t", "i32":
        "int32_t", "u32": "uint32_t", "i64": "int64_t", "u64": "uint64_t", "fp16": "float", "bf16": "float", "fp32":
        "float", "fp64": "double"
    }[ty]


def _argument_index(index, names):
    if isinstance(index, tuple):
        if len(index) != 1:
            raise ValueError("EVAS launcher does not support nested tuple arguments")
        index = index[0]
    if isinstance(index, str):
        if names is None:
            raise ValueError("Named EVAS arguments require source parameter names")
        return names.index(index)
    return operator.index(index)


def _runtime_signature(signature, constants, names):
    """Order runtime types by original index, removing constexpr/specialized slots."""
    constants = {_argument_index(index, names) for index in constants}
    signature = {_argument_index(index, names): ty for index, ty in signature.items()}
    return {index: ty for index, ty in sorted(signature.items()) if ty != "constexpr" and index not in constants}


def _normalize_arguments(signature, arguments, source_count):
    if len(arguments) == len(signature):
        return list(arguments)
    if len(arguments) != source_count:
        raise ValueError("EVAS launcher argument count disagrees with its signature")
    return [arguments[index] for index in signature]


def _pointer_arguments(signature, arguments):
    return ((index, ty, argument) for (index, ty), argument in zip(signature.items(), arguments) if ty.startswith("*"))


def _current_device():
    """Honor torch-lpu selection without importing it for offline/CPU use."""
    interface = getattr(sys.modules.get("torch"), "lpu", None)
    return interface.current_device() if interface is not None else 0


def _device_index(signature, arguments, roles):
    devices = set()
    for (_, ty), argument, role in zip(signature.items(), arguments, roles):
        if not ty.startswith("*") or role == "none":
            continue
        device = getattr(argument, "device", None)
        if device is None or device.type == "cpu":
            continue
        if device.type != "lpu":
            raise ValueError(f"EVAS pointer argument uses unsupported device: {device}")
        if device.index is not None:
            devices.add(operator.index(device.index))
    if len(devices) > 1:
        raise ValueError(f"EVAS kernel arguments use multiple devices: {sorted(devices)}")
    return next(iter(devices)) if devices else _current_device()


def _cpu_storage(argument):
    """Validate raw CPU view bounds and return storage identity plus byte offset."""
    base_tensor = getattr(argument, "_base", None)
    if any(getattr(argument, name, getattr(base_tensor, name, lambda: False))() for name in ("is_conj", "is_neg")):
        raise ValueError("EVAS CPU staging requires resolved conjugate/negative views")
    storage = argument.untyped_storage()
    base, size = operator.index(storage.data_ptr()), operator.index(storage.nbytes())
    offset = operator.index(argument.data_ptr()) - base
    _check_bounds(tuple(argument.shape), tuple(argument.stride()), argument.element_size(), offset, size)
    return (base, size), offset


def _cpu_groups(signature, arguments, roles):
    """Group CPU aliases by backing storage; unused pointers incur no staging.

    Preserve complete storage even for write-only roles: these describe effects,
    not full coverage. Byte-based copies preserve strided and mixed-dtype aliases.
    Independently described overlapping roots require a common storage identity.
    """
    groups = {}
    for ((index, ty), argument, role) in zip(signature.items(), arguments, roles):
        if not ty.startswith("*") or getattr(getattr(argument, "device", None), "type",
                                             None) != "cpu" or role == "none":
            continue
        key, _offset = _cpu_storage(argument)
        group = groups.setdefault(key, {"write": False, "members": []})
        group["write"] |= "w" in role
        group["members"].append(index)
    keys = list(groups)
    for i, (base, size) in enumerate(keys):
        if any(max(base, other) < min(base + size, other + length) for other, length in keys[:i]):
            raise ValueError("EVAS overlapping CPU buffers require a common storage descriptor")
    return list(groups.values())


def _cpu_staging_code(groups):
    """Emit dynamic host-staging C++ keyed only by alias topology and write flags.

    Storage base addresses, byte sizes and per-member offsets are read at call
    time via ``getCpuStorage`` using ``uintptr_t`` arithmetic (avoiding UB on
    empty/null pointers). Varying tensor lengths or slice offsets therefore
    reuse one compiled host extension instead of compiling one .so per shape.
    """
    before, after = [], []
    for slot, group in enumerate(groups):
        first = group["members"][0]
        before.extend((
            f"CpuStorageInfo cpu_info{slot} = getCpuStorage(_arg{first});",
            f"if (!cpu_info{slot}.valid) return NULL;",
            f"void *cpu_host{slot} = cpu_info{slot}.host_ptr;",
            f"size_t cpu_size{slot} = cpu_info{slot}.size;",
            f"void *cpu_device{slot} = NULL;",
            f"if (!stage_cpu(state, args, cpu_host{slot}, cpu_size{slot}, &cpu_device{slot})) return NULL;",
        ))
        for index in group["members"]:
            before.append(f"uintptr_t cpu_off{index} = reinterpret_cast<uintptr_t>(ptr_info{index}.dev_ptr) "
                          f"- reinterpret_cast<uintptr_t>(cpu_host{slot});")
            before.append(f"ptr_info{index}.dev_ptr = cpu_device{slot} "
                          f"? reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(cpu_device{slot}) + cpu_off{index}) "
                          f": NULL;")
        if group["write"]:
            after.append(
                f"if (!copy_cpu(state, cpu_host{slot}, cpu_device{slot}, cpu_size{slot}, evMemcpyDeviceToHost)) "
                f"return NULL;")
    return "\n".join(before), "\n".join(after)


def _launcher_extension(source, image):
    """Build/reuse host code keyed by source, ELF, options and evcc contents."""
    command = compile_mod_command("SOURCE_PLACEHOLDER", "TARGET_PLACEHOLDER")
    identity = "\0".join([*command, tool_digest(command[0])]).encode("utf-8")
    key = hashlib.sha256(source.encode("utf-8") + image + identity).hexdigest()
    name = f"__triton_evas_launcher_{key[:16]}"
    source = source.replace("MODULE_NAME_PLACEHOLDER", name)
    cache = get_cache_manager(key)
    filename = f"{name}.so"
    path = cache.get_file(filename)
    if path is None:
        cache.put(source, f"{name}.cc")
        path = cache.put(compile_module_from_src(source.encode("utf-8")), filename, binary=True)
    return key, name, path


def _launch_roles(signature, contract, use_local_abi):
    roles = _verified_roles(contract, len(signature))
    roles = list(roles) if roles is not None else ["rw" if ty.startswith("*") else "none" for ty in signature.values()]
    if use_local_abi:
        roles.extend(value for ty, role in zip(signature.values(), tuple(roles)) if ty.startswith("*")
                     for value in (role, "none", "none"))
    return roles


def _plan_for_launch(signature, arguments, metadata, dimensions, use_local_abi):
    """Choose logical-buffer preparation without changing the compiled pointer ABI.

    Automatic dual-die launches delegate local/shared selection to
    make_buffer_plan. Non-local CPU-only calls need no LPU buffer bridge here;
    CPU staging is generated later from the final bound arguments.
    """
    contract = metadata[7] if len(metadata) > 7 else None
    graph = metadata[8] if len(metadata) > 8 else None
    if bool(graph and graph.get("abi")) != use_local_abi:
        raise ValueError("EVAS local-window launcher ABI mismatch; recompile the kernel")
    if use_local_abi:
        register_immutable_graph(graph)
        return make_buffer_plan(signature, arguments, contract, graph, dimensions)
    if not any(
            getattr(getattr(value, "device", None), "type", None) == "lpu"
            for _, _, value in _pointer_arguments(signature, arguments)):
        return None
    return make_buffer_plan(signature, arguments, contract, graph, dimensions)


def _plan_for_single_die(signature, arguments, metadata, use_local_abi):
    """Build a full-buffer plan for single-die launches without dual-die shard splitting."""
    contract = metadata[7] if len(metadata) > 7 else None
    graph = metadata[8] if len(metadata) > 8 else None
    if bool(graph and graph.get("abi")) != use_local_abi:
        raise ValueError("EVAS local-window launcher ABI mismatch; recompile the kernel")
    if not any(
            getattr(getattr(value, "device", None), "type", None) == "lpu"
            for _, _, value in _pointer_arguments(signature, arguments)):
        return None
    return make_buffer_plan(signature, arguments, contract, None, None)


def _extend_local_identity_bindings(signature, bindings):
    """Append identity (ptr, 0, 0) slots for kernels compiled with the local-window ABI."""
    extended = list(bindings)
    for ty, value in zip(signature.values(), bindings):
        if ty.startswith("*"):
            extended.extend((value, 0, 0))
    return extended


def _plan_hazard_ranges(plan):
    """Return conservative (read_ranges, write_ranges) for cross-die conflict checks."""
    if plan is None:
        return (), ()
    reads, writes = [], []
    for group in plan.groups.values():
        ranges = group["descriptor"].physical_ranges
        if not ranges:
            continue
        if plan.roles is None:
            reads.extend(ranges)
            writes.extend(ranges)
            continue
        if any("r" in plan.roles[pos] for pos, _ in group["positions"]):
            reads.extend(ranges)
        if any("w" in plan.roles[pos] for pos, _ in group["positions"]):
            writes.extend(ranges)
    return tuple(reads), tuple(writes)


def _validate_parallel_arguments(signature, arguments, roles, plan, target_device):
    """Reject arguments that cannot safely execute inside a barrier-closed parallel scope."""
    for pos, ((_index, ty), value) in enumerate(zip(signature.items(), arguments)):
        if not ty.startswith("*") or roles[pos] == "none" or value is None:
            continue
        if isinstance(value, int):
            if value != 0:
                raise ValueError("EVAS dual_die_parallel does not support raw integer pointers; pass Tensor arguments")
            continue
        if getattr(getattr(value, "device", None), "type", None) == "cpu":
            raise ValueError("EVAS dual_die_parallel does not support CPU-staged tensors")
    if plan is not None:
        if plan.raw_pointers:
            raise ValueError("EVAS dual_die_parallel does not support raw integer pointers; pass Tensor arguments")
        if any(group["descriptor"].materialize for group in plan.groups.values()):
            raise ValueError("EVAS dual_die_parallel does not support split_dim >= 0 tensors requiring staging; "
                             "pass complete single-die tensors")
        if plan.device is not None:
            plan_dev = 0 if plan.device.index is None else operator.index(plan.device.index)
            if plan_dev != target_device:
                raise ValueError(
                    f"EVAS dual_die_parallel argument device {plan_dev} does not match scope device {target_device}")


class _Launcher:
    """Callable specialization binding the Triton launch ABI to SDK execution.

    cu_function supplies compiled ELF bytes. Runtime arguments may be the full
    source list or the compact non-constant list in original-index order. The
    packed metadata is produced by EvasBackend.pack_metadata; callbacks receive
    launch_metadata, before buffer-plan entry and after successful plan exit.
    stream is accepted but not forwarded; SDK default-stream work is completed
    synchronously before return.
    """

    def __init__(self, signature, constants, source, names, placeholder, use_local_abi):
        self.signature = _runtime_signature(signature, constants, names)
        indices = [_argument_index(index, names) for index in (*signature, *constants)]
        self.source_count = len(names) if names is not None else max(indices, default=-1) + 1
        self.launch_signature = local_signature(self.signature) if use_local_abi else self.signature
        self._launch_ptr_positions = tuple(pos for pos, ty in enumerate(self.launch_signature.values())
                                           if ty.startswith("*"))
        self.source, self.placeholder, self.use_local_abi = source, placeholder, use_local_abi
        self._extension_cache = {}
        self._extension_cache_lock = threading.Lock()

    def _bound_launch(
            self,
            dimensions,
            image,
            metadata,
            launch_metadata,
            arguments,
            roles,
            skip_input_wait=False,
            die=None,
            parallel_scope=None,
            pinned_arguments=None,
            read_ranges=(),
            write_ranges=(),
            launch_exit_hook=None,
    ):
        if len(arguments) != len(self.launch_signature):
            raise ValueError("EVAS bound launcher argument count disagrees with its ABI")
        device = _device_index(self.launch_signature, arguments, roles)
        cpu_groups = _cpu_groups(self.launch_signature, arguments, roles)
        if parallel_scope is not None:
            if device != parallel_scope.device:
                raise ValueError(
                    f"EVAS dual_die_parallel launch device {device} does not match scope device {parallel_scope.device}"
                )
            if cpu_groups:
                raise ValueError("EVAS dual_die_parallel does not support CPU-staged tensors")
        # Cache compiled extension metadata per launcher instance so warm calls
        # skip re-hashing evcc/ELF bytes and probing the disk cache. Direct
        # calls to `_launcher_extension` still re-hash `evcc` to preserve
        # in-place host-compiler replacement invalidation.
        cpu_topology = tuple((tuple(group["members"]), group["write"]) for group in cpu_groups)
        ext_key = (
            device,
            metadata[6],
            cpu_topology,
            image,
            os.environ.get("EVAS_SDK_ROOT"),
            os.environ.get("EVAS_GCC_INSTALL_DIR"),
        )
        with self._extension_cache_lock:
            cached = self._extension_cache.get(ext_key)
        if cached is None:
            before, after = _cpu_staging_code(cpu_groups)
            source = self.source.replace("HOST_TO_DEVICE_PLACE_HOLDER",
                                         before).replace("DEVICE_TO_HOST_PLACE_HOLDER", after)
            source = source.replace(self.placeholder, metadata[6]).replace("DEVICE_INDEX_PLACEHOLDER", str(device))
            cached = _launcher_extension(source, image)
            with self._extension_cache_lock:
                self._extension_cache.setdefault(ext_key, cached)
                cached = self._extension_cache[ext_key]
        key, name, path = cached
        capture_stream = (parallel_scope._capture_stream
                          if parallel_scope is not None else _active_capture_stream(device))
        if capture_stream:
            if cpu_groups:
                raise ValueError("EVAS LPU graph capture does not support CPU-staged tensors")
            result = _launch_cached_module_capture(
                key,
                name,
                path,
                image,
                dimensions,
                metadata,
                launch_metadata,
                arguments,
                device_index=device,
                die=die,
                capture_stream=capture_stream,
            )
            if parallel_scope is not None and launch_exit_hook is not None:
                parallel_scope._pending_exit_hooks.append((launch_exit_hook, launch_metadata))
            return result
        if not skip_input_wait and parallel_scope is None and any(
                roles[pos] != "none" and getattr(getattr(arguments[pos], "device", None), "type", None) == "lpu"
                for pos in self._launch_ptr_positions):
            _wait_for_input_stream(device)
        if die is not None:
            return _launch_cached_module_affinity(
                key,
                name,
                path,
                image,
                dimensions,
                metadata,
                launch_metadata,
                arguments,
                device_index=device,
                die=die,
                parallel_scope=parallel_scope,
                pinned_arguments=pinned_arguments,
                read_ranges=read_ranges,
                write_ranges=write_ranges,
                launch_exit_hook=launch_exit_hook,
            )
        return _launch_cached_module(key, name, path, image,
                                     (*dimensions, metadata, launch_metadata, None, None, device, *arguments),
                                     device_index=device)

    def __call__(self, gridX, gridY, gridZ, stream, cu_function, kernel_metadata, launch_metadata, launch_enter_hook,
                 launch_exit_hook, *arguments):
        dimensions = canonical_grid((gridX, gridY, gridZ))
        if not all(dimensions):
            return None
        arguments = _normalize_arguments(self.signature, arguments, self.source_count)
        contract = kernel_metadata[7] if len(kernel_metadata) > 7 else None
        roles = _launch_roles(self.signature, contract, self.use_local_abi)
        active_die = _active_die_affinity.get()
        parallel_scope = _active_parallel_scope.get()

        if parallel_scope is not None:
            if active_die is None:
                raise RuntimeError(
                    "EVAS launches inside dual_die_parallel must select a single die via die_affinity(0) or die_affinity(1)"
                )
            plan = _plan_for_single_die(self.signature, arguments, kernel_metadata, self.use_local_abi)
            _validate_parallel_arguments(self.signature, arguments, roles, plan, parallel_scope.device)
            read_ranges, write_ranges = _plan_hazard_ranges(plan)
            parallel_scope.check_hazards(active_die, read_ranges, write_ranges)
            if launch_enter_hook is not None:
                launch_enter_hook(launch_metadata)
            bound = plan.bindings if plan is not None else arguments
            if self.use_local_abi:
                bound = _extend_local_identity_bindings(self.signature, bound)
            return self._bound_launch(
                dimensions,
                cu_function,
                kernel_metadata,
                launch_metadata,
                bound,
                roles,
                skip_input_wait=True,
                die=active_die,
                parallel_scope=parallel_scope,
                pinned_arguments=(tuple(arguments), tuple(bound)),
                read_ranges=read_ranges,
                write_ranges=write_ranges,
                launch_exit_hook=launch_exit_hook,
            )

        plan = (_plan_for_single_die(self.signature, arguments, kernel_metadata,
                                     self.use_local_abi) if active_die is not None else _plan_for_launch(
                                         self.signature, arguments, kernel_metadata, dimensions, self.use_local_abi))
        if launch_enter_hook is not None:
            launch_enter_hook(launch_metadata)
        with plan if plan is not None else nullcontext():
            bound = plan.bindings if plan is not None else arguments
            if active_die is not None and self.use_local_abi:
                bound = _extend_local_identity_bindings(self.signature, bound)
            elif hasattr(plan, "local_report"):
                logging.getLogger(__name__).debug("EVAS buffer plan: %s", plan.local_report)
            skip_input_wait = bool(getattr(plan, "_input_synchronized", False))
            result = self._bound_launch(
                dimensions,
                cu_function,
                kernel_metadata,
                launch_metadata,
                bound,
                roles,
                skip_input_wait=skip_input_wait,
                die=active_die,
            )
            if plan is not None:
                plan._kernel_synchronized = True
        if launch_exit_hook is not None:
            launch_exit_hook(launch_metadata)
        return result


def compile_module(signature, constants, launcher_src, arg_names, launch_call_placeholder, use_local_abi=False):
    """Create a call adapter; host compilation/SDK loading wait for a nonzero grid.

    launcher_src is a generated C++ template, not device source. Constants and
    arg_names retain source-index bindings; use_local_abi selects the compiled
    pointer/origin extension, which runtime metadata must also advertise.
    """
    return _Launcher(signature, constants, launcher_src, arg_names, launch_call_placeholder, use_local_abi)


def _extracted_type(ty):
    if ty[0] == '*':
        return "PyObject*"
    return _ty_to_cpp(ty)


def _format_of(ty):
    return {
        "PyObject*": "O",
        "float": "f",
        "double": "d",
        "long": "l",
        "int8_t": "B",
        "int16_t": "h",
        "int32_t": "i",
        "int64_t": "l",
        "uint8_t": "B",
        "uint16_t": "H",
        "uint32_t": "I",
        "uint64_t": "K",
    }[ty]


def _generate_launcher(constants, signature, kernel_name):
    """Generate the host extension template with load/unload/launch entry points.

    Snapshot the epoch100 scheduling profile and preserve original argument indices.
    Device, entry, CPU staging and module-name placeholders are resolved later.
    Native argument slots are eight-byte containers followed by three grid slots;
    CPU buffers and pending Python references remain owned until SDK completion.
    """
    config = hardware.EPOCH100
    # The pointer/origin ABI and SDK AutoBlockify still describe exactly two dies.
    if config.die_count != 2:
        raise ValueError("EVAS launcher requires a two-die hardware profile; SDK and buffer ABIs must match")
    signature = _runtime_signature(signature, constants, None)
    args_format = ''.join(_format_of(_extracted_type(ty)) for ty in signature.values())
    format = "iiiOOOOi" + args_format
    format_affinity = "iiiOOOOiiKKi" + args_format
    args_list = ', '.join([
        "&gridX", "&gridY", "&gridZ", "&kernel_metadata", "&launch_metadata", "&launch_enter_hook", "&launch_exit_hook",
        "&device_index", *(f"&_arg{i}" for i in signature)
    ])
    args_list_affinity = ', '.join([
        "&gridX", "&gridY", "&gridZ", "&kernel_metadata", "&launch_metadata", "&launch_enter_hook", "&launch_exit_hook",
        "&device_index", "&cluster_num", "&affinitymap_arg", "&stream_arg", "&do_sync",
        *(f"&_arg{i}" for i in signature)
    ])
    params = list(signature.items())
    pointer_setup = "\n".join(f"DevicePtrInfo ptr_info{i} = getPointer(_arg{i});\n"
                              f"if (!ptr_info{i}.valid) return NULL;" for i, ty in params if ty.startswith("*"))
    declarations = "\n".join(f"{_extracted_type(ty)} _arg{i};" for i, ty in params)
    slot_arguments = ", ".join(
        f"(void *)&kernel_slots[{i}], (void *)sizeof(kernel_slots[{i}])" for i in range(len(params) + 3))
    slot_copies = []
    for slot, (i, ty) in enumerate(params):
        value = f"ptr_info{i}.dev_ptr" if ty[0] == "*" else f"_arg{i}"
        slot_copies.append(f'  static_assert(sizeof({value}) <= sizeof(kernel_slots[{slot}]), '
                           '"kernel argument exceeds SDK slot");\n'
                           f'  memcpy(&kernel_slots[{slot}], &({value}), sizeof({value}));')
    slot_setup = "\n".join(slot_copies)
    return f"""
// EVAS hardware profile: {config.name}; must match SDK AutoBlockify.
// Python defines feature-test macros and must precede system/runtime headers.
#include <Python.h>
#include <assert.h>
#include <stdbool.h>
#include <hpe.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <mutex>
#include <utility>
#include <vector>

static bool module_loaded = false;
static bool module_ready = false;
static evModule_t module;
static PyObject *module_buffer = NULL;
static const int module_device = DEVICE_INDEX_PLACEHOLDER;
static const char *kernel_name = "{kernel_name}";

static PyObject* runtime_error(evError_t status, const char *operation) {{
  PyErr_Format(PyExc_RuntimeError, "%s failed: %d (%s)", operation,
               (int)status, evGetErrorName(status));
  return NULL;
}}

// Per-invocation resource state kept on the launch() stack so reentrant
// data_ptr() callbacks and concurrent calls never clobber each other's CPU
// buffers or pending Python references. Only failed cleanups are moved into
// `pending_cleanups` under `pending_mutex` for later draining or unload().
struct LaunchState {{
  std::vector<void *> cpu_buffers;
  PyObject *pending_arguments = NULL;
  bool work_pending = false;
}};

static std::mutex pending_mutex;
static std::vector<LaunchState> pending_cleanups;

static bool checked(evError_t status, const char *operation) {{
  if (status == evSuccess)
    return true;
  if (!PyErr_Occurred())
    runtime_error(status, operation);
  return false;
}}

static bool has_pending_cleanups() {{
  std::lock_guard<std::mutex> guard(pending_mutex);
  return !pending_cleanups.empty();
}}

static void stash_pending_cleanup(LaunchState &&state) {{
  if (!state.work_pending && state.cpu_buffers.empty() && !state.pending_arguments)
    return;
  std::lock_guard<std::mutex> guard(pending_mutex);
  pending_cleanups.push_back(std::move(state));
}}

static void retain_arguments(LaunchState &state, PyObject *args) {{
  if (!state.pending_arguments) {{
    Py_INCREF(args);
    state.pending_arguments = args;
  }}
  state.work_pending = true;
}}

static bool release_state(LaunchState &state) {{
  // Release the GIL only around blocking device synchronization; all Python
  // refcount and exception operations remain strictly under the GIL.
  if (state.work_pending) {{
    evError_t status;
    Py_BEGIN_ALLOW_THREADS
    status = evDeviceSynchronize();
    Py_END_ALLOW_THREADS
    if (!checked(status, "evDeviceSynchronize during cleanup"))
      return false;
    state.work_pending = false;
  }}
  for (void *&buffer : state.cpu_buffers) {{
    if (buffer) {{
      if (!checked(evFree(buffer), "evFree"))
        return false;
      buffer = NULL;
    }}
  }}
  state.cpu_buffers.clear();
  Py_CLEAR(state.pending_arguments);
  return true;
}}

static bool release_pending_work(bool already_synced = false) {{
  // Swap out queued cleanups before waiting or touching Python objects so
  // `pending_mutex` is never held across blocking SDK calls or Py_CLEAR.
  std::vector<LaunchState> drained;
  {{
    std::lock_guard<std::mutex> guard(pending_mutex);
    if (pending_cleanups.empty())
      return true;
    drained.swap(pending_cleanups);
  }}
  for (size_t i = 0; i < drained.size(); ++i) {{
    if (already_synced)
      drained[i].work_pending = false;
    if (!release_state(drained[i])) {{
      std::lock_guard<std::mutex> guard(pending_mutex);
      for (size_t j = i; j < drained.size(); ++j)
        pending_cleanups.push_back(std::move(drained[j]));
      return false;
    }}
  }}
  return true;
}}

[[maybe_unused]] static bool copy_cpu(LaunchState &state, void *destination, const void *source, size_t size,
                                      evMemcpyKind_t kind) {{
  if (!size)
    return true;
  state.work_pending = true;
  return checked(evMemcpy(destination, source, size, kind, evAffinityMapDefault), "evMemcpy");
}}

[[maybe_unused]] static bool stage_cpu(LaunchState &state, PyObject *args, void *host, size_t size, void **device) {{
  if (!size)
    return true;
  evError_t status = evMalloc(device, size, evAffinityMapDefault);
  if (*device)
    state.cpu_buffers.push_back(*device);
  if (!checked(status, "evMalloc"))
    return false;
  retain_arguments(state, args);
  return copy_cpu(state, *device, host, size, evMemcpyHostToDevice);
}}

static PyObject* load(PyObject* self, PyObject* image) {{
  if (module_loaded && module_ready)
    Py_RETURN_NONE;
  if (module_loaded) {{
    PyErr_SetString(PyExc_RuntimeError, "Previous module load failed; unload before retrying");
    return NULL;
  }}
  char *input_buf = NULL;
  Py_ssize_t file_size = 0;
  if (PyBytes_AsStringAndSize(image, &input_buf, &file_size) < 0)
    return NULL;
  if (file_size == 0) {{
    PyErr_SetString(PyExc_ValueError, "Kernel ELF is empty");
    return NULL;
  }}
  evError_t status = evSetDevice(module_device);
  if (status != evSuccess)
    return runtime_error(status, "evSetDevice");
  status = evModuleLoadData(&module, input_buf, file_size);
  if (status != evSuccess) {{
    module = NULL;
    if (status == evErrorDeviceOutOfMemory) {{
      PyErr_SetString(PyExc_MemoryError, "evModuleLoadData: device module memory exhausted");
      return NULL;
    }}
    return runtime_error(status, "evModuleLoadData");
  }}
  evFunc hfunc;
  status = evModuleGetFunction(&hfunc, module, kernel_name);
  if (status != evSuccess || hfunc == (evFunc)NULL) {{
    evError_t cleanup_status = evModuleUnload(module);
    if (cleanup_status != evSuccess) {{
      Py_INCREF(image);
      module_buffer = image;
      module_loaded = true;
      return runtime_error(cleanup_status, "evModuleUnload after failed entry lookup");
    }}
    module = NULL;
    if (status != evSuccess)
      return runtime_error(status, "evModuleGetFunction");
    PyErr_SetString(PyExc_RuntimeError, "Kernel entry point is NULL");
    return NULL;
  }}
  // Retain the ELF buffer until unload, including runtimes that borrow it.
  Py_INCREF(image);
  module_buffer = image;
  module_loaded = true;
  module_ready = true;
  Py_RETURN_NONE;
}}

static PyObject* unload(PyObject* self, PyObject* unused) {{
  if (module_loaded) {{
    int previous_device;
    evError_t status = evGetDevice(&previous_device);
    if (status != evSuccess)
      return runtime_error(status, "evGetDevice");
    status = evSetDevice(module_device);
    if (status != evSuccess)
      return runtime_error(status, "evSetDevice");
    Py_BEGIN_ALLOW_THREADS
    status = evDeviceSynchronize();
    Py_END_ALLOW_THREADS
    if (status != evSuccess) {{
      evSetDevice(previous_device);
      return runtime_error(status, "evDeviceSynchronize");
    }}
    if (!release_pending_work(/*already_synced=*/true)) {{
      evSetDevice(previous_device);
      return NULL;
    }}
    status = evModuleUnload(module);
    evError_t restore_status = evSetDevice(previous_device);
    if (status != evSuccess)
      return runtime_error(status, "evModuleUnload");
    module_loaded = false;
    module_ready = false;
    module = NULL;
    Py_CLEAR(module_buffer);
    if (restore_status != evSuccess)
      return runtime_error(restore_status, "restore previous device");
  }}
  Py_RETURN_NONE;
}}

typedef struct _DevicePtrInfo {{
  void *dev_ptr;
  bool valid;
}} DevicePtrInfo;

[[maybe_unused]] static inline DevicePtrInfo getPointer(PyObject *obj) {{
  DevicePtrInfo ptr_info;
  ptr_info.dev_ptr = 0;
  ptr_info.valid = true;
  if (PyLong_Check(obj)) {{
    ptr_info.dev_ptr = reinterpret_cast<void *>(PyLong_AsUnsignedLongLong(obj));
    ptr_info.valid = !PyErr_Occurred();
    return ptr_info;
  }}
  if (obj == Py_None) {{
    // valid nullptr
    return ptr_info;
  }}
  PyObject *ptr = PyObject_GetAttrString(obj, "data_ptr");

  if(ptr){{
    PyObject *ret = PyObject_CallNoArgs(ptr);
    Py_DECREF(ptr);
    if (!ret) {{
      ptr_info.valid = false;
      return ptr_info;
    }}
    if (!PyLong_Check(ret)) {{
      Py_DECREF(ret);
      PyErr_SetString(PyExc_TypeError, "data_ptr method of Pointer object must return 64-bit int");
      ptr_info.valid = false;
      return ptr_info;
    }}
    ptr_info.dev_ptr = reinterpret_cast<void *>(PyLong_AsUnsignedLongLong(ret));
    ptr_info.valid = !PyErr_Occurred();
    Py_DECREF(ret);
    return ptr_info;
  }}
  PyErr_SetString(PyExc_TypeError, "Pointer argument must be either uint64 or have data_ptr method");
  ptr_info.valid = false;
  return ptr_info;
}}

typedef struct _CpuStorageInfo {{
  void *host_ptr;
  size_t size;
  bool valid;
}} CpuStorageInfo;

[[maybe_unused]] static inline CpuStorageInfo getCpuStorage(PyObject *obj) {{
  CpuStorageInfo info = {{NULL, 0, false}};
  PyObject *storage_fn = PyObject_GetAttrString(obj, "untyped_storage");
  if (!storage_fn)
    return info;
  PyObject *storage = PyObject_CallNoArgs(storage_fn);
  Py_DECREF(storage_fn);
  if (!storage)
    return info;
  PyObject *ptr_fn = PyObject_GetAttrString(storage, "data_ptr");
  PyObject *size_fn = PyObject_GetAttrString(storage, "nbytes");
  Py_DECREF(storage);
  if (!ptr_fn || !size_fn) {{
    Py_XDECREF(ptr_fn);
    Py_XDECREF(size_fn);
    return info;
  }}
  PyObject *ptr_obj = PyObject_CallNoArgs(ptr_fn);
  PyObject *size_obj = PyObject_CallNoArgs(size_fn);
  Py_DECREF(ptr_fn);
  Py_DECREF(size_fn);
  if (!ptr_obj || !size_obj) {{
    Py_XDECREF(ptr_obj);
    Py_XDECREF(size_obj);
    return info;
  }}
  unsigned long long base = PyLong_AsUnsignedLongLong(ptr_obj);
  unsigned long long nbytes = PyLong_AsUnsignedLongLong(size_obj);
  Py_DECREF(ptr_obj);
  Py_DECREF(size_obj);
  if (PyErr_Occurred())
    return info;
  info.host_ptr = reinterpret_cast<void *>(static_cast<uintptr_t>(base));
  info.size = static_cast<size_t>(nbytes);
  info.valid = true;
  return info;
}}

static PyObject* call_launch_hook(PyObject* hook, PyObject* launch_metadata) {{
  if (hook == Py_None)
    Py_RETURN_NONE;
  PyObject* hook_args = Py_BuildValue("(O)", launch_metadata);
  PyObject* ret = PyObject_CallObject(hook, hook_args);
  Py_DECREF(hook_args);
  return ret;
}}

static bool save_and_set_device(int device_index, int *previous_device) {{
  evError_t status = evGetDevice(previous_device);
  if (status != evSuccess) {{
    runtime_error(status, "evGetDevice");
    return false;
  }}
  status = evSetDevice(device_index);
  if (status != evSuccess) {{
    runtime_error(status, "evSetDevice");
    return false;
  }}
  return true;
}}

static PyObject* launch_common(PyObject* args, LaunchState &state, bool with_affinity) {{
  int gridX, gridY, gridZ;
  PyObject *launch_enter_hook = NULL;
  PyObject *launch_exit_hook = NULL;
  PyObject *kernel_metadata = NULL;
  PyObject *launch_metadata = NULL;
  int device_index = 0;
  int cluster_num = {config.total_clusters};
  unsigned long long affinitymap_arg = evAffinityMapDefault;
  unsigned long long stream_arg = 0;
  int do_sync = 1;
  {declarations}
  if (with_affinity) {{
    if (!PyArg_ParseTuple(args, "{format_affinity}", {args_list_affinity}))
      return NULL;
  }} else {{
    if (!PyArg_ParseTuple(args, "{format}", {args_list}))
      return NULL;
  }}
  (void)kernel_metadata;
  if (device_index != module_device) {{
    PyErr_SetString(PyExc_ValueError, "EVAS launcher device does not match its module");
    return NULL;
  }}
  if (gridX < 0 || gridY < 0 || gridZ < 0) {{
    PyErr_SetString(PyExc_ValueError, "EVAS grid dimensions must be non-negative");
    return NULL;
  }}
  if (gridX == 0 || gridY == 0 || gridZ == 0)
    Py_RETURN_NONE;
  // AutoBlockify uses i32 induction variables; leave room for the last step.
  int64_t programs = 1;
  const int dimensions[3] = {{gridX, gridY, gridZ}};
  for (int dim : dimensions) {{
    if (programs > {config.max_grid_programs} / dim) {{
      PyErr_SetString(PyExc_OverflowError, "EVAS grid exceeds the i32 scheduling range");
      return NULL;
    }}
    programs *= dim;
  }}
  const uint64_t kernel_affinitymap = static_cast<uint64_t>(affinitymap_arg);
  if (with_affinity) {{
    const uint64_t valid_die_mask = (1ULL << {config.die_count}) - 1ULL;
    const bool is_single_die_mask =
        kernel_affinitymap != 0ULL && (kernel_affinitymap & (kernel_affinitymap - 1ULL)) == 0ULL &&
        (kernel_affinitymap & ~valid_die_mask) == 0ULL;
    const bool valid_single_die = (cluster_num == {config.clusters_per_die}) && is_single_die_mask;
    const bool valid_full_device =
        (cluster_num == {config.total_clusters}) &&
        (kernel_affinitymap == evAffinityMapDefault || kernel_affinitymap == valid_die_mask);
    if (!valid_single_die && !valid_full_device) {{
      PyErr_SetString(PyExc_ValueError, "EVAS launch_affinity received an invalid cluster_num/affinitymap combination");
      return NULL;
    }}
    if (!do_sync) {{
      if (stream_arg == 0ULL) {{
        PyErr_SetString(PyExc_ValueError,
                        "EVAS asynchronous launch_affinity requires a non-zero stream (single-die affinity stream or capture stream)");
        return NULL;
      }}
      if (launch_exit_hook != Py_None) {{
        PyErr_SetString(PyExc_ValueError, "EVAS asynchronous launch_affinity cannot execute exit hooks before sync");
        return NULL;
      }}
    }}
  }}
  if (!module_loaded || !module_ready) {{
    PyErr_SetString(PyExc_RuntimeError, "Kernel module is not loaded");
    return NULL;
  }}

  PyObject *enter_ret = call_launch_hook(launch_enter_hook, launch_metadata);
  if (!enter_ret)
    return NULL;
  Py_DECREF(enter_ret);

  evError_t launch_status;
  {pointer_setup}
  launch_status = evSetDevice(device_index);
  if (launch_status != evSuccess)
    return runtime_error(launch_status, "evSetDevice");
  // data_ptr() and direct hooks may have run this same module recursively.
  if (!release_pending_work())
    return NULL;

  HOST_TO_DEVICE_PLACE_HOLDER
  if (!do_sync && !state.cpu_buffers.empty()) {{
    PyErr_SetString(PyExc_ValueError, "EVAS asynchronous launch_affinity does not support CPU-staged buffers");
    return NULL;
  }}
  int grid_args[3] = {{gridX, gridY, gridZ}};
  // The SDK copies complete 8-byte words, including narrow scalar/grid
  // arguments. Copy their object representation into owned, zero-filled
  // slots; never advertise eight readable bytes at a smaller object's address.
  uint64_t kernel_slots[{len(params) + 3}] = {{0}};
{slot_setup}
  for (int i = 0; i < 3; ++i)
    memcpy(&kernel_slots[{len(params)} + i], &grid_args[i], sizeof(grid_args[i]));
  void *kernel_args[{(len(params) + 3) * 2 + 1}] = {{ {slot_arguments} }};
  kernel_args[{(len(params) + 3) * 2}] = NULL;

  evStream_t target_stream = reinterpret_cast<evStream_t>(static_cast<uintptr_t>(stream_arg));
  if (with_affinity) {{
    retain_arguments(state, args);
#ifdef INVALID_CLUSTER_NUM
    evLaunchConfig_t launch_config;
    memset(&launch_config, 0, sizeof(launch_config));
    launch_config.cluster_num = cluster_num;
    launch_config.core_num = {config.cores_per_cluster};
    launch_config.stream = target_stream;
    launch_config.flags = evKernelFlushCache;
    launch_config.affinitymap = kernel_affinitymap;
    launch_status = evLaunchKernelExC(&launch_config, &module, kernel_name, kernel_args);
    if (launch_status != evSuccess)
      return runtime_error(launch_status, "evLaunchKernelExC");
#else
    launch_status = evConfigureCall(cluster_num, {config.cores_per_cluster}, target_stream,
                                    kernel_affinitymap, evKernelFlushCache);
    if (launch_status != evSuccess)
      return runtime_error(launch_status, "evConfigureCall");
    launch_status = evLaunchKernel(&module, kernel_name, kernel_args);
    if (launch_status != evSuccess)
      return runtime_error(launch_status, "evLaunchKernel");
#endif
  }} else {{
    launch_status = evConfigureCall(cluster_num, {config.cores_per_cluster}, 0, kernel_affinitymap, evKernelFlushCache);
    if (launch_status != evSuccess)
      return runtime_error(launch_status, "evConfigureCall");
    retain_arguments(state, args);
    launch_status = evLaunchKernel(&module, kernel_name, kernel_args);
    if (launch_status != evSuccess)
      return runtime_error(launch_status, "evLaunchKernel");
  }}

  if (!do_sync) {{
    // Caller (dual_die_parallel scope) pins arguments and module until exit barrier.
    state.work_pending = false;
    Py_CLEAR(state.pending_arguments);
    Py_RETURN_NONE;
  }}

  Py_BEGIN_ALLOW_THREADS
  launch_status = target_stream ? evStreamSynchronize(target_stream) : evDeviceSynchronize();
  Py_END_ALLOW_THREADS
  if (launch_status != evSuccess)
    return runtime_error(launch_status, target_stream ? "evStreamSynchronize" : "evDeviceSynchronize");
  state.work_pending = false;
  DEVICE_TO_HOST_PLACE_HOLDER
  if (PyErr_Occurred())
    return NULL;
  PyObject *exit_ret = call_launch_hook(launch_exit_hook, launch_metadata);
  if (!exit_ret)
    return NULL;
  Py_DECREF(exit_ret);
  Py_RETURN_NONE;
}}

static PyObject* has_pending_work(PyObject* self, PyObject* unused) {{
  if (has_pending_cleanups())
    Py_RETURN_TRUE;
  Py_RETURN_FALSE;
}}

static PyObject* launch_guarded(PyObject* args, bool with_affinity) {{
  if (has_pending_cleanups()) {{
    if (!checked(evSetDevice(module_device), "evSetDevice"))
      return NULL;
    if (!release_pending_work())
      return NULL;
  }}
  LaunchState state;
  PyObject *result = launch_common(args, state, with_affinity);
  if ((state.work_pending || !state.cpu_buffers.empty()) && !checked(evSetDevice(module_device), "evSetDevice")) {{
    stash_pending_cleanup(std::move(state));
    Py_XDECREF(result);
    return NULL;
  }}
  if (!release_state(state)) {{
    stash_pending_cleanup(std::move(state));
    Py_XDECREF(result);
    return NULL;
  }}
  return result;
}}

static PyObject* launch(PyObject* self, PyObject* args) {{
  return launch_guarded(args, false);
}}

static PyObject* launch_affinity(PyObject* self, PyObject* args) {{
  return launch_guarded(args, true);
}}

static PyObject* create_stream(PyObject* self, PyObject* args) {{
  int device_index = 0;
  unsigned long long affinitymap = 0;
  if (!PyArg_ParseTuple(args, "iK", &device_index, &affinitymap))
    return NULL;
  const uint64_t valid_die_mask = (1ULL << {config.die_count}) - 1ULL;
  if (device_index < 0 || affinitymap == 0ULL || (affinitymap & ~valid_die_mask) != 0ULL) {{
    PyErr_SetString(PyExc_ValueError, "EVAS create_stream requires a non-negative device and valid die affinity mask");
    return NULL;
  }}
  int previous_device = 0;
  if (!save_and_set_device(device_index, &previous_device))
    return NULL;
  evStream_t stream = NULL;
  evError_t status = evStreamCreate(&stream, static_cast<uint64_t>(affinitymap), evPriNormal);
  evError_t restore_status = evSetDevice(previous_device);
  if (status != evSuccess)
    return runtime_error(status, "evStreamCreate");
  if (restore_status != evSuccess) {{
    evStreamDestroy(stream);
    return runtime_error(restore_status, "restore previous device");
  }}
  return PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(stream)));
}}

static PyObject* sync_stream(PyObject* self, PyObject* args) {{
  int device_index = 0;
  unsigned long long stream_arg = 0;
  if (!PyArg_ParseTuple(args, "iK", &device_index, &stream_arg))
    return NULL;
  if (device_index < 0 || stream_arg == 0ULL) {{
    PyErr_SetString(PyExc_ValueError, "EVAS sync_stream requires a non-negative device and non-null stream handle");
    return NULL;
  }}
  int previous_device = 0;
  if (!save_and_set_device(device_index, &previous_device))
    return NULL;
  evStream_t stream = reinterpret_cast<evStream_t>(static_cast<uintptr_t>(stream_arg));
  evError_t status;
  Py_BEGIN_ALLOW_THREADS
  status = evStreamSynchronize(stream);
  Py_END_ALLOW_THREADS
  evError_t restore_status = evSetDevice(previous_device);
  if (status != evSuccess)
    return runtime_error(status, "evStreamSynchronize");
  if (restore_status != evSuccess)
    return runtime_error(restore_status, "restore previous device");
  Py_RETURN_NONE;
}}

static PyObject* sync_device(PyObject* self, PyObject* args) {{
  int device_index = 0;
  if (!PyArg_ParseTuple(args, "i", &device_index))
    return NULL;
  if (device_index < 0) {{
    PyErr_SetString(PyExc_ValueError, "EVAS sync_device requires a non-negative device");
    return NULL;
  }}
  int previous_device = 0;
  if (!save_and_set_device(device_index, &previous_device))
    return NULL;
  evError_t status;
  Py_BEGIN_ALLOW_THREADS
  status = evDeviceSynchronize();
  Py_END_ALLOW_THREADS
  evError_t restore_status = evSetDevice(previous_device);
  if (status != evSuccess)
    return runtime_error(status, "evDeviceSynchronize");
  if (restore_status != evSuccess)
    return runtime_error(restore_status, "restore previous device");
  Py_RETURN_NONE;
}}

static PyObject* destroy_stream(PyObject* self, PyObject* args) {{
  int device_index = 0;
  unsigned long long stream_arg = 0;
  if (!PyArg_ParseTuple(args, "iK", &device_index, &stream_arg))
    return NULL;
  if (device_index < 0 || stream_arg == 0ULL) {{
    PyErr_SetString(PyExc_ValueError, "EVAS destroy_stream requires a non-negative device and non-null stream handle");
    return NULL;
  }}
  int previous_device = 0;
  if (!save_and_set_device(device_index, &previous_device))
    return NULL;
  evStream_t stream = reinterpret_cast<evStream_t>(static_cast<uintptr_t>(stream_arg));
  // Never destroy a stream that may still have in-flight device work.
  evError_t status;
  Py_BEGIN_ALLOW_THREADS
  status = evStreamSynchronize(stream);
  Py_END_ALLOW_THREADS
  if (status != evSuccess) {{
    evSetDevice(previous_device);
    return runtime_error(status, "evStreamSynchronize before evStreamDestroy");
  }}
  status = evStreamDestroy(stream);
  evError_t restore_status = evSetDevice(previous_device);
  if (status != evSuccess)
    return runtime_error(status, "evStreamDestroy");
  if (restore_status != evSuccess)
    return runtime_error(restore_status, "restore previous device");
  Py_RETURN_NONE;
}}

static PyMethodDef ModuleMethods[] = {{
  {{"load", load, METH_O, "Load the device module"}},
  {{"unload", unload, METH_NOARGS, "Unload the device module"}},
  {{"launch", launch, METH_VARARGS, "Entry point for all kernels with this signature"}},
  {{"launch_affinity", launch_affinity, METH_VARARGS, "Launch with explicit cluster count, die affinity, and optional stream"}},
  {{"create_stream", create_stream, METH_VARARGS, "Create an affinity-bound SDK stream"}},
  {{"sync_stream", sync_stream, METH_VARARGS, "Synchronize an SDK stream"}},
  {{"sync_device", sync_device, METH_VARARGS, "Synchronize the target EVAS device"}},
  {{"destroy_stream", destroy_stream, METH_VARARGS, "Synchronize and destroy an SDK stream"}},
  {{"has_pending_work", has_pending_work, METH_NOARGS, "Report whether failed cleanups remain queued"}},
  {{NULL, NULL, 0, NULL}} // sentinel
}};

static struct PyModuleDef ModuleDef = {{
  PyModuleDef_HEAD_INIT,
  \"MODULE_NAME_PLACEHOLDER\",
  NULL, //documentation
  -1, //size
  ModuleMethods
}};

PyMODINIT_FUNC PyInit_MODULE_NAME_PLACEHOLDER(void) {{
  PyObject *m = PyModule_Create(&ModuleDef);
  if(m == NULL) {{
    return NULL;
  }}
  return m;
}}
"""


class EvasLauncher(object):
    """Driver-facing adapter for ASTSource/IRSource executable specializations.

    Construct the filtered signature and optional local-window ABI once. The
    resulting callable performs data preparation and lazy host compilation at
    launch time; it does not run the TTIR-to-device-ELF compiler pipeline.
    """

    def __init__(self, src, metadata):
        if getattr(metadata, "to_ttsharedir", False):
            raise ValueError("Frontend-only IR is not an executable EVAS kernel")
        kernel_name_placeholder = "KERNEL_NAME_PLACEHOLDER"
        constants = src.constants if hasattr(src, "constants") else dict()
        arg_names = src.fn.arg_names if hasattr(src, "fn") else None
        constants = {_argument_index(key, arg_names): value for key, value in constants.items()}
        signature = _runtime_signature(src.signature, constants, arg_names)
        local_access = getattr(metadata, "local_access", None)
        use_local_abi = bool(local_access and local_access.get("abi"))
        # Hidden argument indices can overlap removed trailing constexprs.
        # The extended signature already excludes those original constants.
        launcher_src = _generate_launcher({} if use_local_abi else constants,
                                          local_signature(signature) if use_local_abi else signature,
                                          kernel_name_placeholder)
        # Later KERNEL_NAME_PLACEHOLDER will be used to assign the kernel name
        # in the following launch function.
        self.launch = compile_module(signature, constants, launcher_src, arg_names, kernel_name_placeholder,
                                     use_local_abi)

    def __call__(self, *args, **kwargs):
        return self.launch(*args, **kwargs)


def compile_mod_command(src_path: str, dst_path: str):
    return evcc_command(src_path, dst_path)


def compile_module_from_src(cc: bytes):
    return compile_cpp(cc)
