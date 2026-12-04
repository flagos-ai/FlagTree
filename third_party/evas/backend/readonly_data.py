# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Explicit, scoped preparation of immutable LPU data for die-local readers.

Records and replicas belong to verified contiguous logical roots. Registering a
view protects its full root; acquire returns the corresponding view on each die
without copying again. Registration allocates nothing. Explicit prepare moves
the first copy before computation; otherwise acquire prepares missing replicas.

Preparation is synchronous. The current EVAS launcher synchronizes before
returning, so wrapper-local references also cover the lifetime of each launch.
This is not a cache for mutable tensors, training weights, or KV-cache updates.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import RLock

_active_cache = ContextVar("evas_readonly_data", default=None)
# Failed completion must not release buffers that may still be used by DMA.
_quarantined = []


def _dies(dies):
    dies = tuple(dies)
    if (not dies or len(set(dies)) != len(dies) or any(d not in (0, 1) for d in dies)):
        raise ValueError("dies must be a nonempty subset of (0, 1), without duplicates")
    return dies


def _storage_key(tensor):
    storage = tensor.untyped_storage()
    return tensor.device, tensor.dtype, storage.data_ptr(), storage.nbytes(), tensor.is_conj(), tensor.is_neg()


def _logical_contiguous(tensor):
    # torch-lpu can mark a logically dense sharded/reshaped tensor
    # non-contiguous because physical shards include padding.
    expected = 1
    for size, stride in zip(reversed(tensor.shape), reversed(tensor.stride())):
        if size > 1 and stride != expected:
            return False
        expected *= size
    return True


def _is_contiguous_logical(tensor):
    return tensor.is_contiguous() or _logical_contiguous(tensor)


def _tensor_root(tensor):
    """Follow only contiguous bases with the same storage and a containing span."""
    if tensor.device.type != "lpu":
        return tensor
    root, seen = tensor, set()
    while getattr(root, "_base", None) is not None:
        if id(root) in seen:
            raise ValueError("EVAS invalid tensor base chain")
        seen.add(id(root))
        base = root._base
        offset = root.storage_offset() - base.storage_offset()
        if (_storage_key(root) != _storage_key(base) or not _is_contiguous_logical(base)
                or (base.split_dim() == -1 and not _local(root, base.die_affinity()))
                or not 0 <= offset <= offset + root.numel() <= base.numel()):
            break
        root = base
    return root


def _replica_view(replica, source, tensor):
    if tensor is source:
        return replica
    offset = tensor.storage_offset() - source.storage_offset()
    return replica.as_strided(tensor.shape, tensor.stride(), replica.storage_offset() + offset)


def _state(tensor):
    try:
        version = tensor._version
    except RuntimeError:
        # Inference tensors have no version counter. The explicit immutable
        # contract is required for these as well as for writes through raw pointers.
        version = None
    return (
        _storage_key(tensor),
        tensor.data_ptr(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.storage_offset(),
        tensor.dtype,
        tensor.device,
        tensor.split_dim(),
        tensor.die_affinity(),
        version,
    )


def _local(tensor, die):
    return tensor.split_dim() == -1 and tensor.die_affinity() == die


def _raw_complex_view(torch, tensor):
    if tensor.is_conj():
        tensor = tensor.conj()
    if tensor.is_neg():
        tensor = torch._neg_view(tensor)
    return tensor


def _copy_replica(torch, destination, source):
    """Copy a complete logical tensor into a die-local replica safely.

    Native complex copy_ on torch-lpu corrupts large gathered buffers; transfer
    complex32/complex64 payloads word-wise as int16/int32 instead, mirroring
    buffer_bridge.py while keeping this module importable standalone. Singleton
    split axes (which unzip_double_die_tensor rejects) and dual-split pairs
    fall back to native copy_.
    """
    complex32 = getattr(torch, "complex32", None)
    complex64 = getattr(torch, "complex64", None)
    complex_dtypes = tuple(dt for dt in (complex32, complex64) if dt is not None)
    if (source.dtype in complex_dtypes and source.dtype == destination.dtype and source.shape == destination.shape
            and source.numel() and _logical_contiguous(source) and _logical_contiguous(destination)):
        dst_raw, src_raw = _raw_complex_view(torch, destination), _raw_complex_view(torch, source)
        ss, ds = int(src_raw.split_dim()), int(dst_raw.split_dim())
        if not ((ss >= 0 and src_raw.shape[ss] == 1) or (ds >= 0 and dst_raw.shape[ds] == 1) or (ss >= 0 and ds >= 0)):
            word = torch.int16 if source.dtype == complex32 else torch.int32
            if ss >= 0:
                start = 0
                for piece in torch.ops.lpu.unzip_double_die_tensor(src_raw):
                    target = dst_raw.narrow(ss, start, piece.shape[ss])
                    target.view(word).copy_(piece.view(word), non_blocking=False)
                    start += piece.shape[ss]
                return
            if ds >= 0:
                start = 0
                for piece in torch.ops.lpu.unzip_double_die_tensor(dst_raw):
                    value = src_raw.narrow(ds, start, piece.shape[ds])
                    piece.view(word).copy_(value.view(word), non_blocking=False)
                    start += piece.shape[ds]
                return
            dst_raw.reshape(-1).view(word).copy_(src_raw.reshape(-1).view(word), non_blocking=False)
            return
    destination.copy_(source)


def _allocate_replica(tensor, die):
    import torch

    replica = torch.ops.lpu.empty_with_format(list(tensor.shape), dtype=tensor.dtype, device=tensor.device,
                                              split_dim=None, die_affinity=die)
    if (not _local(replica, die) or not replica.is_contiguous() or replica.shape != tensor.shape
            or replica.dtype != tensor.dtype or replica.device != tensor.device):
        raise RuntimeError("SDK did not allocate a complete die-local replica")
    return replica


@dataclass
class _Entry:
    """One immutable root snapshot and its ready replicas, shared by its views."""

    source: object
    state: tuple
    replicas: dict
    owned_bytes: int

    def check(self, tensor):
        if self.source is not tensor or self.state != _state(tensor):
            raise RuntimeError("Prepared EVAS read-only data changed; invalidate it and prepare again")


class ReadonlyDataCache:
    """Own ready replicas until invalidation or close; opt in via ``activate``.

    ``immutable=True`` promises that neither the tensor nor any alias is written
    while registered. Version counters are an additional check, not a coherence
    protocol. Contiguous views with a verified common base share one record for
    the full logical root, including its budget and immutability contract. Their
    replicas retain view shapes, strides and offsets. Unrelated base links and
    independently created storage aliases are not merged. Finalize the root's
    dtype/device/layout before registration.

    ``max_bytes`` bounds new replica payloads, excluding retained source storage
    and SDK allocator/copy workspace. There is no implicit eviction or prefetch.
    """

    def __init__(self, *, max_bytes):
        if not isinstance(max_bytes, int) or max_bytes < 0:
            raise ValueError("max_bytes must be a non-negative integer")
        self.max_bytes = max_bytes
        self._entries = {}
        self._lock = RLock()
        self._closed = False
        self._stats = dict(resident_bytes=0, copies=0, copied_bytes=0, hits=0, misses=0)

    @staticmethod
    def _validate(tensor, immutable):
        if immutable is not True:
            raise ValueError("Persistent replicas require the explicit immutable=True contract")
        if tensor.device.type != "lpu" or not _is_contiguous_logical(tensor):
            raise ValueError("Prepare the final contiguous LPU tensor used by the operator")

    def register(self, tensor, *, immutable=False):
        """Register the full logical root without allocating or copying.

        ``immutable=True`` covers every alias of that root, including elements
        outside the supplied view. Re-registering a matching root or related
        view keeps existing replicas; changing data requires invalidate first.
        """
        self._validate(tensor, immutable)
        tensor = _tensor_root(tensor)
        with self._lock:
            self._check_open()
            self._entries[id(tensor)] = self._entry(tensor)
        return self

    @property
    def registered_tensors(self):
        """Return unique logical roots for launch-time write protection."""
        with self._lock:
            self._check_open()
            return tuple(entry.source for entry in self._entries.values())

    def acquire(self, tensor, *, dies=(0, 1)):
        """Return ready views in ``dies`` order, or None for an unknown root.

        A registered root also permits its contiguous views. Missing replicas
        are prepared synchronously; warm requests create only view metadata.
        This does not register unrelated dynamic inputs or require activate().
        """
        dies = _dies(dies)
        root = _tensor_root(tensor)
        with self._lock:
            self._check_open()
            if id(root) not in self._entries:
                self._stats["misses"] += 1
                return None
            self.prepare(tensor, immutable=True, dies=dies)
            self._stats["hits"] += 1
            entry = self._entries[id(root)]
            return tuple(_replica_view(entry.replicas[die], root, tensor) for die in dies)

    def _check_open(self):
        if self._closed:
            raise RuntimeError("EVAS read-only data cache is closed")

    def _entry(self, tensor):
        """Return a validated entry without publishing a new registration."""
        entry = self._entries.get(id(tensor))
        if entry is None:
            return _Entry(tensor, _state(tensor), {}, 0)
        entry.check(tensor)
        return entry

    @property
    def stats(self):
        """Snapshot root count, resident payload, published copies and lookups.

        Copy/hit/miss counters are cumulative. A hit can include first-time
        preparation; resident_bytes excludes borrowed data and SDK workspace.
        """
        with self._lock:
            return dict(self._stats, tensors=len(self._entries))

    def prepare(self, tensor, *, immutable=False, dies=(0, 1)):
        """Materialize and wait now; a repeated matching request performs no copy.

        A full contiguous single-die tensor is borrowed for its owner. Other
        requested dies receive an explicit allocation and logical ``copy_``.
        The SDK must support that copy for the source's physical layout.
        Preparing a view prepares its full verified root, registering it only
        after success if needed. No active cache scope or compiled kernel is
        required; callers choose consuming dies explicitly. Budget refusal
        precedes allocation, and incomplete copies are never published.
        """
        self._validate(tensor, immutable)
        tensor = _tensor_root(tensor)
        dies = _dies(dies)
        with self._lock:
            self._check_open()
            if any(owner is self for owner, _, _ in _quarantined):
                raise RuntimeError("Recover pending EVAS copies before preparing more data")
            entry = self._entry(tensor)
            missing = tuple(die for die in dies if die not in entry.replicas)
            if not missing:
                return self
            replicas = {die: tensor for die in missing if _local(tensor, die)}
            to_copy = tuple(die for die in missing if die not in replicas)
            copies = len(to_copy)
            owned_bytes = copies * tensor.numel() * tensor.element_size()
            if self._stats["resident_bytes"] + owned_bytes > self.max_bytes:
                raise MemoryError("EVAS read-only replica budget exceeded")
            self._materialize(tensor, to_copy, replicas)
            entry.check(tensor)
            entry.replicas.update(replicas)
            entry.owned_bytes += owned_bytes
            self._entries[id(tensor)] = entry
            self._stats["resident_bytes"] += owned_bytes
            self._stats["copies"] += copies
            self._stats["copied_bytes"] += owned_bytes
            return self

    def _materialize(self, tensor, dies, replicas):
        """Wait for the source, then retain copies until their completion is known."""
        import torch

        with torch.lpu.device(tensor.device), torch.no_grad():
            # torch-lpu streams are not passed to the native EVAS launcher.
            # Borrowed sources also need this producer-completion boundary.
            torch.lpu.synchronize(tensor.device)
            if not dies:
                return
            is_split_source = callable(getattr(tensor, "split_dim", None)) and int(tensor.split_dim()) >= 0
            try:
                for index, die in enumerate(dies):
                    # torch-lpu reuses an internal gather scratch buffer across
                    # back-to-back split_dim >= 0 -> single-die copies; drain the
                    # preceding split copy before starting the next die replica.
                    if is_split_source and index > 0:
                        torch.lpu.synchronize(tensor.device)
                    replicas[die] = _allocate_replica(tensor, die)
                    _copy_replica(torch, replicas[die], tensor)
            finally:
                try:
                    torch.lpu.synchronize(tensor.device)
                except BaseException:
                    _quarantined.append((self, tensor, replicas))
                    raise

    def invalidate(self, tensor):
        """Unregister the whole root and its views before modifying any alias.

        Drop this cache's replica references and resident budget together.
        Existing caller references can keep allocations alive. After updating
        data, register/prepare it again before reuse; counters are cumulative.
        """
        tensor = _tensor_root(tensor)
        with self._lock:
            self._check_open()
            entry = self._entries.pop(id(tensor), None)
            if entry is not None:
                self._stats["resident_bytes"] -= entry.owned_bytes

    @contextmanager
    def activate(self):
        """Expose this cache to launchers/wrappers; nested scopes restore parents.

        Activation alone performs no preparation. Compiler-driven reuse also
        requires verified automatic/local access metadata for the actual grid.
        """
        with self._lock:
            self._check_open()
        token = _active_cache.set(self)
        try:
            yield self
        finally:
            _active_cache.reset(token)

    def close(self):
        """Close permanently and release records; pending DMA remains retained.

        Current wrappers hold references through each synchronous launch.
        Failed copy completion requires recover_pending_copies even after close.
        """
        with self._lock:
            self._entries.clear()
            self._stats["resident_bytes"] = 0
            self._closed = True


def prepared_replicas(tensor, *, dies=(0, 1)):
    """Acquire registered read-only data, or None for the ordinary wrapper path.

    First use after register() can prepare data; warm hits do no data movement.
    Explicit prepare() moves that first cost earlier. Stale data is rejected.
    """
    cache = _active_cache.get()
    if tensor is None or cache is None:
        return None
    return cache.acquire(tensor, dies=dies)


def active_cache():
    return _active_cache.get()


def recover_pending_copies():
    """Wait and release failed preparation buffers only after proven completion.

    Call after restoring the runtime; another wait failure retains allocations.
    This does not publish replicas or retry preparation or kernel execution.
    """
    import torch

    for item in list(_quarantined):
        _, tensor, _ = item
        torch.lpu.synchronize(tensor.device)
        # Use identity: comparing Tensor-containing tuples may invoke tensor ==.
        _quarantined[:] = [pending for pending in _quarantined if pending is not item]


__all__ = ["ReadonlyDataCache", "prepared_replicas", "recover_pending_copies"]
