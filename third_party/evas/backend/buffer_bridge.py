# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Synchronous full-buffer bridge between logical tensors and EVAS launchers.

Device allocation/copy stays in torch-lpu. This module owns descriptors,
alias-preserving argument bindings and temporary lifetimes. It never changes
the kernel's shape/stride arguments or guesses outputs from their names.
Verified unused arguments are skipped. Other views of one allocation share a
complete die-0 temporary when staging is needed. Writable temporaries retain
the original data for partial stores and are copied back after a successful
kernel. Failed completion keeps storage alive until explicit recovery.
"""

from dataclasses import dataclass
import math
import operator
import sys
import threading


@dataclass(frozen=True)
class BufferDescriptor:
    """Logical view and physical allocation metadata, unrelated to TTIR descriptors."""

    tensor: object
    root: object
    device: object
    dtype: object
    shape: tuple
    strides: tuple
    itemsize: int
    offset_bytes: int
    root_bytes: int
    storage_key: tuple
    physical_ranges: tuple
    split_dim: int
    affinity: int
    pieces: tuple = ()
    detached_view: bool = False

    @property
    def materialize(self):
        # Complete single-die allocations on either die 0 or die 1 reside in
        # disjoint, globally addressable HBM ranges; only sharded (split_dim >= 0)
        # tensors need full-buffer staging in shared mode.
        return self.split_dim != -1


@dataclass(frozen=True)
class BoundPointer:
    """Tensor-like launcher argument at a staged base plus the original byte offset."""

    descriptor: BufferDescriptor
    address: int

    @property
    def device(self):
        return self.descriptor.device

    @property
    def dtype(self):
        return self.descriptor.dtype

    def data_ptr(self):
        return self.address

    def numel(self):
        return math.prod(self.descriptor.shape)

    def element_size(self):
        return self.descriptor.itemsize


def _is_stream_capturing(torch_mod):
    """Return True when ``torch_mod.lpu`` is currently capturing an LPU graph."""
    lpu = getattr(torch_mod, "lpu", None)
    fn = getattr(lpu, "is_current_stream_capturing", None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def _placement(tensor):
    if not callable(getattr(tensor, "split_dim", None)) or not callable(getattr(tensor, "die_affinity", None)):
        raise ValueError("EVAS buffer has no verifiable allocation placement")
    return int(tensor.split_dim()), int(tensor.die_affinity())


def _check_bounds(shape, strides, itemsize, offset, extent):
    if len(shape) != len(strides) or any(n < 0 for n in shape):
        raise ValueError("EVAS invalid buffer shape/strides")
    if not all(shape):
        if not 0 <= offset <= extent:
            raise ValueError("EVAS empty view lies outside its base buffer")
        return
    low = offset + sum(min(0, (n - 1) * s) for n, s in zip(shape, strides)) * itemsize
    high = offset + sum(max(0, (n - 1) * s) for n, s in zip(shape, strides)) * itemsize + itemsize
    if low < 0 or high > extent:
        raise ValueError("EVAS view exceeds its described base buffer")


def _logical_contiguous(tensor):
    # torch-lpu can mark a logically dense reshape non-contiguous because its
    # physical shards include padding. Offsets use the public logical strides.
    expected = 1
    for size, stride in zip(reversed(tensor.shape), reversed(tensor.stride())):
        if size > 1 and stride != expected:
            return False
        expected *= size
    return True


def _singleton_allocation_view(torch, root, split, affinity):
    # Dispatcher returns can lose Python _base while torch-lpu retains the
    # allocation's singleton split axis. Native storage reserves two padded
    # extents; that does not establish two valid logical copies. Restore only
    # an equivalent dense view, never move the data or
    # change the allocation's ownership.
    if (not root.numel() or root.storage_offset() != 0 or not _logical_contiguous(root)
            or root.untyped_storage().nbytes() != 2 * root.numel() * root.element_size()):
        return root, split, affinity
    if 0 <= split <= root.ndim and (split == root.ndim or root.shape[split] != 1):
        shape = list(root.shape)
        shape.insert(split, 1)
        expected_split = split
    elif split == -1 and root.ndim == 0:
        # Squeezing the only axis reports Single placement. A view of the
        # original length-one allocation distinguishes it from an ordinary
        # scalar alias of a larger complete Single buffer.
        shape, expected_split = [1], 0
    else:
        return root, split, affinity
    recovered = root.view(shape)
    placement = _placement(recovered)
    if split == -1 and placement == (-1, affinity):
        return root, split, affinity
    if (placement != (expected_split, affinity) or recovered.data_ptr() != root.data_ptr()
            or recovered.storage_offset() != root.storage_offset()
            or recovered.untyped_storage().data_ptr() != root.untyped_storage().data_ptr()
            or recovered.untyped_storage().nbytes() != root.untyped_storage().nbytes()):
        raise ValueError("EVAS singleton view recovery changed allocation identity")
    # A half-view of an ordinary sharded allocation can have the same byte
    # ratio. Require the SDK's physical singleton check before recovering it.
    try:
        torch.ops.lpu.unzip_double_die_tensor(recovered)
    except RuntimeError as error:
        if "split_dim's size of source tensor to be unziped must >= 2" not in str(error):
            raise
    else:
        return root, split, affinity
    return recovered, expected_split, affinity


def _tensor_base(torch, tensor):
    root, seen = tensor, set()
    while getattr(root, "_base", None) is not None:
        if id(root) in seen or not isinstance(root._base, torch.Tensor):
            raise ValueError("EVAS invalid tensor base chain")
        seen.add(id(root))
        # set_(Tensor) can leave an unrelated allocation in Autograd's _base.
        if not torch._C._overlaps(root, root._base):
            break
        root = root._base
    if root.device != tensor.device or root.layout != torch.strided:
        raise ValueError("EVAS requires a strided base on the same device")
    return root


def _pinned_dense_root(torch, root, split, affinity):
    """Recover the dense allocation behind a stride-0 broadcast view.

    ``Tensor.expand`` and equivalent zero-stride ``as_strided`` views report
    size>1 dimensions with stride 0. When a dispatcher return loses ``_base``,
    ``_tensor_base`` can no longer reach the owning allocation and a
    materializing descriptor has no dense footprint to copy. Slicing every
    size>1 stride-0 dimension to length one keeps the view's ndim and the
    kernel-visible shape/strides while restoring a dense, zero-offset base
    over the same storage and placement. Return ``root`` unchanged when the
    view is not provably recoverable so callers keep their existing error.
    """
    if root.storage_offset() != 0 or not root.numel():
        return root
    broadcast = tuple(size > 1 and stride == 0 for size, stride in zip(root.shape, root.stride()))
    if not any(broadcast):
        return root
    # describe() is metadata-only.
    context = (torch.inference_mode()
               if callable(getattr(root, "is_inference", None)) and root.is_inference() else torch.no_grad())
    try:
        with context:
            index = tuple(slice(0, 1) if pin else slice(None) for pin in broadcast)
            pinned = root[index]
            placement = _placement(pinned)
    except (RuntimeError, ValueError):
        # Some inference tensors refuse view creation outside inference mode.
        return root
    if (placement != (split, affinity) or pinned.dtype != root.dtype or pinned.storage_offset() != 0
            or pinned.data_ptr() != root.data_ptr()
            or pinned.untyped_storage().data_ptr() != root.untyped_storage().data_ptr()
            or pinned.untyped_storage().nbytes() != root.untyped_storage().nbytes()
            or not torch.ops.aten.is_non_overlapping_and_dense(pinned)):
        return root
    # Size-1 strides are addressing-irrelevant. Canonicalize only those to the
    # dense progression (zero-copy) so this descriptor's allocation layout
    # matches an ordinary base descriptor of the same allocation; never touch
    # the stride of a size>1 dimension.
    shape = tuple(pinned.shape)
    strides = list(pinned.stride())
    step = 1
    for dim in range(len(shape) - 1, -1, -1):
        if shape[dim] == 1:
            strides[dim] = step
        step *= shape[dim]
    try:
        with context:
            normalized = pinned.as_strided(shape, tuple(strides), 0)
            if (normalized.device != root.device or _placement(normalized) != (split, affinity)
                    or normalized.dtype != root.dtype or normalized.shape != shape or normalized.storage_offset() != 0
                    or normalized.data_ptr() != root.data_ptr()
                    or normalized.untyped_storage().data_ptr() != root.untyped_storage().data_ptr()
                    or normalized.untyped_storage().nbytes() != root.untyped_storage().nbytes()
                    or not torch.ops.aten.is_non_overlapping_and_dense(normalized)):
                return pinned
        return normalized
    except (RuntimeError, ValueError):
        return pinned


def _dtype_view_allocation(torch, root, pieces, split, affinity):
    # torch-lpu dtype views update the shard dtype but can retain shape/stride
    # units from the original allocation. Recover those units only when both
    # public shards and all padded storage extents agree on their byte width.
    if (not _logical_contiguous(root) or root.storage_offset() != 0 or root.is_conj() or root.is_neg()
            or pieces[0].ndim != pieces[1].ndim or not 0 <= split < pieces[0].ndim):
        return root, pieces
    if not all(piece.dtype == root.dtype and piece.device == root.device and _placement(piece) ==
               (-1, die) and piece.is_contiguous() and piece.storage_offset() == 0 for die, piece in enumerate(pieces)):
        return root, pieces
    shape = list(pieces[0].shape)
    shape[split] += pieces[1].shape[split]
    if (not all(shape)
            or any(a != b for dim, (a, b) in enumerate(zip(pieces[0].shape, pieces[1].shape)) if dim != split)
            or pieces[0].shape[split] != (shape[split] + 1) // 2):
        return root, pieces
    word_bytes, remainder = divmod(root.numel() * root.element_size(), math.prod(shape))
    if remainder or word_bytes not in (1, 2, 4) or word_bytes == root.element_size():
        return root, pieces
    words = {1: torch.int8, 2: torch.int16, 4: torch.int32}
    padded = math.prod(shape[:split] + shape[split + 1:]) * ((shape[split] + 1) // 2) * word_bytes
    storage = root.untyped_storage()
    exact_sizes = [piece.numel() * word_bytes for piece in pieces]
    exact = (storage.nbytes() == sum(exact_sizes)
             and all(piece.untyped_storage().nbytes() == size for piece, size in zip(pieces, exact_sizes)))
    padded_extent = (storage.nbytes() == 2 * padded
                     and all(piece.untyped_storage().nbytes() == padded for piece in pieces))
    if (not (exact or padded_extent) or storage.data_ptr() != root.data_ptr()
            or root.data_ptr() != pieces[0].data_ptr()
            or any(piece.data_ptr() != piece.untyped_storage().data_ptr() for piece in pieces)):
        return root, pieces
    # An integer view preserves all payload bits, including odd split axes.
    # It also restores the allocation geometry instead of guessing an even
    # split of the caller's differently sized elements.
    candidate = root.view(-1).view(words[word_bytes]).view(shape)
    if (candidate.data_ptr() != root.data_ptr() or candidate.storage_offset() != 0
            or candidate.untyped_storage().data_ptr() != storage.data_ptr()
            or candidate.untyped_storage().nbytes() != storage.nbytes() or _placement(candidate) != (split, affinity)):
        raise ValueError("EVAS dtype view recovery changed allocation identity")
    normalized = list(torch.ops.lpu.unzip_double_die_tensor(candidate))
    if len(normalized) != 2 or any(
            new.data_ptr() != old.data_ptr() or new.storage_offset() != 0 or new.untyped_storage().data_ptr() !=
            old.untyped_storage().data_ptr() or new.untyped_storage().nbytes() != old.untyped_storage().nbytes()
            for old, new in zip(pieces, normalized)):
        raise ValueError("EVAS dtype view recovery changed physical storage")
    return candidate, normalized


def _physical_split_axis(root, pieces, physical_shape, split):

    def matches(axis):
        middle = (physical_shape[axis] + 1) // 2
        for die, piece in enumerate(pieces):
            expected = list(physical_shape)
            expected[axis] = middle if die == 0 else physical_shape[axis] - middle
            if tuple(piece.shape) != tuple(expected):
                return False
        return True

    if matches(split):
        return split
    # An owning empty_strided allocation can report its logical split axis,
    # while unzip publishes shards in descending-stride physical order.
    # Accept the mapped axis only when both complete shard shapes prove it.
    if not _logical_contiguous(root):
        order = sorted(range(root.ndim), key=lambda dim: root.stride(dim), reverse=True)
        mapped = order.index(split)
        if matches(mapped):
            return mapped
    raise ValueError("EVAS physical shards disagree with logical base geometry")


def _pinned_physical_split(root, pieces, split):
    # torch-lpu reports split_dim and unzip shard shapes in allocation order.
    # Pinned size-1 dims lost their allocation rank, so rebuild the allocation
    # shape from the shards and require its size>1 sequence to follow the
    # pinned root's remaining strides.
    if len(pieces) != 2 or not 0 <= split < root.ndim or 1 not in root.shape:
        return None
    left, right = pieces[0].shape, pieces[1].shape
    if len(left) != root.ndim or len(right) != root.ndim:
        return None
    if any(a != b for dim, (a, b) in enumerate(zip(left, right)) if dim != split):
        return None
    total = left[split] + right[split]
    if total < 2 or left[split] != (total + 1) // 2:
        return None
    shape = list(left)
    shape[split] = total
    if math.prod(shape) != root.numel():
        return None
    axes = [dim for dim in range(root.ndim) if root.shape[dim] > 1]
    if len({root.stride(dim) for dim in axes}) != len(axes):
        return None
    order = sorted(axes, key=lambda dim: root.stride(dim), reverse=True)
    if [root.shape[dim] for dim in order] != [size for size in shape if size > 1]:
        return None
    return tuple(shape), split


def _allocation_shards(torch, root, split, affinity, pinned=False):
    # Placement uses the physical dimension order, including owning transposes.
    physical_shape = tuple(root.shape) if _logical_contiguous(root) else tuple(
        root.shape[i] for i in sorted(range(root.ndim), key=lambda i: root.stride(i), reverse=True))
    if split < 0 or not root.numel():
        return root, [root], physical_shape, split
    try:
        pieces = list(torch.ops.lpu.unzip_double_die_tensor(root))
    except RuntimeError as error:
        # A dtype view can have logical size one while the physical allocation
        # is split. Attempt unzip first; only actual singleton storage uses the
        # native copy path.
        if (physical_shape[split] != 1
                or "split_dim's size of source tensor to be unziped must >= 2" not in str(error)):
            raise
        # A pinned broadcast root can alias only a prefix of a larger
        # allocation. A genuine singleton owns its whole extent: one exact
        # logical extent, or two padded extents.
        logical_bytes = root.numel() * root.element_size()
        if root.untyped_storage().nbytes() not in (logical_bytes, 2 * logical_bytes):
            raise ValueError("EVAS physical allocation extent disagrees with base geometry")
        return root, [root], physical_shape, split
    if len(pieces) != 2:
        raise ValueError("EVAS expected two physical shards")
    recovered, pieces = _dtype_view_allocation(torch, root, pieces, split, affinity)
    if recovered is not root:
        root = recovered
        physical_shape = tuple(root.shape)
        pinned = False
    if not pinned:
        # A complete reshape can lose _base while retaining the original split
        # geometry. Recover it only when the public shard descriptors establish it.
        if (_logical_contiguous(root) and pieces[0].ndim == pieces[1].ndim and 0 <= split < pieces[0].ndim
                and all(piece.dtype == root.dtype and piece.device == root.device and _placement(piece) ==
                        (-1, die) and piece.is_contiguous() for die, piece in enumerate(pieces))):
            allocation_shape = list(pieces[0].shape)
            allocation_shape[split] += pieces[1].shape[split]
            if (all(a == b for dim, (a, b) in enumerate(zip(pieces[0].shape, pieces[1].shape)) if dim != split)
                    and pieces[0].shape[split] == (allocation_shape[split] + 1) // 2
                    and math.prod(allocation_shape) == root.numel() and tuple(allocation_shape) != physical_shape):
                candidate = root.view(allocation_shape)
                if (candidate.data_ptr() != root.data_ptr() or candidate.storage_offset() != 0
                        or _placement(candidate) != (split, affinity)):
                    raise ValueError("EVAS reshaped base does not preserve its allocation")
                root = candidate
                physical_shape = tuple(allocation_shape)
        physical_split = _physical_split_axis(root, pieces, physical_shape, split)
    else:
        derived = _pinned_physical_split(root, pieces, split)
        if derived is None:
            raise ValueError("EVAS physical shards disagree with logical base geometry")
        physical_shape, physical_split = derived
    split_at = (physical_shape[physical_split] + 1) // 2
    for die, piece in enumerate(pieces):
        expected = list(physical_shape)
        expected[physical_split] = split_at if die == 0 else physical_shape[physical_split] - split_at
        if (tuple(piece.shape) != tuple(expected) or piece.dtype != root.dtype or piece.device != root.device
                or _placement(piece) != (-1, die) or not piece.is_contiguous()):
            raise ValueError("EVAS physical shards disagree with logical base geometry")
    padded_shape = list(physical_shape)
    padded_shape[physical_split] = split_at
    padded_bytes = math.prod(padded_shape) * root.element_size()
    exact_sizes = [piece.numel() * piece.element_size() for piece in pieces]
    exact = (root.untyped_storage().nbytes() == sum(exact_sizes)
             and all(piece.untyped_storage().nbytes() == size for piece, size in zip(pieces, exact_sizes)))
    padded = (root.untyped_storage().nbytes() == 2 * padded_bytes
              and all(piece.untyped_storage().nbytes() == padded_bytes for piece in pieces))
    if not (exact or padded):
        raise ValueError("EVAS physical allocation extent disagrees with base geometry")
    return root, pieces, physical_shape, physical_split


def _storage_regions(root, pieces, materialize, split, physical_shape, physical_split):
    if split >= 0 and not 0 <= physical_split < len(physical_shape):
        raise ValueError("EVAS invalid physical split axis")
    identities, ranges = [], []
    for piece in pieces:
        storage = piece.untyped_storage()
        start, size = int(storage.data_ptr()), int(storage.nbytes())
        # Native zero-stride views can have more logical elements than storage;
        # their reachable bytes were checked separately. Staged bases are dense.
        if piece.numel() and (not start or (materialize and size < piece.numel() * piece.element_size())):
            raise ValueError("EVAS invalid allocation extent")
        identities.append((start, size) if size else ("empty", id(root)))
        if size:
            # Singleton split storage reports both padded extents at die 0's
            # address. Only one extent participates in physical overlap checks.
            extent = size // 2 if split >= 0 and physical_shape[physical_split] == 1 else size
            ranges.append((start, start + extent))
    return tuple(identities), tuple(ranges)


def _strict_int(value):
    if isinstance(value, bool):
        raise TypeError("bool is not an integer")
    return operator.index(value)


def _unwrap_strided_buffer(torch, argument):
    """Validate a package-agnostic strided-buffer wrapper protocol and return its base Tensor.

    A compliant wrapper exposes a backing ``torch.Tensor`` via ``_base`` along
    with ``dtype``, ``device``, ``shape``, ``offset``, ``stride()``,
    ``element_size()``, ``data_ptr()``, and ``untyped_storage()`` whose pointer,
    element width, device and backing storage agree with ``_base``.
    """
    base = getattr(argument, "_base", None)
    if not isinstance(base, torch.Tensor):
        return None
    dtype = getattr(argument, "dtype", None)
    if not isinstance(dtype, torch.dtype):
        return None
    shape = getattr(argument, "shape", None)
    stride_fn = getattr(argument, "stride", None)
    elem_size_fn = getattr(argument, "element_size", None)
    data_ptr_fn = getattr(argument, "data_ptr", None)
    storage_fn = getattr(argument, "untyped_storage", None)
    if (not isinstance(shape, (tuple, list)) or not callable(stride_fn) or not callable(elem_size_fn)
            or not callable(data_ptr_fn) or not callable(storage_fn)):
        return None
    if getattr(argument, "device", None) != base.device:
        return None
    try:
        offset = _strict_int(getattr(argument, "offset", None))
        itemsize = _strict_int(elem_size_fn())
        strides = stride_fn()
        if not isinstance(strides, (tuple, list)) or len(strides) != len(shape):
            return None
        for dim in shape:
            _strict_int(dim)
        for step in strides:
            _strict_int(step)
        ptr = _strict_int(data_ptr_fn())
    except TypeError:
        return None
    if itemsize <= 0 or itemsize != dtype.itemsize:
        return None
    if ptr != int(base.data_ptr()) + offset * itemsize:
        return None
    storage = storage_fn()
    base_storage = base.untyped_storage()
    if (not callable(getattr(storage, "data_ptr", None)) or not callable(getattr(storage, "nbytes", None))
            or int(storage.data_ptr()) != int(base_storage.data_ptr())
            or int(storage.nbytes()) != int(base_storage.nbytes())):
        return None
    return base


def _raw_complex_view(torch, tensor):
    if tensor.is_conj():
        tensor = tensor.conj()
    if tensor.is_neg():
        tensor = torch._neg_view(tensor)
    return tensor


class TorchBufferRuntime:
    """Adapter using installed torch-lpu APIs, without SDK struct inspection."""

    def __init__(self):
        import torch
        import torch_lpu  # noqa: F401 -- registers the actual runtime APIs
        self.torch = torch
        self._split_state_lock = threading.Lock()
        self._split_device_locks = {}
        self._pending_split_devices = set()

    @staticmethod
    def _device_key(device):
        index = getattr(device, "index", None)
        return 0 if index is None else int(index)

    def _split_copy_context(self, device):
        state_lock = getattr(self, "_split_state_lock", None)
        if state_lock is None:
            state_lock = threading.Lock()
            self._split_state_lock = state_lock
        with state_lock:
            locks = getattr(self, "_split_device_locks", None)
            if locks is None:
                locks = {}
                self._split_device_locks = locks
            pending = getattr(self, "_pending_split_devices", None)
            if pending is None:
                pending = set()
                self._pending_split_devices = pending
            dev_key = self._device_key(device)
            dev_lock = locks.get(dev_key)
            if dev_lock is None:
                dev_lock = threading.Lock()
                locks[dev_key] = dev_lock
            return dev_key, dev_lock, pending

    def _describe_detached_inference_view(self, argument, tensor, split, affinity, is_wrapper=False):
        torch = self.torch
        device_index = tensor.device.index
        if device_index is None:
            raise ValueError("EVAS tensor descriptor requires an explicit device index")
        itemsize = int(argument.element_size())
        if is_wrapper:
            offset_bytes = int(argument.offset) * itemsize
            shape = tuple(int(n) for n in argument.shape)
            strides = tuple(int(s) for s in argument.stride())
        else:
            offset_bytes = 0
            shape = tuple(int(n) for n in tensor.shape)
            strides = tuple(int(s) for s in tensor.stride())
        root_bytes = int(tensor.numel()) * tensor.element_size()
        _check_bounds(shape, strides, itemsize, offset_bytes, root_bytes)
        storage = tensor.untyped_storage()
        storage_ptr, storage_nbytes = int(storage.data_ptr()), int(storage.nbytes())
        view_offset_bytes = int(tensor.storage_offset()) * tensor.element_size()
        ranges = []
        if tensor.numel():
            try:
                pieces = list(torch.ops.lpu.unzip_double_die_tensor(tensor))
            except RuntimeError:
                pieces = []
            if len(pieces) == 2:
                for piece in pieces:
                    p_storage = piece.untyped_storage()
                    p_start, p_size = int(p_storage.data_ptr()), int(p_storage.nbytes())
                    if p_size:
                        ranges.append((p_start, p_start + p_size))
            elif storage_nbytes:
                ranges.append((storage_ptr, storage_ptr + storage_nbytes))
        key = (device_index, "detached_inference_view", storage_ptr, storage_nbytes, view_offset_bytes, root_bytes)
        return BufferDescriptor(argument, tensor, tensor.device, argument.dtype, shape, strides, itemsize, offset_bytes,
                                root_bytes, key, tuple(ranges), split, affinity, (), detached_view=True)

    def describe(self, argument):
        """Validate a Tensor/StridedBuffer and describe its base without staging it."""
        torch = self.torch
        if isinstance(argument, torch.Tensor):
            is_wrapper = False
            tensor = argument
        else:
            tensor = _unwrap_strided_buffer(torch, argument)
            is_wrapper = tensor is not None
            if not is_wrapper:
                raise ValueError("EVAS materialization requires a Tensor or a compliant StridedBuffer")
        if tensor.device.type != "lpu":
            raise ValueError("EVAS automatic dual-die requires device tensors; CPU staging is unsupported")
        root = _tensor_base(torch, tensor)
        root, split, affinity = _singleton_allocation_view(torch, root, *_placement(root))
        if split < -1 or split >= root.ndim or (split == -1 and affinity not in (0, 1)):
            raise ValueError("EVAS unsupported allocation placement")
        materialize = split != -1
        detached_inference_candidate = (materialize and getattr(tensor, "_base", None) is None
                                        and callable(getattr(tensor, "is_inference", None)) and tensor.is_inference()
                                        and _logical_contiguous(tensor))
        # A lost _base can hide the dense allocation behind a broadcast view.
        # Pin its stride-0 dimensions so the footprint can be staged while the
        # kernel keeps reading the original shape/strides (including zeros).
        pinned = False
        if (materialize and not detached_inference_candidate
                and (not torch.ops.aten.is_non_overlapping_and_dense(root) or root.storage_offset() != 0)):
            previous = root
            root = _pinned_dense_root(torch, root, split, affinity)
            pinned = root is not previous
        # A dense base can be copied without changing the kernel's offsets.
        # Views and StridedBuffer may be non-contiguous, including negative
        # strides, provided their full byte span fits in that base.
        if materialize and (not torch.ops.aten.is_non_overlapping_and_dense(root) or root.storage_offset() != 0):
            if detached_inference_candidate:
                return self._describe_detached_inference_view(argument, tensor, split, affinity, is_wrapper=is_wrapper)
            raise ValueError("EVAS materialization needs a dense, zero-offset base")
        itemsize = int(argument.element_size())
        offset = int(tensor.storage_offset()) * tensor.element_size()
        offset -= int(root.storage_offset()) * root.element_size()
        if is_wrapper:
            offset += int(argument.offset) * itemsize
            shape = tuple(int(n) for n in argument.shape)
            strides = tuple(int(s) for s in argument.stride())
        else:
            shape = tuple(argument.shape)
            strides = tuple(argument.stride())
        root_bytes = int(root.numel()) * root.element_size()
        if not materialize:
            # Native complete buffers retain their actual storage span, even
            # when their owning Tensor has non-contiguous geometry.
            root_bytes = root.untyped_storage().nbytes() - root.storage_offset() * root.element_size()
        _check_bounds(shape, strides, itemsize, offset, root_bytes)
        try:
            root, pieces, physical_shape, physical_split = _allocation_shards(torch, root, split, affinity, pinned)
        except ValueError:
            if detached_inference_candidate:
                return self._describe_detached_inference_view(argument, tensor, split, affinity, is_wrapper=is_wrapper)
            raise
        identities, ranges = _storage_regions(root, pieces, materialize, split, physical_shape, physical_split)
        device_index = root.device.index
        if device_index is None:
            raise ValueError("EVAS tensor descriptor requires an explicit device index")
        # Allocation ranges identify aliasing, not affinity: affinity was
        # obtained separately through the runtime placement API.
        key = (device_index, identities)
        return BufferDescriptor(argument, root, root.device, argument.dtype, shape, strides, itemsize, offset,
                                root_bytes, key, ranges, split, affinity, tuple(pieces))

    def allocate(self, descriptor):
        torch = self.torch
        # The explicit allocator already selects a complete single-die buffer.
        # SingleDieMode mutates process-wide state and races between callers.
        with torch.lpu.device(descriptor.device):
            if _logical_contiguous(descriptor.root):
                result = torch.ops.lpu.empty_with_format(tuple(descriptor.root.shape), dtype=descriptor.root.dtype,
                                                         device=descriptor.device, split_dim=None, die_affinity=0)
            else:
                shape, strides = tuple(descriptor.root.shape), tuple(descriptor.root.stride())
                elements = (1 + sum(
                    (size - 1) * stride for size, stride in zip(shape, strides)) if descriptor.root.numel() else 0)
                storage = torch.ops.lpu.empty_with_format((elements, ), dtype=descriptor.root.dtype,
                                                          device=descriptor.device, split_dim=None, die_affinity=0)
                result = storage.as_strided(shape, strides)
        if (_placement(result) != (-1, 0)
                or any(n > 1 and a != b for n, a, b in zip(result.shape, result.stride(), descriptor.root.stride()))
                or result.shape != descriptor.root.shape or result.dtype != descriptor.root.dtype):
            raise RuntimeError("EVAS runtime did not allocate the requested complete die-0 buffer")
        return result

    def copy(self, destination, source):
        # Copy is handled by torch-lpu; no host round trip and no global mode
        # change during tensor data movement.
        with self.torch.no_grad():
            if self._copy_complex_words(destination, source):
                return
            is_split_gather = (getattr(getattr(source, "device", None), "type", None) == "lpu"
                               and getattr(getattr(destination, "device", None), "type", None) == "lpu"
                               and callable(getattr(source, "split_dim", None))
                               and callable(getattr(destination, "split_dim", None)) and int(source.split_dim()) >= 0
                               and int(destination.split_dim()) == -1)
            # torch-lpu reuses an internal gather scratch buffer across
            # back-to-back split_dim >= 0 -> single-die copies; serialize and
            # drain a preceding in-flight split copy per device before starting
            # another one.
            if is_split_gather and not _is_stream_capturing(self.torch):
                dev_key, dev_lock, pending = self._split_copy_context(destination.device)
                with dev_lock:
                    if dev_key in pending:
                        self.torch.lpu.synchronize(destination.device)
                        pending.discard(dev_key)
                    destination.copy_(source, non_blocking=False)
                    pending.add(dev_key)
            else:
                destination.copy_(source, non_blocking=False)

    def _copy_complex_words(self, destination, source):
        # Native complex copy_ corrupts large gathered buffers. Transfer their
        # component bits with the working integer copy kernels instead. Staging
        # preserves physical storage; lazy conjugate/negative bits stay on the
        # caller's Tensor and are handled by its dispatch/kernel implementation.
        torch = self.torch
        if source.dtype not in (torch.complex32, torch.complex64):
            return False
        if source.dtype != destination.dtype or source.shape != destination.shape:
            return False
        if not source.numel():
            return True
        if not (_logical_contiguous(source) and _logical_contiguous(destination)):
            return False

        destination, source = _raw_complex_view(torch, destination), _raw_complex_view(torch, source)
        ds, ss = _placement(destination)[0], _placement(source)[0]
        # unzip rejects singleton split allocations; copy their logical extent natively.
        if ((ss >= 0 and source.shape[ss] == 1) or (ds >= 0 and destination.shape[ds] == 1) or (ss >= 0 and ds >= 0)):
            return False
        word = torch.int16 if source.dtype == torch.complex32 else torch.int32
        if ss >= 0:
            start = 0
            for piece in torch.ops.lpu.unzip_double_die_tensor(source):
                target = destination.narrow(ss, start, piece.shape[ss])
                target.view(word).copy_(piece.view(word), non_blocking=False)
                start += piece.shape[ss]
        elif ds >= 0:
            start = 0
            for piece in torch.ops.lpu.unzip_double_die_tensor(destination):
                value = source.narrow(ds, start, piece.shape[ds])
                piece.view(word).copy_(value.view(word), non_blocking=False)
                start += piece.shape[ds]
        else:
            destination.reshape(-1).view(word).copy_(source.reshape(-1).view(word), non_blocking=False)
        return True

    def allocate_local(self, descriptor, elements, die):
        torch = self.torch
        with torch.lpu.device(descriptor.device):
            result = torch.ops.lpu.empty_with_format((elements, ), dtype=descriptor.root.dtype,
                                                     device=descriptor.device, split_dim=None, die_affinity=die)
        if (_placement(result) != (-1, die) or not result.is_contiguous() or result.numel() != elements
                or result.dtype != descriptor.root.dtype):
            raise RuntimeError("EVAS runtime did not allocate the requested local window")
        return result

    def flat_view(self, tensor, begin, elements):
        return tensor.view(-1).narrow(0, begin, elements)

    def local_copy_views(self, descriptor, begin, temporary, step=1):
        """Pair a root interval with its single-die temporary for reading or write-back."""
        root, split = descriptor.root, descriptor.split_dim
        elements = temporary.numel()
        if split >= 0 and len(descriptor.pieces) == 1 and root.shape[split] == 1:
            # Flattening across the singleton split axis can make copy dispatch
            # try to unzip an allocation with only one logical extent.
            axis = root.ndim - 1 if split != root.ndim - 1 else 0
            shape = [1] * root.ndim
            shape[axis] = root.numel()
            if tuple(shape) != tuple(root.shape):
                root = root.view(shape)
            window = root.narrow(axis, begin, elements)
            temporary = temporary.view(window.shape)
        else:
            axis = 0
            window = self.flat_view(root, begin, elements)
        if step == 1:
            return window, temporary
        if axis == 0:
            return window[::step], temporary[::step]
        return window[..., ::step], temporary[..., ::step]

    def borrow_local(self, descriptor, begin, end, die):
        """Reuse an already resident linear window when its geometry is known."""
        if descriptor.detached_view:
            return None
        if descriptor.split_dim == -1 and (descriptor.affinity == die or _is_stream_capturing(self.torch)):
            return self.flat_view(descriptor.root, begin, end - begin)
        root = descriptor.root
        split_dim = descriptor.split_dim
        if (0 <= split_dim < root.ndim and len(descriptor.pieces) == 1 and root.shape[split_dim] == 1
                and _logical_contiguous(root) and root.storage_offset() == 0):
            # A singleton physical split has one resident extent on die 0,
            # regardless of which logical axis carries the split metadata.
            # 82c's BoundPointer path avoids flattening that metadata.
            if die == 0 and 0 <= begin < end <= root.numel():
                return BoundPointer(descriptor, int(root.data_ptr()) + begin * root.element_size())
            return None
        if descriptor.split_dim == 0 and _logical_contiguous(descriptor.root):
            # A pinned broadcast root can hide the physical split axis behind
            # a singleton logical dimension.  Two real shards are authoritative
            # for the first die's extent.
            if len(descriptor.pieces) == 2:
                split = descriptor.pieces[0].numel()
            else:
                split = ((root.shape[0] + 1) // 2) * math.prod(root.shape[1:])
            low, high = (0, split) if die == 0 else (split, root.numel())
            if low <= begin < end <= high:
                if len(descriptor.pieces) == 2:
                    piece = descriptor.pieces[die]
                elif root.shape[0] == 1:
                    # Unverified singleton descriptors must not fall through
                    # to unzip; the verified singleton path is handled above.
                    return None
                else:
                    piece = self.torch.ops.lpu.unzip_double_die_tensor(root)[die]
                return self.flat_view(piece, begin - low, end - begin)
        return None

    def synchronize(self, device):
        if _is_stream_capturing(self.torch):
            # During LPU graph capture, all staged copies and Triton launches
            # execute in-order on the active capturing stream; host device sync
            # is illegal and unnecessary.
            return
        dev_key, dev_lock, pending = self._split_copy_context(device)
        with dev_lock:
            self.torch.lpu.synchronize(device)
            pending.discard(dev_key)


# If the runtime cannot establish completion after an error, do not let Python
# return potentially in-flight storage to the allocator. Explicit recovery can
# release it once the same device successfully synchronizes.
_quarantined = []
_default_runtime = None
_default_runtime_lock = threading.Lock()


def _get_default_runtime():
    global _default_runtime
    cached = _default_runtime
    if cached is not None and sys.modules.get("torch") is cached.torch:
        return cached
    with _default_runtime_lock:
        cached = _default_runtime
        if cached is not None and sys.modules.get("torch") is cached.torch:
            return cached
        runtime = TorchBufferRuntime()
        _default_runtime = runtime
        return runtime


def recover_buffer_temporaries():
    """Wait again and release quarantined buffers; do not retry failed kernels."""
    from .local_shards import recover_local_temporaries
    recover_local_temporaries()
    for plan in list(_quarantined):
        plan.runtime.synchronize(plan.device)
        plan.temporaries.clear()
        for group in plan.groups.values():
            group.pop("temporary", None)
        plan.bindings = list(plan.arguments)
        _quarantined.remove(plan)


def _verified_roles(contract, argument_count):
    if contract is None:
        return None
    roles = contract.get("roles", ())
    if len(roles) != argument_count:
        raise ValueError("EVAS argument access role count disagrees with arguments")
    if any(role not in ("r", "w", "rw", "none") for role in roles):
        raise ValueError("EVAS invalid argument access role")
    return roles if contract.get("supported") else None


def _allocation_layout(descriptor):
    root = descriptor.root
    # Equal-width dtype aliases have the same byte copy order. Each binding
    # retains its own dtype; their common temporary uses the group's root type.
    return tuple(root.shape), tuple(root.stride()), root.element_size(), descriptor.split_dim, descriptor.affinity


class AutoBufferPlan:
    """Per-launch storage groups and synchronous copy-in/copy-back lifetimes.

    Signature order matches runtime arguments even when constexpr indices leave
    gaps. Verified access roles select unused arguments and write-back groups;
    they do not prove full write coverage. Prepared read-only roots can bypass
    staging. Unknown layouts or aliases are rejected before any allocation.
    """

    def __init__(self, signature, arguments, contract, runtime=None):
        """Collect and validate argument groups without allocating or copying data."""
        self.arguments = tuple(arguments)
        self.bindings = list(arguments)
        self.runtime = runtime
        self.device = None
        self.groups = {}
        self.temporaries = []
        self.active = False
        self._input_synchronized = False
        self._kernel_synchronized = False
        self._writeback_copied = False
        self.descriptors = []
        self.raw_pointers = False
        if len(signature) != len(arguments):
            raise ValueError("EVAS signature and argument count disagree")
        self.roles = _verified_roles(contract, len(arguments))
        self._collect_arguments(signature)
        self._validate_materialization(contract)

    def _collect_arguments(self, signature):
        # CPU storage belongs to the launcher's host staging path, not the LPU
        # placement descriptor. Preserve its position in bindings and roles.
        for position, (ty, argument) in enumerate(zip(signature.values(), self.arguments)):
            if (not ty.startswith("*") or argument is None
                    or getattr(getattr(argument, "device", None), "type", None) == "cpu"
                    or (self.roles is not None and self.roles[position] == "none")):
                continue
            if isinstance(argument, int):
                self.raw_pointers |= argument != 0
                continue
            if self.runtime is None:
                self.runtime = _get_default_runtime()
            descriptor = self.runtime.describe(argument)
            self._add_argument(position, descriptor)

    def _add_argument(self, position, descriptor):
        self.descriptors.append(descriptor)
        if self.device is not None and self.device != descriptor.device:
            raise ValueError("EVAS materialization cannot span multiple devices")
        self.device = descriptor.device
        group = self.groups.setdefault(descriptor.storage_key,
                                       {"descriptor": descriptor, "positions": [], "write": False})
        previous = group["descriptor"]
        # Shared physical storage must have one unambiguous logical copy order.
        if ((descriptor.materialize or previous.materialize)
                and _allocation_layout(descriptor) != _allocation_layout(previous)):
            raise ValueError("EVAS aliased roots have incompatible materialization layouts")
        group["positions"].append((position, descriptor))
        group["write"] |= self.roles is not None and "w" in self.roles[position]

    def _validate_materialization(self, contract):
        staged = any(g["descriptor"].materialize for g in self.groups.values())
        if staged and self.roles is None:
            reason = "missing metadata" if contract is None else ", ".join(contract.get("reasons", ()))
            raise ValueError("EVAS cannot materialize arguments without verified access roles: " + reason)
        if staged and self.raw_pointers:
            raise ValueError("EVAS cannot prove raw-pointer aliasing while materializing tensors")
        groups = list(self.groups.values())
        for i, left in enumerate(groups):
            a = left["descriptor"]
            for right in groups[i + 1:]:
                b = right["descriptor"]
                if not (a.materialize or b.materialize):
                    continue
                if (a.detached_view or b.detached_view) and not (left["write"] or right["write"]):
                    continue
                if any(max(x0, y0) < min(x1, y1) for x0, x1 in a.physical_ranges for y0, y1 in b.physical_ranges):
                    raise ValueError("EVAS overlapping allocations need a common logical base descriptor")

    def _bind_group(self, group, tensor):
        base = int(tensor.data_ptr())
        for position, view in group["positions"]:
            self.bindings[position] = BoundPointer(view, base + view.offset_bytes)

    def __enter__(self):
        """Bind prepared inputs and copy each remaining staged allocation once."""
        self._input_synchronized = False
        self._kernel_synchronized = False
        self._writeback_copied = False
        for group in self.groups.values():
            if "prepared" in group:
                if group["write"] or self.roles is None:
                    raise ValueError("Prepared bindings require verified read-only inputs")
                self._bind_group(group, group["prepared"][0])
        if not any(g["descriptor"].materialize and "prepared" not in g for g in self.groups.values()):
            return self
        self.active = True
        try:
            self.runtime.synchronize(self.device)
            for group in self.groups.values():
                descriptor = group["descriptor"]
                if not descriptor.materialize or "prepared" in group:
                    continue
                temporary = self.runtime.allocate(descriptor)
                self.temporaries.append(temporary)
                group["temporary"] = temporary
                # A store may be masked or conditional. Preserve untouched
                # elements, even for a write-only argument, absent coverage proof.
                self.runtime.copy(temporary, descriptor.root)
                self._bind_group(group, temporary)
            self.runtime.synchronize(self.device)
            self._input_synchronized = True
            return self
        except BaseException:
            self._release()
            raise

    def _release(self, *, skip_sync=False):
        if not self.active:
            return
        try:
            if not skip_sync:
                self.runtime.synchronize(self.device)
        except BaseException:
            if self not in _quarantined:
                _quarantined.append(self)
            raise
        finally:
            self.active = False
            self._input_synchronized = False
            self._kernel_synchronized = False
            self._writeback_copied = False
        self.temporaries.clear()
        for group in self.groups.values():
            group.pop("temporary", None)
        self.bindings = list(self.arguments)

    def __exit__(self, exc_type, exc_value, traceback):
        """Copy staged writes back on success, then establish completion before release."""
        try:
            writes = [group for group in self.groups.values() if group["write"] and "temporary" in group]
            if self.active and exc_type is None and writes:
                if not self._kernel_synchronized:
                    self.runtime.synchronize(self.device)
                self._writeback_copied = True
                for group in writes:
                    self.runtime.copy(group["descriptor"].root, group["temporary"])
        finally:
            skip_sync = (exc_type is None and self._kernel_synchronized and not self._writeback_copied)
            self._release(skip_sync=skip_sync)
        return False
