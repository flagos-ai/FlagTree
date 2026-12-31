# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Standard-library tensor, placement and queued-copy simulation for EVAS tests.

No NumPy, backend, Triton, torch or SDK is imported here. Fixtures can inject the
production bridge and scope Tensor.runtime with monkeypatch for test isolation.
"""

import ctypes
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace


@dataclass(frozen=True)
class Device:
    type: str = "lpu"
    index: int = 0


class Tensor:
    """One-dimensional FP32 storage with explicit aliasing and placement.

    Wrapping another Tensor shares its ctypes allocation. Slicing also keeps a
    Python base link; wrapping without a base models independently described
    aliases, including detached tails. Storage pointers/extents and storage
    offsets describe the allocation independently of _base, as PyTorch does.
    Physical die shards own separate allocations.
    """
    layout = "strided"
    dtype = "float32"
    ndim = 1
    runtime = None

    def __init__(self, values, *, split=-1, die=0, base=None, device=Device(), inference=False):
        if isinstance(values, Tensor):
            self._storage, self._offset, self._stride, self._size = (values._storage, values._offset, values._stride,
                                                                     values._size)
        else:
            values = list(values)
            self._storage = (ctypes.c_float * len(values))(*values)
            self._offset, self._stride, self._size = 0, 1, len(values)
        self._split, self._die, self._base = split, die, base
        self.device, self.inference = device, inference
        self.generation = 0
        self.pieces = None
        if split >= 0:
            assert split == 0, "test runtime supports only one-dimensional tensors"
            middle = (self._size + 1) // 2
            self.pieces = [
                Tensor(list(self)[:middle], die=0, device=device),
                Tensor(list(self)[middle:], die=1, device=device)
            ]

    def __len__(self):
        return self._size

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(self._size)
            base = self._base if self._base is not None else self
            view = Tensor(self, die=self._die, base=base, device=self.device)
            view._offset += start * self._stride
            view._stride *= step
            view._size = len(range(start, stop, step))
            return view
        if index < 0:
            index += self._size
        if not 0 <= index < self._size:
            raise IndexError(index)
        return self._storage[self._offset + index * self._stride]

    @property
    def _version(self):
        if self.inference:
            raise RuntimeError("Inference tensors do not track version counter")
        return self._base._version if self._base is not None else self.generation

    @property
    def shape(self):
        return (self._size, )

    def stride(self, dim=None):
        return (self._stride, ) if dim is None else (self._stride, )[dim]

    def element_size(self):
        return ctypes.sizeof(ctypes.c_float)

    def numel(self):
        return self._size

    def data_ptr(self):
        return ctypes.addressof(self._storage) + self._offset * self.element_size()

    def split_dim(self):
        return self._split

    def die_affinity(self):
        return self._die

    def is_contiguous(self):
        return self._size <= 1 or self._stride == 1

    def is_conj(self):
        return False

    def is_neg(self):
        return False

    def storage_offset(self):
        return self._offset

    def untyped_storage(self):
        return SimpleNamespace(data_ptr=lambda: ctypes.addressof(self._storage),
                               nbytes=lambda: ctypes.sizeof(self._storage))

    def view(self, *shape):
        assert shape in ((-1, ), self.shape), "test runtime supports only one-dimensional views"
        return self[:]

    def narrow(self, dim, begin, count):
        assert dim == 0
        return self[begin:begin + count]

    def as_strided(self, shape, strides, storage_offset=None):
        assert len(shape) == len(strides) == 1, "test runtime supports only one-dimensional views"
        offset = self.storage_offset() if storage_offset is None else storage_offset
        base = self._base if self._base is not None else self
        view = Tensor(self, split=self._split, die=self._die, base=base, device=self.device)
        view._offset = offset
        view._stride, view._size = strides[0], shape[0]
        return view

    def logical(self):
        if self.pieces is not None:
            return [value for piece in self.pieces for value in piece]
        if self._base is not None and self._base.pieces is not None:
            values = self._base.logical()
            offset = self.storage_offset()
            return [values[offset + i * self._stride] for i in range(self._size)]
        return list(self)

    def assign(self, values):
        values = list(values)
        assert len(values) == self._size
        if self._base is not None and self._base.pieces is not None:
            # Logical slice copies must update the physical shards too.
            full = self._base.logical()
            for i, value in enumerate(values):
                full[self.storage_offset() + i * self._stride] = value
            self._base.assign(full)
            return
        for i, value in enumerate(values):
            self._storage[self._offset + i * self._stride] = value
        if self.pieces is not None:
            middle = self.pieces[0].numel()
            self.pieces[0].assign(values[:middle])
            self.pieces[1].assign(values[middle:])
        self.generation += 1

    def copy_(self, source, non_blocking=False):
        self.runtime.copies.append((self, source))
        if self.runtime.fail_copy == len(self.runtime.copies):
            raise RuntimeError("injected copy failure")
        self.runtime.pending.append((self, source))
        return self


def _overlaps(left, right):
    if not left.numel() or not right.numel():
        return False

    def span(tensor):
        end = tensor.data_ptr() + (tensor.numel() - 1) * tensor.stride()[0] * tensor.element_size()
        return min(tensor.data_ptr(), end), max(tensor.data_ptr(), end) + tensor.element_size()

    a, b = span(left), span(right)
    return max(a[0], b[0]) < min(a[1], b[1])


class Runtime:

    def __init__(self, bridge=None):
        self.allocations, self.copies, self.pending, self.waits = [], [], [], []
        self.fail_copy = self.fail_sync = None
        self.torch = SimpleNamespace(
            Tensor=Tensor, strided="strided", no_grad=nullcontext, complex32=object(), complex64=object(),
            _C=SimpleNamespace(_overlaps=_overlaps), ops=SimpleNamespace(
                lpu=SimpleNamespace(empty_with_format=self.empty, unzip_double_die_tensor=lambda t: t.pieces),
                aten=SimpleNamespace(is_non_overlapping_and_dense=self.is_dense)),
            lpu=SimpleNamespace(current_device=lambda: 0, device=lambda _: nullcontext(),
                                SingleDieMode=lambda **_: nullcontext(), synchronize=self.synchronize,
                                current_stream=self.current_stream))
        # Read-only cache tests use the simulated torch API alone. Bridge tests
        # additionally inject the production adapter for placement and copying.
        if bridge is not None:
            self.adapter = bridge.TorchBufferRuntime.__new__(bridge.TorchBufferRuntime)
            self.adapter.torch = self.torch

    @staticmethod
    def is_dense(tensor):
        if not tensor.numel():
            return True
        expected = 1
        for size, stride in sorted(zip(tensor.shape, tensor.stride()), key=lambda item: item[1]):
            if size > 1:
                if stride != expected:
                    return False
                expected *= size
        return True

    def current_stream(self, device):
        return SimpleNamespace(record_event=lambda: SimpleNamespace(synchronize=lambda: self.synchronize(device)))

    def empty(self, shape, *, dtype, device, split_dim=None, die_affinity=0):
        assert len(shape) == 1 and dtype == Tensor.dtype
        result = Tensor([float("nan")] * shape[0], split=-1 if split_dim is None else split_dim, die=die_affinity,
                        device=device)
        self.allocations.append(result)
        return result

    def synchronize(self, device):
        self.waits.append(device)
        if self.fail_sync is True or self.fail_sync == len(self.waits):
            raise RuntimeError("injected completion failure")
        for target, source in self.pending:
            target.assign(source.logical())
        self.pending.clear()

    def describe(self, tensor):
        return self.adapter.describe(tensor)

    def allocate(self, descriptor):
        return self.adapter.allocate(descriptor)

    def copy(self, target, source):
        return self.adapter.copy(target, source)

    def allocate_local(self, *args):
        return self.adapter.allocate_local(*args)

    def flat_view(self, *args):
        return self.adapter.flat_view(*args)

    def local_copy_views(self, *args):
        return self.adapter.local_copy_views(*args)

    def borrow_local(self, *args):
        return self.adapter.borrow_local(*args)


def array(pointer, elements):
    return (ctypes.c_float * elements).from_address(pointer.data_ptr())
