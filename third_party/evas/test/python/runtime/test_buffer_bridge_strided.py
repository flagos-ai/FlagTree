# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Public SDK metadata from owning strided allocations, without a device."""
from types import SimpleNamespace

import pytest
from test_buffer_bridge import env  # noqa: F401 -- share the isolated production adapter


def allocation(monkeypatch, torch, dtype, invalid=None):
    device = SimpleNamespace(type="lpu", index=0)

    def placed(axis, die):

        class Placed(torch.Tensor):

            @property
            def device(self):
                return device

            def split_dim(self):
                return axis

            def die_affinity(self):
                return die

        return Placed

    root = torch.Tensor._make_subclass(placed(0, 0), torch.empty_strided((2, 4), (1, 2), dtype=dtype), False)
    pieces = []
    for die in range(2):
        shape = (1, 4) if invalid == "shape" else (4, 1)
        part = torch.Tensor._make_subclass(placed(-1, die if invalid != "affinity" else 0),
                                           torch.zeros(shape, dtype=dtype), False)
        pointer = root.data_ptr() if die == 0 else part.data_ptr()
        size = 4 * root.element_size() - (1 if invalid == "bytes" and die == 1 else 0)
        part.data_ptr = lambda pointer=pointer: pointer
        part.untyped_storage = lambda pointer=pointer, size=size: SimpleNamespace(data_ptr=lambda: pointer, nbytes=
                                                                                  lambda: size)
        pieces.append(part)
    monkeypatch.setattr(torch.ops.lpu, "unzip_double_die_tensor", lambda _: pieces, raising=False)
    return root, pieces


@pytest.mark.parametrize("dtype", ["float16", "float32", "bfloat16", "complex32", "complex64"])
def test_owning_strided_split_preserves_offsets_and_physical_ranges(env, monkeypatch, dtype):
    torch = pytest.importorskip("torch")
    root, pieces = allocation(monkeypatch, torch, getattr(torch, dtype))
    runtime = env.buffer_bridge.TorchBufferRuntime.__new__(env.buffer_bridge.TorchBufferRuntime)
    runtime.torch = torch
    descriptor = runtime.describe(root)
    assert descriptor.root is root and descriptor.shape == (2, 4) and descriptor.strides == (1, 2)
    assert descriptor.split_dim == 0 and descriptor.offset_bytes == 0
    assert descriptor.root_bytes == root.numel() * root.element_size()
    assert descriptor.physical_ranges == tuple(
        (part.data_ptr(), part.data_ptr() + 4 * root.element_size()) for part in pieces)
    assert runtime.borrow_local(descriptor, 0, 2, 0) is None


@pytest.mark.parametrize("invalid", ["shape", "affinity", "bytes"])
def test_strided_split_rejects_unproved_metadata(env, monkeypatch, invalid):
    torch = pytest.importorskip("torch")
    root, _ = allocation(monkeypatch, torch, torch.complex64, invalid)
    runtime = env.buffer_bridge.TorchBufferRuntime.__new__(env.buffer_bridge.TorchBufferRuntime)
    runtime.torch = torch
    with pytest.raises(ValueError):
        runtime.describe(root)
