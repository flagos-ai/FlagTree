# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Stride-0 broadcast views on a materializing (split) allocation.

`Tensor.expand` keeps the owning allocation but the dispatcher return can lose
`_base`. These tests check that describe() recovers a dense zero-offset root by
pinning size>1 zero-stride dimensions, while the kernel-visible shape/strides
still carry the zeros. No SDK, device or torch-lpu is needed.
"""

from types import SimpleNamespace

import pytest
from test_buffer_bridge import env  # noqa: F401 -- share the isolated production adapter


def _placed(torch, tensor, split, die=0, require_grad=False):
    device = SimpleNamespace(type="lpu", index=0)

    class Placed(torch.Tensor):

        @property
        def device(self):
            return device

        def split_dim(self):
            return split

        def die_affinity(self):
            return die

    return torch.Tensor._make_subclass(Placed, tensor, require_grad)


def _singleton_split_unzip(monkeypatch, torch):

    def unzip(_):
        raise RuntimeError("The split_dim's size of source tensor to be unziped must >= 2")

    monkeypatch.setattr(torch.ops.lpu, "unzip_double_die_tensor", unzip, raising=False)


def _split_pieces(monkeypatch, torch, shapes):
    pieces = [
        _placed(torch, torch.zeros(shape, dtype=torch.float32), split=-1, die=die) for die, shape in enumerate(shapes)
    ]
    monkeypatch.setattr(torch.ops.lpu, "unzip_double_die_tensor", lambda _: pieces, raising=False)


def _runtime(env, torch):
    runtime = env.buffer_bridge.TorchBufferRuntime.__new__(env.buffer_bridge.TorchBufferRuntime)
    runtime.torch = torch
    return runtime


def test_split_materialization_recovers_pinned_dense_root(env, monkeypatch):
    torch = pytest.importorskip("torch")
    _singleton_split_unzip(monkeypatch, torch)
    runtime = _runtime(env, torch)

    host = torch.zeros((1, 1, 1, 128), dtype=torch.bool)
    mask = _placed(torch, host, split=0)
    expanded = _placed(torch, host.expand(1, 1, 8, 128), split=0)
    assert expanded._base is None

    descriptor = runtime.describe(expanded)
    base = runtime.describe(mask)
    assert descriptor.materialize and descriptor.split_dim == 0 and descriptor.affinity == 0
    assert descriptor.root is not expanded
    assert tuple(descriptor.root.shape) == (1, 1, 1, 128)
    assert tuple(descriptor.root.stride()) == (128, 128, 128, 1)
    assert descriptor.root.storage_offset() == 0
    assert descriptor.root.data_ptr() == expanded.data_ptr()
    assert descriptor.root.untyped_storage().data_ptr() == expanded.untyped_storage().data_ptr()
    assert descriptor.root.untyped_storage().nbytes() == expanded.untyped_storage().nbytes()
    assert torch.ops.aten.is_non_overlapping_and_dense(descriptor.root)
    # Staging covers the compact allocation, not the broadcast footprint.
    assert descriptor.root_bytes == 128 * expanded.element_size()
    assert descriptor.offset_bytes == 0
    # Kernel keeps the broadcast geometry.
    assert descriptor.shape == (1, 1, 8, 128)
    assert descriptor.strides == (128, 128, 0, 1)
    assert descriptor.storage_key == base.storage_key
    assert env.buffer_bridge._allocation_layout(descriptor) == env.buffer_bridge._allocation_layout(base)


def test_split_materialization_pins_every_broadcast_dim(env, monkeypatch):
    torch = pytest.importorskip("torch")
    _singleton_split_unzip(monkeypatch, torch)
    runtime = _runtime(env, torch)

    tensor = _placed(torch, torch.arange(4, dtype=torch.float32).reshape(1, 1, 1, 4).expand(1, 2, 3, 4), split=0)
    descriptor = runtime.describe(tensor)
    assert descriptor.materialize
    assert tuple(descriptor.root.shape) == (1, 1, 1, 4)
    assert tuple(descriptor.root.stride()) == (4, 4, 4, 1)
    assert descriptor.root.storage_offset() == 0
    assert torch.ops.aten.is_non_overlapping_and_dense(descriptor.root)
    assert descriptor.root_bytes == 4 * tensor.element_size()
    assert descriptor.shape == (1, 2, 3, 4)
    assert descriptor.strides == (4, 0, 0, 1)


def test_split_materialization_rejects_non_dense_broadcast_root(env):
    torch = pytest.importorskip("torch")
    runtime = _runtime(env, torch)

    # Pinning dim 0 still leaves dim 1 non-dense (stride 2 over 2 elements).
    tensor = _placed(torch, torch.as_strided(torch.zeros(6), (2, 2), (0, 2)), split=0)
    with pytest.raises(ValueError, match="dense, zero-offset base"):
        runtime.describe(tensor)


def test_split_materialization_rejects_nonzero_offset_broadcast_root(env):
    torch = pytest.importorskip("torch")
    runtime = _runtime(env, torch)

    tensor = _placed(torch, torch.zeros(8)[1:2].expand(4), split=0)
    with pytest.raises(ValueError, match="dense, zero-offset base"):
        runtime.describe(tensor)


def test_split_materialization_rejects_prefix_broadcast_root(env, monkeypatch):
    torch = pytest.importorskip("torch")
    _singleton_split_unzip(monkeypatch, torch)
    runtime = _runtime(env, torch)

    host = torch.zeros((4, 128), dtype=torch.float32)
    tensor = _placed(torch, host[0:1, :].expand(8, 128), split=0)
    assert tensor._base is None
    with pytest.raises(ValueError, match="EVAS physical allocation extent disagrees with base geometry"):
        runtime.describe(tensor)


def test_non_materializing_broadcast_root_is_untouched(env):
    torch = pytest.importorskip("torch")
    runtime = _runtime(env, torch)

    tensor = _placed(torch, torch.zeros((1, 1, 1, 128), dtype=torch.bool).expand(1, 1, 8, 128), split=-1)
    descriptor = runtime.describe(tensor)
    assert not descriptor.materialize
    assert descriptor.root is tensor
    assert descriptor.strides == (128, 128, 0, 1)


def test_split_materialization_keeps_autograd_out_of_describe(env, monkeypatch):
    torch = pytest.importorskip("torch")
    _singleton_split_unzip(monkeypatch, torch)
    runtime = _runtime(env, torch)

    host = torch.zeros((1, 1, 1, 8), dtype=torch.float32, requires_grad=True)
    tensor = _placed(torch, host.expand(1, 1, 3, 8), split=0, require_grad=True)
    assert tensor.requires_grad
    assert runtime.describe(tensor).root.grad_fn is None


def test_split_materialization_accepts_transposed_broadcast_root(env, monkeypatch):
    torch = pytest.importorskip("torch")
    _split_pieces(monkeypatch, torch, [(1, 1, 4), (1, 1, 4)])
    runtime = _runtime(env, torch)

    host = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)
    tensor = _placed(torch, host.permute(2, 1, 0).expand(4, 2, 3), split=1)
    descriptor = runtime.describe(tensor)
    assert tuple(descriptor.root.shape) == (4, 2, 1)
    assert tuple(descriptor.root.stride()) == (1, 4, 1)
    assert descriptor.shape == (4, 2, 3)
    assert descriptor.strides == (1, 4, 0)
    assert descriptor.split_dim == 1
    assert len(descriptor.pieces) == 2


def test_split_materialization_accepts_inner_size1_broadcast_root(env, monkeypatch):
    torch = pytest.importorskip("torch")
    _split_pieces(monkeypatch, torch, [(1, 4, 1), (1, 4, 1)])
    runtime = _runtime(env, torch)

    host = torch.arange(8, dtype=torch.float32).reshape(2, 4, 1)
    tensor = _placed(torch, host.permute(2, 0, 1).expand(3, 2, 4), split=0)
    descriptor = runtime.describe(tensor)
    assert tuple(descriptor.root.shape) == (1, 2, 4)
    assert tuple(descriptor.root.stride()) == (8, 4, 1)
    assert descriptor.shape == (3, 2, 4)
    assert descriptor.split_dim == 0
    assert len(descriptor.pieces) == 2


def test_borrow_local_uses_actual_first_shard_extent_for_pinned_split(env, monkeypatch):
    torch = pytest.importorskip("torch")
    _split_pieces(monkeypatch, torch, [(1, 4, 1), (1, 4, 1)])
    runtime = _runtime(env, torch)

    host = torch.arange(8, dtype=torch.float32).reshape(2, 4, 1)
    tensor = _placed(torch, host.permute(2, 0, 1).expand(3, 2, 4), split=0)
    descriptor = runtime.describe(tensor)
    assert tuple(descriptor.root.shape) == (1, 2, 4)
    assert tuple(descriptor.root.stride()) == (8, 4, 1)
    assert [piece.numel() for piece in descriptor.pieces] == [4, 4]

    die0 = runtime.borrow_local(descriptor, 0, 4, 0)
    die1 = runtime.borrow_local(descriptor, 4, 8, 1)
    assert die0 is not None
    assert die1 is not None
    assert die0.numel() == 4 and die1.numel() == 4
    assert die0.data_ptr() == descriptor.pieces[0].data_ptr()
    assert die1.data_ptr() == descriptor.pieces[1].data_ptr()
    assert runtime.borrow_local(descriptor, 4, 8, 0) is None
    assert runtime.borrow_local(descriptor, 0, 4, 1) is None
    assert runtime.borrow_local(descriptor, 0, 7, 0) is None
    assert runtime.borrow_local(descriptor, 0, 8, 0) is None


def test_split_materialization_rejects_mismatched_pinned_shards(env, monkeypatch):
    torch = pytest.importorskip("torch")
    _split_pieces(monkeypatch, torch, [(1, 2, 4), (1, 2, 4)])
    runtime = _runtime(env, torch)

    host = torch.arange(8, dtype=torch.float32).reshape(1, 2, 4)
    tensor = _placed(torch, host.permute(2, 1, 0).expand(4, 2, 3), split=1)
    with pytest.raises(ValueError, match="EVAS physical shards disagree with logical base geometry"):
        runtime.describe(tensor)
