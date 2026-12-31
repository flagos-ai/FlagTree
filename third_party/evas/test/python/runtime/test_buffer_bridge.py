# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Standalone tests for the production buffer_bridge.py.

Requires pytest; optional torch enables CPU Tensor descriptor checks.
No Triton build, torch-lpu, SDK path, launcher or device is needed. Local-window
recovery is a no-op boundary here; eager integration tests cover its delegation.
"""

import ctypes
from dataclasses import replace
import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
from evas_test_support import BACKEND_ROOT
from evas_test_support.buffer_runtime import Runtime, Tensor, array


@pytest.fixture
def env(monkeypatch):
    package_name = "_evas_buffer_bridge_test"
    package = ModuleType(package_name)
    package.__path__ = [str(BACKEND_ROOT)]
    monkeypatch.setitem(sys.modules, package_name, package)
    local = ModuleType(package_name + ".local_shards")
    local.recover_local_temporaries = lambda: None
    monkeypatch.setitem(sys.modules, local.__name__, local)
    monkeypatch.delenv("EVAS_SDK_ROOT", raising=False)
    # Optional torch checks exercise CPU storage, without loading device plugins.
    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    bridge = importlib.import_module(package_name + ".buffer_bridge")
    runtime = Runtime(bridge)
    monkeypatch.setattr(Tensor, "runtime", runtime)
    try:
        yield SimpleNamespace(buffer_bridge=bridge, runtime=runtime)
        assert not bridge._quarantined
    finally:
        sys.modules.pop(bridge.__name__, None)


def test_full_buffer_skips_verified_unused_sharded_argument(env):
    unused, out = Tensor(range(4), split=0), Tensor([0] * 4)
    plan = env.buffer_bridge.AutoBufferPlan({1: "*fp32", 3: "*fp32"}, [unused, out],
                                            dict(supported=True, roles=["none", "w"]), env.runtime)
    with plan:
        assert plan.bindings == [unused, out]
    assert not env.runtime.allocations
    assert not env.runtime.copies
    assert not env.runtime.waits


def test_full_buffer_does_not_trust_roles_from_unsupported_analysis(env):
    with pytest.raises(ValueError, match="without verified access roles"):
        env.buffer_bridge.AutoBufferPlan({0: "*fp32"}, [Tensor(range(4), split=0)],
                                         dict(supported=False, roles=["none"], reasons=["unknown operation"]),
                                         env.runtime)
    assert not env.runtime.allocations
    assert not env.runtime.copies


def test_full_buffer_aliases_share_one_copy_and_preserve_partial_writes(env):
    root = Tensor(range(8), split=0)
    source, out = root[:4], root[2:6]
    plan = env.buffer_bridge.AutoBufferPlan({0: "*fp32", 1: "*fp32"}, [source, out],
                                            dict(supported=True, roles=["r", "w"]), env.runtime)
    with plan:
        assert plan.bindings[1].data_ptr() == plan.bindings[0].data_ptr() + 8
        array(plan.bindings[1], 4)[0] = 99
        assert len(env.runtime.copies) == 1
    expected = list(range(8))
    expected[2] = 99
    assert root.logical() == expected
    assert len(env.runtime.allocations) == 1
    assert len(env.runtime.copies) == 2
    assert not env.runtime.pending


def test_writeonly_full_buffer_preserves_unwritten_elements(env):
    out = Tensor(range(8), split=0)
    plan = env.buffer_bridge.AutoBufferPlan({0: "*fp32"}, [out], dict(supported=True, roles=["w"]), env.runtime)
    with plan:
        array(plan.bindings[0], 8)[2] = 99
    expected = list(range(8))
    expected[2] = 99
    assert out.logical() == expected
    assert len(env.runtime.copies) == 2
    assert not env.runtime.pending


def test_readonly_full_buffer_waits_once_after_kernel(env):
    source = Tensor(range(4), split=0)
    plan = env.buffer_bridge.AutoBufferPlan({0: "*fp32"}, [source], dict(supported=True, roles=["r"]), env.runtime)
    with plan:
        waits_before_exit = len(env.runtime.waits)
        assert list(array(plan.bindings[0], 4)) == source.logical()
    assert len(env.runtime.waits) == waits_before_exit + 1
    assert len(env.runtime.copies) == 1


@pytest.mark.parametrize("placement", ["die0", "die1", "split"])
@pytest.mark.parametrize("role", ["r", "w", "rw"])
def test_full_buffer_copy_cost_by_placement_and_access(env, placement, role):
    initial = list(range(8))
    tensor = Tensor(initial.copy(), split=0 if placement == "split" else -1, die=int(placement == "die1"))
    plan = env.buffer_bridge.AutoBufferPlan({0: "*fp32"}, [tensor], dict(supported=True, roles=[role]), env.runtime)
    expected = initial.copy()
    with plan:
        assert not env.runtime.pending, "kernel must see completed input copies"
        values = array(plan.bindings[0], 8)
        assert list(values) == initial
        if role != "r":
            for i in range(0, len(values), 2):
                values[i] += 10
                expected[i] += 10
    assert tensor.logical() == expected
    staged = placement == "split"
    assert len(env.runtime.allocations) == int(staged)
    assert len(env.runtime.copies) == (1 + int(role != "r") if staged else 0)
    assert not env.runtime.pending and not plan.temporaries
    assert plan.bindings == [tensor]


@pytest.mark.parametrize("selection", [slice(1, 7, 2), slice(6, 0, -2)], ids=["positive", "negative"])
def test_full_buffer_preserves_strided_view_addresses(env, selection):
    root = Tensor(range(8), split=0)
    view = root[selection]
    plan = env.buffer_bridge.AutoBufferPlan({0: "*fp32"}, [view], dict(supported=True, roles=["r"]), env.runtime)
    with plan:
        pointer = plan.bindings[0]
        values = [
            ctypes.c_float.from_address(pointer.data_ptr() + i * view.stride()[0] * 4).value
            for i in range(view.numel())
        ]
        assert list(values) == list(range(8))[selection]
        assert pointer.descriptor.strides == view.stride()
        assert pointer.descriptor.offset_bytes == view.storage_offset() * 4
    assert root.logical() == list(range(8))
    assert len(env.runtime.copies) == 1


def test_full_buffer_rejects_overlapping_independent_roots_before_copy(env):

    class IndependentStorage(Tensor):
        """Model frombuffer-style roots whose storage begins inside another one."""

        def storage_offset(self):
            return 0

        def untyped_storage(self):
            return SimpleNamespace(data_ptr=self.data_ptr, nbytes=lambda: self.numel() * self.element_size())

    root = Tensor(range(8), split=0)
    alias = IndependentStorage(root.pieces[0][1:], die=0)
    with pytest.raises(ValueError, match="overlapping allocations"):
        env.buffer_bridge.AutoBufferPlan({0: "*fp32", 1: "*fp32"}, [root, alias],
                                         dict(supported=True, roles=["r", "w"]), env.runtime)
    assert not env.runtime.allocations and not env.runtime.copies


def test_die1_complete_buffer_passes_through_without_copy_including_broadcast_views(env):
    torch = pytest.importorskip("torch")
    TorchBufferRuntime = env.buffer_bridge.TorchBufferRuntime

    placement = SimpleNamespace(type="lpu", index=0)

    class Die1Tensor(torch.Tensor):

        @property
        def device(self):
            return placement

        def split_dim(self):
            return -1

        def die_affinity(self):
            return 1

    tensor = torch.Tensor._make_subclass(Die1Tensor, torch.zeros((1, 64), dtype=torch.bfloat16).expand(8, 64), False)
    runtime = TorchBufferRuntime.__new__(TorchBufferRuntime)
    runtime.torch = torch
    descriptor = runtime.describe(tensor)
    assert descriptor.affinity == 1
    assert not descriptor.materialize
    assert descriptor.strides == (0, 1)

    native_die1 = Tensor(range(8), die=1)
    plan = env.buffer_bridge.AutoBufferPlan({0: "*fp32"}, [native_die1], dict(supported=True, roles=["rw"]),
                                            env.runtime)
    with plan:
        assert plan.bindings == [native_die1]
    assert not env.runtime.allocations and not env.runtime.copies


def test_full_buffer_rejects_raw_pointer_alias_before_copy(env):
    root = Tensor(range(8), split=0)
    with pytest.raises(ValueError, match="raw-pointer aliasing"):
        env.buffer_bridge.AutoBufferPlan({0: "*fp32", 1: "*fp32"}, [root, root.pieces[0].data_ptr()],
                                         dict(supported=True, roles=["r", "r"]), env.runtime)
    assert not env.runtime.allocations and not env.runtime.copies


def test_full_buffer_kernel_failure_does_not_copy_partial_staging_back(env):
    root = Tensor(range(8), split=0)
    plan = env.buffer_bridge.AutoBufferPlan({0: "*fp32"}, [root], dict(supported=True, roles=["rw"]), env.runtime)
    with pytest.raises(RuntimeError, match="kernel failed"):
        with plan:
            array(plan.bindings[0], 8)[0] = 99
            raise RuntimeError("kernel failed")
    assert root.logical() == list(range(8))
    assert len(env.runtime.copies) == 1
    assert not env.runtime.pending and not plan.temporaries
    assert plan.bindings == [root]


@pytest.mark.parametrize("failed_copy", [1, 2], ids=["copy-in", "copy-back"])
def test_full_buffer_copy_failure_drains_pending_work(env, failed_copy):
    root = Tensor(range(8), split=0)
    plan = env.buffer_bridge.AutoBufferPlan({0: "*fp32"}, [root], dict(supported=True, roles=["rw"]), env.runtime)
    env.runtime.fail_copy = failed_copy
    with pytest.raises(RuntimeError, match="copy failure"):
        with plan:
            array(plan.bindings[0], 8)[0] = 99
    assert len(env.runtime.copies) == failed_copy
    assert not env.runtime.pending and not plan.temporaries
    assert plan.bindings == [root]


def test_full_buffer_copyback_completion_failure_retains_storage_until_recovery(env):
    root = Tensor(range(8), split=0)
    plan = env.buffer_bridge.AutoBufferPlan({0: "*fp32"}, [root], dict(supported=True, roles=["w"]), env.runtime)
    # Waits 1/2 finish copy-in; wait 3 finishes the kernel; wait 4 drains copy-back.
    env.runtime.fail_sync = 4
    with pytest.raises(RuntimeError, match="completion failure"):
        with plan:
            array(plan.bindings[0], 8)[0] = 99
    assert env.buffer_bridge._quarantined == [plan]
    assert plan.temporaries and env.runtime.pending
    assert root.logical() == list(range(8))
    env.runtime.fail_sync = None
    env.buffer_bridge.recover_buffer_temporaries()
    expected = list(range(8))
    expected[0] = 99
    assert root.logical() == expected
    assert not plan.temporaries and not env.runtime.pending
    assert plan.bindings == [root]


def test_buffer_descriptor_follows_storage_alias_after_view_set(env):
    torch = pytest.importorskip("torch")
    TorchBufferRuntime = env.buffer_bridge.TorchBufferRuntime

    # CPU-backed Tensor subclasses supply placement metadata without an SDK.
    # PyTorch preserves the old _base after set_(Tensor), just as torch-lpu does.
    placement = SimpleNamespace(type="lpu", index=0)

    class PlacedTensor(torch.Tensor):

        @property
        def device(self):
            return placement

        def split_dim(self):
            return -1

        def die_affinity(self):
            return 0

    base = torch.Tensor._make_subclass(PlacedTensor, torch.arange(32).float(), False)
    view = base[4:12]
    runtime = TorchBufferRuntime.__new__(TorchBufferRuntime)
    runtime.torch = torch
    original = runtime.describe(view)
    assert original.root is base
    assert original.offset_bytes == 4 * base.element_size()

    replacement = torch.Tensor._make_subclass(PlacedTensor, torch.arange(8).float() + 100, False)
    view.set_(replacement)
    assert view._base is base
    assert not torch._C._overlaps(view, base)
    retargeted = runtime.describe(view)
    assert retargeted.root is view
    assert retargeted.offset_bytes == 0
    assert retargeted.root_bytes == replacement.numel() * replacement.element_size()
    assert retargeted.storage_key != original.storage_key


def _native_placed_tensor(tensor):
    torch = pytest.importorskip("torch")
    placement = SimpleNamespace(type="lpu", index=0)

    class PlacedTensor(torch.Tensor):

        @property
        def device(self):
            return placement

        def split_dim(self):
            return -1

        def die_affinity(self):
            return 0

    return torch.Tensor._make_subclass(PlacedTensor, tensor, False)


@pytest.mark.parametrize("dtype_name", ["bool", "bfloat16"])
def test_buffer_descriptor_allows_native_broadcast_without_base(env, dtype_name):
    torch = pytest.importorskip("torch")
    TorchBufferRuntime = env.buffer_bridge.TorchBufferRuntime

    tensor = _native_placed_tensor(torch.zeros((1, 1, 1, 128), dtype=getattr(torch, dtype_name)).expand(1, 1, 8, 128))
    assert tensor._base is None
    runtime = TorchBufferRuntime.__new__(TorchBufferRuntime)
    runtime.torch = torch
    descriptor = runtime.describe(tensor)
    assert not descriptor.materialize
    assert descriptor.root is tensor
    assert descriptor.root_bytes == 128 * tensor.element_size()
    assert descriptor.shape == tuple(tensor.shape)
    assert descriptor.strides == (128, 128, 0, 1)


def test_buffer_descriptor_native_storage_bounds_remain_checked(env):
    torch = pytest.importorskip("torch")
    TorchBufferRuntime = env.buffer_bridge.TorchBufferRuntime

    tensor = _native_placed_tensor(torch.zeros(32))
    storage = tensor.untyped_storage()
    tensor.untyped_storage = lambda: SimpleNamespace(nbytes=lambda: 4, data_ptr=storage.data_ptr)
    runtime = TorchBufferRuntime.__new__(TorchBufferRuntime)
    runtime.torch = torch
    with pytest.raises(ValueError, match="view exceeds its described base buffer"):
        runtime.describe(tensor)


def _dtype_view_shards(monkeypatch, torch, shape, split, original_dtype):
    """Model public SDK metadata: dtype changes, allocation shape does not."""
    placement = SimpleNamespace(type="lpu", index=0)

    def placed_type(axis, die):

        class PlacedTensor(torch.Tensor):

            @property
            def device(self):
                return placement

            def split_dim(self):
                return axis

            def die_affinity(self):
                return die

        return PlacedTensor

    root_type = placed_type(split, 0)
    piece_types = [placed_type(-1, die) for die in range(2)]
    padded_shape = list(shape)
    padded_shape[split] = (shape[split] + 1) // 2
    import math
    padded_bytes = math.prod(padded_shape) * torch.empty((), dtype=original_dtype).element_size()
    storage = torch.zeros(2 * padded_bytes, dtype=torch.uint8)
    count = math.prod(shape)
    root = torch.Tensor._make_subclass(root_type, storage.view(original_dtype)[:count].view(shape), False)
    physical = [storage[:padded_bytes], torch.zeros(padded_bytes, dtype=torch.uint8)]
    corrupt = {}

    def unzip(tensor):
        if shape[split] < 2:
            raise RuntimeError("split_dim's size of source tensor to be unziped must >= 2")
        pieces = []
        for die in range(2):
            part_shape = list(shape)
            part_shape[split] = (shape[split] + 1) // 2 if die == 0 else shape[split] // 2
            elements = math.prod(part_shape)
            # Widening views can publish shapes larger than their byte span.
            # Supply a valid CPU Tensor and override only its public metadata.
            data = physical[die]
            if elements * tensor.element_size() <= padded_bytes:
                data = data.view(tensor.dtype)[:elements].view(part_shape)
            else:
                data = torch.zeros(part_shape, dtype=tensor.dtype)
            part = torch.Tensor._make_subclass(piece_types[die], data, False)
            pointer = physical[die].data_ptr()
            part.data_ptr = lambda pointer=pointer: pointer
            part.untyped_storage = lambda pointer=pointer, die=die: SimpleNamespace(
                data_ptr=lambda: pointer, nbytes=lambda: padded_bytes + corrupt.get(('bytes', die), 0))
            if ('affinity', die) in corrupt:
                part.die_affinity = lambda die=die: corrupt[('affinity', die)]
            pieces.append(part)
        return pieces

    monkeypatch.setattr(torch.ops.lpu, "unzip_double_die_tensor", unzip, raising=False)
    return root, corrupt


@pytest.mark.parametrize("shape,split", [((320, ), 0), ((321, ), 0), ((4, 8), 0), ((4, 8), 1), ((5, 8), 0),
                                         ((4, 7), 1)])
@pytest.mark.parametrize("dtype_name", ["bfloat16", "float32"])
def test_dtype_view_recovers_complete_physical_allocation(env, monkeypatch, shape, split, dtype_name):
    torch = pytest.importorskip("torch")
    root, _ = _dtype_view_shards(monkeypatch, torch, shape, split, getattr(torch, dtype_name))
    # CPU subclass dtype views retain a plain CPU _base. Model the SDK's
    # missing base link explicitly while preserving the actual byte storage.
    raw = torch.Tensor._make_subclass(type(root), root.view(torch.int8), False)
    runtime = env.buffer_bridge.TorchBufferRuntime.__new__(env.buffer_bridge.TorchBufferRuntime)
    runtime.torch = torch
    original, descriptor = runtime.describe(root), runtime.describe(raw)
    assert descriptor.dtype == torch.int8 and descriptor.shape == tuple(raw.shape)
    assert descriptor.root.dtype == (torch.int16 if dtype_name == "bfloat16" else torch.int32)
    assert tuple(descriptor.root.shape) == shape
    assert descriptor.root_bytes == root.numel() * root.element_size()
    assert descriptor.storage_key == original.storage_key
    assert descriptor.physical_ranges == original.physical_ranges
    plan = env.buffer_bridge.AutoBufferPlan({0: "*i8", 1: "*bf16" if dtype_name == "bfloat16" else "*fp32"},
                                            [raw, root], dict(supported=True, roles=["r", "w"]), runtime)
    assert len(plan.groups) == 1


def test_widening_view_with_logical_singleton_recovers_split_storage(env, monkeypatch):
    torch = pytest.importorskip("torch")
    root, _ = _dtype_view_shards(monkeypatch, torch, (2, ), 0, torch.uint8)
    view = torch.Tensor._make_subclass(type(root), root.view(torch.bfloat16), False)
    runtime = env.buffer_bridge.TorchBufferRuntime.__new__(env.buffer_bridge.TorchBufferRuntime)
    runtime.torch = torch
    descriptor = runtime.describe(view)
    assert tuple(view.shape) == (1, )
    assert tuple(descriptor.root.shape) == (2, )
    assert descriptor.root.dtype == torch.int8
    assert len(descriptor.physical_ranges) == 2


@pytest.mark.parametrize("invalid", ["extent", "affinity", "partial"])
def test_dtype_view_keeps_unproved_allocations_rejected(env, monkeypatch, invalid):
    torch = pytest.importorskip("torch")
    root, corrupt = _dtype_view_shards(monkeypatch, torch, (8, ), 0, torch.bfloat16)
    raw = torch.Tensor._make_subclass(type(root), root.view(torch.int8), False)
    if invalid == "extent":
        corrupt[('bytes', 1)] = -1
    elif invalid == "affinity":
        corrupt[('affinity', 1)] = 0
    else:
        raw = torch.Tensor._make_subclass(type(root), raw[:8], False)
    runtime = env.buffer_bridge.TorchBufferRuntime.__new__(env.buffer_bridge.TorchBufferRuntime)
    runtime.torch = torch
    with pytest.raises(ValueError, match="geometry"):
        runtime.describe(raw)


def test_split_copy_drain_is_isolated_per_device_and_thread_safe(env):
    from contextlib import nullcontext
    from evas_test_support.buffer_runtime import Device

    sync_log = []
    copy_log = []

    class FakeTensor:

        def __init__(self, device, split_axis):
            self.device = device
            self._split = split_axis
            self.dtype = "float32"

        def split_dim(self):
            return self._split

        def copy_(self, source, non_blocking=False):
            copy_log.append((self.device.index, source.device.index))

    fake_torch = SimpleNamespace(
        complex32="complex32",
        complex64="complex64",
        no_grad=nullcontext,
        lpu=SimpleNamespace(synchronize=lambda dev: sync_log.append(dev.index)),
    )
    runtime = env.buffer_bridge.TorchBufferRuntime.__new__(env.buffer_bridge.TorchBufferRuntime)
    runtime.torch = fake_torch

    dev0, dev1 = Device(index=0), Device(index=1)
    src0, dst0 = FakeTensor(dev0, split_axis=0), FakeTensor(dev0, split_axis=-1)
    src1, dst1 = FakeTensor(dev1, split_axis=0), FakeTensor(dev1, split_axis=-1)

    # First split copy on dev0 and dev1 should not force an upfront sync.
    runtime.copy(dst0, src0)
    runtime.copy(dst1, src1)
    assert sync_log == []

    # Synchronizing dev1 must NOT clear dev0's pending split-copy marker.
    runtime.synchronize(dev1)
    assert sync_log == [1]

    # Second split copy on dev0 must still drain dev0 before issuing copy_.
    runtime.copy(dst0, src0)
    assert sync_log == [1, 0]

    # Second split copy on dev1 already drained above, so no extra sync is needed.
    runtime.copy(dst1, src1)
    assert sync_log == [1, 0]
    assert copy_log == [(0, 0), (1, 1), (0, 0), (1, 1)]


def test_strided_buffer_uses_package_agnostic_protocol_validation(env, monkeypatch):
    torch = pytest.importorskip("torch")
    TorchBufferRuntime = env.buffer_bridge.TorchBufferRuntime

    # Ensure protocol recognition does not depend on any external package in sys.modules.
    monkeypatch.delitem(sys.modules, "flag_gems.utils.tensor_wrapper", raising=False)
    monkeypatch.delitem(sys.modules, "flaggems_vllm.utils.tensor_wrapper", raising=False)

    class CompliantStridedWrapper:

        def __init__(self, base, shape, strides, dtype=None, offset=0, *, ptr_delta=0, device=None, elem_size=None,
                     storage=None):
            self._base = base
            self.shape = tuple(shape)
            self._strides = tuple(strides)
            self.dtype = dtype or base.dtype
            self.offset = offset
            self.device = base.device if device is None else device
            self._elem_size = self.dtype.itemsize if elem_size is None else elem_size
            self._data_ptr = base.data_ptr() + offset * self.dtype.itemsize + ptr_delta
            self._storage = base.untyped_storage() if storage is None else storage

        def stride(self):
            return self._strides

        def element_size(self):
            return self._elem_size

        def data_ptr(self):
            return self._data_ptr

        def untyped_storage(self):
            return self._storage

    base = _native_placed_tensor(torch.arange(16, dtype=torch.float32))
    runtime = TorchBufferRuntime.__new__(TorchBufferRuntime)
    runtime.torch = torch

    # Valid negative-stride wrapper and dtype-reinterpreting wrapper both pass without package registration.
    valid = CompliantStridedWrapper(base, shape=(4, ), strides=(-1, ), offset=10)
    descriptor = runtime.describe(valid)
    assert descriptor.root is base
    assert descriptor.shape == (4, )
    assert descriptor.strides == (-1, )
    assert descriptor.offset_bytes == 10 * base.element_size()

    byte_view = CompliantStridedWrapper(base, shape=(8, ), strides=(1, ), dtype=torch.int8, offset=4)
    byte_desc = runtime.describe(byte_view)
    assert byte_desc.root is base and byte_desc.dtype == torch.int8
    assert byte_desc.offset_bytes == 4

    # Non-compliant wrappers must be rejected before staging.
    other_storage = torch.zeros(16, dtype=torch.float32).untyped_storage()
    bad_cases = [
        SimpleNamespace(_base=base),  # missing protocol attributes
        SimpleNamespace(ptr=base.data_ptr(), dtype=base.dtype, data_ptr=base.data_ptr,
                        untyped_storage=base.untyped_storage),  # TypedPtr-like object without _base/geometry
        CompliantStridedWrapper(base, shape=(4, ), strides=(1, ), offset=2, ptr_delta=4),  # data_ptr mismatch
        CompliantStridedWrapper(base, shape=(4, ), strides=(1, ), device=SimpleNamespace(type="lpu", index=1)),
        CompliantStridedWrapper(base, shape=(4, ), strides=(1, ), elem_size=2),  # element_size != dtype.itemsize
        CompliantStridedWrapper(base, shape=(4, ), strides=(1, ), offset=True),  # bool offset
        CompliantStridedWrapper(base, shape=(4, ), strides=(1, 1)),  # rank mismatch
        CompliantStridedWrapper(base, shape=(4, ), strides=(1, ), storage=other_storage),  # storage mismatch
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError, match="compliant StridedBuffer"):
            runtime.describe(bad)


def test_detached_inference_views_stage_safely_and_block_write_overlap(env, monkeypatch):
    torch = pytest.importorskip("torch")
    TorchBufferRuntime = env.buffer_bridge.TorchBufferRuntime

    placement = SimpleNamespace(type="lpu", index=0)

    def make_inference_sharded(tensor):

        class ShardedInferenceTensor(torch.Tensor):

            @property
            def device(self):
                return placement

            def split_dim(self):
                return 0

            def die_affinity(self):
                return 0

            def is_inference(self):
                return True

        return torch.Tensor._make_subclass(ShardedInferenceTensor, tensor, False)

    backing = torch.arange(32, dtype=torch.float32)
    # Two slices of the same underlying storage without _base (modeling torch.inference_mode()).
    view_a = make_inference_sharded(backing[0:12])
    view_b = make_inference_sharded(backing[12:24])
    assert view_a._base is None and view_b._base is None
    assert view_a.storage_offset() == 0 and view_b.storage_offset() == 12

    # Unzip returns full backing shards whose shape disagrees with the sliced view.
    piece0 = _native_placed_tensor(backing[:16])
    piece1 = _native_placed_tensor(backing[16:])
    monkeypatch.setattr(torch.ops.lpu, "unzip_double_die_tensor", lambda _: [piece0, piece1], raising=False)

    runtime = TorchBufferRuntime.__new__(TorchBufferRuntime)
    runtime.torch = torch

    desc_a = runtime.describe(view_a)
    desc_b = runtime.describe(view_b)
    assert desc_a.detached_view and desc_b.detached_view
    assert desc_a.materialize and desc_b.materialize
    assert desc_a.offset_bytes == 0 and desc_b.offset_bytes == 0
    assert desc_a.storage_key != desc_b.storage_key
    assert runtime.borrow_local(desc_a, 0, 4, 0) is None

    # Local shard planner must never treat a detached inference view as a local root.
    probe_pkg = "_evas_local_shards_detached_test"
    probe_mod = ModuleType(probe_pkg)
    probe_mod.__path__ = [str(BACKEND_ROOT)]
    monkeypatch.setitem(sys.modules, probe_pkg, probe_mod)
    monkeypatch.setitem(sys.modules, probe_pkg + ".buffer_bridge", env.buffer_bridge)
    local_mod = importlib.import_module(probe_pkg + ".local_shards")
    try:
        assert not local_mod._is_local_root(desc_a)
    finally:
        for name in list(sys.modules):
            if name == probe_pkg or name.startswith(probe_pkg + "."):
                sys.modules.pop(name, None)

    # Two read-only overlapping detached views of the same backing storage are allowed.
    ro_plan = env.buffer_bridge.AutoBufferPlan(
        {0: "*fp32", 1: "*fp32"},
        [view_a, view_b],
        dict(supported=True, roles=["r", "r"]),
        runtime,
    )
    assert len(ro_plan.groups) == 2

    # Identical detached view passed twice shares one staging group even when written.
    same_plan = env.buffer_bridge.AutoBufferPlan(
        {0: "*fp32", 1: "*fp32"},
        [view_b, view_b],
        dict(supported=True, roles=["r", "w"]),
        runtime,
    )
    assert len(same_plan.groups) == 1

    # Distinct detached views sharing physical storage must fail closed when either is written.
    with pytest.raises(ValueError, match="overlapping allocations"):
        env.buffer_bridge.AutoBufferPlan(
            {0: "*fp32", 1: "*fp32"},
            [view_a, view_b],
            dict(supported=True, roles=["r", "w"]),
            runtime,
        )


@pytest.mark.parametrize("shape,split", [((1, 8), 0), ((4, 1, 2), 1), ((2, 4, 1), 2)])
def test_borrow_local_singleton_split_binds_die0_pointer_without_unzip_or_flat_view(env, monkeypatch, shape, split):
    torch = pytest.importorskip("torch")
    runtime = env.buffer_bridge.TorchBufferRuntime.__new__(env.buffer_bridge.TorchBufferRuntime)
    runtime.torch = SimpleNamespace(ops=SimpleNamespace(lpu=SimpleNamespace(
        unzip_double_die_tensor=lambda _: pytest.fail("singleton split must not unzip"))))
    monkeypatch.setattr(runtime, "flat_view", lambda *_: pytest.fail("singleton borrow must not flatten the root"))
    root = torch.arange(8, dtype=torch.float32).reshape(shape)
    descriptor = env.buffer_bridge.BufferDescriptor(
        tensor=root,
        root=root,
        device=torch.device("cpu"),
        dtype=torch.float32,
        shape=tuple(root.shape),
        strides=tuple(root.stride()),
        itemsize=4,
        offset_bytes=0,
        root_bytes=32,
        storage_key=(0, ((root.data_ptr(), 32), )),
        physical_ranges=((root.data_ptr(), root.data_ptr() + 32), ),
        split_dim=split,
        affinity=0,
        pieces=(root, ),
        detached_view=False,
    )
    for begin, end in [(0, 8), (4, 8), (7, 8)]:
        pointer = runtime.borrow_local(descriptor, begin, end, 0)
        assert isinstance(pointer, env.buffer_bridge.BoundPointer)
        assert pointer.descriptor is descriptor
        assert pointer.data_ptr() == root.data_ptr() + begin * root.element_size()
    assert runtime.borrow_local(descriptor, 7, 9, 0) is None
    assert runtime.borrow_local(descriptor, 0, 4, 1) is None
    unverified = replace(descriptor, pieces=())
    assert runtime.borrow_local(unverified, 0, 8, 0) is None
    assert runtime.borrow_local(unverified, 0, 8, 1) is None


def test_borrow_local_singleton_uses_root_element_size_and_requires_zero_offset(env, monkeypatch):
    torch = pytest.importorskip("torch")
    runtime = env.buffer_bridge.TorchBufferRuntime.__new__(env.buffer_bridge.TorchBufferRuntime)
    runtime.torch = SimpleNamespace(ops=SimpleNamespace(lpu=SimpleNamespace(
        unzip_double_die_tensor=lambda _: pytest.fail("singleton split must not unzip"))))
    monkeypatch.setattr(runtime, "flat_view", lambda *_: pytest.fail("singleton borrow must not flatten the root"))

    def make_descriptor(root, itemsize, pieces=None):
        root_bytes = root.numel() * root.element_size()
        return env.buffer_bridge.BufferDescriptor(
            tensor=root,
            root=root,
            device=torch.device("cpu"),
            dtype=torch.float32,
            shape=tuple(root.shape),
            strides=tuple(root.stride()),
            itemsize=itemsize,
            offset_bytes=0,
            root_bytes=root_bytes,
            storage_key=(0, ((root.data_ptr(), root_bytes), )),
            physical_ranges=((root.data_ptr(), root.data_ptr() + root_bytes), ),
            split_dim=0,
            affinity=0,
            pieces=(root, ) if pieces is None else pieces,
            detached_view=False,
        )

    root = torch.arange(8, dtype=torch.int16).reshape(1, 8)
    pointer = runtime.borrow_local(make_descriptor(root, itemsize=4), 3, 7, 0)
    assert isinstance(pointer, env.buffer_bridge.BoundPointer)
    assert pointer.data_ptr() == root.data_ptr() + 3 * root.element_size()
    assert pointer.element_size() == 4

    sliced = torch.arange(16, dtype=torch.float32)[4:12].reshape(1, 8)
    assert sliced.storage_offset() == 4
    assert runtime.borrow_local(make_descriptor(sliced, itemsize=4), 0, 8, 0) is None

    contiguous = torch.arange(8, dtype=torch.float32).reshape(1, 8)
    assert runtime.borrow_local(make_descriptor(contiguous, itemsize=4, pieces=()), 0, 8, 0) is None


@pytest.mark.parametrize("shape,split", [((1, 16), 0), ((1, 4, 2, 2), 0), ((4, 1, 4), 1), ((4, 4, 1), 2)])
@pytest.mark.parametrize("step", [1, 2, 3])
def test_singleton_local_copy_preserves_split_axis_and_store_holes(env, monkeypatch, shape, split, step):
    torch = pytest.importorskip("torch")
    runtime = env.buffer_bridge.TorchBufferRuntime.__new__(env.buffer_bridge.TorchBufferRuntime)
    runtime.torch = torch
    root = torch.arange(16).to(torch.complex64).view(shape)
    descriptor = SimpleNamespace(root=root, split_dim=split, pieces=(root, ))
    temporary = torch.empty(8, dtype=root.dtype)

    # Model placement by allocation so the real complex copy dispatch sees the
    # root's split axis even after slicing. A flattened view would attempt unzip.
    def placement(tensor):
        if tensor.untyped_storage().data_ptr() == root.data_ptr():
            return split, 0
        return -1, 1

    monkeypatch.setattr(env.buffer_bridge, "_placement", placement)
    expected = root.flatten().clone()
    source, target = runtime.local_copy_views(descriptor, 8, temporary)
    assert source.shape == target.shape and source.shape[split] == 1
    runtime.copy(target, source)
    assert torch.equal(temporary, expected[8:])

    # Write a subrange of the owned window, with a nonzero temporary offset.
    temporary.neg_()
    target, source = runtime.local_copy_views(descriptor, 9, temporary[1:], step)
    assert target.shape == source.shape and target.shape[split] == 1
    runtime.copy(target, source)
    expected[9::step].neg_()
    assert torch.equal(root.flatten(), expected)


def test_borrow_local_cross_die_only_during_graph_capture(env, monkeypatch):
    """Complete single-die buffers borrow cross-die during LPU graph capture only."""
    torch = pytest.importorskip("torch")
    TorchBufferRuntime = env.buffer_bridge.TorchBufferRuntime

    capturing = {"value": False}
    monkeypatch.setattr(
        torch,
        "lpu",
        SimpleNamespace(is_current_stream_capturing=lambda: capturing["value"]),
        raising=False,
    )

    runtime = TorchBufferRuntime.__new__(TorchBufferRuntime)
    runtime.torch = torch

    root = torch.arange(16, dtype=torch.float32)
    desc = env.buffer_bridge.BufferDescriptor(
        tensor=root,
        root=root,
        device=torch.device("cpu"),
        dtype=torch.float32,
        shape=(16, ),
        strides=(1, ),
        itemsize=4,
        offset_bytes=0,
        root_bytes=64,
        storage_key=(0, ((root.data_ptr(), 64), )),
        physical_ranges=((root.data_ptr(), root.data_ptr() + 64), ),
        split_dim=-1,
        affinity=0,
        pieces=(root, ),
        detached_view=False,
    )
    detached_desc = env.buffer_bridge.BufferDescriptor(
        tensor=root,
        root=root,
        device=torch.device("cpu"),
        dtype=torch.float32,
        shape=(16, ),
        strides=(1, ),
        itemsize=4,
        offset_bytes=0,
        root_bytes=64,
        storage_key=(0, "detached"),
        physical_ranges=((root.data_ptr(), root.data_ptr() + 64), ),
        split_dim=-1,
        affinity=0,
        pieces=(),
        detached_view=True,
    )

    # Non-capturing: same die borrows, cross-die returns None.
    assert runtime.borrow_local(desc, 0, 8, 0) is not None
    assert runtime.borrow_local(desc, 8, 16, 1) is None

    # During capture: cross-die borrows complete single-die buffer directly,
    # while detached views remain non-borrowable.
    capturing["value"] = True
    borrowed = runtime.borrow_local(desc, 8, 16, 1)
    assert borrowed is not None
    assert borrowed.tolist() == list(range(8, 16))
    assert runtime.borrow_local(detached_desc, 8, 16, 1) is None
