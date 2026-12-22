# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Standalone tests for the production readonly_data.py.

Requires only Python 3.10+ and pytest. Load this file's subject directly without
importing Triton, the buffer bridge, launcher, NumPy, torch-lpu or an SDK. The
standard-library runtime simulates one-dimensional FP32 tensors and queued copies;
these tests verify the cache contract, not SDK or hardware numerical correctness.
"""

import importlib.util
import sys
from types import SimpleNamespace

import pytest
from evas_test_support import BACKEND_ROOT
from evas_test_support.buffer_runtime import Device, Runtime, Tensor


@pytest.fixture
def env(monkeypatch):
    path = BACKEND_ROOT / "readonly_data.py"
    spec = importlib.util.spec_from_file_location("_evas_readonly_data_test", path)
    readonly_data = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, readonly_data)
    spec.loader.exec_module(readonly_data)
    runtime = Runtime()
    monkeypatch.setattr(Tensor, "runtime", runtime)
    monkeypatch.setitem(sys.modules, "torch", runtime.torch)
    monkeypatch.delenv("EVAS_SDK_ROOT", raising=False)
    yield SimpleNamespace(readonly_data=readonly_data, runtime=runtime)
    assert not readonly_data._quarantined
    assert not runtime.pending


def test_unknown_inputs_are_not_registered_or_copied(env):
    weight = Tensor(range(4), split=0)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=32)
    assert cache.acquire(weight) is None
    with cache.activate():
        assert env.readonly_data.prepared_replicas(weight) is None
        assert env.readonly_data.prepared_replicas(None) is None
    assert not cache.registered_tensors
    assert not env.runtime.allocations and not env.runtime.copies and not env.runtime.waits
    cache.close()


def test_unknown_cpu_views_do_not_enter_lpu_base_traversal(env, monkeypatch):
    root = Tensor(range(4), device=Device(type="cpu"))
    view = root[:]

    def unexpected_placement_query():
        pytest.fail("CPU tensor triggered an LPU placement query")

    monkeypatch.setattr(root, "split_dim", unexpected_placement_query)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=0)
    assert cache.acquire(view) is None
    cache.invalidate(view)
    assert not env.runtime.allocations and not env.runtime.copies and not env.runtime.waits
    cache.close()


@pytest.mark.parametrize("placement", ["die0", "die1", "split"])
def test_registered_views_share_root_replicas_and_preserve_offsets(env, placement):
    root = Tensor(range(8), split=0 if placement == "split" else -1, die=int(placement == "die1"))
    view, sibling = root[2:6], root[3:5]
    copies = 2 if placement == "split" else 1
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=copies * 32).register(view, immutable=True)
    assert cache.registered_tensors == (root, )
    ready = cache.acquire(view)
    assert [replica.logical() for replica in ready] == [list(range(2, 6))] * 2
    assert all(replica.shape == view.shape and replica.stride() == view.stride() for replica in ready)
    before = (len(env.runtime.allocations), len(env.runtime.copies), len(env.runtime.waits))
    cache.register(root, immutable=True).register(sibling, immutable=True)
    full = cache.acquire(root)
    other = cache.acquire(sibling)
    assert [replica.logical() for replica in other] == [list(range(3, 5))] * 2
    for die in (0, 1):
        assert ready[die].data_ptr() == full[die].data_ptr() + 8
        assert other[die].data_ptr() == full[die].data_ptr() + 12
        assert ready[die].storage_offset() == 2
    assert before == (copies, copies, 2 + int(placement == "split"))
    assert before == (len(env.runtime.allocations), len(env.runtime.copies), len(env.runtime.waits))
    assert cache.stats["resident_bytes"] == copies * 32
    assert cache.stats["tensors"] == 1
    cache.close()


def test_invalidating_a_view_unregisters_all_related_views_and_frees_the_budget(env):
    root = Tensor(range(8), split=0)
    view, sibling = root[2:6], root[3:5]
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64)
    cache.prepare(view, immutable=True)
    cache.invalidate(sibling)
    assert cache.stats["resident_bytes"] == cache.stats["tensors"] == 0
    assert all(cache.acquire(tensor) is None for tensor in (root, view, sibling))
    root.assign(range(10, 18))
    cache.register(sibling, immutable=True)
    assert [replica.logical() for replica in cache.acquire(view)] == [list(range(12, 16))] * 2
    cache.close()


def test_root_mutation_is_detected_when_acquiring_a_sibling_view(env):
    root = Tensor(range(8), split=0)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64)
    cache.prepare(root[2:6], immutable=True)
    root.assign(range(10, 18))
    before = (len(env.runtime.allocations), len(env.runtime.copies), len(env.runtime.waits))
    with pytest.raises(RuntimeError, match="changed"):
        cache.acquire(root[3:5])
    assert before == (len(env.runtime.allocations), len(env.runtime.copies), len(env.runtime.waits))
    cache.close()


def test_common_base_on_a_different_device_is_not_merged(env):
    root = Tensor(range(4))
    foreign = Tensor(root, base=root, device=Device(index=1))
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=32)
    cache.register(root, immutable=True).register(foreign, immutable=True)
    assert cache.stats["tensors"] == 2
    assert cache.acquire(root, dies=(0, ))[0] is root
    assert cache.acquire(foreign, dies=(0, ))[0] is foreign
    cache.close()


def test_complete_buffers_on_different_dies_are_not_merged(env):
    root = Tensor(range(4))
    other = Tensor(root, base=root, die=1)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=0)
    cache.register(root, immutable=True).register(other, immutable=True)
    assert cache.stats["tensors"] == 2
    assert cache.acquire(root, dies=(0, ))[0] is root
    assert cache.acquire(other, dies=(1, ))[0] is other
    assert not env.runtime.copies
    cache.close()


@pytest.mark.parametrize("attribute,value", [("dtype", "int32"), ("is_neg", lambda: True), ("is_conj", lambda: True)])
def test_different_logical_interpretations_of_storage_are_not_merged(env, monkeypatch, attribute, value):
    root = Tensor(range(4))
    other = Tensor(root, base=root)
    monkeypatch.setattr(other, attribute, value)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=0)
    cache.register(root, immutable=True).register(other, immutable=True)
    assert cache.stats["tensors"] == 2
    assert cache.acquire(root, dies=(0, ))[0] is root
    assert cache.acquire(other, dies=(0, ))[0] is other
    assert not env.runtime.copies
    cache.close()


def test_independent_aliases_are_not_merged_by_address_alone(env):
    root = Tensor(range(4))
    alias = Tensor(root)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=32)
    cache.register(root, immutable=True).register(alias, immutable=True)
    assert cache.stats["tensors"] == 2
    ready = cache.acquire(root, dies=(1, ))[0]
    other = cache.acquire(alias, dies=(1, ))[0]
    assert ready is not other
    assert ready.logical() == other.logical() == root.logical()
    assert len(env.runtime.copies) == 2
    cache.close()


def test_unrelated_base_link_is_not_used_to_choose_the_copy_source(env, monkeypatch):
    root, unrelated = Tensor(range(4)), Tensor(range(10, 14))
    storage = unrelated.untyped_storage()
    unrelated._base = root
    monkeypatch.setattr(unrelated, "untyped_storage", lambda: storage)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=16)
    cache.register(root, immutable=True).register(unrelated, immutable=True)
    assert cache.stats["tensors"] == 2
    assert cache.acquire(unrelated, dies=(1, ))[0].logical() == list(range(10, 14))
    cache.close()


def test_noncontiguous_alias_cannot_use_a_registered_root(env):
    root = Tensor(range(8))
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=32).register(root, immutable=True)
    with pytest.raises(ValueError, match="contiguous LPU tensor"):
        cache.acquire(root[::2])
    assert not env.runtime.allocations and not env.runtime.copies and not env.runtime.waits
    cache.close()


def test_mutation_requires_invalidation_and_releases_the_replica_budget(env):
    weight = Tensor(range(4), split=0)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=32)
    cache.prepare(weight, immutable=True)
    weight.assign(range(10, 14))
    before = (len(env.runtime.allocations), len(env.runtime.copies), len(env.runtime.waits))
    with pytest.raises(RuntimeError, match="changed"):
        cache.acquire(weight)
    assert before == (len(env.runtime.allocations), len(env.runtime.copies), len(env.runtime.waits))
    cache.invalidate(weight)
    assert cache.stats["resident_bytes"] == 0
    assert cache.acquire(weight) is None
    cache.register(weight, immutable=True)
    assert [replica.logical() for replica in cache.acquire(weight)] == [list(range(10, 14))] * 2
    assert cache.stats["resident_bytes"] == 32
    cache.close()


def test_replica_budget_rejection_precedes_allocation_and_preserves_ready_data(env):
    weight = Tensor(range(4), split=0)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=16).register(weight, immutable=True)
    with pytest.raises(MemoryError):
        cache.acquire(weight)
    assert not env.runtime.allocations and not env.runtime.copies and not env.runtime.waits
    ready = cache.acquire(weight, dies=(0, ))[0]
    before = (len(env.runtime.allocations), len(env.runtime.copies), len(env.runtime.waits))
    with pytest.raises(MemoryError):
        cache.acquire(weight)
    assert before == (len(env.runtime.allocations), len(env.runtime.copies), len(env.runtime.waits))
    assert cache.acquire(weight, dies=(0, ))[0] is ready
    cache.close()


def test_wrong_allocator_placement_is_rejected_before_copy(env, monkeypatch):
    weight = Tensor(range(4))
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=16)

    def wrong_die(shape, *, dtype, device, split_dim, die_affinity):
        return env.runtime.empty(shape, dtype=dtype, device=device, split_dim=split_dim, die_affinity=0)

    monkeypatch.setattr(env.runtime.torch.ops.lpu, "empty_with_format", wrong_die)
    with pytest.raises(RuntimeError, match="complete die-local replica"):
        cache.prepare(weight, immutable=True, dies=(1, ))
    assert not env.runtime.copies
    assert not cache.registered_tensors and cache.stats["resident_bytes"] == 0
    cache.close()


def test_source_changed_during_preparation_is_not_published(env, monkeypatch):
    weight = Tensor(range(4), split=0)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=32)

    def complete_then_mutate(device):
        env.runtime.synchronize(device)
        if len(env.runtime.waits) == 2:
            weight.assign(range(10, 14))

    monkeypatch.setattr(env.runtime.torch.lpu, "synchronize", complete_then_mutate)
    with pytest.raises(RuntimeError, match="changed"):
        cache.prepare(weight, immutable=True)
    assert not env.runtime.pending
    assert not cache.registered_tensors and cache.stats["resident_bytes"] == 0
    cache.close()


@pytest.mark.parametrize("placement", ["die0", "die1", "split"])
@pytest.mark.parametrize("dies", [(0, ), (1, ), (1, 0)])
def test_readonly_replica_cost_and_hot_reuse(env, placement, dies):
    weight = Tensor(range(4), split=0 if placement == "split" else -1, die=int(placement == "die1"))
    copies = {
        "die0": {(0, ): 0, (1, ): 1, (1, 0): 1},
        "die1": {(0, ): 1, (1, ): 0, (1, 0): 1},
        "split": {(0, ): 1, (1, ): 1, (1, 0): 2},
    }[placement][dies]
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=copies * 16)
    cache.register(weight, immutable=True)
    assert not env.runtime.allocations and not env.runtime.copies and not env.runtime.waits
    ready = cache.acquire(weight, dies=iter(dies))
    assert [replica.logical() for replica in ready] == [weight.logical()] * len(dies)
    assert [replica.die_affinity() for replica in ready] == list(dies)
    assert all(replica.split_dim() == -1 for replica in ready)
    assert len(env.runtime.allocations) == len(env.runtime.copies) == copies
    assert len(env.runtime.waits) == 1 + int(copies > 0) + int(placement == "split" and len(dies) > 1)
    assert not env.runtime.pending
    for die, replica in zip(dies, ready):
        if placement == f"die{die}":
            assert replica is weight
    before = (len(env.runtime.allocations), len(env.runtime.copies), len(env.runtime.waits))
    cache.prepare(weight, immutable=True, dies=dies)
    assert all(old is new for old, new in zip(ready, cache.acquire(weight, dies=dies)))
    assert before == (len(env.runtime.allocations), len(env.runtime.copies), len(env.runtime.waits))
    assert cache.stats["resident_bytes"] == copies * 16
    cache.close()


def test_borrowed_replica_waits_for_its_existing_producer(env):
    source, weight = Tensor(range(4)), Tensor([-1] * 4, die=1, inference=True)
    weight.copy_(source)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=0)
    cache.prepare(weight, immutable=True, dies=(1, ))
    assert weight.logical() == source.logical()
    assert not env.runtime.pending and not env.runtime.allocations
    assert len(env.runtime.copies) == len(env.runtime.waits) == 1
    assert cache.acquire(weight, dies=(1, ))[0] is weight
    assert len(env.runtime.waits) == 1
    cache.close()


def test_failed_replica_expansion_preserves_the_ready_die(env):
    weight = Tensor(range(4), split=0)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=32)
    cache.prepare(weight, immutable=True, dies=(0, ))
    ready = cache.acquire(weight, dies=(0, ))[0]
    stats = cache.stats
    env.runtime.fail_copy = 2
    with pytest.raises(RuntimeError, match="copy failure"):
        cache.prepare(weight, immutable=True, dies=(0, 1))
    assert not env.runtime.pending and cache.stats == stats
    assert cache.acquire(weight, dies=(0, ))[0] is ready
    env.runtime.fail_copy = None
    result = cache.acquire(weight)
    assert result[0] is ready and result[1].logical() == weight.logical()
    assert cache.stats["copies"] == 2
    assert sum(target is ready for target, _ in env.runtime.copies) == 1
    cache.close()


def test_inference_inputs_need_explicit_immutable_promise(env):
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64)
    weight = Tensor(range(4), split=0, inference=True)
    with pytest.raises(ValueError, match="immutable=True"):
        cache.register(weight)
    cache.register(weight, immutable=True)
    cache.acquire(weight)
    assert cache.stats["copies"] == 2
    cache.close()


def test_copy_failure_is_drained_and_does_not_publish_ready_data(env):
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64)
    env.runtime.fail_copy = 2
    with pytest.raises(RuntimeError, match="copy failure"):
        cache.prepare(Tensor(range(4), split=0), immutable=True)
    assert not env.runtime.pending
    assert cache.stats["resident_bytes"] == cache.stats["tensors"] == 0
    cache.close()


def test_unknown_dma_completion_retains_storage_until_explicit_recovery(env):
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64)
    weight = Tensor(range(4), split=0)
    # Wait 1 drains producer, wait 2 drains die-0 split copy, wait 3 finishes die-1 copy.
    env.runtime.fail_sync = 3
    with pytest.raises(RuntimeError, match="completion failure"):
        cache.prepare(weight, immutable=True)
    assert len(env.readonly_data._quarantined) == 1 and env.runtime.pending
    with pytest.raises(RuntimeError, match="Recover pending"):
        cache.prepare(weight, immutable=True)
    cache.close()
    assert env.readonly_data._quarantined
    env.runtime.fail_sync = True
    with pytest.raises(RuntimeError, match="completion failure"):
        env.readonly_data.recover_pending_copies()
    assert env.readonly_data._quarantined and env.runtime.pending
    env.runtime.fail_sync = None
    env.readonly_data.recover_pending_copies()
    assert not env.readonly_data._quarantined and not env.runtime.pending


def test_context_restores_parent_and_no_cache_is_a_valid_fallback(env):
    weight = Tensor(range(4), split=0)
    parent = env.readonly_data.ReadonlyDataCache(max_bytes=64).register(weight, immutable=True)
    child = env.readonly_data.ReadonlyDataCache(max_bytes=0)
    with parent.activate():
        with pytest.raises(RuntimeError, match="scope"), child.activate():
            assert env.readonly_data.prepared_replicas(weight) is None
            raise RuntimeError("scope")
        assert env.readonly_data.prepared_replicas(weight) is not None
    assert env.readonly_data.prepared_replicas(weight) is None
    parent.close()
    child.close()


def test_logically_contiguous_sharded_tensor_is_accepted(env, monkeypatch):
    weight = Tensor(range(8), split=0)
    monkeypatch.setattr(weight, "is_contiguous", lambda: False)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64)
    cache.prepare(weight, immutable=True)
    ready = cache.acquire(weight)
    assert [replica.logical() for replica in ready] == [list(range(8))] * 2
    assert cache.stats["copies"] == 2
    cache.close()


def test_complex_replica_uses_wordwise_copy(env, monkeypatch):
    copied_words = []

    class WordView:

        def __init__(self, target, start=0, length=None):
            self.target = target
            self.start = start
            self.length = length

        def copy_(self, source, non_blocking=False):
            copied_words.append((self.start, self.length, source.target.logical()))

    class Piece:

        def __init__(self, values):
            self._values = list(values)
            self.shape = (len(values), )

        def logical(self):
            return list(self._values)

        def view(self, dtype):
            assert dtype == "int32"
            return WordView(self)

    class ComplexReplica(Tensor):

        def narrow(self, dim, start, length):
            assert dim == 0
            return SimpleNamespace(view=lambda dt: WordView(self, start, length))

        def copy_(self, source):
            pytest.fail("complex replica must use word-wise copy instead of raw copy_")

    weight = Tensor(range(4), split=0)
    weight.dtype = "complex64"
    monkeypatch.setattr(env.runtime.torch, "complex64", "complex64", raising=False)
    monkeypatch.setattr(env.runtime.torch, "complex32", "complex32", raising=False)
    monkeypatch.setattr(env.runtime.torch, "int32", "int32", raising=False)
    monkeypatch.setattr(env.runtime.torch.ops.lpu, "unzip_double_die_tensor",
                        lambda src: [Piece([0, 1]), Piece([2, 3])], raising=False)

    def alloc_complex(shape, *, dtype, device, split_dim, die_affinity):
        replica = ComplexReplica([0] * shape[0], device=device, split=-1, die=die_affinity)
        replica.dtype = dtype
        return replica

    monkeypatch.setattr(env.runtime.torch.ops.lpu, "empty_with_format", alloc_complex)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64)
    cache.prepare(weight, immutable=True, dies=(0, ))
    assert copied_words == [(0, 2, [0, 1]), (2, 2, [2, 3])]
    cache.close()


def test_logically_contiguous_base_chain_shares_root_and_rejects_strided(env, monkeypatch):
    root = Tensor(range(8), split=0)
    view = root[2:6]
    monkeypatch.setattr(root, "is_contiguous", lambda: False)
    monkeypatch.setattr(view, "is_contiguous", lambda: False)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=64)
    cache.register(view, immutable=True)
    assert cache.registered_tensors == (root, )
    ready = cache.acquire(view)
    assert [replica.logical() for replica in ready] == [list(range(2, 6))] * 2
    assert cache.stats["copies"] == 2
    # Truly non-contiguous strided views are still rejected even with logical check.
    with pytest.raises(ValueError, match="contiguous LPU tensor"):
        cache.register(root[::2], immutable=True)
    cache.close()


def test_complex32_wordwise_copy_and_singleton_split_fallback(env, monkeypatch):
    word_copies = []
    native_copies = []

    class FlatWordView:

        def __init__(self, label):
            self.label = label

        def copy_(self, source, non_blocking=False):
            word_copies.append((self.label, source.label))

    class ComplexTensor(Tensor):

        def reshape(self, *shape):
            assert shape == (-1, )
            return SimpleNamespace(view=lambda dt: FlatWordView((self.die_affinity(), dt)))

        def copy_(self, source):
            native_copies.append((self.shape, source.shape))

    monkeypatch.setattr(env.runtime.torch, "complex32", "complex32", raising=False)
    monkeypatch.setattr(env.runtime.torch, "complex64", "complex64", raising=False)
    monkeypatch.setattr(env.runtime.torch, "int16", "int16", raising=False)
    monkeypatch.setattr(env.runtime.torch, "int32", "int32", raising=False)
    monkeypatch.setattr(
        env.runtime.torch.ops.lpu,
        "unzip_double_die_tensor",
        lambda _: pytest.fail("singleton split or non-split must not call unzip_double_die_tensor"),
        raising=False,
    )

    def alloc_complex(shape, *, dtype, device, split_dim, die_affinity):
        replica = ComplexTensor([0] * shape[0], device=device, split=-1, die=die_affinity)
        replica.dtype = dtype
        return replica

    monkeypatch.setattr(env.runtime.torch.ops.lpu, "empty_with_format", alloc_complex)

    # Non-split complex32 transfers via flat int16 view.
    c32 = ComplexTensor(range(4), die=0)
    c32.dtype = "complex32"
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=128)
    cache.prepare(c32, immutable=True, dies=(1, ))
    assert word_copies == [((1, "int16"), (0, "int16"))]
    assert not native_copies

    # Singleton split complex64 falls back to native copy_ instead of unzipping.
    singleton = ComplexTensor([7], split=0)
    singleton.dtype = "complex64"
    cache.prepare(singleton, immutable=True, dies=(0, ))
    assert native_copies == [((1, ), (1, ))]
    cache.close()


def test_split_source_multidie_prepare_synchronizes_between_copies(env, monkeypatch):
    weight = Tensor(range(8), split=0)
    pending_at_copy = []
    original_copy = Tensor.copy_

    def observed_copy(self, source, non_blocking=False):
        pending_at_copy.append(len(env.runtime.pending))
        return original_copy(self, source, non_blocking=non_blocking)

    monkeypatch.setattr(Tensor, "copy_", observed_copy)
    cache = env.readonly_data.ReadonlyDataCache(max_bytes=128)
    cache.prepare(weight, immutable=True, dies=(0, 1))
    # Each split -> single-die copy must start with no previous split copy in flight.
    assert pending_at_copy == [0, 0]
    cache.close()
