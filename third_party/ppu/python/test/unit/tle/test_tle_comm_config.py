# Copyright 2025-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Unit tests for the shared dev_comm configuration contract.

No multi-GPU hardware or FlagCX communicator is required: the flagcx/device
globals of ``communication`` are replaced with recording fakes.
"""

import types

import pytest

pytest.importorskip("triton")

from triton.experimental.tle.language import communication as comm

_DEFAULTS = {
    "barrier_count": 8,
    "intra_barrier_count": 8,
    "inter_barrier_count": 8,
    "inter_signal_count": 16,
    "inter_counter_count": 8,
}

_NODE_TRANSFER_ONLY = {
    "barrier_count": 0,
    "intra_barrier_count": 0,
    "inter_barrier_count": 0,
    "inter_signal_count": 0,
    "inter_counter_count": 1,
}


class _FakeRequirements:

    def __init__(self):
        self.intraMulticast = None
        self.barrierCount = None
        self.intraBarrierCount = None
        self.interBarrierCount = None
        self.intraLLA2ABlockCount = None
        self.intraLLA2ASlotCount = None
        self.interForceEnable = None
        self.interContextCount = None
        self.interSignalCount = None
        self.interCounterCount = None


class _FakePtr:

    def __init__(self, value):
        self.value = value


class _FakeFlagcx:

    def __init__(self):
        self.window_registrations = 0
        self.dev_comm_creations = 0
        self.dev_mem_creations = 0
        self.requests = []
        self.fail_dev_comm = False

    def flagcxCommWindowRegister(self, comm, ptr, size, flags=0):
        self.window_registrations += 1
        return object()

    def flagcxDevCommCreate(self, comm, reqs):
        if self.fail_dev_comm:
            raise RuntimeError("dev_comm creation failed")
        self.dev_comm_creations += 1
        self.requests.append(reqs)
        return object()

    def flagcxDevCommGetDevicePtr(self, dev_comm):
        return _FakePtr(0x1000)

    def flagcxDevMemCreate(self, comm, ptr, size, win):
        self.dev_mem_creations += 1
        return object()

    def flagcxDevMemGetDevicePtr(self, dev_mem):
        return _FakePtr(0x2000)

    def flagcxDevMemFreeDevicePtr(self, dev_mem):
        pass

    def flagcxDevCommFreeDevicePtr(self, dev_comm):
        pass

    def flagcxDevMemDestroy(self, comm, dev_mem):
        pass

    def flagcxDevCommDestroy(self, comm, dev_comm):
        pass

    def flagcxCommWindowDeregister(self, comm, win):
        pass

    def flagcxCommDestroy(self, comm):
        pass


class _FakeTensor:

    def data_ptr(self):
        return 0x2000

    def numel(self):
        return 16

    def element_size(self):
        return 4


class _FakeDeviceModule:

    @staticmethod
    def synchronize():
        pass


class _FakeBackendAdapter:
    device_module = _FakeDeviceModule()
    window_registration_flags = 0


class _FakeRtContext:

    def __init__(self, mem_ptr, comm_ptr):
        self.mem_ptr = mem_ptr
        self.comm_ptr = comm_ptr


@pytest.fixture
def fake(monkeypatch):
    flagcx = _FakeFlagcx()
    monkeypatch.setattr(comm, "flagcx", flagcx)
    monkeypatch.setattr(comm, "comm", object())
    monkeypatch.setattr(comm, "rank", 0)
    monkeypatch.setattr(comm, "dev_comm", None)
    monkeypatch.setattr(comm, "dev_comm_dptr", None)
    monkeypatch.setattr(comm, "_dist_resources", [])
    monkeypatch.setattr(comm, "_dev_comm_config", None)
    monkeypatch.setattr(comm, "_is_xpu", False)
    monkeypatch.setattr(comm, "_runtime", None)
    monkeypatch.setattr(comm, "backend_adapter", _FakeBackendAdapter())
    monkeypatch.setattr(comm, "flagcxDevCommRequirements", _FakeRequirements)
    monkeypatch.setattr(comm, "dist", types.SimpleNamespace(barrier=lambda: None, destroy_process_group=lambda: None))

    import triton.runtime
    monkeypatch.setattr(triton.runtime, "DistributedRtContext", _FakeRtContext)
    return flagcx


def _create(**kwargs):
    return comm.create_dist_tensor(_FakeTensor(), **kwargs)


def test_first_default_config(fake):
    _create()
    assert fake.dev_comm_creations == 1
    assert comm._dev_comm_config == _DEFAULTS
    reqs = fake.requests[0]
    assert reqs.barrierCount == 8
    assert reqs.intraBarrierCount == 8
    assert reqs.interBarrierCount == 8
    assert reqs.interSignalCount == 16
    assert reqs.interCounterCount == 8


def test_first_custom_config_is_recorded(fake):
    _create(**_NODE_TRANSFER_ONLY)
    assert comm._dev_comm_config == _NODE_TRANSFER_ONLY
    reqs = fake.requests[0]
    assert reqs.interSignalCount == 0
    assert reqs.interCounterCount == 1


def test_omitted_options_reuse_node_transfer_only_config(fake):
    # A node-transfer-only communicator is created first; a second buffer is
    # registered the default way and must silently reuse it.
    _create(**_NODE_TRANSFER_ONLY)
    _create()
    assert fake.dev_comm_creations == 1
    assert comm._dev_comm_config == _NODE_TRANSFER_ONLY


def test_explicit_same_values_register_against_existing_comm(fake):
    _create(inter_signal_count=0, inter_counter_count=1)
    _create(inter_signal_count=0, inter_counter_count=1)
    assert fake.dev_comm_creations == 1
    assert fake.dev_mem_creations == 2
    assert comm._dev_comm_config["inter_signal_count"] == 0


def test_explicit_conflict_rejected_before_window_or_resource_change(fake):
    _create(inter_signal_count=0, inter_counter_count=1)
    windows = fake.window_registrations
    mems = fake.dev_mem_creations
    resources = list(comm._dist_resources)
    with pytest.raises(ValueError) as excinfo:
        _create(inter_signal_count=16)
    message = str(excinfo.value)
    assert "inter_signal_count=16" in message
    assert "effective value 0" in message
    assert fake.window_registrations == windows
    assert fake.dev_mem_creations == mems
    assert comm._dist_resources == resources
    assert fake.dev_comm_creations == 1


def test_failed_creation_does_not_record_config(fake):
    fake.fail_dev_comm = True
    with pytest.raises(RuntimeError):
        _create(inter_signal_count=0)
    assert comm._dev_comm_config is None

    fake.fail_dev_comm = False
    _create(inter_signal_count=0, inter_counter_count=1)
    assert comm._dev_comm_config["inter_signal_count"] == 0


def test_cleanup_allows_choosing_a_new_config(fake, monkeypatch):
    monkeypatch.setattr(comm, "enabled", True)
    monkeypatch.setattr(comm, "_init_communicator_", True)
    _create(**_NODE_TRANSFER_ONLY)
    comm.cleanup_communicator()

    assert comm._dev_comm_config is None
    assert comm.dev_comm is None

    # The next buffer is a fresh first registration and may pick defaults.
    _create()
    assert comm._dev_comm_config == _DEFAULTS
    assert fake.dev_comm_creations == 2
