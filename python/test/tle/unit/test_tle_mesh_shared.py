# flagtree tle
"""Frontend unit tests for tle.gpu.gcu.mesh_shared."""

from types import SimpleNamespace

import pytest
import triton.language as tl
import triton.experimental.tle as tle


class _FakeHandle:

    def __init__(self):
        self.attrs = {}

    def set_attr(self, name, value):
        self.attrs[name] = value


class _FakeBuilder:

    def get_bool_attr(self, value):
        return ("bool", value)


def _make_buffer(storage):
    semantic = SimpleNamespace(builder=_FakeBuilder())
    handle = _FakeHandle()
    buffer = tle.language.gpu.buffered_tensor(handle, tl.float32, [16], storage, None, semantic)
    return buffer, semantic


def test_mesh_shared_sets_attribute_on_smem_buffer():
    buffer, semantic = _make_buffer(tle.language.gpu.smem)
    result = tle.language.gpu.gcu.mesh_shared(buffer, _semantic=semantic)
    assert result is buffer
    assert buffer.handle.attrs == {"gcu_tle.mesh_shared": ("bool", True)}


def test_mesh_shared_rejects_non_buffer():
    _, semantic = _make_buffer(tle.language.gpu.smem)
    with pytest.raises(ValueError, match="expects a buffered_tensor"):
        tle.language.gpu.gcu.mesh_shared(object(), _semantic=semantic)


def test_mesh_shared_rejects_tmem_buffer():
    buffer, semantic = _make_buffer(tle.language.gpu.tmem)
    with pytest.raises(ValueError, match="supports only smem"):
        tle.language.gpu.gcu.mesh_shared(buffer, _semantic=semantic)
    assert buffer.handle.attrs == {}
