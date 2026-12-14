# flagtree tle
"""Frontend unit tests for tle.gpu.gcu.mesh_shared."""

from types import SimpleNamespace

import pytest
import triton
import triton.language as tl
import triton.experimental.tle as tle
from triton._filecheck import run_parser
from triton.backends.compiler import GPUTarget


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


@triton.jit
def _mesh_shared_frontend_kernel():
    buf = tle.gpu.alloc([16], tl.float32, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    tle.gpu.gcu.mesh_shared(buf)


@pytest.mark.skip_if_tle_unsupported("gpu.alloc", "gpu.gcu.mesh_shared")
@pytest.mark.parametrize("common_ir", [False, True])
def test_mesh_shared_frontend_ir(monkeypatch, common_ir):
    from triton.experimental.tle.language.gpu import semantic as gpu_semantic

    monkeypatch.setattr(gpu_semantic, "COMMON_IR_ENABLED", common_ir)
    module = run_parser(_mesh_shared_frontend_kernel, target=GPUTarget("gcu", "gcu400", 64))
    ir = module.str_nodebug()
    if common_ir:
        assert "tile.alloc" in ir
        assert "ttg.local_alloc" not in ir
    else:
        assert "ttg.local_alloc" in ir
        assert "tile.alloc" not in ir
    alloc_line = next(line for line in ir.splitlines() if "gcu_tle.mesh_shared" in line)
    assert "gcu_tle.mesh_shared = true" in alloc_line
