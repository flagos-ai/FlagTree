from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import triton.experimental.tle as tle
from triton._flagtree_backend import FLAGTREE_BACKEND
from triton.language import int32, pointer_type, tensor, void

pytestmark = pytest.mark.skipif(FLAGTREE_BACKEND != "ascend", reason="requires an Ascend FlagTree build")


def test_ascend_mesh_describes_block_axes_on_the_host():
    topology = {"device": 2, "block": [("block_y", 2), ("block_x", 4)]}
    mesh = tle.device_mesh(topology)
    assert mesh == tle.device_mesh(tle.MeshConfig(device=2, block=topology["block"]))
    assert mesh.shape == (2, 2, 4)
    assert mesh.launch_shape == (2, 4)
    assert mesh.axis_group("block_x").grid_group_shape == (4, )


@pytest.mark.parametrize("operation, mesh_argument, arguments", [
    (tle.shard_id, "mesh", {"axis": "device"}),
    (tle.remote, "scope", {"tensor": None, "shard_id": 0}),
    (tle.distributed_barrier, "mesh", {}),
])
@pytest.mark.parametrize("topology, selection", [
    pytest.param({"block": [("block_x", 4)]}, slice(None), id="block"),
    pytest.param({"device": 2, "block": [("block_x", 4)]}, slice(None), id="device-block"),
    pytest.param({"node": 2, "device": 2}, slice(None), id="node-device"),
    pytest.param({"device": 4}, slice(2), id="device-submesh"),
])
def test_ascend_lowering_rejects_unsupported_mesh(operation, mesh_argument, arguments, topology, selection):
    mesh = tle.device_mesh(topology)[selection]
    with pytest.raises(ValueError, match="complete device mesh"):
        operation(_semantic=object(), **{mesh_argument: mesh}, **arguments)


def test_ascend_device_mesh_still_lowers_world_rank():
    mesh = tle.device_mesh(tle.MeshConfig(2))
    assert mesh.device_count == 2
    assert mesh == tle.device_mesh({"device": 2})
    rank = object()
    semantic = SimpleNamespace(
        _convert_elem_to_ir_value=lambda value, *, require_i64: value,
        builder=SimpleNamespace(create_get_rank=lambda axis: rank if axis == 0 else None),
    )
    result = tle.shard_id(mesh, "device", _semantic=semantic)
    assert result.handle is rank
    assert result.dtype == int32


def test_ascend_device_mesh_lowers_remote_pointer():
    mesh = tle.device_mesh({"device": 2})
    ptr = tensor(object(), pointer_type(int32))
    semantic = SimpleNamespace(
        _convert_elem_to_ir_value=lambda value, *, require_i64: value,
        builder=SimpleNamespace(create_symm_at=Mock()),
    )

    remote = tle.remote(ptr, 1, scope=mesh, _semantic=semantic)

    semantic.builder.create_symm_at.assert_called_once_with(ptr.handle, 1)
    assert remote.handle is semantic.builder.create_symm_at.return_value
    assert remote.type == ptr.type


def test_ascend_device_mesh_lowers_world_barrier():
    mesh = tle.device_mesh({"device": 2})
    semantic = SimpleNamespace(builder=SimpleNamespace(create_extern_call=Mock()))

    barrier = tle.distributed_barrier(mesh, _semantic=semantic)

    semantic.builder.create_extern_call.assert_called_once_with("libshmem_device", "", "aclshmem_barrier_all", [], [],
                                                                False)
    assert barrier.handle is semantic.builder.create_extern_call.return_value
    assert barrier.dtype == void
