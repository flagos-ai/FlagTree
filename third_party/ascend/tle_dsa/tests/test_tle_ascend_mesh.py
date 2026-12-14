from types import SimpleNamespace

import pytest

from triton.language import int32
from triton.experimental.tle.language import distributed
from triton.experimental.tle.language.dsa.ascend import distributed as ascend


def test_ascend_mesh_describes_block_axes_on_the_host():
    topology = {"device": 2, "block": [("block_y", 2), ("block_x", 4)]}
    mesh = ascend.device_mesh(topology)
    assert mesh == distributed.device_mesh(topology)
    assert mesh.shape == (2, 2, 4)
    assert mesh.launch_shape == (2, 4)
    assert mesh.axis_group("block_x").grid_group_shape == (4, )


@pytest.mark.parametrize("operation, arguments", [
    (ascend.shard_id, {"axis": "device"}),
    (ascend.remote, {"tensor": None, "shard_id": 0}),
    (ascend.distributed_barrier, {}),
])
@pytest.mark.parametrize("topology", [
    {"device": 2, "block": [("block_x", 4)]},
    {"node": 2, "device": 2},
])
def test_ascend_lowering_rejects_unsupported_mesh(operation, arguments, topology):
    mesh = ascend.device_mesh(topology)
    mesh_argument = "scope" if operation is ascend.remote else "mesh"
    with pytest.raises(ValueError, match="complete device mesh"):
        operation(_semantic=object(), **{mesh_argument: mesh}, **arguments)


def test_ascend_world_barrier_rejects_device_submesh():
    mesh = ascend.device_mesh({"device": 4})[:2]
    with pytest.raises(ValueError, match="complete device mesh"):
        ascend.distributed_barrier(mesh, _semantic=object())


def test_ascend_device_mesh_still_lowers_world_rank():
    mesh = ascend.device_mesh(ascend.MeshConfig(2))
    assert mesh.device_count == 2
    assert mesh == distributed.device_mesh(distributed.MeshConfig(device=2))
    rank = object()
    semantic = SimpleNamespace(
        _convert_elem_to_ir_value=lambda value, *, require_i64: value,
        builder=SimpleNamespace(create_get_rank=lambda axis: rank if axis == 0 else None),
    )
    result = ascend.shard_id(mesh, "device", _semantic=semantic)
    assert result.handle is rank
    assert result.dtype == int32
