import pytest

import triton
import triton.experimental.tle as tle
import triton.language as tl
from triton._C.libtriton import ir
from triton._flagtree_backend import FLAGTREE_BACKEND
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, CompilationError
from triton.compiler.compiler import make_backend

pytestmark = pytest.mark.skipif(FLAGTREE_BACKEND != "ascend", reason="requires an Ascend FlagTree build")


def _compile_ttir(kernel, signature, **constexprs):
    target = GPUTarget("npu", "Ascend910_9382", 0)
    backend = make_backend(target)
    options = backend.parse_options({})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    source = ASTSource(kernel, {**signature, **dict.fromkeys(constexprs, "constexpr")}, constexprs)
    return str(
        source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(), context))


@triton.jit
def _shard_coordinate(out, mesh: tl.constexpr, axis: tl.constexpr):
    tl.store(out + tl.program_id(0), tle.shard_id(mesh, axis))


@triton.jit
def _world_exchange(source, out, mesh: tl.constexpr):
    rank = tle.shard_id(mesh, "device", device_dptr=source)
    peer = (rank + 1) % mesh.shape[0]
    remote = tle.remote(source, peer, scope=mesh)
    tl.store(out, tl.load(remote))
    tle.distributed_barrier(mesh, device_dptr=source, space="device")


@triton.jit
def _read_peer(source, out, mesh: tl.constexpr, peer: tl.constexpr):
    tl.store(out, tl.load(tle.remote(source, peer, scope=mesh)))


@triton.jit
def _remote_with_node_options(source, local, mesh: tl.constexpr, signal: tl.constexpr):
    if signal:
        tle.remote(source, 1, scope=mesh, signal_slot=0)
    else:
        tle.remote(source, 1, scope=mesh, local_mem=local)


@triton.jit
def _barrier(mesh: tl.constexpr, space: tl.constexpr):
    tle.distributed_barrier(mesh, space=space)


def test_ascend_host_mesh_has_logical_and_launch_axes():
    topology = {"device": 2, "block": [("block_y", 2), ("block_x", 4)]}
    mesh = tle.device_mesh(topology)
    assert mesh == tle.device_mesh(tle.MeshConfig(device=2, block=topology["block"]))
    assert mesh.shape == (2, 2, 4)
    assert mesh.launch_shape == (2, 4)
    assert mesh.axis_group("block_x").grid_group_shape == (4, )


@pytest.mark.parametrize("axis", ["block_y", 0])
def test_ascend_shard_id_lowers_block_axis_to_program_coordinate(axis):
    mesh = tle.device_mesh({"device": 2, "block": [("block_y", 2), ("block_x", 4)]})

    ttir = _compile_ttir(_shard_coordinate, {"out": "*i32"}, mesh=mesh, axis=axis)

    assert "tt.get_program_id x" in ttir
    assert "arith.divsi" in ttir
    assert "aclshmem_my_pe" not in ttir


def test_ascend_device_mesh_lowers_world_exchange():
    mesh = tle.device_mesh(tle.MeshConfig(2))
    assert mesh.device_count == 2
    assert mesh == tle.device_mesh({"device": 2})

    ttir = _compile_ttir(_world_exchange, {"source": "*fp32", "out": "*fp32"}, mesh=mesh)

    assert '"dist.aclshmem_my_pe"' in ttir
    assert '"dist.aclshmem_ptr_float"' in ttir
    assert '"dist.aclshmem_barrier_all"' in ttir


def test_ascend_remote_accepts_compile_time_device_coordinate():
    mesh = tle.device_mesh({"device": 2})
    ttir = _compile_ttir(_read_peer, {"source": "*fp32", "out": "*fp32"}, mesh=mesh, peer=(1, ))
    assert '"dist.aclshmem_ptr_float"' in ttir


@pytest.mark.parametrize("signal", [True, False], ids=["slot-zero", "local-mem"])
def test_ascend_remote_rejects_node_options(signal):
    with pytest.raises(CompilationError, match="require node space"):
        _compile_ttir(_remote_with_node_options, {"source": "*fp32", "local": "u64"},
                      mesh=tle.device_mesh({"device": 2}), signal=signal)


@pytest.mark.parametrize("peer, error", [
    (-1, "shard_id must be >= 0"),
    ((2, ), "shard_id coordinate 2 out of range"),
])
def test_ascend_remote_validates_compile_time_device_coordinate(peer, error):
    with pytest.raises(CompilationError, match=error):
        _compile_ttir(_read_peer, {"source": "*fp32", "out": "*fp32"}, mesh=tle.device_mesh({"device": 2}), peer=peer)


def test_ascend_world_barrier_rejects_partial_device_mesh():
    mesh = tle.device_mesh({"device": 4})[:2]
    with pytest.raises(CompilationError, match="complete device mesh"):
        _compile_ttir(_barrier, {}, mesh=mesh, space=None)


def test_ascend_world_barrier_can_use_implicit_communicator():
    ttir = _compile_ttir(_barrier, {}, mesh=None, space=None)
    assert '"dist.aclshmem_barrier_all"' in ttir


@pytest.mark.parametrize("topology", [{"block": 4}, {"block_cluster": 2}])
def test_ascend_launch_grid_does_not_lower_to_world_barrier(topology):
    mesh = tle.device_mesh(topology)
    with pytest.raises(CompilationError, match="grid and cluster barriers"):
        _compile_ttir(_barrier, {}, mesh=mesh, space=None)
