# flagtree tle
"""
TLE grid-axis-group tests (GCU edition).

Adapted from flagtree/python/test/tle/unit/test_tle_grid_axis_groups.py for
the triton_gcu unit suite.  Mesh shapes follow test_tle_distributed_gcu.py:
the GCU suite only uses block launch meshes of the sizes it declares there
(``block_x`` 6, i.e. ``BLOCK_GRID_MESH_6``), so the parametrization below
stays inside that range, and the CUDA/HIP specific checks are replaced with
their GCU equivalents.

GCU status (verified against triton_gcu400's ``TleOpToGCU.cpp`` and on a
gcu400): ``tle.distributed_barrier`` dispatches ``group_kind = "grid"`` to
``gcu.grid_barrier``, but there is no ``"grid_axis"`` branch -- axis groups
fall through to ``gcu.cluster_barrier``, which at the default cluster dims
``(1, 1, 1)`` synchronizes nothing.  The per-group exchange therefore cannot
be validated on hardware yet: the runtime case is skipped and the compile-time
descriptor is pinned instead, so it becomes runnable once the lowering lands.
"""
import math

import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from torch_gcu import transfer_to_gcu  # noqa: F401

# Same block launch mesh range as the rest of the GCU unit suite
# (test_tle_distributed_gcu.py uses {"block": [("block_x", 6)]}).
GCU_BLOCK_MESH_6 = tle.device_mesh({"block": [("block_x", 6)]})


def _require_gcu():
    if not torch.cuda.is_available():
        pytest.skip("requires a GCU device")
    backend = triton.runtime.driver.active.get_current_target().backend
    if backend != "gcu":
        pytest.skip("requires the GCU backend")


@triton.jit(noinline=True)
def _group_exchange(values, output, mesh: tl.constexpr, WIDTH: tl.constexpr, STRIDE: tl.constexpr,
                    DOMAIN: tl.constexpr):
    pid = tl.program_id(0)
    coord = pid // STRIDE % DOMAIN
    first = pid - coord % WIDTH * STRIDE
    for epoch in range(16):
        tl.store(values + pid, pid + epoch)
        tle.distributed_barrier(mesh)
        total = tl.full((), 0, tl.int32)
        for member in tl.static_range(WIDTH):
            total += tl.load(values + first + member * STRIDE, volatile=True)
        tl.store(output + epoch * tl.num_programs(0) + pid, total)
        tle.distributed_barrier(mesh)


@triton.jit
def _group_exchange_kernel(values, output, mesh: tl.constexpr, WIDTH: tl.constexpr, STRIDE: tl.constexpr,
                           DOMAIN: tl.constexpr):
    _group_exchange(values, output, mesh, WIDTH, STRIDE, DOMAIN)
    _group_exchange(values, output, mesh, WIDTH, STRIDE, DOMAIN)


@pytest.mark.skip(reason="GCU lowers grid_axis group barriers to gcu.cluster_barrier, which is a no-op at "
                  "cluster_dims=(1, 1, 1); per-group semantics are not implemented in TleOpToGCU.cpp yet")
@pytest.mark.parametrize("shape,axis,width", [((6, ), 0, 2), ((6, ), 0, 3)])
def test_grid_axis_groups_through_helper_calls(shape, axis, width):
    _require_gcu()
    names = tuple(f"block_{i}" for i in range(len(shape)))
    mesh = tle.device_mesh({"block": list(zip(names, shape))})
    group = mesh.axis_group(names[axis], group_shape=(width, ))
    count = math.prod(shape)
    stride = math.prod(shape[axis + 1:])
    values = torch.empty((count, ), device="cuda", dtype=torch.int32)
    output = torch.empty((16, count), device="cuda", dtype=torch.int32)
    for _ in range(3):
        compiled = _group_exchange_kernel[(count, )](values, output, group, width, stride, shape[axis], num_warps=4)
        expected = [[
            sum(pid - (pid // stride % shape[axis]) % width * stride + member * stride + epoch
                for member in range(width))
            for pid in range(count)
        ]
                    for epoch in range(16)]
        torch.testing.assert_close(output.cpu(), torch.tensor(expected, dtype=torch.int32), rtol=0, atol=0)
    assert compiled.metadata.launch_cooperative_grid
    assert 'group_kind = "grid_axis"' in compiled.asm["ttgir"]


def test_grid_axis_group_emits_domain_descriptor():
    _require_gcu()
    group = GCU_BLOCK_MESH_6.axis_group("block_x", group_shape=(2, ))
    values = torch.empty((6, ), device="cuda", dtype=torch.int32)
    output = torch.empty((16, 6), device="cuda", dtype=torch.int32)
    compiled = _group_exchange_kernel.warmup(
        values,
        output,
        mesh=group,
        WIDTH=2,
        STRIDE=1,
        DOMAIN=6,
        grid=(6, ),
        num_warps=4,
    )
    ttgir = compiled.asm["ttgir"]
    assert compiled.metadata.launch_cooperative_grid is True
    assert 'group_kind = "grid_axis"' in ttgir
    assert "group_domain_shape = array<i32: 6>" in ttgir
    assert "group_shape = array<i32: 2>" in ttgir
