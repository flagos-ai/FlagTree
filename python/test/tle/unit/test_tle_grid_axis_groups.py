import math

import pytest

import triton
import triton.language as tl
import triton.experimental.tle.language as tle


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


@pytest.mark.skip_if_tle_unsupported("distributed_barrier")
@pytest.mark.parametrize("shape,axis,width", [((2, 4), 0, 2), ((2, 4), 1, 2), ((2, 1, 2), 0, 2), ((2, 1, 2), 2, 2)])
def test_grid_axis_groups_through_helper_calls(shape, axis, width, with_allocator):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA or HIP device")
    backend = triton.runtime.driver.active.get_current_target().backend
    if backend not in ("cuda", "hip"):
        pytest.skip("requires CUDA or HIP grid barrier lowering")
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
    if backend == "cuda":
        assert "atom.add.release.gpu.u32" in compiled.asm["ptx"]
    else:
        assert compiled.metadata.global_scratch_size > 0


def test_amd_grid_axis_group_sets_cooperative_launch_metadata():
    from triton.backends import backends
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    if "amd" not in backends:
        pytest.skip("requires the AMD compiler backend")

    mesh = tle.device_mesh({"block": [("block_0", 2), ("block_1", 4)]})
    group = mesh.axis_group("block_1", group_shape=(2, ))
    signature = {
        "values": "*i32", "output": "*i32", "mesh": "constexpr", "WIDTH": "constexpr", "STRIDE": "constexpr", "DOMAIN":
        "constexpr"
    }
    constants = {"mesh": group, "WIDTH": 2, "STRIDE": 1, "DOMAIN": 4}
    source = ASTSource(_group_exchange_kernel, signature, constexprs=constants)
    compiled = triton.compile(source, target=GPUTarget("hip", "gfx1100", 32), options={"num_warps": 4})

    assert compiled.metadata.launch_cooperative_grid
    assert compiled.metadata.global_scratch_size > 0
    assert compiled.asm["hsaco"][:4] == b"\x7fELF"


def test_hcu_grid_axis_group_sets_cooperative_launch_metadata_from_ttgir(tmp_path):
    from triton.backends import backends
    from triton.backends.compiler import GPUTarget

    if "hcu" not in backends:
        pytest.skip("requires the HCU compiler backend")

    source = tmp_path / "grid_axis.ttgir"
    source.write_text('''
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32,
                   ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @grid_axis() {
    "tle.distributed_barrier"() <{group_kind = "grid_axis", group_rank = 1 : i32,
      group_shape = array<i32: 2>, group_axes = array<i32: 0>, group_domain_shape = array<i32: 2, 4>}> : () -> ()
    tt.return
  }
}
''')
    compiled = triton.compile(str(source), target=GPUTarget("hip", "gfx936", 64))

    assert compiled.metadata.launch_cooperative_grid
    assert compiled.metadata.global_scratch_size == 16
