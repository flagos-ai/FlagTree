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
@pytest.mark.parametrize("shape,axis,width", [((8, ), None, 8), ((2, 4), 0, 2), ((2, 4), 1, 2), ((2, 1, 2), 0, 2),
                                              ((2, 1, 2), 2, 2)])
def test_grid_barriers_through_helper_calls(shape, axis, width, with_allocator):
    import signal
    import time

    torch = pytest.importorskip("torch")
    musa = getattr(torch, "musa", None)
    if not torch.cuda.is_available() and (musa is None or not musa.is_available()):
        pytest.skip("requires a CUDA, HIP or MUSA device")
    backend = triton.runtime.driver.active.get_current_target().backend
    if backend not in ("cuda", "hip", "musa"):
        pytest.skip("requires CUDA, HIP or MUSA grid barrier lowering")
    device = "musa" if backend == "musa" else "cuda"
    # Grid-barrier counters assume a zero initial state. Prefer an already-zero
    # buffer so the case still works if an older launcher skips explicit zeroing.
    # (legacy default_alloc_fn used device="cuda", which is wrong on pure MUSA.)
    if backend == "musa":
        triton.set_allocator(lambda size, alignment, stream: torch.zeros((size, ), device=device, dtype=torch.int8))

    names = tuple(f"block_{i}" for i in range(len(shape)))
    mesh = tle.device_mesh({"block": list(zip(names, shape))})
    count = math.prod(shape)
    if axis is None:
        group, stride, domain, kind = mesh, 1, count, "grid"
    else:
        group = mesh.axis_group(names[axis], group_shape=(width, ))
        stride, domain, kind = math.prod(shape[axis + 1:]), shape[axis], "grid_axis"
    print(
        f"[tle-grid-barrier] backend={backend} shape={shape} axis={axis} width={width} kind={kind}",
        flush=True,
    )
    values = torch.empty((count, ), device=device, dtype=torch.int32)
    output = torch.empty((16, count), device=device, dtype=torch.int32)
    # MUSA has no cooperative residency; hang forever looks like "no output" under
    # pytest capture. Bound wall time and emit progress so a stuck barrier fails loudly.
    launch_timeout_s = 90 if backend == "musa" else None
    repeats = 1 if backend == "musa" else 3

    def _alarm_handler(signum, frame):
        raise TimeoutError(f"MUSA grid barrier exceeded {launch_timeout_s}s "
                           f"(shape={shape} axis={axis}); likely scratch/residency hang — run with pytest -vv -s")

    for rep in range(repeats):
        print(f"[tle-grid-barrier] launch rep={rep} grid={count} ...", flush=True)
        t0 = time.time()
        if launch_timeout_s is not None:
            prev = signal.signal(signal.SIGALRM, _alarm_handler)
            signal.alarm(launch_timeout_s)
        try:
            compiled = _group_exchange_kernel[(count, )](values, output, group, width, stride, domain, num_warps=4)
            if backend == "musa":
                torch.musa.synchronize()
            elif hasattr(torch, "cuda"):
                torch.cuda.synchronize()
        finally:
            if launch_timeout_s is not None:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, prev)
        print(f"[tle-grid-barrier] launch done in {time.time() - t0:.2f}s", flush=True)
        expected = [[
            sum(pid - (pid // stride % domain) % width * stride + member * stride + epoch
                for member in range(width))
            for pid in range(count)
        ]
                    for epoch in range(16)]
        torch.testing.assert_close(output.cpu(), torch.tensor(expected, dtype=torch.int32), rtol=0, atol=0)
    # CUDA/HIP use cooperative launch; MUSA falls back to ordinary launch.
    if backend == "musa":
        assert not compiled.metadata.launch_cooperative_grid
    else:
        assert compiled.metadata.launch_cooperative_grid
    assert f'group_kind = "{kind}"' in compiled.asm["ttgir"]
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
