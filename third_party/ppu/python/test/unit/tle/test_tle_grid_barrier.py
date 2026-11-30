"""Runtime coverage for the PPU TLE grid / grid_axis barrier.

The grid barrier is an intra-GPU CTA barrier; it does not need a FlagCX
communicator or torch.distributed.  The test runs one process and launches a
single program grid.

The scratch allocator is intentionally dirty (0x7f).  The launcher must zero
the per-launch global scratch; otherwise the sense-reversing counter starts in
an arbitrary state and the kernel can hang.
"""

import os
import shutil

import pytest

WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "0") or 0)
if WORLD_SIZE > 1:
    pytest.skip("grid barrier tests launch one process per GPU", allow_module_level=True)

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

import triton.experimental.tle.language as tle  # noqa: E402
from triton.runtime import _allocation  # noqa: E402

BLOCK = 1024


def _ppu_sdk_available() -> bool:
    sdk = os.environ.get("PPU_SDK") or os.environ.get("PPU_HOME")
    return bool(sdk and os.path.isfile(os.path.join(sdk, "bin", "ppu-llc"))) or bool(shutil.which("ppu-llc"))


pytestmark = [
    pytest.mark.skipif(not _ppu_sdk_available(), reason="PPU SDK not available"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/PPU device not available"),
]


def _dirty_alloc(size, align, stream):
    return torch.full((size, ), 0x7F, dtype=torch.uint8, device="cuda")


@pytest.fixture(autouse=True)
def _scratch_allocator():
    previous = _allocation._allocator.get()
    triton.set_allocator(_dirty_alloc)
    try:
        yield
    finally:
        _allocation._allocator.set(previous)


@triton.jit
def _grid_rounds(out, err, mesh: tl.constexpr, rounds, n, BLOCK: tl.constexpr,
                 N: tl.constexpr, VOLATILE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    for r in range(rounds):
        round_f = r.to(tl.float32)
        for start in range(0, n, BLOCK):
            mask = start + offs < n
            values = start.to(tl.float32) + offs.to(tl.float32) + pid * 100000.0 + round_f * 1000.0
            tl.store(out + pid * n + start + offs, values, mask=mask)

        tle.distributed_barrier(mesh)

        peer = (pid + 1) % N
        error = tl.zeros((), tl.int32)
        for start in range(0, n, BLOCK):
            mask = start + offs < n
            values = tl.load(out + peer * n + start + offs, mask=mask, other=0.0,
                             volatile=VOLATILE)
            expected = (start.to(tl.float32) + offs.to(tl.float32) + peer * 100000.0 +
                        round_f * 1000.0)
            error += tl.sum(tl.where(mask, (values != expected).to(tl.int32), 0))
        if error != 0:
            tl.store(err, 1)

        tle.distributed_barrier(mesh)


@triton.jit
def _grid_axis_rounds(out, err, mesh: tl.constexpr, rounds, n, BLOCK: tl.constexpr,
                      N: tl.constexpr, GROUP: tl.constexpr, VOLATILE: tl.constexpr):
    pid = tl.program_id(0)
    group_base = (pid // GROUP) * GROUP * n
    peer = group_base + (((pid % GROUP) + 1) % GROUP) * n
    offs = tl.arange(0, BLOCK)
    for r in range(rounds):
        round_f = r.to(tl.float32)
        for start in range(0, n, BLOCK):
            mask = start + offs < n
            values = start.to(tl.float32) + offs.to(tl.float32) + pid * 100000.0 + round_f * 1000.0
            tl.store(out + pid * n + start + offs, values, mask=mask)

        tle.distributed_barrier(mesh)

        error = tl.zeros((), tl.int32)
        for start in range(0, n, BLOCK):
            mask = start + offs < n
            values = tl.load(out + peer + start + offs, mask=mask, other=0.0, volatile=VOLATILE)
            peer_pid = pid - (pid % GROUP) + (((pid % GROUP) + 1) % GROUP)
            expected = (start.to(tl.float32) + offs.to(tl.float32) + peer_pid * 100000.0 +
                        round_f * 1000.0)
            error += tl.sum(tl.where(mask, (values != expected).to(tl.int32), 0))
        if error != 0:
            tl.store(err, 1)

        tle.distributed_barrier(mesh)


def _mesh(n_ctas: int):
    return tle.device_mesh({"block": [("block_x", n_ctas)]})


def _axis_mesh(n_ctas: int, group: int):
    return _mesh(n_ctas).axis_group("block_x", group_shape=(group, ))


def _run(kernel, mesh, n_ctas, rounds, n, num_warps, volatile=True, group=None):
    out = torch.zeros(n_ctas * n, dtype=torch.float32, device="cuda")
    err = torch.zeros(1, dtype=torch.int32, device="cuda")
    if group is None:
        kernel[(n_ctas,)](out, err, mesh, rounds, n, BLOCK, n_ctas, volatile,
                          num_warps=num_warps)
    else:
        kernel[(n_ctas,)](out, err, mesh, rounds, n, BLOCK, n_ctas, group, volatile,
                          num_warps=num_warps)
    torch.cuda.synchronize()
    assert err.item() == 0, f"payload mismatch (n_ctas={n_ctas}, rounds={rounds})"
    return out


def test_grid_metadata_enables_cooperative_launch():
    mesh = _mesh(8)
    out = torch.zeros(8, dtype=torch.float32, device="cuda")
    err = torch.zeros(1, dtype=torch.int32, device="cuda")
    compiled = _grid_rounds.warmup(out, err, mesh, 1, 1, BLOCK, 8, True,
                                   grid=(8, ), num_warps=1)
    assert compiled.metadata.launch_cooperative_grid is True
    assert compiled.metadata.global_scratch_size >= 4
    assert compiled.metadata.global_scratch_align == 4
    assert "atom.add.release.gpu.u32" in compiled.asm["llir"]
    assert "ld.acquire.gpu.u32" in compiled.asm["llir"]


@pytest.mark.parametrize("n_ctas", [1, 2, 4, 8, 64])
@pytest.mark.parametrize("num_warps", [1, 2, 4])
def test_grid_sync_rounds(n_ctas, num_warps):
    _run(_grid_rounds, _mesh(n_ctas), n_ctas, 16, 256, num_warps)


@pytest.mark.parametrize("n_ctas,group", [(4, 2), (8, 4), (16, 4)])
def test_grid_axis_sync_rounds(n_ctas, group):
    out = _run(_grid_axis_rounds, _axis_mesh(n_ctas, group), n_ctas, 16, 256, 1,
               group=group)
    assert out.numel() == n_ctas * 256


def test_grid_4096_rounds_device_loop():
    _run(_grid_rounds, _mesh(8), 8, 4096, 64, 1)


def test_grid_large_payload():
    _run(_grid_rounds, _mesh(4), 4, 4, 1 << 20, 4)


def test_grid_normal_loads_after_barrier():
    _run(_grid_rounds, _mesh(8), 8, 256, 64, 1, volatile=False)


def test_grid_oversized_launch_is_rejected():
    n_ctas = 100000
    mesh = _mesh(n_ctas)
    out = torch.zeros(n_ctas, dtype=torch.float32, device="cuda")
    err = torch.zeros(1, dtype=torch.int32, device="cuda")
    with pytest.raises(RuntimeError, match=r"cooperative grid barrier grid is too large"):
        _grid_rounds[(n_ctas,)](out, err, mesh, 1, 1, BLOCK, n_ctas, True,
                                num_warps=1)


def test_grid_concurrent_streams():
    n_ctas = 4
    mesh = _mesh(n_ctas)
    rounds, n = 32, 256
    # Warm the JIT cache before the stream test.
    _run(_grid_rounds, mesh, n_ctas, 1, n, 1)

    out1 = torch.zeros(n_ctas * n, dtype=torch.float32, device="cuda")
    out2 = torch.zeros(n_ctas * n, dtype=torch.float32, device="cuda")
    err1 = torch.zeros(1, dtype=torch.int32, device="cuda")
    err2 = torch.zeros(1, dtype=torch.int32, device="cuda")
    stream1 = torch.cuda.Stream()
    stream2 = torch.cuda.Stream()
    with torch.cuda.stream(stream1):
        _grid_rounds[(n_ctas,)](out1, err1, mesh, rounds, n, BLOCK, n_ctas, True,
                                num_warps=1)
    with torch.cuda.stream(stream2):
        _grid_rounds[(n_ctas,)](out2, err2, mesh, rounds, n, BLOCK, n_ctas, True,
                                num_warps=1)
    torch.cuda.synchronize()
    assert err1.item() == 0
    assert err2.item() == 0


def test_grid_reuses_zeroed_scratch_across_launches():
    # A sticky, dirty buffer makes the per-launch memset observable: without
    # it the second launch sees the previous barrier counter state.
    sticky = torch.full((64, ), 0x7F, dtype=torch.uint8, device="cuda")

    def sticky_alloc(size, align, stream):
        return sticky[:size]

    triton.set_allocator(sticky_alloc)
    try:
        _run(_grid_rounds, _mesh(4), 4, 16, 64, 1)
        _run(_grid_rounds, _mesh(4), 4, 16, 64, 1)
    finally:
        triton.set_allocator(_dirty_alloc)


def test_grid_requires_allocator():
    previous = _allocation._allocator.get()
    _allocation._allocator.set(_allocation._NULL_ALLOCATOR)
    try:
        n_ctas = 2
        out = torch.zeros(n_ctas * 2, dtype=torch.float32, device="cuda")
        err = torch.zeros(1, dtype=torch.int32, device="cuda")
        with pytest.raises(RuntimeError, match=r"no allocator was set"):
            _grid_rounds[(n_ctas,)](out, err, _mesh(n_ctas), 1, 2, BLOCK, n_ctas, True,
                                    num_warps=1)
    finally:
        _allocation._allocator.set(previous)
