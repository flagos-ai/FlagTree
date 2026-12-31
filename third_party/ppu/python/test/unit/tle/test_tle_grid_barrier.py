"""Runtime coverage for the PPU TLE grid / grid_axis barrier.

The grid barrier is an intra-GPU CTA barrier; it does not need a FlagCX
communicator or torch.distributed.  The scratch allocator is intentionally
dirty so a missing per-launch zeroing would hang the sense-reversing counter.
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
def _grid_rounds(out, err, mesh: tl.constexpr, rounds, n, BLOCK: tl.constexpr, N: tl.constexpr, VOLATILE: tl.constexpr):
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
            values = tl.load(out + peer * n + start + offs, mask=mask, other=0.0, volatile=VOLATILE)
            expected = (start.to(tl.float32) + offs.to(tl.float32) + peer * 100000.0 + round_f * 1000.0)
            error += tl.sum(tl.where(mask, (values != expected).to(tl.int32), 0))
        if error != 0:
            tl.store(err, 1)
        tle.distributed_barrier(mesh)


@triton.jit
def _grid_axis_rounds(out, err, mesh: tl.constexpr, rounds, n, BLOCK: tl.constexpr, N: tl.constexpr,
                      GROUP: tl.constexpr):
    pid = tl.program_id(0)
    peer = (pid // GROUP) * GROUP + ((pid % GROUP) + 1) % GROUP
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
            values = tl.load(out + peer * n + start + offs, mask=mask, other=0.0, volatile=True)
            expected = (start.to(tl.float32) + offs.to(tl.float32) + peer * 100000.0 + round_f * 1000.0)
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
        kernel[(n_ctas, )](out, err, mesh, rounds, n, BLOCK, n_ctas, volatile, num_warps=num_warps)
    else:
        kernel[(n_ctas, )](out, err, mesh, rounds, n, BLOCK, n_ctas, group, num_warps=num_warps)
    torch.cuda.synchronize()
    assert err.item() == 0, f"payload mismatch (n_ctas={n_ctas}, rounds={rounds})"
    return out


def test_grid_metadata_enables_cooperative_launch():
    mesh = _mesh(8)
    out = torch.zeros(8, dtype=torch.float32, device="cuda")
    err = torch.zeros(1, dtype=torch.int32, device="cuda")
    compiled = _grid_rounds.warmup(out, err, mesh, 1, 1, BLOCK, 8, True, grid=(8, ), num_warps=1)
    assert compiled.metadata.launch_cooperative_grid is True
    assert compiled.metadata.global_scratch_size >= 4
    assert compiled.metadata.global_scratch_align == 4
    assert "atom.add.release.gpu.u32" in compiled.asm["llir"]
    assert "ld.acquire.gpu.u32" in compiled.asm["llir"]


@pytest.mark.parametrize(("n_ctas", "num_warps"), [(1, 1), (4, 4), (8, 1), (64, 1)])
def test_grid_sync_rounds(n_ctas, num_warps):
    _run(_grid_rounds, _mesh(n_ctas), n_ctas, 8, 256, num_warps)


def test_grid_sync_large_payload_and_normal_loads():
    _run(_grid_rounds, _mesh(4), 4, 2, 1 << 20, 4)
    _run(_grid_rounds, _mesh(8), 8, 8, 64, 1, volatile=False)


def test_grid_axis_sync_rounds():
    _run(_grid_axis_rounds, _axis_mesh(8, 4), 8, 8, 256, 1, group=4)


def test_grid_oversized_launch_is_rejected():
    n_ctas = 100000
    mesh = _mesh(n_ctas)
    out = torch.zeros(n_ctas, dtype=torch.float32, device="cuda")
    err = torch.zeros(1, dtype=torch.int32, device="cuda")
    with pytest.raises(RuntimeError, match=r"cooperative grid barrier grid is too large"):
        _grid_rounds[(n_ctas, )](out, err, mesh, 1, 1, BLOCK, n_ctas, True, num_warps=1)


def test_grid_requires_allocator():
    previous = _allocation._allocator.get()
    _allocation._allocator.set(_allocation._NULL_ALLOCATOR)
    try:
        n_ctas = 2
        out = torch.zeros(n_ctas * 2, dtype=torch.float32, device="cuda")
        err = torch.zeros(1, dtype=torch.int32, device="cuda")
        with pytest.raises(RuntimeError, match=r"no allocator was set"):
            _grid_rounds[(n_ctas, )](out, err, _mesh(n_ctas), 1, 2, BLOCK, n_ctas, True, num_warps=1)
    finally:
        _allocation._allocator.set(previous)
