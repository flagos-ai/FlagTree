"""Reduction outputs must be guarded against the current slice, even on idle programs."""
import pytest
import torch
from torch._inductor.runtime import triton_helpers as th

import triton
import triton.language as tl
from triton._C import libtriton

pytestmark = pytest.mark.skipif(not hasattr(libtriton, "xpu") or not torch.cuda.is_available(),
                                reason="requires a visible XPU")


@triton.jit
def _sliced_moments(X, Y, C, M: tl.constexpr, N: tl.constexpr, R: tl.constexpr, W: tl.constexpr):
    r = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.arange(0, W)
    a = tl.full((R, W), 0., tl.float32)
    b = tl.full((R, W), 0., tl.float32)
    z = tl.full((R, W), 0., tl.float32)
    for start in range(0, N, W):
        col = c + start
        valid = (r[:, None] < M) & (col[None, :] < N)
        x = tl.load(X + r[:, None] * N + col[None, :], valid, other=0.).to(tl.float32)
        mean, m2, size = th.welford_reduce(x, a, b, z, start == 0)
        a = tl.where(valid, mean, a)
        b = tl.where(valid, m2, b)
        z = tl.where(valid, size, z)
    avg, ss, nn = th.welford(a, b, z, 1)
    tl.store(C + r, nn, r < M)
    for off in range(0, N, W):
        col = c + off
        valid = (r[:, None] < M) & (col[None, :] < N)
        i = r[:, None] * N + col[None, :]
        x = tl.load(X + i, valid, other=0.).to(tl.float32)
        tl.store(Y + i, (x - avg[:, None]) * tl.rsqrt(ss[:, None] / nn[:, None] + 0.001), valid)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows,active", [(16, 3), (32, 17), (32, 32), (32, 33), (64, 63), (64, 65)])
def test_sliced_reduction_dma(dtype, rows, active):
    width = 257
    grid = triton.cdiv(active, rows) + 1
    capacity = grid * rows + 128
    x = torch.randn((capacity, width), generator=torch.Generator().manual_seed(463)).to(dtype)
    y = torch.full((capacity, width), -331., device="cuda", dtype=torch.float32)
    count = torch.full((capacity,), -447., device="cuda", dtype=torch.float32)
    _sliced_moments[(grid,)](x.cuda(), y, count, active, width, rows, 512, is_sdnn=False,
                             num_warps=4, num_stages=1)
    target = torch.nn.functional.layer_norm(x[:active].double(), (width,), eps=0.001)
    actual = y.cpu()
    sizes = count.cpu()
    assert sizes[:active].tolist() == [width] * active
    assert (sizes[active:] == -447.).all()
    assert (actual[active:] == -331.).all()
    torch.testing.assert_close(actual[:active].double(), target, rtol=3e-4, atol=3e-4)
