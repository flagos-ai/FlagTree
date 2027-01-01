"""Check KL3 scratch layout across i1 and fp32 reductions."""
import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def _bool_or(a, b):
    return a | b


@triton.jit
def _row_stats(src, dst, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, BLOCK)[None, :]
    x = tl.load(src + i * WIDTH + j, j < WIDTH, other=-float("inf"))
    valid = tl.reduce(x > 0, 1, _bool_or)
    peak = tl.max(x, 1)
    total = tl.sum(tl.where(j < WIDTH, x, 0.), 1)
    tl.store(dst + i + tl.arange(0, 1), tl.where(valid, peak + total, 0.))


@pytest.mark.parametrize("width,rows", [(15, 3840), (29, 3712)])
def test_mixed_reductions(width, rows):
    x = ((torch.arange(rows * width) % 17) - 7).float().reshape(rows, width)
    x[::3] = -1
    ref = torch.where((x > 0).any(dim=1), x.amax(dim=1) + x.sum(dim=1), 0.)
    y = torch.empty_like(ref, device="cuda")
    _row_stats[(rows, )](x.cuda(), y, width, triton.next_power_of_2(width), num_warps=2, num_stages=1)
    torch.testing.assert_close(y.cpu(), ref, rtol=0, atol=0)
