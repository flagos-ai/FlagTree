"""Masked softmax should use the start of each physical bias row."""
import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def _window_bias(x, bias, out, WIDTH: tl.constexpr, PITCH: tl.constexpr,
                 ROWS: tl.constexpr, COLS: tl.constexpr):
    r = tl.program_id(0) * 128 + tl.arange(0, 128)[:, None]
    c = tl.arange(0, COLS)[None, :]
    m = (r < ROWS) & (c < WIDTH)
    v = tl.load(x + r * WIDTH + c, m, other=0.).to(tl.float32)
    b = tl.load(bias + r * PITCH + c, m, other=0.).to(tl.float32)
    scores = tl.where(m, v + b, -float('inf'))
    a = tl.exp(scores - tl.max(scores, 1)[:, None])
    tl.store(out + r * WIDTH + c, a / tl.sum(a, 1)[:, None], m)


@pytest.mark.parametrize('pitch', [12, 16, 29, 8192])
@pytest.mark.parametrize('scalar', [True, False])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
def test_pitched_softmax(pitch, scalar, dtype):
    n, w = 144, 12
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(n, w, generator=rng)
    b = torch.full((256, pitch), 13.)
    b[:n, :w] = torch.randn(n, w, generator=rng)
    x, b = x.to(dtype), b.to(dtype)
    xg, bg = x.cuda(), b.cuda()
    ref = (xg.float() + bg[:n, :w].float()).softmax(1).cpu()
    storage = torch.full((n * w + 128,), -8191., device="cuda")
    out = storage[64:-64].view(n, w)
    _window_bias[(2,)](xg, bg, out, w, pitch, n, 16, is_sdnn=False, num_warps=8,
                       num_stages=1, buffer_size_limit=512, isCloseVectorization=scalar)
    actual = storage.cpu()
    assert torch.all(actual[:64] == -8191.) and torch.all(actual[-64:] == -8191.)
    torch.testing.assert_close(actual[64:-64].view(n, w), ref, atol=3e-4, rtol=3e-4)
    assert torch.equal(bg.cpu(), b) and torch.equal(xg.cpu(), x)
