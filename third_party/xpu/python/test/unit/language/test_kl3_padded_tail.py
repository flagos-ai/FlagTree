"""Check KL3 padded stores, including padding and cut-off columns."""
import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def _mask_copy(src, dst, N: tl.constexpr, WIDTH: tl.constexpr, PITCH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = i % WIDTH
    x = tl.load(src + col + WIDTH * (i // (WIDTH * WIDTH)), i < N, other=0.)
    tl.store(dst + col + PITCH * (i // WIDTH), x, i < N)


@pytest.mark.parametrize("width,pitch,batch,dtype", [(77, 80, 32, torch.float32), (122, 128, 16, torch.float32),
                                                     (195, 200, 32, torch.float16), (195, 200, 32, torch.float32)])
@pytest.mark.parametrize("cut", [0, 7])
def test_padded_tail(width, pitch, batch, dtype, cut):
    n = batch * width * width - cut
    x = (torch.arange(batch * width) % 251).to(dtype).reshape(batch, width)
    ref = torch.full((batch, width, pitch), -9., dtype=dtype)
    ref[:, :, :width] = x[:, None, :]
    if cut:
        ref[-1, -1, width - cut:width] = -9.
    y = torch.full_like(ref, -9., device="cuda")
    _mask_copy[(triton.cdiv(n, 32768), )](x.cuda(), y, n, width, pitch, 32768, num_warps=4, num_stages=1)
    torch.testing.assert_close(y.cpu(), ref, rtol=0, atol=0)
