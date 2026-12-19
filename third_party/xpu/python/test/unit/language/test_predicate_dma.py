"""A predicated read packs LM even when the GM view skips physical columns."""
import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_rows(src, dst, STRIDE: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = offset % 32
    batch = offset // 96
    active = (offset < 192) & (col < WIDTH)
    x = tl.load(src + batch * (WIDTH * STRIDE) + col * STRIDE, mask=active, other=0)
    tl.store(dst + offset, x, mask=offset < 192)


@pytest.mark.parametrize("step", [1, 2, 3, 4, 5, 8, 16])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.int8, torch.bool])
def test_masked_repeated_physical_stride(step, dtype):
    data = torch.arange(2 * 17 * step).reshape(2, 17 * step)
    data = (data % 7 > 2 if dtype == torch.bool else (data % 113 - 50).to(dtype))
    expected = torch.zeros((2, 3, 32), dtype=dtype)
    expected[:, :, :17] = data[:, None, ::step]
    out = torch.ones(256, dtype=dtype, device="cuda")
    _repeat_rows[(1, )](data.cuda(), out, step, 17, 512, num_warps=4, num_stages=1, is_sdnn=False)
    actual = out.cpu()
    assert torch.equal(actual[:192].reshape(2, 3, 32), expected)
    assert torch.equal(actual[192:], torch.ones(64, dtype=dtype))


@triton.jit
def strided_read(a, out, N, STEP: tl.constexpr, B: tl.constexpr, MODE: tl.constexpr):
    r = tl.arange(0, B)
    offset = r * STEP + B * 3
    valid = r < N
    if MODE == 1:
        valid = valid & (r % 3 != 0)
    if MODE == 2:
        valid = valid & (r >= N)
    other = r % 17 - 8
    value = tl.load(a + offset, valid, other=other)
    tl.store(out + r, value)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('step', [-3, 0, 3])
@pytest.mark.parametrize('mode', [0, 1, 2])
def test_strided_masked_read(dtype, step, mode):
    block = 512
    r = torch.arange(block, dtype=torch.int64)
    data = (torch.arange(7 * block + 64) % 59 + 3).to(dtype)
    valid = r < 129
    if mode == 1:
        valid &= r % 3 != 0
    if mode == 2:
        valid &= r >= 129
    other = (r % 17 - 8).to(dtype)
    expected = torch.where(valid, data[r * step + block * 3], other)
    sentinel = -33
    out = torch.full((block + 64, ), sentinel, dtype=dtype, device='cuda')
    strided_read[(1, )](data.cuda(), out, 129, step, block, mode, num_warps=4, num_stages=1, is_sdnn=False)
    actual = out.cpu()
    assert torch.equal(actual[:block], expected)
    assert bool((actual[block:] == sentinel).all())
