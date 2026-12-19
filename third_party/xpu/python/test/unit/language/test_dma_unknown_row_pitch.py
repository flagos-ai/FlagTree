"""KL3 GM reads must preserve physical row bases in cross-row packets (M156)."""
import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def _read_rows(src, indices, out, WIDTH: tl.constexpr, PITCH: tl.constexpr, GATHER: tl.constexpr, MASKED: tl.constexpr,
               BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < 104 * WIDTH
    row = i // WIDTH
    if GATHER:
        physical = tl.load(indices + row, mask, other=0)
    else:
        physical = row % 13 * 4 + row // 13 % 4 + row // 52 * 52
    ptr = src + (physical * PITCH + i % WIDTH)
    if MASKED:
        x = tl.load(ptr, mask, other=0.)
    else:
        x = tl.load(ptr)
    tl.store(out + i, x, mask)


@pytest.mark.parametrize('width,pitch', [(47, 47), (47, 64), (48, 64), (63, 64), (33, 80)])
@pytest.mark.parametrize('gather', [False, True])
@pytest.mark.parametrize('masked', [False, True])
@pytest.mark.parametrize('block', [256, 1024])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_unknown_row_pitch(width, pitch, gather, masked, block, dtype):
    target = triton.runtime.driver.active.get_current_target()
    if target.arch != 3 or target.warp_size != 1:
        pytest.skip('requires KL3')
    # Include full rows for the unmasked final tile. Keep addresses distinguishable
    # even in formats with few mantissa bits.
    x = torch.arange(512 * pitch, dtype=torch.float32)
    if dtype != torch.float32:
        x = (x % 61 - 30).to(dtype)
    index = (torch.arange(512, dtype=torch.int32) * 7 + 2) % 107
    n = 104 * width
    src, table = x.cuda(), index.cuda()
    out = torch.full((n + 128, ), -99., dtype=dtype, device='cuda')
    _read_rows[(triton.cdiv(n, block), )](src, table, out, width, pitch, gather, masked, block)
    if gather:
        ref = x.reshape(-1, pitch)[index[:104].long(), :width]
    else:
        ref = x[:104 * pitch].reshape(2, 13, 4, pitch)[..., :width].transpose(1, 2)
    actual = out.cpu()
    assert torch.equal(actual[:n], ref.flatten())
    assert (actual[n:] == -99).all()
    assert torch.equal(src.cpu(), x) and torch.equal(table.cpu(), index)
