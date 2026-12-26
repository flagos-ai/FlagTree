"""A partial final scan tile must not reuse the next row's prefix."""
import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def _add(x, y):
    return x + y


@triton.jit
def _positions(out, tokens, stride: tl.int64, rows, width, BLOCK: tl.constexpr):
    row = tl.program_id(0) + tl.arange(0, 1)[:, None]
    col = tl.arange(0, BLOCK)[None, :]
    carry = tl.full([1, 1], -1, tl.int64)
    for start in range(0, width, BLOCK):
        j = start + col
        valid = (j < width) & (row < rows)
        offset = j + row.to(tl.int64) * stride
        token = tl.load(tokens + offset, valid, other=0)
        active = (token != 1).to(tl.int64)
        prefix = tl.associative_scan(active, 1, _add)
        last = tl.sum(tl.where(col == BLOCK - 1, prefix, 0), 1, keep_dims=True)
        full = tl.where(start > 0, carry + prefix, prefix)
        carry = tl.where(start > 0, carry + last, last)
        tl.store(out + offset, 1 + full * active, valid)


@pytest.mark.parametrize("width", [15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 195, 257, 270, 513])
@pytest.mark.parametrize("block", [16, 32, 64, 128, 256, 512])
def test_row_scan(width, block):
    rows, pad = 32, 128
    cols = torch.arange(width)[None, :]
    lengths = (torch.arange(rows) * 47) % width + 1
    valid = cols < lengths[:, None]
    valid[::4] = True
    valid[1::4, 2::11] = False
    tokens = torch.where(valid, 7, 1).long()
    src = tokens.cuda()
    reference = valid.long().cumsum(1) * valid + 1
    buffer = torch.full((rows * width + 2 * pad, ), -151515, dtype=torch.long, device="cuda")
    out = buffer[pad:-pad].view(rows, width)
    _positions[(rows, )](out, src, width, rows, width, block, num_warps=1, num_stages=1)
    observed = buffer.cpu()
    torch.testing.assert_close(observed[pad:-pad].view_as(reference), reference, rtol=0, atol=0)
    assert (observed[:pad] == -151515).all() and (observed[-pad:] == -151515).all()
    assert torch.equal(src.cpu(), tokens)
