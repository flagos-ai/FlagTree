import pytest
import torch

import triton
import triton.language as tl


@triton.jit
def _broadcast_load(P, Out, n, CUT: tl.constexpr, INVERT: tl.constexpr, OTHER: tl.constexpr):
    x = tl.program_id(0) * 4 + tl.arange(0, 4)[:, None]
    r = tl.arange(0, 128)[None, :]
    ptr = P + tl.broadcast_to(x // 32, [4, 128])
    # One thread can own columns r and r + 64. The address is the same,
    # but the predicate or the fill value can differ between the two.
    if OTHER is None:
        val = tl.load(ptr, (x < n) & (x // 32 == 0), other=r)
    else:
        active = r < CUT if INVERT else r >= CUT
        val = tl.load(ptr, (x < n) & active, other=OTHER)
    tl.store(Out + x * 128 + r, val, x < n)


@pytest.mark.parametrize("cut, invert, other", [
    (64, False, 0),
    (64, True, 0),
    (64, False, -9),
    (32, False, 0),
    (63, False, 0),
    (65, False, 0),
    (None, False, None),
])
def test_broadcast_load_mask(metax_device, cut, invert, other):
    n = 735  # Include a partial final block.
    p = torch.arange(43, 66, dtype=torch.int64, device=metax_device)
    out = torch.empty((n, 128), dtype=p.dtype, device=metax_device)
    _broadcast_load[(triton.cdiv(n, 4), )](p, out, n, cut, invert, other, num_warps=4)

    row = torch.arange(n)[:, None] // 32
    col = torch.arange(128)[None, :]
    if other is None:
        expected = torch.where(row == 0, p.cpu()[row], col)
    else:
        expected = torch.where(col < cut if invert else col >= cut, p.cpu()[row], other)
    torch.testing.assert_close(out.cpu(), expected)
