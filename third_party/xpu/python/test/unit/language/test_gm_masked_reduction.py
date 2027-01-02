"""A masked gather must preserve the prefill even when the fallback address is valid."""
import pytest
import torch

import triton
import triton.language as tl
from triton._C import libtriton


@triton.jit
def _masked_sum(a, o, N: tl.constexpr, B: tl.constexpr, MODE: tl.constexpr, OTHER: tl.constexpr):
    lane = tl.arange(0, B)
    if MODE == 3:
        lane = lane.to(tl.int64)
    valid = lane < N
    if MODE == 1:
        valid &= (lane % 3) != 1
    if MODE == 2:
        valid &= (lane & 1) != 0
    addr = tl.where(valid, lane, 0)
    v = tl.load(a + addr, mask=valid, other=OTHER)
    tl.store(o, tl.sum(v, 0))


CASES = [(33, 64, 0, 0), (33, 64, 0, -2), (47, 128, 1, -2), (47, 128, 2, 0), (0, 64, 0, -2), (64, 64, 0, -2),
         (513, 1024, 1, 0), (33, 64, 3, -2)]


@pytest.mark.skipif(not hasattr(libtriton, "xpu") or not torch.cuda.is_available(), reason="requires a visible XPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int32])
@pytest.mark.parametrize("n,b,mode,other", CASES)
def test_masked_sum(dtype, n, b, mode, other):
    lane = torch.arange(b)
    valid = lane < n
    if mode == 1:
        valid &= lane % 3 != 1
    if mode == 2:
        valid &= (lane & 1) != 0
    src = (lane + 1 if n == 33 else torch.ones_like(lane)).to(dtype)
    expected = torch.where(valid, src.to(torch.float64), float(other)).sum().item()
    out_dtype = torch.int32 if dtype == torch.int32 else torch.float32
    dst = torch.full((17, ), -777, dtype=out_dtype, device="cuda")
    kernel = _masked_sum[(1, )](src.cuda(), dst, n, b, mode, other, num_warps=4, num_stages=1, is_sdnn=False)
    actual = dst.cpu()
    assert kernel.asm["xpubin"] and actual[0].item() == expected
    assert torch.all(actual[1:] == -777)
