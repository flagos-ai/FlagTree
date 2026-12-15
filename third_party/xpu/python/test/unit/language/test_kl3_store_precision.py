"""Exercise RNE through SDNN independently of the cluster conversion passes."""
import pytest
import torch

import triton
import triton.language as tl


@pytest.fixture(scope="module", autouse=True)
def kl3():
    if not torch.cuda.is_available():
        pytest.skip("requires P800")
    t = triton.runtime.driver.active.get_current_target()
    if (t.arch, t.warp_size) != (3, 1):
        pytest.skip("requires KL3")


@triton.jit
def _affine(x, y, a, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(y + idx, tl.load(x + idx) * a + 1.)


@triton.jit
def _convert(x, y, n: tl.constexpr, BLOCK: tl.constexpr, WIDEN: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x + idx, idx < n, 0.)
    if WIDEN:
        v = v.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
    tl.store(y + idx, v, idx < n)


def _compare(actual, expected):
    word = torch.int32 if actual.dtype == torch.float32 else torch.int16
    equal = (actual.view(word) == expected.view(word)) | (actual.isnan() & expected.isnan())
    assert equal.all(), (int((~equal).sum()), actual[~equal][:6], expected[~equal][:6])


@pytest.mark.parametrize("a", [2., 3., -3., 0.5])
@pytest.mark.parametrize("block", [256, 1024, 8192])
def test_sdnn_affine_rounding(a, block):
    raw = torch.arange(-256, 256, dtype=torch.float32).bfloat16().repeat(32)
    x = raw.cuda()
    before = torch.full(raw.shape, -999., device="cuda")
    stored = torch.full_like(x, -999.)
    for y in (before, stored):
        k = _affine[(x.numel() // block, )](x, y, a, BLOCK=block, is_sdnn=True)
        assert k.metadata.is_sdnn
    _compare(before.cpu(), raw.float() * a + 1.)
    _compare(stored.cpu(), before.cpu().bfloat16())
    _compare(x.cpu(), raw)


@pytest.mark.parametrize("block", [256, 1024, 8192])
@pytest.mark.parametrize("tail", [0, 13])
@pytest.mark.parametrize("widen", [False, True])
def test_sdnn_conversion_bits(block, tail, widen):
    # Cross each BF16 exponent and retained mantissa with both sides of a
    # midpoint. Include subnormals, sNaN, qNaN, infinities, signed zero and overflow.
    hi = torch.arange(1 << 16, dtype=torch.int64)[:, None] << 16
    low = torch.tensor([0, 1, 0x7fff, 0x8000, 0x8001, 0xffff])
    raw = (hi | low).int().flatten().view(torch.float32)
    n = raw.numel() - tail
    out = torch.full((raw.numel() + 256, ), -999., dtype=torch.float32 if widen else torch.bfloat16, device="cuda")
    k = _convert[(triton.cdiv(n, block), )](raw.cuda(), out, n, block, widen, is_sdnn=True)
    assert k.metadata.is_sdnn
    expected = raw[:n].bfloat16().to(out.dtype)
    got = out.cpu()
    _compare(got[:n], expected)
    assert (got[n:] == -999.).all()
