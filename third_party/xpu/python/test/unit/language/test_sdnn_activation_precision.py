"""KL3 SDNN activation identities, table windows and observable negation."""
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
def _activation(src, dst, N: tl.constexpr, BLOCK: tl.constexpr, MODE: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(src + i, i < N, 0.)
    if MODE == 0:
        y = x / (1. + tl.exp(-x))
    elif MODE == 1:
        y = tl.sigmoid(x)
    elif MODE == 2:
        y = x * tl.sigmoid(x)
    elif MODE == 3:
        y = x * tl.sigmoid(x * 1.702)
    else:
        y = 1. / (tl.exp(-x) + 1.)
    tl.store(dst + i, y, i < N)


@triton.jit
def _shared(src, dst, other, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(src + i)
    neg = -x
    tl.store(dst + i, x / (1. + tl.exp(neg)))
    tl.store(other + i, neg)


@pytest.mark.parametrize("mode", range(5))
@pytest.mark.parametrize("window", [":0", "-8:8", "-10:5"])
@pytest.mark.parametrize("block,tail", [(256, 13), (8192, 0)])
def test_sdnn_activation(mode, window, block, tail):
    funcs = [
        torch.nn.functional.silu, torch.sigmoid, lambda x: x * torch.sigmoid(x), lambda x: x * torch.sigmoid(1.702 * x),
        torch.sigmoid
    ]
    f = funcs[mode]
    raw = torch.cat([torch.linspace(-s, s, 16384) for s in (3., 8., 40., 128.)])
    raw[:8] = torch.tensor([-0., 0., 1., -1., -8., 8., -16., 16.])
    n = raw.numel() - tail
    x = raw.cuda()
    dst = torch.full_like(x, -999.)
    k = _activation[(triton.cdiv(n, block), )](x, dst, n, block, mode, is_sdnn=True, num_stages=1, num_warps=8,
                                               exp_range=window)
    assert k.metadata.is_sdnn
    got = dst.cpu()
    assert (got[n:] == -999.).all()
    for ref in [f(raw.double()), f(x).cpu()]:
        error = (got[:n].double() - ref[:n]).abs()
        assert error.max().item() < 3e-4, (int((error >= 3e-4).sum()), error.max().item())
    assert torch.equal(x.cpu(), raw)


@pytest.mark.parametrize("block", [256, 1024, 8192])
def test_shared_negative_zero(block):
    raw = torch.tensor([0., -0., -32., 32., -1., 1., 8., -8.]).repeat(block // 4)
    x = raw.cuda()
    dst = torch.full_like(x, -999.)
    other = torch.full_like(x, -999.)
    k = _shared[(2, )](x, dst, other, block, is_sdnn=True, num_warps=8, num_stages=1)
    assert k.metadata.is_sdnn
    assert torch.equal(other.cpu().view(torch.int32), (-raw).view(torch.int32))
    torch.testing.assert_close(dst.cpu(), torch.nn.functional.silu(raw), atol=3.e-4, rtol=0.)
