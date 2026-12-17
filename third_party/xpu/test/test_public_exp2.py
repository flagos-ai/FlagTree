import pytest
import torch
import triton
import triton.language as tl
from triton.language.extra.xpu import libdevice


@triton.jit
def public_exp2(x, y, n: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.load(x + i, i < n, other=0.0)
    tl.store(y + i, libdevice.exp2(v), i < n)


def test_kl3_public_exp2():
    if triton.runtime.driver.active.get_current_target().arch != 3:
        pytest.skip("requires KL3")
    gen = torch.Generator().manual_seed(61)
    half = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.float16).float()
    random = torch.rand(524288, generator=gen) * 280.0 - 152.0
    edges = torch.tensor([-150., -149., -127., -126., 0., 1., 127., 128.])
    values = torch.cat([half, random, edges, edges.nextafter(torch.full_like(edges, float("-inf"))),
                        edges.nextafter(torch.full_like(edges, float("inf")))])
    expected = torch.exp2(values.double()).float()
    x = values.cuda()
    out = torch.empty_like(x)
    public_exp2[(triton.cdiv(x.numel(), 256),)](x, out, x.numel(), 256, is_sdnn=False)
    actual = out.cpu()
    both = actual.isfinite() & expected.isfinite()
    ulp = (actual[both].view(torch.int32).long() - expected[both].view(torch.int32).long()).abs()
    errors = {"max_ulp": int(ulp.max()), "bad_ulp": int((ulp > 1).sum()),
              "classification": int((actual.isnan() != expected.isnan()).sum() +
                                    (actual.isposinf() != expected.isposinf()).sum() +
                                    (actual.isneginf() != expected.isneginf()).sum()),
              "n": values.numel()}
    assert errors["max_ulp"] <= 1 and errors["classification"] == 0, errors
