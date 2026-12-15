"""P800 converted prefix DMAs must not drop the first lanes of the next SRAM row."""
import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def _periodic_add(x, bias, out, PERIOD: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr, PREFIX: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if PREFIX:
        b = tl.load(bias + i % PERIOD, i < N)
    else:
        b = tl.load(bias + i % PERIOD)
    v = tl.load(x + i)
    tl.store(out + i, v.to(tl.float32) + b.to(tl.float32), i < N)


@pytest.mark.parametrize("period,block", [(7, 256), (31, 256), (32, 256), (33, 256), (47, 1024), (513, 1024),
                                          (769, 1024), (2048, 1024), (4099, 1024)])
@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_periodic_wide_add(period, block, prefix, dtype):
    if not torch.cuda.is_available():
        pytest.skip("requires P800")
    target = triton.runtime.driver.active.get_current_target()
    if target.arch != 3 or target.warp_size != 1:
        pytest.skip("requires KL3")
    size = 6 * block
    length = size - 13
    a = (torch.arange(size) % 29 - 14).to(torch.float32)
    storage = torch.full((max(size, period) + 64, ), 100., dtype=dtype)
    storage[:period] = (torch.arange(period) % 83 + 1).to(dtype)
    expected = a[:length] + storage[torch.arange(length) % period].float()
    x, b = a.cuda(), storage.cuda()
    dst = torch.full((size + 32, ), -777., device='cuda', dtype=torch.float32)
    for _ in range(3):
        dst.fill_(-777.)
        kernel = _periodic_add[(6, )](x, b[:period], dst[:length], period, length, block, prefix, is_sdnn=True)
        assert kernel.metadata.is_sdnn
        actual = dst.cpu()
        assert torch.equal(actual[:length], expected)
        assert (actual[length:] == -777.).all()
    assert torch.equal(b.cpu(), storage)
    assert torch.equal(x.cpu(), a)
