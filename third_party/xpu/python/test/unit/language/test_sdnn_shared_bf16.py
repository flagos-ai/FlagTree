"""A direct BF16 load can have both narrow arithmetic and wide users."""
import pytest
import torch
import triton
import triton.language as tl
from triton._C import libtriton


@triton.jit
def _shared(src, rhs, dst, B: tl.constexpr, OP: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(src + i)
    y = tl.load(rhs + i)
    if OP == 0:
        z = x * x
    elif OP == 1:
        z = x * y
    elif OP == 2:
        z = x + y
    else:
        z = y - x
    tl.store(dst + i, x.to(tl.float32) + z.to(tl.float32))


@pytest.mark.skipif(not hasattr(libtriton, "xpu") or not torch.cuda.is_available(), reason="requires a visible XPU")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("block", [256, 1024])
@pytest.mark.parametrize("op", [0, 1, 2, 3])
def test_shared_load_preserves_rounding(dtype, block, op):
    target = triton.runtime.driver.active.get_current_target()
    if (target.arch, target.warp_size) != (3, 1):
        pytest.skip("requires KL3")
    rng = torch.Generator().manual_seed(42)
    x, y = (torch.randn(4 * block, generator=rng).to(dtype) for _ in range(2))
    z = (x * x, x * y, x + y, y - x)[op]
    wide = (x.float() * x.float(), x.float() * y.float(), x.float() + y.float(), y.float() - x.float())[op]
    ref = x.float() + z.float()
    if dtype == torch.bfloat16:
        assert torch.count_nonzero(ref != x.float() + wide).item() > 0
    dst = torch.full((4 * block + 16, ), -711., device="cuda")
    kernel = _shared[(4, )](x.cuda(), y.cuda(), dst, block, op, is_sdnn=True, num_warps=8, num_stages=1)
    assert kernel.metadata.is_sdnn and kernel.asm["xpubin"]
    result = dst.cpu()
    assert torch.all(result[4 * block:] == -711.)
    assert torch.equal(result[:4 * block], ref)
