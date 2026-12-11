import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle


@triton.jit
def _masked_copy_kernel(src, dst, read_count, write_count, BLOCK: tl.constexpr, OTHER: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    buf = tle.gpu.alloc((BLOCK, ), dtype=tl.float32, nv_mma_shared_layout=False)
    tle.gpu.copy(src + offsets, buf, (BLOCK, ), mask=offsets < read_count, other=OTHER)
    tle.gpu.copy(buf, dst + offsets, (BLOCK, ), mask=offsets < write_count)


@pytest.mark.skip_if_tle_unsupported("gpu.alloc", "gpu.copy")
@pytest.mark.parametrize("other", [None, -7.0, float("-inf")])
def test_masked_copy_roundtrip(other, device):
    block = 256
    read_count, write_count = 137, 213
    src = torch.arange(1, block + 1, device=device, dtype=torch.float32)
    dst = torch.full_like(src, 99.0)
    _masked_copy_kernel[(1, )](src, dst, read_count, write_count, BLOCK=block, OTHER=other, num_warps=4)

    expected = src.cpu()
    expected[read_count:write_count] = 0.0 if other is None else other
    expected[write_count:] = 99.0
    torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
