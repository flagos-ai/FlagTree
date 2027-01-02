"""Regression for the XPU3 cluster launch geometry used by tile lowering."""
import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def _copy_blocks(x, y, COUNT: tl.constexpr, BLOCK: tl.constexpr):
    for i in range(tl.program_id(0), COUNT // BLOCK, tl.num_programs(0)):
        offsets = i * BLOCK + tl.arange(0, BLOCK)
        tl.store(y + offsets, tl.load(x + offsets))


@pytest.mark.parametrize("cores", [64, 32])
def test_cluster_core_num(cores):
    # Extra storage on both sides makes the former 64-core overrun observable
    # without accessing unallocated memory. Test the same grid in both cases.
    block = 32768
    count = 32 * block
    x = (torch.arange(count + block) % 1023).half().cuda()
    y = torch.full_like(x, -1)
    kernel = _copy_blocks[(6, )](x, y, count, block, num_warps=4, buffer_size_limit=2048, core_num=cores)
    assert kernel.metadata.core_num == cores
    assert torch.equal(y[:count], x[:count])
    assert y[count:].eq(-1).all().item()
