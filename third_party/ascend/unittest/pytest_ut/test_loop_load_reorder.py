import pytest
import torch
import torch_npu
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton.experimental.tle.language as tle


@triton.jit
def _copy_reorder(src, dst, REORDER: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    for i in tle.range(0, 4, 1, loop_unroll_factor=4, reorder=REORDER):
        value = tl.load(src + i * BLOCK + offsets)
        tl.store(dst + i * BLOCK + offsets, value)


@triton.jit
def _read_after_loop(src, dst, REORDER: tl.constexpr):
    for i in tle.range(0, 4, 1, loop_unroll_factor=4, reorder=REORDER):
        tl.store(src + i, i + 1)
    value = tl.load(src)
    tl.store(dst, value)


@triton.jit
def _copy_with_ascend_barrier(src, dst, REORDER: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    with al.scope(core_mode="vector"):
        for i in tle.range(0, 4, 1, loop_unroll_factor=4, reorder=REORDER):
            value = tl.load(src + i * BLOCK + offsets)
            al.debug_barrier(al.SYNC_IN_VF.VV_ALL)
            tl.store(dst + i * BLOCK + offsets, value)


@pytest.mark.parametrize("reorder", [False, True, 1, 2])
def test_reorder_copy_matches_plain(reorder):
    block = 128
    x = torch.arange(4 * block, dtype=torch.float32, device="npu")
    actual = torch.empty_like(x)

    _copy_reorder[(1, )](x, actual, REORDER=reorder, BLOCK=block)
    torch.npu.synchronize()

    torch.testing.assert_close(actual, x, rtol=0, atol=0)


@pytest.mark.parametrize("reorder", [False, True, 1, 2])
def test_reorder_keeps_read_after_loop(reorder):
    src = torch.zeros(4, dtype=torch.float32, device="npu")
    dst = torch.zeros(1, dtype=torch.float32, device="npu")

    _read_after_loop[(1, )](src, dst, REORDER=reorder)
    torch.npu.synchronize()

    expected = torch.ones(1, dtype=torch.float32, device="npu")
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)


@pytest.mark.parametrize("reorder", [False, True, 1])
def test_reorder_with_ascend_barrier(reorder):
    block = 128
    x = torch.arange(4 * block, dtype=torch.float32, device="npu")
    actual = torch.empty_like(x)

    _copy_with_ascend_barrier[(1, )](x, actual, REORDER=reorder, BLOCK=block)
    torch.npu.synchronize()

    torch.testing.assert_close(actual, x, rtol=0, atol=0)
