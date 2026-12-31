import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def _exp2_kernel(src, dst, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst + i, tl.math.exp2(tl.load(src + i)))


def _run(values, block):
    x = values.cuda()
    y = torch.full_like(x, float("nan"))
    _exp2_kernel[(x.numel() // block, )](x, y, block, num_warps=8, num_stages=1, is_sdnn=False)
    return y.cpu()


@pytest.mark.parametrize("block", [256, 8192])
def test_kl3_cluster_fp32_exp2(block):
    if not torch.cuda.is_available() or triton.runtime.driver.active.get_current_target().arch != 3:
        pytest.skip("requires a KL3 device")

    values = torch.linspace(-3, 3, 65536, dtype=torch.float32)
    anchors = [-3., -1., 0., 1., 3., 120., -120., float("-inf"), float("inf"), float("nan")]
    values[:len(anchors)] = torch.tensor(anchors)
    expected = values.double().exp2().float()
    actual = _run(values, block)
    torch.testing.assert_close(actual, expected, rtol=8e-6, atol=0, equal_nan=True)
