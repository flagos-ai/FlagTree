"""非 2 幂次 TLE tensor descriptor 在 GCU400 上的前端诊断测试。

上游 TLE 前端目前将逻辑非 2 幂 block_shape 的 tensor descriptor 限制为
NVIDIA 后端：

    TLE logical descriptors with non-power-of-two block shapes require the
    NVIDIA backend; got backend 'enflame'

kurama 侧已具备 ``ConvertTMACopyOp`` lowering 及结构 lit 测试，因此上游放开
门控后应在此文件补充正向 descriptor copy 用例；当前仅固定被拒绝 shape 下
可读、无 abort、无下游崩溃的诊断信息。
"""

import importlib.util
import os

import pytest
import torch
import triton
import triton.language as tl

if importlib.util.find_spec("triton.backends.enflame") is None:
    import triton_gcu.triton  # noqa: F401  (register GCU backend)
from torch_gcu import transfer_to_gcu  # noqa: F401  (enables .gcu() on tensors)
import triton.experimental.tle.language as tle

# Recompile on every launch: IR assertions must inspect freshly lowered IR.
os.environ.setdefault("TRITON_ALWAYS_COMPILE", "1")

from _non_pow2_helpers import (  # noqa: E402
    L2,
    _device_guard,
    exception_text as _exception_text,
)


@triton.jit
def _descriptor_nonpow2_kernel(x_ptr, BM: tl.constexpr, BN: tl.constexpr, N: tl.constexpr):
    desc = tl.make_tensor_descriptor(
        x_ptr, shape=[BM, N], strides=[N, 1], block_shape=[BM, BN])
    # Reached once the frontend gate is relaxed: copy into an explicit-layout
    # non-power-of-two-leading-dimension SMEM buffer.
    buf = tle.gpu.alloc((16, 64), dtype=tl.float32, layout=L2,
                        scope=tle.gpu.smem, nv_mma_shared_layout=False)
    tle.gpu.copy(desc, buf, [16, 64], [0, 0])


@pytest.mark.parametrize(
    "bm, bn",
    [(16, 48), (48, 16), (48, 80)],
    ids=["bn48", "bm48", "bm48_bn80"],
)
def test_logical_descriptor_nonpow2_rejected_on_enflame(bm, bn):
    x = torch.zeros((64, 64), device="cuda", dtype=torch.float32)
    with pytest.raises(Exception) as excinfo:
        _descriptor_nonpow2_kernel[(1,)](x, BM=bm, BN=bn, N=64, num_warps=1)
    text = _exception_text(excinfo.value)
    assert "TLE logical descriptors with non-power-of-two block shapes require the NVIDIA backend" in text
    assert "enflame" in text
