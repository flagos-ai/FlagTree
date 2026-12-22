"""非 2 幂次 TLE ``alloc(init_value=...)`` 初始化确定性测试（GCU400）。

逻辑非 2 幂矩阵路径（flagtree #1161）上游尚未放开，因此这里覆盖
kurama 可用的物理 / 显式 layout 路径：
  * rank-2 显式 swizzled layout 使用匹配的 register tile 初始化；
  * rank-3 显式 layout 配合非 2 幂 stage 数，包括广播形式（2-D 初始化器
    复制到每个 stage）和逐 stage 形式（3-D 初始化器，多余尾 stage 忽略）；
  * 重复启动 kernel 会覆盖已有 DSM 数据（无陈旧残留）；
  * 2 幂 stage 数的整块 3-D 初始化器。

上游 CommonIR 的 ``tile.store`` verifier 目前拒绝非 2 幂 3-D 初始化器
（"requires a full-buffer tensor with matching shape and element type"），
因此非 2 幂 stage 用例在 CommonIR 模式下为 strict xfail。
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
    COMMON_IR_ENABLED,
    L2,
    L3,
    _device_guard,
    assert_exact as _assert_exact,
    stage_ir as _stage_ir,
)


@triton.jit
def _init_rank2_kernel(out_ptr, VAL: tl.constexpr):
    buf = tle.gpu.alloc((16, 16), dtype=tl.float32, layout=L2,
                        scope=tle.gpu.smem,
                        init_value=tl.full((16, 16), VAL, tl.float32),
                        nv_mma_shared_layout=False)
    r = tl.arange(0, 16)[:, None]
    c = tl.arange(0, 16)[None, :]
    v = tl.load(tle.gpu.local_ptr(buf, (r + c * 0, c + r * 0)))
    tl.store(out_ptr + r * 16 + c, v)


@triton.jit
def _init_stage_broadcast_kernel(out_ptr, STAGES: tl.constexpr, VAL: tl.constexpr):
    buf = tle.gpu.alloc((STAGES, 16, 16), dtype=tl.float32, layout=L3,
                        scope=tle.gpu.smem,
                        init_value=tl.full((16, 16), VAL, tl.float32),
                        nv_mma_shared_layout=False)
    r = tl.arange(0, 16)[:, None]
    c = tl.arange(0, 16)[None, :]
    for s in tl.range(0, STAGES):
        sl = buf.slot(s)
        v = tl.load(tle.gpu.local_ptr(sl, (r + c * 0, c + r * 0)))
        tl.store(out_ptr + s * 256 + r * 16 + c, v)


@triton.jit
def _init_stage_3d_kernel(out_ptr, STAGES: tl.constexpr,
                          INIT_STAGES: tl.constexpr, BASE: tl.constexpr):
    si = tl.arange(0, INIT_STAGES)[:, None, None]
    mi = tl.arange(0, 16)[None, :, None]
    ni = tl.arange(0, 16)[None, None, :]
    init = (si + mi * 0 + ni * 0).to(tl.float32) + BASE
    buf = tle.gpu.alloc((STAGES, 16, 16), dtype=tl.float32, layout=L3,
                        scope=tle.gpu.smem, init_value=init,
                        nv_mma_shared_layout=False)
    r = tl.arange(0, 16)[:, None]
    c = tl.arange(0, 16)[None, :]
    for s in tl.range(0, STAGES):
        sl = buf.slot(s)
        v = tl.load(tle.gpu.local_ptr(sl, (r + c * 0, c + r * 0)))
        tl.store(out_ptr + s * 256 + r * 16 + c, v)


def test_init_value_rank2_explicit_layout():
    out = torch.zeros((16, 16), device="cuda", dtype=torch.float32)
    compiled = _init_rank2_kernel[(1,)](out, VAL=7.0, num_warps=1)
    _assert_exact(out, torch.full((16, 16), 7.0, device="cuda"))
    gcuir = _stage_ir(compiled, "gcuir")
    assert "memref<16x16xf32" in gcuir


def test_init_value_rank2_overwrites_stale():
    out = torch.zeros((16, 16), device="cuda", dtype=torch.float32)
    _init_rank2_kernel[(1,)](out, VAL=3.0, num_warps=1)
    _assert_exact(out, torch.full((16, 16), 3.0, device="cuda"))
    _init_rank2_kernel[(1,)](out, VAL=11.0, num_warps=1)
    _assert_exact(out, torch.full((16, 16), 11.0, device="cuda"))


@pytest.mark.parametrize("stages", [3, 5], ids=lambda v: str(v))
@pytest.mark.xfail(COMMON_IR_ENABLED, strict=True,
                   reason="upstream CommonIR requires full-buffer init shape; "
                          "non-power-of-two stage count is unrepresentable")
def test_init_value_stage_broadcast_nonpow2(stages):
    out = torch.zeros((stages, 16, 16), device="cuda", dtype=torch.float32)
    compiled = _init_stage_broadcast_kernel[(1,)](
        out, STAGES=stages, VAL=4.0, num_warps=1)
    _assert_exact(out, torch.full((stages, 16, 16), 4.0, device="cuda"))
    gcuir = _stage_ir(compiled, "gcuir")
    assert f"memref<{stages}x16x16xf32, 2>" in gcuir


@pytest.mark.parametrize("stages, init_stages", [(3, 4), (5, 8)],
                         ids=["3of4", "5of8"])
@pytest.mark.xfail(COMMON_IR_ENABLED, strict=True,
                   reason="upstream CommonIR requires full-buffer init shape; "
                          "non-power-of-two stage count is unrepresentable")
def test_init_value_stage_per_stage_nonpow2(stages, init_stages):
    out = torch.zeros((stages, 16, 16), device="cuda", dtype=torch.float32)
    compiled = _init_stage_3d_kernel[(1,)](
        out, STAGES=stages, INIT_STAGES=init_stages, BASE=10.0, num_warps=1)
    for s in range(stages):
        _assert_exact(out[s], torch.full((16, 16), float(s + 10), device="cuda"))
    gcuir = _stage_ir(compiled, "gcuir")
    assert f"memref<{stages}x16x16xf32, 2>" in gcuir


def test_init_value_stage_full_pow2():
    if not COMMON_IR_ENABLED:
        pytest.skip("legacy TTGIR lowers a rank-3 ttg.local_alloc initializer "
                    "through a GCU path that is not supported (aborts in "
                    "make_gcuir); CommonIR covers this case")
    stages = 4
    out = torch.zeros((stages, 16, 16), device="cuda", dtype=torch.float32)
    compiled = _init_stage_3d_kernel[(1,)](
        out, STAGES=stages, INIT_STAGES=stages, BASE=5.0, num_warps=1)
    for s in range(stages):
        _assert_exact(out[s], torch.full((16, 16), float(s + 5), device="cuda"))
    gcuir = _stage_ir(compiled, "gcuir")
    assert f"memref<{stages}x16x16xf32, 2>" in gcuir
