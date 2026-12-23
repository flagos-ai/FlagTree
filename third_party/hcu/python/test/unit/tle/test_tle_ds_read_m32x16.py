"""A natural-order LDS tile read as the B operand of a dot lowers to ds_read_m32x16."""

import re

import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton._flagtree_backend import FLAGTREE_BACKEND


def _is_gfx938():
    try:
        target = triton.runtime.driver.active.get_current_target()
    except Exception:
        return False
    return target.arch.split(":")[0] == "gfx938"


pytestmark = [
    pytest.mark.skipif(FLAGTREE_BACKEND != "hcu", reason="requires the FlagTree HCU backend"),
    pytest.mark.skipif(not _is_gfx938(), reason="ds_read_m32x16 lowering is gfx938-only"),
]


@triton.jit
def _pv_kernel(x, p, out, BK: tl.constexpr, DV: tl.constexpr, BH: tl.constexpr):
    buf = tle.gpu.alloc([BK, DV], tl.bfloat16, layout=None, nv_mma_shared_layout=False)
    t = tl.arange(0, BK)
    d = tl.arange(0, DV)
    v = tl.load(x + t[:, None] * DV + d[None, :])
    tl.store(tle.gpu.local_ptr(buf, (t[:, None], d[None, :]), (BK, DV)), v)
    tl.debug_barrier()
    pv = tl.load(p + tl.arange(0, BH)[:, None] * BK + t[None, :])
    kv = tl.load(tle.gpu.local_ptr(buf))
    tl.store(out + tl.arange(0, BH)[:, None] * DV + d[None, :], tl.dot(pv, kv))


def _m32x16_count(asm):
    # Match instructions only; .loc lines carry this file's name.
    return len(re.findall(r"^\s*ds_read_m32x16", asm, re.M))


def _run(enabled):
    BK, DV, BH = 32, 128, 64
    x = torch.randn(BK, DV, device="cuda", dtype=torch.bfloat16)
    p = torch.randn(BH, BK, device="cuda", dtype=torch.bfloat16)
    out = torch.zeros(BH, DV, device="cuda", dtype=torch.float32)
    # kpack=1 gives the kWidth=4 operand the lowering matches; kpack=2 widens
    # it to 8 and falls back to ds_read_b128.
    handle = _pv_kernel[(1, )](x, p, out, BK, DV, BH, num_warps=4, num_stages=1, kpack=1, lds_dot_operands=enabled)
    torch.testing.assert_close(out, p.float() @ x.float(), atol=1e-2, rtol=1e-2)
    return handle.asm["amdgcn"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a device")
def test_m32x16_is_opt_in():
    assert _m32x16_count(_run(enabled=False)) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a device")
def test_m32x16_emitted_and_correct():
    assert _m32x16_count(_run(enabled=True)) > 0
