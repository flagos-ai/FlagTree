"""Hopper narrow FP8 dots preserve native K32 accumulation."""

import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def _narrow_dot(a, b, out, N: tl.constexpr, K: tl.constexpr):
    rows = tl.arange(0, 64)
    reduction = tl.arange(0, K)
    columns = tl.arange(0, N)
    lhs = tl.load(a + rows[:, None] * K + reduction[None, :])
    rhs = tl.load(b + reduction[:, None] * 16 + columns[None, :])
    result = tl.dot(lhs, rhs, out_dtype=tl.float32)
    tl.store(out + rows[:, None] * N + columns[None, :], result)


@pytest.mark.parametrize("torch_dtype,ptx_dtype", [("float8_e4m3fn", "e4m3"), ("float8_e5m2", "e5m2")],
                         ids=["e4m3", "e5m2"])
@pytest.mark.parametrize("warps", [4, 8])
@pytest.mark.parametrize("reduction", [32, 128, 256])
def test_native_fp8_n8_accumulation(torch_dtype, ptx_dtype, warps, reduction):
    if not torch.cuda.is_available() or torch.version.cuda is None:
        pytest.skip("Requires Hopper FP8 WGMMA")
    target = triton.runtime.driver.active.get_current_target()
    if target.backend != "cuda" or target.arch != 90:
        pytest.skip("Requires Hopper FP8 WGMMA")

    dtype = getattr(torch, torch_dtype)
    generator = torch.Generator(device="cuda").manual_seed(1293)
    a = torch.randn((64, reduction), device="cuda", dtype=torch.bfloat16, generator=generator).to(dtype)
    b = torch.randn((reduction, 16), device="cuda", dtype=torch.bfloat16, generator=generator).to(dtype)
    narrow = torch.empty((64, 8), device="cuda", dtype=torch.float32)
    wide = torch.empty((64, 16), device="cuda", dtype=torch.float32)
    narrow_kernel = _narrow_dot[(1, )](a, b, narrow, 8, reduction, num_warps=warps, enable_fp_fusion=False)
    # A single warp group keeps the reference instruction width at N=16.
    wide_kernel = _narrow_dot[(1, )](a, b, wide, 16, reduction, num_warps=4, enable_fp_fusion=False)
    assert f"wgmma.mma_async.sync.aligned.m64n8k32.f32.{ptx_dtype}.{ptx_dtype}" in narrow_kernel.asm["ptx"]
    assert f"wgmma.mma_async.sync.aligned.m64n16k32.f32.{ptx_dtype}.{ptx_dtype}" in wide_kernel.asm["ptx"]
    assert torch.equal(narrow.view(torch.int32), wide[:, :8].contiguous().view(torch.int32))
