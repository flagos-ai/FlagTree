"""TLE cluster payloads with actual, unresolved device-library math calls."""

import pytest
import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl


@tle.raw.dialect("xpu3", file="raw_target_tanh.xpu")
def raw_vector_tanh(x, y, pid, kind, tiles):
    ...


# TLE raw expects a runtime scalar. Keep kind == 1 as an i32 argument.
@triton.jit(do_not_specialize=["kind", "tiles"])
def _raw_tanh_kernel(X, Y, kind, tiles):
    tle.raw.call(raw_vector_tanh, (X, Y, tl.program_id(0), kind, tiles))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_raw_tanh_device_library(dtype):
    if not torch.cuda.is_available():
        pytest.skip("requires a KL3 device")
    if dtype == torch.float32:
        x = torch.linspace(-20., 20., 65536)
        x[:8] = torch.tensor([0., -0., float('inf'), -float('inf'), float('nan'), 2.**-13, -2.**-13, 2.**-130])
        bits = torch.int32
    else:
        x = torch.arange(65536, dtype=torch.int32).short().view(dtype)
        bits = torch.int16
    kind = (torch.float32, torch.float16, torch.bfloat16).index(dtype)
    a = x.to("cuda:0")
    b = torch.full((x.numel() + 32, ), 42., dtype=dtype, device="cuda:0")
    _raw_tanh_kernel[(8, )](a, b, kind, x.numel() * x.element_size() // 512, num_warps=4, num_stages=1,
                            is_sdnn=False)
    out = b.cpu()
    assert (out[x.numel():] == 42.).all()
    assert torch.equal(a.cpu().view(bits), x.view(bits))
    y = out[:x.numel()]
    ref = x.double().tanh().to(dtype)
    small = x.abs() <= 2.**-12
    saturated = x.abs() >= 16
    assert torch.equal(y[small].view(bits), x[small].view(bits))
    assert torch.equal(y[saturated], x[saturated].sign())
    if dtype == torch.float32:
        torch.testing.assert_close(y, ref, rtol=0.0003, atol=0.0003, equal_nan=True)
    else:
        torch.testing.assert_close(y, ref, rtol=torch.finfo(dtype).eps, atol=0, equal_nan=True)
