"""Keep single-precision scalar erf out of the software FP64 division path."""
import pytest
import torch
import triton
import triton.language as tl
from triton.runtime import driver
from torch._inductor.runtime.triton_helpers import libdevice


@triton.jit
def _erf_block(x, out, size, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < size
    value = tl.load(x + index, valid, other=0.)
    tl.store(out + index, libdevice.erf(value), valid)


def test_scalar_fp32_erf_on_p800():
    if (not torch.cuda.is_available() or type(driver.active).__module__ != "triton.backends.xpu.driver"
            or driver.active.get_current_target().arch != 3):
        pytest.skip("requires P800")

    # One element per core exercises the scalar libdevice implementation.
    half_values = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.float16)
    edge = torch.tensor([0., -0., float("inf"), -float("inf"), float("nan")], dtype=torch.float32)
    inputs = torch.cat((half_values.float(), edge))
    device_inputs = inputs.cuda()
    out = torch.empty_like(device_inputs)
    kernel = _erf_block[(triton.cdiv(inputs.numel(), 64), )](device_inputs, out, inputs.numel(), BLOCK=64,
                                                             is_sdnn=False)
    if kernel.asm.get("llir"):
        assert "fdiv double" not in kernel.asm["llir"]
    actual = out.cpu()
    torch.testing.assert_close(actual.double(), inputs.double().erf(), atol=6e-7, rtol=0., equal_nan=True)
    assert actual[-5:-3].signbit().tolist() == [False, True]
