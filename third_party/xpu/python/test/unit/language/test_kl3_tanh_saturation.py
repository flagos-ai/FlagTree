import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton.language.extra.xpu import libdevice
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _regular(src, dst, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(dst + i, libdevice.tanh(tl.load(src + i)))


@triton.jit
def _local(src, dst, ROWS: tl.constexpr, COLS: tl.constexpr):
    buf = tle.gpu.alloc([ROWS, COLS], dtype=tl.float32, scope=tle.gpu.lmem)
    rows = tl.broadcast_to(tl.arange(0, ROWS)[:, None], (ROWS, COLS))
    cols = tl.broadcast_to(tl.arange(0, COLS)[None, :], (ROWS, COLS))
    ptr = tle.gpu.local_ptr(buf, (rows, cols))
    start = tl.program_id(0) * ROWS
    tle.gpu.copy(src, buf, [ROWS, COLS], [start, 0])
    tl.store(ptr, libdevice.tanh(tl.load(ptr)))
    tle.gpu.copy(buf, dst, [ROWS, COLS], [start, 0])


def _inputs():
    # Cover both zeros, the subnormal/normal transition, and both neighbors
    # of each branch threshold, even when not representable in binary16.
    edges = torch.tensor([0, 1, 0x007fffff, 0x00800000, 0x33800000,
                          0x397fffff, 0x39800000, 0x39800001,
                          0x3d7fffff, 0x3d800000, 0x3d800001,
                          0x417fffff, 0x41800000, 0x41800001,
                          0x7f7fffff, 0x7f800000, 0x7fc12345],
                         dtype=torch.int32).view(torch.float32)
    edges = torch.cat((edges, -edges))
    block = edges.repeat(triton.cdiv(1024, edges.numel()))[:1024]
    half_patterns = torch.arange(65536, dtype=torch.int32).short().view(torch.float16)
    near_zero = torch.linspace(-0.125, 0.125, 8192)
    moderate = torch.linspace(-16., 16., 8192)
    bits = torch.randint(-2**31, 2**31, (8192,), dtype=torch.int32,
                         generator=torch.Generator().manual_seed(61))
    return torch.cat((half_patterns.float(), block, near_zero, moderate, bits.view(torch.float32)))


@pytest.mark.parametrize("local", [False, True], ids=["regular", "tle"])
@pytest.mark.parametrize("scalar", [False, True], ids=["default", "scalar"])
def test_kl3_tanh_saturation(local, scalar):
    if not torch.cuda.is_available():
        pytest.skip("requires KL3")
    target = triton.runtime.driver.active.get_current_target()
    if target.arch != 3 or target.warp_size != 1:
        pytest.skip("requires KL3")

    x = _inputs()
    src = x.cuda()
    dst = torch.full_like(src, 42.)
    if local:
        rows, cols = 8, 128
        inp, out = [TensorDescriptor.from_tensor(v.reshape(-1, cols), [rows, cols]) for v in (src, dst)]
        _local[(x.numel() // (rows * cols),)](
            inp, out, rows, cols, isCloseVectorization=scalar, num_warps=8, num_stages=1
        )
    else:
        _regular[(x.numel() // 128,)](src, dst, 128, isCloseVectorization=scalar, num_warps=4)
    got = dst.cpu()
    ref = x.double().tanh().float()
    torch.testing.assert_close(got, ref, rtol=2e-6, atol=1e-7, equal_nan=True)
    tiny = x.abs() <= 2.**-12
    assert torch.equal(got[tiny].view(torch.int32), x[tiny].view(torch.int32))
    saturated = x.abs() >= 16
    assert torch.equal(got[saturated], x[saturated].sign())

@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_kl3_tanh_narrow(dtype, scalar):
    if not torch.cuda.is_available():
        pytest.skip("requires KL3")
    target = triton.runtime.driver.active.get_current_target()
    if target.arch != 3 or target.warp_size != 1:
        pytest.skip("requires KL3")
    x = torch.arange(65536, dtype=torch.int32).short().view(dtype)
    src = x.cuda()
    out = torch.empty_like(src)
    _regular[(x.numel() // 128,)](src, out, 128, isCloseVectorization=scalar, num_warps=4)
    got = out.cpu()
    ref = x.double().tanh().to(dtype)
    torch.testing.assert_close(got, ref, rtol=torch.finfo(dtype).eps, atol=0, equal_nan=True)
    tiny = x.float().abs() <= 2.**-12
    assert torch.equal(got[tiny].view(torch.int16), x[tiny].view(torch.int16))
    saturated = x.float().abs() >= 16
    assert torch.equal(got[saturated], x[saturated].sign())
