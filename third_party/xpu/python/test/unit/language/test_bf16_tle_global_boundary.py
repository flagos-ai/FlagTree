import pytest
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def bf16_gelu(X, B, Y, raw, out, N: tl.constexpr, R: tl.constexpr,
              GLOBAL_INPUT: tl.constexpr, GLOBAL_OUTPUT: tl.constexpr):
    row = tl.program_id(0) * R
    data = tle.gpu.alloc([R, N], dtype=tl.bfloat16, scope=tle.gpu.lmem)
    bias = tle.gpu.alloc([N], dtype=tl.bfloat16, scope=tle.gpu.lmem)
    rows = tl.broadcast_to(tl.arange(0, R)[:, None], (R, N))
    cols = tl.broadcast_to(tl.arange(0, N)[None, :], (R, N))
    p = tle.gpu.local_ptr(data, (rows, cols))
    bp = tle.gpu.local_ptr(bias, (tl.arange(0, N),))
    tle.gpu.copy(B, bias, [N], [0])
    if GLOBAL_INPUT:
        x = tl.load(raw + (row + rows) * N + cols)
    else:
        tle.gpu.copy(X, data, [R, N], [row, 0])
        x = tl.load(p)
    x_fp32 = x.to(tl.float32) + tl.load(bp)[None, :].to(tl.float32)
    tl.store(p, x_fp32.to(tl.bfloat16))
    z = tl.load(p).to(tl.float32)
    u = 0.7978845608028654 * (z + 0.044715 * z * z * z)
    y = z * tl.sigmoid(2.0 * u)
    if GLOBAL_OUTPUT:
        tl.store(out + (row + rows) * N + cols, y.to(tl.bfloat16))
    else:
        tl.store(p, y.to(tl.bfloat16))
        tle.gpu.copy(data, Y, [R, N], [row, 0])



@pytest.mark.parametrize("global_input", [False, True], ids=["dma_in", "gm_in"])
@pytest.mark.parametrize("global_output", [False, True], ids=["dma_out", "gm_out"])
@pytest.mark.parametrize("m,n,r,seed,offset", [(64, 1024, 4, 61, 0), (32, 512, 8, 103, 16)])
def test_bf16_tle_global_boundary(global_input, global_output, m, n, r, seed, offset):
    if triton.runtime.driver.active.get_current_target().arch != 3:
        pytest.skip("requires KL3")
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(m, n, generator=gen).to(torch.bfloat16)
    bias = torch.randn(n, generator=gen).to(torch.bfloat16)
    expected = F.gelu((x + bias).float(), approximate="tanh").bfloat16()
    edge = n + offset
    backing = torch.full((2 * edge + x.numel(),), 93, dtype=x.dtype, device="cuda")
    src = backing[edge:-edge].view(m, n)
    src.copy_(x)
    guarded = torch.full_like(backing, -777)
    dst = guarded[edge:-edge].view(m, n)
    b = bias.cuda()
    xd = TensorDescriptor.from_tensor(src, [r, n])
    bd = TensorDescriptor.from_tensor(b, [n])
    yd = TensorDescriptor.from_tensor(dst, [r, n])
    bf16_gelu[(m // r,)](xd, bd, yd, src, dst, n, r, global_input,
                         global_output, num_warps=4, num_stages=1)
    torch.testing.assert_close(dst.cpu().float(), expected.float(), rtol=0.003, atol=0.03)
    assert torch.equal(src.cpu(), x)
    assert torch.equal(b.cpu(), bias)
    for guard, sentinel in [(backing, 93), (guarded, -777)]:
        assert (guard[:edge].cpu() == sentinel).all()
        assert (guard[-edge:].cpu() == sentinel).all()
