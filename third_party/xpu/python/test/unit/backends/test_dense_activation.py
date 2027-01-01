"""KL3 dense activation planning, code generation and runtime fallbacks."""
import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def _activation(x, y, B: tl.constexpr, op: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    a = tl.load(x + i)
    if op == 0:
        out = tl.sigmoid(a)
    elif op == 1:
        out = a * tl.sigmoid(a)
    elif op == 2:
        out = tl.sigmoid(a) * a
    elif op == 3:
        out = a / (1. + tl.exp(-a))
    else:
        out = 1. / (2. + tl.exp(-a))
    tl.store(y + i, out)


@triton.jit
def _masked(x, y, n, B: tl.constexpr, silu: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    a = tl.load(x + i, i < n, 0.)
    result = 1. / (1. + tl.exp(-a))
    if silu:
        result *= a
    tl.store(y + i, result, i < n)


@pytest.fixture(autouse=True)
def _kl3():
    if triton.runtime.driver.active.get_current_target().arch != 3:
        pytest.skip("KL3 only")


@pytest.mark.parametrize("block", [1024, 2048, 4096, 8192, 16384, 32768, 65536])
@pytest.mark.parametrize("op", [0, 1, 2])
def test_dense_activation(block, op):
    n = 1 << 20
    x = torch.linspace(-30., 30., n, dtype=torch.float32).cuda()
    expected = torch.sigmoid(x)
    if op:
        expected = expected * x
    old = torch.empty_like(x)
    new = torch.empty_like(x)
    grid = (n // block, )
    ref = _activation[grid](x, old, block, op, dense_activation=False, is_sdnn=False)
    result = _activation[grid](x, new, block, op)
    assert ref.metadata.dense_block == 0 and result.metadata.dense_block == block
    assert result.hash != ref.hash
    assert result.metadata.dense_silu == bool(op)
    assert torch.equal(new.cpu(), old.cpu())
    assert torch.equal(new.cpu(), expected.cpu())


@pytest.mark.parametrize("n", [31, 393216, 786431, 786432, 802816, 983040, 1048576, 1048577, 4194304])
@pytest.mark.parametrize("silu", [False, True])
def test_dense_masked_boundaries(n, silu):
    block = 8192
    x = torch.linspace(-8., 8., n, dtype=torch.float32).cuda()
    expected = torch.sigmoid(x)
    if silu:
        expected = expected * x
    dst = torch.full((n + 16384, ), 711., device=x.device, dtype=x.dtype)
    y = dst[8192:8192 + n]
    grid = (triton.cdiv(n, block), )
    _masked[grid](x, y, n, block, silu, is_sdnn=False)
    assert torch.equal(y.cpu(), expected.cpu())
    assert (dst[:8192].cpu() == 711.).all()
    assert (dst[-8192:].cpu() == 711.).all()
    _masked[grid](x, x, n, block, silu, is_sdnn=False)
    assert torch.equal(x.cpu(), expected.cpu())


@pytest.mark.parametrize("op,kwargs", [(0, {"buffer_size_limit": 512}), (0, {"buffer_size_limit": 2048}), (3, {}),
                                       (4, {})])
def test_dense_keep_user_options_and_rounding(op, kwargs):
    block = 8192
    x = torch.linspace(-4., 4., 1048576, dtype=torch.float32).cuda()
    y = torch.empty_like(x)
    result = _activation[(128, )](x, y, block, op, is_sdnn=False, **kwargs)
    assert result.metadata.dense_block == 0
    expected = torch.sigmoid(x)
    if op == 3:
        expected = x / (1. + torch.exp(-x))
    elif op == 4:
        expected = 1. / (2. + torch.exp(-x))
    torch.testing.assert_close(y.cpu(), expected.cpu(), rtol=3e-4, atol=3e-4)
