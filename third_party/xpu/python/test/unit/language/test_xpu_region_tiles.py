"""Regressions for whole-region tensor state in KL3 unroll control."""
import pytest
import torch
import triton
import triton.language as tl
from torch._inductor.runtime import triton_helpers
from torch._inductor.runtime.triton_helpers import libdevice
from triton.runtime import driver


@pytest.fixture(autouse=True)
def _kl3():
    from triton.compiler.compiler import make_backend
    active = driver.active
    target = getattr(active, "get_current_target_inside", active.get_current_target)()
    if target.arch != 3 or make_backend(target).binary_ext != "xpubin":
        pytest.skip("requires KL3")
    triton_helpers.set_driver_to_gpu()


@triton.jit
def _bucket(x, edges, out, n, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(x + index, index < n)
    slots = triton_helpers.bucketize_binary_search(values, edges, 31, 31, 1, 0, tl.int64, True, None, None, None)
    tl.store(out + index, slots, index < n)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("block", [128, 256, 512])
def test_while_tensor_state(dtype, block):
    x = ((torch.arange(4544) % 141) - 71).to(dtype)
    edges = (torch.arange(31) * 3 - 41).to(dtype)
    ref = torch.bucketize(x, edges, right=True)
    out = torch.full((4608, ), -91, dtype=torch.int64, device="cuda")
    _bucket[(triton.cdiv(x.numel(), block), )](x.cuda(), edges.cuda(), out, x.numel(), block, num_stages=1)
    cpu = out.cpu()
    assert torch.equal(cpu[:x.numel()], ref)
    assert torch.all(cpu[x.numel():] == -91)


@triton.jit
def _guarded_any(a, b, out, N: tl.constexpr, W: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0) + tl.arange(0, 1)[:, None]
    found = tl.full([1, B], False, tl.int1)
    for offset in range(0, W, B):
        col = offset + tl.arange(0, B)[None, :]
        pos = row * W + col
        active = (col < W) & (pos < N) & (row < 43)
        x = tl.load(a + (pos % N), active, other=0., eviction_policy="evict_last").to(tl.float32)
        y = tl.load(b + (pos % N), active, other=0., eviction_policy="evict_last").to(tl.float32)
        hit = tl.where(pos < N, libdevice.isinf(x + y).to(tl.int1), False)
        found = tl.where((col < W) & (row < 43), found | hit, found)
    tl.store(out + row, triton_helpers.any(found.to(tl.int8), 1)[:, None], row < 43)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("block", [128, 2048])
def test_guarded_whole_buffer_transfer(dtype, block):
    n, width = 345600, 8038
    x = torch.zeros(n, dtype=dtype)
    y = torch.zeros_like(x)
    x[2048] = float("inf")
    y[2 * width - 1] = -float("inf")
    x[-1] = float("inf")
    expected = torch.zeros(43, dtype=torch.bool)
    expected[[0, 1, 42]] = True
    out = torch.full((128, ), 165, dtype=torch.uint8, device="cuda")
    _guarded_any[(43, )](x.cuda(), y.cuda(), out.view(torch.bool), n, width, block, num_warps=16, num_stages=1,
                         debug=True, sanitize_overflow=False)
    cpu = out.cpu()
    assert torch.equal(cpu[:43].view(torch.bool), expected)
    assert torch.all(cpu[43:] == 165)


@triton.jit
def _exclusive_prefix(src, dst, WIDTH: tl.constexpr):
    i = tl.arange(0, WIDTH)
    x = tl.load(src + i, i < WIDTH, other=0)
    tl.store(dst + i, tl.cumsum(x, axis=0) - x, i < WIDTH)


@pytest.mark.parametrize("width", [1, 2])
def test_exclusive_prefix_ownership(width):
    # The upper level of a hierarchical scan can contain just one tile.
    src = torch.tensor([99, 7], dtype=torch.int64, device="cuda")
    out = torch.full((64, ), -1, dtype=torch.int64, device="cuda")
    _exclusive_prefix[(1, )](src, out, width)
    expected = torch.full((64, ), -1, dtype=torch.int64)
    expected[:width] = torch.tensor([0, 99])[:width]
    assert torch.equal(out.cpu(), expected)
