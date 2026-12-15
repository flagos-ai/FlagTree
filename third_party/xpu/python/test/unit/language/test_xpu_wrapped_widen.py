"""P800 converted prefix DMAs must not drop the first lanes of the next SRAM row."""
import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def _periodic_add(x, bias, out, PERIOD: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr, PREFIX: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if PREFIX:
        b = tl.load(bias + i % PERIOD, i < N)
    else:
        b = tl.load(bias + i % PERIOD)
    v = tl.load(x + i)
    tl.store(out + i, v.to(tl.float32) + b.to(tl.float32), i < N)


@pytest.mark.parametrize("period,block", [(7, 256), (31, 256), (32, 256), (33, 256), (47, 1024), (513, 1024),
                                          (769, 1024), (2048, 1024), (4099, 1024)])
@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_periodic_wide_add(period, block, prefix, dtype):
    if not torch.cuda.is_available():
        pytest.skip("requires P800")
    target = triton.runtime.driver.active.get_current_target()
    if target.arch != 3 or target.warp_size != 1:
        pytest.skip("requires KL3")
    size = 6 * block
    length = size - 13
    a = (torch.arange(size) % 29 - 14).to(torch.float32)
    storage = torch.full((max(size, period) + 64, ), 100., dtype=dtype)
    storage[:period] = (torch.arange(period) % 83 + 1).to(dtype)
    expected = a[:length] + storage[torch.arange(length) % period].float()
    x, b = a.cuda(), storage.cuda()
    dst = torch.full((size + 32, ), -777., device='cuda', dtype=torch.float32)
    for _ in range(3):
        dst.fill_(-777.)
        kernel = _periodic_add[(6, )](x, b[:period], dst[:length], period, length, block, prefix, is_sdnn=True)
        assert kernel.metadata.is_sdnn
        actual = dst.cpu()
        assert torch.equal(actual[:length], expected)
        assert (actual[length:] == -777.).all()
    assert torch.equal(b.cpu(), storage)
    assert torch.equal(x.cpu(), a)


@pytest.mark.parametrize("period,prefix", [(513, False), (513, True), (2048, False)])
def test_widening_dma_lowering(tmp_path, monkeypatch, period, prefix):
    """Check the converted DMA and its row split without a device."""
    from triton._C import libtriton
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource
    if not hasattr(libtriton, "xpu"):
        pytest.skip("requires an XPU build")

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TRITON_REPRODUCER_PATH", str(tmp_path / "widen"))
    src = ASTSource(_periodic_add, {"x": "*fp32", "bias": "*bf16", "out": "*fp32"},
                    constexprs={"PERIOD": period, "N": 6131, "BLOCK": 1024, "PREFIX": prefix})
    kernel = triton.compile(src, target=GPUTarget("cuda", 3, 1), options={"is_sdnn": True})
    assert kernel.metadata.is_sdnn and kernel.asm["xpubin"]
    ir = (tmp_path / "widen.make_llir.repro.mlir").read_text()
    # Keep one copy site so the scheduler can issue one completion event.
    copies = [line for line in ir.splitlines() if "sdnn.dma in" in line and "xbf16" in line]
    assert len(copies) == 1 and "xf32" in copies[0]
    # Period 513 can start inside a row. Full 1024-element tiles at period
    # 2048 have statically aligned destinations and need no row calculation.
    assert ("arith.remui" in ir) == (period == 513)
