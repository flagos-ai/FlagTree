"""XPU vector compare returning a packed mask."""
import os

import pytest
import torch

import triton
import triton.language as tl
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

_TOOL = os.path.join(os.path.dirname(triton.__file__), "backends", "xpu", "xpu3", "bin", "xpu3-elfconv-triton")
pytestmark = pytest.mark.skipif("xpu" not in backends or not os.access(_TOOL, os.X_OK),
                                reason="Requires the XPU3 backend and toolchain")


@triton.jit
def _lt(x, thresholds, out, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = lane < WIDTH
    val = tl.load(x + lane, valid)
    cutoff = tl.load(thresholds + lane, valid)
    tl.store(out + lane, val < cutoff, valid)


@pytest.mark.parametrize("dtype", ["fp16", "fp32"])
def test_vector_compare_codegen(tmp_path, monkeypatch, dtype):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TRITON_REPRODUCER_PATH", str(tmp_path / "passes"))
    monkeypatch.setenv("TRITONXPU_COMPARE_FUSION", "1")
    sig = {"x": "*" + dtype, "thresholds": "*" + dtype, "out": "*i1"}
    src = ASTSource(_lt, signature=sig, constexprs={"WIDTH": 4093, "BLOCK": 4096})
    obj = triton.compile(src, target=GPUTarget("cuda", 3, 1), options={"is_sdnn": False, "buffer_size_limit": 512})
    assert obj.asm["xpubin"]
    assert "triton_xpu.vcmpf" in (tmp_path / "passes.make_llir.repro.mlir").read_text()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a visible XPU")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_vector_compare_mask(dtype, monkeypatch):
    monkeypatch.setenv("TRITONXPU_COMPARE_FUSION", "1")
    x = (torch.arange(4093, dtype=torch.float32) % 19).to(dtype)
    thresholds = torch.full_like(x, 9)
    out = torch.ones(4096, dtype=torch.bool, device="cuda")
    _lt[(1, )](x.cuda(), thresholds.cuda(), out, x.numel(), 4096, is_sdnn=False)
    result = out.cpu()
    assert torch.equal(result[:x.numel()], x < thresholds)
    assert result[x.numel():].all()
