"""A KL3 SDNN kernel name must not discard observable loads or stores."""
import pytest

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource


@triton.jit
def _convert_dtype(src, dst):
    idx = tl.arange(0, 256)
    tl.store(dst + idx, tl.load(src + idx) + 1.)


@triton.jit
def _unconventional(src, dst):
    idx = tl.arange(0, 256)
    tl.store(dst + idx, tl.load(src + idx))


@pytest.mark.parametrize("kernel", [_convert_dtype, _unconventional])
def test_sdnn_program_name_keeps_dma(kernel, monkeypatch, tmp_path):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TRITON_REPRODUCER_PATH", str(tmp_path / "stage"))
    src = ASTSource(kernel, {"src": "*fp32", "dst": "*fp32"}, constexprs={})
    k = triton.compile(src, target=GPUTarget("cuda", 3, 1), options={"is_sdnn": True})
    assert k.metadata.is_sdnn and k.asm["xpubin"]
    ir = (tmp_path / "stage.make_llir.repro.mlir").read_text()
    assert "sdnn.dma in" in ir and "sdnn.dma out" in ir
