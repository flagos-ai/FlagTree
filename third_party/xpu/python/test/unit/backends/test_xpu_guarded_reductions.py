"""Offline XPU regressions. Require a real binary, including on the file path."""
import re

import pytest

import triton
import triton.language as tl
from triton._C import libtriton
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource

pytestmark = pytest.mark.skipif(not hasattr(libtriton, "xpu"), reason="XPU build required")


@triton.jit
def _masked_update(src, dst, REVERSE: tl.constexpr, HOLES: tl.constexpr):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)[:, None]
    col = tl.arange(0, 32)[None, :]
    total = tl.full((16, 32), 0., tl.float32)
    weight = tl.full((16, 32), 0., tl.float32)
    for start in range(0, 33, 32):
        j = start + col
        mask = (row < 17) & (j < 33)
        if HOLES:
            mask &= j % 7 != 2
        x = tl.load(src + row * 33 + j, mask, other=0).to(tl.float32)
        if REVERSE:
            if start != 0:
                n, t = weight + 1., total + x
            else:
                n, t = tl.full((16, 32), 1., tl.float32), x
        else:
            if start == 0:
                n, t = tl.full((16, 32), 1., tl.float32), x
            else:
                n, t = weight + 1., total + x
        total = tl.where(mask, t, total)
        weight = tl.where(mask, n, weight)
    out = tl.sum(total, 1) / tl.sum(weight, 1)
    tl.store(dst + tl.reshape(row, (16, )), out, tl.reshape(row < 17, (16, )))


@triton.jit
def _singleton(src, dst, WIDTH: tl.constexpr, MIDDLE: tl.constexpr):
    row = tl.program_id(0)
    if MIDDLE:
        i = tl.arange(0, 4)[:, None, None]
        j = tl.arange(0, 1)[None, :, None]
    else:
        i = tl.arange(0, 4)[None, :, None]
        j = tl.arange(0, 1)[:, None, None]
    col = tl.arange(0, WIDTH)[None, None, :]
    offset = ((4 * row + i) * (WIDTH + 5) + j + col)
    mask = (col < WIDTH - 3) & (col % 7 != 2) & (i < 4)
    x = tl.load(src + offset, mask, other=0.).to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, 2) + 1.e-5)
    tl.store(dst + offset, x * scale[:, :, None], mask)


def _compile(fn, dtype, kwargs, tmp_path, monkeypatch, dst_dtype="fp32"):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TRITON_REPRODUCER_PATH", str(tmp_path / "passes"))
    src = ASTSource(fn, {"src": "*" + dtype, "dst": "*" + dst_dtype}, constexprs=kwargs)
    k = triton.compile(src, target=GPUTarget("cuda", 3, 1), options={"is_sdnn": False, "buffer_size_limit": 512})
    assert k.asm["xpubin"] and not k.metadata.is_sdnn
    return (tmp_path / "passes.make_llir.repro.mlir").read_text()


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("holes", [False, True])
def test_masked_updates(dtype, reverse, holes, tmp_path, monkeypatch):
    _compile(_masked_update, dtype, {"REVERSE": reverse, "HOLES": holes}, tmp_path, monkeypatch)


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("middle", [False, True])
@pytest.mark.parametrize("width", [32, 128])
def test_singleton_layout(dtype, middle, width, tmp_path, monkeypatch):
    output = _compile(_singleton, dtype, {"MIDDLE": middle, "WIDTH": width}, tmp_path, monkeypatch)
    assert not re.search(r"tensor<\d+x\d+x\d+x", output)


@triton.jit
def _scan_tile_sums(src, dst):
    idx = tl.arange(0, 1)
    total = tl.load(src + idx, idx < 1, other=0)
    tl.store(dst + idx, tl.cumsum(total, axis=0) - total, idx < 1)


def test_singleton_scan_preserves_core_index(tmp_path, monkeypatch):
    # Folding the range to zero turns the store mask into an all-core write.
    output = _compile(_scan_tile_sums, "i64", {}, tmp_path, monkeypatch, dst_dtype="i64")
    assert "triton_xpu.make_range" in output
    assert "arith.cmpi slt" in output
