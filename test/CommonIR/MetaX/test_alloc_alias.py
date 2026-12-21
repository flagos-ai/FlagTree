"""MetaX byte aliases preserve the source view's base and allocation."""

import pytest
import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton._common_ir import ENABLED
from triton._flagtree_backend import FLAGTREE_BACKEND

pytestmark = pytest.mark.skipif(FLAGTREE_BACKEND != "metax" or not ENABLED, reason="requires MetaX CommonIR")


@triton.jit
def _write_alias(src, out, OFFSET: tl.constexpr):
    arena = tle.gpu.alloc([4096], tl.uint8, alignment_bytes=128)
    arena.store(tl.full([4096], 0, tl.uint8))
    tail = arena.subslice(2048, 2048)
    words = tle.gpu.alloc([256], tl.int32, alias=tail, alias_offset_bytes=OFFSET)
    window = tle.gpu.alloc([8, 16], tl.int32, alias=words, alias_offset_bytes=32)
    indices = tl.arange(0, 8)[:, None] * 16 + tl.arange(0, 16)[None, :]
    window.store(tl.load(src + indices))
    tl.store(out + tl.arange(0, 4096), arena.load())


@pytest.mark.parametrize("offset", [4, 1024])
def test_write_nested_alias_of_subslice(offset):
    src = torch.arange(1, 129, dtype=torch.int32, device="cuda")
    out = torch.empty(4096, dtype=torch.uint8, device="cuda")
    kernel = _write_alias[(1, )](src, out, offset)
    expected = torch.zeros_like(out)
    start = 2048 + offset + 32
    expected[start:start + 512] = src.view(torch.uint8)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    ttgir = kernel.asm["ttgir"]
    assert ttgir.count("ttg.local_alloc") == 1
    assert "alignment = 128" in ttgir
    assert ttgir.count("mctle.memdesc_alias") == 2
    assert "unrealized_conversion_cast" not in ttgir


@pytest.mark.parametrize("offset,diagnostic", [
    (2, "aligned to the result element byte width"),
    (1028, "result byte range must fit within the source view"),
    (1 << 31, "offset_bytes to fit a non-negative i32"),
])
def test_invalid_alias_offset(offset, diagnostic, capfd):
    with pytest.raises(RuntimeError, match="error encountered during parsing"):
        _write_alias.warmup(torch.int32, torch.uint8, offset, grid=(1, ))
    assert diagnostic in capfd.readouterr().err
