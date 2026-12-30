"""Offline KL3 regression for a multi-row reduction with a sliced output."""
import re

import pytest
import triton
import triton.language as tl
from triton.backends import llvm19_toolchain
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def _row_softmax(x, ROWS: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr, COLS: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)[:, None]
    col = tl.arange(0, COLS)[None, :]
    valid = (row < ROWS) & (col < WIDTH)
    offsets = row * WIDTH + col
    v = tl.load(x + offsets, valid, other=-float('inf')).to(tl.float32)
    peak = tl.max(v, 1)
    num = tl.exp(v - peak[:, None])
    den = tl.sum(tl.where(valid, num, 0.), 1)
    tl.store(x + offsets, num / den[:, None], valid)


def _compile(dtype, block=128, cols=16, width=12, scalar=True):
    src = ASTSource(_row_softmax, signature={'x': '*' + dtype},
                    constexprs=dict(ROWS=144, WIDTH=width, BLOCK=block, COLS=cols), attrs={(0, ):
                                                                                           [('tt.divisibility', 16)]})
    return triton.compile(
        src, target=GPUTarget('cuda', 3, 1), options=dict(is_sdnn=False, num_warps=8, num_stages=1,
                                                          buffer_size_limit=512, isCloseVectorization=scalar))


def _check_row_stores(asm, store, size, cols, width):
    # Input padding also stores two lanes. Only inspect the computed values
    # between the final input DMA and the first output DMA.
    loads = list(re.finditer(r'^\s*l_gm2lm\b', asm, re.M))
    copies = list(re.finditer(r'^\s*s_lm2gm\b', asm, re.M))
    # Count rows independently of the scalar stores under test. With
    # per-element predicates, only valid columns generate DMAs in either
    # direction. A block copy instead transfers one row at a time.
    if len(copies) in (width, 2 * width):
        rows = len(copies) // width
        assert len(loads) == len(copies)
    else:
        rows = len(copies)
        assert rows in (1, 2)
        assert len(loads) == rows or (rows == 1 and len(loads) == width)
    assert loads[-1].end() < copies[0].start()
    body = asm[loads[-1].end():copies[0].start()]
    pattern = r'^\s*' + re.escape(store) + r'\s+r\d+,\s*(-?\d+)\((r\d+)\)\s*$'
    stores = re.findall(pattern, body, re.M)
    assert len(stores) == 2 * rows
    assert len({reg for _, reg in stores}) == 1
    expected = [(r * cols + c) * size for r in range(rows) for c in range(2)]
    assert sorted(int(delta) for delta, _ in stores) == expected


@pytest.mark.parametrize('cols,width', [(16, 12), (32, 28)])
@pytest.mark.parametrize('dtype,store,size', [('fp32', 'storeli.w', 4), ('fp16', 'store.h', 2), ('bf16', 'store.h', 2)])
def test_row_slice_store(dtype, store, size, cols, width, tmp_path, monkeypatch):
    # Inspect the kernel without launching an unsafe baseline image.
    assembly = []
    original = llvm19_toolchain.llir_to_asm

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        assembly.append(result.decode() if isinstance(result, bytes) else result)
        return result

    monkeypatch.setattr(triton.knobs.cache, "dir", str(tmp_path))
    monkeypatch.setattr(llvm19_toolchain, "llir_to_asm", capture)
    _compile(dtype, 128, cols, width, True)
    assert len(assembly) == 1
    _check_row_stores(assembly[0], store, size, cols, width)
