import re

import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton._common_ir import ENABLED
from triton._flagtree_backend import FLAGTREE_BACKEND

pytestmark = pytest.mark.skipif(FLAGTREE_BACKEND != "metax" or not ENABLED, reason="requires MetaX CommonIR")


@triton.jit
def _explicit_dot(A, B, D, LAYOUTS: tl.constexpr):
    m = tl.arange(0, 64)
    k = tl.arange(0, 32)
    a = tl.load(A + m[:, None] * 32 + k[None, :])
    b = tl.load(B + k[:, None] * 64 + m[None, :])
    a = tle.gpu.set_layout(a, LAYOUTS[0])
    b = tle.gpu.set_layout(b, LAYOUTS[1])
    d = tl.dot(a, b, out_dtype=D.dtype.element_ty)
    tl.store(D + m[:, None] * 64 + m[None, :], tle.gpu.set_layout(d, LAYOUTS[2]))


@triton.jit
def _shared_linear_arena(output, LAYOUT: tl.constexpr, ALIGNMENT: tl.constexpr):
    arena = tle.gpu.alloc((16, 16), tl.int32, layout=LAYOUT, scope=tle.gpu.smem, nv_mma_shared_layout=False,
                          alignment_bytes=ALIGNMENT)
    rows = tl.broadcast_to(tl.arange(0, 16)[:, None], (16, 16))
    cols = tl.broadcast_to(tl.arange(0, 16)[None, :], (16, 16))
    pointers = tle.gpu.local_ptr(arena, (rows, cols))
    values = rows * 16 + cols
    tl.store(pointers, values)
    tl.debug_barrier()
    tl.store(output + values, tl.load(pointers))


@pytest.mark.parametrize("layout_alignment,requested_alignment,expected_alignment", [(16, 1024, 1024), (256, 16, 256)])
def test_shared_linear_alloc_preserves_effective_alignment(layout_alignment, requested_alignment, expected_alignment):
    offset_bases = [[0, 1], [0, 2], [0, 4], [0, 8], [1, 0], [2, 0], [4, 0], [8, 0]]
    layout = tle.gpu.shared_linear_layout(offset_bases, alignment=layout_alignment)
    out = torch.empty((256, ), device="cuda", dtype=torch.int32)
    kernel = _shared_linear_arena[(1, )](out, layout, requested_alignment, num_warps=4)
    torch.testing.assert_close(out, torch.arange(256, device="cuda", dtype=torch.int32), rtol=0, atol=0)

    ttgir = kernel.asm["ttgir"]
    alloc = next(line for line in ttgir.splitlines() if "ttg.local_alloc" in line)
    assert f"alignment = {expected_alignment} : i32" in alloc, alloc


def test_fp16_matmul_with_explicit_layout():
    from triton.experimental.tle.language.gpu.metax import DotOperandEncoding, MmaEncoding

    a = torch.randint(-4, 5, (64, 32), device="cuda", dtype=torch.float16)
    b = torch.randint(-4, 5, (32, 64), device="cuda", dtype=torch.float16)
    out = torch.empty((64, 64), device="cuda", dtype=torch.float32)
    capability = triton.runtime.driver.active.get_current_target().arch
    mma = MmaEncoding((2, capability % 10), (2, 2), (1, 1, 8))
    layouts = (DotOperandEncoding(0, mma), DotOperandEncoding(1, mma), mma)
    kernel = _explicit_dot[(1, )](a, b, out, layouts, num_warps=4)
    torch.testing.assert_close(out, a.float() @ b.float(), rtol=1e-5, atol=1e-4)

    ttgir = kernel.asm["ttgir"]
    dot = next(line for line in ttgir.splitlines() if " = tt.dot " in line)
    result_layout = re.search(r"-> tensor<64x64xf32, (#\w+)>", dot)
    assert result_layout, dot
    encoding = next(line for line in ttgir.splitlines() if line.startswith(result_layout[1] + " = "))
    assert "#ttg.maca_mma<" in encoding
    assert "warpsPerCTA = [2, 2]" in encoding and "elementsMNK = [1, 1, 8]" in encoding
