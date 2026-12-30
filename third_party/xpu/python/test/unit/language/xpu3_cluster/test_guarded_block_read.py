"""Regression tests for block reads guarded by a scalar and an index bound."""
from unittest.mock import patch

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.xpu.compiler import XPUBackend


@triton.jit
def _read(x, y, enabled, limit: tl.constexpr):
    k = 512 + tl.arange(0, 512)
    route = (enabled > 0) & (tl.program_id(0) < enabled)
    values = tl.load(x + k, mask=route & (k < limit), other=-1.)
    tl.store(y + (k - 512), values)


def _capture(kernel, args, tmp_path, **kwargs):
    stage = XPUBackend.make_ttxir
    path = tmp_path / "kernel.mlir"

    def capture(*a, **kw):
        mod = stage(*a, **kw)
        mod.create_location_snapshot(str(path))
        return mod

    with patch.object(XPUBackend, "make_ttxir", staticmethod(capture)), \
            patch.object(triton.knobs.compilation, "always_compile", True):
        kernel[(1, )](*args, num_warps=1, **kwargs)
        torch.cuda.synchronize()
    return path.read_text()


@pytest.mark.parametrize("limit", [1024, 1019])
def test_guarded_block_read(limit, tmp_path):
    x = torch.arange(1024, dtype=torch.float32, device="cuda")
    y = torch.empty_like(x[:512])
    kernel = triton.jit(_read.fn, do_not_specialize=["enabled"])
    ir = _capture(kernel, (x, y, 2, limit), tmp_path, isCloseVectorization=True, isCloseUnrollControl=True,
                  buffer_size_limit=2048)
    expected = x[512:].cpu()
    expected[limit - 512:] = -1
    torch.testing.assert_close(y.cpu(), expected)
    if limit == 1024:
        assert any("triton_xpu.gm2lm" in line and "offsetState = 1 :" in line for line in ir.splitlines())
    kernel[(1, )](x, y, 0, limit, num_warps=1, isCloseVectorization=True, isCloseUnrollControl=True,
                  buffer_size_limit=2048)
    torch.testing.assert_close(y.cpu(), torch.full((512, ), -1.))


@triton.jit
def _strides(x, y, sx: tl.int64, sy: tl.int32):
    i = tl.arange(0, 512)
    tl.store(y + i * sy, tl.load(x + i * sx))


@pytest.mark.parametrize("specialize", [True, False])
def test_annotated_unit_stride(specialize, tmp_path):
    kernel = triton.jit(_strides.fn, do_not_specialize=[] if specialize else ["sx", "sy"])
    x = torch.arange(1024, dtype=torch.float32, device="cuda")
    y = torch.empty_like(x)
    ir = _capture(kernel, (x, y, 1, 1), tmp_path)
    assert ir.count("tt.equal_to_1") == (2 if specialize else 0)
    if specialize:
        assert any("triton_xpu.gm2lm" in line and "fixedStride = 1 :" in line for line in ir.splitlines())
    for stride in (2, 1):
        y.fill_(-1.)
        kernel[(1, )](x, y, stride, stride, num_warps=1)
        expected = torch.full((1024, ), -1.)
        expected[::stride][:512] = x.cpu()[::stride][:512]
        torch.testing.assert_close(y.cpu(), expected)
