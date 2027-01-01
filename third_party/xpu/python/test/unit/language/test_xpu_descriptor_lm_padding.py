import pytest
import torch

import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _copy_tail(src, dst, start: tl.constexpr, rows: tl.constexpr, cols: tl.constexpr, dtype: tl.constexpr,
               sync: tl.constexpr):
    tile = tle.gpu.alloc([rows, cols], dtype=dtype, scope=tle.gpu.lmem)
    row = tl.broadcast_to(tl.arange(0, rows)[:, None], (rows, cols))
    col = tl.broadcast_to(tl.arange(0, cols)[None, :], (rows, cols))
    ptr = tle.gpu.local_ptr(tile, (row, col))
    tl.store(ptr, tl.full([rows, cols], -13, dtype))
    tle.gpu.copy(src, tile, [rows, cols], [0, start], sync=sync)
    if not sync:
        tle.gpu.dma_wait()
    tle.gpu.copy(tile, dst, [rows, cols], [0, 0])


def _check_tile(dtype, padding, start, width, logical_rows, sync):
    if not torch.cuda.is_available():
        pytest.skip("requires a KL3 XPU")
    target = triton.runtime.driver.active.get_current_target()
    if target.arch != 3 or target.warp_size != 1:
        pytest.skip("requires a KL3 XPU")
    rows, cols = 64, 128
    host = (torch.arange(rows * 288).reshape(rows, 288) % 19 + 1).to(dtype)
    src = host.cuda()
    out = torch.full((rows, cols + 32), -31, dtype=dtype).cuda()
    inp_desc = TensorDescriptor.from_tensor(src[:logical_rows, :width], [rows, cols], padding=padding)
    out_desc = TensorDescriptor.from_tensor(out[:, :cols], [rows, cols])
    _copy_tail[(1, )](inp_desc, out_desc, start, rows, cols, getattr(tl,
                                                                     str(dtype).split(".")[-1]), sync, num_warps=8,
                      num_stages=1, is_sdnn=False)
    ref = torch.full((rows, cols + 32), -31, dtype=dtype)
    ref[:, :cols] = float("nan") if padding == "nan" else 0
    valid_cols = max(0, min(cols, width - start))
    if valid_cols:
        ref[:logical_rows, :valid_cols] = host[:logical_rows, start:start + valid_cols]
    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype,padding", [(dtype, padding)
                                           for dtype in (torch.bfloat16, torch.float16, torch.float32, torch.int32)
                                           for padding in (("zero", "nan") if dtype.is_floating_point else ("zero", ))])
@pytest.mark.parametrize("start,width", [(0, 128), (128, 167), (128, 128)])
def test_lm_descriptor_padding(dtype, padding, start, width):
    _check_tile(dtype, padding, start, width, 64, True)


@pytest.mark.parametrize("padding", ["zero", "nan"])
@pytest.mark.parametrize("logical_rows", [47, 64])
@pytest.mark.parametrize("sync", [False, True])
def test_lm_descriptor_padding_outer_edge(padding, logical_rows, sync):
    _check_tile(torch.float16, padding, 128, 167, logical_rows, sync)
