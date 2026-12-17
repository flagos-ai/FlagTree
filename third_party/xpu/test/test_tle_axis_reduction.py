"""KL3 TLE reductions must read the logical rows and columns of a DMA tile."""
import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _reduce_tile(desc, output, ROWS: tl.constexpr, COLS: tl.constexpr,
                 AXIS: tl.constexpr, USE_MAX: tl.constexpr):
    pid = tl.program_id(0)
    buf = tle.gpu.alloc([ROWS, COLS], desc.dtype, scope=tle.gpu.lmem)
    rows = tl.broadcast_to(tl.arange(0, ROWS)[:, None], (ROWS, COLS))
    cols = tl.broadcast_to(tl.arange(0, COLS)[None, :], (ROWS, COLS))
    ptr = tle.gpu.local_ptr(buf, (rows, cols))
    tle.gpu.copy(desc, buf, [ROWS, COLS], [pid * ROWS, 0])
    values = tl.load(ptr).to(tl.float32)
    if USE_MAX:
        reduced = tl.max(values, AXIS)
    else:
        reduced = tl.sum(values, AXIS)
    if AXIS == 0:
        tl.store(output + pid * COLS + tl.arange(0, COLS), reduced)
    else:
        tl.store(output + pid * ROWS + tl.arange(0, ROWS), reduced)


def check_tile(rows, cols, axis, dtype, use_max):
    # Integer-valued, non-uniform data gives an exact FP32 reference for all
    # three storage formats. Row and column permutations change the result.
    blocks = 3
    x = torch.arange(blocks * rows * cols).reshape(blocks * rows, cols)
    host = ((x * 31 + x // cols * 17 + x // 13) % 241 - 120).to(dtype)
    ref = host.float().reshape(blocks, rows, cols)
    ref = (ref.amax(dim=axis + 1) if use_max else ref.sum(dim=axis + 1)).flatten()
    inp = host.cuda()
    desc = TensorDescriptor.from_tensor(inp, [rows, cols])
    guard = 128
    output = torch.full((ref.numel() + 2 * guard,), -12345., device="cuda")
    _reduce_tile[(blocks,)](desc, output[guard:], rows, cols, axis, use_max,
                            num_warps=4, num_stages=1)
    got = output.cpu()
    return {"errors": int((got[guard:-guard] != ref).sum()),
            "guards": int((got[:guard] != -12345).sum() + (got[-guard:] != -12345).sum()),
            "input_errors": int((inp.cpu() != host).sum()),
            "numel": ref.numel(), "first": got[guard].item(), "expected_first": ref[0].item()}


@pytest.mark.parametrize("shape", [(8, 32), (8, 64), (8, 128), (32, 128), (8, 1024), (32, 1024)])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_max", [False, True])
def test_tle_axis_reduction(shape, axis, dtype, use_max):
    target = triton.runtime.driver.active.get_current_target()
    if target.arch != 3 or target.warp_size != 1:
        pytest.skip("requires KL3")
    result = check_tile(*shape, axis, dtype, use_max)
    assert result["errors"] == result["guards"] == result["input_errors"] == 0, result


@triton.jit
def _copy_and_reduce(src, dst, output, ROWS: tl.constexpr, COLS: tl.constexpr,
                     OFFSET: tl.constexpr, INDEX_ONLY: tl.constexpr):
    pid = tl.program_id(0)
    buf = tle.gpu.alloc([ROWS, COLS], src.dtype, scope=tle.gpu.lmem)
    r = tl.broadcast_to(tl.arange(0, ROWS)[:, None], (ROWS, COLS))
    c = tl.broadcast_to(tl.arange(0, COLS)[None, :], (ROWS, COLS))
    ptr = tle.gpu.local_ptr(buf, (r, c))
    if INDEX_ONLY:
        vals = (r * 7 + c % 17 + pid).to(tl.float32)
        tl.store(ptr, vals.to(src.dtype))
    else:
        tle.gpu.copy(src, buf, [ROWS, COLS], [pid * ROWS, OFFSET])
    vals = tl.load(ptr).to(tl.float32) + 3
    tl.store(ptr, vals.to(src.dtype))
    tle.gpu.copy(buf, dst, [ROWS, COLS], [pid * ROWS, OFFSET])
    tl.store(output + pid * COLS + tl.arange(0, COLS), tl.sum(vals, 0))


def check_copy(rows, cols, dtype, indexed):
    blocks, offset = 3, 16
    pitch = cols + 2 * offset
    shape = (blocks * rows, pitch)
    ix = torch.arange(blocks * rows * pitch).reshape(shape)
    host = ((ix * 31 + ix // pitch * 17 + ix // 13) % 181 - 90).to(dtype)
    inp = host.cuda()
    zeros = torch.full_like(host, -412)
    dst = zeros.cuda()
    descs = [TensorDescriptor.from_tensor(buf, [rows, cols]) for buf in (inp, dst)]
    out = torch.full((blocks * cols + 2 * cols,), -12345., device="cuda")
    _copy_and_reduce[(blocks,)](*descs, out[cols:], rows, cols, offset, indexed,
                                num_warps=4, num_stages=1)
    ref = host[:, offset:offset + cols].float().reshape(blocks, rows, cols)
    if indexed:
        p = torch.arange(blocks)[:, None, None]
        r = torch.arange(rows)[None, :, None]
        c = torch.arange(cols)[None, None, :]
        ref = (r * 7 + c % 17 + p).to(dtype).float()
    ref = ref + 3
    want_dst = zeros.clone()
    want_dst[:, offset:offset + cols] = ref.reshape(-1, cols).to(dtype)
    got = out.cpu()
    return {"errors": int((got[cols:-cols] != ref.sum(1).flatten()).sum()),
            "copy_errors": int((dst.cpu() != want_dst).sum()),
            "guards": int((got[:cols] != -12345).sum() + (got[-cols:] != -12345).sum()),
            "input_errors": int((inp.cpu() != host).sum())}


@pytest.mark.parametrize("shape", [(8, 32), (8, 128), (32, 128)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("indexed", [False, True])
def test_tle_pitched_column_reduction(shape, dtype, indexed):
    target = triton.runtime.driver.active.get_current_target()
    if target.arch != 3 or target.warp_size != 1:
        pytest.skip("requires KL3")
    result = check_copy(*shape, dtype, indexed)
    assert not any(result.values()), result
