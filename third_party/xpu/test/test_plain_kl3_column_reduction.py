import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def _column_reduce(source, result, ROWS: tl.constexpr, COLS: tl.constexpr,
                   STRIDE: tl.constexpr, MAX: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, COLS)
    values = tl.load(source + rows[:, None] * STRIDE + cols[None, :]).to(tl.float32)
    if MAX:
        reduced = tl.max(values, 0)
    else:
        reduced = tl.sum(values, 0)
    tl.store(result + pid * COLS + cols, reduced)


def _inputs(rows, cols, dtype, pitched, programs):
    pitch = cols + (32 if pitched else 0)
    # Interior columns span positive and negative data, with all-negative
    # columns as a control against an accidental zero maximum initializer.
    ix = torch.arange(programs * rows * pitch).reshape(programs * rows, pitch)
    values = ((ix * 23 + ix // pitch * 7 + ix // 11) % 187 - 94).to(dtype)
    values[:, 3::11] = -values[:, 3::11].abs() - 1
    values[:, cols:] = 103
    return values, pitch


def check_column_reduce(rows, cols, dtype, pitched, use_max, programs=3):
    host, pitch = _inputs(rows, cols, dtype, pitched, programs)
    device = host.cuda()
    result = torch.full((programs * cols + 64,), -12345., device="cuda")
    block = host[:, :cols].float().reshape(programs, rows, cols)
    ref = (block.amax(1) if use_max else block.sum(1)).flatten()
    compiled = _column_reduce[(programs,)](
        device, result[32:], rows, cols, pitch, use_max,
        num_warps=4, num_stages=1, is_sdnn=False)
    got = result.cpu()
    return compiled, {
        "wrong": int((got[32:-32] != ref).sum()),
        "max_abs": float((got[32:-32] - ref).abs().max()),
        "guards": int((got[:32] != -12345).sum() + (got[-32:] != -12345).sum()),
        "input_changes": int((device.cpu() != host).sum()), "outputs": ref.numel(),
        "first": got[32].item(), "expected_first": ref[0].item(),
    }


@pytest.mark.parametrize("shape", [(8, 128), (8, 256), (8, 512), (8, 1024),
                                    (4, 1024), (16, 256), (16, 512)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_max", [False, True])
def test_plain_kl3_column_reduction(shape, dtype, use_max):
    if not torch.cuda.is_available():
        pytest.skip("requires KL3")
    target = triton.runtime.driver.active.get_current_target()
    if target.arch != 3 or target.warp_size != 1:
        pytest.skip("requires KL3")
    _, result = check_column_reduce(*shape, dtype, False, use_max)
    assert result["wrong"] == result["guards"] == result["input_changes"] == 0, result


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_max", [False, True])
def test_plain_kl3_pitched_column_reduction(dtype, use_max):
    if not torch.cuda.is_available():
        pytest.skip("requires KL3")
    target = triton.runtime.driver.active.get_current_target()
    if target.arch != 3 or target.warp_size != 1:
        pytest.skip("requires KL3")
    _, result = check_column_reduce(8, 1024, dtype, True, use_max)
    assert result["wrong"] == result["guards"] == result["input_changes"] == 0, result
