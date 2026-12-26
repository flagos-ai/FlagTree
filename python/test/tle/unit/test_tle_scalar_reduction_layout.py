# Copyright 2026 FlagOS Contributors

import pytest
import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl


def _warp_size():
    return triton.runtime.driver.active.get_current_target().warp_size


@triton.jit
def _reduce_with_layout(source, output, N: tl.constexpr, INPUT_LAYOUT: tl.constexpr, OUTPUT_LAYOUT: tl.constexpr):
    offsets = tl.arange(0, 128)
    values = tl.load(source + offsets, offsets < N, other=0)
    values = tle.gpu.set_layout(values, INPUT_LAYOUT)
    total = tl.sum(values, 0)
    # The scalar can feed a different tensor domain; it has no layout itself.
    result = tle.gpu.set_layout(tl.full((128, ), total, tl.float32), OUTPUT_LAYOUT)
    tl.store(output + offsets, result)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skip_if_tle_unsupported("gpu.set_layout")
@pytest.mark.parametrize("use_slice", [False, True])
@pytest.mark.parametrize("n", [0, 73, 128])
def test_scalar_reduction_terminates_tensor_layout_propagation(use_slice, n):
    source = torch.arange(128, dtype=torch.float32, device="cuda")
    output = torch.empty_like(source)
    warp_size = _warp_size()
    flat = tle.gpu.BlockEncoding([1], [warp_size], [4], [0])
    matrix = tle.gpu.BlockEncoding([1, 8], [2, warp_size // 2], [4, 1], [1, 0])
    input_layout = tle.gpu.SlicedEncoding(0, matrix) if use_slice else flat
    _reduce_with_layout[(1, )](source, output, n, input_layout, flat, num_warps=4)
    torch.testing.assert_close(output, torch.full_like(source, n * (n - 1) / 2), rtol=0, atol=0)
