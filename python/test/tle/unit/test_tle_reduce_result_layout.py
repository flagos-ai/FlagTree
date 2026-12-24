# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""A tensor reduction may feed a different explicit consumer layout."""

import pytest
import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl


def _matrix_layout(warp_size):
    return tle.gpu.BlockEncoding([1, 1], [4, warp_size // 4], [1, 4], [1, 0])


@triton.jit
def _reduce_to_matrix(source, output, CHUNKS: tl.constexpr, MATRIX: tl.constexpr):
    rows = tl.arange(0, 16)[:, None]
    k = tl.arange(0, 128)[None, :]
    total = tl.zeros((4, 4), output.dtype.element_ty)
    for chunk in tl.range(0, CHUNKS):
        values = tl.load(source + rows * (128 * CHUNKS) + chunk * 128 + k)
        values = tl.reshape(values, (4, 4, 128))
        total += tl.sum(values, 2)
    total = tle.gpu.set_layout(total, MATRIX)
    offsets = tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :]
    tl.store(output + offsets, total)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skip_if_tle_unsupported("gpu.set_layout")
@pytest.mark.parametrize("chunks", (1, 3))
@pytest.mark.parametrize("dtype", (torch.float32, torch.int32))
def test_tensor_reduction_to_explicit_matrix_layout(chunks, dtype):
    values = torch.arange(16 * 128 * chunks, dtype=dtype, device="cuda").reshape(16, -1)
    output = torch.empty((4, 4), dtype=dtype, device="cuda")
    warp_size = triton.runtime.driver.active.get_current_target().warp_size
    matrix = _matrix_layout(warp_size)
    for _ in range(2):
        _reduce_to_matrix[(1, )](values, output, chunks, matrix, num_warps=4)
        torch.testing.assert_close(output, values.sum(1).reshape(4, 4).to(dtype), rtol=0, atol=0)
        values.add_(1)


@triton.jit
def _shared_mask(output, row_output, limit, MATRIX: tl.constexpr):
    index = tl.arange(0, 4)
    active = index < limit
    pair = tle.gpu.set_layout(active[:, None] & active[None, :], MATRIX)
    rows = tle.gpu.set_layout(active[:, None], MATRIX)
    offsets = index[:, None] * 4 + index[None, :]
    tl.store(output + offsets, pair)
    tl.store(row_output + index[:, None], rows)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skip_if_tle_unsupported("gpu.set_layout")
@pytest.mark.parametrize("limit", (-1, 0, 3, 4, 5))
def test_shared_predicate_expands_in_two_layout_domains(limit):
    pair = torch.empty((4, 4), dtype=torch.bool, device="cuda")
    rows = torch.empty((4, 1), dtype=torch.bool, device="cuda")
    warp_size = triton.runtime.driver.active.get_current_target().warp_size
    _shared_mask[(1, )](pair, rows, limit, _matrix_layout(warp_size), num_warps=4)
    active = torch.arange(4, device="cuda") < limit
    torch.testing.assert_close(pair, active[:, None] & active[None, :])
    torch.testing.assert_close(rows, active[:, None])


@triton.jit
def _expand_other_axis(output, ROW: tl.constexpr, MATRIX: tl.constexpr):
    index = tle.gpu.set_layout(tl.arange(0, 4), ROW)
    expanded = tle.gpu.set_layout(index[None, :], MATRIX)
    tl.store(output + expanded, expanded)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skip_if_tle_unsupported("gpu.set_layout")
def test_expand_explicit_source_along_another_axis():
    output = torch.empty((1, 4), dtype=torch.int32, device="cuda")
    warp_size = triton.runtime.driver.active.get_current_target().warp_size
    matrix = _matrix_layout(warp_size)
    row = tle.gpu.SlicedEncoding(1, matrix)
    _expand_other_axis[(1, )](output, row, matrix, num_warps=4)
    torch.testing.assert_close(output, torch.arange(4, device="cuda", dtype=torch.int32)[None, :])
