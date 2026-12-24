# Copyright 2026 FlagOS Contributors

import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle

import triton._C.libtriton as libtriton


def _index_layouts(warp_size):
    return (
        tle.gpu.BlockEncoding([1], [warp_size], [8], [0]),
        tle.gpu.BlockEncoding([2], [warp_size], [8], [0]),
    )


def _matrix_layouts(warp_size):
    return (
        tle.gpu.BlockEncoding([1, 4], [4, warp_size // 4], [8, 1], [1, 0]),
        tle.gpu.BlockEncoding([1, 2], [2, warp_size // 2], [8, 1], [1, 0]),
    )


@pytest.mark.parametrize("owner, name", [
    (tle.gpu, "rematerialize_index"),
    (tle.gpu.core, "rematerialize_index"),
    (libtriton.ir.builder, "create_tle_gpu_rematerialize_index"),
])
def test_explicit_layouts_do_not_require_manual_rematerialization_api(owner, name):
    assert not hasattr(owner, name)


@triton.jit
def _independent_index_layout_roots(output_a, output_b, LAYOUT_A: tl.constexpr, LAYOUT_B: tl.constexpr):
    common = tl.arange(0, 128)
    index_a = tle.gpu.set_layout(common, LAYOUT_A)
    index_b = tle.gpu.set_layout(common, LAYOUT_B)
    tl.store(output_a + index_a, index_a)
    tl.store(output_b + index_b, index_b + 1)


@triton.jit
def _independent_layout_roots_with_cse_constants(output_a, output_b, LAYOUT_A: tl.constexpr, LAYOUT_B: tl.constexpr):
    common = tl.arange(0, 32)
    index_a = tle.gpu.set_layout(common[None, :], LAYOUT_A)
    index_b = tle.gpu.set_layout(common[None, :], LAYOUT_B)

    # Both additions initially share the same CSE'd dense tensor constant.
    # Encoding propagation must rematerialize that constant instead of joining
    # the two explicit layout domains through it.
    offset_a = index_a + 32
    offset_b = index_b + 32
    tl.store(output_a + offset_a, offset_a)
    tl.store(output_b + offset_b, offset_b + 1)


@triton.jit
def _independent_layout_roots_with_shared_scalar_source(output, LAYOUT_A: tl.constexpr, LAYOUT_B: tl.constexpr):
    common = tl.arange(0, 32)
    index_a = tle.gpu.set_layout(common[None, :], LAYOUT_A)
    index_b = tle.gpu.set_layout(common[None, :], LAYOUT_B)

    # The frontend CSEs both tensor splats of the same scalar pointer. A scalar
    # splat is a layout-polymorphic source and must be rebuilt for each domain.
    tl.store(output + index_a, index_a)
    tl.store(output + index_b + 32, index_b + 32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skip_if_tle_unsupported("gpu.set_layout")
def test_shared_indices_accept_independent_explicit_layouts():
    output_a = torch.empty((128, ), device="cuda", dtype=torch.int32)
    output_b = torch.empty_like(output_a)
    warp_size = triton.runtime.driver.active.get_current_target().warp_size
    layout_a, layout_b = _index_layouts(warp_size)
    _independent_index_layout_roots[(1, )](output_a, output_b, layout_a, layout_b, num_warps=8)
    expected = torch.arange(128, device="cuda", dtype=torch.int32)
    torch.testing.assert_close(output_a, expected)
    torch.testing.assert_close(output_b, expected + 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skip_if_tle_unsupported("gpu.set_layout")
def test_layout_domains_do_not_join_through_cse_constants():
    output_a = torch.full((64, ), -1, device="cuda", dtype=torch.int32)
    output_b = torch.full_like(output_a, -1)
    warp_size = triton.runtime.driver.active.get_current_target().warp_size
    layout_a, layout_b = _matrix_layouts(warp_size)
    _independent_layout_roots_with_cse_constants[(1, )](output_a, output_b, layout_a, layout_b, num_warps=8)
    expected = torch.arange(32, 64, device="cuda", dtype=torch.int32)
    torch.testing.assert_close(output_a[32:], expected)
    torch.testing.assert_close(output_b[32:], expected + 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skip_if_tle_unsupported("gpu.set_layout")
def test_layout_domains_do_not_join_through_cse_scalar_splats():
    output = torch.full((64, ), -1, device="cuda", dtype=torch.int32)
    warp_size = triton.runtime.driver.active.get_current_target().warp_size
    layout_a, layout_b = _matrix_layouts(warp_size)
    _independent_layout_roots_with_shared_scalar_source[(1, )](output, layout_a, layout_b, num_warps=8)
    torch.testing.assert_close(output, torch.arange(64, device="cuda", dtype=torch.int32))


@triton.jit
def _computed_index_expand_domains(output, shift, LAYOUT: tl.constexpr):
    base = tl.arange(0, 4)
    index = base + shift
    rows = index[:, None]
    columns = index[None, :]
    hint = tle.gpu.set_layout(tl.full((4, 4), 0, tl.int32), LAYOUT)
    values = rows + columns + hint
    addresses = base[:, None] * 4 + base[None, :]
    tl.store(output + addresses, values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skip_if_tle_unsupported("gpu.set_layout")
def test_computed_indices_expand_into_independent_slice_axes():
    output = torch.empty((4, 4), device="cuda", dtype=torch.int32)
    warp_size = triton.runtime.driver.active.get_current_target().warp_size
    layout = tle.gpu.BlockEncoding([1, 1], [4, warp_size // 4], [1, 4], [1, 0])
    _computed_index_expand_domains[(1, )](output, 3, layout, num_warps=4)
    index = torch.arange(4, device="cuda", dtype=torch.int32) + 3
    torch.testing.assert_close(output, index[:, None] + index[None, :], rtol=0, atol=0)


@triton.jit
def _shared_memory_indices(input, output, count: tl.constexpr, LAYOUT_A: tl.constexpr, LAYOUT_B: tl.constexpr):
    index = tl.arange(0, 128)
    mask = index < count
    loaded = tle.gpu.set_layout(tl.load(input + index, mask, other=0), LAYOUT_A)
    stored = tle.gpu.set_layout(loaded + 1, LAYOUT_B)
    tl.store(output + index, stored, mask)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skip_if_tle_unsupported("gpu.set_layout")
def test_memory_accesses_keep_independent_layouts_with_shared_indices():
    input = torch.arange(113, device="cuda", dtype=torch.int32)
    output = torch.full((128, ), -1, device="cuda", dtype=torch.int32)
    warp_size = triton.runtime.driver.active.get_current_target().warp_size
    layout_a, layout_b = _index_layouts(warp_size)
    _shared_memory_indices[(1, )](input, output, input.numel(), layout_a, layout_b, num_warps=8)
    torch.testing.assert_close(output[:113], input + 1, rtol=0, atol=0)
    torch.testing.assert_close(output[113:], torch.full_like(output[113:], -1), rtol=0, atol=0)
