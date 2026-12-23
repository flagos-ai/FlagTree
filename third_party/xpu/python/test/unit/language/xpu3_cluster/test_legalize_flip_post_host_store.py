"""Regression test for stores after the flipped scan loop."""

import torch
import triton
import triton.language as tl


@triton.jit
def _scatter_after_scan(
    values_ptr,
    output_ptr,
    index_output_ptr,
    global_offsets_ptr,
    num_bins: tl.constexpr,
    block_size: tl.constexpr,
):
    lane_indices = tl.arange(0, block_size)
    values = tl.load(values_ptr + lane_indices)
    keys = values & (num_bins - 1)
    destination_indices = (lane_indices - block_size).to(tl.int64)

    for bin_index in range(num_bins):
        bin_mask = keys == bin_index
        local_rank = tl.cumsum(tl.where(bin_mask, 1, 0), axis=0) - 1
        global_start = tl.load(global_offsets_ptr + bin_index)
        destination_indices = tl.where(
            bin_mask,
            (global_start + local_rank).to(tl.int64),
            destination_indices,
        )

    tl.store(output_ptr + destination_indices, values)
    tl.store(index_output_ptr + destination_indices, lane_indices)


def test_scatter_store_after_scan_loop_keeps_dominance():
    """The post-loop store must remain after the host loop result definition."""
    block_size = 64
    num_bins = 4
    lane_indices = torch.arange(block_size, device="cuda", dtype=torch.int32)
    values = lane_indices % num_bins
    output = torch.full_like(values, -12345)
    output_indices = torch.full_like(values, -12345)
    global_offsets = torch.arange(0, block_size, block_size // num_bins, device="cuda", dtype=torch.int32)

    _scatter_after_scan[(1, )](
        values,
        output,
        output_indices,
        global_offsets,
        num_bins=num_bins,
        block_size=block_size,
    )
    torch.cuda.synchronize()
    expected_values = torch.cat([values[bin_index::num_bins] for bin_index in range(num_bins)])
    expected_indices = torch.cat([lane_indices[bin_index::num_bins] for bin_index in range(num_bins)])
    torch.testing.assert_close(output.cpu(), expected_values.cpu())
    torch.testing.assert_close(output_indices.cpu(), expected_indices.cpu())
