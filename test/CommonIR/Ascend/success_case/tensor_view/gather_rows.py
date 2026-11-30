"""gather_rows: look up one source row per index and write the rows out in order.

The source rows are read through a GatherScatterView whose sparse dimension takes the
index tensor, so each row moves as one block transfer. An index outside the source extent
is padded by the view instead of read, and the output tile is written through a
PartitionView.
"""
import argparse

import torch
import triton
import triton.language as tl
from triton.experimental import tle

# =============================================================================
#  Compile-time configuration
# =============================================================================
NUM_ROWS = 8192
SOURCE_ROWS = 32768
ROW_WIDTH = 512
BLOCK_T = 32


# =============================================================================
#  Kernel
# =============================================================================
@triton.jit
def gather_rows_kernel(out, src, index, num_rows, source_rows, WIDTH: tl.constexpr, BLOCK_T: tl.constexpr,
                       BLOCK_WIDTH: tl.constexpr):
    tile = tl.program_id(0)
    rows = tile * BLOCK_T + tl.arange(0, BLOCK_T)
    source_row = tl.load(index + rows, mask=rows < num_rows, other=-1).to(tl.int32)

    src_view = tle.make_gather_scatter_view(src, shape=[source_rows, WIDTH], strides=[WIDTH, 1],
                                            tile=[BLOCK_T, BLOCK_WIDTH], sparse_dim=[0], bounds_check=True)
    values = tle.tile_load(src_view, index=(source_row, 0), dst_space=tle.language.dsa.ascend.UB)

    out_view = tle.make_partition_view(out, shape=[num_rows, WIDTH], strides=[WIDTH, 1], tile=[BLOCK_T, BLOCK_WIDTH])
    tle.tile_store(out_view, value=values, index=(tile, 0), src_space=tle.language.dsa.ascend.UB)


# =============================================================================
#  Operator entry
# =============================================================================
def gather_rows(index, src, block_t=BLOCK_T):
    """index is [num_rows] and src is [source_rows, row_width]; returns [num_rows, row_width]."""
    num_rows = index.numel()
    source_rows, width = src.shape
    out = torch.zeros((num_rows, width), dtype=src.dtype, device=src.device)
    grid = (triton.cdiv(num_rows, block_t), )
    gather_rows_kernel[grid](out, src, index, num_rows, source_rows, WIDTH=width, BLOCK_T=block_t,
                             BLOCK_WIDTH=triton.next_power_of_2(width))
    return out


def run_case(num_rows, source_rows, width, device):
    src = torch.randn((source_rows, width), dtype=torch.float16, device=device)
    index = torch.randperm(source_rows, device=device)[:num_rows].to(torch.int32)
    # The first entries name rows outside the source extent: -1 and source_rows + 7.
    # The view pads them with zeros instead of reading out of bounds.
    poisoned = max(1, num_rows // 10)
    index[:poisoned] = -1
    index[poisoned:2 * poisoned] = source_rows + 7

    out = gather_rows(index, src)

    valid = (index >= 0) & (index < source_rows)
    expected = torch.zeros((num_rows, width), dtype=torch.float16, device=device)
    expected[valid] = src[index[valid].long()]
    torch.testing.assert_close(out, expected)
    print(f"  rows={num_rows} source_rows={source_rows} width={width}: ok")


# =============================================================================
#  CLI entry point
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="row gather through TensorView")
    parser.add_argument("--rows", type=int, default=NUM_ROWS)
    parser.add_argument("--source-rows", type=int, default=SOURCE_ROWS)
    parser.add_argument("--width", type=int, default=ROW_WIDTH)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()

    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cuda"
    torch.manual_seed(0)

    if args.no_check:
        print("Reference check skipped.")
        raise SystemExit(0)

    run_case(args.rows, args.source_rows, args.width, device)
    # A row count that is not a multiple of the tile height leaves a partial tail block;
    # a width that is not a power of two makes the dense tile wider than the view.
    run_case(args.rows - 9, args.source_rows, args.width, device)
    run_case(2048, 4096, 768, device)
    print("Test Passed!")
