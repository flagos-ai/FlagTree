"""scatter_decode_tokens: write one source row per token into a request-and-position destination.

The destination row of a token is request * max_len + position, so the rows land in the
per-request decode slots of a combined buffer. The source tile is read through a
PartitionView and the destination rows are written through a GatherScatterView whose sparse
dimension takes the computed row numbers.
"""
import argparse

import torch
import triton
import triton.language as tl
from triton.experimental import tle

# =============================================================================
#  Compile-time configuration
# =============================================================================
NUM_TOKENS = 8192
ROW_WIDTH = 512
MAX_LEN = 5
BLOCK_T = 32


# =============================================================================
#  Kernel
# =============================================================================
@triton.jit
def scatter_decode_tokens_kernel(dst, src, req, pos, num_tokens, dest_rows, MAX_LEN: tl.constexpr, WIDTH: tl.constexpr,
                                 BLOCK_T: tl.constexpr, BLOCK_WIDTH: tl.constexpr):
    tile = tl.program_id(0)
    tokens = tile * BLOCK_T + tl.arange(0, BLOCK_T)
    dst_row = (tl.load(req + tokens, mask=tokens < num_tokens, other=-1) * MAX_LEN +
               tl.load(pos + tokens, mask=tokens < num_tokens, other=0)).to(tl.int32)
    dst_row = tl.where(tokens < num_tokens, dst_row, -1)

    src_view = tle.make_partition_view(src, shape=[num_tokens, WIDTH], strides=[WIDTH, 1], tile=[BLOCK_T, BLOCK_WIDTH])
    values = tle.tile_load(src_view, index=(tile, 0), dst_space=tle.language.dsa.ascend.UB)

    dst_view = tle.make_gather_scatter_view(dst, shape=[dest_rows, WIDTH], strides=[WIDTH, 1],
                                            tile=[BLOCK_T, BLOCK_WIDTH], sparse_dim=[0], bounds_check=True)
    tle.tile_store(dst_view, value=values, index=(dst_row, 0), src_space=tle.language.dsa.ascend.UB)


# =============================================================================
#  Operator entry
# =============================================================================
def scatter_decode_tokens(src, req, pos, max_len, dest_rows, block_t=BLOCK_T):
    """src is [num_tokens, row_width]; req and pos are [num_tokens]; returns [dest_rows, row_width]."""
    num_tokens, width = src.shape
    dst = torch.zeros((dest_rows, width), dtype=src.dtype, device=src.device)
    grid = (triton.cdiv(num_tokens, block_t), )
    scatter_decode_tokens_kernel[grid](dst, src, req, pos, num_tokens, dest_rows, MAX_LEN=max_len, WIDTH=width,
                                       BLOCK_T=block_t, BLOCK_WIDTH=triton.next_power_of_2(width))
    return dst


def run_case(num_tokens, width, max_len, device):
    dest_rows = triton.cdiv(num_tokens, 4) * max_len if num_tokens >= 4 else max_len
    src = torch.randn((num_tokens, width), dtype=torch.float16, device=device)
    slots = torch.randperm(dest_rows, device=device)[:num_tokens]
    req = (slots // max_len).to(torch.int32)
    pos = (slots % max_len).to(torch.int32)

    dst = scatter_decode_tokens(src, req, pos, max_len, dest_rows)

    expected = torch.zeros((dest_rows, width), dtype=torch.float16, device=device)
    expected[slots] = src
    torch.testing.assert_close(dst, expected)
    print(f"  tokens={num_tokens} width={width} max_len={max_len}: ok")


# =============================================================================
#  CLI entry point
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="decode token scatter through TensorView")
    parser.add_argument("--tokens", type=int, default=NUM_TOKENS)
    parser.add_argument("--width", type=int, default=ROW_WIDTH)
    parser.add_argument("--max-len", type=int, default=MAX_LEN)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()

    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cuda"
    torch.manual_seed(0)

    if args.no_check:
        print("Reference check skipped.")
        raise SystemExit(0)

    run_case(args.tokens, args.width, args.max_len, device)
    # A token count that is not a multiple of the tile height leaves a partial tail block;
    # a width that is not a power of two makes the dense tile wider than the view.
    run_case(args.tokens - 7, args.width, args.max_len, device)
    run_case(2048, 768, 5, device)
    print("Test Passed!")
