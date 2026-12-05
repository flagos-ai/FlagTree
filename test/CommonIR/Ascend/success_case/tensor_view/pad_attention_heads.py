"""pad_attention_heads: widen the head axis of every token from H to PH with zeros.

Both sides are three-dimensional PartitionViews, so one tile statement moves a
[BLOCK_T, BLOCK_H, BLOCK_D] block from the source layout into the wider destination
layout. The view clips the destination at PH, which leaves the added head slots zero.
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
NUM_HEADS = 2
PADDED_HEADS = 4
HEAD_DIM = 128
BLOCK_T = 32


# =============================================================================
#  Kernel
# =============================================================================
@triton.jit
def pad_attention_heads_kernel(out, src, num_tokens, HEADS: tl.constexpr, PADDED: tl.constexpr, DIM: tl.constexpr,
                               BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr):
    tile = tl.program_id(0)
    src_view = tle.make_partition_view(src, shape=[num_tokens, HEADS, DIM], strides=[HEADS * DIM, DIM, 1],
                                       tile=[BLOCK_T, BLOCK_H, BLOCK_D])
    values = tle.tile_load(src_view, index=(tile, 0, 0), dst_space=tle.language.dsa.ascend.UB)

    out_view = tle.make_partition_view(out, shape=[num_tokens, PADDED, DIM], strides=[PADDED * DIM, DIM, 1],
                                       tile=[BLOCK_T, BLOCK_H, BLOCK_D])
    tle.tile_store(out_view, value=values, index=(tile, 0, 0), src_space=tle.language.dsa.ascend.UB)


# =============================================================================
#  Operator entry
# =============================================================================
def pad_attention_heads(src, padded_heads, block_t=BLOCK_T):
    """src is [num_tokens, num_heads, head_dim]; returns [num_tokens, padded_heads, head_dim]."""
    num_tokens, heads, dim = src.shape
    out = torch.zeros((num_tokens, padded_heads, dim), dtype=src.dtype, device=src.device)
    grid = (triton.cdiv(num_tokens, block_t), )
    pad_attention_heads_kernel[grid](out, src, num_tokens, HEADS=heads, PADDED=padded_heads, DIM=dim, BLOCK_T=block_t,
                                     BLOCK_H=padded_heads, BLOCK_D=triton.next_power_of_2(dim))
    return out


def run_case(num_tokens, heads, padded_heads, dim, device):
    src = torch.randn((num_tokens, heads, dim), dtype=torch.float16, device=device)

    out = pad_attention_heads(src, padded_heads)

    expected = torch.zeros((num_tokens, padded_heads, dim), dtype=torch.float16, device=device)
    expected[:, :heads] = src
    torch.testing.assert_close(out, expected)
    print(f"  tokens={num_tokens} heads={heads} padded={padded_heads} dim={dim}: ok")


# =============================================================================
#  CLI entry point
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="attention head padding through TensorView")
    parser.add_argument("--tokens", type=int, default=NUM_TOKENS)
    parser.add_argument("--heads", type=int, default=NUM_HEADS)
    parser.add_argument("--padded-heads", type=int, default=PADDED_HEADS)
    parser.add_argument("--dim", type=int, default=HEAD_DIM)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()

    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cuda"
    torch.manual_seed(0)

    if args.no_check:
        print("Reference check skipped.")
        raise SystemExit(0)

    run_case(args.tokens, args.heads, args.padded_heads, args.dim, device)
    # A token count that is not a multiple of the tile height leaves a partial tail block;
    # a head dim that is not a power of two makes the dense tile wider than the view.
    run_case(args.tokens - 9, args.heads, args.padded_heads, args.dim, device)
    run_case(2048, 2, 4, 96, device)
    print("Test Passed!")
