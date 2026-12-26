"""rotary_embedding: rotate each pair of half-head columns by a per-token cos/sin table.

The query is viewed as [num_tokens, heads * head_dim] and each half-head pair is one
[BLOCK_T, head_dim / 2] tile read and written through PartitionViews. The cos/sin table is
loaded with a plain masked load: one row per token, shared by every head.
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
NUM_HEADS = 8
HEAD_DIM = 128
BLOCK_T = 16


# =============================================================================
#  Kernel
# =============================================================================
@triton.jit
def rotary_embedding_kernel(out, q, cos, sin, num_tokens, HEADS: tl.constexpr, DIM: tl.constexpr,
                            BLOCK_T: tl.constexpr):
    tile = tl.program_id(0)
    tokens = tile * BLOCK_T + tl.arange(0, BLOCK_T)
    half: tl.constexpr = DIM // 2
    offsets = tl.arange(0, half)
    row_mask = tokens[:, None] < num_tokens
    cos_row = tl.load(cos + tokens[:, None] * half + offsets[None, :], mask=row_mask, other=0.0).to(tl.float32)
    sin_row = tl.load(sin + tokens[:, None] * half + offsets[None, :], mask=row_mask, other=0.0).to(tl.float32)

    q_view = tle.make_partition_view(q, shape=[num_tokens, HEADS * DIM], strides=[HEADS * DIM, 1], tile=[BLOCK_T, half])
    out_view = tle.make_partition_view(out, shape=[num_tokens, HEADS * DIM], strides=[HEADS * DIM, 1],
                                       tile=[BLOCK_T, half])
    for head in range(HEADS):
        first = tle.tile_load(q_view, index=(tile, 2 * head), dst_space=tle.language.dsa.ascend.UB).to(tl.float32)
        second = tle.tile_load(q_view, index=(tile, 2 * head + 1), dst_space=tle.language.dsa.ascend.UB).to(tl.float32)
        tle.tile_store(out_view, value=(first * cos_row - second * sin_row).to(out.dtype.element_ty),
                       index=(tile, 2 * head), src_space=tle.language.dsa.ascend.UB)
        tle.tile_store(out_view, value=(second * cos_row + first * sin_row).to(out.dtype.element_ty),
                       index=(tile, 2 * head + 1), src_space=tle.language.dsa.ascend.UB)


# =============================================================================
#  Operator entry
# =============================================================================
def rotary_embedding(q, cos, sin, block_t=BLOCK_T):
    """q is [num_tokens, num_heads, head_dim]; cos and sin are [num_tokens, head_dim // 2]."""
    num_tokens, heads, dim = q.shape
    out = torch.empty((num_tokens, heads, dim), dtype=q.dtype, device=q.device)
    grid = (triton.cdiv(num_tokens, block_t), )
    rotary_embedding_kernel[grid](out, q, cos, sin, num_tokens, HEADS=heads, DIM=dim, BLOCK_T=block_t)
    return out


def run_case(num_tokens, heads, dim, device):
    q = torch.randn((num_tokens, heads, dim), dtype=torch.float16, device=device)
    half = dim // 2
    cos = torch.randn((num_tokens, half), dtype=torch.float16, device=device)
    sin = torch.randn((num_tokens, half), dtype=torch.float16, device=device)

    out = rotary_embedding(q, cos, sin)

    first, second = q[:, :, :half].float(), q[:, :, half:].float()
    expected = torch.cat([
        first * cos.float()[:, None, :] - second * sin.float()[:, None, :],
        second * cos.float()[:, None, :] + first * sin.float()[:, None, :]
    ], dim=-1).to(torch.float16)
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)
    print(f"  tokens={num_tokens} heads={heads} dim={dim}: ok")


# =============================================================================
#  CLI entry point
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="rotary embedding through TensorView")
    parser.add_argument("--tokens", type=int, default=NUM_TOKENS)
    parser.add_argument("--heads", type=int, default=NUM_HEADS)
    parser.add_argument("--dim", type=int, default=HEAD_DIM)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()

    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cuda"
    torch.manual_seed(0)

    if args.no_check:
        print("Reference check skipped.")
        raise SystemExit(0)

    run_case(args.tokens, args.heads, args.dim, device)
    # A token count that is not a multiple of the tile height leaves a partial tail block;
    # a head dim of 96 gives a non-power-of-two half width.
    run_case(args.tokens - 5, args.heads, args.dim, device)
    run_case(2048, 8, 96, device)
    print("Test Passed!")
