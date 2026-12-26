"""mhc_post: combine four residual branches with per-token mixing coefficients and a gate.

The residuals are [num_tokens, 4, width] and the output has the same shape. Each branch is
read through a PartitionView of one residual row, weighted by its mixing column, and the
four weighted branches plus the gated input are accumulated in registers and written with
one PartitionView store.
"""
import argparse

import torch
import triton
import triton.language as tl
from triton.experimental import tle

# =============================================================================
#  Compile-time configuration
# =============================================================================
NUM_TOKENS = 4096
WIDTH = 1024
NUM_BRANCHES = 4
BLOCK_T = 4
BLOCK_W = 256


# =============================================================================
#  Kernel
# =============================================================================
@triton.jit
def mhc_post_kernel(x, residual, post, comb, out, num_tokens, WIDTH: tl.constexpr, BLOCK_T: tl.constexpr,
                    BLOCK_W: tl.constexpr):
    pid_t = tl.program_id(0)
    pid_w = tl.program_id(1)
    tokens = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    branches = tl.arange(0, 4)

    x_view = tle.make_partition_view(x, shape=[num_tokens, WIDTH], strides=[WIDTH, 1], tile=[BLOCK_T, BLOCK_W])
    x_tile = tle.tile_load(x_view, index=(pid_t, pid_w), dst_space=tle.language.dsa.ascend.UB).to(tl.float32)

    residual_view = tle.make_partition_view(residual, shape=[num_tokens, 4, WIDTH], strides=[4 * WIDTH, WIDTH, 1],
                                            tile=[BLOCK_T, 1, BLOCK_W])
    acc = tl.zeros([BLOCK_T, 4, BLOCK_W], dtype=tl.float32)
    for branch in range(4):
        residual_row = tl.reshape(
            tle.tile_load(residual_view, index=(pid_t, branch, pid_w), dst_space=tle.language.dsa.ascend.UB),
            (BLOCK_T, BLOCK_W))
        weight = tl.load(comb + tokens[:, None] * 16 + branch * 4 + branches[None, :], mask=tokens[:, None]
                         < num_tokens, other=0.0).to(tl.float32)
        acc += weight[:, :, None] * residual_row[:, None, :].to(tl.float32)

    gate = tl.load(post + tokens[:, None] * 4 + branches[None, :], mask=tokens[:, None] < num_tokens,
                   other=0.0).to(tl.float32)
    acc += gate[:, :, None] * x_tile[:, None, :]

    out_view = tle.make_partition_view(out, shape=[num_tokens, 4, WIDTH], strides=[4 * WIDTH, WIDTH, 1],
                                       tile=[BLOCK_T, 4, BLOCK_W])
    tle.tile_store(out_view, value=acc.to(out.dtype.element_ty), index=(pid_t, 0, pid_w),
                   src_space=tle.language.dsa.ascend.UB)


# =============================================================================
#  Operator entry
# =============================================================================
def mhc_post(x, residual, post, comb, block_t=BLOCK_T, block_w=BLOCK_W):
    """x is [num_tokens, width], residual is [num_tokens, 4, width], post is [num_tokens, 4, 1],
    comb is [num_tokens, 4, 4]; returns [num_tokens, 4, width]."""
    num_tokens, width = x.shape
    out = torch.empty((num_tokens, 4, width), dtype=residual.dtype, device=x.device)
    grid = (triton.cdiv(num_tokens, block_t), triton.cdiv(width, block_w))
    mhc_post_kernel[grid](x, residual, post, comb, out, num_tokens, WIDTH=width, BLOCK_T=block_t, BLOCK_W=block_w)
    return out


def run_case(num_tokens, width, device):
    x = torch.randn((num_tokens, width), dtype=torch.bfloat16, device=device)
    residual = torch.randn((num_tokens, 4, width), dtype=torch.bfloat16, device=device)
    post = torch.randn((num_tokens, 4, 1), dtype=torch.float32, device=device)
    comb = torch.randn((num_tokens, 4, 4), dtype=torch.float32, device=device)

    out = mhc_post(x, residual, post, comb)

    expected = (x.float()[:, None, :] * post + torch.bmm(comb.mT, residual.float())).to(torch.bfloat16)
    torch.testing.assert_close(out, expected, rtol=5e-2, atol=5e-2)
    print(f"  tokens={num_tokens} width={width}: ok")


# =============================================================================
#  CLI entry point
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="mhc post mixing through TensorView")
    parser.add_argument("--tokens", type=int, default=NUM_TOKENS)
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()

    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cuda"
    torch.manual_seed(0)

    if args.no_check:
        print("Reference check skipped.")
        raise SystemExit(0)

    run_case(args.tokens, args.width, device)
    # A token count that is not a multiple of the tile height leaves a partial tail block;
    # a width that is not a power of two makes the dense tile wider than the view.
    run_case(args.tokens - 5, args.width, device)
    run_case(2048, 768, device)
    print("Test Passed!")
