"""silu_and_mul_with_clamp: gate one input through silu, clamp both sides, and multiply.

Both inputs are read through PartitionViews and the product is written through a
PartitionView, so the element-wise chain sees three block transfers instead of two strided
element streams.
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
FEATURE_DIM = 1024
CLAMP_LIMIT = 10.0
BLOCK_T = 4


# =============================================================================
#  Kernel
# =============================================================================
@triton.jit
def silu_and_mul_with_clamp_kernel(out, gate_src, up_src, num_tokens, DIM: tl.constexpr, BLOCK_T: tl.constexpr,
                                   BLOCK_D: tl.constexpr, LIMIT: tl.constexpr):
    tile = tl.program_id(0)
    gate_view = tle.make_partition_view(gate_src, shape=[num_tokens, DIM], strides=[DIM, 1], tile=[BLOCK_T, BLOCK_D])
    gate = tle.tile_load(gate_view, index=(tile, 0), dst_space=tle.language.dsa.ascend.UB).to(tl.float32)
    up_view = tle.make_partition_view(up_src, shape=[num_tokens, DIM], strides=[DIM, 1], tile=[BLOCK_T, BLOCK_D])
    up = tle.tile_load(up_view, index=(tile, 0), dst_space=tle.language.dsa.ascend.UB).to(tl.float32)

    gate = tl.minimum(gate, LIMIT)
    up = tl.minimum(tl.maximum(up, -LIMIT), LIMIT)
    result = gate / (1.0 + tl.exp(-gate)) * up

    out_view = tle.make_partition_view(out, shape=[num_tokens, DIM], strides=[DIM, 1], tile=[BLOCK_T, BLOCK_D])
    tle.tile_store(out_view, value=result.to(out.dtype.element_ty), index=(tile, 0),
                   src_space=tle.language.dsa.ascend.UB)


# =============================================================================
#  Operator entry
# =============================================================================
def silu_and_mul_with_clamp(gate_src, up_src, limit=CLAMP_LIMIT, block_t=BLOCK_T):
    """gate_src and up_src are [num_tokens, feature_dim]; returns the same shape."""
    num_tokens, dim = gate_src.shape
    out = torch.empty((num_tokens, dim), dtype=gate_src.dtype, device=gate_src.device)
    grid = (triton.cdiv(num_tokens, block_t), )
    silu_and_mul_with_clamp_kernel[grid](out, gate_src, up_src, num_tokens, DIM=dim, BLOCK_T=block_t,
                                         BLOCK_D=triton.next_power_of_2(dim), LIMIT=limit)
    return out


def run_case(num_tokens, dim, device, limit=CLAMP_LIMIT):
    gate_src = torch.randn((num_tokens, dim), dtype=torch.float16, device=device)
    up_src = torch.randn((num_tokens, dim), dtype=torch.float16, device=device)

    out = silu_and_mul_with_clamp(gate_src, up_src, limit)

    gate = torch.clamp(gate_src.float(), max=limit)
    expected = (gate / (1.0 + torch.exp(-gate)) * torch.clamp(up_src.float(), -limit, limit)).to(torch.float16)
    torch.testing.assert_close(out, expected)
    print(f"  tokens={num_tokens} dim={dim} limit={limit}: ok")


# =============================================================================
#  CLI entry point
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="clamped silu-and-mul through TensorView")
    parser.add_argument("--tokens", type=int, default=NUM_TOKENS)
    parser.add_argument("--dim", type=int, default=FEATURE_DIM)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()

    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cuda"
    torch.manual_seed(0)

    if args.no_check:
        print("Reference check skipped.")
        raise SystemExit(0)

    run_case(args.tokens, args.dim, device)
    # A token count that is not a multiple of the tile height leaves a partial tail block;
    # a feature dim that is not a power of two makes the dense tile wider than the view.
    run_case(args.tokens - 5, args.dim, device)
    run_case(2048, 768, device)
    print("Test Passed!")
