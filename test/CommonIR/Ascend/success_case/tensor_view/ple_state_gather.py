"""ple_state_gather: collect one three-dimensional state row per token out of a slot pool.

The state is [num_slots, height, width] and each slot names a whole [height, width] block.
A GatherScatterView with the slot axis sparse and a three-dimensional tile moves one block
per token; a slot outside the pool is zeroed by the view. The output block is written
through a PartitionView of the same rank.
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
NUM_SLOTS = 32768
STATE_HEIGHT = 8
STATE_WIDTH = 128
BLOCK_T = 32


# =============================================================================
#  Kernel
# =============================================================================
@triton.jit
def ple_state_gather_kernel(out, state, slot_index, num_tokens, num_slots, HEIGHT: tl.constexpr, WIDTH: tl.constexpr,
                            BLOCK_T: tl.constexpr):
    tile = tl.program_id(0)
    tokens = tile * BLOCK_T + tl.arange(0, BLOCK_T)
    slot = tl.load(slot_index + tokens, mask=tokens < num_tokens, other=-1).to(tl.int32)

    state_view = tle.make_gather_scatter_view(state, shape=[num_slots, HEIGHT,
                                                            WIDTH], strides=[HEIGHT * WIDTH, WIDTH, 1],
                                              tile=[BLOCK_T, HEIGHT, WIDTH], sparse_dim=[0], bounds_check=True)
    values = tle.tile_load(state_view, index=(slot, 0, 0), dst_space=tle.language.dsa.ascend.UB)

    out_view = tle.make_partition_view(out, shape=[num_tokens, HEIGHT, WIDTH], strides=[HEIGHT * WIDTH, WIDTH, 1],
                                       tile=[BLOCK_T, HEIGHT, WIDTH])
    tle.tile_store(out_view, value=values, index=(tile, 0, 0), src_space=tle.language.dsa.ascend.UB)


# =============================================================================
#  Operator entry
# =============================================================================
def ple_state_gather(slot_index, state, block_t=BLOCK_T):
    """slot_index is [num_tokens] and state is [num_slots, height, width]; returns [num_tokens, height, width]."""
    num_tokens = slot_index.numel()
    num_slots, height, width = state.shape
    out = torch.zeros((num_tokens, height, width), dtype=state.dtype, device=state.device)
    grid = (triton.cdiv(num_tokens, block_t), )
    ple_state_gather_kernel[grid](out, state, slot_index, num_tokens, num_slots, HEIGHT=height, WIDTH=width,
                                  BLOCK_T=block_t)
    return out


def run_case(num_tokens, num_slots, height, width, device):
    state = torch.randn((num_slots, height, width), dtype=torch.float16, device=device)
    slot_index = torch.randperm(num_slots, device=device)[:num_tokens].to(torch.int32)
    # The first entries name slots outside the pool: -1 and num_slots + 7.
    # The view zeroes them instead of reading out of bounds.
    poisoned = max(1, num_tokens // 10)
    slot_index[:poisoned] = -1
    slot_index[poisoned:2 * poisoned] = num_slots + 7

    out = ple_state_gather(slot_index, state)

    valid = (slot_index >= 0) & (slot_index < num_slots)
    expected = torch.zeros((num_tokens, height, width), dtype=torch.float16, device=device)
    expected[valid] = state[slot_index[valid].long()]
    torch.testing.assert_close(out, expected)
    print(f"  tokens={num_tokens} slots={num_slots} height={height} width={width}: ok")


# =============================================================================
#  CLI entry point
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="three-dimensional state gather through TensorView")
    parser.add_argument("--tokens", type=int, default=NUM_TOKENS)
    parser.add_argument("--slots", type=int, default=NUM_SLOTS)
    parser.add_argument("--height", type=int, default=STATE_HEIGHT)
    parser.add_argument("--width", type=int, default=STATE_WIDTH)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()

    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cuda"
    torch.manual_seed(0)

    if args.no_check:
        print("Reference check skipped.")
        raise SystemExit(0)

    run_case(args.tokens, args.slots, args.height, args.width, device)
    # A token count that is not a multiple of the tile height leaves a partial tail block;
    # a width that is not a power of two makes the dense tile wider than the view.
    run_case(args.tokens - 9, args.slots, args.height, args.width, device)
    run_case(2048, 4096, 4, 96, device)
    print("Test Passed!")
