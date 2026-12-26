"""gather_state_rows: collect one state row per token out of a slot-addressed state pool.

The state rows are read through a GatherScatterView whose sparse dimension takes the slot
indices, so each row moves as one block transfer. A token whose slot lies outside the pool
is zeroed by the view instead of being read, and the per-token output tile is written
through a PartitionView.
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
ROW_WIDTH = 512
BLOCK_T = 32


# =============================================================================
#  Kernel
# =============================================================================
@triton.jit
def gather_state_rows_kernel(out, state, slot_index, num_tokens, num_slots, WIDTH: tl.constexpr, BLOCK_T: tl.constexpr,
                             BLOCK_WIDTH: tl.constexpr):
    tile = tl.program_id(0)
    tokens = tile * BLOCK_T + tl.arange(0, BLOCK_T)
    slot = tl.load(slot_index + tokens, mask=tokens < num_tokens, other=-1).to(tl.int32)

    state_view = tle.make_gather_scatter_view(state, shape=[num_slots, WIDTH], strides=[WIDTH, 1],
                                              tile=[BLOCK_T, BLOCK_WIDTH], sparse_dim=[0], bounds_check=True)
    values = tle.tile_load(state_view, index=(slot, 0), dst_space=tle.language.dsa.ascend.UB)

    out_view = tle.make_partition_view(out, shape=[num_tokens, WIDTH], strides=[WIDTH, 1], tile=[BLOCK_T, BLOCK_WIDTH])
    tle.tile_store(out_view, value=values, index=(tile, 0), src_space=tle.language.dsa.ascend.UB)


# =============================================================================
#  Operator entry
# =============================================================================
def gather_state_rows(slot_index, state, block_t=BLOCK_T):
    """slot_index is [num_tokens] and state is [num_slots, row_width]; returns [num_tokens, row_width]."""
    num_tokens = slot_index.numel()
    num_slots, width = state.shape
    out = torch.zeros((num_tokens, width), dtype=state.dtype, device=state.device)
    grid = (triton.cdiv(num_tokens, block_t), )
    gather_state_rows_kernel[grid](out, state, slot_index, num_tokens, num_slots, WIDTH=width, BLOCK_T=block_t,
                                   BLOCK_WIDTH=triton.next_power_of_2(width))
    return out


def run_case(num_tokens, num_slots, width, device):
    state = torch.randn((num_slots, width), dtype=torch.float16, device=device)
    slot_index = torch.randperm(num_slots, device=device)[:num_tokens].to(torch.int32)
    # The first entries name slots outside the pool: -1 and num_slots + 7.
    # The view zeroes them instead of reading out of bounds.
    poisoned = max(1, num_tokens // 10)
    slot_index[:poisoned] = -1
    slot_index[poisoned:2 * poisoned] = num_slots + 7

    out = gather_state_rows(slot_index, state)

    valid = (slot_index >= 0) & (slot_index < num_slots)
    expected = torch.zeros((num_tokens, width), dtype=torch.float16, device=device)
    expected[valid] = state[slot_index[valid].long()]
    torch.testing.assert_close(out, expected)
    print(f"  tokens={num_tokens} slots={num_slots} width={width}: ok")


# =============================================================================
#  CLI entry point
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="state row gather through TensorView")
    parser.add_argument("--tokens", type=int, default=NUM_TOKENS)
    parser.add_argument("--slots", type=int, default=NUM_SLOTS)
    parser.add_argument("--width", type=int, default=ROW_WIDTH)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()

    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cuda"
    torch.manual_seed(0)

    if args.no_check:
        print("Reference check skipped.")
        raise SystemExit(0)

    run_case(args.tokens, args.slots, args.width, device)
    # A token count that is not a multiple of the tile height leaves a partial tail block;
    # a width that is not a power of two makes the dense tile wider than the view.
    run_case(args.tokens - 9, args.slots, args.width, device)
    run_case(2048, 4096, 768, device)
    print("Test Passed!")
