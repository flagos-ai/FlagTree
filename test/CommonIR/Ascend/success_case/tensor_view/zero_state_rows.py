"""zero_state_rows: zero the state rows named by a slot index.

There is nothing to read: a tile of zeros is staged in UB and written to the named rows
through a GatherScatterView, so each row moves as one block transfer. A slot outside the
state pool is skipped by the view instead of written out of bounds; rows that no slot names
keep their contents.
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
def zero_state_rows_kernel(state, slot_index, num_tokens, num_slots, WIDTH: tl.constexpr, BLOCK_T: tl.constexpr,
                           BLOCK_WIDTH: tl.constexpr):
    tile = tl.program_id(0)
    tokens = tile * BLOCK_T + tl.arange(0, BLOCK_T)
    slot = tl.load(slot_index + tokens, mask=tokens < num_tokens, other=-1).to(tl.int32)

    state_view = tle.make_gather_scatter_view(state, shape=[num_slots, WIDTH], strides=[WIDTH, 1],
                                              tile=[BLOCK_T, BLOCK_WIDTH], sparse_dim=[0], bounds_check=True)
    zeros = tl.zeros((BLOCK_T, BLOCK_WIDTH), dtype=state.dtype.element_ty)
    tle.tile_store(state_view, value=zeros, index=(slot, 0), src_space=tle.language.dsa.ascend.UB)


# =============================================================================
#  Operator entry
# =============================================================================
def zero_state_rows(state, slot_index, block_t=BLOCK_T):
    """state is [num_slots, row_width] and slot_index is [num_tokens]."""
    num_tokens = slot_index.numel()
    num_slots, width = state.shape
    grid = (triton.cdiv(num_tokens, block_t), )
    zero_state_rows_kernel[grid](state, slot_index, num_tokens, num_slots, WIDTH=width, BLOCK_T=block_t,
                                 BLOCK_WIDTH=triton.next_power_of_2(width))
    return state


def run_case(num_tokens, num_slots, width, device):
    state = torch.randn((num_slots, width), dtype=torch.float16, device=device)
    slot_index = torch.randperm(num_slots, device=device)[:num_tokens].to(torch.int32)
    # The first entries name slots outside the pool: -1 and num_slots + 7.
    # The view skips them instead of writing out of bounds.
    poisoned = max(1, num_tokens // 10)
    slot_index[:poisoned] = -1
    slot_index[poisoned:2 * poisoned] = num_slots + 7

    zero_state_rows(state, slot_index)

    valid = (slot_index >= 0) & (slot_index < num_slots)
    expected = state.clone()
    expected[slot_index[valid].long()] = 0
    torch.testing.assert_close(state, expected)
    print(f"  tokens={num_tokens} slots={num_slots} width={width}: ok")


# =============================================================================
#  CLI entry point
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="state row zeroing through TensorView")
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
