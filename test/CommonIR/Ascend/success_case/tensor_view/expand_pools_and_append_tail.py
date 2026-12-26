"""expand_pools_and_append_tail: build per-row expert indices from a pool table and a tail range.

Each row is top_k pool entries followed by the tail of its sequence. The indices are
computed element-wise; the output tile is written through a PartitionView, so the widening
of the row into top_k + period - 1 columns stays one block transfer.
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
POOL_GROUPS = 8
PERIOD = 4
BLOCK_T = 32


# =============================================================================
#  Kernel
# =============================================================================
@triton.jit
def expand_pools_kernel(out, pool, seq_len, num_rows, GROUPS: tl.constexpr, PERIOD: tl.constexpr, TOP_K: tl.constexpr,
                        OUT_COLS: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):
    tile = tl.program_id(0)
    rows = tile * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.arange(0, BLOCK_C)

    length = tl.load(seq_len + rows, mask=rows < num_rows, other=0).to(tl.int32)
    tail_start = (length // PERIOD) * PERIOD
    tail_count = length - tail_start

    group = cols[None, :] // PERIOD
    offset = cols[None, :] % PERIOD
    is_pool = cols[None, :] < TOP_K
    pool_row = tl.load(pool + rows[:, None] * GROUPS + group, mask=(rows[:, None] < num_rows) & is_pool,
                       other=-1).to(tl.int32)
    pooled = tl.where(pool_row >= 0, pool_row * PERIOD + offset, -1)

    tail_offset = cols[None, :] - TOP_K
    is_tail = (tail_offset >= 0) & (tail_offset < tail_count[:, None])
    tail = tl.where(is_tail, tail_start[:, None] + tail_offset, -1)

    result = tl.where(is_pool, pooled, tail).to(tl.int32)
    out_view = tle.make_partition_view(out, shape=[num_rows, OUT_COLS], strides=[OUT_COLS, 1], tile=[BLOCK_T, BLOCK_C])
    tle.tile_store(out_view, value=result, index=(tile, 0), src_space=tle.language.dsa.ascend.UB)


# =============================================================================
#  Operator entry
# =============================================================================
def expand_pools_and_append_tail(pool, seq_len, period, block_t=BLOCK_T):
    """pool is [num_rows, groups] and seq_len is [num_rows]; returns [num_rows, groups * period + period - 1]."""
    num_rows, groups = pool.shape
    top_k = groups * period
    out_cols = top_k + period - 1
    out = torch.empty((num_rows, out_cols), dtype=torch.int32, device=pool.device)
    grid = (triton.cdiv(num_rows, block_t), )
    expand_pools_kernel[grid](out, pool, seq_len, num_rows, GROUPS=groups, PERIOD=period, TOP_K=top_k,
                              OUT_COLS=out_cols, BLOCK_T=block_t, BLOCK_C=triton.next_power_of_2(out_cols))
    return out


def run_case(num_rows, groups, period, device):
    top_k = groups * period
    out_cols = top_k + period - 1
    pool = torch.randint(-1, top_k, (num_rows, groups), dtype=torch.int32, device=device)
    seq_len = torch.randint(0, top_k + 1, (num_rows, ), dtype=torch.int32, device=device)

    out = expand_pools_and_append_tail(pool, seq_len, period)

    group = torch.arange(top_k, dtype=torch.int32, device=device)[None, :] // period
    pooled = torch.where(
        pool[torch.arange(num_rows)[:, None], group.minimum(torch.tensor(groups - 1))] >= 0,
        pool[torch.arange(num_rows)[:, None], group.minimum(torch.tensor(groups - 1))] * period +
        torch.arange(top_k, dtype=torch.int32, device=device)[None, :] % period,
        torch.tensor(-1, dtype=torch.int32, device=device))
    tail_start = (seq_len // period) * period
    tail_count = seq_len - tail_start
    tail = torch.full((num_rows, period - 1), -1, dtype=torch.int32, device=device)
    for k in range(period - 1):
        tail[:, k] = torch.where(k < tail_count, tail_start + k, torch.tensor(-1, dtype=torch.int32, device=device))
    expected = torch.cat([pooled, tail], dim=1)
    torch.testing.assert_close(out, expected)
    print(f"  rows={num_rows} groups={groups} period={period} cols={out_cols}: ok")


# =============================================================================
#  CLI entry point
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="pool expansion with tail indices through TensorView")
    parser.add_argument("--rows", type=int, default=NUM_ROWS)
    parser.add_argument("--groups", type=int, default=POOL_GROUPS)
    parser.add_argument("--period", type=int, default=PERIOD)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()

    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cuda"
    torch.manual_seed(0)

    if args.no_check:
        print("Reference check skipped.")
        raise SystemExit(0)

    run_case(args.rows, args.groups, args.period, device)
    # A row count that is not a multiple of the tile height leaves a partial tail block;
    # period 5 widens the row into a non-power-of-two column count.
    run_case(args.rows - 9, args.groups, args.period, device)
    run_case(2048, 6, 5, device)
    print("Test Passed!")
