"""topk_softmax: softmax each row, pick the k largest experts, and renormalise their weights.

The logits tile is read through a PartitionView and the selection runs in registers: the
softmax pass and the k per-row maxima all work on the same staged tile, so no column of the
logits is fetched twice.
"""
import argparse

import torch
import triton
import triton.language as tl
from triton.experimental import tle

# =============================================================================
#  Compile-time configuration
# =============================================================================
NUM_TOKENS = 1024
NUM_EXPERTS = 256
TOP_K = 6
BLOCK_T = 8


# =============================================================================
#  Kernel
# =============================================================================
@triton.jit
def topk_softmax_kernel(logits_src, weights_out, indices_out, source_rows_out, num_tokens, EXPERTS: tl.constexpr,
                        K: tl.constexpr, BLOCK_T: tl.constexpr):
    tile = tl.program_id(0)
    tokens = tile * BLOCK_T + tl.arange(0, BLOCK_T)
    experts = tl.arange(0, EXPERTS)

    logits_view = tle.make_partition_view(logits_src, shape=[num_tokens, EXPERTS], strides=[EXPERTS, 1],
                                          tile=[BLOCK_T, EXPERTS])
    logits = tle.tile_load(logits_view, index=(tile, 0), dst_space=tle.language.dsa.ascend.UB).to(tl.float32)

    probs = tl.exp(logits - tl.max(logits, axis=1)[:, None])
    probs = probs / (tl.sum(probs, axis=1)[:, None] + 1e-8)

    selected = tl.zeros([BLOCK_T], dtype=tl.float32)
    for rank in range(K):
        value, expert = tl.max(probs, axis=1, return_indices=True)
        tl.store(weights_out + tokens * K + rank, value, mask=tokens < num_tokens)
        tl.store(indices_out + tokens * K + rank, expert.to(tl.int32), mask=tokens < num_tokens)
        tl.store(source_rows_out + tokens * K + rank, (rank * num_tokens + tokens).to(tl.int32), mask=tokens
                 < num_tokens)
        selected += value
        probs = tl.where(experts[None, :] == expert[:, None], -float("inf"), probs)

    norm = selected + 1e-8
    for rank in range(K):
        offset = tokens * K + rank
        weight = tl.load(weights_out + offset, mask=tokens < num_tokens)
        tl.store(weights_out + offset, weight / norm, mask=tokens < num_tokens)


# =============================================================================
#  Operator entry
# =============================================================================
def topk_softmax(logits, top_k, block_t=BLOCK_T):
    """logits is [num_tokens, num_experts]; returns (weights [num_tokens, top_k],
    indices [num_tokens, top_k], source rows [num_tokens, top_k])."""
    num_tokens, experts = logits.shape
    weights = torch.empty((num_tokens, top_k), dtype=torch.float32, device=logits.device)
    indices = torch.empty((num_tokens, top_k), dtype=torch.int32, device=logits.device)
    source_rows = torch.empty((num_tokens, top_k), dtype=torch.int32, device=logits.device)
    grid = (triton.cdiv(num_tokens, block_t), )
    topk_softmax_kernel[grid](logits, weights, indices, source_rows, num_tokens, EXPERTS=experts, K=top_k,
                              BLOCK_T=block_t)
    return weights, indices, source_rows


def run_case(num_tokens, experts, top_k, device):
    logits = torch.randn((num_tokens, experts), dtype=torch.float32, device=device)

    weights, indices, source_rows = topk_softmax(logits, top_k)

    probs = torch.softmax(logits, dim=-1)
    expected_weights, expected_indices = torch.topk(probs, top_k, dim=-1)
    expected_weights = expected_weights / expected_weights.sum(-1, keepdim=True)
    expected_sources = (torch.arange(top_k, device=device)[None, :] * num_tokens +
                        torch.arange(num_tokens, device=device)[:, None]).to(torch.int32)
    torch.testing.assert_close(weights, expected_weights, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(indices, expected_indices.to(torch.int32))
    torch.testing.assert_close(source_rows, expected_sources)
    print(f"  tokens={num_tokens} experts={experts} top_k={top_k}: ok")


# =============================================================================
#  CLI entry point
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="softmax top-k routing through TensorView")
    parser.add_argument("--tokens", type=int, default=NUM_TOKENS)
    parser.add_argument("--experts", type=int, default=NUM_EXPERTS)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()

    device = "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cuda"
    torch.manual_seed(0)

    if args.no_check:
        print("Reference check skipped.")
        raise SystemExit(0)

    run_case(args.tokens, args.experts, args.top_k, device)
    # A token count that is not a multiple of the tile height leaves a partial tail block;
    # an expert count that is not a power of two makes the dense tile wider than the view.
    run_case(args.tokens - 5, args.experts, args.top_k, device)
    run_case(512, 200, 4, device)
    print("Test Passed!")
