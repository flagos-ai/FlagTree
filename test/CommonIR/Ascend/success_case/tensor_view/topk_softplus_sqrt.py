"""topk_softplus_sqrt: score experts with softplus, take a square root, pick the k largest, and rescale.

The gate tile is read through a PartitionView; the softplus, the square root, the bias add
and the k per-row selections all run on the staged tile, and only the 2.5-normalised
weights are written out.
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
SCALE = 2.5
BLOCK_T = 8


# =============================================================================
#  Kernel
# =============================================================================
@triton.jit
def topk_softplus_sqrt_kernel(gate_src, bias, weights_out, indices_out, source_rows_out, num_tokens,
                              EXPERTS: tl.constexpr, K: tl.constexpr, SCALE: tl.constexpr, BLOCK_T: tl.constexpr):
    tile = tl.program_id(0)
    tokens = tile * BLOCK_T + tl.arange(0, BLOCK_T)
    experts = tl.arange(0, EXPERTS)

    gate_view = tle.make_partition_view(gate_src, shape=[num_tokens, EXPERTS], strides=[EXPERTS, 1],
                                        tile=[BLOCK_T, EXPERTS])
    gate = tle.tile_load(gate_view, index=(tile, 0), dst_space=tle.language.dsa.ascend.UB).to(tl.float32)

    gate = tl.where(gate > 20.0, gate, tl.log(1.0 + tl.exp(gate)))
    scores = tl.sqrt(gate) + tl.load(bias + experts).to(tl.float32)[None, :]

    total = tl.zeros([BLOCK_T], dtype=tl.float32)
    for rank in range(K):
        score, expert = tl.max(scores, axis=1, return_indices=True)
        expert = expert.to(tl.int32)
        weight = score - tl.load(bias + expert, mask=tokens < num_tokens, other=0.0).to(tl.float32)
        total += weight
        tl.store(weights_out + tokens * K + rank, weight, mask=tokens < num_tokens)
        tl.store(indices_out + tokens * K + rank, expert, mask=tokens < num_tokens)
        tl.store(source_rows_out + tokens * K + rank, (rank * num_tokens + tokens).to(tl.int32), mask=tokens
                 < num_tokens)
        scores = tl.where(experts[None, :] == expert[:, None], -float("inf"), scores)

    scale = SCALE / tl.where(total > 0.0, total, 1.0)
    for rank in range(K):
        offset = tokens * K + rank
        weight = tl.load(weights_out + offset, mask=tokens < num_tokens)
        tl.store(weights_out + offset, weight * scale, mask=tokens < num_tokens)


# =============================================================================
#  Operator entry
# =============================================================================
def topk_softplus_sqrt(gate_src, bias, top_k, scale=SCALE, block_t=BLOCK_T):
    """gate_src is [num_tokens, num_experts] and bias is [num_experts]; returns (weights,
    indices, source rows), each [num_tokens, top_k]."""
    num_tokens, experts = gate_src.shape
    weights = torch.empty((num_tokens, top_k), dtype=torch.float32, device=gate_src.device)
    indices = torch.empty((num_tokens, top_k), dtype=torch.int32, device=gate_src.device)
    source_rows = torch.empty((num_tokens, top_k), dtype=torch.int32, device=gate_src.device)
    grid = (triton.cdiv(num_tokens, block_t), )
    topk_softplus_sqrt_kernel[grid](gate_src, bias, weights, indices, source_rows, num_tokens, EXPERTS=experts, K=top_k,
                                    SCALE=scale, BLOCK_T=block_t)
    return weights, indices, source_rows


def run_case(num_tokens, experts, top_k, device, scale=SCALE):
    gate_src = torch.randn((num_tokens, experts), dtype=torch.float32, device=device)
    bias = torch.randn(experts, dtype=torch.float32, device=device) * 0.1

    weights, indices, source_rows = topk_softplus_sqrt(gate_src, bias, top_k, scale)

    scores = torch.sqrt(torch.log1p(torch.exp(gate_src.float()))) + bias
    top_scores, expected_indices = torch.topk(scores, top_k, dim=-1)
    expected_weights = top_scores - bias[expected_indices]
    expected_weights = expected_weights * (scale / expected_weights.sum(-1, keepdim=True))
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
    parser = argparse.ArgumentParser(description="softplus-sqrt top-k routing through TensorView")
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
