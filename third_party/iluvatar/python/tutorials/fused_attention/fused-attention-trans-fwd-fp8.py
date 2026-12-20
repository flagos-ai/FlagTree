"""
Forward attention: Triton FP8 and BF16, with a PyTorch SDPA BF16 comparison.

Examples (run on an idle GPU):
    python fused-attention-trans-fwd-fp8.py --perf --dtype fp8
    python fused-attention-trans-fwd-fp8.py --perf --dtype bf16
    python fused-attention-trans-fwd-fp8.py --acc --dtype all

FP8 inputs are already quantized E4M3 or E5M2 tensors; output is BF16.
The Triton path supports full tiles of self-attention and has no backward.

"""

import argparse
import csv
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import triton
import triton.language as tl

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)

version = tuple(map(int, triton.__version__.split('.')[:2]))

if version >= (2, 0) and version < (3, 0):
    from triton.language.math import fast_dividef
elif version >= (3, 0):
    from triton.language.extra.cuda.libdevice import fast_dividef
else:
    raise ValueError(f"不支持的 Triton 版本: {triton.__version__}")


@triton.jit
def _fwd_kernel(
    Q,
    K,
    V,
    sm_scale,
    L,
    Out,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qk,
    stride_kz,
    stride_kh,
    stride_kn,
    stride_kk,
    stride_vz,
    stride_vh,
    stride_vk,
    stride_vn,
    stride_oz,
    stride_oh,
    stride_om,
    stride_on,
    H,
    KV_H,
    N_CTX,
    BLOCK_M: tl.constexpr,
    BLOCK_SN: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    FP8_SCALE_LOG2: tl.constexpr,
):
    sm_scale *= 1.44269504  # 1/log(2)
    pid_m = tl.program_id(0)
    start_z = tl.program_id(1)
    start_h = tl.program_id(2)
    if IS_CAUSAL:
        num_m_blocks = tl.cdiv(N_CTX, BLOCK_M)
        start_m = tl.where(start_h % 2 == 0, num_m_blocks - pid_m - 1, pid_m)
    else:
        start_m = pid_m

    # initialize offsets
    offs_zh = ((start_z * H) + start_h)
    if GROUP_SIZE != 1:
        start_h_kv = start_h // GROUP_SIZE
    else:
        start_h_kv = start_h
    kv_offs_zh = ((start_z * KV_H) + start_h_kv)

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_n = tl.arange(0, BLOCK_SN)
    off_q = offs_zh * stride_qh + offs_m[None, :] * stride_qm + offs_d[:, None] * stride_qk
    off_k = kv_offs_zh * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kk
    off_v = kv_offs_zh * stride_vh + offs_n[None, :] * stride_vk + offs_d[:, None] * stride_vn

    # Initialize pointers to Q, K, V
    q_ptrs = Q + off_q
    k_ptrs = K + off_k
    v_ptrs = V + off_v
    # initialize pointer to m and l
    m_prev = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_prev = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_DMODEL, BLOCK_M], dtype=tl.float32)

    q = tl.load(q_ptrs)

    # loop over k, v and update accumulator
    hi = (start_m + 1) * BLOCK_M if IS_CAUSAL else N_CTX
    for start_n in range(0, hi, BLOCK_SN):
        k = tl.load(k_ptrs)
        qk = tl.zeros([BLOCK_SN, BLOCK_M], dtype=tl.float32)
        qk += tl.dot(k, q)
        if IS_CAUSAL:
            if start_n >= start_m * BLOCK_M:
                qk = tl.where(offs_m[None, :] >= (start_n + offs_n[:, None]), qk, float("-inf"))

        v = tl.load(v_ptrs)
        m_curr = tl.maximum(tl.max(qk, 0) * sm_scale, m_prev)

        alpha = tl.math.exp2(m_prev - m_curr)
        p = tl.math.exp2(qk * sm_scale - (m_curr - FP8_SCALE_LOG2)[None, :])
        p_cast = p.to(V.dtype.element_ty)
        l_prev = l_prev * alpha + tl.sum(p, 0)

        acc *= alpha[None, :]
        acc += tl.dot(v, p_cast)
        m_prev = m_curr

        # update pointers
        k_ptrs += BLOCK_SN * stride_kn
        v_ptrs += BLOCK_SN * stride_vk

    acc = fast_dividef(acc, l_prev[None, :])

    # rematerialize offsets to save registers
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    # write back O
    offs_n = tl.arange(0, BLOCK_DMODEL)
    off_o = offs_zh * stride_oh + offs_m[None, :] * stride_om + offs_n[:, None] * stride_on
    out_ptrs = Out + off_o
    tl.store(out_ptrs, acc)


def _triton_config(device, dtype):
    capability = torch.cuda.get_device_capability(device)
    if capability == (7, 1):
        return 256, 128, 16, 1
    if capability == (8, 1):
        return 512, 128 if dtype == torch.bfloat16 else 256, 32, 3
    raise ValueError(f"Unsupported Triton device capability: {capability}")


class _TritonAttention(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, is_causal, sm_scale):
        batch, heads, n_ctx, head_dim = q.shape
        kv_heads = k.shape[1]
        block_m, block_n, num_warps, num_stages = _triton_config(q.device, q.dtype)
        if n_ctx % block_m:
            raise ValueError(f"Triton sequence length must be a multiple of {block_m}; got {n_ctx}")

        out = torch.empty_like(q, dtype=torch.bfloat16)
        # Keep the tuned kernel's launch signature; it does not store LSE.
        lse = torch.empty((batch, heads, n_ctx), device=q.device, dtype=torch.float32)
        fp8_scale_log2 = {torch.float8_e4m3fn: 8.0, torch.float8_e5m2: 15.0}.get(q.dtype, 0.0)
        _fwd_kernel[(n_ctx // block_m, batch, heads)](
            q,
            k,
            v,
            sm_scale,
            lse,
            out,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *out.stride(),
            heads,
            kv_heads,
            n_ctx,
            BLOCK_M=block_m,
            BLOCK_SN=block_n,
            BLOCK_DMODEL=head_dim,
            IS_CAUSAL=is_causal,
            GROUP_SIZE=heads // kv_heads,
            FP8_SCALE_LOG2=fp8_scale_log2,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return out

    @staticmethod
    def backward(ctx, do):
        raise NotImplementedError("Triton attention supports forward only")


def attention(q, k, v, is_causal, sm_scale, *, backend="auto"):
    """Attention on [B, H, N, D]; auto selects SDPA for BF16 and Triton for FP8."""
    if any(t.ndim != 4 for t in (q, k, v)):
        raise ValueError("Q, K and V must be four-dimensional tensors")
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError("Q, K and V must have the same dtype")
    if not (q.device == k.device == v.device):
        raise ValueError("Q, K and V must be on the same device")
    if q.dtype not in (torch.bfloat16, *_FP8_DTYPES):
        raise ValueError("Supported dtypes are BF16, float8_e4m3fn and float8_e5m2")
    if backend == "auto":
        backend = "torch-sdpa" if q.dtype == torch.bfloat16 else "triton"
    if backend not in ("triton", "torch-sdpa"):
        raise ValueError("backend must be auto, triton or torch-sdpa")
    if backend == "torch-sdpa":
        if q.dtype != torch.bfloat16:
            raise ValueError("The torch-sdpa backend supports BF16 inputs in this script")
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=0.0,
            is_causal=is_causal,
            scale=sm_scale,
            enable_gqa=q.shape[1] != k.shape[1],
        )
    if not q.is_cuda:
        raise ValueError("Triton attention requires a CUDA/CoreX device")
    if any(size <= 0 for t in (q, k, v) for size in t.shape):
        raise ValueError("Triton attention requires nonempty dimensions")
    if k.shape != v.shape or q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:]:
        raise ValueError("Triton requires matching batch, sequence and head dimensions, and K/V shapes")
    if q.shape[1] % k.shape[1]:
        raise ValueError("The number of query heads must be a multiple of KV heads")
    if q.shape[-1] not in (16, 32, 64, 128):
        raise ValueError("Triton head dimension must be 16, 32, 64 or 128")
    # The tuned kernel flattens batch/head offsets and has no boundary masks.
    if not all(t.is_contiguous() for t in (q, k, v)):
        raise ValueError("Triton attention requires contiguous Q, K and V")
    if not math.isfinite(sm_scale) or sm_scale <= 0:
        raise ValueError("Triton sm_scale must be finite and positive")
    with torch.cuda.device(q.device):
        return _TritonAttention.apply(q, k, v, is_causal, sm_scale)


def _make_inputs(batch, heads, kv_heads, n_ctx, head_dim, dtype, device, *, std=1.0, means=(0.0, 0.0, 0.0)):
    # Generate in BF16 because torch.randn does not support FP8 directly.
    shapes = [(batch, h, n_ctx, head_dim) for h in (heads, kv_heads, kv_heads)]
    return [
        torch.empty(shape, dtype=torch.bfloat16, device=device).normal_(mean=mean, std=std).to(dtype)
        for shape, mean in zip(shapes, means)
    ]


@torch.no_grad()
def torch_attention(q, k, v, is_causal, sm_scale):
    """FP32 reference using the quantized inputs, with bounded score memory."""
    batch, heads, n_ctx, _ = q.shape
    group = heads // k.shape[1]
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    cols = torch.arange(k.shape[2], device=q.device)
    for z in range(batch):
        for h in range(heads):
            k_head = k[z, h // group].float().transpose(0, 1)
            v_head = v[z, h // group].float()
            for start in range(0, n_ctx, 256):
                end = min(start + 256, n_ctx)
                scores = (q[z, h, start:end].float() @ k_head) * sm_scale
                if is_causal:
                    rows = torch.arange(start, end, device=q.device)
                    scores.masked_fill_(rows[:, None] < cols[None, :], float("-inf"))
                out[z, h, start:end] = torch.softmax(scores, dim=-1) @ v_head
    return out


@torch.no_grad()
def check_attention(batch, heads, kv_heads, n_ctx, head_dim, dtype, is_causal, *, sm_scale=0.2, device="cuda"):
    torch.manual_seed(20)
    # Retain the original accuracy distribution and its FP8 error tolerances.
    # Performance inputs use unit variance, as in the original benchmark.
    q, k, v = _make_inputs(batch, heads, kv_heads, n_ctx, head_dim, dtype, device, std=0.2, means=(0.1, 0.4, 0.3))
    allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        ref = torch_attention(q, k, v, is_causal, sm_scale)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    # FP8 also rounds P inside PV; comparing BF16 outputs does not remove that error.
    atol = {torch.bfloat16: 1e-2, torch.float8_e4m3fn: 5e-2, torch.float8_e5m2: 1e-1}[dtype]
    backends = ("triton", "torch-sdpa") if dtype == torch.bfloat16 else ("triton", )
    for backend in backends:
        actual = attention(q, k, v, is_causal, sm_scale, backend=backend)
        torch.testing.assert_close(actual.float(), ref, atol=atol, rtol=1e-2)
        assert actual.dtype == torch.bfloat16
        print(
            f"PASS {dtype} {backend}: B={batch}, H={heads}, KV_H={kv_heads}, "
            f"N={n_ctx}, D={head_dim}, causal={is_causal}, "
            f"max_abs={(actual.float() - ref).abs().max().item():.6f}", flush=True)


@pytest.mark.parametrize("shape", [(1, 4, 4, 512, 128), (2, 4, 2, 1024, 64)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, *_FP8_DTYPES])
@pytest.mark.parametrize("is_causal", [False, True])
def test_attention(shape, dtype, is_causal):
    check_attention(*shape, dtype, is_causal)


@torch.no_grad()
def _bench_forward(dtype, *, seq_lens=(4096, 32768), batch=1, heads=64, kv_heads=None, head_dim=128, warmup=1000,
                   rep=1000, save_path=".", device="cuda"):
    kv_heads = heads if kv_heads is None else kv_heads
    is_fp8 = dtype in _FP8_DTYPES
    providers = ("triton", ) if is_fp8 else ("triton", "torch-sdpa")
    name = "fp8" if is_fp8 else "bf16"
    if dtype == torch.float8_e5m2:
        name += "-e5m2"
    rows = []
    print(f"\nfused-attention-{name} ({' / '.join(providers)}, forward, TFLOPs):", flush=True)
    shape_header = "BATCH     H  KV_H   N_CTX  D_HEAD  causal"
    if is_fp8:
        print(shape_header + "  latency_ms      TFLOPS", flush=True)
    else:
        print(shape_header + "   Triton_ms    Torch_ms  Triton_TFLOPS  Torch_TFLOPS  speedup", flush=True)
    # Quantization and input allocation are outside the timed forward call.
    for causal in (False, True):
        for n_ctx in seq_lens:
            torch.manual_seed(20)
            q, k, v = _make_inputs(batch, heads, kv_heads, n_ctx, head_dim, dtype, device)
            runners = {
                provider: lambda backend=provider: attention(q, k, v, causal, 1.3, backend=backend)
                for provider in providers
            }
            # ABBA ordering reduces drift between the two BF16 implementations.
            order = providers if is_fp8 else (*providers, *reversed(providers))
            samples = {provider: [] for provider in providers}
            for provider in order:
                samples[provider].append(triton.testing.do_bench(runners[provider], warmup=warmup, rep=rep))
            times = {provider: sum(values) / len(values) for provider, values in samples.items()}
            full_flops = 4.0 * batch * heads * n_ctx * n_ctx * head_dim
            block_m, _, _, actual_stages = _triton_config(q.device, dtype)
            # Normalize every backend to Triton's full-tile count;
            tile_ratio = (n_ctx + block_m) / (2 * n_ctx) if causal else 1.0
            flops = full_flops * tile_ratio
            row = dict(BATCH=batch, H=heads, KV_H=kv_heads, N_CTX=n_ctx, D_HEAD=head_dim, IS_CAUSAL=causal, mode="fwd",
                       dtype=str(dtype))
            shape_values = (f"{batch:5d}  {heads:4d}  {kv_heads:4d}  {n_ctx:6d}"
                            f"  {head_dim:6d}  {str(causal):>6}")
            if is_fp8:
                ms = times["triton"]
                row.update(provider="triton", latency_ms=ms, tflops=flops / ms * 1e-9)
                print(f"{shape_values}  {ms:10.6f}  {row['tflops']:10.3f}", flush=True)
            else:
                row.update(triton_ms=times["triton"], torch_sdpa_ms=times["torch-sdpa"],
                           triton_tflops=flops / times["triton"] * 1e-9,
                           torch_sdpa_tflops=flops / times["torch-sdpa"] * 1e-9,
                           speedup=times["torch-sdpa"] / times["triton"])
                print(
                    f"{shape_values}  {row['triton_ms']:10.6f}"
                    f"  {row['torch_sdpa_ms']:10.6f}  {row['triton_tflops']:13.3f}"
                    f"  {row['torch_sdpa_tflops']:12.3f}  {row['speedup']:7.3f}x", flush=True)
            row["num_stages"] = actual_stages
            rows.append(row)
            del runners, q, k, v
    path = Path(save_path)
    path.mkdir(parents=True, exist_ok=True)
    csv_path = path / f"fused-attention-{name}.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {csv_path}", flush=True)
    return rows


def bench_fp8(*, dtype=torch.float8_e4m3fn, **kwargs):
    if dtype not in _FP8_DTYPES:
        raise ValueError("bench_fp8 requires an FP8 dtype")
    return _bench_forward(dtype, **kwargs)


def bench_bf16(**kwargs):
    return _bench_forward(torch.bfloat16, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--perf", action="store_true", help="benchmark forward attention")
    mode.add_argument("--acc", action="store_true", help="check against an FP32 reference")
    parser.add_argument("--dtype", choices=("fp8", "bf16", "all"), default="all")
    parser.add_argument("--fp8-format", choices=("e4m3", "e5m2"), default="e4m3")
    parser.add_argument("--seq-lens", type=int, nargs="+",
                        help="default: 4096 8192 16384 32768 for --perf, 1024 for --acc")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=64)
    parser.add_argument("--kv-heads", type=int)
    parser.add_argument("--head-dim", type=int, choices=(16, 32, 64, 128), default=128)
    parser.add_argument("--warmup", type=int, default=1000, help="benchmark warmup in ms")
    parser.add_argument("--rep", type=int, default=1000, help="benchmark measurement duration in ms")
    parser.add_argument("--save-path", default=".", help="directory for separate FP8/BF16 CSVs")
    args = parser.parse_args()
    seq_lens = args.seq_lens if args.seq_lens is not None else ([4096, 8192, 16384, 32768] if args.perf else [1024])
    kv_heads = args.heads if args.kv_heads is None else args.kv_heads
    if min(args.batch, args.heads, kv_heads, *seq_lens, args.warmup, args.rep) <= 0:
        parser.error("dimensions, warmup and rep must be positive")
    if args.heads % kv_heads:
        parser.error("--heads must be a multiple of --kv-heads")
    fp8_dtype = torch.float8_e4m3fn if args.fp8_format == "e4m3" else torch.float8_e5m2
    dtypes = {"fp8": [fp8_dtype], "bf16": [torch.bfloat16], "all": [fp8_dtype, torch.bfloat16]}[args.dtype]
    for dtype in dtypes:
        if args.acc:
            for causal in (False, True):
                for n_ctx in seq_lens:
                    check_attention(args.batch, args.heads, kv_heads, n_ctx, args.head_dim, dtype, causal)
        else:
            kwargs = dict(seq_lens=seq_lens, batch=args.batch, heads=args.heads, kv_heads=kv_heads,
                          head_dim=args.head_dim, warmup=args.warmup, rep=args.rep, save_path=args.save_path)
            if dtype in _FP8_DTYPES:
                bench_fp8(dtype=dtype, **kwargs)
            else:
                bench_bf16(**kwargs)


if __name__ == "__main__":
    main()
