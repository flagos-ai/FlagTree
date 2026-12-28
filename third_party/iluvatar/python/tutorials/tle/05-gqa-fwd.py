"""Correctness and performance of SDPA, SME GQA, and TLE-SME GQA.

Shape matches the dump scripts and run_bench.py:
(B, Hq, Sq, D, Hkv) = (1, 28, 512, 128, 4), causal bf16,
BLOCK_M = BLOCK_N = 128, num_warps = 8, num_stages = 1.

"""
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
import triton.testing
from triton.experimental.tle.language.gpu.iluvatar import copy as iluvatar_copy
from triton.experimental.tle.language.gpu.iluvatar import layout as iluvatar_layout

B, Hq, Sq, D, Hkv = 1, 28, 512, 128, 4
BM, BN = 128, 128
GROUP_HEAD = Hq // Hkv
HEAD_DIM = triton.next_power_of_2(D)
SHAPE = f"B{B}_Hq{Hq}_Sq{Sq}_D{D}_Hkv{Hkv}"
LOG2E = tl.constexpr(1.44269504)

_ATTN_HEURISTICS = {
    "EVEN_M": lambda args: args["Q_CTX"] % args["BLOCK_M"] == 0,
    "EVEN_N": lambda args: args["KV_CTX"] % args["BLOCK_N"] == 0,
    "EVEN_K": lambda args: args["HEAD_DIM_ACTUAL"] == args["HEAD_DIM"],
}

K_LAYOUT = tl.constexpr(iluvatar_layout.make_tcu_swizzled_layout([128, 128], dtype=tl.bfloat16, col_major=True))


@triton.heuristics(_ATTN_HEURISTICS)
@triton.jit
def _attn_fwd_gqa_sme(
    Q,
    K,
    V,
    sm_scale,
    M,
    Out,
    stride_q_batch,
    stride_q_head,
    stride_q_seqlen,
    stride_q_headsize,
    stride_k_batch,
    stride_k_head,
    stride_k_seqlen,
    stride_k_headsize,
    stride_v_batch,
    stride_v_head,
    stride_v_seqlen,
    stride_v_headsize,
    stride_o_batch,
    stride_o_head,
    stride_o_seqlen,
    stride_o_headsize,
    Z,
    q_head_num,
    kv_head_num,
    GROUP_HEAD: tl.constexpr,
    Q_CTX,
    KV_CTX,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_ACTUAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGE: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    off_hz = tl.program_id(0)
    start_m = tl.program_id(1)
    batch_id = off_hz // q_head_num
    head_id = off_hz % q_head_num
    kv_head_id = head_id // GROUP_HEAD

    stride_q_seqlen = tl.multiple_of(stride_q_seqlen, 32)
    stride_k_seqlen = tl.multiple_of(stride_k_seqlen, 32)
    stride_v_seqlen = tl.multiple_of(stride_v_seqlen, 32)

    q_offset = batch_id.to(tl.int64) * stride_q_batch + head_id.to(tl.int64) * stride_q_head
    o_offset = batch_id.to(tl.int64) * stride_o_batch + head_id.to(tl.int64) * stride_o_head
    kv_offset = batch_id.to(tl.int64) * stride_k_batch + kv_head_id.to(tl.int64) * stride_k_head

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_headsize = tl.arange(0, HEAD_DIM)
    hd_mask = offs_headsize < HEAD_DIM_ACTUAL

    Q_block_ptr = (Q + q_offset + offs_m[:, None] * stride_q_seqlen + offs_headsize[None, :] * stride_q_headsize)
    if EVEN_M and EVEN_K:
        query = tl.load(Q_block_ptr, stride=stride_q_seqlen)
    else:
        query = tl.load(Q_block_ptr, mask=(offs_m[:, None] < Q_CTX) & hd_mask[None, :], other=0.0)

    K_block_ptr = (K + kv_offset + offs_n[None, :] * stride_k_seqlen + offs_headsize[:, None] * stride_k_headsize)
    V_block_ptr = (V + kv_offset + offs_n[:, None] * stride_v_seqlen + offs_headsize[None, :] * stride_v_headsize)

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    qk_scale_log2e = sm_scale * LOG2E

    if STAGE == 3:
        causal_offset = KV_CTX - Q_CTX
        hi = tl.minimum((start_m + 1) * BLOCK_M + causal_offset, KV_CTX)
    else:
        hi = KV_CTX

    for start_n in range(0, hi, BLOCK_N):
        kv_load_mask = (start_n + offs_n) < KV_CTX
        if EVEN_N and EVEN_K:
            key = tl.load(K_block_ptr, stride=stride_k_seqlen)
            value = tl.load(V_block_ptr, stride=stride_v_seqlen)
        else:
            key = tl.load(K_block_ptr, mask=hd_mask[:, None] & kv_load_mask[None, :], other=0.0)
            value = tl.load(V_block_ptr, mask=kv_load_mask[:, None] & hd_mask[None, :], other=0.0)

        qk = tl.dot(query, key, allow_tf32=ALLOW_TF32)
        qk = tl.where(kv_load_mask[None, :], qk, -float("inf"))
        qk = qk * qk_scale_log2e

        if STAGE == 3:
            causal_mask = (offs_m[:, None] + causal_offset) >= (start_n + offs_n[None, :])
            qk += tl.where(causal_mask, 0, -1.0e6)

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        qk = qk - m_ij[:, None]
        p = tl.math.exp2(qk)
        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]

        p = p.to(value.dtype)
        acc = tl.dot(p, value, acc, allow_tf32=ALLOW_TF32)
        m_i = m_ij

        K_block_ptr += BLOCK_N * stride_k_seqlen
        V_block_ptr += BLOCK_N * stride_v_seqlen

    m_i += tl.math.log2(l_i)
    acc = acc / l_i[:, None]
    m_ptrs = M + off_hz * Q_CTX + offs_m
    tl.store(m_ptrs, m_i, mask=offs_m < Q_CTX)
    O_block_ptr = (Out + o_offset + offs_m[:, None] * stride_o_seqlen + offs_headsize[None, :] * stride_o_headsize)
    tl.store(O_block_ptr, acc.to(Out.type.element_ty), mask=(offs_m[:, None] < Q_CTX) & hd_mask[None, :])


@triton.heuristics(_ATTN_HEURISTICS)
@triton.jit
def _attn_fwd_gqa_tle_sme(
    Q,
    K,
    V,
    sm_scale,
    M,
    Out,
    stride_q_batch,
    stride_q_head,
    stride_q_seqlen,
    stride_q_headsize,
    stride_k_batch,
    stride_k_head,
    stride_k_seqlen,
    stride_k_headsize,
    stride_v_batch,
    stride_v_head,
    stride_v_seqlen,
    stride_v_headsize,
    stride_o_batch,
    stride_o_head,
    stride_o_seqlen,
    stride_o_headsize,
    Z,
    q_head_num,
    kv_head_num,
    GROUP_HEAD: tl.constexpr,
    Q_CTX,
    KV_CTX,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_ACTUAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGE: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    stride_q_seqlen = tl.multiple_of(stride_q_seqlen, 32)
    stride_k_seqlen = tl.multiple_of(stride_k_seqlen, 32)
    stride_v_seqlen = tl.multiple_of(stride_v_seqlen, 32)

    off_hz = tl.program_id(0)
    start_m = tl.program_id(1)
    batch_id = off_hz // q_head_num
    head_id = off_hz % q_head_num
    kv_head_id = head_id // GROUP_HEAD

    q_offset = batch_id.to(tl.int64) * stride_q_batch + head_id.to(tl.int64) * stride_q_head
    o_offset = batch_id.to(tl.int64) * stride_o_batch + head_id.to(tl.int64) * stride_o_head
    kv_offset = batch_id.to(tl.int64) * stride_k_batch + kv_head_id.to(tl.int64) * stride_k_head

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_headsize = tl.arange(0, HEAD_DIM)
    hd_mask = offs_headsize < HEAD_DIM_ACTUAL

    Q_block_ptr = (Q + q_offset + offs_m[:, None] * stride_q_seqlen + offs_headsize[None, :] * stride_q_headsize)
    if EVEN_M and EVEN_K:
        query = tl.load(Q_block_ptr, stride=stride_q_seqlen)
    else:
        query = tl.load(Q_block_ptr, mask=(offs_m[:, None] < Q_CTX) & hd_mask[None, :], other=0.0)

    K_block_ptr = (K + kv_offset + offs_n[None, :] * stride_k_seqlen + offs_headsize[:, None] * stride_k_headsize)
    V_block_ptr = (V + kv_offset + offs_n[:, None] * stride_v_seqlen + offs_headsize[None, :] * stride_v_headsize)

    k_buf = tle.gpu.alloc([HEAD_DIM, BLOCK_N], dtype=query.dtype, scope=tle.gpu.smem, layout=K_LAYOUT)
    v_buf = tle.gpu.alloc([BLOCK_N, HEAD_DIM], dtype=query.dtype, scope=tle.gpu.smem)

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    qk_scale_log2e = sm_scale * LOG2E

    if STAGE == 3:
        causal_offset = KV_CTX - Q_CTX
        hi = tl.minimum((start_m + 1) * BLOCK_M + causal_offset, KV_CTX)
    else:
        hi = KV_CTX

    for start_n in range(0, hi, BLOCK_N):
        kv_load_mask = (start_n + offs_n) < KV_CTX

        if EVEN_N and EVEN_K:
            iluvatar_copy.copy(K_block_ptr, k_buf, [HEAD_DIM, BLOCK_N], stride=stride_k_seqlen)
            iluvatar_copy.copy(V_block_ptr, v_buf, [BLOCK_N, HEAD_DIM], stride=stride_v_seqlen)
        else:
            k_mask = hd_mask[:, None] & kv_load_mask[None, :]
            v_mask = kv_load_mask[:, None] & hd_mask[None, :]
            iluvatar_copy.copy(
                K_block_ptr,
                k_buf,
                [HEAD_DIM, BLOCK_N],
                mask=k_mask,
                other=0.0,
            )
            iluvatar_copy.copy(
                V_block_ptr,
                v_buf,
                [BLOCK_N, HEAD_DIM],
                mask=v_mask,
                other=0.0,
            )

        key = tl.load(tle.gpu.local_ptr(k_buf))
        value = tl.load(tle.gpu.local_ptr(v_buf))

        qk = tl.dot(query, key, allow_tf32=ALLOW_TF32)
        qk = tl.where(kv_load_mask[None, :], qk, -float("inf"))
        qk = qk * qk_scale_log2e

        if STAGE == 3:
            causal_mask = (offs_m[:, None] + causal_offset) >= (start_n + offs_n[None, :])
            qk += tl.where(causal_mask, 0, -1.0e6)

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        qk = qk - m_ij[:, None]
        p = tl.math.exp2(qk)
        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]

        p = p.to(value.dtype)
        acc = tl.dot(p, value, acc, allow_tf32=ALLOW_TF32)
        m_i = m_ij

        K_block_ptr += BLOCK_N * stride_k_seqlen
        V_block_ptr += BLOCK_N * stride_v_seqlen

    m_i += tl.math.log2(l_i)
    acc = acc / l_i[:, None]
    m_ptrs = M + off_hz * Q_CTX + offs_m
    tl.store(m_ptrs, m_i, mask=offs_m < Q_CTX)
    O_block_ptr = (Out + o_offset + offs_m[:, None] * stride_o_seqlen + offs_headsize[None, :] * stride_o_headsize)
    tl.store(O_block_ptr, acc.to(Out.type.element_ty), mask=(offs_m[:, None] < Q_CTX) & hd_mask[None, :])


KERNELS = {
    "sme": _attn_fwd_gqa_sme,
    "tle_sme": _attn_fwd_gqa_tle_sme,
}


def _sdpa(q, k, v):
    return torch.nn.functional.scaled_dot_product_attention(
        q,
        k.repeat_interleave(GROUP_HEAD, dim=1),
        v.repeat_interleave(GROUP_HEAD, dim=1),
        is_causal=True,
    )


def _reference(q, k, v):
    return _sdpa(q.float(), k.float(), v.float()).bfloat16()


def _launch(kernel, q, k, v, m, o):
    sm_scale = 1.0 / (D**0.5)
    grid = (B * Hq, triton.cdiv(Sq, BM), 1)
    kernel[grid](
        q,
        k,
        v,
        sm_scale,
        m,
        o,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        o.stride(0),
        o.stride(1),
        o.stride(2),
        o.stride(3),
        B,
        Hq,
        Hkv,
        GROUP_HEAD,
        Sq,
        Sq,
        HEAD_DIM,
        HEAD_DIM_ACTUAL=D,
        BLOCK_M=BM,
        BLOCK_N=BN,
        STAGE=3,
        ALLOW_TF32=True,
        num_warps=8,
        num_stages=1,
    )


def check_correctness(atol=0.05):
    torch.manual_seed(0)
    q = torch.randn(B, Hq, Sq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, Hkv, Sq, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, Hkv, Sq, D, device="cuda", dtype=torch.bfloat16)
    ref = _reference(q, k, v)

    all_pass = True
    for name, kernel in KERNELS.items():
        o = torch.empty_like(q)
        m = torch.empty((B, Hq, Sq), device="cuda", dtype=torch.float32)
        _launch(kernel, q, k, v, m, o)
        torch.cuda.synchronize()
        diff = torch.max(torch.abs(o.float() - ref.float())).item()
        ok = diff < atol
        all_pass = all_pass and ok
        print(f"  [{name:9s}] max_diff={diff:.4f} {'PASS' if ok else 'FAIL'}")
    return all_pass


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["shape"],
        x_vals=[SHAPE],
        line_arg="provider",
        line_vals=["sdpa", "sme", "tle_sme"],
        line_names=["sdpa", "_attn_fwd_gqa_sme", "_attn_fwd_gqa_tle_sme"],
        styles=[("purple", "-"), ("orange", "-"), ("green", "-")],
        xlabel="shape (B, Hq, Sq, D, Hkv)",
        ylabel="ms",
        plot_name="gqa-fwd-qwen",
        args={},
    ))
def bench(shape, provider):
    del shape
    q = torch.randn(B, Hq, Sq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, Hkv, Sq, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, Hkv, Sq, D, device="cuda", dtype=torch.bfloat16)
    if provider == "sdpa":
        kk = k.repeat_interleave(GROUP_HEAD, dim=1)
        vv = v.repeat_interleave(GROUP_HEAD, dim=1)
        run = lambda: torch.nn.functional.scaled_dot_product_attention(q, kk, vv, is_causal=True)
    else:
        o = torch.empty_like(q)
        m = torch.empty((B, Hq, Sq), device="cuda", dtype=torch.float32)
        kernel = KERNELS[provider]
        run = lambda: _launch(kernel, q, k, v, m, o)
    return triton.testing.do_bench(run, quantiles=[0.5, 0.2, 0.8])


if __name__ == "__main__":
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Shape: B={B} Hq={Hq} Sq={Sq} D={D} Hkv={Hkv} GROUP_HEAD={GROUP_HEAD}")
    print("\nCorrectness check (vs float SDPA causal reference):")
    check_correctness()
    print("\nBenchmark:")
    bench.run(print_data=True, show_plots=False)
