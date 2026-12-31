"""Chunked KDA prefill for MetaX. The first kernel computes within-chunk terms.
The second double-buffers six tiles and carries the recurrent state across chunks.
Supported inputs are FP16/BF16, K=V in {64, 128}, and HV a multiple of H.

TLE and FlagGems use 16-token chunks and preserve the accumulated gates. The
historical mcoplib pipeline uses 64-token chunks and clips gate sums, so its
latency is reported separately and its accuracy uses a matching reference.

Use --accuracy for reference checks, --perf for TLE latency, or --ab for
interleaved end-to-end measurements against the optional baselines.
"""

import argparse
import contextlib
import importlib.util
import io
import linecache
import os
import re
import sys
import traceback

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton._common_ir import ENABLED

LOG2E = 1.4426950408889634
L2NORM_EPS = 1e-6
GC_CLAMP = -16.0  # Historical mcoplib baseline only.
LOWER_BOUND = -5.0

# =============================================================================
# Kernel 1: intra
# =============================================================================


@triton.layout_tune()
@triton.jit
def _kda_fwd_intra_tle_kernel(
    q_ptr,
    k_ptr,
    g_ptr,
    beta_ptr,
    A_log_ptr,
    dt_bias_ptr,
    Aqk_ptr,
    Akk_ptr,
    ws_ptr,
    g_last_ptr,
    lower_bound,
    g_scale,
    scale,
    l2norm_eps,
    T_orig,
    T_pad,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
):
    i_t = tl.program_id(0)
    i_bh = tl.program_id(1)
    i_b = i_bh // HV
    i_hv = i_bh % HV
    i_h = i_hv // (HV // H)

    NT = T_pad // BT

    o_i = tl.arange(0, BT)
    o_k = tl.arange(0, K)

    q_base = q_ptr + ((i_b * T_pad + i_t * BT) * H + i_h) * K
    k_base = k_ptr + ((i_b * T_pad + i_t * BT) * H + i_h) * K
    g_base = g_ptr + ((i_b * T_pad + i_t * BT) * HV + i_hv) * K

    q_ptrs = q_base + o_i[:, None] * (H * K) + o_k[None, :]
    k_ptrs = k_base + o_i[:, None] * (H * K) + o_k[None, :]
    g_ptrs = g_base + o_i[:, None] * (HV * K) + o_k[None, :]

    # Each CTA reads these tiles once. Synchronous loads avoid the inconsistent
    # intermediates observed with three outstanding async copies on MetaX.
    b_q = tl.load(q_ptrs)
    b_k = tl.load(k_ptrs)
    b_g = tl.load(g_ptrs).to(tl.float32)

    beta_base = beta_ptr + (i_b * T_pad + i_t * BT) * HV + i_hv
    b_beta = tl.load(beta_base + o_i * HV).to(tl.float32)
    b_beta = 1.0 / (1.0 + tl.exp(-b_beta))
    b_A = tl.exp(tl.load(A_log_ptr + i_hv).to(tl.float32))
    b_dt = tl.load(dt_bias_ptr + i_hv * K + o_k).to(tl.float32)

    b_qf = b_q.to(tl.float32)
    b_kf = b_k.to(tl.float32)

    b_q_rstd = 1.0 / tl.sqrt(tl.sum(b_qf * b_qf, 1) + l2norm_eps)
    b_k_rstd = 1.0 / tl.sqrt(tl.sum(b_kf * b_kf, 1) + l2norm_eps)

    b_g = b_g + b_dt[None, :]
    b_g = (lower_bound * g_scale) * tl.sigmoid(b_A * b_g)

    in_dt = q_ptr.dtype.element_ty

    lower_tri = tl.where(o_i[:, None] >= o_i[None, :], 1.0, 0.0)
    b_gc = tl.dot(lower_tri.to(in_dt), b_g.to(in_dt), input_precision="tf32")

    b_gq = tl.exp2(b_gc)
    b_gk = tl.exp2(-b_gc)

    b_qgp = b_qf * b_q_rstd[:, None]
    b_kgp = b_kf * b_k_rstd[:, None]
    b_qg = b_qgp * b_gq
    # Inverse decay can push weighted K outside the FP16 range. Use BF16 for both dots.
    b_qg_bf = b_qg.to(tl.bfloat16)
    b_kg_bf = (b_kgp * b_gk).to(tl.bfloat16)
    b_kk_bf = (b_kgp * b_gq).to(tl.bfloat16)

    b_Aqk_raw = tl.dot(b_qg_bf, tl.trans(b_kg_bf), input_precision="tf32")
    b_Akk_raw = tl.dot(b_kk_bf, tl.trans(b_kg_bf), input_precision="tf32")

    b_Aqk_raw = tl.where(b_Aqk_raw == b_Aqk_raw, b_Aqk_raw, 0.0)
    b_Akk_raw = tl.where(b_Akk_raw == b_Akk_raw, b_Akk_raw, 0.0)

    m_Aqk = o_i[:, None] >= o_i[None, :]
    m_Akk = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    b_Aqk = tl.where(m_Aqk, b_Aqk_raw * scale, 0.0)
    b_Akk = tl.where(m_Akk, b_Akk_raw * b_beta[:, None], 0.0)

    Aqk_offs = ((i_b * T_pad + i_t * BT) * HV + i_hv) * BT
    Aqk_ptrs = Aqk_ptr + Aqk_offs + o_i[:, None] * (HV * BT) + o_i[None, :]
    tl.store(Aqk_ptrs, b_Aqk.to(Aqk_ptr.dtype.element_ty))

    b_I_dt = tl.where(m_I, 1.0, 0.0).to(in_dt)
    b_L = b_Akk.to(in_dt)
    b_Ai = b_I_dt - b_L
    b_L2 = tl.dot(b_L, b_L).to(in_dt)
    b_Ai = b_Ai + tl.dot(b_Ai, b_L2).to(in_dt)
    b_L4 = tl.dot(b_L2, b_L2).to(in_dt)
    b_Ai = b_Ai + tl.dot(b_Ai, b_L4).to(in_dt)
    b_L8 = tl.dot(b_L4, b_L4).to(in_dt)
    b_Ai = b_Ai + tl.dot(b_Ai, b_L8).to(in_dt)

    b_Ai_f = b_Ai.to(tl.float32)
    b_Ai_f = tl.where(b_Ai_f == b_Ai_f, b_Ai_f, 0.0)
    b_Ai = b_Ai_f.to(in_dt)

    Akk_ptrs = Akk_ptr + Aqk_offs + o_i[:, None] * (HV * BT) + o_i[None, :]
    tl.store(Akk_ptrs, b_Ai.to(Akk_ptr.dtype.element_ty))

    last_local = tl.minimum(BT, T_orig - i_t * BT) - 1
    b_g_last = tl.sum(tl.where(o_i[:, None] == last_local, b_gc, 0.0), axis=0)
    g_last_offs = ((i_b * NT + i_t) * HV + i_hv) * K
    tl.store(g_last_ptr + g_last_offs + o_k, b_g_last)

    b_kb = (b_kgp * b_beta[:, None] * b_gq).to(in_dt)
    b_w_raw = tl.dot(b_Ai, b_kb, input_precision="tf32")
    b_w = tl.where(b_w_raw == b_w_raw, b_w_raw, 0.0).to(ws_ptr.dtype.element_ty)
    b_qg_val = b_qg.to(in_dt)
    b_kg_val = (b_kgp * tl.exp2(b_g_last[None, :] - b_gc)).to(in_dt)

    ws_offs = ((i_b * T_pad + i_t * BT) * HV + i_hv) * (3 * K)
    w_ptrs = ws_ptr + ws_offs + o_i[:, None] * (HV * 3 * K) + o_k[None, :]
    qg_ptrs = ws_ptr + ws_offs + o_i[:, None] * (HV * 3 * K) + K + o_k[None, :]
    kg_ptrs = ws_ptr + ws_offs + o_i[:, None] * (HV * 3 * K) + 2 * K + o_k[None, :]
    tl.store(w_ptrs, b_w)
    tl.store(qg_ptrs, b_qg_val)
    tl.store(kg_ptrs, b_kg_val)

    tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)


# =============================================================================
# Kernel 2: state_output
# =============================================================================


@triton.jit
def _async_copy_chunk(
    ws_ptr,
    Aqk_ptr,
    Akk_ptr,
    v_ptr,
    i_b,
    i_hv,
    i_t,
    T,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    ALIGNED_V: tl.constexpr,
    o_i,
    o_k,
    o_v,
    mask_v,
    w_slot,
    qg_slot,
    kg_slot,
    Aqk_slot,
    Akk_slot,
    v_slot,
):
    t_offset = i_t * BT
    ws_offs = ((i_b * T + t_offset) * HV + i_hv) * (3 * K)
    w_ptrs = ws_ptr + ws_offs + o_i[:, None] * (HV * 3 * K) + o_k[None, :]
    qg_ptrs = ws_ptr + ws_offs + o_i[:, None] * (HV * 3 * K) + K + o_k[None, :]
    kg_ptrs = ws_ptr + ws_offs + o_i[:, None] * (HV * 3 * K) + 2 * K + o_k[None, :]
    tle.gpu.copy(w_ptrs, w_slot, (BT, K), is_async=True)
    tle.gpu.copy(qg_ptrs, qg_slot, (BT, K), is_async=True)
    tle.gpu.copy(kg_ptrs, kg_slot, (BT, K), is_async=True)

    Aqk_offs = ((i_b * T + t_offset) * HV + i_hv) * BT
    Aqk_ptrs = Aqk_ptr + Aqk_offs + o_i[:, None] * (HV * BT) + o_i[None, :]
    Akk_ptrs = Akk_ptr + Aqk_offs + o_i[:, None] * (HV * BT) + o_i[None, :]
    tle.gpu.copy(Aqk_ptrs, Aqk_slot, (BT, BT), is_async=True)
    tle.gpu.copy(Akk_ptrs, Akk_slot, (BT, BT), is_async=True)

    # Load g_last directly in the consumer to avoid the unstable 3-D shared-memory
    # round trip. Stage raw V and compute sigmoid(beta) inside the kernel.
    v_offs = ((i_b * T + t_offset) * HV + i_hv) * V
    v_ptrs = v_ptr + v_offs + o_i[:, None] * (HV * V) + o_v[None, :]
    if ALIGNED_V:
        tle.gpu.copy(v_ptrs, v_slot, (BT, o_v.shape[0]), is_async=True)
    else:
        tle.gpu.copy(v_ptrs, v_slot, (BT, o_v.shape[0]), mask=mask_v[None, :], is_async=True)
    tle.gpu.async_commit_group()


@triton.layout_tune()
@triton.jit
def _kda_fwd_state_output_tle_kernel(
    ws_ptr,
    Aqk_ptr,
    Akk_ptr,
    g_last_ptr,
    v_ptr,
    beta_ptr,
    h0_ptr,
    ht_ptr,
    o_ptr,
    scale,
    T_pad,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    ALIGNED_V: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_bh = tl.program_id(1)
    i_b = i_bh // HV
    i_hv = i_bh % HV

    NT = T_pad // BT

    o_i = tl.arange(0, BT)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_v = o_v < V

    # Each of the six inputs uses two slots to overlap copying with computation.
    w_smem = tle.gpu.alloc((2, BT, K), ws_ptr.dtype.element_ty)
    qg_smem = tle.gpu.alloc((2, BT, K), ws_ptr.dtype.element_ty)
    kg_smem = tle.gpu.alloc((2, BT, K), ws_ptr.dtype.element_ty)
    Aqk_smem = tle.gpu.alloc((2, BT, BT), Aqk_ptr.dtype.element_ty)
    Akk_smem = tle.gpu.alloc((2, BT, BT), Akk_ptr.dtype.element_ty)
    v_smem = tle.gpu.alloc((2, BT, BV), v_ptr.dtype.element_ty)

    if USE_INITIAL_STATE:
        h0_base = h0_ptr + i_bh * K * V
        h_ptrs = h0_base + o_k[:, None] * V + o_v[None, :]
        if ALIGNED_V:
            h = tl.load(h_ptrs).to(tl.float32)
        else:
            h = tl.load(h_ptrs, mask=mask_v[None, :], other=0.0).to(tl.float32)
    else:
        h = tl.zeros((K, BV), tl.float32)

    _async_copy_chunk(
        ws_ptr,
        Aqk_ptr,
        Akk_ptr,
        v_ptr,
        i_b,
        i_hv,
        0,
        T_pad,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        ALIGNED_V=ALIGNED_V,
        o_i=o_i,
        o_k=o_k,
        o_v=o_v,
        mask_v=mask_v,
        w_slot=w_smem.slot(0),
        qg_slot=qg_smem.slot(0),
        kg_slot=kg_smem.slot(0),
        Aqk_slot=Aqk_smem.slot(0),
        Akk_slot=Akk_smem.slot(0),
        v_slot=v_smem.slot(0),
    )
    for i_t in range(NT):
        cur = i_t % 2
        nxt = (i_t + 1) % 2
        # Finish the current chunk and synchronize before reusing the other slot.
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier_shared()

        if i_t + 1 < NT:
            _async_copy_chunk(
                ws_ptr,
                Aqk_ptr,
                Akk_ptr,
                v_ptr,
                i_b,
                i_hv,
                i_t + 1,
                T_pad,
                HV=HV,
                K=K,
                V=V,
                BT=BT,
                ALIGNED_V=ALIGNED_V,
                o_i=o_i,
                o_k=o_k,
                o_v=o_v,
                mask_v=mask_v,
                w_slot=w_smem.slot(nxt),
                qg_slot=qg_smem.slot(nxt),
                kg_slot=kg_smem.slot(nxt),
                Aqk_slot=Aqk_smem.slot(nxt),
                Akk_slot=Akk_smem.slot(nxt),
                v_slot=v_smem.slot(nxt),
            )

        b_w = w_smem.slot(cur).load()
        b_qg = qg_smem.slot(cur).load()
        b_kg = kg_smem.slot(cur).load()
        b_Aqk = Aqk_smem.slot(cur).load()
        b_Akk = Akk_smem.slot(cur).load()
        b_gk = tl.load(g_last_ptr + (i_b * NT + i_t) * HV * K + i_hv * K + o_k)
        b_v = v_smem.slot(cur).load()
        b_beta = tl.load(beta_ptr + (i_b * T_pad + i_t * BT) * HV + i_hv + o_i * HV)
        b_vb = (b_v.to(tl.float32) * tl.sigmoid(b_beta.to(tl.float32))[:, None]).to(v_ptr.dtype.element_ty)

        # Apply the triangular inverse only to vb. Applying it to w@h as well gives
        # the same result for zero initial state but diverges on later chunks.
        in_dt = ws_ptr.dtype.element_ty
        h_hi = h.to(in_dt)

        b_kh = tl.dot(b_w, h_hi).to(tl.float32)
        b_u = tl.dot(b_Akk, b_vb).to(tl.float32)
        b_v_new_f = b_u - b_kh
        b_v_new = b_v_new_f.to(in_dt)

        b_qh = tl.dot(b_qg, h_hi).to(tl.float32)
        b_o = scale * b_qh + tl.dot(b_Aqk, b_v_new.to(in_dt)).to(tl.float32)

        o_offs = ((i_b * T_pad + i_t * BT) * HV + i_hv) * V
        o_ptrs = o_ptr + o_offs + o_i[:, None] * (HV * V) + o_v[None, :]
        if ALIGNED_V:
            tl.store(o_ptrs, b_o.to(o_ptr.dtype.element_ty))
        else:
            tl.store(o_ptrs, b_o.to(o_ptr.dtype.element_ty), mask=mask_v[None, :])

        b_h_decay = h * tl.exp2(b_gk)[:, None]
        b_h_upd = tl.dot(tl.trans(b_kg), b_v_new.to(in_dt)).to(tl.float32)
        h = b_h_decay + b_h_upd

        tle.gpu.metax.iglp(config_2=1, config_5=1, config_6=2)

    if STORE_FINAL_STATE:
        ht_base = ht_ptr + i_bh * K * V
        ht_ptrs = ht_base + o_k[:, None] * V + o_v[None, :]
        if ALIGNED_V:
            tl.store(ht_ptrs, h.to(ht_ptr.dtype.element_ty))
        else:
            tl.store(ht_ptrs, h.to(ht_ptr.dtype.element_ty), mask=mask_v[None, :])


# =============================================================================
# Host wrapper
# =============================================================================


def _pad_to(x, target_T):
    """Zero-pad the time dimension to target_T in a new tensor."""
    if x.shape[1] == target_T:
        return x
    out = torch.zeros(x.shape[0], target_T, *x.shape[2:], device=x.device, dtype=x.dtype)
    out[:, :x.shape[1]] = x
    return out


def chunk_kda_prefill_tle(
    q,
    k,
    v,
    g,
    beta,
    scale=None,
    lower_bound=-5.0,
    A_log=None,
    dt_bias=None,
    initial_state=None,
    output_final_state=False,
    chunk_size=16,
    BV=64,
    num_warps=4,
):
    assert ENABLED, "Requires a MetaX FLAGTREE_COMMON_IR build"
    B, T_orig, H, K = q.shape
    HV = v.shape[2]
    V = v.shape[-1]
    BT = chunk_size
    assert K == V and K in (64, 128), "K and V must both be 64 or both be 128"
    assert q.dtype in (torch.bfloat16, torch.float16), "Expected bf16 or fp16 input"
    assert H > 0 and HV > 0 and HV % H == 0, "H must be positive and HV must be a positive multiple of H"
    assert A_log is not None and dt_bias is not None
    assert beta.ndim == 3 and beta.shape == (B, T_orig, HV)

    if scale is None:
        scale = K**-0.5

    NT = triton.cdiv(T_orig, BT)
    T_pad = NT * BT
    q_p, k_p, g_p = _pad_to(q, T_pad), _pad_to(k, T_pad), _pad_to(g, T_pad)
    v_p, beta_p = _pad_to(v, T_pad), _pad_to(beta, T_pad)

    Aqk = torch.empty(B, T_pad, HV, BT, device=q.device, dtype=q.dtype)
    Akk = torch.empty(B, T_pad, HV, BT, device=q.device, dtype=q.dtype)
    ws = torch.empty(B, T_pad, HV, 3 * K, device=q.device, dtype=q.dtype)
    g_last = torch.empty(B * NT, HV, K, device=q.device, dtype=torch.float32)

    grid1 = (NT, B * HV)
    _kda_fwd_intra_tle_kernel[grid1](
        q_p,
        k_p,
        g_p,
        beta_p,
        A_log,
        dt_bias,
        Aqk,
        Akk,
        ws,
        g_last,
        float(lower_bound),
        float(LOG2E),
        float(scale),
        float(L2NORM_EPS),
        T_orig,
        T_pad,
        H=H,
        HV=HV,
        K=K,
        BT=BT,
        num_warps=num_warps,
        num_stages=2,
        pipeline="cpasync",
    )

    o_pad = torch.empty(B, T_pad, HV, V, device=q.device, dtype=v.dtype)
    NV = triton.cdiv(V, BV)
    if output_final_state:
        h_final = torch.empty(B, HV, K, V, device=q.device, dtype=torch.float32)
    else:
        h_final = o_pad
    h0_arg = initial_state if initial_state is not None else o_pad

    grid2 = (NV, B * HV)
    _kda_fwd_state_output_tle_kernel[grid2](
        ws,
        Aqk,
        Akk,
        g_last,
        v_p,
        beta_p,
        h0_arg,
        h_final,
        o_pad,
        float(scale),
        T_pad,
        HV=HV,
        K=K,
        V=V,
        BT=BT,
        BV=BV,
        ALIGNED_V=(V % BV == 0),
        USE_INITIAL_STATE=(initial_state is not None),
        STORE_FINAL_STATE=output_final_state,
        num_warps=num_warps,
        num_stages=2,
        pipeline="cpasync",
    )

    o = o_pad[:, :T_orig]
    if output_final_state:
        return o, h_final
    return o


# Token-by-token FP32 reference


def reference_chunk_kda(q, k, v, g, beta, A_log, dt_bias, lower_bound, scale=None, initial_state=None):
    B, T, H, K = q.shape
    HV = v.shape[2]
    V = v.shape[-1]
    if scale is None:
        scale = K**-0.5
    device = q.device

    qf = q.float() / (q.float().norm(dim=-1, keepdim=True) + L2NORM_EPS)
    kf = k.float() / (k.float().norm(dim=-1, keepdim=True) + L2NORM_EPS)

    A = torch.exp(A_log.float())
    x = g.float() + dt_bias.float().unsqueeze(0).unsqueeze(0)
    b_g = (lower_bound * LOG2E) * torch.sigmoid(A.unsqueeze(0).unsqueeze(0).unsqueeze(-1) * x)
    b_beta = torch.sigmoid(beta.float())

    BT = 16
    NT = triton.cdiv(T, BT)
    T_pad = NT * BT
    if T_pad != T:

        def pad(x):
            if x.ndim == 4:
                y = torch.zeros(x.shape[0], T_pad, *x.shape[2:], device=device, dtype=x.dtype)
            else:
                y = torch.zeros(x.shape[0], T_pad, x.shape[2], device=device, dtype=x.dtype)
            y[:, :T] = x
            return y

        qf, kf = pad(qf), pad(kf)
        v_padded = pad(v.float())
        b_g = pad(b_g)
        b_beta = pad(b_beta)
    else:
        v_padded = v.float()

    o = torch.zeros(B, T_pad, HV, V, device=device, dtype=torch.float32)
    if initial_state is not None:
        h = initial_state.clone().float()
    else:
        h = torch.zeros(B, HV, K, V, device=device, dtype=torch.float32)

    for i_t in range(NT):
        t0, t1 = i_t * BT, (i_t + 1) * BT
        gc = torch.cumsum(b_g[:, t0:t1], dim=1)
        gq = torch.exp2(gc)
        gk = torch.exp2(-gc)

        for hv in range(HV):
            h_i = hv // (HV // H)
            q_i = qf[:, t0:t1, h_i]
            k_i = kf[:, t0:t1, h_i]
            v_i = v_padded[:, t0:t1, hv]
            beta_i = b_beta[:, t0:t1, hv]
            gc_i = gc[:, :, hv]
            gq_i = gq[:, :, hv]
            gk_i = gk[:, :, hv]

            qg_i = q_i * gq_i
            kg_i = k_i * gk_i
            kk_i = k_i * gq_i
            Aqk_i = torch.matmul(qg_i, kg_i.transpose(-1, -2)) * scale
            Aqk_i = torch.tril(Aqk_i, diagonal=0)
            Akk_i = torch.matmul(kk_i, kg_i.transpose(-1, -2)) * beta_i[:, :, None]
            Akk_i = torch.tril(Akk_i, diagonal=-1)

            I = torch.eye(BT, device=device, dtype=torch.float32).expand(B, -1, -1)
            Akk_inv_i = torch.linalg.inv(I + Akk_i)

            w_i = torch.matmul(Akk_inv_i, k_i * beta_i[:, :, None] * gq_i)
            u_i = torch.matmul(Akk_inv_i, v_i * beta_i[:, :, None])

            gc_last = gc_i[:, -1]
            kg_last_i = k_i * torch.exp2(gc_last[:, None, :] - gc_i)

            h_hv = h[:, hv]
            v_new = u_i - torch.matmul(w_i, h_hv)
            o[:, t0:t1, hv] = scale * torch.matmul(qg_i, h_hv) + torch.matmul(Aqk_i, v_new)
            h[:, hv] = h_hv * torch.exp2(gc_last)[:, :, None] + torch.matmul(kg_last_i.transpose(-1, -2), v_new)

    o = o[:, :T]
    return o, h


# Vectorized FP32 reference for larger shapes


def reference_chunk_kda_fast(x, scale, BT=16, clamp=None):
    """Match the chunk size and gate clipping of the implementation under test.
    Only the historical mcoplib baseline passes GC_CLAMP.
    """
    q, k, v = x["q"], x["k"], x["v"]
    g, beta = x["g"], x["beta"]
    A_log, dt_bias = x["A_log"], x["dt_bias"]
    B, T, H, K = q.shape
    V = v.shape[-1]
    assert T % BT == 0, f"The reference requires T to be divisible by {BT}, got T={T}"

    qf = F.normalize(q.float(), dim=-1).permute(0, 2, 1, 3)  # [B,H,T,K]
    kf = F.normalize(k.float(), dim=-1).permute(0, 2, 1, 3)
    vf = v.float().permute(0, 2, 1, 3)  # [B,H,T,V]
    A = torch.exp(A_log.float())
    xx = g.float().permute(0, 2, 1, 3) + dt_bias.float()[None, :, None, :]  # [B,H,T,K]
    bg = (LOWER_BOUND * LOG2E) * torch.sigmoid(A[None, :, None, None] * xx)
    bb = torch.sigmoid(beta.float()).permute(0, 2, 1)  # [B,H,T]

    o = torch.zeros(B, H, T, V, device=q.device)
    h = torch.zeros(B, H, K, V, device=q.device)
    for i in range(T // BT):
        s = slice(i * BT, (i + 1) * BT)
        gc = bg[:, :, s].cumsum(-2)
        if clamp is not None:
            gc = gc.clamp_min(clamp)  # [B,H,BT,K]
        gq, gk2 = torch.exp2(gc), torch.exp2(-gc)
        qg = qf[:, :, s] * gq
        kg_ = kf[:, :, s] * gk2
        kk = kf[:, :, s] * gq

        Aqk = torch.tril((qg @ kg_.transpose(-1, -2)) * scale)
        M = torch.tril((kk @ kg_.transpose(-1, -2)) * bb[:, :, s, None], -1)
        eye = torch.eye(BT, device=q.device)
        Ai = torch.linalg.inv(eye + M)

        w = Ai @ (kf[:, :, s] * bb[:, :, s, None] * gq)
        u = Ai @ (vf[:, :, s] * bb[:, :, s, None])

        gl = gc[:, :, -1:]  # [B,H,1,K]
        kgl = kf[:, :, s] * torch.exp2(gl - gc)

        v_new = u - w @ h
        o[:, :, s] = scale * (qg @ h) + Aqk @ v_new
        h = h * torch.exp2(gl).squeeze(2).unsqueeze(-1) + kgl.transpose(-1, -2) @ v_new

    return o.permute(0, 2, 1, 3).contiguous(), h


# =============================================================================
# Baselines: flaggems and mcoplib, loaded from their source trees at runtime
# =============================================================================


def _load_mcoplib():
    """Load the mcoplib intra, inter_solve_fused and fwd_h stages."""
    try:
        for p in (os.environ.get("MCOPLIB_ROOT", "/home/flagos-ly/mcoplib"), ):
            if os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)
        with contextlib.redirect_stdout(io.StringIO()):
            from mcoplib.triton_sglang_chunk_intra_token_parallel import (chunk_kda_fwd_intra_token_parallel as
                                                                          mc_intra)
            from mcoplib.triton_chunk_kda_fwd_kernel_inter_solve_fused import (chunk_kda_fwd_kernel_inter_solve_fused as
                                                                               mc_inter)
            from mcoplib.triton_sglang_chunk_delta_h import (chunk_gated_delta_rule_fwd_h as mc_fwd_h)
        return dict(intra=mc_intra, inter=mc_inter, fwd_h=mc_fwd_h)
    except Exception:
        traceback.print_exc()
        return None


def _load_fg_o():
    """Load the output kernel from FlagGems chunk_gla.py to complete the mcoplib pipeline."""
    for p in (FG_VLLM_SRC, os.environ.get("FLAGGEMS_SRC", "/home/flagos-ly/FlagGems/src")):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    # Use plain Triton because the MetaX build lacks the TLE load used by this baseline.
    os.environ.setdefault("FLA_GLA_TLE", "0")
    try:
        from flaggems_vllm.ops.FLA.chunk_gla import chunk_gla_fwd_o_gk
        return chunk_gla_fwd_o_gk
    except Exception:
        traceback.print_exc()
        return None


# Adapt the FlagGems triangular inverse to the MACA MMA accumulator type in memory.

FG_VLLM_SRC = os.environ.get("FLAGGEMS_VLLM_SRC", "/home/flagos-ly/FlagGems-vllm/src")
FG_KDA_REL = "flaggems_vllm/ops/FLA/chunk_kda.py"

_FP16_DOT_RE = re.compile(
    r"^(?P<i>[ \t]*)b_L2 = tl\.dot\(b_L, b_L, out_dtype=tl\.float16\)\n"
    r"(?P=i)b_Ai = b_Ai \+ tl\.dot\(b_Ai, b_L2, out_dtype=tl\.float16\)\n"
    r"(?P=i)b_L4 = tl\.dot\(b_L2, b_L2, out_dtype=tl\.float16\)\n"
    r"(?P=i)b_Ai = b_Ai \+ tl\.dot\(b_Ai, b_L4, out_dtype=tl\.float16\)\n"
    r"(?P=i)b_L8 = tl\.dot\(b_L4, b_L4, out_dtype=tl\.float16\)\n"
    r"(?P=i)b_Ai = b_Ai \+ tl\.dot\(b_Ai, b_L8, out_dtype=tl\.float16\)",
    re.MULTILINE,
)

_FP16_DOT_NEW = """{i}b_L2 = tl.dot(b_L, b_L, out_dtype=tl.float32).to(tl.float16)
{i}b_Ai = (b_Ai + tl.dot(b_Ai, b_L2, out_dtype=tl.float32)).to(tl.float16)
{i}b_L4 = tl.dot(b_L2, b_L2, out_dtype=tl.float32).to(tl.float16)
{i}b_Ai = (b_Ai + tl.dot(b_Ai, b_L4, out_dtype=tl.float32)).to(tl.float16)
{i}b_L8 = tl.dot(b_L4, b_L4, out_dtype=tl.float32).to(tl.float16)
{i}b_Ai = (b_Ai + tl.dot(b_Ai, b_L8, out_dtype=tl.float32)).to(tl.float16)"""


def _patch_fg_source(src):
    """Replace FP16 accumulation with FP32 accumulation followed by FP16 rounding.
    Preserve each site's indentation and return the patched source and match count.
    """
    patched, n = _FP16_DOT_RE.subn(lambda m: _FP16_DOT_NEW.format(i=m.group("i")), src)
    return patched, n


def _load_fg_full():
    """Load the optional FlagGems pipeline with the MACA accumulation patch.
    Select its plain Triton backend before importing the module.
    """
    os.environ.setdefault("FLAGGEMS_CHUNK_KDA_BACKEND", "triton")
    if not os.path.isdir(FG_VLLM_SRC):
        print(f"[load] fg-full : FlagGems-vllm source tree missing at {FG_VLLM_SRC} -> column n/a")
        return None
    if FG_VLLM_SRC not in sys.path:
        sys.path.insert(0, FG_VLLM_SRC)

    path = os.path.join(FG_VLLM_SRC, FG_KDA_REL)
    if not os.path.isfile(path):
        print(f"[load] fg-full : missing {path} -> column n/a")
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            src = fh.read()
        patched, n_sites = _patch_fg_source(src)
        if n_sites == 0:
            print(f"[load] fg-full : no FP16 accumulation pattern found in {FG_KDA_REL}. "
                  "The upstream source may have changed. Skipping compilation -> column n/a")
            return None
        residual = len(re.findall(r"out_dtype=tl\.float16", patched))
        if residual:
            print(f"[load] fg-full : {residual} occurrences of out_dtype=tl.float16 remain after patching. "
                  "The kernel cannot compile with FP16 accumulation -> column n/a")
            return None

        spec = importlib.util.spec_from_loader("_fg_chunk_kda_patched", loader=None)
        mod = importlib.util.module_from_spec(spec)
        mod.__file__ = path
        # Register the patched source under co_filename so Triton JIT reads the same code.
        patched_lines = [ln + "\n" for ln in patched.splitlines(keepends=False)]
        linecache.cache[path] = (len(patched), None, patched_lines, path)
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(patched, path, "exec"), mod.__dict__)
        print(f"[load] fg-full : changed {n_sites} FP16 accumulation sites to FP32")
        return mod.chunk_kda
    except Exception:
        traceback.print_exc()
        return None


# End-to-end benchmark pipelines


def tle_pipeline(x, scale):
    """Run the TLE wrapper and both kernels."""
    return chunk_kda_prefill_tle(
        x["q"],
        x["k"],
        x["v"],
        x["g"],
        x["beta"],
        scale=scale,
        lower_bound=LOWER_BOUND,
        A_log=x["A_log"],
        dt_bias=x["dt_bias"],
        output_final_state=False,
    )


def mcoplib_pipeline(mc, fg_o, x, scale):
    """Run mcoplib with PyTorch preprocessing and the FlagGems output kernel."""
    q, k, v, g, beta = x["q"], x["k"], x["v"], x["g"], x["beta"]
    B, T, H, K = q.shape
    V = v.shape[-1]
    BT, BC = 64, 16
    assert T % BT == 0, f"The mcoplib path requires T to be divisible by {BT}, got T={T}"

    # Preserve the historical baseline's gate clipping.
    qn = F.normalize(q.float(), dim=-1).to(q.dtype).contiguous()
    kn = F.normalize(k.float(), dim=-1).to(k.dtype).contiguous()
    A = torch.exp(x["A_log"].float())
    xx = g.float() + x["dt_bias"].float()
    bg = (LOWER_BOUND * LOG2E) * torch.sigmoid(A[None, None, :, None] * xx)
    NT = T // BT
    gc = bg.view(B, NT, BT, H, K).cumsum(2).clamp_min(GC_CLAMP)
    gc = gc.view(B, T, H, K).contiguous()  # FP32, log2 scale
    beta_s = torch.sigmoid(beta.float()).contiguous()

    Aqk = torch.zeros(B, T, H, BT, device=q.device, dtype=q.dtype)
    Akkd = torch.empty(B, T, H, BC, device=q.device, dtype=torch.float32)
    mc["intra"](qn, kn, gc, beta_s, Aqk, Akkd, scale, None, chunk_size=BT, sub_chunk_size=BC)

    # Compute the off-diagonal blocks and inverse, then recompute w, u and kg.
    w = torch.empty_like(kn)
    u = torch.empty_like(v)
    kg = torch.empty_like(kn)
    Akk = torch.empty(B, T, H, BT, device=q.device, dtype=q.dtype)
    mc["inter"][(NT, B * H)](
        q=qn,
        k=kn,
        g=gc,
        beta=beta_s,
        Aqk=Aqk,
        Akkd=Akkd,
        Akk=Akk,
        scale=scale,
        v_in=v,
        w_out=w,
        u_out=u,
        kg_out=kg,
        cu_seqlens=None,
        chunk_indices=None,
        T=T,
        H=H,
        K=K,
        BT=BT,
        BC=BC,
        V=V,
        USE_SAFE_GATE=False,
        FUSE_DIAGONAL=True,
        FUSE_RECOMPUTE=True,
    )

    # Update h0 in place across chunks.
    h0 = torch.zeros(B, H, K, V, device=q.device, dtype=torch.float32)
    idx = torch.arange(B, device=q.device, dtype=torch.int32)
    h, v_new = mc["fwd_h"](
        k=kg,
        w=w,
        u=u,
        gk=gc,
        initial_state=h0,
        initial_state_indices=idx,
        cu_seqlens=None,
        chunk_indices=None,
        use_exp2=True,
    )

    # The FlagGems output kernel expects the state_v_first layout [B, NT, H, V, K].
    o = fg_o(q=qn, v=v_new, g=gc, A=Aqk, h=h, scale=scale, chunk_size=BT, cu_seqlens=None, state_v_first=True)
    return o


def fg_pipeline(fg_full, x, scale):
    """Run the FlagGems pipeline with BT=16 and fused gate activation and accumulation."""
    with torch.no_grad():
        return fg_full(
            x["q"],
            x["k"],
            x["v"],
            x["g"],
            x["beta"],
            scale=scale,
            lower_bound=LOWER_BOUND,
            A_log=x["A_log"],
            dt_bias=x["dt_bias"],
            chunk_size=16,
            safe_gate=True,
            output_final_state=False,
        )[0]


# Reference checks and shape coverage


def _make_inputs(B, T, H, K, V, seed=0, dtype=torch.bfloat16):
    """Generate accuracy-test inputs with Q/K/V scaled by 0.1."""
    torch.manual_seed(seed)
    q = (torch.randn(B, T, H, K, device="cuda", dtype=dtype) * 0.1)
    k = (torch.randn(B, T, H, K, device="cuda", dtype=dtype) * 0.1)
    v = (torch.randn(B, T, H, V, device="cuda", dtype=dtype) * 0.1)
    g = (torch.randn(B, T, H, K, device="cuda", dtype=dtype) * 0.5)
    beta = (torch.randn(B, T, H, device="cuda", dtype=dtype) * 0.5)
    A_log = (torch.randn(H, device="cuda", dtype=torch.float32) * 0.1)
    dt_bias = (torch.randn(H, K, device="cuda", dtype=torch.float32) * 0.1)
    return q, k, v, g, beta, A_log, dt_bias


def _make_ab_inputs(B, T, H, K=128, V=128, seed=0):
    """Generate shared benchmark inputs with Q/K/V scaled by 0.5."""
    torch.manual_seed(seed)
    dev = "cuda"
    q = torch.randn(B, T, H, K, device=dev, dtype=torch.bfloat16) * 0.5
    k = torch.randn(B, T, H, K, device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn(B, T, H, V, device=dev, dtype=torch.bfloat16) * 0.5
    g = torch.randn(B, T, H, K, device=dev, dtype=torch.bfloat16) * 0.5
    beta = torch.randn(B, T, H, device=dev, dtype=torch.bfloat16) * 0.5
    A_log = torch.randn(H, device=dev, dtype=torch.float32) * 0.1
    dt_bias = torch.randn(H, K, device=dev, dtype=torch.float32) * 0.1
    return dict(q=q, k=k, v=v, g=g, beta=beta, A_log=A_log, dt_bias=dt_bias)


def _clone_inputs(x):
    return {k: v.clone() for k, v in x.items()}


def test_reference_equivalence():
    """Cross-check the vectorized FP32 reference against the scalar token recurrence."""
    print("== Cross-checking FP32 references (vectorized vs. token loop) ==")
    ok = True
    for (B, T, H) in [(1, 16, 2), (1, 48, 2), (2, 64, 2)]:
        q, k, v, g, beta, A_log, dt_bias = _make_inputs(B, T, H, 128, 128, seed=11)
        o_slow, h_slow = reference_chunk_kda(q, k, v, g, beta, A_log, dt_bias, LOWER_BOUND)
        x = dict(q=q, k=k, v=v, g=g, beta=beta, A_log=A_log, dt_bias=dt_bias)
        o_fast, h_fast = reference_chunk_kda_fast(x, 128**-0.5, BT=16)
        d_o = (o_slow.float() - o_fast).abs().max().item()
        d_h = (h_slow - h_fast).abs().max().item()
        mag = o_slow.abs().max().item()
        h_mag = h_slow.abs().max().item()
        rel_o, rel_h = d_o / mag, d_h / h_mag
        # Allow for different FP32 reduction orders.
        good = rel_o < 1e-2 and rel_h < 1e-2
        ok &= good
        print(f"  B{B}T{T}H{H}: |o|max={mag:.4g} rel_o={rel_o:.1e} "
              f"|h|max={h_mag:.4g} rel_h={rel_h:.1e} {'ok' if good else 'FAIL'}")
    print(f"test_reference_equivalence: {'passed' if ok else 'FAILED'}")
    assert ok, "KDA reference implementations disagree"
    return ok


def test_gate_decay():
    """Check strong gates against a scalar recurrence across two chunks."""
    q = torch.zeros(1, 32, 1, 128, device="cuda", dtype=torch.bfloat16)
    q[..., 0] = 1
    v = torch.ones_like(q)
    g = torch.full_like(q, 30)
    beta = torch.zeros(1, 32, 1, device="cuda", dtype=q.dtype)
    A_log = torch.zeros(1, device="cuda")
    dt_bias = torch.zeros(1, 128, device="cuda")
    out, final = chunk_kda_prefill_tle(
        q,
        q,
        v,
        g,
        beta,
        A_log=A_log,
        dt_bias=dt_bias,
        output_final_state=True,
    )
    decay = torch.exp(torch.tensor(-5.0)).item()
    state = 0.0
    expected = []
    for _ in range(32):
        state = 0.5 * decay * state + 0.5
        expected.append(state * 128**-0.5)
    expected = torch.tensor(expected, device=q.device).view(1, 32, 1, 1)
    expected_final = torch.zeros_like(final)
    expected_final[..., 0, :] = state
    torch.testing.assert_close(out.float(), expected.expand_as(out), atol=2e-4, rtol=0.02)
    torch.testing.assert_close(final, expected_final, atol=2e-4, rtol=0.02)
    print("test_gate_decay: passed")


def test_correctness():
    """Compare against FP32 with nonzero initial state and partial final chunks."""
    print()
    print("| shape | max_abs_o | max_abs_h | h_max(ref) | allclose |")
    print("| --- | --- | --- | --- | --- |")
    ok = True
    for (B, T, H, K, V) in [(1, 16, 2, 128, 128),  # One chunk
                            (1, 32, 2, 128, 128),  # Two chunks exercise the recurrence.
                            (1, 48, 2, 128, 128),  # NT=3
                            (2, 64, 2, 128, 128),  # Multiple batches and chunks
                            (2, 63, 2, 128, 128),  # Partial final chunk
                            (1, 17, 1, 128, 128),  # One head and a one-token tail
                            ]:
        # A nonzero initial state exercises decay on the very first chunk.
        use_h0 = T in (16, 32)
        if use_h0:
            torch.manual_seed(1234)
            h0 = (torch.randn(B, H, K, V, device="cuda", dtype=torch.float32) * 0.05)
        else:
            h0 = None
        q, k, v, g, beta, A_log, dt_bias = _make_inputs(B, T, H, K, V)
        o_tle, h_tle = chunk_kda_prefill_tle(
            q,
            k,
            v,
            g,
            beta,
            lower_bound=LOWER_BOUND,
            A_log=A_log,
            dt_bias=dt_bias,
            output_final_state=True,
            initial_state=h0,
        )
        o_ref, h_ref = reference_chunk_kda(q, k, v, g, beta, A_log, dt_bias, LOWER_BOUND, initial_state=h0)
        diff_o = (o_tle.float() - o_ref).abs().max().item()
        diff_h = (h_tle - h_ref).abs().max().item()
        h_mag = h_ref.abs().max().item()
        good = (torch.allclose(o_tle.float(), o_ref, atol=1e-1, rtol=1e-1)
                and torch.allclose(h_tle, h_ref, atol=1e-1, rtol=1e-1))
        ok &= good
        print(f"| B{B}T{T}H{H}K{K}V{V} | {diff_o:.4g} | {diff_h:.4g} "
              f"| {h_mag:.4g} | {good} |")
    print(f"test_correctness: {'all passed' if ok else 'FAILED'}")
    assert ok, "KDA output or final state differs from the reference"
    return ok


def test_ab_accuracy(mc, fg_o, fg_full):
    """Check each pipeline against FP32 with its own chunk size and clipping mode."""
    print()
    print("== Accuracy against FP32 references with matching chunk sizes and clipping ==")
    print("| shape | ref_max(BT16) | tle_abs | ref_max(BT64) | mc_abs "
          "| ref_max(no-clamp) | fg_abs |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for (B, T, H) in [(1, 64, 2), (2, 128, 2), (1, 256, 4), (1, 512, 4)]:
        K = V = 128
        scale = K**-0.5
        x = _make_ab_inputs(B, T, H, K, V, seed=7)
        o_ref, _ = reference_chunk_kda_fast(x, scale, BT=16)
        o_ref64, _ = reference_chunk_kda_fast(x, scale, BT=64, clamp=GC_CLAMP)
        o_ref_nc, _ = reference_chunk_kda_fast(x, scale, BT=16, clamp=None)

        o = tle_pipeline(_clone_inputs(x), scale)
        if torch.isnan(o.float()).any():
            nf = int(o.isnan().sum())
            bi = tuple(torch.nonzero(o.isnan())[0].tolist())
            am = o.float().abs().nan_to_num(0.0).max().item()
            print(f"  [tle-nan] B{B}T{T}H{H}: output contains {nf} NaNs, "
                  f"first at (b,t,h,v)={bi}, max absolute value excluding NaNs={am}")
        d_tle = (o.float() - o_ref).abs().max().item()

        d_mc = float("nan")
        if mc is not None and fg_o is not None:
            o = mcoplib_pipeline(mc, fg_o, _clone_inputs(x), scale)
            d_mc = (o.float() - o_ref64).abs().max().item()

        d_fg = float("nan")
        if fg_full is not None:
            try:
                o = fg_pipeline(fg_full, _clone_inputs(x), scale)
                d_fg = (o.float() - o_ref_nc).abs().max().item()
            except Exception:
                traceback.print_exc()
                print(f"  [fg-fail] B{B}T{T}H{H}: fg unavailable for this shape")

        print(f"| B{B}T{T}H{H} | {o_ref.abs().max().item():.3g} "
              f"| {d_tle:.3g} "
              f"| {o_ref64.abs().max().item():.3g} | {d_mc:.3g} "
              f"| {o_ref_nc.abs().max().item():.3g} | {d_fg:.3g} |")
    print("  TLE and FlagGems use an unclipped reference. The historical mcoplib baseline uses a clipped reference.")


BENCH_SHAPES = [(1, 512, 16), (1, 2048, 16), (4, 2048, 16), (1, 8192, 16)]


def _pick_shapes(only_t):
    """Select benchmark shapes by sequence length."""
    if not only_t:
        return list(BENCH_SHAPES)
    picked = [s for s in BENCH_SHAPES if s[1] in only_t]
    if not picked:
        avail = sorted({s[1] for s in BENCH_SHAPES})
        print(f"\nNo shapes match --shapes {','.join(map(str, only_t))}. Available T values: {avail}")
    return picked


def bench(only_t=None):
    """Measure end-to-end TLE latency."""
    print()
    print("| shape | TLE ms |")
    print("| --- | --- |")
    shapes = _pick_shapes(only_t)
    for (B, T, H) in shapes:
        K, V = 128, 128
        scale = K**-0.5
        q, k, v, g, beta, A_log, dt_bias = _make_inputs(B, T, H, K, V, seed=7)
        x = dict(q=q, k=k, v=v, g=g, beta=beta, A_log=A_log, dt_bias=dt_bias)
        fn = lambda: tle_pipeline(_clone_inputs(x), scale)  # noqa: E731
        fn()
        ms = triton.testing.do_bench(fn, warmup=10, rep=50, return_mode="median")
        print(f"| B{B}T{T}H{H}K{K}V{V} | {ms:.4f} |")


def _bench_interleaved(fns, rounds=3, warmup=10, rep=50):
    """Alternate implementations each round and take per-implementation medians
    to reduce clock and run-order bias.
    """
    acc = [[] for _ in fns]
    for _ in range(rounds):
        for i, fn in enumerate(fns):
            acc[i].append(triton.testing.do_bench(fn, warmup=warmup, rep=rep, return_mode="median"))
    return [sorted(a)[len(a) // 2] for a in acc]


def bench_ab(mc, fg_o, fg_full, only_t=None, rounds=3):
    """Report TLE and baseline latencies and the FlagGems/TLE speedup."""
    shapes = _pick_shapes(only_t)

    print()
    print(f"{'shape':>12} {'TLE ms':>9} {'flaggems ms':>12} {'gems/TLE':>9} "
          f"{'mcop ms':>9} {'mcp/TLE':>8}")
    print("-" * 64)
    for (B, T, H) in shapes:
        K, V = 128, 128
        scale = K**-0.5
        x = _make_ab_inputs(B, T, H, K, V, seed=7)

        fns = [lambda: tle_pipeline(_clone_inputs(x), scale)]
        labels = ["tle"]
        if fg_full is not None:

            def fn_fg(x=x, scale=scale, fg_full=fg_full):
                return fg_pipeline(fg_full, _clone_inputs(x), scale)

            fns.append(fn_fg)
            labels.append("fg")
        if mc is not None and fg_o is not None:

            def fn_mc(x=x, scale=scale, mc=mc, fg_o=fg_o):
                return mcoplib_pipeline(mc, fg_o, _clone_inputs(x), scale)

            fns.append(fn_mc)
            labels.append("mc")

        try:
            times = _bench_interleaved(fns, rounds=rounds)
        except Exception:
            traceback.print_exc()
            print(f"  [bench-fail] B{B}T{T}H{H}: skipping this shape")
            continue
        ms = dict(zip(labels, times))

        def fmt(ratio):
            return f"{ratio:.2f}" if ratio == ratio else "n/a"

        t_tle = ms["tle"]
        s_g = ms["fg"] / t_tle if "fg" in ms else float("nan")
        s_m = float("nan")  # The historical baseline clips gate sums.
        tag = ("g" if s_g > 1 else "") + ("m" if s_m > 1 else "")
        print(f"{f'B{B}T{T}H{H}':>12} {t_tle:9.4f} "
              f"{ms.get('fg', float('nan')):12.4f} {fmt(s_g):>9} "
              f"{ms.get('mc', float('nan')):9.4f} {fmt(s_m):>8}  {tag or '-'}")
    print(f"\nTimes are medians over {rounds} interleaved rounds. "
          "The historical mcoplib baseline clips gate sums, so its speedup is n/a.")
    print("Extra PyTorch preprocessing and the FlagGems output kernel add to the mcoplib time. "
          "The FP32 accumulation patch can also slow the FlagGems baseline.")


# =============================================================================
# main
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check chunk_kda_prefill accuracy and compare three implementations")
    parser.add_argument("--accuracy", action="store_true", help="Compare references and check accuracy across shapes")
    parser.add_argument("--perf", action="store_true", help="Measure TLE latency")
    parser.add_argument("--ab", action="store_true", help="Compare TLE latency with FlagGems and mcoplib")
    parser.add_argument("--shapes", default=None, help="Comma-separated T values for --perf and --ab "
                        "(choices: 512,2048,8192)")
    parser.add_argument("--rounds", type=int, default=3, help="Interleaved benchmark rounds for --ab (default: 3)")
    args = parser.parse_args()
    only_t = [int(s) for s in args.shapes.split(",")] if args.shapes else None

    run_all = not (args.accuracy or args.perf or args.ab)
    if run_all or args.accuracy:
        test_reference_equivalence()
        test_gate_decay()
        test_correctness()

    if run_all or args.ab:
        print()
        print("[load] mcoplib ...")
        mc = _load_mcoplib()
        print(f"[load] mcoplib : {'ok' if mc else 'FAILED -> column n/a'}")
        print("[load] fg-o ...")
        fg_o = _load_fg_o()
        print(f"[load] fg-o    : {'ok' if fg_o else 'FAILED -> mcoplib column n/a'}")
        print("[load] fg-full ...")
        fg_full = _load_fg_full()
        print(f"[load] fg-full : "
              f"{'ok (MACA-patched fp32-accum)' if fg_full else 'FAILED -> column n/a'}")
        bench_ab(mc, fg_o, fg_full, only_t, rounds=args.rounds)
        test_ab_accuracy(mc, fg_o, fg_full)

    if args.perf:
        bench(only_t)
