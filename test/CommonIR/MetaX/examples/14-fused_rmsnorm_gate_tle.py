"""Fused RMSNorm and output gate for GLM-5-Next linear attention on MetaX.
Each row computes rmsnorm(x) * weight * act(gate), with sigmoid or SiLU.

Run the script for correctness checks. With --benchmark, the sigmoid path is
compared with two FlagGems-vLLM launches and three mcoplib/ATen launches.
The FlagGems residual input is a cached zero tensor: allocation is outside
the timed call, but the baseline still reads that tensor.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import traceback

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton._common_ir import ENABLED


@triton.layout_tune()
@triton.jit
def _rmsnorm_gate_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    o_ptr,
    M,
    eps,
    D: tl.constexpr,
    BD: tl.constexpr,
    BM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    ACT_SWISH: tl.constexpr,
    X_ENC: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    rows = pid * BM + tl.arange(0, BM)
    row_mask = rows < M
    d = tl.arange(0, BD)
    # Mask padded columns so they do not contribute to the sum of squares.
    m = row_mask[:, None] & (d < D)[None, :]

    x_ptrs = x_ptr + rows[:, None] * D + d[None, :]
    x = tl.load(x_ptrs, mask=m, other=0.0).to(tl.float32)
    x = tle.gpu.set_layout(x, X_ENC)

    ss = tl.sum(x * x, axis=1, keep_dims=True) / D
    rstd = 1.0 / tl.sqrt(ss + eps)
    y = x * rstd

    d = tl.arange(0, BD)
    if HAS_WEIGHT:
        w = tl.load(w_ptr + d, mask=d < D, other=0.0).to(tl.float32)
        y = y * w[None, :]

    g_ptrs = g_ptr + rows[:, None] * D + d[None, :]
    g = tl.load(g_ptrs, mask=m, other=0.0).to(tl.float32)
    if ACT_SWISH:
        gate = g * (1.0 / (1.0 + tl.exp(-g)))
    else:
        gate = 1.0 / (1.0 + tl.exp(-g))
    y = y * gate

    o_ptrs = o_ptr + rows[:, None] * D + d[None, :]
    tl.store(o_ptrs, y.to(o_ptr.dtype.element_ty), mask=m)


# One program per row, tile 1-D [BD]: the reduction spreads along the lanes and
# registers grow with BD only, not BM. Beats the 2-D block for D>=512 and small M
# (measured 116->97us at D4096, 34->28.6us at D512); narrow D with large M is the reverse.


@triton.layout_tune()
@triton.jit
def _rmsnorm_gate_row_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    o_ptr,
    M,
    eps,
    D: tl.constexpr,
    BD: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    ACT_SWISH: tl.constexpr,
):
    row = tl.program_id(axis=0)
    d = tl.arange(0, BD)
    mask = d < D
    x = tl.load(x_ptr + row * D + d, mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / D + eps)
    y = x * rstd
    if HAS_WEIGHT:
        y = y * tl.load(w_ptr + d, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * D + d, mask=mask, other=0.0).to(tl.float32)
    if ACT_SWISH:
        gate = g * (1.0 / (1.0 + tl.exp(-g)))
    else:
        gate = 1.0 / (1.0 + tl.exp(-g))
    tl.store(o_ptr + row * D + d, (y * gate).to(o_ptr.dtype.element_ty), mask=mask)


# Streaming reduction for D > 4096


@triton.layout_tune()
@triton.jit
def _rmsnorm_gate_loop_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    o_ptr,
    M,
    eps,
    D: tl.constexpr,
    BD: tl.constexpr,
    BM: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    ACT_SWISH: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    rows = pid * BM + tl.arange(0, BM)
    row_mask = rows < M
    d = tl.arange(0, BD)

    ss = tl.zeros([BM, 1], dtype=tl.float32)
    for off in range(0, D, BD):
        cols = off + d
        m = row_mask[:, None] & (cols[None, :] < D)
        x = tl.load(x_ptr + rows[:, None] * D + cols[None, :], mask=m, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=1, keep_dims=True)
    rstd = 1.0 / tl.sqrt(ss / D + eps)

    for off in range(0, D, BD):
        cols = off + d
        m = row_mask[:, None] & (cols[None, :] < D)
        x = tl.load(x_ptr + rows[:, None] * D + cols[None, :], mask=m, other=0.0).to(tl.float32)
        y = x * rstd
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=cols < D, other=0.0).to(tl.float32)
            y = y * w[None, :]
        g = tl.load(g_ptr + rows[:, None] * D + cols[None, :], mask=m, other=0.0).to(tl.float32)
        if ACT_SWISH:
            gate = g * (1.0 / (1.0 + tl.exp(-g)))
        else:
            gate = 1.0 / (1.0 + tl.exp(-g))
        y = y * gate
        tl.store(o_ptr + rows[:, None] * D + cols[None, :], y.to(o_ptr.dtype.element_ty), mask=m)


def _resolve_bm(M):
    if M <= 8192:
        return 8
    return 16


# Placeholder pointer for weight=None. Cache it: o.view(-1)[:1] costs two ATen views
# (~2.8us per call), which is visible on the small (decode) shapes.
_PLACEHOLDER = {}


def _placeholder_weight(device):
    w = _PLACEHOLDER.get(device)
    if w is None:
        w = torch.zeros(1, device=device, dtype=torch.float32)
        _PLACEHOLDER[device] = w
    return w


def _act_swish(activation):
    """Return True for SiLU (also called swish) and False for sigmoid."""
    a = str(activation).lower()
    if a == "sigmoid":
        return False
    if a in ("swish", "silu"):
        return True
    raise ValueError(f"Expected activation 'sigmoid', 'swish', or 'silu', got {activation!r}")


def fused_rmsnorm_gated(x, gate, weight=None, eps=1e-6, activation="sigmoid", bm=None, num_warps=None):
    """Apply gated RMSNorm to contiguous x and gate [M, D] and an optional contiguous weight.
    The result has the same shape and dtype as x. For D <= 4096, setting bm
    selects the multi-row path. num_warps only applies to that path. Wider rows
    always use the streaming kernel.
    """
    assert ENABLED, "Requires a MetaX FLAGTREE_COMMON_IR build"
    M, D = x.shape
    assert gate.shape == x.shape, "gate and x must have the same shape"
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"Expected fp16 or bf16 input, got {x.dtype}")

    o = torch.empty_like(x)
    has_w = weight is not None  # Judge before the placeholder, which is never None.
    if has_w and weight.numel() != D:  # v1 skipped this and multiplied the output memory as weight.
        raise ValueError(f"Expected weight with {D} elements, got shape {tuple(weight.shape)}")
    # Every kernel indexes flat (row*D+d), so a non-contiguous tensor reads the wrong
    # data with no error (measured max_abs 4.8 for x/gate, 14.3 for weight).
    if not (x.is_contiguous() and gate.is_contiguous() and (not has_w or weight.is_contiguous())):
        raise ValueError(f"x, gate, and weight (if supplied) must be contiguous (got x.stride={tuple(x.stride())}, "
                         f"gate.stride={tuple(gate.stride())}" +
                         (f", weight.stride={tuple(weight.stride())}" if has_w else "") + "). Use .contiguous().")
    # Inlined next_power_of_2(D) saves a Python call (~1us per invocation).
    BD = min(1 << max(D - 1, 0).bit_length(), 4096)
    if not has_w:
        weight = _placeholder_weight(x.device)  # HAS_WEIGHT=False: never read in the kernel.
    act_swish = _act_swish(activation)

    if D > 4096:
        BM = bm if bm is not None else _resolve_bm(M)
        BD_LOOP = min(BD, 1024)
        grid = (triton.cdiv(M, BM), )
        _rmsnorm_gate_loop_kernel[grid](
            x,
            gate,
            weight,
            o,
            M,
            float(eps),
            D=D,
            BD=BD_LOOP,
            BM=BM,
            HAS_WEIGHT=has_w,
            ACT_SWISH=act_swish,
            num_warps=4,
            num_stages=1,
        )
    elif bm is None and (D >= 512 or M <= 1024):
        # Single-row path: wide D or small M. One warp suffices for BD <= 1024, wider
        # tiles take two.
        _rmsnorm_gate_row_kernel[(M, )](
            x,
            gate,
            weight,
            o,
            M,
            float(eps),
            D=D,
            BD=BD,
            HAS_WEIGHT=has_w,
            ACT_SWISH=act_swish,
            num_warps=1 if BD <= 1024 else 2,
        )
    else:
        BM = bm if bm is not None else _resolve_bm(M)
        nw = num_warps if num_warps is not None else (4 if BD >= 1024 else 2)
        # Within each warp, 16 lanes share each row.
        x_enc = tle.gpu.BlockEncoding([1, 1], [4, 16], [int(nw), 1], [1, 0])
        grid = (triton.cdiv(M, BM), )
        _rmsnorm_gate_kernel[grid](
            x,
            gate,
            weight,
            o,
            M,
            float(eps),
            D=D,
            BD=BD,
            BM=BM,
            HAS_WEIGHT=has_w,
            ACT_SWISH=act_swish,
            X_ENC=x_enc,
            num_warps=int(nw),
        )
    return o


FusedRMSNormGated = fused_rmsnorm_gated

# mcoplib baseline: the standalone (vLLM-derived) rms_norm is only exposed through
# pybind -- rms_norm(result, input, weight, eps, residual, inv_rms, fuse_params), with
# weight required as a Tensor -- combined with ATen sigmoid and mul, 3 kernels.
# Accuracy verified 2026-11-10: max_rel 0.4%, pure bf16 rounding.

_MCOP = None
_MCOP_LOADED = False


def _load_mcoplib():
    global _MCOP, _MCOP_LOADED
    if _MCOP_LOADED:
        return _MCOP
    _MCOP_LOADED = True
    try:
        import mcoplib.op as mcop
        _MCOP = mcop
    except Exception:
        traceback.print_exc()
    return _MCOP


def _rmsnorm_gate_mcop(x, gate, weight=None, eps=1e-6):
    """Run mcoplib RMSNorm followed by ATen sigmoid and multiplication."""
    mcop = _load_mcoplib()
    if mcop is None:
        raise RuntimeError("mcoplib is unavailable")
    if weight is None:
        weight = torch.ones(x.shape[-1], device=x.device, dtype=x.dtype)
    r = torch.empty_like(x)
    mcop.rms_norm(r, x, weight, eps, None, None, False)
    return r * torch.sigmoid(gate)


# FlagGems-vLLM 2-launch fused baseline: add_rms_norm (KernelGen) + gate_sigmoid_mul,
# the strongest form the library can express. Both kernels are embedded here; if the
# load fails the gems column prints n/a and the other columns are unaffected.

_GEMS2 = None
_GEMS2_LOADED = False


def _load_flaggems_vllm():
    """Load the optional FlagGems-vLLM runtime for the two-kernel baseline."""
    global _GEMS2, _GEMS2_LOADED
    if _GEMS2_LOADED:
        return _GEMS2
    _GEMS2_LOADED = True
    try:
        _GEMS2 = _build_flaggems_vllm()
        return _GEMS2
    except Exception:
        traceback.print_exc()
    src = os.environ.get("FLAGGEMS_VLLM_SRC", "")
    if src and os.path.isdir(src) and src not in sys.path:
        sys.path.insert(0, src)
        try:
            _GEMS2 = _build_flaggems_vllm()
        except Exception:
            traceback.print_exc()
    return _GEMS2


def _build_flaggems_vllm():
    from flaggems_vllm import runtime
    from flaggems_vllm.runtime import torch_device_fn
    from flaggems_vllm.utils import libentry, libtuner
    from flaggems_vllm.utils import triton_lang_extension as tle

    @triton.jit
    def prev_multiple_of(a, b):
        return tl.cdiv(a, b) * b - b

    @libentry()
    @triton.jit(do_not_specialize=["eps"])
    def add_rms_norm_kernel(
        out_ptr,
        in_ptr1,
        in_ptr2,
        w_ptr,
        y_stride_r,
        y_stride_c,
        x1_stride_r,
        x1_stride_c,
        x2_stride_r,
        x2_stride_c,
        N,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        if tl.constexpr(in_ptr1.dtype.element_ty == tl.float16) or tl.constexpr(
                in_ptr1.dtype.element_ty == tl.bfloat16):
            cdtype = tl.float32
        else:
            cdtype = in_ptr1.dtype.element_ty

        pid = tl.program_id(0)
        out_ptr += pid * y_stride_r
        in_ptr1 += pid * x1_stride_r
        in_ptr2 += pid * x2_stride_r

        mask = tl.arange(0, BLOCK_SIZE) < N
        cols = tl.arange(0, BLOCK_SIZE)
        x1 = tl.load(in_ptr1 + cols * x1_stride_c, mask, other=0.0).to(cdtype)
        x2 = tl.load(in_ptr2 + cols * x2_stride_c, mask, other=0.0).to(cdtype)

        x = x1 + x2

        var = tl.sum(x * x, axis=0) / N
        rrms = 1 / tl.sqrt(var + eps)

        w = tl.load(w_ptr + tl.arange(0, BLOCK_SIZE), mask=mask, other=0.0)
        y = (x * rrms * w).to(cdtype)
        tl.store(out_ptr + cols * y_stride_c, y, mask=mask)

    @libentry()
    @triton.autotune(
        configs=runtime.get_tuned_config("add_rms_norm_loop"),
        key=["N"],
    )
    @triton.jit(do_not_specialize=["eps"])
    def add_rms_norm_loop_kernel(
        out_ptr,
        in_ptr1,
        in_ptr2,
        w_ptr,
        N,
        eps,
        TILE_N: tl.constexpr,
    ):
        if tl.constexpr(in_ptr1.dtype.element_ty == tl.float16) or tl.constexpr(
                in_ptr1.dtype.element_ty == tl.bfloat16):
            cdtype = tl.float32
        else:
            cdtype = in_ptr1.dtype.element_ty

        pid = tle.program_id(0)

        # Pass 1: compute sum(x^2) in chunks
        acc = tl.zeros((TILE_N, ), dtype=tl.float32)
        num_steps = tl.cdiv(N, TILE_N)

        for step in range(0, num_steps - 1):
            start_n = step * TILE_N
            n_offsets = start_n + tl.arange(0, TILE_N)
            x1 = tl.load(in_ptr1 + pid * N + n_offsets).to(tl.float32)
            x2 = tl.load(in_ptr2 + pid * N + n_offsets).to(tl.float32)
            x = x1 + x2
            acc += x * x

        start_n = (num_steps - 1) * TILE_N
        n_offsets = start_n + tl.arange(0, TILE_N)
        mask = n_offsets < N
        x1 = tl.load(in_ptr1 + pid * N + n_offsets, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(in_ptr2 + pid * N + n_offsets, mask=mask, other=0.0).to(tl.float32)
        x = x1 + x2
        acc += x * x

        var = tl.sum(acc) / N
        rrms = 1 / tl.sqrt(var + eps)

        # Pass 2: normalize in reverse order (better L2 cache reuse)
        prev_multiple = prev_multiple_of(N, TILE_N)

        for start_n in range(0, TILE_N, TILE_N):
            n_offsets = (prev_multiple - start_n) + tl.arange(0, TILE_N)
            mask = n_offsets < N
            x1 = tl.load(
                in_ptr1 + pid * N + n_offsets,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(cdtype)
            x2 = tl.load(
                in_ptr2 + pid * N + n_offsets,
                mask=mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(cdtype)
            x = x1 + x2
            w = tl.load(w_ptr + n_offsets, mask=mask, other=0.0)
            y = (x * rrms * w).to(cdtype)
            tl.store(out_ptr + pid * N + n_offsets, y, mask=mask)

        for start_n in range(TILE_N, N, TILE_N):
            n_offsets = (prev_multiple - start_n) + tl.arange(0, TILE_N)
            x1 = tl.load(
                in_ptr1 + pid * N + n_offsets,
                eviction_policy="evict_first",
            ).to(cdtype)
            x2 = tl.load(
                in_ptr2 + pid * N + n_offsets,
                eviction_policy="evict_first",
            ).to(cdtype)
            x = x1 + x2
            w = tl.load(w_ptr + n_offsets)
            y = (x * rrms * w).to(cdtype)
            tl.store(out_ptr + pid * N + n_offsets, y)

    def add_rms_norm(x1, x2, normalized_shape, weight, eps=1e-5):
        dim = x1.ndim - len(normalized_shape)
        M = math.prod(x1.shape[:dim])
        N = math.prod(normalized_shape)

        assert x1.shape == x2.shape, (f"Input shapes must match: {tuple(x1.shape)} vs {tuple(x2.shape)}")

        x1 = x1.contiguous()
        x2 = x2.contiguous()
        weight = weight.contiguous()
        y = torch.empty_like(x1)

        with torch_device_fn.device(x1.device):
            if N <= 4096:
                BLOCK_SIZE = triton.next_power_of_2(N)
                add_rms_norm_kernel[
                    M,
                ](y, x1, x2, weight, N, 1, N, 1, N, 1, N, eps, BLOCK_SIZE)
            else:
                add_rms_norm_loop_kernel[
                    M,
                ](y, x1, x2, weight, N, eps)

        return y

    @libentry()
    @libtuner(
        configs=runtime.get_tuned_config("gate_sigmoid_mul"),
        key=["N", "WIDTH", "LAYOUT_KEY"],
        warmup=5,
        rep=20,
        use_cuda_graph=False,
    )
    @triton.jit
    def _gate_sigmoid_mul_kernel(
        A,
        G,
        O,
        N,
        WIDTH: tl.constexpr,
        SHAPE: tl.constexpr,
        A_STRIDES: tl.constexpr,
        G_STRIDES: tl.constexpr,
        FLAT: tl.constexpr,
        LAYOUT_KEY: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        index = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = index < N
        if FLAT:
            a_offset = index
            g_offset = index
        else:
            remaining = index
            a_offset = tl.full((BLOCK_SIZE, ), 0, tl.int64)
            g_offset = tl.full((BLOCK_SIZE, ), 0, tl.int64)
            for dim in tl.static_range(len(SHAPE) - 1, -1, -1):
                coordinate = remaining % SHAPE[dim]
                remaining = remaining // SHAPE[dim]
                a_offset += coordinate * A_STRIDES[dim]
                g_offset += coordinate * G_STRIDES[dim]
        a = tl.load(A + a_offset, mask=mask, other=0).to(tl.float32)
        g = tl.load(G + g_offset, mask=mask, other=0).to(tl.float32)
        # The pinned function slice compiles with an FP32 sigmoid intermediate.
        sigmoid = 1.0 / (1.0 + tl.exp(-g))
        tl.store(O + index, a * sigmoid, mask=mask)

    def gate_sigmoid_mul(attn_out, gate):
        # The embedded gate kernel supports same-rank inputs only.
        assert attn_out.ndim == gate.ndim, "The embedded gate_sigmoid_mul requires inputs of the same rank"
        a_shape = tuple(attn_out.shape)
        g_shape = tuple(gate.shape)
        a_stride = attn_out.stride()
        g_stride = gate.stride()
        shape, a_strides, g_strides = [], [], []
        n = 1
        for a_size, g_size, a_step, g_step in zip(a_shape, g_shape, a_stride, g_stride):
            if a_size != g_size and a_size != 1 and g_size != 1:
                raise ValueError("attn_out and gate shapes are not broadcastable")
            size = g_size if a_size == 1 else a_size
            shape.append(size)
            a_strides.append(0 if a_size == 1 else a_step)
            g_strides.append(0 if g_size == 1 else g_step)
            n *= size
        output = torch.empty(
            tuple(shape),
            device=attn_out.device,
            dtype=torch.result_type(attn_out, gate),
        )
        if n == 0:
            return output
        flat = (attn_out.shape == gate.shape and attn_out.is_contiguous() and gate.is_contiguous())
        width = shape[-1] if shape else 1
        layout_key = f"{shape}:{a_strides}:{g_strides}:{flat}"
        # Pass BLOCK_SIZE only when the tuner has no configuration to inject: libtuner
        # does not supply one here (yaml missing) and the kernel reports "missing
        # BLOCK_SIZE". Conditional passing avoids a duplicate-kwarg clash if it appears.
        tuned = runtime.get_tuned_config("gate_sigmoid_mul")
        block = 1024 if not tuned else None
        with torch_device_fn.device(attn_out.device):
            _gate_sigmoid_mul_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"] if block is None else block), )](
                attn_out,
                gate,
                output,
                n,
                width,
                tuple(shape),
                tuple(a_strides),
                tuple(g_strides),
                flat,
                layout_key,
                **({} if block is None else {"BLOCK_SIZE": block}),
            )
        return output

    return type("Gems2", (), {
        "add_rms_norm": staticmethod(add_rms_norm),
        "gate_sigmoid_mul": staticmethod(gate_sigmoid_mul),
    })()


# Cache the zero residual by shape, dtype and device outside the timed call.
_GEMS2_ZEROS = {}


def _rmsnorm_gate_gems(x, gate, weight=None, eps=1e-6, activation="sigmoid"):
    """Apply add_rms_norm(x, 0, w) followed by gate_sigmoid_mul."""
    gems2 = _load_flaggems_vllm()
    if gems2 is None:
        raise RuntimeError("flaggems_vllm is unavailable")
    if _act_swish(activation):
        raise ValueError("The two-launch FlagGems baseline only supports sigmoid gates")
    if weight is None:
        weight = torch.ones(x.shape[-1], device=x.device, dtype=x.dtype)
    key = (tuple(x.shape), x.dtype, x.device.index)
    zeros = _GEMS2_ZEROS.get(key)
    if zeros is None:
        zeros = torch.zeros_like(x)
        _GEMS2_ZEROS[key] = zeros
    y = gems2.add_rms_norm(x, zeros, [x.shape[-1]], weight, eps)
    return gems2.gate_sigmoid_mul(y, gate)


# FP32 reference and correctness checks


def reference(x, gate, weight=None, eps=1e-6, activation="sigmoid"):
    y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    if _act_swish(activation):
        return (y * torch.nn.functional.silu(gate.float())).to(x.dtype)
    return (y * torch.sigmoid(gate.float())).to(x.dtype)


ACC_CASES = [(16, 128),  # Single-token decode with 16 value heads
             (4096, 128),  # prefill 4k tokens
             (8192, 128),  # prefill 8k tokens
             (32768, 128), (65536, 128), (4096, 96),  # Non-power-of-two head dimension
             (4096, 8192),  # Streaming reduction
             (1000, 128),  # Partial row and column tiles
             ]


def run_accuracy(atol=1e-2, rtol=1e-2):
    print("| case | dtype | act | weight | max_abs | ok |")
    print("| --- | --- | --- | --- | --- | --- |")
    for M, D in ACC_CASES:
        torch.manual_seed(0)
        x = torch.randn(M, D, device="cuda", dtype=torch.bfloat16) * 0.5
        g = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
        for dtype in (torch.bfloat16, torch.float16):
            x = x.to(dtype)
            g = g.to(dtype)
            for act in ("sigmoid", "swish"):
                for use_w in (False, True):
                    w = (torch.randn(D, device="cuda", dtype=dtype) * 0.1 if use_w else None)
                    ref = reference(x, g, w, activation=act)
                    # None selects the default kernel; explicit block sizes exercise the multi-row kernel.
                    for bm in (None, 4, 8, 16):
                        try:
                            got = fused_rmsnorm_gated(x, g, w, activation=act, bm=bm)
                            diff = (got.float() - ref.float()).abs().max().item()
                            ok = torch.allclose(got.float(), ref.float(), atol=atol, rtol=rtol)
                        except Exception:
                            traceback.print_exc()
                            diff, ok = float("nan"), False
                        name = f"M{M}D{D}/bm{'auto' if bm is None else bm}"
                        print(f"| {name} | {str(dtype)[6:]} | {act} "
                              f"| {'on' if use_w else 'off'} | {diff:.3g} | {ok} |")


BENCH_CASES = [
    # (name, M, D) for Glm5NextLinearAttention.o_norm, where M = tokens * value heads.
    ("decode-1tok", 16, 128),
    ("decode-4tok", 64, 128),
    ("prefill-4k", 4096, 128),
    ("prefill-8k", 8192, 128),
    ("prefill-16k", 16384, 128),
    ("prefill-32k", 32768, 128),
    ("wide-D512", 4096, 512),
    ("wide-D4096", 4096, 4096),
]


def run_benchmark(warmup=25, rep=100):
    print("### fused_rmsnorm_gate TLE benchmark"
          " (TLE vs. the two-launch flaggems_vllm baseline and the mcoplib baseline)")
    print("| case | tle_us | gems_us | spd_gems | mcop_us | spd_mcop |")
    print("| --- | --- | --- | --- | --- | --- |")
    gems = _load_flaggems_vllm()
    mcop = _load_mcoplib()
    if gems is None:
        print("Could not load flaggems_vllm. The gems column is n/a. See the traceback above.")
    for name, M, D in BENCH_CASES:
        torch.manual_seed(0)
        x = torch.randn(M, D, device="cuda", dtype=torch.bfloat16) * 0.5
        g = torch.randn(M, D, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.1

        ref = reference(x, g, w)
        got = fused_rmsnorm_gated(x, g, w)
        assert torch.allclose(got.float(), ref.float(), atol=1e-2, rtol=1e-2), name

        tle_us = triton.testing.do_bench(lambda: fused_rmsnorm_gated(x, g, w), warmup=warmup, rep=rep) * 1e3
        gems_us = float("nan")
        if gems is not None:
            gems_us = triton.testing.do_bench(lambda: _rmsnorm_gate_gems(x, g, w), warmup=warmup, rep=rep) * 1e3
        mcop_us = float("nan")
        if mcop is not None:
            mcop_us = triton.testing.do_bench(lambda: _rmsnorm_gate_mcop(x, g, w), warmup=warmup, rep=rep) * 1e3
        gems_s = f"{gems_us:.1f}" if gems_us == gems_us else "n/a"
        gems_r = f"{gems_us / tle_us:.2f}" if gems_us == gems_us else "-"
        mcop_s = f"{mcop_us:.1f}" if mcop_us == mcop_us else "n/a"
        mcop_r = f"{mcop_us / tle_us:.2f}" if mcop_us == mcop_us else "-"
        print(f"| {name} | {tle_us:.1f} | {gems_s} | {gems_r} | {mcop_s} | {mcop_r} |")
    print("\ngems runs add_rms_norm and gate_sigmoid_mul in two launches. "
          "This kernel has no residual, so the baseline reads a cached zero tensor as its second input. "
          "mcop runs rms_norm, sigmoid, and multiplication. It uses ATen for sigmoid because "
          "mcoplib has no standalone sigmoid operator. "
          "Speedup is baseline time divided by TLE time. Values above 1 favor TLE.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--bm", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--rep", type=int, default=100)
    args = parser.parse_args()
    if args.benchmark:
        run_benchmark(warmup=args.warmup, rep=args.rep)
    else:
        run_accuracy()
