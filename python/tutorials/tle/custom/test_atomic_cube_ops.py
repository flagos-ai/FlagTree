# Copyright 2026- FlagOS Contributors
"""Verify the 8 registered atomic Ascend 910B Cube / Load3D TLE custom ops via
`tle_raw.call("ascend_*", ..., out=...)` across FP16, BF16, and FP32 (HF32):

  1. Conv2D Forward        (FP16, BF16, FP32)
  2. Fused Conv2D + ReLU   (FP16 & BF16, hardware Fixpipe ReLU)
  3. Conv3D Forward        (FP16, Python `for kd` accumulating in L0C)
  4. Plain GEMM            (FP16, FP16->FP32 NoQuant, FP32 HF32)
  5. 2-Layer Fused MLP     (FP16, ReLU(A @ B1) @ B2 via fixpipe_l0c_to_l1)
  6. Conv2D Backward (dW)  (FP16, load3d_l1_to_l0b vs torch.autograd.grad)
  7. --bench-core1         (Core1 FP16 pure-Python atomic ping-pong benchmark)

Usage:
  pytest -s python/tutorials/tle/custom/test_atomic_cube_ops.py
  python3 python/tutorials/tle/custom/test_atomic_cube_ops.py --bench-core1
"""

import argparse

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
import triton
import triton.experimental.tle as tle
import triton.experimental.tle.language.raw as tle_raw
import triton.language as tl
from triton.experimental.tle.language.dsa.ascend.custom_ops import FIXPIPE_RELU_ENABLE, FIXPIPE_RELU_NONE
from triton.experimental.tle.language.dsa.ascend.custom_ops.registry import custom_ops_arch_family


def _require_c220():
    arch = custom_ops_arch_family()
    if arch != "c220":
        pytest.skip(f"atomic Cube/Load3D custom ops currently target dav-c220-cube (got {arch})")


def _pack_x_5hd(x: torch.Tensor, c0: int = 16) -> torch.Tensor:
    b, ci, h, w = x.shape
    return x.view(b, ci // c0, c0, h, w).permute(0, 1, 3, 4, 2).contiguous()


def _pack_w_fz(w: torch.Tensor, c0: int = 16, n0: int = 16, transpose_inner: bool = True) -> torch.Tensor:
    co, ci, kh, kw = w.shape
    w6 = w.view(co // n0, n0, ci // c0, c0, kh, kw)
    perm = (2, 4, 5, 0, 3, 1) if transpose_inner else (2, 4, 5, 0, 1, 3)
    return w6.permute(*perm).contiguous().view(-1)


def _unpack_y_5hd(y5: torch.Tensor, b: int, co: int, ho: int, wo: int) -> torch.Tensor:
    return y5.permute(0, 1, 3, 2).contiguous().view(b, co, ho, wo)


def _pack_mat_fractal(mat: torch.Tensor, r0: int = 16, c0: int = 16, transpose_inner: bool = False) -> torch.Tensor:
    rows, cols = mat.shape
    m4 = mat.view(rows // r0, r0, cols // c0, c0)
    perm = (0, 2, 3, 1) if transpose_inner else (0, 2, 1, 3)
    return m4.permute(*perm).contiguous()


def _verify_output(label: str, got: torch.Tensor, ref: torch.Tensor, atol: float = 5e-2, rtol: float = 1e-2,
                   ref_tag: str = "torch_npu") -> None:
    got_f = got.float()
    ref_f = ref.float()
    err = (got_f - ref_f).abs().max().item()
    print(f"[atomic/{label:18s}] max_abs vs {ref_tag:9s} = {err:.4e}")
    torch.testing.assert_close(got_f, ref_f, atol=atol, rtol=rtol)


def _bench_graph_us(fn, warmup: int = 10, iters: int = 80, batch: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        for _ in range(batch):
            fn()
    torch.npu.synchronize()
    for _ in range(5):
        g.replay()
    torch.npu.synchronize()
    s = torch.npu.Event(enable_timing=True)
    e = torch.npu.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.npu.synchronize()
    return s.elapsed_time(e) * 1000.0 / (iters * batch)


@triton.jit
def _conv2d_kernel(
    X5HD,
    WFZ,
    Y5HD,
    DB,
    DC,
    X_LEN: tl.constexpr,
    W_LEN: tl.constexpr,
    Y_LEN: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    C1: tl.constexpr,
    N1: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    M_OUT: tl.constexpr,
    X_L1_CAP: tl.constexpr,
    W_L1_CAP: tl.constexpr,
    RELU_MODE: tl.constexpr,
    C0: tl.constexpr,
    TRANSPOSE_W: tl.constexpr,
    DTYPE: tl.constexpr,
):
    KT: tl.constexpr = C1 * KH * KW
    N_DIM: tl.constexpr = N1 * 16
    X_ELEMS: tl.constexpr = C1 * H * W * C0
    W_ELEMS: tl.constexpr = KT * N1 * 16 * C0
    DONE_DTYPE: tl.constexpr = tl.float16 if DTYPE == tl.float32 else DTYPE

    xb = tl.make_block_ptr(X5HD, (X_LEN, ), (1, ), (0, ), (C0, ), (0, ))
    wb = tl.make_block_ptr(WFZ, (W_LEN, ), (1, ), (0, ), (C0, ), (0, ))
    yb = tl.make_block_ptr(Y5HD, (Y_LEN, ), (1, ), (0, ), (C0, ), (0, ))

    x_l1 = tle.dsa.to_tensor(tle.dsa.alloc((X_L1_CAP, ), DTYPE, tle.dsa.ascend.L1))
    w_l1 = tle.dsa.to_tensor(tle.dsa.alloc((W_L1_CAP, ), DTYPE, tle.dsa.ascend.L1))
    a_tok = tle.dsa.to_tensor(tle.dsa.alloc((C0, ), DTYPE, tle.dsa.ascend.L1))
    b_tok = tle.dsa.to_tensor(tle.dsa.alloc((C0, ), DTYPE, tle.dsa.ascend.L1))
    c_tok = tle.dsa.to_tensor(tle.dsa.alloc((C0, ), tl.float32, tle.dsa.ascend.L1))
    done = tle.dsa.to_tensor(tle.dsa.alloc((16, 16), DONE_DTYPE, tle.dsa.ascend.L1))

    pid = tl.program_id(0)
    x_off = pid.to(tl.int64) * X_ELEMS
    x_l1 = tle_raw.call("ascend_copy_gm_to_l1", xb, x_off, 0, 1, X_ELEMS // C0, 0, 0, out=x_l1)
    w_l1 = tle_raw.call("ascend_copy_gm_to_l1", wb, 0, 0, 1, W_ELEMS // C0, 0, 0, out=w_l1)

    for step in tl.static_range((KT + 3) // 4):
        kb = step * 4
        k_tiles = 4 if (KT - kb) >= 4 else (KT - kb)
        k_cur = k_tiles * C0
        a_tok = tle_raw.call(
            "ascend_load3d_l1_to_l0a",
            x_l1,
            0,
            0,
            H,
            W,
            C1 * C0,
            PW,
            PW,
            PH,
            PH,
            KH,
            KW,
            SH,
            SW,
            1,
            1,
            0,
            kb * C0,
            M_OUT,
            k_cur,
            out=a_tok,
        )
        b_tok = tle_raw.call(
            "ascend_load2d_l1_to_l0b",
            w_l1,
            kb * N1 * 16 * C0,
            0,
            k_tiles * N1,
            1,
            TRANSPOSE_W,
            out=b_tok,
        )
        c_tok = tle_raw.call("ascend_mmad_l0", a_tok, b_tok, 0, 0, 0, M_OUT, k_cur, N_DIM, 1 if step == 0 else 0,
                             out=c_tok)

    for ni in tl.static_range(N1):
        dst_off = (pid.to(tl.int64) * N1 + ni) * (M_OUT * 16)
        done = tle_raw.call(
            "ascend_fixpipe_l0c_to_gm",
            c_tok,
            yb,
            ni * M_OUT * 64,
            dst_off,
            M_OUT,
            16,
            M_OUT,
            16,
            RELU_MODE,
            1,
            out=done,
        )

    r = tl.arange(0, 16)
    db = tl.load(DB + r[:, None] * 16 + r[None, :])
    tl.store(DC + pid * 256 + r[:, None] * 16 + r[None, :], tl.dot(done, db).to(DONE_DTYPE))


@triton.jit
def _conv3d_kernel(
    X5HD,
    WFZ,
    Y5HD,
    DB,
    DC,
    X_LEN: tl.constexpr,
    W_LEN: tl.constexpr,
    Y_LEN: tl.constexpr,
    D_IN: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    C1: tl.constexpr,
    N1: tl.constexpr,
    KD: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    M_OUT: tl.constexpr,
    X_L1_CAP: tl.constexpr,
    W_L1_CAP: tl.constexpr,
):
    KT2D: tl.constexpr = C1 * KH * KW
    N_DIM: tl.constexpr = N1 * 16
    SLICE_ELEMS: tl.constexpr = C1 * H * W * 16
    W_SLICE_ELEMS: tl.constexpr = KT2D * N1 * 256
    D_OUT: tl.constexpr = D_IN - KD + 1

    xb = tl.make_block_ptr(X5HD, (X_LEN, ), (1, ), (0, ), (16, ), (0, ))
    wb = tl.make_block_ptr(WFZ, (W_LEN, ), (1, ), (0, ), (16, ), (0, ))
    yb = tl.make_block_ptr(Y5HD, (Y_LEN, ), (1, ), (0, ), (16, ), (0, ))

    x_l1 = tle.dsa.to_tensor(tle.dsa.alloc((X_L1_CAP, ), tl.float16, tle.dsa.ascend.L1))
    w_l1 = tle.dsa.to_tensor(tle.dsa.alloc((W_L1_CAP, ), tl.float16, tle.dsa.ascend.L1))
    a_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float16, tle.dsa.ascend.L1))
    b_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float16, tle.dsa.ascend.L1))
    c_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float32, tle.dsa.ascend.L1))
    done = tle.dsa.to_tensor(tle.dsa.alloc((16, 16), tl.float16, tle.dsa.ascend.L1))

    pid = tl.program_id(0)
    b_idx = pid // D_OUT
    od = pid % D_OUT

    for kd in tl.static_range(KD):
        x_off = (b_idx * D_IN + od + kd).to(tl.int64) * SLICE_ELEMS
        x_l1 = tle_raw.call("ascend_copy_gm_to_l1", xb, x_off, 0, 1, SLICE_ELEMS // 16, 0, 0, out=x_l1)
        w_l1 = tle_raw.call("ascend_copy_gm_to_l1", wb, kd * W_SLICE_ELEMS, 0, 1, W_SLICE_ELEMS // 16, 0, 0, out=w_l1)
        for step in tl.static_range((KT2D + 3) // 4):
            kb = step * 4
            k_tiles = 4 if (KT2D - kb) >= 4 else (KT2D - kb)
            k_cur = k_tiles * 16
            a_tok = tle_raw.call("ascend_load3d_l1_to_l0a", x_l1, 0, 0, H, W, C1 * 16, 1, 1, 1, 1, KH, KW, 1, 1, 1, 1,
                                 0, kb * 16, M_OUT, k_cur, out=a_tok)
            b_tok = tle_raw.call("ascend_load2d_l1_to_l0b", w_l1, kb * N1 * 256, 0, k_tiles * N1, 1, 1, out=b_tok)
            c_tok = tle_raw.call("ascend_mmad_l0", a_tok, b_tok, 0, 0, 0, M_OUT, k_cur, N_DIM, 1 if
                                 (kd == 0 and step == 0) else 0, out=c_tok)

    for ni in tl.static_range(N1):
        dst_off = (pid.to(tl.int64) * N1 + ni) * (M_OUT * 16)
        done = tle_raw.call("ascend_fixpipe_l0c_to_gm", c_tok, yb, ni * M_OUT * 64, dst_off, M_OUT, 16, M_OUT, 16,
                            FIXPIPE_RELU_NONE, 1, out=done)

    r = tl.arange(0, 16)
    db = tl.load(DB + r[:, None] * 16 + r[None, :])
    tl.store(DC + pid * 256 + r[:, None] * 16 + r[None, :], tl.dot(done, db).to(tl.float16))


@triton.jit
def _gemm_kernel(
    A_ZZ,
    B_FRAC,
    C_ND,
    DB,
    DC,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    C0: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    IN_DTYPE: tl.constexpr,
    OUT_C0: tl.constexpr,
):
    M1: tl.constexpr = M // 16
    K1: tl.constexpr = K // C0
    N1: tl.constexpr = N // 16

    ab = tl.make_block_ptr(A_ZZ, (M * K, ), (1, ), (0, ), (C0, ), (0, ))
    bb = tl.make_block_ptr(B_FRAC, (K * N, ), (1, ), (0, ), (C0, ), (0, ))
    cb = tl.make_block_ptr(C_ND, (M * N, ), (1, ), (0, ), (OUT_C0, ), (0, ))

    a_l1 = tle.dsa.to_tensor(tle.dsa.alloc((M * K, ), IN_DTYPE, tle.dsa.ascend.L1))
    b_l1 = tle.dsa.to_tensor(tle.dsa.alloc((K * N, ), IN_DTYPE, tle.dsa.ascend.L1))
    a_tok = tle.dsa.to_tensor(tle.dsa.alloc((C0, ), IN_DTYPE, tle.dsa.ascend.L1))
    b_tok = tle.dsa.to_tensor(tle.dsa.alloc((C0, ), IN_DTYPE, tle.dsa.ascend.L1))
    c_tok = tle.dsa.to_tensor(tle.dsa.alloc((C0, ), tl.float32, tle.dsa.ascend.L1))
    done = tle.dsa.to_tensor(tle.dsa.alloc((16, 16), tl.float16, tle.dsa.ascend.L1))

    a_l1 = tle_raw.call("ascend_copy_gm_to_l1", ab, 0, 0, 1, (M * K) // C0, 0, 0, out=a_l1)
    b_l1 = tle_raw.call("ascend_copy_gm_to_l1", bb, 0, 0, 1, (K * N) // C0, 0, 0, out=b_l1)
    a_tok = tle_raw.call("ascend_load2d_l1_to_l0a", a_l1, 0, 0, M1 * K1, 1, 0, out=a_tok)
    b_tok = tle_raw.call("ascend_load2d_l1_to_l0b", b_l1, 0, 0, K1 * N1, 1, TRANSPOSE_B, out=b_tok)
    c_tok = tle_raw.call("ascend_mmad_l0", a_tok, b_tok, 0, 0, 0, M, K, N, 1, out=c_tok)
    done = tle_raw.call("ascend_fixpipe_l0c_to_gm", c_tok, cb, 0, 0, M, N, M, N, FIXPIPE_RELU_NONE, 1, out=done)

    r = tl.arange(0, 16)
    db = tl.load(DB + r[:, None] * 16 + r[None, :])
    tl.store(DC + r[:, None] * 16 + r[None, :], tl.dot(done, db).to(tl.float16))


@triton.jit
def _fused_2layer_mlp_kernel(A_ZZ, B1_FZ, B2_FZ, C2_ND, DB, DC, M: tl.constexpr, K: tl.constexpr, N_OUT: tl.constexpr,
                             DTYPE: tl.constexpr):
    """ReLU(A[M, K] @ B1[K, 16]) @ B2[16, N_OUT] keeping hidden H[M, 16] in L1."""
    M1: tl.constexpr = M // 16
    K1: tl.constexpr = K // 16
    N1_OUT: tl.constexpr = N_OUT // 16

    ab = tl.make_block_ptr(A_ZZ, (M * K, ), (1, ), (0, ), (16, ), (0, ))
    b1b = tl.make_block_ptr(B1_FZ, (K * 16, ), (1, ), (0, ), (16, ), (0, ))
    b2b = tl.make_block_ptr(B2_FZ, (16 * N_OUT, ), (1, ), (0, ), (16, ), (0, ))
    cb = tl.make_block_ptr(C2_ND, (M * N_OUT, ), (1, ), (0, ), (16, ), (0, ))

    a_l1 = tle.dsa.to_tensor(tle.dsa.alloc((M * K, ), DTYPE, tle.dsa.ascend.L1))
    b1_l1 = tle.dsa.to_tensor(tle.dsa.alloc((K * 16, ), DTYPE, tle.dsa.ascend.L1))
    b2_l1 = tle.dsa.to_tensor(tle.dsa.alloc((16 * N_OUT, ), DTYPE, tle.dsa.ascend.L1))
    h_l1 = tle.dsa.to_tensor(tle.dsa.alloc((M * 16, ), DTYPE, tle.dsa.ascend.L1))
    a_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), DTYPE, tle.dsa.ascend.L1))
    b_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), DTYPE, tle.dsa.ascend.L1))
    c_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float32, tle.dsa.ascend.L1))
    done = tle.dsa.to_tensor(tle.dsa.alloc((16, 16), DTYPE, tle.dsa.ascend.L1))

    a_l1 = tle_raw.call("ascend_copy_gm_to_l1", ab, 0, 0, 1, (M * K) // 16, 0, 0, out=a_l1)
    b1_l1 = tle_raw.call("ascend_copy_gm_to_l1", b1b, 0, 0, 1, (K * 16) // 16, 0, 0, out=b1_l1)
    b2_l1 = tle_raw.call("ascend_copy_gm_to_l1", b2b, 0, 0, 1, (16 * N_OUT) // 16, 0, 0, out=b2_l1)

    a_tok = tle_raw.call("ascend_load2d_l1_to_l0a", a_l1, 0, 0, M1 * K1, 1, 0, out=a_tok)
    b_tok = tle_raw.call("ascend_load2d_l1_to_l0b", b1_l1, 0, 0, K1, 1, 1, out=b_tok)
    c_tok = tle_raw.call("ascend_mmad_l0", a_tok, b_tok, 0, 0, 0, M, K, 16, 1, out=c_tok)
    h_l1 = tle_raw.call("ascend_fixpipe_l0c_to_l1", c_tok, 0, 0, M, 16, M, M, FIXPIPE_RELU_ENABLE, 0, out=h_l1)

    a_tok = tle_raw.call("ascend_load2d_l1_to_l0a", h_l1, 0, 0, M1, 1, 0, out=a_tok)
    b_tok = tle_raw.call("ascend_load2d_l1_to_l0b", b2_l1, 0, 0, N1_OUT, 1, 1, out=b_tok)
    c_tok = tle_raw.call("ascend_mmad_l0", a_tok, b_tok, 0, 0, 0, M, 16, N_OUT, 1, out=c_tok)
    done = tle_raw.call("ascend_fixpipe_l0c_to_gm", c_tok, cb, 0, 0, M, N_OUT, M, N_OUT, FIXPIPE_RELU_NONE, 1, out=done)

    r = tl.arange(0, 16)
    db = tl.load(DB + r[:, None] * 16 + r[None, :])
    tl.store(DC + r[:, None] * 16 + r[None, :], tl.dot(done, db).to(DTYPE))


@triton.jit
def _conv2d_dw_kernel(DY_ZZ, X5HD, DW_ND, DB, DC, H: tl.constexpr, W: tl.constexpr, C1: tl.constexpr, CO: tl.constexpr,
                      KH: tl.constexpr, KW: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr, DTYPE: tl.constexpr):
    HW: tl.constexpr = H * W
    N_TOTAL: tl.constexpr = C1 * KH * KW * 16
    X_ELEMS: tl.constexpr = C1 * H * W * 16
    DY_ELEMS: tl.constexpr = CO * HW

    dyb = tl.make_block_ptr(DY_ZZ, (DY_ELEMS, ), (1, ), (0, ), (16, ), (0, ))
    xb = tl.make_block_ptr(X5HD, (X_ELEMS, ), (1, ), (0, ), (16, ), (0, ))
    dwb = tl.make_block_ptr(DW_ND, (CO * N_TOTAL, ), (1, ), (0, ), (16, ), (0, ))

    dy_l1 = tle.dsa.to_tensor(tle.dsa.alloc((DY_ELEMS, ), DTYPE, tle.dsa.ascend.L1))
    x_l1 = tle.dsa.to_tensor(tle.dsa.alloc((X_ELEMS, ), DTYPE, tle.dsa.ascend.L1))
    a_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), DTYPE, tle.dsa.ascend.L1))
    b_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), DTYPE, tle.dsa.ascend.L1))
    c_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float32, tle.dsa.ascend.L1))
    done = tle.dsa.to_tensor(tle.dsa.alloc((16, 16), DTYPE, tle.dsa.ascend.L1))

    dy_l1 = tle_raw.call("ascend_copy_gm_to_l1", dyb, 0, 0, 1, DY_ELEMS // 16, 0, 0, out=dy_l1)
    x_l1 = tle_raw.call("ascend_copy_gm_to_l1", xb, 0, 0, 1, X_ELEMS // 16, 0, 0, out=x_l1)
    a_tok = tle_raw.call("ascend_load2d_l1_to_l0a", dy_l1, 0, 0, (CO // 16) * (HW // 16), 1, 0, out=a_tok)

    for step in tl.static_range((N_TOTAL + 63) // 64):
        n_start = step * 64
        n_cur = 64 if (N_TOTAL - n_start) >= 64 else (N_TOTAL - n_start)
        b_tok = tle_raw.call("ascend_load3d_l1_to_l0b", x_l1, 0, 0, H, W, C1 * 16, PW, PW, PH, PH, KH, KW, 1, 1, 1, 1,
                             0, n_start, HW, n_cur, out=b_tok)
        c_tok = tle_raw.call("ascend_mmad_l0", a_tok, b_tok, 0, 0, 0, CO, HW, n_cur, 1, out=c_tok)
        done = tle_raw.call("ascend_fixpipe_l0c_to_gm", c_tok, dwb, 0, n_start, CO, n_cur, CO, N_TOTAL,
                            FIXPIPE_RELU_NONE, 1, out=done)

    r = tl.arange(0, 16)
    db = tl.load(DB + r[:, None] * 16 + r[None, :])
    tl.store(DC + r[:, None] * 16 + r[None, :], tl.dot(done, db).to(DTYPE))


@triton.jit
def _core1_th8_pingpong_kernel(X5HD, WFZ, Y5HD, DB, DC):
    """Pure-Python Core1 FP16: TH=8 (4 M-tiles of 256), 2-slot L0A/L0B/L0C ping-pong."""
    B: tl.constexpr = 32
    C1: tl.constexpr = 4
    N1: tl.constexpr = 2
    H: tl.constexpr = 128
    W: tl.constexpr = 128
    TH: tl.constexpr = 8
    TILES_H: tl.constexpr = 16
    TOTAL_STRIPS: tl.constexpr = B * TILES_H

    xb = tl.make_block_ptr(X5HD, (B * C1 * H * W * 16, ), (1, ), (0, ), (16, ), (0, ))
    wb = tl.make_block_ptr(WFZ, (36 * N1 * 256, ), (1, ), (0, ), (16, ), (0, ))
    yb = tl.make_block_ptr(Y5HD, (B * N1 * H * W * 16, ), (1, ), (0, ), (16, ), (0, ))

    x_l1 = tle.dsa.to_tensor(tle.dsa.alloc((131072, ), tl.float16, tle.dsa.ascend.L1))
    w_l1 = tle.dsa.to_tensor(tle.dsa.alloc((32768, ), tl.float16, tle.dsa.ascend.L1))
    a0 = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float16, tle.dsa.ascend.L1))
    a1 = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float16, tle.dsa.ascend.L1))
    b0 = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float16, tle.dsa.ascend.L1))
    b1 = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float16, tle.dsa.ascend.L1))
    c0 = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float32, tle.dsa.ascend.L1))
    c1 = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float32, tle.dsa.ascend.L1))
    done = tle.dsa.to_tensor(tle.dsa.alloc((16, 16), tl.float16, tle.dsa.ascend.L1))

    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    w_l1 = tle_raw.call("ascend_copy_gm_to_l1", wb, 0, 0, 1, 1152, 0, 0, out=w_l1)

    for strip in range(pid, TOTAL_STRIPS, nprog):
        b_idx = strip // TILES_H
        th_idx = strip % TILES_H
        ho0 = th_idx * TH
        in_h0 = tl.where(ho0 == 0, 0, ho0 - 1)
        pad_top = tl.where(ho0 == 0, 1, 0)
        in_h1 = tl.where(ho0 + TH == H, H, ho0 + TH + 1)
        pad_bot = tl.where(ho0 + TH == H, 1, 0)
        in_rows = in_h1 - in_h0

        x_off = (b_idx * C1 * H * W + in_h0 * W).to(tl.int64) * 16
        x_l1 = tle_raw.call("ascend_copy_gm_to_l1", xb, x_off, 0, C1, in_rows * W, (H - in_rows) * W, 0, out=x_l1)

        for mt in tl.static_range(4):
            m_start = mt * 256
            use_c1 = mt % 2
            l0c_off = use_c1 * 65536
            for ks in tl.static_range(9):
                k_start = ks * 64
                w_off = ks * 4 * N1 * 256
                init_c = 1 if ks == 0 else 0
                if ks % 2 == 0:
                    a0 = tle_raw.call("ascend_load3d_l1_to_l0a", x_l1, 0, 0, in_rows, W, 64, 1, 1, pad_top, pad_bot, 3,
                                      3, 1, 1, 1, 1, m_start, k_start, 256, 64, out=a0)
                    b0 = tle_raw.call("ascend_load2d_l1_to_l0b", w_l1, w_off, 0, 8, 1, 1, out=b0)
                    if use_c1 == 0:
                        c0 = tle_raw.call("ascend_mmad_l0", a0, b0, 0, 0, l0c_off, 256, 64, 32, init_c, out=c0)
                    else:
                        c1 = tle_raw.call("ascend_mmad_l0", a0, b0, 0, 0, l0c_off, 256, 64, 32, init_c, out=c1)
                else:
                    a1 = tle_raw.call("ascend_load3d_l1_to_l0a", x_l1, 0, 32768, in_rows, W, 64, 1, 1, pad_top, pad_bot,
                                      3, 3, 1, 1, 1, 1, m_start, k_start, 256, 64, out=a1)
                    b1 = tle_raw.call("ascend_load2d_l1_to_l0b", w_l1, w_off, 32768, 8, 1, 1, out=b1)
                    if use_c1 == 0:
                        c0 = tle_raw.call("ascend_mmad_l0", a1, b1, 32768, 32768, l0c_off, 256, 64, 32, init_c, out=c0)
                    else:
                        c1 = tle_raw.call("ascend_mmad_l0", a1, b1, 32768, 32768, l0c_off, 256, 64, 32, init_c, out=c1)

            y_base = (b_idx * N1 * H * W + ho0 * W + m_start).to(tl.int64) * 16
            for ni in tl.static_range(N1):
                y_off = y_base + ni * (H * W * 16)
                if use_c1 == 0:
                    done = tle_raw.call("ascend_fixpipe_l0c_to_gm", c0, yb, l0c_off + ni * 16384, y_off, 256, 16, 256,
                                        16, FIXPIPE_RELU_NONE, 1, out=done)
                else:
                    done = tle_raw.call("ascend_fixpipe_l0c_to_gm", c1, yb, l0c_off + ni * 16384, y_off, 256, 16, 256,
                                        16, FIXPIPE_RELU_NONE, 1, out=done)

    r = tl.arange(0, 16)
    db = tl.load(DB + r[:, None] * 16 + r[None, :])
    tl.store(DC + pid * 256 + r[:, None] * 16 + r[None, :], tl.dot(done, db).to(tl.float16))


def test_conv2d_fp16_bf16_fp32():
    _require_c220()
    torch.manual_seed(2026)
    B, CI, H, W, CO, KH, KW, S, P = 4, 32, 18, 18, 32, 5, 5, 2, 1

    for dt, tl_dt, dt_name in ((torch.float16, tl.float16, "FP16"), (torch.bfloat16, tl.bfloat16, "BF16")):
        x = torch.randn(B, CI, H, W, device="npu", dtype=dt)
        w = torch.randn(CO, CI, KH, KW, device="npu", dtype=dt)
        x5 = _pack_x_5hd(x, c0=16)
        wf = _pack_w_fz(w, c0=16, n0=16, transpose_inner=True)
        db = torch.zeros(16, 16, device="npu", dtype=dt)
        dc = torch.empty(B, 16, 16, device="npu", dtype=dt)
        for relu_mode, use_relu, label in (
            (FIXPIPE_RELU_NONE, False, f"Conv2D/{dt_name}"),
            (FIXPIPE_RELU_ENABLE, True, f"Conv2D+ReLU/{dt_name}"),
        ):
            y5 = torch.full((B, CO // 16, 64, 16), float("nan"), device="npu", dtype=dt)
            _conv2d_kernel[(B, )](
                x5,
                wf,
                y5,
                db,
                dc,
                X_LEN=x5.numel(),
                W_LEN=wf.numel(),
                Y_LEN=y5.numel(),
                H=H,
                W=W,
                C1=CI // 16,
                N1=CO // 16,
                KH=KH,
                KW=KW,
                SH=S,
                SW=S,
                PH=P,
                PW=P,
                M_OUT=64,
                X_L1_CAP=16384,
                W_L1_CAP=32768,
                RELU_MODE=relu_mode,
                C0=16,
                TRANSPOSE_W=1,
                DTYPE=tl_dt,
                enable_legacy_insert_load_store_for_mix_cv=True,
            )
            torch.npu.synchronize()
            ref = F.conv2d(x, w, stride=S, padding=P)
            if use_relu:
                ref = F.relu(ref)
            _verify_output(label, _unpack_y_5hd(y5, B, CO, 8, 8), ref, atol=1e-1 if dt == torch.bfloat16 else 5e-2,
                           rtol=2e-2)

    # Full FP32 (HF32 Cube, C0=8)
    x32 = torch.randn(B, CI, H, W, device="npu", dtype=torch.float32)
    w32 = torch.randn(CO, CI, KH, KW, device="npu", dtype=torch.float32)
    x32_5 = _pack_x_5hd(x32, c0=8)
    w32_f = _pack_w_fz(w32, c0=8, n0=16, transpose_inner=False)
    y32_5 = torch.full((B, CO // 16, 64, 16), float("nan"), device="npu", dtype=torch.float32)
    db16 = torch.zeros(16, 16, device="npu", dtype=torch.float16)
    dc32 = torch.empty(B, 16, 16, device="npu", dtype=torch.float16)
    _conv2d_kernel[(B, )](
        x32_5,
        w32_f,
        y32_5,
        db16,
        dc32,
        X_LEN=x32_5.numel(),
        W_LEN=w32_f.numel(),
        Y_LEN=y32_5.numel(),
        H=H,
        W=W,
        C1=CI // 8,
        N1=CO // 16,
        KH=KH,
        KW=KW,
        SH=S,
        SW=S,
        PH=P,
        PW=P,
        M_OUT=64,
        X_L1_CAP=16384,
        W_L1_CAP=32768,
        RELU_MODE=FIXPIPE_RELU_NONE,
        C0=8,
        TRANSPOSE_W=0,
        DTYPE=tl.float32,
        enable_legacy_insert_load_store_for_mix_cv=True,
    )
    torch.npu.synchronize()
    _verify_output("Conv2D/FP32", _unpack_y_5hd(y32_5, B, CO, 8, 8), F.conv2d(x32, w32, stride=S, padding=P))


def test_conv3d_fp16():
    _require_c220()
    torch.manual_seed(2026)
    B3, CI, CO, D3, H3, W3, KD3 = 2, 32, 32, 4, 8, 8, 3
    x3 = torch.randn(B3, CI, D3, H3, W3, device="npu", dtype=torch.float16)
    w3 = torch.randn(CO, CI, KD3, 3, 3, device="npu", dtype=torch.float16)
    x3_5 = x3.permute(0, 2, 1, 3, 4).contiguous().view(B3, D3, CI // 16, 16, H3, W3).permute(0, 1, 2, 4, 5,
                                                                                             3).contiguous()
    w3_f = w3.permute(2, 0, 1, 3, 4).contiguous().view(KD3, CO // 16, 16, CI // 16, 16, 3,
                                                       3).permute(0, 3, 5, 6, 1, 4, 2).contiguous().view(-1)
    D_OUT = D3 - KD3 + 1
    y3_5 = torch.full((B3 * D_OUT, CO // 16, 64, 16), float("nan"), device="npu", dtype=torch.float16)
    db16 = torch.zeros(16, 16, device="npu", dtype=torch.float16)
    dc3 = torch.empty(B3 * D_OUT, 16, 16, device="npu", dtype=torch.float16)
    _conv3d_kernel[(B3 * D_OUT, )](
        x3_5,
        w3_f,
        y3_5,
        db16,
        dc3,
        X_LEN=x3_5.numel(),
        W_LEN=w3_f.numel(),
        Y_LEN=y3_5.numel(),
        D_IN=D3,
        H=H3,
        W=W3,
        C1=CI // 16,
        N1=CO // 16,
        KD=KD3,
        KH=3,
        KW=3,
        M_OUT=64,
        X_L1_CAP=2048,
        W_L1_CAP=16384,
        enable_legacy_insert_load_store_for_mix_cv=True,
    )
    torch.npu.synchronize()
    y3 = y3_5.view(B3, D_OUT, CO // 16, 64, 16).permute(0, 2, 4, 1, 3).contiguous().view(B3, CO, D_OUT, H3, W3)
    _verify_output("Conv3D/FP16", y3, F.conv3d(x3, w3, stride=1, padding=(0, 1, 1)))


def test_gemm_and_fused_mlp():
    _require_c220()
    torch.manual_seed(2026)
    MG, KG, NG = 64, 64, 32
    db16 = torch.zeros(16, 16, device="npu", dtype=torch.float16)
    dc1 = torch.empty(1, 16, 16, device="npu", dtype=torch.float16)

    a_mat = torch.randn(MG, KG, device="npu", dtype=torch.float16)
    b_mat = torch.randn(KG, NG, device="npu", dtype=torch.float16)
    a_zz = _pack_mat_fractal(a_mat, 16, 16)
    b_fz = _pack_mat_fractal(b_mat, 16, 16)

    # FP16 -> FP16 GEMM
    c_nd = torch.full((MG, NG), float("nan"), device="npu", dtype=torch.float16)
    _gemm_kernel[(1, )](a_zz, b_fz, c_nd, db16, dc1, M=MG, K=KG, N=NG, C0=16, TRANSPOSE_B=1, IN_DTYPE=tl.float16,
                        OUT_C0=16, enable_legacy_insert_load_store_for_mix_cv=True)
    torch.npu.synchronize()
    _verify_output("GEMM/FP16", c_nd, torch.matmul(a_mat, b_mat))

    # FP16 -> FP32 Fixpipe NoQuant GEMM
    c_f32 = torch.full((MG, NG), float("nan"), device="npu", dtype=torch.float32)
    _gemm_kernel[(1, )](a_zz, b_fz, c_f32, db16, dc1, M=MG, K=KG, N=NG, C0=16, TRANSPOSE_B=1, IN_DTYPE=tl.float16,
                        OUT_C0=8, enable_legacy_insert_load_store_for_mix_cv=True)
    torch.npu.synchronize()
    _verify_output("GEMM/FP16->FP32", c_f32, torch.matmul(a_mat.float(), b_mat.float()), atol=1e-4, rtol=1e-4,
                   ref_tag="FP32 ref")

    # Full FP32 (HF32, C0=8) GEMM
    MG32, KG32, NG32 = 64, 32, 32
    a32 = torch.randn(MG32, KG32, device="npu", dtype=torch.float32)
    b32 = torch.randn(KG32, NG32, device="npu", dtype=torch.float32)
    a32_zz = _pack_mat_fractal(a32, 16, 8)
    b32_zn = _pack_mat_fractal(b32, 8, 16, transpose_inner=True)
    c32_nd = torch.full((MG32, NG32), float("nan"), device="npu", dtype=torch.float32)
    _gemm_kernel[(1, )](a32_zz, b32_zn, c32_nd, db16, dc1, M=MG32, K=KG32, N=NG32, C0=8, TRANSPOSE_B=0,
                        IN_DTYPE=tl.float32, OUT_C0=8, enable_legacy_insert_load_store_for_mix_cv=True)
    torch.npu.synchronize()
    _verify_output("GEMM/FP32", c32_nd, torch.matmul(a32, b32))

    # 2-Layer On-Chip Fused MLP (L0C -> L1 via fixpipe_l0c_to_l1, FP16 & BF16)
    for dt, tl_dt, dt_name in ((torch.float16, tl.float16, "FP16"), (torch.bfloat16, tl.bfloat16, "BF16")):
        a_mlp = torch.randn(MG, KG, device="npu", dtype=dt)
        b1_mat = torch.randn(KG, 16, device="npu", dtype=dt)
        b2_mat = torch.randn(16, NG, device="npu", dtype=dt)
        a_mlp_zz = _pack_mat_fractal(a_mlp, 16, 16)
        b1_fz = _pack_mat_fractal(b1_mat, 16, 16)
        b2_fz = _pack_mat_fractal(b2_mat, 16, 16)
        c2_nd = torch.full((MG, NG), float("nan"), device="npu", dtype=dt)
        db_mlp = torch.zeros(16, 16, device="npu", dtype=dt)
        dc_mlp = torch.empty(1, 16, 16, device="npu", dtype=dt)
        _fused_2layer_mlp_kernel[(1, )](a_mlp_zz, b1_fz, b2_fz, c2_nd, db_mlp, dc_mlp, M=MG, K=KG, N_OUT=NG,
                                        DTYPE=tl_dt, enable_legacy_insert_load_store_for_mix_cv=True)
        torch.npu.synchronize()
        _verify_output(f"Fused2MLP/{dt_name}", c2_nd, torch.matmul(F.relu(torch.matmul(a_mlp, b1_mat)), b2_mat),
                       atol=2e-1 if dt == torch.bfloat16 else 1e-1, rtol=3e-2)


def test_conv2d_backward_dw():
    _require_c220()
    torch.manual_seed(2026)
    for dt, tl_dt, dt_name in ((torch.float16, tl.float16, "FP16"), (torch.bfloat16, tl.bfloat16, "BF16")):
        db = torch.zeros(16, 16, device="npu", dtype=dt)
        dc = torch.empty(1, 16, 16, device="npu", dtype=dt)
        xb_dw = torch.randn(1, 16, 8, 8, device="npu", dtype=dt)
        dy_dw = torch.randn(1, 16, 8, 8, device="npu", dtype=dt)
        dy_zz = dy_dw.view(1, 16, 4, 16).permute(0, 2, 1, 3).contiguous()
        x5_dw = _pack_x_5hd(xb_dw, c0=16)
        dw_nd = torch.full((16, 144), float("nan"), device="npu", dtype=dt)
        _conv2d_dw_kernel[(1, )](dy_zz, x5_dw, dw_nd, db, dc, H=8, W=8, C1=1, CO=16, KH=3, KW=3, PH=1, PW=1,
                                 DTYPE=tl_dt, enable_legacy_insert_load_store_for_mix_cv=True)
        torch.npu.synchronize()
        w_req = torch.zeros(16, 16, 3, 3, device="npu", dtype=dt, requires_grad=True)
        ref_dw = torch.autograd.grad((F.conv2d(xb_dw, w_req, stride=1, padding=1) * dy_dw).sum(), w_req)[0]
        dw_got = dw_nd.view(16, 1, 3, 3, 16).permute(0, 1, 4, 2, 3).contiguous().view(16, 16, 3, 3)
        _verify_output(f"Conv2D_dW/{dt_name}", dw_got, ref_dw, atol=1e-1 if dt == torch.bfloat16 else 5e-2, rtol=2e-2)


def bench_core1_pingpong():
    aic = triton.runtime.driver.active.utils.get_device_properties(0)["num_aicore"]
    db16 = torch.zeros(16, 16, device="npu", dtype=torch.float16)
    xc1 = torch.randn(32, 64, 128, 128, device="npu", dtype=torch.float16)
    wc1 = torch.randn(32, 64, 3, 3, device="npu", dtype=torch.float16)
    x5c1 = _pack_x_5hd(xc1, c0=16)
    wfc1 = _pack_w_fz(wc1, c0=16, n0=16, transpose_inner=True)
    y5c1 = torch.empty((32, 2, 128 * 128, 16), device="npu", dtype=torch.float16)
    dcc1 = torch.empty(aic, 16, 16, device="npu", dtype=torch.float16)

    def run_c1():
        _core1_th8_pingpong_kernel[(aic, )](x5c1, wfc1, y5c1, db16, dcc1,
                                            enable_legacy_insert_load_store_for_mix_cv=True)

    refc1 = F.conv2d(xc1, wc1, stride=1, padding=1)
    y5c1.fill_(float("nan"))
    run_c1()
    torch.npu.synchronize()
    yc1 = _unpack_y_5hd(y5c1, 32, 32, 128, 128)
    err_c1 = (yc1.float() - refc1.float()).abs().max().item()
    cube_us = _bench_graph_us(run_c1)
    nat_us = _bench_graph_us(lambda: F.conv2d(xc1, wc1, stride=1, padding=1))
    print(f"[perf/Core1 FP16 TH=8 PingPong] err_npu={err_c1:.2e} | cube(G)={cube_us:6.2f} us | nat(G)={nat_us:6.2f} us")
    torch.testing.assert_close(yc1.float(), refc1.float(), atol=5e-2, rtol=1e-2)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify registered atomic Ascend Cube/Load3D TLE ops")
    parser.add_argument("--bench-core1", action="store_true", help="Also run Core1 FP16 ping-pong benchmark")
    args = parser.parse_args()
    test_conv2d_fp16_bf16_fp32()
    test_conv3d_fp16()
    test_gemm_and_fused_mlp()
    test_conv2d_backward_dw()
    print("\nALL 8 REGISTERED ATOMIC PRIMITIVES (FP16 + BF16 + FP32) PASSED!")
    if args.bench_core1:
        bench_core1_pingpong()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
