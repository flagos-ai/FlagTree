# Copyright 2026- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests and micro-benchmark for dav-c220 native Cube and FP8 decode custom ops."""

import struct
import sys

import numpy as np
import torch
import torch_npu  # noqa: F401
import triton
import triton.experimental.tle as tle
import triton.experimental.tle.language.raw as tle_raw
import triton.language as tl
import triton.language.extra.cann.extension as al
from triton.experimental.tle.language.dsa.ascend.custom_ops import (
    QUANT_MODE_DEQF16,
    QUANT_MODE_F322BF16,
    QUANT_MODE_NO_QUANT,
)

TILE_PIPE_M = tl.constexpr(0)
TILE_PIPE_MTE1 = tl.constexpr(2)
TILE_PIPE_MTE2 = tl.constexpr(3)
TILE_PIPE_FIX = tl.constexpr(5)
DEVICE = "npu"


def _encode_deq_scalar(scale: float) -> int:
    return struct.unpack("I", struct.pack("f", float(scale)))[0] & 0xFFFFE000


def _eff_scale(bits: int) -> float:
    return struct.unpack("f", struct.pack("I", bits))[0]


@triton.jit
def _stage_and_mmad(a_l1, b_l1, c_l0, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, K_CHUNK: tl.constexpr,
                    IS_BF16: tl.constexpr):
    K_ELEMS: tl.constexpr = 16 if IS_BF16 else 32
    IN_DTYPE: tl.constexpr = tl.bfloat16 if IS_BF16 else tl.int8
    K_STEPS: tl.constexpr = K // K_CHUNK
    K_FRACTS: tl.constexpr = K_CHUNK // K_ELEMS
    a_r = tle.dsa.to_tensor(a_l1, writable=False)
    b_r = tle.dsa.to_tensor(b_l1, writable=False)
    for step in tl.static_range(0, K_STEPS):
        l0_off = (step & 1) * 32768
        if step >= 2:
            tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, step & 1)
        k_blk = step * K_FRACTS
        for m_blk in tl.static_range(0, M // 16):
            tle_raw.call("ascend_load_data_l12l0a", l0_off + m_blk * K_FRACTS * 512, a_r,
                         k_blk * (M // 16) + m_blk, 0, M // 16, False, K_FRACTS, 0, 0)
        for kb in tl.static_range(0, K_FRACTS):
            tle_raw.call("ascend_load_data_l12l0b", l0_off + kb * (N // 16) * 512, b_r, (k_blk + kb) * (N // 16), 0, 1,
                         False, N // 16, 0, 0)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, step & 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, step & 1)
        c_in = tle.dsa.to_tensor(c_l0, writable=True)
        c_t = tle_raw.call("ascend_mmad", l0_off, l0_off, M, N, K_CHUNK, False, 0, False, False, False, 0, False, False,
                           step == 0, in_dtype=IN_DTYPE, out=c_in)
        tle.dsa.to_buffer(c_t, bind_buffer=c_l0)
        if K_STEPS >= 2:
            tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, step & 1)
    if K_STEPS >= 2:
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 1)


@triton.jit
def _cube_gemm_kernel(A_ptr, B_ptr, C_ptr, DEQ_BITS: tl.uint64, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                      K_CHUNK: tl.constexpr, DST_STRIDE: tl.constexpr, QUANT_MODE: tl.constexpr, RELU_EN: tl.constexpr,
                      IS_BF16: tl.constexpr):
    IN_TY: tl.constexpr = tl.bfloat16 if IS_BF16 else tl.int8
    ACC_TY: tl.constexpr = tl.float32 if IS_BF16 else tl.int32
    C0: tl.constexpr = 16 if IS_BF16 else 32
    a_l1 = tle.dsa.alloc([K // C0, M, C0], IN_TY, tle.dsa.ascend.L1)
    b_l1 = tle.dsa.alloc([K // C0, N, C0], IN_TY, tle.dsa.ascend.L1)
    c_l0 = tle.dsa.alloc([M, N], ACC_TY, tle.dsa.ascend.L0C)
    tle.dsa.ascend.nd2nz(A_ptr, a_l1, M, K)
    tle.dsa.ascend.nd2nz(B_ptr, b_l1, N, K)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    _stage_and_mmad(a_l1, b_l1, c_l0, M, N, K, K_CHUNK, IS_BF16)
    tle_raw.call("ascend_fixpipe_l0c2gm", C_ptr, tle.dsa.to_tensor(c_l0, writable=False), N, M, M, DST_STRIDE,
                 QUANT_MODE, DEQ_BITS, 1, 0, 0, RELU_EN, 0, False)
    tle.dsa.tile_pipe_barrier(TILE_PIPE_FIX)


@triton.jit
def _cube_block_ptr_gemm_kernel(A_ptr, B_ptr, C_ptr, A_ROWS: tl.constexpr, B_ROWS: tl.constexpr, C_ROWS: tl.constexpr,
                                TOTAL_K: tl.constexpr, C_STRIDE: tl.constexpr, A_OFF_M: tl.constexpr,
                                B_OFF_N: tl.constexpr, K_OFF: tl.constexpr, C_OFF_M: tl.constexpr,
                                C_OFF_N: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    a_bp = tl.make_block_ptr(A_ptr, (A_ROWS, TOTAL_K), (TOTAL_K, 1), (A_OFF_M, K_OFF), (M, K), (1, 0))
    b_bp = tl.make_block_ptr(B_ptr, (B_ROWS, TOTAL_K), (TOTAL_K, 1), (B_OFF_N, K_OFF), (N, K), (1, 0))
    c_bp = tl.make_block_ptr(C_ptr, (C_ROWS, C_STRIDE), (C_STRIDE, 1), (C_OFF_M, C_OFF_N), (M, N), (1, 0))
    a_l1 = tle.dsa.alloc([K // 32, M // 16, 16, 32], tl.int8, tle.dsa.ascend.L1)
    b_l1 = tle.dsa.alloc([K // 32, N // 16, 16, 32], tl.int8, tle.dsa.ascend.L1)
    c_l0 = tle.dsa.alloc([M, N], tl.int32, tle.dsa.ascend.L0C)
    tle.dsa.ascend.nd2nz(a_bp, a_l1, M, K, src_stride=TOTAL_K)
    tle.dsa.ascend.nd2nz(b_bp, b_l1, N, K, src_stride=TOTAL_K)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    _stage_and_mmad(a_l1, b_l1, c_l0, M, N, K, K, False)
    tle_raw.call("ascend_fixpipe_l0c2gm", c_bp, tle.dsa.to_tensor(c_l0, writable=False), N, M, M, C_STRIDE,
                 QUANT_MODE_NO_QUANT, 0, 1, 0, 0, False, 0, False)
    tle.dsa.tile_pipe_barrier(TILE_PIPE_FIX)


@triton.jit
def _cube_dynamic_nd2nz_gemm_kernel(A_ptr, B_ptr, C_ptr, ACTUAL_M, A_STRIDE, M: tl.constexpr, N: tl.constexpr,
                                    K: tl.constexpr):
    a_l1 = tle.dsa.alloc([K // 32, M // 16, 16, 32], tl.int8, tle.dsa.ascend.L1)
    b_l1 = tle.dsa.alloc([K // 32, N // 16, 16, 32], tl.int8, tle.dsa.ascend.L1)
    c_l0 = tle.dsa.alloc([M, N], tl.int32, tle.dsa.ascend.L0C)
    tle.dsa.ascend.nd2nz(A_ptr, a_l1, ACTUAL_M, K, src_stride=A_STRIDE)
    tle.dsa.ascend.nd2nz(B_ptr, b_l1, N, K)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    _stage_and_mmad(a_l1, b_l1, c_l0, M, N, K, K, False)
    tle_raw.call("ascend_fixpipe_l0c2gm", C_ptr, tle.dsa.to_tensor(c_l0, writable=False), N, ACTUAL_M, M, N,
                 QUANT_MODE_NO_QUANT, 0, 1, 0, 0, False, 0, False)
    tle.dsa.tile_pipe_barrier(TILE_PIPE_FIX)


@triton.jit
def _copy_paged_v_into_l1(V_pages_ptr, PageIds_ptr, v_l1, K: tl.constexpr, N: tl.constexpr, PAGE_SIZE: tl.constexpr):
    for pg in range(0, K // PAGE_SIZE):
        pid = tl.load(PageIds_ptr + pg).to(tl.int64)
        v_sub = tle.dsa.subview(v_l1, [0, pg * PAGE_SIZE, 0], [N // 32, PAGE_SIZE, 32], [1, 1, 1])
        tle.dsa.ascend.nd2nz(V_pages_ptr + pid * (PAGE_SIZE * N), v_sub, PAGE_SIZE, N)


@triton.jit
def _cube_paged_pv_transpose_kernel(P_ptr, V_pages_ptr, PageIds_ptr, Out_ptr, DEQ_BITS: tl.uint64, M: tl.constexpr,
                                    K: tl.constexpr, N: tl.constexpr, PAGE_SIZE: tl.constexpr):
    p_l1 = tle.dsa.alloc([K // 32, M, 32], tl.int8, tle.dsa.ascend.L1)
    v_l1 = tle.dsa.alloc([N // 32, K, 32], tl.int8, tle.dsa.ascend.L1)
    c_l0 = tle.dsa.alloc([M, 128], tl.int32, tle.dsa.ascend.L0C)
    tle.dsa.ascend.nd2nz(P_ptr, p_l1, M, K)
    _copy_paged_v_into_l1(V_pages_ptr, PageIds_ptr, v_l1, K, N, PAGE_SIZE)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    p_r = tle.dsa.to_tensor(p_l1, writable=False)
    v_r = tle.dsa.to_tensor(v_l1, writable=False)
    k_blks: tl.constexpr = K // 32
    for m_blk in tl.static_range(0, M // 16):
        tle_raw.call("ascend_load_data_l12l0a", m_blk * k_blks * 512, p_r, m_blk, 0, M // 16, False, k_blks, 0, 0)
    for nt in range(0, N // 128):
        if nt > 0:
            tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
        for kb in tl.static_range(0, k_blks):
            tle_raw.call("ascend_load_data_l12l0b_transpose", kb * 8 * 512, v_r, (nt * 4 * k_blks + kb).to(tl.uint16),
                         4, k_blks, 1, 0, 0)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 0)
        # Omit in_dtype here to also exercise out-dtype inference (int32 -> int8).
        c_t = tle_raw.call("ascend_mmad", 0, 0, M, 128, K, False, 0, False, False, False, 0, False, False, True,
                           out=tle.dsa.to_tensor(c_l0, writable=True))
        tle.dsa.to_buffer(c_t, bind_buffer=c_l0)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
        tle_raw.call("ascend_fixpipe_l0c2gm", Out_ptr + nt * 128, tle.dsa.to_tensor(c_l0, writable=False), 128, M, M, N,
                     QUANT_MODE_DEQF16, DEQ_BITS, 1, 0, 0, False, 0, False)
    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_pipe_barrier(TILE_PIPE_FIX)


@triton.jit
def _mix_cv_cube_and_vector_kernel(A_ptr, B_ptr, Workspace_ptr, Out_ptr, DEQ_BITS: tl.uint64, M: tl.constexpr,
                                   N: tl.constexpr, K: tl.constexpr):
    with al.scope(core_mode="cube"):
        a_l1 = tle.dsa.alloc([K // 32, M, 32], tl.int8, tle.dsa.ascend.L1)
        b_l1 = tle.dsa.alloc([K // 32, N, 32], tl.int8, tle.dsa.ascend.L1)
        c_l0 = tle.dsa.alloc([M, N], tl.int32, tle.dsa.ascend.L0C)
        tle.dsa.ascend.nd2nz(A_ptr, a_l1, M, K)
        tle.dsa.ascend.nd2nz(B_ptr, b_l1, N, K)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        _stage_and_mmad(a_l1, b_l1, c_l0, M, N, K, K, False)
        tle_raw.call("ascend_fixpipe_l0c2gm", Workspace_ptr, tle.dsa.to_tensor(c_l0, writable=False), N, M, M, N,
                     QUANT_MODE_DEQF16, DEQ_BITS, 1, 0, 0, False, 0, False)
        tle.dsa.ascend.sync_block_set("cube", "vector", 0)
    with al.scope(core_mode="vector"):
        tle.dsa.ascend.sync_block_wait("cube", "vector", 0)
        half_m: tl.constexpr = M // 2
        rm = tle.dsa.ascend.sub_vec_id() * half_m + tl.arange(0, half_m)[:, None]
        rn = tl.arange(0, N)[None, :]
        vals = tl.load(Workspace_ptr + rm * N + rn)
        tl.store(Out_ptr + rm * N + rn, vals.to(tl.float32) * 0.5 + 1.0)


@triton.jit
def _fixpipe_pipelined_nd_and_deq_kernel(A_ptr, B_ptr, Scales_ptr, Out_nd_ptr, Out_deq_ptr):
    a_l1 = tle.dsa.alloc([4, 128, 32], tl.int8, tle.dsa.ascend.L1)
    b_l1 = tle.dsa.alloc([4, 64, 32], tl.int8, tle.dsa.ascend.L1)
    c0 = tle.dsa.alloc([128, 64], tl.int32, tle.dsa.ascend.L0C)
    tle.dsa.ascend.nd2nz(A_ptr, a_l1, 128, 128)
    tle.dsa.ascend.nd2nz(B_ptr, b_l1, 64, 128)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    _stage_and_mmad(a_l1, b_l1, c0, 128, 64, 128, 128, False)
    cf = tle.dsa.to_tensor(c0, writable=False)
    for it in range(8):
        base = Out_nd_ptr + it.to(tl.int64) * 3 * 4096
        tle_raw.call("ascend_fixpipe_l0c2gm", base, cf, 64, 64, 128, 64, QUANT_MODE_NO_QUANT, 0, 2, 4, 4096, False, 0,
                     False)
        tle_raw.call("ascend_fixpipe_l0c2gm", base + 2 * 4096, cf, 64, 64, 128, 64, QUANT_MODE_NO_QUANT, 0, 1, 0, 0,
                     False, 0, False)
    for it in range(16):
        sc = tl.load(Scales_ptr + it).to(tl.uint64)
        tle_raw.call("ascend_fixpipe_l0c2gm", Out_deq_ptr + it.to(tl.int64) * 8192, cf, 64, 128, 128, 64,
                     QUANT_MODE_DEQF16, sc, 1, 0, 0, False, 0, False)
    tle.dsa.tile_pipe_barrier(TILE_PIPE_FIX)


def test_cube_s8_gemm_and_fixpipe_modes():
    gen = torch.Generator().manual_seed(202612)
    a = torch.randint(-64, 64, (64, 512), dtype=torch.int8, generator=gen)
    b = torch.randint(-64, 64, (128, 512), dtype=torch.int8, generator=gen)
    ref_i32 = a.numpy().astype(np.int32) @ b.numpy().astype(np.int32).T
    a_npu, b_npu = a.to(DEVICE), b.to(DEVICE)

    out_i32 = torch.full((64, 144), 777, dtype=torch.int32, device=DEVICE)
    _cube_gemm_kernel[(1, )](a_npu, b_npu, out_i32, 0, 64, 128, 512, 128, 144, QUANT_MODE_NO_QUANT, False, False,
                             num_warps=1, enable_legacy_insert_load_store_for_mix_cv=True)
    actual_i32 = out_i32.cpu().numpy()
    np.testing.assert_array_equal(actual_i32[:, :128], ref_i32)
    np.testing.assert_array_equal(actual_i32[:, 128:], 777)

    for scale, relu in ((1.0 / 512.0, False), (-1.0 / 512.0, True), (0.0, False), (1.0 / 1024.0, True)):
        bits = _encode_deq_scalar(scale)
        expected = np.maximum(ref_i32.astype(np.float32), 0.0) if relu else ref_i32.astype(np.float32)
        expected = (expected * _eff_scale(bits)).astype(np.float16)
        out_f16 = torch.full((64, 144), 123.0, dtype=torch.float16, device=DEVICE)
        _cube_gemm_kernel[(1, )](a_npu, b_npu, out_f16, bits, 64, 128, 512, 128, 144, QUANT_MODE_DEQF16, relu, False,
                                 num_warps=1, enable_legacy_insert_load_store_for_mix_cv=True)
        actual_f16 = out_f16.cpu().numpy()
        np.testing.assert_array_equal(actual_f16[:, :128], expected)
        np.testing.assert_array_equal(actual_f16[:, 128:], np.float16(123.0))


def test_cube_block_ptr_gm_abi():
    gen = torch.Generator().manual_seed(202617)
    a = torch.randint(-64, 64, (96, 192), dtype=torch.int8, generator=gen)
    b = torch.randint(-64, 64, (144, 192), dtype=torch.int8, generator=gen)
    ref = a[32:96, 64:192].numpy().astype(np.int32) @ b[16:144, 64:192].numpy().astype(np.int32).T
    out = torch.full((96, 192), -555, dtype=torch.int32, device=DEVICE)
    _cube_block_ptr_gemm_kernel[(1, )](a.to(DEVICE), b.to(DEVICE), out, 96, 144, 96, 192, 192, 32, 16, 64, 16, 32, 64,
                                       128, 128, num_warps=1, enable_legacy_insert_load_store_for_mix_cv=True)
    actual = out.cpu().numpy()
    np.testing.assert_array_equal(actual[16:80, 32:160], ref)
    mask = np.ones_like(actual, dtype=bool)
    mask[16:80, 32:160] = False
    np.testing.assert_array_equal(actual[mask], -555)


def test_cube_dynamic_nd2nz_rows_and_stride():
    gen = torch.Generator().manual_seed(202620)
    actual_m, stride_a = 37, 192
    a = torch.randint(-64, 64, (actual_m, stride_a), dtype=torch.int8, generator=gen)
    b = torch.randint(-64, 64, (128, 128), dtype=torch.int8, generator=gen)
    ref = a[:, :128].numpy().astype(np.int32) @ b.numpy().astype(np.int32).T
    out = torch.full((64, 128), -999, dtype=torch.int32, device=DEVICE)
    kernel = _cube_dynamic_nd2nz_gemm_kernel[(1, )](a.to(DEVICE), b.to(DEVICE), out, actual_m, stride_a, 64, 128, 128,
                                                    num_warps=1, enable_legacy_insert_load_store_for_mix_cv=True)
    ir = kernel.asm["ttadapter"]
    assert "hivm.hir.nd2nz" in ir
    assert "data_copy_gm2l1_nd2nz" not in ir
    actual = out.cpu().numpy()
    np.testing.assert_array_equal(actual[:actual_m], ref)
    np.testing.assert_array_equal(actual[actual_m:], -999)


def test_cube_bf16_gemm_and_fixpipe():
    gen = torch.Generator().manual_seed(202613)
    a = torch.randn((64, 64), dtype=torch.bfloat16, generator=gen) * 0.5
    b = torch.randn((128, 64), dtype=torch.bfloat16, generator=gen) * 0.5
    out = torch.empty((64, 128), dtype=torch.float32, device=DEVICE)
    _cube_gemm_kernel[(1, )](a.to(DEVICE), b.to(DEVICE), out, 0, 64, 128, 64, 64, 128, QUANT_MODE_NO_QUANT, False, True,
                             num_warps=1, enable_legacy_insert_load_store_for_mix_cv=True)
    torch.testing.assert_close(out.cpu(), a.float() @ b.float().T, rtol=1e-2, atol=1e-4)

    # Dyadic inputs make FP32 sums exact so Fixpipe F322BF16 rounding matches PyTorch.
    a_exact = (torch.randint(-31, 32, (64, 64), generator=gen) / 32).bfloat16()
    b_exact = (torch.randint(-31, 32, (128, 64), generator=gen) / 32).bfloat16()
    out_bf16 = torch.full((64, 144), 7.5, dtype=torch.bfloat16, device=DEVICE)
    kernel = _cube_gemm_kernel[(1, )](a_exact.to(DEVICE), b_exact.to(DEVICE), out_bf16, 0, 64, 128, 64, 64, 144,
                                      QUANT_MODE_F322BF16, False, True, num_warps=1,
                                      enable_legacy_insert_load_store_for_mix_cv=True)
    assert "custom_fixpipe_l0c2gm_f32_to_bf16_" in kernel.asm["ttadapter"]
    actual_bf16 = out_bf16.cpu()
    expected_bf16 = (a_exact.float() @ b_exact.float().T).bfloat16()
    torch.testing.assert_close(actual_bf16[:, :128], expected_bf16, rtol=0, atol=0)
    assert torch.all(actual_bf16[:, 128:] == torch.tensor(7.5, dtype=torch.bfloat16))


def test_cube_paged_pv_transpose():
    gen = torch.Generator().manual_seed(202614)
    p = torch.randint(0, 128, (64, 128), dtype=torch.int8, generator=gen)
    v_pages = torch.randint(-64, 64, (8, 64, 512), dtype=torch.int8, generator=gen)
    page_ids = torch.tensor([5, 2], dtype=torch.int32)
    bits = _encode_deq_scalar(1.0 / 2048.0)
    v_cat = torch.cat([v_pages[5], v_pages[2]], dim=0)
    expected = ((p.numpy().astype(np.int32) @ v_cat.numpy().astype(np.int32)).astype(np.float32) *
                _eff_scale(bits)).astype(np.float16)
    out = torch.empty((64, 512), dtype=torch.float16, device=DEVICE)
    _cube_paged_pv_transpose_kernel[(1, )](p.to(DEVICE), v_pages.to(DEVICE), page_ids.to(DEVICE), out, bits, 64, 128,
                                           512, 64, num_warps=1, enable_legacy_insert_load_store_for_mix_cv=True)
    np.testing.assert_array_equal(out.cpu().numpy(), expected)


def test_mix_cv_cube_and_vector():
    gen = torch.Generator().manual_seed(202615)
    a = torch.randint(-64, 64, (64, 128), dtype=torch.int8, generator=gen)
    b = torch.randint(-64, 64, (128, 128), dtype=torch.int8, generator=gen)
    bits = _encode_deq_scalar(1.0 / 128.0)
    fp16_ref = ((a.numpy().astype(np.int32) @ b.numpy().astype(np.int32).T).astype(np.float32) *
                _eff_scale(bits)).astype(np.float16)
    ws = torch.empty((64, 128), dtype=torch.float16, device=DEVICE)
    out = torch.empty((64, 128), dtype=torch.float32, device=DEVICE)
    _mix_cv_cube_and_vector_kernel[(1, )](a.to(DEVICE), b.to(DEVICE), ws, out, bits, 64, 128, 128, num_warps=1,
                                          enable_auto_bind_sub_block=False, disable_auto_inject_block_sync=True,
                                          enable_legacy_insert_load_store_for_mix_cv=True, multibuffer=False)
    np.testing.assert_array_equal(out.cpu().numpy(), fp16_ref.astype(np.float32) * np.float32(0.5) + np.float32(1.0))


def test_fixpipe_back_to_back_pipelined():
    gen = torch.Generator().manual_seed(202616)
    a = torch.randint(-32, 32, (128, 128), dtype=torch.int8, generator=gen)
    b = torch.randint(-32, 32, (64, 128), dtype=torch.int8, generator=gen)
    ref_full = a.numpy().astype(np.int32) @ b.numpy().astype(np.int32).T
    scale_bits = [_encode_deq_scalar(((-1)**i) * (2.0**(-(i % 6) - 4))) for i in range(16)]
    out_nd = torch.full((8 * 3 * 4096 + 4096, ), -777, dtype=torch.int32, device=DEVICE)
    out_deq = torch.empty((16, 128, 64), dtype=torch.float16, device=DEVICE)
    _fixpipe_pipelined_nd_and_deq_kernel[(1, )](a.to(DEVICE), b.to(DEVICE),
                                                torch.tensor(scale_bits, dtype=torch.int64,
                                                             device=DEVICE), out_nd, out_deq, num_warps=1,
                                                enable_auto_bind_sub_block=False, disable_auto_inject_block_sync=True,
                                                enable_legacy_insert_load_store_for_mix_cv=True, multibuffer=False)
    nd_cpu, deq_cpu = out_nd.cpu().numpy(), out_deq.cpu().numpy()
    for it in range(8):
        base = it * 3 * 4096
        np.testing.assert_array_equal(nd_cpu[base:base + 4096].reshape(64, 64), ref_full[:64])
        np.testing.assert_array_equal(nd_cpu[base + 4096:base + 8192].reshape(64, 64), ref_full[64:])
        np.testing.assert_array_equal(nd_cpu[base + 8192:base + 12288].reshape(64, 64), ref_full[:64])
    np.testing.assert_array_equal(nd_cpu[8 * 3 * 4096:], -777)
    for it, bits in enumerate(scale_bits):
        np.testing.assert_array_equal(deq_cpu[it], (ref_full.astype(np.float32) * _eff_scale(bits)).astype(np.float16))


def _init(op_cls, *args, **kwargs):
    op = op_cls.__new__(op_cls)
    op.arg_type = {}
    op.__init__(*args, **kwargs)
    return op


def _assert_raises(match, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except AssertionError as exc:
        assert match in str(exc), f"Expected {match!r} in AssertionError({exc!r})"
    else:
        raise AssertionError(f"Expected AssertionError matching {match!r}")


def test_cube_custom_op_validation():
    import pytest
    from triton.experimental.tle.language.dsa.ascend.custom_ops.registry import (
        dequant_e4m3_ue8m0_rows,
        fixpipe_l0c2gm,
        load_data_l12l0a,
        load_data_l12l0b_transpose,
        mmad,
    )
    from triton.experimental.tle.language.dsa.types import buffer as tle_buffer, buffer_type as tle_buffer_type

    class _FakeTensor:

        def __init__(self, shape, dtype):
            self.shape, self.dtype = shape, dtype
            self.type = tl.block_type(dtype, list(shape)) if shape else dtype

    class _FakePtr:

        def __init__(self, elem_dtype, block_shape=None):
            pointee = tl.block_type(elem_dtype, list(block_shape)) if block_shape is not None else elem_dtype
            self.type = tl.pointer_type(pointee)
            self.dtype, self.shape = self.type, ()

    assert fixpipe_l0c2gm.pipe == al.PIPE.PIPE_FIX
    assert mmad.pipe == al.PIPE.PIPE_M
    assert mmad.non_operand_args == ("in_dtype", )

    t_i8, t_i32 = _FakeTensor((16, 32), tl.int8), _FakeTensor((16, 16), tl.int32)
    t_bf16 = _FakeTensor((16, 16), tl.bfloat16)
    op_fp1 = _init(fixpipe_l0c2gm, _FakePtr(tl.float16), _FakeTensor((2, 16, 16), tl.int32), 32, 16, 16, 32,
                   int(QUANT_MODE_DEQF16.value), 0, 1, 0, 0, False, 0, False)
    assert op_fp1.symbol == "custom_fixpipe_l0c2gm_s32_deqf16_d1_s3" and op_fp1.arg_type["deqScalar"] == tl.uint64
    op_fp2 = _init(fixpipe_l0c2gm, _FakePtr(tl.int32, (16, 32)), _FakeTensor((16, 32), tl.int32), 32, 16, 16, 32,
                   int(QUANT_MODE_NO_QUANT.value), 0, 1, 0, 0, False, 0, False)
    assert op_fp2.symbol == "custom_fixpipe_l0c2gm_s32_noquant_d2_s2"
    op_fp3 = _init(fixpipe_l0c2gm, _FakePtr(tl.bfloat16, (64, 128)), _FakeTensor((8, 4, 16, 16), tl.float32), 128, 64,
                   64, 128, int(QUANT_MODE_F322BF16.value), 0, 1, 0, 0, False, 0, False)
    assert op_fp3.symbol == "custom_fixpipe_l0c2gm_f32_to_bf16_d2_s4"
    op_mm_bf = _init(mmad, 0, 0, 64, 128, 64, False, 0, False, False, False, 0, False, False, True,
                     in_dtype=tl.bfloat16, out=_FakeTensor((8, 4, 16, 16), tl.float32))
    assert op_mm_bf.symbol == "custom_mmad_bf16_r4"
    op_mm_s8 = _init(mmad, 0, 0, 16, 16, 32, False, 0, False, False, False, 0, False, False, True, in_dtype=tl.int8,
                     out=t_i32)
    assert op_mm_s8.symbol == "custom_mmad_s8_r2"
    op_mm_inferred = _init(mmad, 0, 0, 16, 16, 32, False, 0, False, False, False, 0, False, False, True, out=t_i32)
    assert op_mm_inferred.symbol == "custom_mmad_s8_r2"

    pool = _FakePtr(tl.int64, (64, 1))
    table = _FakePtr(tl.int32, (1, 1))
    dst_bf16 = _FakePtr(tl.bfloat16, (64, 512))
    scratch = _FakeTensor((64, 832), tl.bfloat16)
    op_dq = _init(dequant_e4m3_ue8m0_rows, pool, pool, table, table, table, 0, 0, 128, 128, 4, 4, 512, 0, 74752, 576,
                  73728, 128, dst_bf16, scratch)
    assert op_dq.symbol == "custom_dequant_e4m3_ue8m0_rows_bf16"
    with pytest.raises(ValueError, match="scale_offset"):
        _init(dequant_e4m3_ue8m0_rows, pool, pool, table, table, table, 0, 0, 128, 128, 4, 4, 512, 0, 74752, 576, 1024,
              128, dst_bf16, scratch)
    with pytest.raises(ValueError, match="576 bytes"):
        _init(dequant_e4m3_ue8m0_rows, pool, pool, table, table, table, 0, 0, 128, 128, 4, 4, 512, 0, 74752, 512, 73728,
              128, dst_bf16, scratch)
    with pytest.raises(ValueError, match="192 KiB"):
        _init(dequant_e4m3_ue8m0_rows, pool, pool, table, table, table, 0, 0, 128, 128, 4, 4, 512, 0, 74752, 576, 73728,
              128, _FakePtr(tl.bfloat16, (128, 512)), _FakeTensor((128, 832), tl.bfloat16))

    # Validate native `tle.dsa.ascend.nd2nz` argument checks without needing a full compile.
    l1_3d = tle_buffer(None, tle_buffer_type(tl.int8, [4, 64, 32], tle.dsa.ascend.L1))
    ub_3d = tle_buffer(None, tle_buffer_type(tl.int8, [4, 64, 32], tle.dsa.ascend.UB))
    l1_2d = tle_buffer(None, tle_buffer_type(tl.int8, [64, 128], tle.dsa.ascend.L1))
    l1_bad_m = tle_buffer(None, tle_buffer_type(tl.int8, [4, 24, 32], tle.dsa.ascend.L1))
    with pytest.raises(TypeError, match="GM pointer"):
        tle.dsa.ascend.nd2nz(0, l1_3d, 64, 128, _semantic=object())
    with pytest.raises(ValueError, match="L1 address space"):
        tle.dsa.ascend.nd2nz(_FakePtr(tl.int8), ub_3d, 64, 128, _semantic=object())
    with pytest.raises(ValueError, match="3D or 4D"):
        tle.dsa.ascend.nd2nz(_FakePtr(tl.int8), l1_2d, 64, 128, _semantic=object())
    with pytest.raises(ValueError, match="m_alloc % 16"):
        tle.dsa.ascend.nd2nz(_FakePtr(tl.int8), l1_bad_m, 16, 128, _semantic=object())
    with pytest.raises(ValueError, match="to match dst dtype"):
        tle.dsa.ascend.nd2nz(_FakePtr(tl.bfloat16), l1_3d, 64, 128, _semantic=object())
    with pytest.raises(ValueError, match="exceeds dst capacity"):
        tle.dsa.ascend.nd2nz(_FakePtr(tl.int8), l1_3d, 80, 128, _semantic=object())

    neg_cases = [
        ("compile-time addrMode=0", load_data_l12l0a, (0, t_i8, 0, 0, 1, False, 1, 0, 1), {}),
        ("compile-time addrMode=0", load_data_l12l0a, (0, t_i8, 0, 0, 1, False, 1, 0, _FakeTensor((), tl.uint8)), {}),
        ("does not support dtype", load_data_l12l0a, (0, _FakeTensor((16, 32),
                                                                     tl.float16), 0, 0, 1, False, 1, 0, 0), {}),
        ("does not support dtype", load_data_l12l0b_transpose, (0, t_bf16, 0, 1, 1, 0, 0, 0), {}),
        ("structured sparsity", mmad, (0, 0, 16, 16, 32, False, 0, True, False, False, 0, False, False, True),
         {"in_dtype": tl.int8, "out": t_i32}),
        ("compile-time fmOffset=0", mmad, (0, 0, 16, 16, 32, False, _FakeTensor(
            (), tl.int32), False, False, False, 0, False, False, True), {"in_dtype": tl.int8, "out": t_i32}),
        ("does not support in_dtype", mmad, (0, 0, 16, 16, 32, False, 0, False, False, False, 0, False, False, True),
         {"in_dtype": tl.float16, "out": t_i32}),
        ("requires int32 L0C out", mmad, (0, 0, 16, 16, 32, False, 0, False, False, False, 0, False, False, True),
         {"in_dtype": tl.int8, "out": _FakeTensor((16, 16), tl.float32)}),
        ("GM pointer or 1D/2D block pointer", fixpipe_l0c2gm, (0, t_i32, 16, 16, 16, 16, int(QUANT_MODE_NO_QUANT.value),
                                                               0, 1, 0, 0, False, 0, False), {}),
        ("unsupported", fixpipe_l0c2gm, (_FakePtr(tl.int32), t_i32, 16, 16, 16, 16, 1, 0, 1, 0, 0, False, 0, False),
         {}),
        ("requires fp16 GM dst pointer", fixpipe_l0c2gm,
         (_FakePtr(tl.int32), t_i32, 16, 16, 16, 16, int(QUANT_MODE_DEQF16.value), 0, 1, 0, 0, False, 0, False), {}),
        ("compile-time isChannelSplit=False", fixpipe_l0c2gm, (_FakePtr(tl.float32), _FakeTensor(
            (16, 16), tl.float32), 16, 16, 16, 16, int(QUANT_MODE_NO_QUANT.value), 0, 1, 0, 0, False, 0, True), {}),
        ("requires bf16 GM dst pointer", fixpipe_l0c2gm, (_FakePtr(tl.float32), _FakeTensor(
            (16, 16), tl.float32), 16, 16, 16, 16, int(QUANT_MODE_F322BF16.value), 0, 1, 0, 0, False, 0, False), {}),
    ]
    for msg, cls, args, kwargs in neg_cases:
        _assert_raises(msg, _init, cls, *args, **kwargs)


def test_parse_linalg_metadata_deduplicates_bitcodes():
    from triton.backends.ascend.compiler import _parse_linalg_metadata

    fake_ir = ('func.func @dummy_kernel() attributes {mix_mode = "mix", parallel_mode = "simd"} {\n'
               '  hivm.hir.custom {bitcode = "/path/a.bc", symbol = "op0"}\n'
               '  hivm.hir.custom {bitcode = "/path/b.bc", symbol = "op1"}\n'
               '  hivm.hir.custom {bitcode = "/path/a.bc", symbol = "op2"}\n'
               '}\n')
    meta = {}
    _parse_linalg_metadata(fake_ir, meta)
    assert meta["bitcodes"] == ["/path/a.bc", "/path/b.bc"]


@triton.jit
def _triton_bf16_batched_gemm_kernel(A_ptr, B_ptr, C_ptr, TILES, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    for tile in range(tl.program_id(0), TILES, tl.num_programs(0)):
        a_bp = tl.make_block_ptr(A_ptr + tile.to(tl.int64) * M * K, (M, K), (K, 1), (0, 0), (M, K), (1, 0))
        b_bp = tl.make_block_ptr(B_ptr + tile.to(tl.int64) * N * K, (N, K), (K, 1), (0, 0), (N, K), (1, 0))
        c_bp = tl.make_block_ptr(C_ptr + tile.to(tl.int64) * M * N, (M, N), (N, 1), (0, 0), (M, N), (1, 0))
        tl.store(c_bp, tl.dot(tl.load(a_bp), tl.trans(tl.load(b_bp))).to(tl.float16))


@triton.jit
def _cube_s8_batched_gemm_kernel(A_ptr, B_ptr, C_ptr, TILES, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                                 DEQ_BITS: tl.constexpr):
    HALF_K: tl.constexpr = K // 2
    HALF_BLKS: tl.constexpr = HALF_K // 32
    M_FRACTS: tl.constexpr = M // 16
    N_FRACTS: tl.constexpr = N // 16
    with al.scope(core_mode="cube"):
        a_l1 = tle.dsa.alloc([K // 32, M, 32], tl.int8, tle.dsa.ascend.L1)
        b_l1 = tle.dsa.alloc([K // 32, N, 32], tl.int8, tle.dsa.ascend.L1)
        c_l0 = tle.dsa.alloc([M, N], tl.int32, tle.dsa.ascend.L0C)
        for tile in range(tl.program_id(0), TILES, tl.num_programs(0)):
            tle.dsa.ascend.nd2nz(A_ptr + tile.to(tl.int64) * M * K, a_l1, M, K)
            tle.dsa.ascend.nd2nz(B_ptr + tile.to(tl.int64) * N * K, b_l1, N, K)
            a_r, b_r = tle.dsa.to_tensor(a_l1, writable=False), tle.dsa.to_tensor(b_l1, writable=False)
            for part in tl.static_range(0, 2):
                l0_off = (part & 1) * 32768
                for m_blk in tl.static_range(0, M_FRACTS):
                    tle_raw.call("ascend_load_data_l12l0a", l0_off + m_blk * HALF_BLKS * 512, a_r,
                                 part * HALF_BLKS * M_FRACTS + m_blk, 0, M_FRACTS, False, HALF_BLKS, 0, 0)
                tle_raw.call("ascend_load_data_l12l0b", l0_off, b_r, part * HALF_BLKS * N_FRACTS, 0, 1, False,
                             HALF_BLKS * N_FRACTS, 0, 0)
                tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, part & 1)
                tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, part & 1)
                c_t = tle_raw.call("ascend_mmad", l0_off, l0_off, M, N, HALF_K, False, 0, False, False, False, 0, False,
                                   False, part == 0, in_dtype=tl.int8, out=tle.dsa.to_tensor(c_l0, writable=True))
                tle.dsa.to_buffer(c_t, bind_buffer=c_l0)
                tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, part & 1)
            tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
            tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 1)
            tle_raw.call("ascend_fixpipe_l0c2gm", C_ptr + tile.to(tl.int64) * M * N,
                         tle.dsa.to_tensor(c_l0, writable=False), N, M, M, N, QUANT_MODE_DEQF16, DEQ_BITS, 1, 0, 0,
                         False, 0, False)


def bench_cube_s8_gemm():
    """Minimal standalone comparison: native Cube INT8 + DEQF16 Fixpipe vs standard Triton BF16 tl.dot."""
    M, N, K, TILES, scale = 64, 128, 512, 2000, 1.0 / 128.0
    deq_bits = _encode_deq_scalar(scale)
    torch.manual_seed(0)
    a_i8 = torch.randint(-8, 9, (TILES, M, K), dtype=torch.int8, device=DEVICE)
    b_i8 = torch.randint(-8, 9, (TILES, N, K), dtype=torch.int8, device=DEVICE)
    a_bf16, b_bf16 = a_i8.to(torch.bfloat16), (b_i8.to(torch.float32) * scale).to(torch.bfloat16)
    out_cube = torch.empty((TILES, M, N), dtype=torch.float16, device=DEVICE)
    out_triton = torch.empty((TILES, M, N), dtype=torch.float16, device=DEVICE)

    def run_cube():
        _cube_s8_batched_gemm_kernel[(20, )](a_i8, b_i8, out_cube, TILES, M, N, K, deq_bits,
                                             enable_legacy_insert_load_store_for_mix_cv=True, multibuffer=False)

    def run_triton():
        _triton_bf16_batched_gemm_kernel[(20, )](a_bf16, b_bf16, out_triton, TILES, M, N, K)

    run_cube()
    run_triton()
    torch.npu.synchronize()
    torch.testing.assert_close(out_cube, out_triton, atol=1e-2, rtol=1e-2)
    cube_ms = triton.testing.do_bench(run_cube, return_mode="median")
    triton_ms = triton.testing.do_bench(run_triton, return_mode="median")
    print(f"[BENCH] cube_s8_gemm ({TILES}x {M}x{N}x{K}, DEQF16): "
          f"custom={cube_ms * 1e3:.1f} us, triton_bf16_dot={triton_ms * 1e3:.1f} us, "
          f"speedup={triton_ms / cube_ms:.2f}x")


@triton.jit
def _dequant_rows_kernel(WinPool, CmpPool, OriTable, CmpTable, CmpIndices, Out, FIRST_ROW, WIN_START, WIN_COUNT, COUNT,
                         ORI_COLS, CMP_COLS, MAX_CMP, HAS_INDICES, ROWS: tl.constexpr, COLS: tl.constexpr,
                         PAGE_STRIDE: tl.constexpr, SCALE_OFFSET: tl.constexpr, PAGE_SLOTS: tl.constexpr,
                         POOL_BLK: tl.constexpr):
    win_pool = tl.make_block_ptr(WinPool, (1 << 40, 1), (1, 1), (0, 0), (POOL_BLK, 1), (1, 0))
    cmp_pool = tl.make_block_ptr(CmpPool, (1 << 40, 1), (1, 1), (0, 0), (POOL_BLK, 1), (1, 0))
    ori_table = tl.make_block_ptr(OriTable, (1 << 30, 1), (1, 1), (0, 0), (1, 1), (1, 0))
    cmp_table = tl.make_block_ptr(CmpTable, (1 << 30, 1), (1, 1), (0, 0), (1, 1), (1, 0))
    cmp_indices = tl.make_block_ptr(CmpIndices, (1 << 30, 1), (1, 1), (0, 0), (1, 1), (1, 0))
    dst = tl.make_block_ptr(Out, (ROWS, 512), (512, 1), (0, 0), (ROWS, 512), (1, 0))
    scratch = tl.full((ROWS, COLS), 0, tl.bfloat16)
    tle_raw.call("ascend_dequant_e4m3_ue8m0_rows", win_pool, cmp_pool, ori_table, cmp_table, cmp_indices, FIRST_ROW,
                 WIN_START, WIN_COUNT, COUNT, ORI_COLS, CMP_COLS, MAX_CMP, HAS_INDICES, PAGE_STRIDE, 576, SCALE_OFFSET,
                 PAGE_SLOTS, dst, scratch)


def _dequant_e4m3_ref(codes_u8, scales_u8, rope_bf16):
    # Independent FP32 reference matching IEEE E4M3FN and UE8M0 semantics.
    vals = codes_u8.view(torch.float8_e4m3fn).float().reshape(-1, 7, 64)
    scale = torch.exp2(scales_u8[:, :7].float() - 127).masked_fill(scales_u8[:, :7] == 255, torch.nan)
    scaled = (vals * scale[:, :, None]).reshape(-1, 448).bfloat16()
    return torch.cat((scaled, rope_bf16), dim=1)


def test_dequant_e4m3_rows():
    # Case 1: all 256 E4M3FN encodings (including +/-0, subnormals, NaNs), extreme
    # UE8M0 scales (0 = 2^-127, 254 = 2^127 overflow/finite, 255 = NaN), and a
    # contiguous window burst truncated by valid row count.
    rows = 64
    raw = torch.zeros(rows * 584, dtype=torch.uint8)
    body = raw[:rows * 576].view(rows, 576)
    codes = torch.arange(448).to(torch.uint8).repeat(rows, 1)
    codes[1, :64] = 126  # Max finite E4M3FN with smallest UE8M0 scale (2^-127).
    codes[1, 64:128] = 1  # Smallest subnormal E4M3FN with scale 0 -> underflow to +0.
    codes[2, :64] = 126  # Max finite E4M3FN with scale 254 (2^127) -> overflow to +inf.
    body[:, :448] = codes
    rope = torch.arange(rows * 64).reshape(rows, 64).bfloat16()
    body[:, 448:] = rope.view(torch.uint8)
    scales = raw[rows * 576:].view(rows, 8)
    scales[:, :7] = torch.arange(124, 131, dtype=torch.uint8)
    scales[0, 0] = 255
    scales[1, 0] = 0
    scales[1, 1] = 0
    scales[2, 0] = 254
    expected = _dequant_e4m3_ref(codes, scales, rope)
    expected[-1].zero_()

    out = torch.full((rows, 512), -99, device=DEVICE, dtype=torch.bfloat16)
    ori_table = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    pool_dev = raw.view(torch.int64).npu()
    kernel = _dequant_rows_kernel[(1, )](pool_dev, pool_dev, ori_table, ori_table, ori_table, out, 0, 0, rows, rows - 1,
                                         1, 1, 0, 0, rows, 832, rows * 584, rows * 576, rows, rows,
                                         enable_legacy_insert_load_store_for_mix_cv=True,
                                         enable_auto_bind_sub_block=False, disable_auto_cv_work_space_manage=True,
                                         disable_auto_inject_block_sync=True)
    assert "custom_dequant_e4m3_ue8m0_rows_bf16" in kernel.asm["ttadapter"]
    actual = out.cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(actual.signbit()[expected == 0], expected.signbit()[expected == 0])

    # Case 2: direct block-table + sparse SCFA indices (`has_indices=1`):
    # win_start > 0 crossing page boundary, invalid page (-1) in ori_table,
    # window -> compressed pool switch, contiguous sparse runs coalesced inside
    # a page and split at page boundary, non-contiguous hops, invalid (-1) and
    # OOB (>= max_cmp) sparse indices (must emit exact 0.0, never NaN), and
    # partial tile tail zeroing.
    page_slots = 4
    num_pages = 3
    page_stride = page_slots * 584
    scale_offset = page_slots * 576
    gen = torch.Generator().manual_seed(202618)

    def _make_pool(seed_offset):
        buf = torch.zeros((num_pages, page_stride), dtype=torch.uint8)
        all_codes = torch.randint(0, 256, (num_pages, page_slots, 448), dtype=torch.uint8, generator=gen)
        # Keep finite non-NaN codes for clear mismatch detection across pages/pools.
        all_codes = torch.where((all_codes & 0x7F) == 0x7F, torch.zeros_like(all_codes), all_codes)
        all_rope = (torch.arange(num_pages * page_slots * 64, dtype=torch.float32) * 0.01 + seed_offset).reshape(
            num_pages, page_slots, 64).bfloat16()
        all_scales = torch.randint(120, 134, (num_pages, page_slots, 8), dtype=torch.uint8, generator=gen)
        for pg in range(num_pages):
            rec = buf[pg, :scale_offset].view(page_slots, 576)
            rec[:, :448] = all_codes[pg]
            rec[:, 448:] = all_rope[pg].view(torch.uint8)
            buf[pg, scale_offset:scale_offset + page_slots * 8] = all_scales[pg].reshape(-1)
        return buf, all_codes, all_scales, all_rope

    win_buf, win_c, win_s, win_r = _make_pool(1.0)
    cmp_buf, cmp_c, cmp_s, cmp_r = _make_pool(100.0)
    # Poison page 0 slot 0 of cmp_pool with NaN scale (255) to verify invalid
    # sparse indices (-1 / >= max_cmp) never alias page 0 slot 0 or leak NaNs.
    cmp_buf[0, scale_offset:scale_offset + 8] = 255
    cmp_s[0, 0, :] = 255

    tile_rows = 16
    win_start = 3  # Page-last slot (page_idx=0 slot=3), crosses into page_idx=1 and page_idx=2 (-1).
    win_count = 6
    valid_count = 14  # Rows 14..15 are tail zeros.
    ori_tbl_h = torch.tensor([1, 0, -1], dtype=torch.int32)
    cmp_tbl_h = torch.tensor([2, 1, 0], dtype=torch.int32)
    max_cmp = 11  # Logical positions 0..10 valid; 11 is OOB.
    # 8 sparse indices for rows 6..13:
    #  2, 3 -> contiguous run inside cmp_tbl[0]=page 2, slots 2..3
    #  4    -> crosses page boundary to cmp_tbl[1]=page 1, slot 0
    #  -1   -> invalid negative index -> exact 0.0
    #  11   -> OOB (>= max_cmp) -> exact 0.0
    #  9, 10 -> contiguous run in cmp_tbl[2]=page 0, slots 1..2 (avoiding poisoned slot 0)
    #  1    -> non-contiguous hop back to cmp_tbl[0]=page 2, slot 1
    cmp_idx_h = torch.tensor([2, 3, 4, -1, 11, 9, 10, 1], dtype=torch.int32)

    exp_rows = []
    for r in range(tile_rows):
        if r >= valid_count:
            exp_rows.append(torch.zeros((1, 512), dtype=torch.bfloat16))
        elif r < win_count:
            pos = win_start + r
            pg_idx, sl = divmod(pos, page_slots)
            pg = int(ori_tbl_h[pg_idx]) if pg_idx < len(ori_tbl_h) else -1
            if pg < 0:
                exp_rows.append(torch.zeros((1, 512), dtype=torch.bfloat16))
            else:
                exp_rows.append(_dequant_e4m3_ref(win_c[pg, sl:sl + 1], win_s[pg, sl:sl + 1], win_r[pg, sl:sl + 1]))
        else:
            picked = int(cmp_idx_h[r - win_count])
            if picked < 0 or picked >= max_cmp:
                exp_rows.append(torch.zeros((1, 512), dtype=torch.bfloat16))
            else:
                pg_idx, sl = divmod(picked, page_slots)
                pg = int(cmp_tbl_h[pg_idx]) if pg_idx < len(cmp_tbl_h) else -1
                if pg < 0:
                    exp_rows.append(torch.zeros((1, 512), dtype=torch.bfloat16))
                else:
                    exp_rows.append(_dequant_e4m3_ref(cmp_c[pg, sl:sl + 1], cmp_s[pg, sl:sl + 1], cmp_r[pg, sl:sl + 1]))
    expected_scfa = torch.cat(exp_rows, dim=0)

    win_dev = win_buf.reshape(-1).view(torch.int64).npu()
    cmp_dev = cmp_buf.reshape(-1).view(torch.int64).npu()
    out_scfa = torch.full((tile_rows, 512), -77, device=DEVICE, dtype=torch.bfloat16)
    _dequant_rows_kernel[(1, )](win_dev, cmp_dev, ori_tbl_h.npu(), cmp_tbl_h.npu(),
                                cmp_idx_h.npu(), out_scfa, 0, win_start, win_count, valid_count, len(ori_tbl_h),
                                len(cmp_tbl_h), max_cmp, 1, tile_rows, 832, page_stride, scale_offset, page_slots, 64,
                                enable_legacy_insert_load_store_for_mix_cv=True, enable_auto_bind_sub_block=False,
                                disable_auto_cv_work_space_manage=True, disable_auto_inject_block_sync=True)
    torch.testing.assert_close(out_scfa.cpu(), expected_scfa, rtol=0, atol=0, equal_nan=True)

    # Case 3: contiguous CFA mode (`has_indices=0`) with cross-page bursts and
    # `max_cmp` clamp smaller than `count - win_count` (must zero rows >= max_cmp).
    cfa_win_count = 3
    cfa_max_cmp = 6
    cfa_count = 13  # Requests 10 cmp rows, only 6 valid (rows 9..15 must be zero).
    cfa_cmp_tbl = torch.tensor([1, 2], dtype=torch.int32)
    exp_cfa = []
    for r in range(tile_rows):
        if r >= cfa_count:
            exp_cfa.append(torch.zeros((1, 512), dtype=torch.bfloat16))
        elif r < cfa_win_count:
            pg = int(ori_tbl_h[0])
            exp_cfa.append(_dequant_e4m3_ref(win_c[pg, r:r + 1], win_s[pg, r:r + 1], win_r[pg, r:r + 1]))
        else:
            pos = r - cfa_win_count
            if pos >= cfa_max_cmp:
                exp_cfa.append(torch.zeros((1, 512), dtype=torch.bfloat16))
            else:
                pg_idx, sl = divmod(pos, page_slots)
                pg = int(cfa_cmp_tbl[pg_idx])
                exp_cfa.append(_dequant_e4m3_ref(cmp_c[pg, sl:sl + 1], cmp_s[pg, sl:sl + 1], cmp_r[pg, sl:sl + 1]))
    expected_cfa = torch.cat(exp_cfa, dim=0)

    out_cfa = torch.full((tile_rows, 512), -55, device=DEVICE, dtype=torch.bfloat16)
    _dequant_rows_kernel[(1, )](win_dev, cmp_dev, ori_tbl_h.npu(), cfa_cmp_tbl.npu(),
                                ori_tbl_h.npu(), out_cfa, 0, 0, cfa_win_count, cfa_count, len(ori_tbl_h),
                                len(cfa_cmp_tbl), cfa_max_cmp, 0, tile_rows, 832, page_stride, scale_offset, page_slots,
                                64, enable_legacy_insert_load_store_for_mix_cv=True, enable_auto_bind_sub_block=False,
                                disable_auto_cv_work_space_manage=True, disable_auto_inject_block_sync=True)
    torch.testing.assert_close(out_cfa.cpu(), expected_cfa, rtol=0, atol=0, equal_nan=True)


@triton.jit
def _mmad_l1_nz_kernel(A_ptr, B_ptr, Out_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                       TRANSPOSE_B: tl.constexpr, IS_BF16: tl.constexpr):
    IN_TY: tl.constexpr = tl.bfloat16 if IS_BF16 else tl.int8
    ACC_TY: tl.constexpr = tl.float32 if IS_BF16 else tl.int32
    C0: tl.constexpr = 16 if IS_BF16 else 32
    with al.scope(core_mode="cube"):
        a_l1 = tle.dsa.alloc([K // C0, M // 16, 16, C0], IN_TY, tle.dsa.ascend.L1)
        if TRANSPOSE_B:
            b_l1 = tle.dsa.alloc([K // C0, N // 16, 16, C0], IN_TY, tle.dsa.ascend.L1)
        else:
            b_l1 = tle.dsa.alloc([N // C0, K // 16, 16, C0], IN_TY, tle.dsa.ascend.L1)
        c_l0 = tle.dsa.alloc([N // 16, M // 16, 16, 16], ACC_TY, tle.dsa.ascend.L0C)
        tle.dsa.ascend.nd2nz(A_ptr, a_l1, M, K)
        if TRANSPOSE_B:
            tle.dsa.ascend.nd2nz(B_ptr, b_l1, N, K)
        else:
            tle.dsa.ascend.nd2nz(B_ptr, b_l1, K, N)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        res = tle.dsa.ascend.mmad_l1(tle.dsa.to_tensor(a_l1, writable=False), tle.dsa.to_tensor(b_l1, writable=False),
                                     tle.dsa.to_tensor(c_l0, writable=True), init=True, transpose_b=TRANSPOSE_B,
                                     keep_l0c=True)
        tle.dsa.to_buffer(res, bind_buffer=c_l0)
        if IS_BF16:
            tle_raw.call("ascend_fixpipe_l0c2gm", Out_ptr, tle.dsa.to_tensor(c_l0, writable=False), N, M, M, N,
                         QUANT_MODE_F322BF16, 0, 1, 0, 0, False, 0, False)
        else:
            tle_raw.call("ascend_fixpipe_l0c2gm", Out_ptr, tle.dsa.to_tensor(c_l0, writable=False), N, M, M, N,
                         QUANT_MODE_NO_QUANT, 0, 1, 0, 0, False, 0, False)
        tle.dsa.tile_pipe_barrier(TILE_PIPE_FIX)


def test_mmad_l1_nz_native_fixpipe():
    if not hasattr(tle.dsa.ascend, "mmad_l1"):
        return
    gen = torch.Generator().manual_seed(202619)
    opts = dict(num_warps=1, enable_legacy_insert_load_store_for_mix_cv=True, disable_auto_cv_work_space_manage=True,
                multibuffer=False)
    # Native hivm.hir.nd2nz + hivm.hir.mmadL1 + ForwardMmadL1OnL0C + fixpipe_l0c2gm.
    a_i8 = torch.randint(-32, 32, (64, 512), dtype=torch.int8, generator=gen)
    b_t = torch.randint(-32, 32, (128, 512), dtype=torch.int8, generator=gen)
    out_t = torch.empty((64, 128), dtype=torch.int32, device=DEVICE)
    kernel = _mmad_l1_nz_kernel[(1, )](a_i8.to(DEVICE), b_t.to(DEVICE), out_t, 64, 128, 512, True, False, **opts)
    ir = kernel.asm["ttadapter"]
    assert "hivm.hir.nd2nz" in ir
    assert "hivm.hir.mmadL1" in ir
    assert "bufferization.materialize_in_destination" not in ir
    np.testing.assert_array_equal(out_t.cpu().numpy(), a_i8.numpy().astype(np.int32) @ b_t.numpy().astype(np.int32).T)

    b_nt = torch.randint(-32, 32, (512, 128), dtype=torch.int8, generator=gen)
    out_nt = torch.empty((64, 128), dtype=torch.int32, device=DEVICE)
    _mmad_l1_nz_kernel[(1, )](a_i8.to(DEVICE), b_nt.to(DEVICE), out_nt, 64, 128, 512, False, False, **opts)
    np.testing.assert_array_equal(out_nt.cpu().numpy(), a_i8.numpy().astype(np.int32) @ b_nt.numpy().astype(np.int32))

    # BF16 K=64 + 4D L0C F322BF16 Fixpipe writeback.
    a_bf = (torch.randint(-31, 32, (64, 64), generator=gen) / 32).bfloat16()
    b_bf = (torch.randint(-31, 32, (128, 64), generator=gen) / 32).bfloat16()
    out_bf = torch.empty((64, 128), dtype=torch.bfloat16, device=DEVICE)
    _mmad_l1_nz_kernel[(1, )](a_bf.to(DEVICE), b_bf.to(DEVICE), out_bf, 64, 128, 64, True, True, **opts)
    torch.testing.assert_close(out_bf.cpu(), (a_bf.float() @ b_bf.float().T).bfloat16(), rtol=0, atol=0)


def main():
    test_cube_custom_op_validation()
    test_dequant_e4m3_rows()
    test_parse_linalg_metadata_deduplicates_bitcodes()
    test_cube_s8_gemm_and_fixpipe_modes()
    test_cube_block_ptr_gm_abi()
    test_cube_dynamic_nd2nz_rows_and_stride()
    test_cube_bf16_gemm_and_fixpipe()
    test_cube_paged_pv_transpose()
    test_mix_cv_cube_and_vector()
    test_fixpipe_back_to_back_pipelined()
    test_mmad_l1_nz_native_fixpipe()
    print("[PASS] cube_native_ops correctness")
    if "--bench" in sys.argv:
        bench_cube_s8_gemm()


if __name__ == "__main__":
    main()
