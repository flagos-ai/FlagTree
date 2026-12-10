# Copyright 2026- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests and micro-benchmark for CANN 9.1 dav-c220 native Cube custom ops."""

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
def _nd2nz(src, dst_l1, N_VAL: tl.constexpr, D_VAL: tl.constexpr, SRC_D: tl.constexpr, DST_C0: tl.constexpr):
    t = tle_raw.call("ascend_data_copy_gm2l1_nd2nz", src, 1, N_VAL, D_VAL, 0, SRC_D, DST_C0, 1, 0,
                     out=tle.dsa.to_tensor(dst_l1, writable=True))
    tle.dsa.to_buffer(t, bind_buffer=dst_l1)


@triton.jit
def _stage_and_mmad(a_l1, b_l1, c_l0, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, K_CHUNK: tl.constexpr,
                    IS_BF16: tl.constexpr):
    K_ELEMS: tl.constexpr = 16 if IS_BF16 else 32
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
        if IS_BF16:
            c_t = tle_raw.call("ascend_mmad_bf16", l0_off, l0_off, M, N, K_CHUNK, False, 0, False, False, False, 0,
                               False, False, step == 0, out=c_in)
        else:
            c_t = tle_raw.call("ascend_mmad_s8", l0_off, l0_off, M, N, K_CHUNK, False, 0, False, False, False, 0, False,
                               False, step == 0, out=c_in)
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
    a_l1 = tle.dsa.alloc([M, K], IN_TY, tle.dsa.ascend.L1)
    b_l1 = tle.dsa.alloc([N, K], IN_TY, tle.dsa.ascend.L1)
    c_l0 = tle.dsa.alloc([M, N], ACC_TY, tle.dsa.ascend.L0C)
    _nd2nz(A_ptr, a_l1, M, K, K, M)
    _nd2nz(B_ptr, b_l1, N, K, K, N)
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
    a_l1 = tle.dsa.alloc([M, K], tl.int8, tle.dsa.ascend.L1)
    b_l1 = tle.dsa.alloc([N, K], tl.int8, tle.dsa.ascend.L1)
    c_l0 = tle.dsa.alloc([M, N], tl.int32, tle.dsa.ascend.L0C)
    _nd2nz(a_bp, a_l1, M, K, TOTAL_K, M)
    _nd2nz(b_bp, b_l1, N, K, TOTAL_K, N)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    _stage_and_mmad(a_l1, b_l1, c_l0, M, N, K, K, False)
    tle_raw.call("ascend_fixpipe_l0c2gm", c_bp, tle.dsa.to_tensor(c_l0, writable=False), N, M, M, C_STRIDE,
                 QUANT_MODE_NO_QUANT, 0, 1, 0, 0, False, 0, False)
    tle.dsa.tile_pipe_barrier(TILE_PIPE_FIX)


@triton.jit
def _copy_paged_v_into_l1(V_pages_ptr, PageIds_ptr, v_l1, K: tl.constexpr, N: tl.constexpr, PAGE_SIZE: tl.constexpr):
    for pg in range(0, K // PAGE_SIZE):
        pid = tl.load(PageIds_ptr + pg).to(tl.int64)
        v_sub = tle.dsa.subview(v_l1, [0, pg * PAGE_SIZE, 0], [N // 32, PAGE_SIZE, 32], [1, 1, 1])
        _nd2nz(V_pages_ptr + pid * (PAGE_SIZE * N), v_sub, PAGE_SIZE, N, N, K)


@triton.jit
def _cube_paged_pv_transpose_kernel(P_ptr, V_pages_ptr, PageIds_ptr, Out_ptr, DEQ_BITS: tl.uint64, M: tl.constexpr,
                                    K: tl.constexpr, N: tl.constexpr, PAGE_SIZE: tl.constexpr):
    p_l1 = tle.dsa.alloc([M, K], tl.int8, tle.dsa.ascend.L1)
    v_l1 = tle.dsa.alloc([N // 32, K, 32], tl.int8, tle.dsa.ascend.L1)
    c_l0 = tle.dsa.alloc([M, 128], tl.int32, tle.dsa.ascend.L0C)
    _nd2nz(P_ptr, p_l1, M, K, K, M)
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
        c_t = tle_raw.call("ascend_mmad_s8", 0, 0, M, 128, K, False, 0, False, False, False, 0, False, False, True,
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
        a_l1 = tle.dsa.alloc([M, K], tl.int8, tle.dsa.ascend.L1)
        b_l1 = tle.dsa.alloc([N, K], tl.int8, tle.dsa.ascend.L1)
        c_l0 = tle.dsa.alloc([M, N], tl.int32, tle.dsa.ascend.L0C)
        _nd2nz(A_ptr, a_l1, M, K, K, M)
        _nd2nz(B_ptr, b_l1, N, K, K, N)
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
    a_l1 = tle.dsa.alloc([16, 128, 32], tl.int8, tle.dsa.ascend.L1)
    b_l1 = tle.dsa.alloc([16, 64, 32], tl.int8, tle.dsa.ascend.L1)
    c0 = tle.dsa.alloc([128, 64], tl.int32, tle.dsa.ascend.L0C)
    _nd2nz(A_ptr, a_l1, 128, 128, 128, 128)
    _nd2nz(B_ptr, b_l1, 64, 128, 128, 64)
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


def test_cube_bf16_gemm_and_fixpipe():
    gen = torch.Generator().manual_seed(202613)
    a = torch.randn((64, 64), dtype=torch.bfloat16, generator=gen) * 0.5
    b = torch.randn((128, 64), dtype=torch.bfloat16, generator=gen) * 0.5
    out = torch.empty((64, 128), dtype=torch.float32, device=DEVICE)
    _cube_gemm_kernel[(1, )](a.to(DEVICE), b.to(DEVICE), out, 0, 64, 128, 64, 64, 128, QUANT_MODE_NO_QUANT, False, True,
                             num_warps=1, enable_legacy_insert_load_store_for_mix_cv=True)
    torch.testing.assert_close(out.cpu(), a.float() @ b.float().T, rtol=1e-2, atol=1e-4)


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
    from triton.experimental.tle.language.dsa.ascend.custom_ops.registry import (
        data_copy_gm2l1_nd2nz,
        fixpipe_l0c2gm,
        load_data_l12l0a,
        mmad_s8,
    )

    class _FakeTensor:

        def __init__(self, shape, dtype):
            self.shape, self.dtype = shape, dtype
            self.type = tl.block_type(dtype, list(shape)) if shape else dtype

    class _FakePtr:

        def __init__(self, elem_dtype, block_shape=None):
            pointee = tl.block_type(elem_dtype, list(block_shape)) if block_shape is not None else elem_dtype
            self.type = tl.pointer_type(pointee)
            self.dtype, self.shape = self.type, ()

    assert data_copy_gm2l1_nd2nz.pipe == al.PIPE.PIPE_MTE2
    assert fixpipe_l0c2gm.pipe == al.PIPE.PIPE_FIX

    t_i8, t_i32 = _FakeTensor((16, 32), tl.int8), _FakeTensor((16, 16), tl.int32)
    op_nd1 = _init(data_copy_gm2l1_nd2nz, _FakePtr(tl.int8), 1, 16, 32, 0, 32, 16, 1, 0, out=t_i8)
    assert op_nd1.symbol == "custom_data_copy_gm2l1_nd2nz_b8_s1_d2" and op_nd1.arg_type["nValue"] == tl.uint16
    op_nd2 = _init(data_copy_gm2l1_nd2nz, _FakePtr(tl.bfloat16, (16, 32)), 1, 16, 32, 0, 32, 16, 1, 0, out=_FakeTensor(
        (1, 2, 16, 16), tl.bfloat16))
    assert op_nd2.symbol == "custom_data_copy_gm2l1_nd2nz_b16_s2_d4"
    op_fp1 = _init(fixpipe_l0c2gm, _FakePtr(tl.float16), _FakeTensor((2, 16, 16), tl.int32), 32, 16, 16, 32,
                   int(QUANT_MODE_DEQF16.value), 0, 1, 0, 0, False, 0, False)
    assert op_fp1.symbol == "custom_fixpipe_l0c2gm_s32_deqf16_d1_s3" and op_fp1.arg_type["deqScalar"] == tl.uint64
    op_fp2 = _init(fixpipe_l0c2gm, _FakePtr(tl.int32, (16, 32)), _FakeTensor((16, 32), tl.int32), 32, 16, 16, 32,
                   int(QUANT_MODE_NO_QUANT.value), 0, 1, 0, 0, False, 0, False)
    assert op_fp2.symbol == "custom_fixpipe_l0c2gm_s32_noquant_d2_s2"

    neg_cases = [
        ("requires an L1 out buffer", data_copy_gm2l1_nd2nz, (_FakePtr(tl.int8), 1, 16, 32, 0, 32, 16, 1, 0),
         {"out": None}),
        ("GM pointer or 1D/2D block pointer", data_copy_gm2l1_nd2nz, (0, 1, 16, 32, 0, 32, 16, 1, 0), {"out": t_i8}),
        ("GM pointer or 1D/2D block pointer", data_copy_gm2l1_nd2nz, (_FakeTensor(
            (16, ), tl.pointer_type(tl.int8)), 1, 16, 32, 0, 32, 16, 1, 0), {"out": t_i8}),
        ("1D/2D GM block pointers", data_copy_gm2l1_nd2nz, (_FakePtr(tl.int8, (2, 16, 32)), 1, 16, 32, 0, 32, 16, 1, 0),
         {"out": t_i8}),
        ("to match out dtype", data_copy_gm2l1_nd2nz, (_FakePtr(tl.bfloat16), 1, 16, 32, 0, 32, 16, 1, 0),
         {"out": t_i8}),
        ("does not support dtype", data_copy_gm2l1_nd2nz, (_FakePtr(tl.float32), 1, 16, 32, 0, 32, 16, 1, 0),
         {"out": _FakeTensor((16, 32), tl.float32)}),
        ("compile-time addrMode=0", load_data_l12l0a, (0, t_i8, 0, 0, 1, False, 1, 0, 1), {}),
        ("compile-time addrMode=0", load_data_l12l0a, (0, t_i8, 0, 0, 1, False, 1, 0, _FakeTensor((), tl.uint8)), {}),
        ("does not support dtype", load_data_l12l0a, (0, _FakeTensor((16, 32),
                                                                     tl.float16), 0, 0, 1, False, 1, 0, 0), {}),
        ("structured sparsity", mmad_s8, (0, 0, 16, 16, 32, False, 0, True, False, False, 0, False, False, True),
         {"out": t_i32}),
        ("compile-time fmOffset=0", mmad_s8, (0, 0, 16, 16, 32, False, _FakeTensor(
            (), tl.int32), False, False, False, 0, False, False, True), {"out": t_i32}),
        ("GM pointer or 1D/2D block pointer", fixpipe_l0c2gm, (0, t_i32, 16, 16, 16, 16, int(QUANT_MODE_NO_QUANT.value),
                                                               0, 1, 0, 0, False, 0, False), {}),
        ("unsupported", fixpipe_l0c2gm, (_FakePtr(tl.int32), t_i32, 16, 16, 16, 16, 1, 0, 1, 0, 0, False, 0, False),
         {}),
        ("requires fp16 GM dst pointer", fixpipe_l0c2gm,
         (_FakePtr(tl.int32), t_i32, 16, 16, 16, 16, int(QUANT_MODE_DEQF16.value), 0, 1, 0, 0, False, 0, False), {}),
        ("compile-time isChannelSplit=False", fixpipe_l0c2gm, (_FakePtr(tl.float32), _FakeTensor(
            (16, 16), tl.float32), 16, 16, 16, 16, int(QUANT_MODE_NO_QUANT.value), 0, 1, 0, 0, False, 0, True), {}),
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
            _nd2nz(A_ptr + tile.to(tl.int64) * M * K, a_l1, M, K, K, M)
            _nd2nz(B_ptr + tile.to(tl.int64) * N * K, b_l1, N, K, K, N)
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
                c_t = tle_raw.call("ascend_mmad_s8", l0_off, l0_off, M, N, HALF_K, False, 0, False, False, False, 0,
                                   False, False, part == 0, out=tle.dsa.to_tensor(c_l0, writable=True))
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


def main():
    test_cube_custom_op_validation()
    test_parse_linalg_metadata_deduplicates_bitcodes()
    test_cube_s8_gemm_and_fixpipe_modes()
    test_cube_block_ptr_gm_abi()
    test_cube_bf16_gemm_and_fixpipe()
    test_cube_paged_pv_transpose()
    test_mix_cv_cube_and_vector()
    test_fixpipe_back_to_back_pipelined()
    print("[PASS] cube_native_ops correctness")
    if "--bench" in sys.argv:
        bench_cube_s8_gemm()


if __name__ == "__main__":
    main()
