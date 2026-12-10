# Copyright 2026- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for CANN 9.1 dav-c220 native Cube custom ops.

Exercises the 1:1 CANN basic_api Cube primitives registered in custom_ops.bc:
  - data_copy_gm2l1_nd2nz      (GM ND -> L1 NZ via GM ptr / 2D block_ptr, 2D & 3D subview)
  - load_data_l12l0a           (L1 -> L0A)
  - load_data_l12l0b           (L1 -> L0B)
  - load_data_l12l0b_transpose (L1 -> L0B with fractal transpose, INT8 PV)
  - mmad_s8 / mmad_bf16        (L0A x L0B -> compiler-allocated L0C)
  - fixpipe_l0c2gm             (NoQuant s32/f32, DEQF16 via GM ptr / 2D block_ptr)
  - native TLE tile flags and the Fixpipe barrier
  - Mix CV composition (Cube GEMM+Fixpipe -> Vector post-processing)
"""

import struct

import numpy as np
import pytest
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

# CommonIR tile.Pipe IDs for the Cube and its two memory-transfer engines.
TILE_PIPE_M = tl.constexpr(0)
TILE_PIPE_MTE1 = tl.constexpr(2)
TILE_PIPE_MTE2 = tl.constexpr(3)

# Only the final Fixpipe write is outstanding at the end of these kernels.
TILE_PIPE_FIX = tl.constexpr(5)

DEVICE = "npu"


def _encode_deq_scalar(scale: float) -> int:
    return struct.unpack("I", struct.pack("f", float(scale)))[0] & 0xFFFFE000


@triton.jit
def _cube_s8_gemm_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    DEQ_BITS: tl.uint64,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    DST_STRIDE: tl.constexpr,
    QUANT_MODE: tl.constexpr,
    RELU_EN: tl.constexpr,
):
    K_CHUNK: tl.constexpr = 128
    K_STEPS: tl.constexpr = K // K_CHUNK
    a_l1 = tle.dsa.alloc([M, K], tl.int8, tle.dsa.ascend.L1)
    b_l1 = tle.dsa.alloc([N, K], tl.int8, tle.dsa.ascend.L1)
    c_l0 = tle.dsa.alloc([M, N], tl.int32, tle.dsa.ascend.L0C)

    a_t = tle.dsa.to_tensor(a_l1, writable=True)
    b_t = tle.dsa.to_tensor(b_l1, writable=True)
    a_t = tle_raw.call("ascend_data_copy_gm2l1_nd2nz", A_ptr, 1, M, K, 0, K, M, 1, 0, out=a_t)
    tle.dsa.to_buffer(a_t, bind_buffer=a_l1)
    b_t = tle_raw.call("ascend_data_copy_gm2l1_nd2nz", B_ptr, 1, N, K, 0, K, N, 1, 0, out=b_t)
    tle.dsa.to_buffer(b_t, bind_buffer=b_l1)

    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    a_l1_r = tle.dsa.to_tensor(a_l1, writable=False)
    b_l1_r = tle.dsa.to_tensor(b_l1, writable=False)

    # Double-buffered L0A / L0B K-loop using statically selected event slots.
    for step in tl.static_range(0, K_STEPS):
        bank = step & 1
        l0a_off = (bank * 32768).to(tl.uint32)
        l0b_off = (bank * 32768).to(tl.uint32)
        if step >= 2:
            tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, step & 1)

        k_blk = step * (K_CHUNK // 32)
        for m_blk in tl.static_range(0, M // 16):
            tle_raw.call(
                "ascend_load_data_l12l0a",
                (l0a_off + m_blk * (K_CHUNK // 32) * 512).to(tl.uint32),
                a_l1_r,
                (k_blk * (M // 16) + m_blk).to(tl.uint16),
                0,
                M // 16,
                False,
                K_CHUNK // 32,
                0,
                0,
            )
        for kb in tl.static_range(0, K_CHUNK // 32):
            tle_raw.call(
                "ascend_load_data_l12l0b",
                (l0b_off + kb * (N // 16) * 512).to(tl.uint32),
                b_l1_r,
                ((k_blk + kb) * (N // 16)).to(tl.uint16),
                0,
                1,
                False,
                N // 16,
                0,
                0,
            )

        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, step & 1)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, step & 1)

        init_c = step == 0
        c_t = tle.dsa.to_tensor(c_l0, writable=True)
        c_t = tle_raw.call(
            "ascend_mmad_s8",
            l0a_off,
            l0b_off,
            M,
            N,
            K_CHUNK,
            False,
            0,
            False,
            False,
            False,
            0,
            False,
            False,
            init_c,
            out=c_t,
        )
        tle.dsa.to_buffer(c_t, bind_buffer=c_l0)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, step & 1)

    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
    if K_STEPS >= 2:
        tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 1)

    tle_raw.call(
        "ascend_fixpipe_l0c2gm",
        C_ptr,
        tle.dsa.to_tensor(c_l0, writable=False),
        N,
        M,
        M,
        DST_STRIDE,
        QUANT_MODE,
        DEQ_BITS,
        1,
        0,
        0,
        RELU_EN,
        0,
        False,
    )
    tle.dsa.tile_pipe_barrier(TILE_PIPE_FIX)


@triton.jit
def _cube_s8_block_ptr_gemm_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    A_ROWS: tl.constexpr,
    B_ROWS: tl.constexpr,
    C_ROWS: tl.constexpr,
    TOTAL_K: tl.constexpr,
    C_STRIDE: tl.constexpr,
    A_OFF_M: tl.constexpr,
    B_OFF_N: tl.constexpr,
    K_OFF: tl.constexpr,
    C_OFF_M: tl.constexpr,
    C_OFF_N: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
):
    a_bp = tl.make_block_ptr(
        base=A_ptr,
        shape=(A_ROWS, TOTAL_K),
        strides=(TOTAL_K, 1),
        offsets=(A_OFF_M, K_OFF),
        block_shape=(M, K),
        order=(1, 0),
    )
    b_bp = tl.make_block_ptr(
        base=B_ptr,
        shape=(B_ROWS, TOTAL_K),
        strides=(TOTAL_K, 1),
        offsets=(B_OFF_N, K_OFF),
        block_shape=(N, K),
        order=(1, 0),
    )
    c_bp = tl.make_block_ptr(
        base=C_ptr,
        shape=(C_ROWS, C_STRIDE),
        strides=(C_STRIDE, 1),
        offsets=(C_OFF_M, C_OFF_N),
        block_shape=(M, N),
        order=(1, 0),
    )

    a_l1 = tle.dsa.alloc([M, K], tl.int8, tle.dsa.ascend.L1)
    b_l1 = tle.dsa.alloc([N, K], tl.int8, tle.dsa.ascend.L1)
    c_l0 = tle.dsa.alloc([M, N], tl.int32, tle.dsa.ascend.L0C)

    a_t = tle_raw.call("ascend_data_copy_gm2l1_nd2nz", a_bp, 1, M, K, 0, TOTAL_K, M, 1, 0,
                       out=tle.dsa.to_tensor(a_l1, writable=True))
    tle.dsa.to_buffer(a_t, bind_buffer=a_l1)
    b_t = tle_raw.call("ascend_data_copy_gm2l1_nd2nz", b_bp, 1, N, K, 0, TOTAL_K, N, 1, 0,
                       out=tle.dsa.to_tensor(b_l1, writable=True))
    tle.dsa.to_buffer(b_t, bind_buffer=b_l1)

    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    a_l1_r = tle.dsa.to_tensor(a_l1, writable=False)
    b_l1_r = tle.dsa.to_tensor(b_l1, writable=False)
    k_fracts: tl.constexpr = K // 32
    for m_blk in tl.static_range(0, M // 16):
        tle_raw.call("ascend_load_data_l12l0a", m_blk * k_fracts * 512, a_l1_r, m_blk, 0, M // 16, False, k_fracts, 0,
                     0)
    for kb in tl.static_range(0, k_fracts):
        tle_raw.call("ascend_load_data_l12l0b", kb * (N // 16) * 512, b_l1_r, kb * (N // 16), 0, 1, False, N // 16, 0,
                     0)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 0)

    c_t = tle_raw.call("ascend_mmad_s8", 0, 0, M, N, K, False, 0, False, False, False, 0, False, False, True,
                       out=tle.dsa.to_tensor(c_l0, writable=True))
    tle.dsa.to_buffer(c_t, bind_buffer=c_l0)

    tle_raw.call(
        "ascend_fixpipe_l0c2gm",
        c_bp,
        tle.dsa.to_tensor(c_l0, writable=False),
        N,
        M,
        M,
        C_STRIDE,
        QUANT_MODE_NO_QUANT,
        0,
        1,
        0,
        0,
        False,
        0,
        False,
    )
    tle.dsa.tile_pipe_barrier(TILE_PIPE_FIX)


@triton.jit
def _cube_bf16_gemm_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    QUANT_MODE: tl.constexpr,
):
    a_l1 = tle.dsa.alloc([M, K], tl.bfloat16, tle.dsa.ascend.L1)
    b_l1 = tle.dsa.alloc([N, K], tl.bfloat16, tle.dsa.ascend.L1)
    c_l0 = tle.dsa.alloc([M, N], tl.float32, tle.dsa.ascend.L0C)

    a_t = tle.dsa.to_tensor(a_l1, writable=True)
    b_t = tle.dsa.to_tensor(b_l1, writable=True)
    a_t = tle_raw.call("ascend_data_copy_gm2l1_nd2nz", A_ptr, 1, M, K, 0, K, M, 1, 0, out=a_t)
    tle.dsa.to_buffer(a_t, bind_buffer=a_l1)
    b_t = tle_raw.call("ascend_data_copy_gm2l1_nd2nz", B_ptr, 1, N, K, 0, K, N, 1, 0, out=b_t)
    tle.dsa.to_buffer(b_t, bind_buffer=b_l1)

    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    a_l1_r = tle.dsa.to_tensor(a_l1, writable=False)
    b_l1_r = tle.dsa.to_tensor(b_l1, writable=False)
    k_fracts: tl.constexpr = K // 16
    for m_blk in tl.static_range(0, M // 16):
        tle_raw.call(
            "ascend_load_data_l12l0a",
            m_blk * k_fracts * 512,
            a_l1_r,
            m_blk,
            0,
            M // 16,
            False,
            k_fracts,
            0,
            0,
        )
    for kb in tl.static_range(0, k_fracts):
        tle_raw.call(
            "ascend_load_data_l12l0b",
            kb * (N // 16) * 512,
            b_l1_r,
            kb * (N // 16),
            0,
            1,
            False,
            N // 16,
            0,
            0,
        )

    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 0)

    c_t = tle.dsa.to_tensor(c_l0, writable=True)
    c_t = tle_raw.call(
        "ascend_mmad_bf16",
        0,
        0,
        M,
        N,
        K,
        False,
        0,
        False,
        False,
        False,
        0,
        False,
        False,
        True,
        out=c_t,
    )
    tle.dsa.to_buffer(c_t, bind_buffer=c_l0)

    tle_raw.call(
        "ascend_fixpipe_l0c2gm",
        C_ptr,
        tle.dsa.to_tensor(c_l0, writable=False),
        N,
        M,
        M,
        N,
        QUANT_MODE,
        0,
        1,
        0,
        0,
        False,
        0,
        False,
    )
    tle.dsa.tile_pipe_barrier(TILE_PIPE_FIX)


@triton.jit
def _copy_paged_v_into_l1(V_pages_ptr, PageIds_ptr, v_l1, K: tl.constexpr, N: tl.constexpr, PAGE_SIZE: tl.constexpr):
    # Exercises passing a !tile.buf L1 handle into a @triton.jit helper.
    num_pages: tl.constexpr = K // PAGE_SIZE
    for pg in range(0, num_pages):
        pid = tl.load(PageIds_ptr + pg).to(tl.int64)
        v_src = V_pages_ptr + pid * (PAGE_SIZE * N)
        v_sub = tle.dsa.subview(v_l1, [0, pg * PAGE_SIZE, 0], [N // 32, PAGE_SIZE, 32], [1, 1, 1])
        vt = tle.dsa.to_tensor(v_sub, writable=True)
        vt = tle_raw.call("ascend_data_copy_gm2l1_nd2nz", v_src, 1, PAGE_SIZE, N, 0, N, K, 1, 0, out=vt)
        tle.dsa.to_buffer(vt, bind_buffer=v_sub)


@triton.jit
def _cube_paged_pv_transpose_kernel(
    P_ptr,
    V_pages_ptr,
    PageIds_ptr,
    Out_ptr,
    DEQ_BITS: tl.uint64,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    # P: [M, K] int8, V_pages: [NUM_PAGES, PAGE_SIZE, N] int8, PageIds: [K // PAGE_SIZE] int32.
    # Computes Out = (P @ V_gathered) * deq_scale -> fp16 using 3D L1 subview + load_data_l12l0b_transpose.
    p_l1 = tle.dsa.alloc([M, K], tl.int8, tle.dsa.ascend.L1)
    v_l1 = tle.dsa.alloc([N // 32, K, 32], tl.int8, tle.dsa.ascend.L1)
    c_l0 = tle.dsa.alloc([M, 128], tl.int32, tle.dsa.ascend.L0C)

    p_t = tle.dsa.to_tensor(p_l1, writable=True)
    p_t = tle_raw.call("ascend_data_copy_gm2l1_nd2nz", P_ptr, 1, M, K, 0, K, M, 1, 0, out=p_t)
    tle.dsa.to_buffer(p_t, bind_buffer=p_l1)
    _copy_paged_v_into_l1(V_pages_ptr, PageIds_ptr, v_l1, K, N, PAGE_SIZE)

    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    p_l1_r = tle.dsa.to_tensor(p_l1, writable=False)
    v_l1_r = tle.dsa.to_tensor(v_l1, writable=False)
    k_fracts: tl.constexpr = K // 32
    for m_blk in tl.static_range(0, M // 16):
        tle_raw.call(
            "ascend_load_data_l12l0a",
            m_blk * k_fracts * 512,
            p_l1_r,
            m_blk,
            0,
            M // 16,
            False,
            k_fracts,
            0,
            0,
        )

    n_tiles: tl.constexpr = N // 128
    k_32_blocks: tl.constexpr = K // 32
    for nt in range(0, n_tiles):
        if nt > 0:
            tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
        for kb in tl.static_range(0, k_32_blocks):
            start_f = nt * 4 * k_32_blocks + kb
            tle_raw.call(
                "ascend_load_data_l12l0b_transpose",
                kb * 8 * 512,
                v_l1_r,
                start_f.to(tl.uint16),
                4,
                k_32_blocks,
                1,
                0,
                0,
            )
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 0)

        c_t = tle.dsa.to_tensor(c_l0, writable=True)
        c_t = tle_raw.call(
            "ascend_mmad_s8",
            0,
            0,
            M,
            128,
            K,
            False,
            0,
            False,
            False,
            False,
            0,
            False,
            False,
            True,
            out=c_t,
        )
        tle.dsa.to_buffer(c_t, bind_buffer=c_l0)
        tle.dsa.tile_set_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
        tle_raw.call(
            "ascend_fixpipe_l0c2gm",
            Out_ptr + nt * 128,
            tle.dsa.to_tensor(c_l0, writable=False),
            128,
            M,
            M,
            N,
            QUANT_MODE_DEQF16,
            DEQ_BITS,
            1,
            0,
            0,
            False,
            0,
            False,
        )

    tle.dsa.tile_wait_flag(TILE_PIPE_M, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_MTE2, 0)
    tle.dsa.tile_pipe_barrier(TILE_PIPE_FIX)


@triton.jit
def _mix_cv_cube_and_vector_kernel(
    A_ptr,
    B_ptr,
    Workspace_ptr,
    Out_ptr,
    DEQ_BITS: tl.uint64,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
):
    # Cube scope computes FP16 = DEQF16(A @ B^T) into Workspace;
    # Vector scope loads Workspace and applies an affine FP32 post-op.
    with al.scope(core_mode="cube"):
        a_l1 = tle.dsa.alloc([M, K], tl.int8, tle.dsa.ascend.L1)
        b_l1 = tle.dsa.alloc([N, K], tl.int8, tle.dsa.ascend.L1)
        c_l0 = tle.dsa.alloc([M, N], tl.int32, tle.dsa.ascend.L0C)

        a_t = tle.dsa.to_tensor(a_l1, writable=True)
        b_t = tle.dsa.to_tensor(b_l1, writable=True)
        a_t = tle_raw.call("ascend_data_copy_gm2l1_nd2nz", A_ptr, 1, M, K, 0, K, M, 1, 0, out=a_t)
        tle.dsa.to_buffer(a_t, bind_buffer=a_l1)
        b_t = tle_raw.call("ascend_data_copy_gm2l1_nd2nz", B_ptr, 1, N, K, 0, K, N, 1, 0, out=b_t)
        tle.dsa.to_buffer(b_t, bind_buffer=b_l1)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

        a_l1_r = tle.dsa.to_tensor(a_l1, writable=False)
        b_l1_r = tle.dsa.to_tensor(b_l1, writable=False)
        k_fracts: tl.constexpr = K // 32
        for m_blk in tl.static_range(0, M // 16):
            tle_raw.call("ascend_load_data_l12l0a", m_blk * k_fracts * 512, a_l1_r, m_blk, 0, M // 16, False, k_fracts,
                         0, 0)
        for kb in tl.static_range(0, k_fracts):
            tle_raw.call("ascend_load_data_l12l0b",
                         kb * (N // 16) * 512, b_l1_r, kb * (N // 16), 0, 1, False, N // 16, 0, 0)
        tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 0)
        tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 0)

        c_t = tle.dsa.to_tensor(c_l0, writable=True)
        c_t = tle_raw.call("ascend_mmad_s8", 0, 0, M, N, K, False, 0, False, False, False, 0, False, False, True,
                           out=c_t)
        tle.dsa.to_buffer(c_t, bind_buffer=c_l0)
        tle_raw.call(
            "ascend_fixpipe_l0c2gm",
            Workspace_ptr,
            tle.dsa.to_tensor(c_l0, writable=False),
            N,
            M,
            M,
            N,
            QUANT_MODE_DEQF16,
            DEQ_BITS,
            1,
            0,
            0,
            False,
            0,
            False,
        )
        tle.dsa.ascend.sync_block_set("cube", "vector", 0)

    with al.scope(core_mode="vector"):
        tle.dsa.ascend.sync_block_wait("cube", "vector", 0)
        sub_id = tle.dsa.ascend.sub_vec_id()
        half_m: tl.constexpr = M // 2
        rm = sub_id * half_m + tl.arange(0, half_m)[:, None]
        rn = tl.arange(0, N)[None, :]
        vals = tl.load(Workspace_ptr + rm * N + rn)
        res = vals.to(tl.float32) * 0.5 + 1.0
        tl.store(Out_ptr + rm * N + rn, res)


def test_cube_s8_gemm_and_fixpipe_modes():
    gen = torch.Generator().manual_seed(202612)
    a = torch.randint(-64, 64, (64, 512), dtype=torch.int8, generator=gen)
    b = torch.randint(-64, 64, (128, 512), dtype=torch.int8, generator=gen)
    ref_i32 = a.numpy().astype(np.int32) @ b.numpy().astype(np.int32).T
    a_npu, b_npu = a.to(DEVICE), b.to(DEVICE)

    # 1. NoQuant INT32 -> INT32 with padded stride.
    out_i32 = torch.full((64, 144), 777, dtype=torch.int32, device=DEVICE)
    _cube_s8_gemm_kernel[(1, )](
        a_npu,
        b_npu,
        out_i32,
        0,
        64,
        128,
        512,
        144,
        QUANT_MODE_NO_QUANT,
        False,
        num_warps=1,
        enable_legacy_insert_load_store_for_mix_cv=True,
    )
    actual_i32 = out_i32.cpu().numpy()
    np.testing.assert_array_equal(actual_i32[:, :128], ref_i32)
    np.testing.assert_array_equal(actual_i32[:, 128:], 777)

    # 2. DEQF16 INT32 -> FP16 across positive, negative, zero scales and ReLU.
    for scale, relu in ((1.0 / 512.0, False), (-1.0 / 512.0, True), (0.0, False), (1.0 / 1024.0, True)):
        bits = _encode_deq_scalar(scale)
        eff = struct.unpack("f", struct.pack("I", bits))[0]
        expected = np.maximum(ref_i32.astype(np.float32), 0.0) if relu else ref_i32.astype(np.float32)
        expected = (expected * eff).astype(np.float16)
        out_f16 = torch.full((64, 144), 123.0, dtype=torch.float16, device=DEVICE)
        _cube_s8_gemm_kernel[(1, )](
            a_npu,
            b_npu,
            out_f16,
            bits,
            64,
            128,
            512,
            144,
            QUANT_MODE_DEQF16,
            relu,
            num_warps=1,
            enable_legacy_insert_load_store_for_mix_cv=True,
        )
        actual_f16 = out_f16.cpu().numpy()
        np.testing.assert_array_equal(actual_f16[:, :128], expected)
        np.testing.assert_array_equal(actual_f16[:, 128:], np.float16(123.0))


def test_cube_block_ptr_gm_abi():
    gen = torch.Generator().manual_seed(202617)
    a = torch.randint(-64, 64, (96, 192), dtype=torch.int8, generator=gen)
    b = torch.randint(-64, 64, (144, 192), dtype=torch.int8, generator=gen)
    a_off_m, b_off_n, k_off = 32, 16, 64
    c_off_m, c_off_n = 16, 32
    m, n, k = 64, 128, 128

    ref = a[a_off_m:a_off_m + m, k_off:k_off + k].numpy().astype(np.int32) @ (
        b[b_off_n:b_off_n + n, k_off:k_off + k].numpy().astype(np.int32).T)
    out = torch.full((96, 192), -555, dtype=torch.int32, device=DEVICE)
    _cube_s8_block_ptr_gemm_kernel[(1, )](
        a.to(DEVICE),
        b.to(DEVICE),
        out,
        96,
        144,
        96,
        192,
        192,
        a_off_m,
        b_off_n,
        k_off,
        c_off_m,
        c_off_n,
        m,
        n,
        k,
        num_warps=1,
        enable_legacy_insert_load_store_for_mix_cv=True,
    )
    actual = out.cpu().numpy()
    np.testing.assert_array_equal(actual[c_off_m:c_off_m + m, c_off_n:c_off_n + n], ref)
    mask = np.ones_like(actual, dtype=bool)
    mask[c_off_m:c_off_m + m, c_off_n:c_off_n + n] = False
    np.testing.assert_array_equal(actual[mask], -555)


def test_cube_bf16_gemm_and_fixpipe():
    gen = torch.Generator().manual_seed(202613)
    a = torch.randn((64, 64), dtype=torch.bfloat16, generator=gen) * 0.5
    b = torch.randn((128, 64), dtype=torch.bfloat16, generator=gen) * 0.5
    ref = a.float() @ b.float().T
    out = torch.empty((64, 128), dtype=torch.float32, device=DEVICE)
    _cube_bf16_gemm_kernel[(1, )](
        a.to(DEVICE),
        b.to(DEVICE),
        out,
        64,
        128,
        64,
        QUANT_MODE_NO_QUANT,
        num_warps=1,
        enable_legacy_insert_load_store_for_mix_cv=True,
    )
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-2, atol=1e-4)


def test_cube_paged_pv_transpose():
    gen = torch.Generator().manual_seed(202614)
    p = torch.randint(0, 128, (64, 128), dtype=torch.int8, generator=gen)
    v_pages = torch.randint(-64, 64, (8, 64, 512), dtype=torch.int8, generator=gen)
    page_ids = torch.tensor([5, 2], dtype=torch.int32)
    v_cat = torch.cat([v_pages[5], v_pages[2]], dim=0)

    scale = 1.0 / 2048.0
    bits = _encode_deq_scalar(scale)
    eff = struct.unpack("f", struct.pack("I", bits))[0]
    expected = ((p.numpy().astype(np.int32) @ v_cat.numpy().astype(np.int32)).astype(np.float32) * eff).astype(
        np.float16)

    out = torch.empty((64, 512), dtype=torch.float16, device=DEVICE)
    _cube_paged_pv_transpose_kernel[(1, )](
        p.to(DEVICE),
        v_pages.to(DEVICE),
        page_ids.to(DEVICE),
        out,
        bits,
        64,
        128,
        512,
        64,
        num_warps=1,
        enable_legacy_insert_load_store_for_mix_cv=True,
    )
    np.testing.assert_array_equal(out.cpu().numpy(), expected)


def test_mix_cv_cube_and_vector():
    gen = torch.Generator().manual_seed(202615)
    a = torch.randint(-64, 64, (64, 128), dtype=torch.int8, generator=gen)
    b = torch.randint(-64, 64, (128, 128), dtype=torch.int8, generator=gen)
    scale = 1.0 / 128.0
    bits = _encode_deq_scalar(scale)
    eff = struct.unpack("f", struct.pack("I", bits))[0]
    fp16_ref = ((a.numpy().astype(np.int32) @ b.numpy().astype(np.int32).T).astype(np.float32) * eff).astype(np.float16)
    out_ref = fp16_ref.astype(np.float32) * np.float32(0.5) + np.float32(1.0)

    ws = torch.empty((64, 128), dtype=torch.float16, device=DEVICE)
    out = torch.empty((64, 128), dtype=torch.float32, device=DEVICE)
    _mix_cv_cube_and_vector_kernel[(1, )](
        a.to(DEVICE),
        b.to(DEVICE),
        ws,
        out,
        bits,
        64,
        128,
        128,
        num_warps=1,
        enable_auto_bind_sub_block=False,
        disable_auto_inject_block_sync=True,
        enable_legacy_insert_load_store_for_mix_cv=True,
        multibuffer=False,
    )
    np.testing.assert_array_equal(out.cpu().numpy(), out_ref)


@triton.jit
def _fixpipe_pipelined_nd_and_deq_kernel(
    A_ptr,
    B_ptr,
    Scales_ptr,
    Out_nd_ptr,
    Out_deq_ptr,
):
    a_l1 = tle.dsa.alloc([16, 128, 32], tl.int8, tle.dsa.ascend.L1)
    b_l1 = tle.dsa.alloc([16, 64, 32], tl.int8, tle.dsa.ascend.L1)
    c0 = tle.dsa.alloc([128, 64], tl.int32, tle.dsa.ascend.L0C)

    at = tle_raw.call("ascend_data_copy_gm2l1_nd2nz", A_ptr, 1, 128, 128, 0, 128, 128, 1, 0,
                      out=tle.dsa.to_tensor(a_l1, writable=True))
    tle.dsa.to_buffer(at, bind_buffer=a_l1)
    bt = tle_raw.call("ascend_data_copy_gm2l1_nd2nz", B_ptr, 1, 64, 128, 0, 128, 64, 1, 0,
                      out=tle.dsa.to_tensor(b_l1, writable=True))
    tle.dsa.to_buffer(bt, bind_buffer=b_l1)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE2, TILE_PIPE_MTE1, 0)

    ar = tle.dsa.to_tensor(a_l1, writable=False)
    br = tle.dsa.to_tensor(b_l1, writable=False)
    for m_blk in tl.static_range(0, 8):
        tle_raw.call("ascend_load_data_l12l0a", m_blk * 4 * 512, ar, m_blk, 0, 8, False, 4, 0, 0)
    for kb in tl.static_range(0, 4):
        tle_raw.call("ascend_load_data_l12l0b", kb * 4 * 512, br, kb * 4, 0, 1, False, 4, 0, 0)
    tle.dsa.tile_set_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 0)
    tle.dsa.tile_wait_flag(TILE_PIPE_MTE1, TILE_PIPE_M, 0)

    ct = tle_raw.call("ascend_mmad_s8", 0, 0, 128, 64, 128, False, 0, False, False, False, 0, False, False, True,
                      out=tle.dsa.to_tensor(c0, writable=True))
    tle.dsa.to_buffer(ct, bind_buffer=c0)
    cf = tle.dsa.to_tensor(c0, writable=False)

    # Back-to-back alternating ndNum=2 and ndNum=1 transfers without PIPE_FIX barrier.
    for it in range(8):
        base = Out_nd_ptr + it.to(tl.int64) * 3 * 4096
        tle_raw.call("ascend_fixpipe_l0c2gm", base, cf, 64, 64, 128, 64, QUANT_MODE_NO_QUANT, 0, 2, 4, 4096, False, 0,
                     False)
        tle_raw.call("ascend_fixpipe_l0c2gm", base + 2 * 4096, cf, 64, 64, 128, 64, QUANT_MODE_NO_QUANT, 0, 1, 0, 0,
                     False, 0, False)

    # Back-to-back DEQF16 transfers with distinct deqScalars without PIPE_FIX barrier.
    for it in range(16):
        sc = tl.load(Scales_ptr + it).to(tl.uint64)
        tle_raw.call("ascend_fixpipe_l0c2gm", Out_deq_ptr + it.to(tl.int64) * 8192, cf, 64, 128, 128, 64,
                     QUANT_MODE_DEQF16, sc, 1, 0, 0, False, 0, False)
    tle.dsa.tile_pipe_barrier(TILE_PIPE_FIX)


def test_fixpipe_back_to_back_pipelined():
    gen = torch.Generator().manual_seed(202616)
    a = torch.randint(-32, 32, (128, 128), dtype=torch.int8, generator=gen)
    b = torch.randint(-32, 32, (64, 128), dtype=torch.int8, generator=gen)
    ref_full = a.numpy().astype(np.int32) @ b.numpy().astype(np.int32).T
    ref0, ref1 = ref_full[:64], ref_full[64:]

    scales = [((-1)**i) * (2.0**(-(i % 6) - 4)) for i in range(16)]
    scale_bits = [_encode_deq_scalar(s) for s in scales]
    scales_npu = torch.tensor(scale_bits, dtype=torch.int64, device=DEVICE)

    out_nd = torch.full((8 * 3 * 4096 + 4096, ), -777, dtype=torch.int32, device=DEVICE)
    out_deq = torch.empty((16, 128, 64), dtype=torch.float16, device=DEVICE)
    _fixpipe_pipelined_nd_and_deq_kernel[(1, )](
        a.to(DEVICE),
        b.to(DEVICE),
        scales_npu,
        out_nd,
        out_deq,
        num_warps=1,
        enable_auto_bind_sub_block=False,
        disable_auto_inject_block_sync=True,
        enable_legacy_insert_load_store_for_mix_cv=True,
        multibuffer=False,
    )
    out_nd_cpu = out_nd.cpu().numpy()
    for it in range(8):
        base = it * 3 * 4096
        np.testing.assert_array_equal(out_nd_cpu[base:base + 4096].reshape(64, 64), ref0)
        np.testing.assert_array_equal(out_nd_cpu[base + 4096:base + 8192].reshape(64, 64), ref1)
        np.testing.assert_array_equal(out_nd_cpu[base + 8192:base + 12288].reshape(64, 64), ref0)
    np.testing.assert_array_equal(out_nd_cpu[8 * 3 * 4096:], -777)

    out_deq_cpu = out_deq.cpu().numpy()
    for it, bits in enumerate(scale_bits):
        eff = struct.unpack("f", struct.pack("I", bits))[0]
        expected = (ref_full.astype(np.float32) * eff).astype(np.float16)
        np.testing.assert_array_equal(out_deq_cpu[it], expected)


def test_cube_custom_op_validation():
    from triton.experimental.tle.language.dsa.ascend.custom_ops.registry import (
        data_copy_gm2l1_nd2nz,
        fixpipe_l0c2gm,
        load_data_l12l0a,
        mmad_s8,
    )

    class _FakeTensor:

        def __init__(self, shape, dtype):
            self.shape = shape
            self.dtype = dtype
            self.type = tl.block_type(dtype, list(shape)) if shape else dtype

    class _FakePtr:

        def __init__(self, elem_dtype, block_shape=None):
            pointee = tl.block_type(elem_dtype, list(block_shape)) if block_shape is not None else elem_dtype
            self.type = tl.pointer_type(pointee)
            self.dtype = self.type
            self.shape = ()

    assert data_copy_gm2l1_nd2nz.pipe == al.PIPE.PIPE_MTE2
    assert fixpipe_l0c2gm.pipe == al.PIPE.PIPE_FIX

    # Valid symbol dispatch for scalar GM pointers and 2D block pointers.
    op_nd1 = data_copy_gm2l1_nd2nz(_FakePtr(tl.int8), 1, 16, 32, 0, 32, 16, 1, 0, out=_FakeTensor((16, 32), tl.int8))
    assert op_nd1.symbol == "custom_data_copy_gm2l1_nd2nz_b8_s1_d2"
    op_nd2 = data_copy_gm2l1_nd2nz(_FakePtr(tl.bfloat16, (16, 32)), 1, 16, 32, 0, 32, 16, 1, 0,
                                   out=_FakeTensor((1, 2, 16, 16), tl.bfloat16))
    assert op_nd2.symbol == "custom_data_copy_gm2l1_nd2nz_b16_s2_d4"
    op_fp1 = fixpipe_l0c2gm(_FakePtr(tl.float16), _FakeTensor((2, 16, 16), tl.int32), 32, 16, 16, 32,
                            int(QUANT_MODE_DEQF16.value), 0, 1, 0, 0, False, 0, False)
    assert op_fp1.symbol == "custom_fixpipe_l0c2gm_s32_deqf16_d1_s3"
    op_fp2 = fixpipe_l0c2gm(_FakePtr(tl.int32, (16, 32)), _FakeTensor((16, 32), tl.int32), 32, 16, 16, 32,
                            int(QUANT_MODE_NO_QUANT.value), 0, 1, 0, 0, False, 0, False)
    assert op_fp2.symbol == "custom_fixpipe_l0c2gm_s32_noquant_d2_s2"

    # Negative validation checks.
    with pytest.raises(AssertionError, match="requires an L1 out buffer"):
        data_copy_gm2l1_nd2nz(_FakePtr(tl.int8), 1, 16, 32, 0, 32, 16, 1, 0, out=None)

    with pytest.raises(AssertionError, match="GM pointer or 1D/2D block pointer"):
        data_copy_gm2l1_nd2nz(0, 1, 16, 32, 0, 32, 16, 1, 0, out=_FakeTensor((16, 32), tl.int8))

    with pytest.raises(AssertionError, match="GM pointer or 1D/2D block pointer"):
        data_copy_gm2l1_nd2nz(_FakeTensor((16, ), tl.pointer_type(tl.int8)), 1, 16, 32, 0, 32, 16, 1, 0,
                              out=_FakeTensor((16, 32), tl.int8))

    with pytest.raises(AssertionError, match="1D/2D GM block pointers"):
        data_copy_gm2l1_nd2nz(_FakePtr(tl.int8, (2, 16, 32)), 1, 16, 32, 0, 32, 16, 1, 0,
                              out=_FakeTensor((16, 32), tl.int8))

    with pytest.raises(AssertionError, match="to match out dtype"):
        data_copy_gm2l1_nd2nz(_FakePtr(tl.bfloat16), 1, 16, 32, 0, 32, 16, 1, 0, out=_FakeTensor((16, 32), tl.int8))

    with pytest.raises(AssertionError, match="does not support dtype"):
        data_copy_gm2l1_nd2nz(_FakePtr(tl.float32), 1, 16, 32, 0, 32, 16, 1, 0, out=_FakeTensor((16, 32), tl.float32))

    with pytest.raises(AssertionError, match="compile-time addrMode=0"):
        load_data_l12l0a(0, _FakeTensor((16, 32), tl.int8), 0, 0, 1, False, 1, 0, 1)

    with pytest.raises(AssertionError, match="compile-time addrMode=0"):
        load_data_l12l0a(0, _FakeTensor((16, 32), tl.int8), 0, 0, 1, False, 1, 0, _FakeTensor((), tl.uint8))

    with pytest.raises(AssertionError, match="does not support dtype"):
        load_data_l12l0a(0, _FakeTensor((16, 32), tl.float16), 0, 0, 1, False, 1, 0, 0)

    with pytest.raises(AssertionError, match="structured sparsity"):
        mmad_s8(0, 0, 16, 16, 32, False, 0, True, False, False, 0, False, False, True, out=_FakeTensor((16, 16),
                                                                                                       tl.int32))

    with pytest.raises(AssertionError, match="compile-time fmOffset=0"):
        mmad_s8(0, 0, 16, 16, 32, False, _FakeTensor((), tl.int32), False, False, False, 0, False, False, True,
                out=_FakeTensor((16, 16), tl.int32))

    with pytest.raises(AssertionError, match="GM pointer or 1D/2D block pointer"):
        fixpipe_l0c2gm(0, _FakeTensor((16, 16), tl.int32), 16, 16, 16, 16, int(QUANT_MODE_NO_QUANT.value), 0, 1, 0, 0,
                       False, 0, False)

    with pytest.raises(AssertionError, match="unsupported"):
        fixpipe_l0c2gm(_FakePtr(tl.int32), _FakeTensor((16, 16), tl.int32), 16, 16, 16, 16, 1, 0, 1, 0, 0, False, 0,
                       False)

    with pytest.raises(AssertionError, match="requires fp16 GM dst pointer"):
        fixpipe_l0c2gm(_FakePtr(tl.int32), _FakeTensor((16, 16), tl.int32), 16, 16, 16, 16,
                       int(QUANT_MODE_DEQF16.value), 0, 1, 0, 0, False, 0, False)

    with pytest.raises(AssertionError, match="compile-time isChannelSplit=False"):
        fixpipe_l0c2gm(_FakePtr(tl.float32), _FakeTensor((16, 16), tl.float32), 16, 16, 16, 16,
                       int(QUANT_MODE_NO_QUANT.value), 0, 1, 0, 0, False, 0, True)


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


if __name__ == "__main__":
    main()
