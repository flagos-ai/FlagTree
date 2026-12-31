"""
Group GEMM
============================
This group gemm kernel launches a fixed number of CTA to compute a group
of gemms. The scheduling is static and we do it on device.
"""

# Copyright (c) 2023 - 2025 NVIDIA Corporation & Affiliates. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
# CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

from functools import lru_cache
from typing import Optional
import sys
import torch

import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton.tools.tensor_descriptor import TensorDescriptor

DEVICE = triton.runtime.driver.active.get_active_torch_device()


def is_cuda():
    return triton.runtime.driver.active.get_current_target().backend == "cuda"


def supports_tma():
    return is_cuda() and torch.cuda.get_device_capability()[0] >= 9


def num_sms():
    if is_cuda():
        return torch.cuda.get_device_properties("cuda").multi_processor_count
    return 148


@triton.autotune(
    configs=[
        triton.Config({
            'BLOCK_SIZE_M': 128,
            'BLOCK_SIZE_N': 128,
            'BLOCK_SIZE_K': 32,
            'NUM_SM': 84,
        }),
        triton.Config({
            'BLOCK_SIZE_M': 128,
            'BLOCK_SIZE_N': 128,
            'BLOCK_SIZE_K': 32,
            'NUM_SM': 128,
        }),
        triton.Config({
            'BLOCK_SIZE_M': 64,
            'BLOCK_SIZE_N': 64,
            'BLOCK_SIZE_K': 32,
            'NUM_SM': 84,
        }),
        triton.Config({
            'BLOCK_SIZE_M': 64,
            'BLOCK_SIZE_N': 64,
            'BLOCK_SIZE_K': 32,
            'NUM_SM': 128,
        }),
        triton.Config({
            'BLOCK_SIZE_M': 128,
            'BLOCK_SIZE_N': 128,
            'BLOCK_SIZE_K': 64,
            'NUM_SM': num_sms(),
        }),
        triton.Config({
            'BLOCK_SIZE_M': 64,
            'BLOCK_SIZE_N': 128,
            'BLOCK_SIZE_K': 64,
            'NUM_SM': num_sms(),
        }),
    ] if '--only_unit_test' not in sys.argv else [
        triton.Config({
            'BLOCK_SIZE_M': 128,
            'BLOCK_SIZE_N': 128,
            'BLOCK_SIZE_K': 64,
            'NUM_SM': num_sms(),
        }),
    ],
    key=['group_size'],
)
@triton.jit
def grouped_matmul_kernel(
    # device tensor of matrices pointers
    group_a_ptrs,
    group_b_ptrs,
    group_c_ptrs,
    # device tensor of gemm sizes. its shape is [group_size, 3]
    # dim 0 is group_size, dim 1 is the values of <M, N, K> of each gemm
    group_gemm_sizes,
    # device tensor of leading dimension sizes. its shape is [group_size, 3]
    # dim 0 is group_size, dim 1 is the values of <lda, ldb, ldc> of each gemm
    g_lds,
    # number of gemms
    group_size,
    # number of virtual SM
    NUM_SM: tl.constexpr,
    # tile sizes
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    last_problem_end = 0
    for g in range(group_size):
        # get the gemm size of the current problem
        gm = tl.load(group_gemm_sizes + g * 3)
        gn = tl.load(group_gemm_sizes + g * 3 + 1)
        gk = tl.load(group_gemm_sizes + g * 3 + 2)
        num_m_tiles = tl.cdiv(gm, BLOCK_SIZE_M)
        num_n_tiles = tl.cdiv(gn, BLOCK_SIZE_N)
        num_tiles = num_m_tiles * num_n_tiles
        # iterate through the tiles in the current gemm problem
        while (tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles):
            # pick up a tile from the current gemm problem
            k = gk
            lda = tl.load(g_lds + g * 3)
            ldb = tl.load(g_lds + g * 3 + 1)
            ldc = tl.load(g_lds + g * 3 + 2)
            a_ptr = tl.load(group_a_ptrs + g).to(tl.pointer_type(tl.float16))
            b_ptr = tl.load(group_b_ptrs + g).to(tl.pointer_type(tl.float16))
            c_ptr = tl.load(group_c_ptrs + g).to(tl.pointer_type(tl.float16))
            # figure out tile coordinates
            tile_idx_in_gemm = tile_idx - last_problem_end
            tile_m_idx = tile_idx_in_gemm // num_n_tiles
            tile_n_idx = tile_idx_in_gemm % num_n_tiles

            # do regular gemm here
            offs_am = tile_m_idx * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            offs_bn = tile_n_idx * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            offs_k = tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = a_ptr + offs_am[:, None] * lda + offs_k[None, :]
            b_ptrs = b_ptr + offs_k[:, None] * ldb + offs_bn[None, :]
            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
            for kk in range(0, tl.cdiv(k, BLOCK_SIZE_K)):
                # hint to Triton compiler to do proper loop pipelining
                tl.multiple_of(a_ptrs, [16, 16])
                tl.multiple_of(b_ptrs, [16, 16])
                # assume full tile for now
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
                accumulator += tl.dot(a, b)
                a_ptrs += BLOCK_SIZE_K
                b_ptrs += BLOCK_SIZE_K * ldb
            c = accumulator.to(tl.float16)

            offs_cm = tile_m_idx * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            offs_cn = tile_n_idx * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            c_ptrs = c_ptr + ldc * offs_cm[:, None] + offs_cn[None, :]

            # assumes full tile for now
            tl.store(c_ptrs, c)

            # go to the next tile by advancing NUM_SM
            tile_idx += NUM_SM

        # get ready to go to the next gemm problem
        last_problem_end = last_problem_end + num_tiles


def group_gemm_fn(group_A, group_B):
    assert len(group_A) == len(group_B)
    group_size = len(group_A)

    A_addrs = []
    B_addrs = []
    C_addrs = []
    g_sizes = []
    g_lds = []
    group_C = []
    for i in range(group_size):
        A = group_A[i]
        B = group_B[i]
        assert A.shape[1] == B.shape[0]
        M, K = A.shape
        K, N = B.shape
        C = torch.empty((M, N), device=DEVICE, dtype=A.dtype)
        group_C.append(C)
        A_addrs.append(A.data_ptr())
        B_addrs.append(B.data_ptr())
        C_addrs.append(C.data_ptr())
        g_sizes += [M, N, K]
        g_lds += [A.stride(0), B.stride(0), C.stride(0)]

    # note these are device tensors
    d_a_ptrs = torch.tensor(A_addrs, device=DEVICE)
    d_b_ptrs = torch.tensor(B_addrs, device=DEVICE)
    d_c_ptrs = torch.tensor(C_addrs, device=DEVICE)
    d_g_sizes = torch.tensor(g_sizes, dtype=torch.int32, device=DEVICE)
    d_g_lds = torch.tensor(g_lds, dtype=torch.int32, device=DEVICE)
    # we use a fixed number of CTA, and it's auto-tunable
    grid = lambda META: (META['NUM_SM'], )
    grouped_matmul_kernel[grid](
        d_a_ptrs,
        d_b_ptrs,
        d_c_ptrs,
        d_g_sizes,
        d_g_lds,
        group_size,
    )

    return group_C


tma_configs = [
    triton.Config({'BLOCK_SIZE_M': BM, 'BLOCK_SIZE_N': BN, 'BLOCK_SIZE_K' : BK}, num_stages=s, num_warps=w) \
    for BM in [128]\
    for BN in [128, 256]\
    for BK in [64, 128]\
    for s in ([3, 4])\
    for w in [4, 8]\
]


@triton.autotune(
    tma_configs,
    key=['group_a_ptrs', 'group_b_ptrs', 'gropup_c_ptrs', 'group_size'],
)
@triton.jit
def grouped_matmul_tma_kernel(
    # device tensor of matrices pointers
    group_a_ptrs,
    group_b_ptrs,
    group_c_ptrs,
    # device tensor of gemm sizes. its shape is [group_size, 3]
    # dim 0 is group_size, dim 1 is the values of <M, N, K> of each gemm
    group_gemm_sizes,
    # device tensor of leading dimension sizes. its shape is [group_size, 3]
    # dim 0 is group_size, dim 1 is the values of <lda, ldb, ldc> of each gemm
    g_lds,
    # number of gemms
    group_size,
    # number of virtual SM
    NUM_SM: tl.constexpr,
    # tile sizes
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    # is the output FP8 or FP16
    FP8: tl.constexpr,
):
    dtype = tl.float8e4nv if FP8 else tl.float16
    tile_idx = tl.program_id(0)
    last_problem_end = 0
    for g in range(group_size):
        # get the gemm size of the current problem
        gm = tl.load(group_gemm_sizes + g * 3)
        gn = tl.load(group_gemm_sizes + g * 3 + 1)
        gk = tl.load(group_gemm_sizes + g * 3 + 2)
        num_m_tiles = tl.cdiv(gm, BLOCK_SIZE_M)
        num_n_tiles = tl.cdiv(gn, BLOCK_SIZE_N)
        num_tiles = num_m_tiles * num_n_tiles
        if tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles:
            # pick up a tile from the current gemm problem
            lda = tl.load(g_lds + g * 3)
            ldb = tl.load(g_lds + g * 3 + 1)
            ldc = tl.load(g_lds + g * 3 + 2)

            a_ptr = tl.load(group_a_ptrs + g).to(tl.pointer_type(dtype))
            b_ptr = tl.load(group_b_ptrs + g).to(tl.pointer_type(dtype))
            c_ptr = tl.load(group_c_ptrs + g).to(tl.pointer_type(dtype))

            a_desc = tl.make_tensor_descriptor(
                a_ptr,
                shape=[gm, gk],
                strides=[lda, 1],
                block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
            )

            b_desc = tl.make_tensor_descriptor(
                b_ptr,
                shape=[gn, gk],
                strides=[ldb, 1],
                block_shape=[BLOCK_SIZE_N, BLOCK_SIZE_K],
            )
            c_desc = tl.make_tensor_descriptor(
                c_ptr,
                shape=[gm, gn],
                strides=[ldc, 1],
                block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_N],
            )

            # iterate through the tiles in the current gemm problem
            while (tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles):
                k = gk
                # figure out tile coordinates
                tile_idx_in_gemm = tile_idx - last_problem_end
                tile_m_idx = tile_idx_in_gemm // num_n_tiles
                tile_n_idx = tile_idx_in_gemm % num_n_tiles

                # do regular gemm here
                offs_am = tile_m_idx * BLOCK_SIZE_M
                offs_bn = tile_n_idx * BLOCK_SIZE_N

                accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
                for kk in range(0, tl.cdiv(k, BLOCK_SIZE_K)):
                    a = a_desc.load([offs_am, kk * BLOCK_SIZE_K])
                    b = b_desc.load([offs_bn, kk * BLOCK_SIZE_K])
                    accumulator += tl.dot(a, b.T)

                offs_cm = tile_m_idx * BLOCK_SIZE_M
                offs_cn = tile_n_idx * BLOCK_SIZE_N

                c = accumulator.to(dtype)
                c_desc.store([offs_cm, offs_cn], c)

                # go to the next tile by advancing NUM_SM
                tile_idx += NUM_SM

        # get ready to go to the next gemm problem
        last_problem_end = last_problem_end + num_tiles


def group_gemm_tma_fn(group_A, group_B):

    assert supports_tma()

    assert len(group_A) == len(group_B)
    group_size = len(group_A)

    A_addrs = []
    B_addrs = []
    C_addrs = []
    g_sizes = []
    g_lds = []
    group_C = []
    for i in range(group_size):
        A = group_A[i]
        B = group_B[i]
        assert A.shape[1] == B.shape[1]
        M, K = A.shape
        N, K = B.shape
        C = torch.empty((M, N), device=DEVICE, dtype=A.dtype)
        group_C.append(C)
        A_addrs.append(A.data_ptr())
        B_addrs.append(B.data_ptr())
        C_addrs.append(C.data_ptr())
        g_sizes += [M, N, K]
        g_lds += [A.stride(0), B.stride(0), C.stride(0)]
    # note these are device tensors
    d_a_ptrs = torch.tensor(A_addrs, device=DEVICE)
    d_b_ptrs = torch.tensor(B_addrs, device=DEVICE)
    d_c_ptrs = torch.tensor(C_addrs, device=DEVICE)
    d_g_sizes = torch.tensor(g_sizes, dtype=torch.int32, device=DEVICE)
    d_g_lds = torch.tensor(g_lds, dtype=torch.int32, device=DEVICE)

    # we use a fixed number of CTA, and it's auto-tunable

    # TMA descriptors require a global memory allocation
    def alloc_fn(size: int, alignment: int, stream: Optional[int]):
        return torch.empty(size, device="cuda", dtype=torch.int8)

    triton.set_allocator(alloc_fn)

    grid = lambda META: (META['NUM_SM'], )
    grouped_matmul_tma_kernel[grid](d_a_ptrs, d_b_ptrs, d_c_ptrs, d_g_sizes, d_g_lds, group_size,
                                    FP8=torch.float8_e4m3fn == group_A[0].dtype, NUM_SM=num_sms())
    return group_C


@triton.jit
def grouped_matmul_scheduler(
    group_m_prefix, group_size,
    NUM_SM: tl.constexpr,
    NUM_SCHEDULER_STAGES: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    N: tl.constexpr,
    scheduler_slot,
    full_scheduler,
    empty_scheduler
):
        tile_idx = tl.program_id(0)
        last_problem_end = 0
        count = 0
    
        for g in range(group_size):    
            am_start = tl.load(group_m_prefix + g)
            gm = tl.load(group_m_prefix + g + 1) - am_start
            num_m_tiles = tl.cdiv(gm, BLOCK_SIZE_M)
            num_n_tiles = tl.cdiv(N, BLOCK_SIZE_N)
            num_tiles = num_m_tiles * num_n_tiles
    
            while (tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles):

                tile_idx_in_gemm = tile_idx - last_problem_end
                num_pid_in_group = GROUP_SIZE_M * num_n_tiles
                group_id = tile_idx_in_gemm // num_pid_in_group
                first_pid_m = group_id * GROUP_SIZE_M
                group_size_m = min(num_m_tiles - first_pid_m, GROUP_SIZE_M)
                pid_in_group = tile_idx_in_gemm % num_pid_in_group
                tile_m_idx = first_pid_m + (pid_in_group % group_size_m)
                tile_n_idx = pid_in_group // group_size_m

                buf, phase = get_buf_phase(count, NUM_SCHEDULER_STAGES)

                tle.gpu.barrier_wait(empty_scheduler[buf], phaseIdx=phase)

                slot = scheduler_slot.slot(buf)
                tile_m_idx_ptr = tle.gpu.local_ptr(slot, (0,))
                tile_n_idx_ptr = tle.gpu.local_ptr(slot, (1,))
                group_idx_ptr = tle.gpu.local_ptr(slot, (2,))
                valid_ptr = tle.gpu.local_ptr(slot, (3,))

                tl.store(tile_m_idx_ptr, tile_m_idx)
                tl.store(tile_n_idx_ptr, tile_n_idx)
                tl.store(group_idx_ptr, g)
                tl.store(valid_ptr, 1)

                tle.gpu.barrier_arrive(full_scheduler[buf], phaseIdx=phase)
                count += 1

                tile_idx += NUM_SM

            last_problem_end = last_problem_end + num_tiles

        buf, phase = get_buf_phase(count, NUM_SCHEDULER_STAGES)
        
        tle.gpu.barrier_wait(empty_scheduler[buf], phaseIdx=phase)
        
        slot = scheduler_slot.slot(buf)
        valid_ptr = tle.gpu.local_ptr(slot, (3,))
        tl.store(valid_ptr, 0)
        tle.gpu.barrier_arrive(full_scheduler[buf], phaseIdx=phase)


@triton.jit
def next_tile_valid(
    scheduler_count,
    full_scheduler,
    scheduler_slot,
    NUM_SCHEDULER_STAGES: tl.constexpr,
):
    buf, phase = get_buf_phase(scheduler_count, NUM_SCHEDULER_STAGES)
    tle.gpu.barrier_wait(full_scheduler[buf], phaseIdx=phase)
    slot = scheduler_slot.slot(buf)
    valid_ptr = tle.gpu.local_ptr(slot, (3,))
    valid = tl.load(valid_ptr)
    return valid != 0

@triton.jit
def get_buf_phase(count, STAGES: tl.constexpr):
    buf = count % STAGES
    phase = (count // STAGES) & 1
    return buf, phase

@triton.jit
def get_tile_info(scheduler_slots, scheduler_buf):
    slot = scheduler_slots.slot(scheduler_buf)
    tile_m_idx = tl.load(tle.gpu.local_ptr(slot, (0,)))
    tile_n_idx = tl.load(tle.gpu.local_ptr(slot, (1,)))
    group_idx = tl.load(tle.gpu.local_ptr(slot, (2,)))
    return tile_m_idx, tile_n_idx, group_idx


@triton.jit
def grouped_matmul_tma_hostDesc_producer(
    a_desc, b_desc,
    group_m_prefix,
    NUM_STAGES: tl.constexpr,
    NUM_SCHEDULER_STAGES: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    a_slots, b_slots,
    full_a, empty_a, full_b, empty_b,
    scheduler_slot,
    full_scheduler,
):
    scheduler_count = 0
    write_count = 0
    while (next_tile_valid(
        scheduler_count, full_scheduler, scheduler_slot, NUM_SCHEDULER_STAGES)):

        scheduler_buf = scheduler_count % NUM_SCHEDULER_STAGES
        tile_m_idx, tile_n_idx, g = get_tile_info(scheduler_slot, scheduler_buf)
        
        am_start = tl.load(group_m_prefix + g)
        bn_start = g * N
        row_a = am_start + tile_m_idx * BLOCK_SIZE_M
        row_b = bn_start + tile_n_idx * BLOCK_SIZE_N

        for kk in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
    
            buf, phase = get_buf_phase(write_count, NUM_STAGES)

            tle.gpu.barrier_wait(empty_a[buf], phaseIdx=phase)
            tle.gpu.barrier_wait(empty_a[buf+NUM_STAGES], phaseIdx=phase)
            tle.gpu.barrier_wait(empty_b[buf], phaseIdx=phase)

            # K-tile column coordinate, shared by A and B.
            col_k = kk * BLOCK_SIZE_K

            # Upper half of the M block -> slot buf.
            tle.gpu.copy(
                a_desc, a_slots.slot(buf),
                [BLOCK_SIZE_M // 2, BLOCK_SIZE_K],
                [row_a, col_k],
                barrier=full_a[buf],
            )
            tle.gpu.copy(
                b_desc, b_slots.slot(buf),
                [BLOCK_SIZE_N, BLOCK_SIZE_K],
                [row_b, col_k],
                barrier=full_b[buf],
            )
            # Lower half of the M block -> slot buf + NUM_STAGES.
            tle.gpu.copy(
                a_desc, a_slots.slot(buf+NUM_STAGES),
                [BLOCK_SIZE_M // 2, BLOCK_SIZE_K],
                [row_a + BLOCK_SIZE_M // 2, col_k],
                barrier=full_a[buf+NUM_STAGES],
            )

            write_count += 1

        scheduler_count += 1


@triton.jit
def grouped_matmul_wgmma_consumer(
    c_desc,
    group_m_prefix,
    NUM_STAGES: tl.constexpr,
    NUM_SCHEDULER_STAGES: tl.constexpr,
    NUM_STORE_STAGES: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    FRAGMENT_SIZE_N: tl.constexpr,
    K: tl.constexpr,
    a_slots, b_slots,
    full_a, empty_a, full_b, empty_b,
    scheduler_slots,
    full_scheduler, empty_scheduler,
    store_slots,
    cid: tl.constexpr,
):
    read_count = 0
    scheduler_count = 0

    while(next_tile_valid(
            scheduler_count, full_scheduler, scheduler_slots, NUM_SCHEDULER_STAGES)):

        accumulator = tl.zeros((BLOCK_SIZE_M//2, BLOCK_SIZE_N), dtype=tl.float32)

        buf, phase = get_buf_phase(read_count, NUM_STAGES)

        tle.gpu.barrier_wait(full_a[buf + cid * NUM_STAGES], phaseIdx=phase)
        tle.gpu.barrier_wait(full_b[buf], phaseIdx=phase)

        accumulator = tle.gpu.wgmma(a_slots.slot(buf + cid * NUM_STAGES), b_slots.slot(buf), accumulator, trans_b=True)

        read_count += 1

        for kk in range(1, tl.cdiv(K, BLOCK_SIZE_K)):

            buf, phase = get_buf_phase(read_count, NUM_STAGES)

            tle.gpu.barrier_wait(full_a[buf + cid * NUM_STAGES], phaseIdx=phase)
            tle.gpu.barrier_wait(full_b[buf], phaseIdx=phase)

            accumulator = tle.gpu.wgmma(a_slots.slot(buf + cid * NUM_STAGES), b_slots.slot(buf), accumulator, trans_b=True)
            accumulator = tle.gpu.wgmma_wait(1, accumulator)

            last_buf, last_phase = get_buf_phase(read_count - 1, NUM_STAGES)

            tle.gpu.barrier_arrive(empty_a[last_buf + cid * NUM_STAGES], phaseIdx=last_phase)
            tle.gpu.barrier_arrive(empty_b[last_buf], phaseIdx=last_phase)

            read_count += 1

        accumulator = tle.gpu.wgmma_wait(0, accumulator)

        last_buf, last_phase = get_buf_phase(read_count - 1, NUM_STAGES)

        tle.gpu.barrier_arrive(empty_a[last_buf + cid * NUM_STAGES], phaseIdx=last_phase)
        tle.gpu.barrier_arrive(empty_b[last_buf], phaseIdx=last_phase)

        scheduler_buf, scheduler_phase = get_buf_phase(scheduler_count, NUM_SCHEDULER_STAGES)

        tile_m_idx, tile_n_idx, g = get_tile_info(scheduler_slots, scheduler_buf)

        cm_start = tl.load(group_m_prefix + g)
        offs_cm = cm_start + tile_m_idx * BLOCK_SIZE_M + cid * (BLOCK_SIZE_M // 2)

        c = accumulator.to(tl.float16)

        for nn in tl.range(0, tl.cdiv(BLOCK_SIZE_N, FRAGMENT_SIZE_N), num_stages=3):
        
            slot_idx = nn % NUM_STORE_STAGES
            store_slot = store_slots.slot(slot_idx).slot(cid)
            store_slot_ptr = tle.gpu.local_ptr(store_slot)
            c_frag = tle.extract_tile(
                c,
                [0, nn],
                [BLOCK_SIZE_M // 2, FRAGMENT_SIZE_N],
                )
            tl.store(store_slot_ptr, c_frag)
                    
            offs_cn = tile_n_idx * BLOCK_SIZE_N + nn * FRAGMENT_SIZE_N
            tle.gpu.copy(
                store_slot, 
                c_desc, 
                [BLOCK_SIZE_M // 2, FRAGMENT_SIZE_N], 
                [offs_cm, offs_cn]
                )

        tle.gpu.barrier_arrive(empty_scheduler[scheduler_buf], phaseIdx=scheduler_phase)
        scheduler_count += 1


wgmma_configs = [
    triton.Config(
        {

            # Tile geometry
            'BLOCK_SIZE_M': 128,
            'BLOCK_SIZE_N': 256,
            'BLOCK_SIZE_K': 64,
            'GROUP_SIZE_M': 16,  # Optimized from 8 (ratio 3.34→2.80, -16%)
            'FRAGMENT_SIZE_N': 32,
            
            # Pipeline buffers
            'NUM_STAGES': 4,
            'NUM_SCHEDULER_STAGES': 4,
            'NUM_STORE_STAGES': 4,
        },
        num_warps=4,       
    )
]


@triton.autotune(
    wgmma_configs,
    key=['group_size'],
)
@triton.jit
def grouped_matmul_tma_wgmma_hostDesc_kernel(
    a_desc, b_desc, c_desc,
    group_m_prefix, group_size,
    NUM_SM: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    NUM_SCHEDULER_STAGES: tl.constexpr,
    NUM_STORE_STAGES: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    FRAGMENT_SIZE_N: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
):
    a_smem = tle.gpu.alloc(
        (NUM_STAGES*2, BLOCK_SIZE_M//2, BLOCK_SIZE_K),
        dtype=tl.float16, layout=None, scope=tle.gpu.smem,
    )
    b_smem = tle.gpu.alloc(
        (NUM_STAGES, BLOCK_SIZE_N, BLOCK_SIZE_K),
        dtype=tl.float16, layout=None, scope=tle.gpu.smem,
    )
    scheduler_smem = tle.gpu.alloc(
        (NUM_SCHEDULER_STAGES, 4),
        dtype=tl.int32, layout=None, scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    store_smem = tle.gpu.alloc(
        (NUM_STORE_STAGES, 2, BLOCK_SIZE_M//2, FRAGMENT_SIZE_N),
        dtype=tl.float16, layout=None, scope=tle.gpu.smem,
    )

    empty_a = tle.gpu.alloc_barriers(num_barriers=NUM_STAGES*2, init=tle.gpu.READY)
    empty_b = tle.gpu.alloc_barriers(num_barriers=NUM_STAGES, arrive_count=2, init=tle.gpu.READY)
    empty_scheduler = tle.gpu.alloc_barriers(num_barriers=NUM_SCHEDULER_STAGES, arrive_count=2, init=tle.gpu.READY)
    full_a = tle.gpu.alloc_barriers(
        num_barriers=NUM_STAGES*2, arrive_count=1,
        expect_bytes=(BLOCK_SIZE_M // 2 * BLOCK_SIZE_K) * 2,
    )
    full_b = tle.gpu.alloc_barriers(
        num_barriers=NUM_STAGES, arrive_count=1,
        expect_bytes=(BLOCK_SIZE_N * BLOCK_SIZE_K) * 2,
    )
    full_scheduler = tle.gpu.alloc_barriers(num_barriers=NUM_SCHEDULER_STAGES)

    tle.gpu.warp_specialize(
        [
            (
                grouped_matmul_wgmma_consumer,
                (
                    c_desc,
                    group_m_prefix,
                    NUM_STAGES, NUM_SCHEDULER_STAGES, NUM_STORE_STAGES,
                    BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
                    FRAGMENT_SIZE_N,
                    K,
                    a_smem, b_smem,
                    full_a, empty_a, full_b, empty_b,
                    scheduler_smem,
                    full_scheduler, empty_scheduler,
                    store_smem,
                    0,
                ),
            ),
            (
                grouped_matmul_wgmma_consumer,
                (
                    c_desc,
                    group_m_prefix,
                    NUM_STAGES, NUM_SCHEDULER_STAGES, NUM_STORE_STAGES,
                    BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
                    FRAGMENT_SIZE_N,
                    K,
                    a_smem, b_smem,
                    full_a, empty_a, full_b, empty_b,
                    scheduler_smem,
                    full_scheduler, empty_scheduler,
                    store_smem,
                    1,
                ),
            ),
            (
                grouped_matmul_tma_hostDesc_producer,
                (
                    a_desc, b_desc,
                    group_m_prefix,
                    NUM_STAGES, NUM_SCHEDULER_STAGES,
                    BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
                    N, K,
                    a_smem, b_smem,
                    full_a, empty_a, full_b, empty_b,
                    scheduler_smem,
                    full_scheduler,
                ),
            ),
            (
                grouped_matmul_scheduler,
                (
                    group_m_prefix, group_size,
                    NUM_SM,
                    NUM_SCHEDULER_STAGES,
                    BLOCK_SIZE_M,
                    BLOCK_SIZE_N,
                    GROUP_SIZE_M,
                    N,
                    scheduler_smem,
                    full_scheduler,
                    empty_scheduler,
                ),
            ),
        ],
        [4, 1, 1],
        [192, 32, 32],
    )


def group_gemm_tma_wgmma_fn(group_A, group_B):
    assert supports_tma()
    assert len(group_A) == len(group_B)
    group_size = len(group_A)

    g_sizes, group_C = [], []

    # Compute offsets and total sizes for contiguous C allocation
    total_elements_C = 0
    offset_C_list = []

    for i in range(group_size):
        A, B = group_A[i], group_B[i]
        assert A.shape[1] == B.shape[1]
        M, K = A.shape
        N, K = B.shape
        g_sizes += [M, N, K]
        offset_C_list.append(total_elements_C)
        total_elements_C += M * N

    # Allocate contiguous C block
    block_C = torch.empty(total_elements_C, device=DEVICE, dtype=group_A[0].dtype)
    for i in range(group_size):
        M = g_sizes[i * 3]
        N = g_sizes[i * 3 + 1]
        group_C.append(block_C[offset_C_list[i] : offset_C_list[i] + M * N].view(M, N))

    # M prefix-sum for the WS path: length group_size+1, prefix[0]=0,
    # prefix[g+1]=prefix[g]+M_g. An empty group (M_g==0) leaves the value
    # unchanged, so group g's A rows are [prefix[g], prefix[g+1]).
    m_prefix = [0]
    for i in range(group_size):
        m_prefix.append(m_prefix[-1] + g_sizes[i * 3])
    d_g_m_prefix = torch.tensor(m_prefix, dtype=torch.int32, device=DEVICE)

    # ---- Host-built TMA descriptors over the WHOLE stacked A / B buffers ----
    # The single-descriptor design requires a common K across groups (so the
    # stacked buffer has a uniform row stride == K).
    total_M = sum(group_A[i].shape[0] for i in range(group_size))
    total_N = sum(group_B[i].shape[0] for i in range(group_size))
    K = group_A[0].shape[1]
    for i in range(group_size):
        assert group_A[i].shape[1] == K and group_B[i].shape[1] == K, \
            "single-descriptor path requires all groups to share the same K"
    # Descriptor geometry must match the single kernel configuration.
    assert len(wgmma_configs) == 1, "host descriptors require a single fixed configuration"
    cfg = wgmma_configs[0].kwargs
    block_m = cfg["BLOCK_SIZE_M"]
    block_n = cfg["BLOCK_SIZE_N"]
    block_k = cfg["BLOCK_SIZE_K"]
    fragment_n = cfg["FRAGMENT_SIZE_N"]

    a_desc = TensorDescriptor(
        group_A[0], shape=[total_M, K], strides=[K, 1],
        block_shape=[block_m // 2, block_k],
    )
    b_desc = TensorDescriptor(
        group_B[0], shape=[total_N, K], strides=[K, 1],
        block_shape=[block_n, block_k],
    )
    # Host-built C descriptor over the WHOLE stacked [ΣM, N] output buffer.
    # Consumers write with absolute row coordinates (group base + tile offset).
    # Each consumer stores a half M-block, so block_shape M is block_m // 2.
    N = group_B[0].shape[0]
    c_desc = TensorDescriptor(
        block_C.view(total_M, N), shape=[total_M, N], strides=[N, 1],
        block_shape=[block_m // 2, fragment_n],
    )

    def alloc_fn(size: int, alignment: int, stream: Optional[int]):
        return torch.empty(size, device="cuda", dtype=torch.int8)
    triton.set_allocator(alloc_fn)
    
    
    grid = lambda META: (META['NUM_SM'],)
    N = group_B[0].shape[0]
    for i in range(group_size):
        assert group_B[i].shape[0] == N, \
            "single-descriptor MoE path requires all experts to share the same N"
    grouped_matmul_tma_wgmma_hostDesc_kernel[grid](
        a_desc, b_desc, c_desc,
        d_g_m_prefix, group_size,
        NUM_SM=num_sms(),
        N=N,
        K=K,
    )
    torch.cuda.synchronize()

    return group_C

group_m = [1024, 512, 256, 128]
group_n = [1024, 512, 256, 128]
group_k = [1024, 512, 256, 128]
group_A = []
group_B = []
group_B_T = []
assert len(group_m) == len(group_n)
assert len(group_n) == len(group_k)
group_size = len(group_m)
for i in range(group_size):
    M = group_m[i]
    N = group_n[i]
    K = group_k[i]
    A = torch.rand((M, K), device=DEVICE, dtype=torch.float16)
    B = torch.rand((K, N), device=DEVICE, dtype=torch.float16)
    B_T = B.T.contiguous()
    group_A.append(A)
    group_B.append(B)
    group_B_T.append(B_T)

tri_out = group_gemm_fn(group_A, group_B)
ref_out = [torch.matmul(a, b) for a, b in zip(group_A, group_B)]
for i in range(group_size):
    assert torch.allclose(ref_out[i], tri_out[i], atol=1e-2, rtol=1e-2)

if supports_tma() and '--only_unit_test' not in sys.argv:
    tri_tma_out = group_gemm_tma_fn(group_A, group_B_T)
    for i in range(group_size):
        assert torch.allclose(ref_out[i], tri_tma_out[i], atol=1e-2, rtol=1e-2)

if '--only_unit_test' in sys.argv:
    sys.exit(0)


# only launch the kernel, no tensor preparation here to remove all overhead
def triton_perf_fn(a_ptrs, b_ptrs, c_ptrs, sizes, lds, group_size):
    grid = lambda META: (META['NUM_SM'], )
    grouped_matmul_kernel[grid](
        a_ptrs,
        b_ptrs,
        c_ptrs,
        sizes,
        lds,
        group_size,
    )


def triton_tma_perf_fn(a_ptrs, b_ptrs, c_ptrs, sizes, lds, group_size, dtype):
    grid = lambda META: (META['NUM_SM'], )
    grouped_matmul_tma_kernel[grid](a_ptrs, b_ptrs, c_ptrs, sizes, lds, group_size, FP8=torch.float8_e4m3fn == dtype,
                                    NUM_SM=num_sms())


def triton_tma_wgmma_perf_fn(block_A, block_B_T, block_C, m_prefix, group_size, N, K):
    # Full stacked tensors share the kernel's fixed tile geometry.
    assert len(wgmma_configs) == 1, "host descriptors require a single fixed configuration"
    cfg = wgmma_configs[0].kwargs
    a_desc = TensorDescriptor.from_tensor(
        block_A, [cfg["BLOCK_SIZE_M"] // 2, cfg["BLOCK_SIZE_K"]])
    b_desc = TensorDescriptor.from_tensor(
        block_B_T, [cfg["BLOCK_SIZE_N"], cfg["BLOCK_SIZE_K"]])
    c_desc = TensorDescriptor.from_tensor(
        block_C, [cfg["BLOCK_SIZE_M"] // 2, cfg["FRAGMENT_SIZE_N"]])

    grid = lambda META: (META['NUM_SM'], )
    grouped_matmul_tma_wgmma_hostDesc_kernel[grid](
        a_desc, b_desc, c_desc,
        m_prefix, group_size,
        NUM_SM=num_sms(), N=N, K=K,
    )


def torch_perf_fn(group_A, group_B):
    for a, b in zip(group_A, group_B):
        torch.matmul(a, b)


@lru_cache(maxsize=1)
def get_benchmark_buffers(group_size, M, N, K):
    # Reuse the same inputs across providers; retain only the latest shape.
    block_A = torch.rand((group_size * M, K), device=DEVICE, dtype=torch.float16)
    block_B_T = torch.rand((group_size * N, K), device=DEVICE, dtype=torch.float16)
    block_B = block_B_T.view(group_size, N, K).transpose(1, 2).contiguous()
    block_C = torch.empty((group_size * M, N), device=DEVICE, dtype=torch.float16)
    return block_A, block_B_T, block_B, block_C


@triton.testing.perf_report(
    triton.testing.Benchmark(
        # argument names to use as an x-axis for the plot
        x_names=['N'],
        x_vals=[2**i for i in range(7, 11)],  # different possible values for `x_name`
        line_arg='provider',
        # argument name whose value corresponds to a different line in the plot
        # possible values for `line_arg``
        line_vals=['cublas', 'triton'] + (['triton-tma', 'triton-tma-wgmma'] if supports_tma() else []),
        # label name for the lines
        line_names=["cuBLAS", "Triton"] + (['Triton + TMA', 'Triton + TMA + WGMMA'] if supports_tma() else []),
        # line styles
        styles=[('green', '-'), ('blue', '-')] + ([('red', '-'), ('purple', '-')] if supports_tma() else []),
        ylabel="runtime(ms)",  # label name for the y-axis
        plot_name="group-gemm-performance",
        # name for the plot. Used also as a file name for saving the plot.
        args={},
    ))
def benchmark_square_matrices(N, provider):
    group_size = 4
    block_A, block_B_T, block_B, block_C = get_benchmark_buffers(group_size, N, N, N)
    group_A = []
    group_B = []
    group_B_T = []
    A_addrs = []
    B_addrs = []
    B_T_addrs = []
    C_addrs = []
    g_sizes = []
    g_lds = []
    group_C = []
    for i in range(group_size):
        A = block_A[i * N:(i + 1) * N]
        B_T = block_B_T[i * N:(i + 1) * N]
        B = block_B[i]
        C = block_C[i * N:(i + 1) * N]
        group_A.append(A)
        group_B.append(B)
        group_B_T.append(B_T)
        group_C.append(C)
        A_addrs.append(A.data_ptr())
        B_addrs.append(B.data_ptr())
        B_T_addrs.append(B_T.data_ptr())
        C_addrs.append(C.data_ptr())
        g_sizes += [N, N, N]
        g_lds += [N, N, N]

    d_a_ptrs = torch.tensor(A_addrs, device=DEVICE)
    d_b_ptrs = torch.tensor(B_addrs, device=DEVICE)
    d_b_t_ptrs = torch.tensor(B_T_addrs, device=DEVICE)
    d_c_ptrs = torch.tensor(C_addrs, device=DEVICE)
    d_g_sizes = torch.tensor(g_sizes, dtype=torch.int32, device=DEVICE)
    d_g_lds = torch.tensor(g_lds, dtype=torch.int32, device=DEVICE)

    quantiles = [0.5, 0.2, 0.8]
    if provider == 'cublas':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: torch_perf_fn(group_A, group_B), quantiles=quantiles)
    if provider == 'triton':
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: triton_perf_fn(d_a_ptrs, d_b_ptrs, d_c_ptrs, d_g_sizes, d_g_lds, group_size), quantiles=quantiles)
    if provider == 'triton-tma':
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: triton_tma_perf_fn(d_a_ptrs, d_b_t_ptrs, d_c_ptrs, d_g_sizes, d_g_lds, group_size, dtype=torch.
                                       float16), quantiles=quantiles)
    if provider == 'triton-tma-wgmma':
        d_g_m_prefix = torch.arange(group_size + 1, dtype=torch.int32, device=DEVICE) * N
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: triton_tma_wgmma_perf_fn(
                block_A, block_B_T, block_C, d_g_m_prefix, group_size, N, N), quantiles=quantiles)
    return ms, max_ms, min_ms


@triton.testing.perf_report(
    triton.testing.Benchmark(
        # argument names to use as an x-axis for the plot
        x_names=['M'],
        x_vals=[2**i for i in range(7, 11)],  # different possible values for `x_name`
        line_arg='provider',
        # argument name whose value corresponds to a different line in the plot
        # possible values for `line_arg``
        line_vals=['cublas', 'triton'] + (['triton-tma', 'triton-tma-wgmma'] if supports_tma() else []),
        # label name for the lines
        line_names=["cuBLAS", "Triton"] + (['Triton + TMA', 'Triton + TMA + WGMMA'] if supports_tma() else []),
        # line styles
        styles=[('green', '-'), ('blue', '-')] + ([('red', '-'), ('purple', '-')] if supports_tma() else []),
        ylabel="runtime(ms)",  # label name for the y-axis
        plot_name="group-gemm-performance-m-8192-k-8192",
        # name for the plot. Used also as a file name for saving the plot.
        args={},
    ))
def benchmark_batches(M, provider):
    N = 8192
    K = 8192
    group_size = 4
    block_A, block_B_T, block_B, block_C = get_benchmark_buffers(group_size, M, N, K)
    group_A = []
    group_B = []
    group_B_T = []
    A_addrs = []
    B_addrs = []
    B_T_addrs = []
    C_addrs = []
    g_sizes = []
    g_lds = []
    g_T_lds = []
    group_C = []
    for i in range(group_size):
        A = block_A[i * M:(i + 1) * M]
        B_T = block_B_T[i * N:(i + 1) * N]
        B = block_B[i]
        C = block_C[i * M:(i + 1) * M]
        group_A.append(A)
        group_B.append(B)
        group_B_T.append(B_T)
        group_C.append(C)
        A_addrs.append(A.data_ptr())
        B_addrs.append(B.data_ptr())
        B_T_addrs.append(B_T.data_ptr())
        C_addrs.append(C.data_ptr())
        g_sizes += [M, N, K]
        g_lds += [A.stride(0), B.stride(0), C.stride(0)]
        g_T_lds += [A.stride(0), B_T.stride(0), C.stride(0)]

    d_a_ptrs = torch.tensor(A_addrs, device=DEVICE)
    d_b_ptrs = torch.tensor(B_addrs, device=DEVICE)
    d_b_t_ptrs = torch.tensor(B_T_addrs, device=DEVICE)
    d_c_ptrs = torch.tensor(C_addrs, device=DEVICE)
    d_g_sizes = torch.tensor(g_sizes, dtype=torch.int32, device=DEVICE)
    d_g_lds = torch.tensor(g_lds, dtype=torch.int32, device=DEVICE)
    d_g_t_lds = torch.tensor(g_T_lds, dtype=torch.int32, device=DEVICE)

    quantiles = [0.5, 0.2, 0.8]
    if provider == 'cublas':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: torch_perf_fn(group_A, group_B), quantiles=quantiles)
    if provider == 'triton':
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: triton_perf_fn(d_a_ptrs, d_b_ptrs, d_c_ptrs, d_g_sizes, d_g_lds, group_size), quantiles=quantiles)
    if provider == 'triton-tma':
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: triton_tma_perf_fn(d_a_ptrs, d_b_t_ptrs, d_c_ptrs, d_g_sizes, d_g_t_lds, group_size, dtype=torch.
                                       float16), quantiles=quantiles)
    if provider == 'triton-tma-wgmma':
        d_g_m_prefix = torch.arange(group_size + 1, dtype=torch.int32, device=DEVICE) * M
        ms, min_ms, max_ms = triton.testing.do_bench(
            lambda: triton_tma_wgmma_perf_fn(
                block_A, block_B_T, block_C, d_g_m_prefix, group_size, N, K), quantiles=quantiles)
    return ms, max_ms, min_ms


benchmark_square_matrices.run(show_plots=True, print_data=True)
benchmark_batches.run(show_plots=True, print_data=True)
