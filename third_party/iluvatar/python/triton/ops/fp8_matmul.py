from __future__ import annotations

import logging
import os

import torch

from .. import Config, autotune, cdiv
from .._internal_testing import is_ivcore11
from ..experimental import gluon
from ..experimental.gluon import iluvatar as gil
from ..experimental.gluon import language as ttgl
from ..experimental.gluon.iluvatar.ivcore11 import async_copy as cp
from ..runtime import driver
from .matmul_perf_model import estimate_matmul_time

_SLB_BYTES = 65536
_SME_MAX_STRIDE_BYTES = 1 << 20
_ENV_DISABLE_GLUON_FP8_MM = "TRITON_DISABLE_GLUON_FP8_MM"
_ENV_PRESERVE_NAN = "TRITON_FP8_MM_PRESERVE_NAN"
_warned_fp8_to_fp16 = False
_warned_preserve_nan = False


def _env_flag(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() not in ("0", "false", "no", "off", "")


@gluon.constexpr_function
def _nn_b16_layout(block_k16: int, block_n16: int, warp_m: int, warp_n: int):
    """Build exact LinearLayout for B16 [2*block_k16, block_n16] -> split into two rhs_layout."""
    reg_bases = [[2, 0], [16, 0]]
    n_per_warp = block_n16 // warp_n
    contig_n = min(32, n_per_warp)
    if contig_n == 32:
        reg_bases.append([0, 16])
    warp_bases = [[0, contig_n * (1 << i)] for i in range(warp_n.bit_length() - 1)]
    warp_bases += [[0, 0]] * (warp_m.bit_length() - 1)
    extra_n = block_n16 // (contig_n * warp_n)
    for i in range(extra_n.bit_length() - 1):
        reg_bases.append([0, contig_n * warp_n * (1 << i)])
    for i in range((block_k16 // 16).bit_length() - 1):
        reg_bases.append([32 * (1 << i), 0])
    reg_bases.append([1, 0])
    return ttgl.DistributedLinearLayout(
        reg_bases=reg_bases,
        lane_bases=[[0, 1], [0, 2], [0, 4], [0, 8], [4, 0], [8, 0]],
        warp_bases=warp_bases,
        block_bases=[],
        shape=[2 * block_k16, block_n16],
    )


@gluon.constexpr_function
def _tn_store_layout(block_m: int, block_n: int, warp_m: int, warp_n: int):
    """Coalesced fp16/bf16 store layout matching chooseIluvatarStoreLayout.

    A warp owning >= 32 columns swaps N+1 with N+16 (16x32 tile, single warp shuffle).
    A warp owning 16 columns swaps N+1 with M+4 instead since N+16 is in another warp.
    """
    if block_n // warp_n >= 32:
        contig_n = 32
        reg_bases = [[0, 1], [4, 0], [8, 0]]
        lane_bases = [[0, 2], [0, 4], [0, 8], [0, 16], [1, 0], [2, 0]]
    else:
        contig_n = 16
        reg_bases = [[0, 1], [8, 0]]
        lane_bases = [[0, 2], [0, 4], [0, 8], [1, 0], [2, 0], [4, 0]]
    warp_bases = [[0, contig_n << i] for i in range(warp_n.bit_length() - 1)]
    warp_bases += [[16 << i, 0] for i in range(warp_m.bit_length() - 1)]
    for i in range((block_m // (16 * warp_m)).bit_length() - 1):
        reg_bases.append([16 * warp_m << i, 0])
    for i in range((block_n // (contig_n * warp_n)).bit_length() - 1):
        reg_bases.append([0, contig_n * warp_n << i])
    return ttgl.DistributedLinearLayout(
        reg_bases=reg_bases,
        lane_bases=lane_bases,
        warp_bases=warp_bases,
        block_bases=[],
        shape=[block_m, block_n],
    )


def _tn_configs():
    configs = []
    for block_m in (64, 128, 256):
        for block_n in (64, 128, 256):
            for block_k16 in (32, 64):
                # Double-buffered int16 A and B: 2 * (BM + BN) * BK16 * 2 bytes.
                if 4 * (block_m + block_n) * block_k16 > _SLB_BYTES:
                    continue
                for num_warps in (8, 16):
                    a_w1 = block_k16 // 32
                    b_w0 = block_k16 // 32
                    if num_warps % a_w1 or num_warps % b_w0:
                        continue
                    a_w0 = min(num_warps // a_w1, block_m // 16)
                    b_w1 = min(num_warps // b_w0, block_n // 16)
                    if block_m % (a_w0 * 16) or block_n % (b_w1 * 16):
                        continue
                    for warp_m in (2, 4, 8):
                        if num_warps % warp_m:
                            continue
                        warp_n = num_warps // warp_m
                        if warp_n not in (2, 4, 8):
                            continue
                        if block_m % (warp_m * 16) or block_n % (warp_n * 16):
                            continue
                        configs.append(
                            Config(
                                {
                                    "BLOCK_M": block_m,
                                    "BLOCK_N": block_n,
                                    "BLOCK_K16": block_k16,
                                    "A_W0": a_w0,
                                    "A_W1": a_w1,
                                    "B_W0": b_w0,
                                    "B_W1": b_w1,
                                    "WARP_M": warp_m,
                                    "WARP_N": warp_n,
                                },
                                num_warps=num_warps,
                                num_stages=1,
                            ))
    return configs


def _nn_configs():
    configs = []
    for block_m in (64, 128, 256):
        for block_n in (64, 128, 256):
            block_n16 = block_n // 2
            for block_k16 in (32, 64):
                # Double-buffered int16 A [BM, BK16] + B [2*BK16, BN16] = 4*(BM + 2*BN16)*BK16 bytes.
                if 4 * (block_m + 2 * block_n16) * block_k16 > _SLB_BYTES:
                    continue
                for num_warps in (8, 16):
                    a_w1 = block_k16 // 32
                    b_w1 = block_n16 // 32
                    if b_w1 == 0 or num_warps % a_w1 or num_warps % b_w1:
                        continue
                    a_w0 = min(num_warps // a_w1, block_m // 16)
                    b_w0 = min(num_warps // b_w1, (2 * block_k16) // 16)
                    if block_m % (a_w0 * 16) or (2 * block_k16) % (b_w0 * 16):
                        continue
                    for warp_m in (2, 4, 8):
                        if num_warps % warp_m:
                            continue
                        warp_n = num_warps // warp_m
                        if warp_n not in (2, 4, 8):
                            continue
                        if block_m % (warp_m * 16) or block_n16 % (warp_n * 16):
                            continue
                        configs.append(
                            Config(
                                {
                                    "BLOCK_M": block_m,
                                    "BLOCK_N16": block_n16,
                                    "BLOCK_K16": block_k16,
                                    "A_W0": a_w0,
                                    "A_W1": a_w1,
                                    "B_W0": b_w0,
                                    "B_W1": b_w1,
                                    "WARP_M": warp_m,
                                    "WARP_N": warp_n,
                                },
                                num_warps=num_warps,
                                num_stages=1,
                            ))
    return configs


def _early_config_prune(configs, named_args, **kwargs):
    device = torch.cuda.current_device()
    max_smem = driver.active.utils.get_device_properties(device)["max_shared_mem"]
    M = named_args["M"]
    K16 = named_args["K16"]
    is_nn = "N16" in named_args
    N_dim = named_args["N16"] if is_nn else named_args["N"]
    pruned = []
    for cfg in configs:
        kw = cfg.kwargs
        bm = kw["BLOCK_M"]
        bk16 = kw["BLOCK_K16"]
        bn_dim = kw["BLOCK_N16"] if is_nn else kw["BLOCK_N"]
        bn_fp8 = 2 * bn_dim if is_nn else bn_dim
        if M % bm != 0 or N_dim % bn_dim != 0 or K16 % bk16 != 0:
            continue
        if 4 * (bm + bn_fp8) * bk16 <= max_smem:
            pruned.append(cfg)
    return pruned


def _estimate_fp8_time(num_warps, num_stages, a_ptr, b_ptr, c_ptr, M, K16, BLOCK_M, BLOCK_K16, **kwargs):
    is_nn = "BLOCK_N16" in kwargs
    N = 2 * kwargs["N16"] if is_nn else kwargs["N"]
    block_n = 2 * kwargs["BLOCK_N16"] if is_nn else kwargs["BLOCK_N"]
    est = estimate_matmul_time(
        num_warps=num_warps,
        num_stages=2,
        A=c_ptr,
        B=c_ptr,
        C=c_ptr,
        M=M,
        N=N,
        K=2 * K16,
        BLOCK_M=BLOCK_M,
        BLOCK_N=block_n,
        BLOCK_K=2 * BLOCK_K16,
        SPLIT_K=1,
    )
    wm, wn = kwargs["WARP_M"], kwargs["WARP_N"]
    return est * (1.0 + 0.01 * abs(wm - wn))


_PRUNE_BY = {
    "early_config_prune": _early_config_prune,
    "perf_model": _estimate_fp8_time,
    "top_k": 15,
}


@gluon.jit
def _split_widen_e4m3_i16_pack2(x_i16, PRESERVE_NAN: ttgl.constexpr):
    if PRESERVE_NAN:
        # 10 insts / 4 fp8: exact for all 256 e4m3fn codes including 0x7F (+qNaN) and 0xFF (-qNaN).
        # Adding 0x0080 to [s 0 eeee mmm 0000000] carries into bit 14 iff eeee mmm == 1111111.
        lo_f16, hi_f16, _ = ttgl.inline_asm_elementwise(
            asm="""
            ml_byte_permute_b32 $0, $3, $3, $4
            ml_pk_sra_b16 $0, $0, 0x00010001
            ml_and_b32 $0, $8, $0
            ml_add_i32 $2, $0, 0x00800080
            ml_bfi_b32 $0, $10, $2, $0
            ml_byte_permute_b32 $1, $3, $3, $6
            ml_pk_sra_b16 $1, $1, 0x00010001
            ml_and_b32 $1, $8, $1
            ml_add_i32 $2, $1, 0x00800080
            ml_bfi_b32 $1, $10, $2, $1
            """,
            constraints="=&v,=&v,=&v,v,s,s,s,s,s,s,s,s",
            args=[x_i16, 0x02000000, 0x03000100, -1082081408, 0x40004000],  # 0xBF80BF80, 0x40004000
            dtype=(ttgl.float16, ttgl.float16, ttgl.float16),
            is_pure=True,
            pack=2,
        )
    else:
        # 6 insts / 4 fp8: exact for all finite codes; 0x7F/0xFF decode to +-1.875 (+-480 after 2^8 scale).
        # Ref: https://github.com/vllm-project/vllm/blob/27947865d11a50423ec07a5430b0737d89d2863f/vllm/models/qwen4_exp/nvidia/ops/qsa.py#L49-L51
        lo_f16, hi_f16 = ttgl.inline_asm_elementwise(
            asm="""
            ml_byte_permute_b32 $0, $2, $2, $3
            ml_pk_sra_b16 $0, $0, 0x00010001
            ml_and_b32 $0, $7, $0
            ml_byte_permute_b32 $1, $2, $2, $5
            ml_pk_sra_b16 $1, $1, 0x00010001
            ml_and_b32 $1, $7, $1
            """,
            constraints="=&v,=&v,v,s,s,s,s,s,s",
            args=[x_i16, 0x02000000, 0x03000100, -1082081408],  # 0xBF80BF80
            dtype=(ttgl.float16, ttgl.float16),
            is_pure=True,
            pack=2,
        )
    return lo_f16, hi_f16


@autotune(configs=_tn_configs(), key=["M", "N", "K16", "PRESERVE_NAN"], prune_configs_by=_PRUNE_BY)
@gluon.jit
def _fp8_mm_tn_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K16,
    stride_am,
    stride_bn,
    stride_cm,
    PRESERVE_NAN: ttgl.constexpr,
    BLOCK_M: ttgl.constexpr,
    BLOCK_N: ttgl.constexpr,
    BLOCK_K16: ttgl.constexpr,
    A_W0: ttgl.constexpr,
    A_W1: ttgl.constexpr,
    B_W0: ttgl.constexpr,
    B_W1: ttgl.constexpr,
    WARP_M: ttgl.constexpr,
    WARP_N: ttgl.constexpr,
):
    nw: ttgl.constexpr = ttgl.num_warps()
    a_sme: ttgl.constexpr = gil.IluvatarBlockedLayout([1, 8], [16, 4], [nw // A_W1, A_W1], [1, 0], load_type=1,
                                                      sme_warps_per_cta=[A_W0, A_W1])
    b_sme: ttgl.constexpr = gil.IluvatarBlockedLayout([8, 1], [4, 16], [B_W0, nw // B_W0], [0, 1], load_type=1,
                                                      sme_warps_per_cta=[B_W0, B_W1])
    shared_a: ttgl.constexpr = gil.IluvatarSwizzledSharedLayout(vec=32, per_phase=1, max_phase=1, order=[1, 0],
                                                                use_tcu=True)
    shared_b: ttgl.constexpr = gil.IluvatarSwizzledSharedLayout(vec=32, per_phase=1, max_phase=1, order=[0, 1],
                                                                use_tcu=True)
    acc_layout: ttgl.constexpr = gil.IluvatarMMALayout(version=[1, 0], warps_per_cta=[WARP_M, WARP_N],
                                                       instr_shape=[16, 16, 16])
    lhs_layout: ttgl.constexpr = gil.IluvatarDotOperandLayout(parent=acc_layout, operand_index=0, k_width=2, use_sme=1)
    rhs_layout: ttgl.constexpr = gil.IluvatarDotOperandLayout(parent=acc_layout, operand_index=1, k_width=2, use_sme=2)

    pid = ttgl.program_id(0)
    grid_n = ttgl.cdiv(N, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid - pid_m * grid_n

    offs_m = pid_m * BLOCK_M + ttgl.arange(0, BLOCK_M, layout=ttgl.SliceLayout(1, a_sme))
    offs_k_a = ttgl.arange(0, BLOCK_K16, layout=ttgl.SliceLayout(0, a_sme))
    offs_k_b = ttgl.arange(0, BLOCK_K16, layout=ttgl.SliceLayout(1, b_sme))
    offs_n = pid_n * BLOCK_N + ttgl.arange(0, BLOCK_N, layout=ttgl.SliceLayout(0, b_sme))

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k_a[None, :]
    b_ptrs = b_ptr + offs_k_b[:, None] + offs_n[None, :] * stride_bn

    a_smem = ttgl.allocate_shared_memory(ttgl.int16, [2, BLOCK_M, BLOCK_K16], shared_a)
    b_smem = ttgl.allocate_shared_memory(ttgl.int16, [2, BLOCK_K16, BLOCK_N], shared_b)

    cp.async_copy_global_to_shared(a_smem.index(0), a_ptrs, stride=stride_am)
    cp.commit_group()
    cp.async_copy_global_to_shared(b_smem.index(0), b_ptrs, stride=stride_bn)
    cp.commit_group()

    acc = ttgl.full([BLOCK_M, BLOCK_N], 0.0, ttgl.float32, acc_layout)
    num_k = ttgl.cdiv(K16, BLOCK_K16)

    for ki in range(0, num_k, 2):
        cp.wait_group(0)
        a_i16 = a_smem.index(0).load(lhs_layout)
        b_i16 = b_smem.index(0).load(rhs_layout)

        if ki + 1 < num_k:
            a_ptrs = a_ptrs + BLOCK_K16
            b_ptrs = b_ptrs + BLOCK_K16
            cp.async_copy_global_to_shared(a_smem.index(1), a_ptrs, stride=stride_am)
            cp.commit_group()
            cp.async_copy_global_to_shared(b_smem.index(1), b_ptrs, stride=stride_bn)
            cp.commit_group()

        a_ev, a_od = _split_widen_e4m3_i16_pack2(a_i16, PRESERVE_NAN)
        b_ev, b_od = _split_widen_e4m3_i16_pack2(b_i16, PRESERVE_NAN)
        acc = gil.ivcore11.mma(a_ev, b_ev, acc)
        acc = gil.ivcore11.mma(a_od, b_od, acc)

        if ki + 1 < num_k:
            cp.wait_group(0)
            a_i16 = a_smem.index(1).load(lhs_layout)
            b_i16 = b_smem.index(1).load(rhs_layout)

            if ki + 2 < num_k:
                a_ptrs = a_ptrs + BLOCK_K16
                b_ptrs = b_ptrs + BLOCK_K16
                cp.async_copy_global_to_shared(a_smem.index(0), a_ptrs, stride=stride_am)
                cp.commit_group()
                cp.async_copy_global_to_shared(b_smem.index(0), b_ptrs, stride=stride_bn)
                cp.commit_group()

            a_ev, a_od = _split_widen_e4m3_i16_pack2(a_i16, PRESERVE_NAN)
            b_ev, b_od = _split_widen_e4m3_i16_pack2(b_i16, PRESERVE_NAN)
            acc = gil.ivcore11.mma(a_ev, b_ev, acc)
            acc = gil.ivcore11.mma(a_od, b_od, acc)

    acc = acc * 65536.0

    store_layout: ttgl.constexpr = _tn_store_layout(BLOCK_M, BLOCK_N, WARP_M, WARP_N)
    store_m = pid_m * BLOCK_M + ttgl.arange(0, BLOCK_M, layout=ttgl.SliceLayout(1, store_layout))
    store_n = pid_n * BLOCK_N + ttgl.arange(0, BLOCK_N, layout=ttgl.SliceLayout(0, store_layout))
    ttgl.store(c_ptr + store_m[:, None] * stride_cm + store_n[None, :],
               ttgl.convert_layout(acc.to(c_ptr.dtype.element_ty), store_layout))


@autotune(configs=_nn_configs(), key=["M", "N16", "K16", "PRESERVE_NAN"], prune_configs_by=_PRUNE_BY)
@gluon.jit
def _fp8_mm_nn_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N16,
    K16,
    stride_am,
    stride_bk,
    stride_cm,
    PRESERVE_NAN: ttgl.constexpr,
    BLOCK_M: ttgl.constexpr,
    BLOCK_N16: ttgl.constexpr,
    BLOCK_K16: ttgl.constexpr,
    A_W0: ttgl.constexpr,
    A_W1: ttgl.constexpr,
    B_W0: ttgl.constexpr,
    B_W1: ttgl.constexpr,
    WARP_M: ttgl.constexpr,
    WARP_N: ttgl.constexpr,
):
    nw: ttgl.constexpr = ttgl.num_warps()
    a_sme: ttgl.constexpr = gil.IluvatarBlockedLayout([1, 8], [16, 4], [nw // A_W1, A_W1], [1, 0], load_type=1,
                                                      sme_warps_per_cta=[A_W0, A_W1])
    b_sme: ttgl.constexpr = gil.IluvatarBlockedLayout([1, 8], [16, 4], [nw // B_W1, B_W1], [1, 0], load_type=1,
                                                      sme_warps_per_cta=[B_W0, B_W1])
    shared: ttgl.constexpr = gil.IluvatarSwizzledSharedLayout(vec=32, per_phase=1, max_phase=1, order=[1, 0],
                                                              use_tcu=True)

    acc_layout: ttgl.constexpr = gil.IluvatarMMALayout(version=[1, 0], warps_per_cta=[WARP_M, WARP_N],
                                                       instr_shape=[16, 16, 16])
    lhs: ttgl.constexpr = gil.IluvatarDotOperandLayout(parent=acc_layout, operand_index=0, k_width=2, use_sme=1)
    rhs: ttgl.constexpr = ttgl.DotOperandLayout(parent=acc_layout, operand_index=1, k_width=2)
    b16_layout: ttgl.constexpr = _nn_b16_layout(BLOCK_K16, BLOCK_N16, WARP_M, WARP_N)

    pid = ttgl.program_id(0)
    grid_n = ttgl.cdiv(N16, BLOCK_N16)
    pid_m = pid // grid_n
    pid_n = pid - pid_m * grid_n

    offs_m = pid_m * BLOCK_M + ttgl.arange(0, BLOCK_M, layout=ttgl.SliceLayout(1, a_sme))
    offs_k_a = ttgl.arange(0, BLOCK_K16, layout=ttgl.SliceLayout(0, a_sme))
    offs_k_b = ttgl.arange(0, 2 * BLOCK_K16, layout=ttgl.SliceLayout(1, b_sme))
    offs_n16 = pid_n * BLOCK_N16 + ttgl.arange(0, BLOCK_N16, layout=ttgl.SliceLayout(0, b_sme))

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k_a[None, :]
    b_ptrs = b_ptr + offs_k_b[:, None] * stride_bk + offs_n16[None, :]

    a_smem = ttgl.allocate_shared_memory(ttgl.int16, [2, BLOCK_M, BLOCK_K16], shared)
    b_smem = ttgl.allocate_shared_memory(ttgl.int16, [2, 2 * BLOCK_K16, BLOCK_N16], shared)

    cp.async_copy_global_to_shared(a_smem.index(0), a_ptrs, stride=stride_am)
    cp.commit_group()
    cp.async_copy_global_to_shared(b_smem.index(0), b_ptrs, stride=stride_bk)
    cp.commit_group()

    acc_e = ttgl.full([BLOCK_M, BLOCK_N16], 0.0, ttgl.float32, acc_layout)
    acc_o = ttgl.full([BLOCK_M, BLOCK_N16], 0.0, ttgl.float32, acc_layout)
    num_k = ttgl.cdiv(K16, BLOCK_K16)

    for ki in range(0, num_k, 2):
        cp.wait_group(0)
        a_i16 = a_smem.index(0).load(lhs)
        b_i16 = b_smem.index(0).load(b16_layout)

        if ki + 1 < num_k:
            a_ptrs = a_ptrs + BLOCK_K16
            b_ptrs = b_ptrs + (2 * BLOCK_K16) * stride_bk
            cp.async_copy_global_to_shared(a_smem.index(1), a_ptrs, stride=stride_am)
            cp.commit_group()
            cp.async_copy_global_to_shared(b_smem.index(1), b_ptrs, stride=stride_bk)
            cp.commit_group()

        a_e, a_o = _split_widen_e4m3_i16_pack2(a_i16, PRESERVE_NAN)
        b_e_raw, b_o_raw = ttgl.split(b_i16.reshape([BLOCK_K16, 2, BLOCK_N16]).permute([0, 2, 1]))
        b_ee, b_eo = _split_widen_e4m3_i16_pack2(ttgl.convert_layout(b_e_raw, rhs), PRESERVE_NAN)
        acc_e = gil.ivcore11.mma(a_e, b_ee, acc_e)
        acc_o = gil.ivcore11.mma(a_e, b_eo, acc_o)
        b_oe, b_oo = _split_widen_e4m3_i16_pack2(ttgl.convert_layout(b_o_raw, rhs), PRESERVE_NAN)
        acc_e = gil.ivcore11.mma(a_o, b_oe, acc_e)
        acc_o = gil.ivcore11.mma(a_o, b_oo, acc_o)

        if ki + 1 < num_k:
            cp.wait_group(0)
            a_i16 = a_smem.index(1).load(lhs)
            b_i16 = b_smem.index(1).load(b16_layout)

            if ki + 2 < num_k:
                a_ptrs = a_ptrs + BLOCK_K16
                b_ptrs = b_ptrs + (2 * BLOCK_K16) * stride_bk
                cp.async_copy_global_to_shared(a_smem.index(0), a_ptrs, stride=stride_am)
                cp.commit_group()
                cp.async_copy_global_to_shared(b_smem.index(0), b_ptrs, stride=stride_bk)
                cp.commit_group()

            a_e, a_o = _split_widen_e4m3_i16_pack2(a_i16, PRESERVE_NAN)
            b_e_raw, b_o_raw = ttgl.split(b_i16.reshape([BLOCK_K16, 2, BLOCK_N16]).permute([0, 2, 1]))
            b_ee, b_eo = _split_widen_e4m3_i16_pack2(ttgl.convert_layout(b_e_raw, rhs), PRESERVE_NAN)
            acc_e = gil.ivcore11.mma(a_e, b_ee, acc_e)
            acc_o = gil.ivcore11.mma(a_e, b_eo, acc_o)
            b_oe, b_oo = _split_widen_e4m3_i16_pack2(ttgl.convert_layout(b_o_raw, rhs), PRESERVE_NAN)
            acc_e = gil.ivcore11.mma(a_o, b_oe, acc_e)
            acc_o = gil.ivcore11.mma(a_o, b_oo, acc_o)

    out_ty: ttgl.constexpr = c_ptr.dtype.element_ty
    c_tile = ttgl.join((acc_e * 65536.0).to(out_ty), (acc_o * 65536.0).to(out_ty)).reshape([BLOCK_M, 2 * BLOCK_N16])
    c_layout: ttgl.constexpr = c_tile.type.layout
    store_m = pid_m * BLOCK_M + ttgl.arange(0, BLOCK_M, layout=ttgl.SliceLayout(1, c_layout))
    store_n = pid_n * (2 * BLOCK_N16) + ttgl.arange(0, 2 * BLOCK_N16, layout=ttgl.SliceLayout(0, c_layout))
    ttgl.store(c_ptr + store_m[:, None] * stride_cm + store_n[None, :], c_tile)


def _sme_check(x: torch.Tensor, leading_stride: int) -> bool:
    """Check ivcore11 SME alignment rules (1:1 with corex_row_stride).

    Ref: corex_row_stride (third_party/iluvatar/backend/compiler.py).
    """
    return (leading_stride > 0 and leading_stride % 64 == 0 and leading_stride < _SME_MAX_STRIDE_BYTES
            and x.data_ptr() % 64 == 0)


def _select_fp8_sme_mode(a, b, acc_dtype, input_precision, fp8_fast_accum, output_dtype):
    if _env_flag(_ENV_DISABLE_GLUON_FP8_MM, default=False):
        return None
    if os.environ.get("TRITON_DISABLE_SME", "0") == "1":
        return None
    if not is_ivcore11():
        return None
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        return None
    if a.ndim != 2 or b.ndim != 2:
        return None
    if a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn:
        return None
    if acc_dtype not in (None, torch.float32):
        return None
    if output_dtype not in (None, torch.float16, torch.bfloat16):
        return None
    if input_precision is not None or not fp8_fast_accum:
        return None

    M, K = a.shape
    Kb, N = b.shape
    if K != Kb or M <= 0 or N <= 0 or K <= 0:
        return None
    # Strictly unmasked: every tile dim (min 64 for M, N, K) must divide evenly.
    if M % 64 != 0 or N % 64 != 0 or K % 64 != 0:
        return None

    # Both TN and NN require row-major (K-contiguous) A[M, K].
    if a.stride(1) != 1 or not _sme_check(a, a.stride(0)):
        return None

    # TN: col-major B[K, N] (i.e. K-contiguous B_nk[N, K].T).
    if b.stride(0) == 1 and _sme_check(b, b.stride(1)):
        return "TN"
    # NN: row-major B[K, N] (N-contiguous).
    if b.stride(1) == 1 and _sme_check(b, b.stride(0)):
        return "NN"
    return None


def gluon_fp8_mm(a, b, acc_dtype=None, input_precision=None, fp8_fast_accum=True, output_dtype=None):
    """Run the ivcore11 Gluon int16-SME FP8 fast path when eligible, else return None.

    Controlled by two environment variables:
      - ``TRITON_DISABLE_GLUON_FP8_MM`` (default ``0``): set ``1`` to disable this fast path
        and always use the generic ``triton.ops.matmul`` kernel (~22 TFLOPS on 4096^3).
      - ``TRITON_FP8_MM_PRESERVE_NAN`` (default ``1``): preserves the two ``float8_e4m3fn``
        NaN encodings (``0x7F`` / ``0xFF``) at ~57-58 TFLOPS on 4096^3. Set ``0`` if inputs
        are guaranteed NaN-free to reach ~67-68 TFLOPS (+~10 TFLOPS / ~71%-72% of the 95T
        FP16 peak; ``0x7F``/``0xFF`` then decode to ``+-480``).
    """
    global _warned_fp8_to_fp16
    if not _warned_fp8_to_fp16 and is_ivcore11():
        _warned_fp8_to_fp16 = True
        logging.warning("triton.ops.matmul: ivcore11 does not have native FP8 tensor cores; "
                        "using Gluon FP8->FP16 fallback.")

    mode = _select_fp8_sme_mode(a, b, acc_dtype, input_precision, fp8_fast_accum, output_dtype)
    if mode is None:
        return None

    preserve_nan = _env_flag(_ENV_PRESERVE_NAN, default=True)
    if preserve_nan:
        global _warned_preserve_nan
        if not _warned_preserve_nan:
            _warned_preserve_nan = True
            logging.warning("triton.ops.matmul: using ivcore11 Gluon FP8 fast path with NaN preservation "
                            "enabled (TRITON_FP8_MM_PRESERVE_NAN=1, ~57-58 TFLOPS on 4096^3). "
                            "If inputs are guaranteed NaN-free, set TRITON_FP8_MM_PRESERVE_NAN=0 for "
                            "+~10 TFLOPS (~67-68 TFLOPS, ~71%-72% of the 95T FP16 peak).")

    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=output_dtype or torch.float16)
    a16 = a.view(torch.int16)

    if mode == "TN":
        b16 = b.T.view(torch.int16).T
        grid = lambda meta: (cdiv(M, meta["BLOCK_M"]) * cdiv(N, meta["BLOCK_N"]), )
        _fp8_mm_tn_kernel[grid](
            a16,
            b16,
            c,
            M,
            N,
            K // 2,
            a16.stride(0),
            b16.stride(1),
            c.stride(0),
            PRESERVE_NAN=preserve_nan,
        )
    else:
        b16 = b.view(torch.int16)
        grid = lambda meta: (cdiv(M, meta["BLOCK_M"]) * cdiv(N // 2, meta["BLOCK_N16"]), )
        _fp8_mm_nn_kernel[grid](
            a16,
            b16,
            c,
            M,
            N // 2,
            K // 2,
            a16.stride(0),
            b16.stride(0),
            c.stride(0),
            PRESERVE_NAN=preserve_nan,
        )
    return c
