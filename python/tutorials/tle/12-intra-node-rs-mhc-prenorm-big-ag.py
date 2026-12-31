# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DeepSeek-V4 mHC boundary on rings: RS + mhc_post + pre-norm GEMM + mhc_pre (with
the layer RMSNorm) + AG, for pure TP.

Replaces ``x = all_reduce(x); res = mhc_post(x, res, post, comb);
post, comb, y = mhc_pre(res, fn, ..., norm_weight=w)``. Rank r owns rows
[r * chunk, min(T, (r + 1) * chunk)), chunk = ceil(T / W): the four residual streams and
post / comb of those rows stay on it (updated in place), only BF16 y [T, H] is gathered.
DeepSeek-V4 attention indexer/compressors and the MoE router consume the original BF16 y.
W8A8 consumers quantize their inputs downstream.

Ring protocol, slots and flags are the ones of ``10-intra-node-rs-norm-ag``; only the row mapping
and the owner step differ. RS/AG use BM-row stripes. On PPU 810E, SPLITS neighboring
pids exchange local post and prenorm results in a cooperative grid. On HCU BW1101,
stream order separates RS + post, AITER split-K projection + square sum, and
mHC pre + RMSNorm + AG. The AITER block selector sets the projection split count.
Owner, per tile:
  A  d = bf16(slot + x); read the 4 old streams, new_j = post_j d + sum_i comb[i, j] res_i,
     write the 4 new streams back
  G  mix[BM, 24] = new[BM, 4H] @ fn^T (tf32/ieee dot), sq = sum(new^2)
  B  pre / post / comb from mix (sigmoid + Sinkhorn), post / comb written back
  C  z = sum_i pre_i new_i (fp32), inv = rsqrt(mean(z^2) + eps),
     y = bf16(bf16(z) * inv * w) -> my out rows + successor's AG slot
mode "d" stops after d (owner writes d instead of y): the ring alone, for tests / bench.

Run with torchrun --standalone --nproc-per-node=8 python/tutorials/tle/12-intra-node-rs-mhc-prenorm-big-ag.py
Set CUDA_VISIBLE_DEVICES to the physical ranks in order. TOKENS, ITERS, NCHANNELS and
RS_NORM_AG_PLATFORM override the defaults. HCU requires H=4096 and AITER TileLang.
RS_MHC_PPU_BULK=1 selects the PPU 810E SDK bitcode path (default on 810E); 0 uses vector I/O.
"""

import importlib.util
import os
import statistics
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import triton
import triton.language as tl

# Share the platform classes and IPC runtime with tutorial 10, including when loaded by path.
_spec = importlib.util.spec_from_file_location("rs_norm_ag", Path(__file__).with_name("10-intra-node-rs-norm-ag.py"))
_rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rs)
# Bind the static externs as JIT globals; no PPU SDK work at import time.
_ld_lo, _ld_hi = _rs.PpuPlatform._ld_lo, _rs.PpuPlatform._ld_hi
_ldv_lo, _ldv_hi = _rs.PpuPlatform._ldv_lo, _rs.PpuPlatform._ldv_hi
_bulk_st, _rbulk_st = _rs.PpuPlatform._bulk_st, _rs.PpuPlatform._rbulk_st
_signal, _wait = _rs._signal, _rs._wait
row_range, ppu810e_rings = _rs.row_range, _rs.ppu810e_rings

HC = 4
MIX = HC * (2 + HC)  # 24
MIX_PAD = 32
SPLIT_WARPS = 4  # warps of a split-K owner program, see launch_shape
# fn rows in the padded GEMM: comb (16) first, then pre (4) and post (4), then 8 zeros, so
# the [BM, 32] result splits into two [BM, 4, 4] halves
_FN_ORDER = list(range(2 * HC, MIX)) + list(range(2 * HC))


@triton.jit
def _pair_ptr(p):
    # One aligned 16B segment per lane. Keep the two words adjacent for vector I/O.
    ptr = tl.multiple_of(p.to(tl.pointer_type(tl.int64)), 16)
    return ptr[:, None] + tl.arange(0, 2)[None, :]


@triton.jit
def _ld(p, BULK: tl.constexpr, RECV: tl.constexpr = False):
    if BULK:
        if RECV:
            return _ldv_lo(p), _ldv_hi(p)
        else:
            return _ld_lo(p), _ld_hi(p)
    else:
        return tl.split(tl.load(_pair_ptr(p), cache_modifier=".cg"))


@triton.jit
def _st(p, lo, hi, BULK: tl.constexpr, REMOTE: tl.constexpr = False):
    if BULK:
        if REMOTE:
            _rbulk_st(p, lo, hi)
        else:
            _bulk_st(p, lo, hi)
    else:
        tl.store(_pair_ptr(p), tl.join(lo, hi))


@triton.jit
def _unpack_u32(w):
    # int32 holding 2 bf16 -> (f0, f1) fp32 without tl.join (avoids smem convert_layout)
    return (w << 16).to(tl.float32, bitcast=True), (w & -65536).to(tl.float32, bitcast=True)


@triton.jit
def _pack_u32(f0, f1):
    lo = f0.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    hi = f1.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) << 16
    return lo | hi


@triton.jit
def _pack_u64(w0, w1):
    return (w0.to(tl.int64) & 0xFFFFFFFF) | (w1.to(tl.int64) << 32)


@triton.jit
def _add_bf16_u32(a_u32, b_u32):
    a0, a1 = _unpack_u32(a_u32)
    b0, b1 = _unpack_u32(b_u32)
    return _pack_u32(a0 + b0, a1 + b1)


@triton.jit
def _add_pair(a, b):
    a_lo, a_hi = a
    b_lo, b_hi = b
    c0 = _add_bf16_u32(a_lo.to(tl.int32), b_lo.to(tl.int32))
    c1 = _add_bf16_u32((a_lo >> 32).to(tl.int32), (b_lo >> 32).to(tl.int32))
    c2 = _add_bf16_u32(a_hi.to(tl.int32), b_hi.to(tl.int32))
    c3 = _add_bf16_u32((a_hi >> 32).to(tl.int32), (b_hi >> 32).to(tl.int32))
    return _pack_u64(c0, c1), _pack_u64(c2, c3)


@triton.jit
def _post_word(dw, w0, w1, w2, w3, pj, c0, c1, c2, c3):
    d0, d1 = _unpack_u32(dw)
    r00, r01 = _unpack_u32(w0)
    r10, r11 = _unpack_u32(w1)
    r20, r21 = _unpack_u32(w2)
    r30, r31 = _unpack_u32(w3)
    n0 = pj * d0 + c0 * r00 + c1 * r10 + c2 * r20 + c3 * r30
    n1 = pj * d1 + c0 * r01 + c1 * r11 + c2 * r21 + c3 * r31
    return _pack_u32(n0, n1)


@triton.jit
def _post_row(
    slot, xp, rp, post_ptr, comb_ptr, lr, rb, lane, V: tl.constexpr, NT: tl.constexpr, BULK: tl.constexpr
):
    """Step A for one row: returns nothing, writes the 4 new streams over the old ones."""
    pb = post_ptr + lr * 4
    cb = comb_ptr + lr * 16
    step: tl.constexpr = V * 16
    for t in tl.static_range(NT):
        o = t * step + lane
        d_lo, d_hi = _add_pair(_ld(slot + o, BULK, RECV=True), _ld(xp + o, BULK))
        r0_lo, r0_hi = _ld(rp + o, BULK)
        r1_lo, r1_hi = _ld(rp + rb + o, BULK)
        r2_lo, r2_hi = _ld(rp + 2 * rb + o, BULK)
        r3_lo, r3_hi = _ld(rp + 3 * rb + o, BULK)
        d0, d1 = d_lo.to(tl.int32), (d_lo >> 32).to(tl.int32)
        d2, d3 = d_hi.to(tl.int32), (d_hi >> 32).to(tl.int32)
        u00, u01 = r0_lo.to(tl.int32), (r0_lo >> 32).to(tl.int32)
        u02, u03 = r0_hi.to(tl.int32), (r0_hi >> 32).to(tl.int32)
        u10, u11 = r1_lo.to(tl.int32), (r1_lo >> 32).to(tl.int32)
        u12, u13 = r1_hi.to(tl.int32), (r1_hi >> 32).to(tl.int32)
        u20, u21 = r2_lo.to(tl.int32), (r2_lo >> 32).to(tl.int32)
        u22, u23 = r2_hi.to(tl.int32), (r2_hi >> 32).to(tl.int32)
        u30, u31 = r3_lo.to(tl.int32), (r3_lo >> 32).to(tl.int32)
        u32, u33 = r3_hi.to(tl.int32), (r3_hi >> 32).to(tl.int32)
        for j in tl.static_range(4):
            pj = tl.load(pb + j)
            c0 = tl.load(cb + j)
            c1 = tl.load(cb + 4 + j)
            c2 = tl.load(cb + 8 + j)
            c3 = tl.load(cb + 12 + j)
            w0 = _post_word(d0, u00, u10, u20, u30, pj, c0, c1, c2, c3)
            w1 = _post_word(d1, u01, u11, u21, u31, pj, c0, c1, c2, c3)
            w2 = _post_word(d2, u02, u12, u22, u32, pj, c0, c1, c2, c3)
            w3 = _post_word(d3, u03, u13, u23, u33, pj, c0, c1, c2, c3)
            _st(rp + j * rb + o, _pack_u64(w0, w1), _pack_u64(w2, w3), BULK)


@triton.jit
def _y_word(w0, w1, w2, w3, p0, p1, p2, p3):
    a0, a1 = _unpack_u32(w0)
    b0, b1 = _unpack_u32(w1)
    c0, c1 = _unpack_u32(w2)
    d0, d1 = _unpack_u32(w3)
    z0 = p0 * a0 + p1 * b0 + p2 * c0 + p3 * d0
    z1 = p0 * a1 + p1 * b1 + p2 * c1 + p3 * d1
    return z0 * z0 + z1 * z1, _pack_u32(z0, z1)


@triton.jit
def _y_seg(rp, rb, o, p0, p1, p2, p3, BULK: tl.constexpr):
    r0_lo, r0_hi = _ld(rp + o, BULK)
    r1_lo, r1_hi = _ld(rp + rb + o, BULK)
    r2_lo, r2_hi = _ld(rp + 2 * rb + o, BULK)
    r3_lo, r3_hi = _ld(rp + 3 * rb + o, BULK)
    s0, z0 = _y_word(r0_lo.to(tl.int32), r1_lo.to(tl.int32), r2_lo.to(tl.int32), r3_lo.to(tl.int32), p0, p1, p2, p3)
    s1, z1 = _y_word((r0_lo >> 32).to(tl.int32), (r1_lo >> 32).to(tl.int32),
                     (r2_lo >> 32).to(tl.int32), (r3_lo >> 32).to(tl.int32), p0, p1, p2, p3)
    s2, z2 = _y_word(r0_hi.to(tl.int32), r1_hi.to(tl.int32), r2_hi.to(tl.int32), r3_hi.to(tl.int32), p0, p1, p2, p3)
    s3, z3 = _y_word((r0_hi >> 32).to(tl.int32), (r1_hi >> 32).to(tl.int32),
                     (r2_hi >> 32).to(tl.int32), (r3_hi >> 32).to(tl.int32), p0, p1, p2, p3)
    return (s0 + s1) + (s2 + s3), _pack_u64(z0, z1), _pack_u64(z2, z3)


@triton.jit
def _y_scale_word(zw, ww, inv):
    z0, z1 = _unpack_u32(zw)
    w0, w1 = _unpack_u32(ww)
    return _pack_u32(z0 * inv * w0, z1 * inv * w1)


@triton.jit
def _y_emit(z_lo, z_hi, inv, w_addr, out_row, ag_row, o, BULK: tl.constexpr):
    w_lo, w_hi = _ld(w_addr + o, BULK)
    y0 = _y_scale_word(z_lo.to(tl.int32), w_lo.to(tl.int32), inv)
    y1 = _y_scale_word((z_lo >> 32).to(tl.int32), (w_lo >> 32).to(tl.int32), inv)
    y2 = _y_scale_word(z_hi.to(tl.int32), w_hi.to(tl.int32), inv)
    y3 = _y_scale_word((z_hi >> 32).to(tl.int32), (w_hi >> 32).to(tl.int32), inv)
    lo, hi = _pack_u64(y0, y1), _pack_u64(y2, y3)
    _st(out_row + o, lo, hi, BULK)
    _st(ag_row + o, lo, hi, BULK, REMOTE=True)


@triton.jit
def _y_row(
    rp,
    w_addr,
    out_row,
    ag_row,
    rb,
    lane,
    p0,
    p1,
    p2,
    p3,
    H: tl.constexpr,
    V: tl.constexpr,
    NT: tl.constexpr,
    norm_eps,
    BULK: tl.constexpr,
):
    """Step C for one row: weighted sum + RMSNorm, written to local out and succ AG slot."""
    step: tl.constexpr = V * 16
    if NT == 1:
        sq_v, lo0, hi0 = _y_seg(rp, rb, lane, p0, p1, p2, p3, BULK)
        inv = tl.rsqrt(tl.sum(sq_v) / H + norm_eps)
        _y_emit(lo0, hi0, inv, w_addr, out_row, ag_row, lane, BULK)
    elif NT == 2:
        sq_v, lo0, hi0 = _y_seg(rp, rb, lane, p0, p1, p2, p3, BULK)
        sq1, lo1, hi1 = _y_seg(rp, rb, step + lane, p0, p1, p2, p3, BULK)
        sq_v += sq1
        inv = tl.rsqrt(tl.sum(sq_v) / H + norm_eps)
        _y_emit(lo0, hi0, inv, w_addr, out_row, ag_row, lane, BULK)
        _y_emit(lo1, hi1, inv, w_addr, out_row, ag_row, step + lane, BULK)
    elif NT == 4:
        sq_v, lo0, hi0 = _y_seg(rp, rb, lane, p0, p1, p2, p3, BULK)
        sq1, lo1, hi1 = _y_seg(rp, rb, step + lane, p0, p1, p2, p3, BULK)
        sq_v += sq1
        sq2, lo2, hi2 = _y_seg(rp, rb, 2 * step + lane, p0, p1, p2, p3, BULK)
        sq_v += sq2
        sq3, lo3, hi3 = _y_seg(rp, rb, 3 * step + lane, p0, p1, p2, p3, BULK)
        sq_v += sq3
        inv = tl.rsqrt(tl.sum(sq_v) / H + norm_eps)
        _y_emit(lo0, hi0, inv, w_addr, out_row, ag_row, lane, BULK)
        _y_emit(lo1, hi1, inv, w_addr, out_row, ag_row, step + lane, BULK)
        _y_emit(lo2, hi2, inv, w_addr, out_row, ag_row, 2 * step + lane, BULK)
        _y_emit(lo3, hi3, inv, w_addr, out_row, ag_row, 3 * step + lane, BULK)
    else:
        sq_v = tl.zeros((V,), dtype=tl.float32)
        for t in tl.static_range(NT):
            o = t * step + lane
            sq_t, _, _ = _y_seg(rp, rb, o, p0, p1, p2, p3, BULK)
            sq_v += sq_t
        inv = tl.rsqrt(tl.sum(sq_v) / H + norm_eps)
        for t in tl.static_range(NT):
            o = t * step + lane
            _, z_lo, z_hi = _y_seg(rp, rb, o, p0, p1, p2, p3, BULK)
            _y_emit(z_lo, z_hi, inv, w_addr, out_row, ag_row, o, BULK)


@triton.jit
def _sinkhorn(cm, eps, REPEAT: tl.constexpr):
    # cm [BM, 4, 4]: softmax over k, + eps, column norm, then REPEAT - 1 row / column rounds
    cm = tl.exp(cm - tl.max(cm, 2)[:, :, None])
    cm = cm / tl.sum(cm, 2)[:, :, None] + eps
    cm = cm / (tl.sum(cm, 1)[:, None, :] + eps)
    for _ in tl.static_range(REPEAT - 1):
        cm = cm / (tl.sum(cm, 2)[:, :, None] + eps)
        cm = cm / (tl.sum(cm, 1)[:, None, :] + eps)
    return cm


_KERNEL_DO_NOT_SPECIALIZE = [
    "x_addr", "res_addr", "w_addr", "out_addr", "num_tokens", "chunk", "slot_bytes",
    "par_off", "rank", "nchan", "rms_eps", "pre_eps", "sk_eps", "post_mult",
    "norm_eps", "fbase", "max_spin",
]


# Front 8 PPUs (0..7) on 810E decompose into two edge-disjoint Hamiltonian rings:
#   fast (106 GB/s bidirectional): 0-1-2-6-5-4-7-3-0  (F+, F-)
#   slow ( 53 GB/s bidirectional): 0-2-3-1-5-7-6-4-0  (S+, S-)
# Interleaving [F+, F-, S+, F+, F-, S-] matches the 2:2:1:1 bandwidth ratio and keeps
# remainder channels balanced when grid is not a multiple of 6 (e.g. grid=32/64).
PPU810E_8GPU_RINGS = [
    [0, 1, 2, 6, 5, 4, 7, 3],  # F+ (106 GB/s)
    [0, 3, 7, 4, 5, 6, 2, 1],  # F- (106 GB/s)
    [0, 2, 3, 1, 5, 7, 6, 4],  # S+ ( 53 GB/s)
    [0, 1, 2, 6, 5, 4, 7, 3],  # F+ (106 GB/s)
    [0, 3, 7, 4, 5, 6, 2, 1],  # F- (106 GB/s)
    [0, 4, 6, 7, 5, 1, 3, 2],  # S- ( 53 GB/s)
]


def ppu810e_8gpu_rings(phys_ids: Sequence[int]) -> List[List[int]]:
    """Interleaved 6-ring schedule for the front 8 PPUs (0..7), mapped to rank space."""
    phys = list(phys_ids)
    if set(phys) != set(range(8)):
        raise ValueError(f"ppu810e_8gpu_rings expects physical PPUs 0..7, got {phys}")
    where = {d: i for i, d in enumerate(phys)}
    return [[where[d] for d in r] for r in PPU810E_8GPU_RINGS]


class _MhcBase:
    """IPC policy shared by the mHC platforms."""

    def ipc_align(self, comm) -> int:
        return 16

    def ipc_meta(self, comm) -> tuple:
        return ()

    def default_nchannels(self, rings) -> int:
        nr = len(rings) if rings else 1
        return max(nr, (28 // nr) * nr)


class CudaPlatform(_MhcBase, _rs._Platform):
    """Placeholder: CUDA fused kernel is not implemented yet."""


class PpuPlatform(_MhcBase, _rs.PpuPlatform):
    warp_size = 32
    dot_precision = "tf32"
    default_block_k = 32
    default_gemm_stages = 4

    @triton.jit
    def _group_ready(flags, tile, SPLITS: tl.constexpr):
        # Single arrival counter per tile (monotonic, wraps cleanly for power-of-2 SPLITS).
        # Release all threads' writes before counting arrival; spin on one counter instead of
        # polling SPLITS separate slots (which triggers SPLITS full L1 wbinv on 810E).
        f = flags + tile
        tl.debug_barrier()
        old = tl.atomic_add(f, 1, sem="acq_rel", scope="gpu")
        goal = (old & (-SPLITS)) + SPLITS
        seen = old + 1
        while (seen - goal) < 0:
            seen = tl.atomic_cas(f, -1, -1, sem="acquire", scope="gpu")
        tl.debug_barrier()

    def default_tile_config(self, H, block_m, splits, num_warps, max_groups):
        nv = H // 8
        splits = (16 if block_m is None and H == 4096 else 1) if splits is None else splits
        block_m = block_m or (8 if splits > 1 else 16)
        default_warps = SPLIT_WARPS if splits > 1 else max(1, min(1024, nv & -nv) // self.warp_size)
        num_warps = default_warps if num_warps is None else num_warps
        max_groups = 4 if max_groups is None else max_groups
        return splits, block_m, num_warps, max_groups

    def validate_tile(self, H, splits, block_m, block_k, num_warps):
        nv = H // 8
        v = num_warps * self.warp_size
        if num_warps < 1 or num_warps & (num_warps - 1) or v > 1024 or nv % v:
            raise ValueError(f"num_warps={num_warps} (warp_size={self.warp_size}) does not tile H={H}")
        if (splits < 1 or splits & (splits - 1) or block_m < 1 or block_m & (block_m - 1)
                or block_k < 16 or block_k & (block_k - 1)
                or 4 * H % (splits * block_k) or splits * block_m < 16):
            raise ValueError(f"invalid owner tile splits={splits} bm={block_m} bk={block_k}")

    def launch_shape(self, comm, num_tokens) -> Tuple[int, int]:
        chunk = (num_tokens + comm.world_size - 1) // comm.world_size
        splits, block_m, _, max_groups = self.tile_config(comm, num_tokens)
        if splits > 1:
            groups = min(
                max_groups, comm.max_programs // splits,
                max(1, triton.cdiv(chunk, block_m * splits)),
            )
            if not groups:
                raise RuntimeError(f"split-K needs at least {splits} resident blocks")
            grid = groups * splits
            return min(grid, comm.nchannels), grid
        tiles = triton.cdiv(chunk, block_m)
        nchan = max(1, min(comm.nchannels, tiles))
        per_chan = max(1, min(comm.max_programs // nchan, triton.cdiv(tiles, nchan)))
        return nchan, nchan * per_chan

    def default_rings(self, world):
        if world == 8 and "810E" in self.api.get_device_name():
            phys = _rs._phys_ids(world)
            if set(phys) == set(range(8)):
                return ppu810e_8gpu_rings(phys), "ppu810e_8gpu"
        return super().default_rings(world)

    def prepare_runtime(self, device):
        mode = os.environ.get("RS_MHC_PPU_BULK", "auto")
        if mode not in ("auto", "0", "1"):
            raise ValueError("RS_MHC_PPU_BULK must be auto, 0 or 1")
        return self.bulk_library(device, mode)

    def ipc_align(self, comm) -> int:
        return 512 if comm.bulk_lib else 16

    def ipc_meta(self, comm) -> tuple:
        return (bool(comm.bulk_lib),)

    def tensor_align(self, comm) -> int:
        return 512 if comm.bulk_lib else 16

    def is_auto_tile(self, H, block_m, splits, num_warps, max_groups) -> bool:
        return (
            H == 4096 and block_m is None and splits is None
            and num_warps is None and max_groups is None
        )

    def ready_plan(self, max_chunk, auto_tile, splits, block_m):
        if not auto_tile:
            tiles = triton.cdiv(max_chunk, block_m * splits)
            part_elems = tiles * splits * (block_m * splits) * MIX_PAD if splits > 1 else 1
            return part_elems, ((splits, block_m * splits),)
        # Auto tiers: (splits, bm, warps) in {(16,2,8), (16,4,8), (16,8,8), (16,8,4), (8,16,4)}.
        max_part = max(
            triton.cdiv(max_chunk, sp * bm) * sp * (sp * bm) * MIX_PAD
            for sp, bm in ((16, 2), (16, 4), (16, 8), (8, 16))
        )
        return max_part, ((16, 32), (8, 128))

    def tile_config(self, comm, num_tokens) -> Tuple[int, int, int, int]:
        """5 measured 810E tiers in auto mode (H=4096, no explicit tile overrides):
          chunk <=  64 : (16,  2, 8, 2)  GM= 32, grid<=32 (8-warp low-latency small-T)
          chunk <= 128 : (16,  4, 8, 2)  GM= 64, grid<=32
          chunk <= 256 : (16,  8, 8, 2)  GM=128, grid<=32
          chunk <= 896 : (16,  8, 4, 4)  GM=128, grid<=64 (4-warp full-SM mid/large-T)
          chunk >  896 : ( 8, 16, 4, 8)  GM=128, grid<=64 (half split-K barriers & partial traffic)
        """
        if not comm._auto_tile or comm.max_programs < 16:
            return comm.splits, comm.block_m, comm.num_warps, comm.max_groups
        chunk = (num_tokens + comm.world_size - 1) // comm.world_size
        if chunk <= 64:
            return 16, 2, 8, 2
        if chunk <= 128:
            return 16, 4, 8, 2
        if chunk <= 256:
            return 16, 8, 8, 2
        if chunk <= 896:
            return 16, 8, 4, 4
        return 8, 16, 4, 8

    def launch_kwargs(self, comm, splits, num_warps) -> dict:
        kw = {"DOT_PRECISION": self.dot_precision, "BULK": bool(comm.bulk_lib)}
        if comm.bulk_lib:
            kw["extern_libs"] = {"ppubulk": comm.bulk_lib}
        return kw

    @triton.jit(do_not_specialize=_KERNEL_DO_NOT_SPECIALIZE)
    def rs_mhc_ag_ring_kernel(
        x_addr,  # int64 byte addresses, all 16B aligned: [T, H] partial sums
        res_addr,  # [Tl, 4, H] my rows, updated in place
        w_addr,  # [H] norm weight
        out_addr,  # [T, H] y (mode d: d)
        res_ptr,  # the residual again as a tensor, for the GEMM loads
        post_ptr,  # [Tl, 4] fp32, in / out
        comb_ptr,  # [Tl, 4, 4] fp32, in / out
        fn_ptr,  # [32, 4H] fp32, rows in _FN_ORDER then zeros
        scale_ptr,  # [3] fp32
        base_ptr,  # [24] fp32
        dump_ptr,  # [Tl, 25] fp32: raw mix (24) and sq, when DUMP
        pre_ptr,  # [max_chunk, 4] fp32 scratch for Step B -> Step C scalar loads
        partial, post_ready, mix_ready,
        data_addrs,  # int64 [W], every rank's IPC data buffer
        flag_ptrs,  # int64 [W], every rank's IPC flag buffer (one int32 per program)
        order_ptr,  # int32 [C, W], ring of every channel
        pos_ptr,  # int32 [C], my position in every ring
        err_ptr,  # int32 [1], wait timeouts
        num_tokens,
        chunk,
        slot_bytes,
        par_off,  # parity * (2W - 2) * slot_bytes
        rank,
        nchan,
        rms_eps,
        pre_eps,
        sk_eps,
        post_mult,
        norm_eps,
        fbase,  # flag value at the start of this call (int32, wraps)
        max_spin,
        WORLD: tl.constexpr,
        H: tl.constexpr,
        V: tl.constexpr,  # threads per program (one 16B per thread); a row of H bf16 is NT tiles of V * 16B
        NT: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        REPEAT: tl.constexpr,
        D_ONLY: tl.constexpr,
        DUMP: tl.constexpr,
        SPLITS: tl.constexpr,
        GEMM_STAGES: tl.constexpr,
        DOT_PRECISION: tl.constexpr = "tf32",
        BULK: tl.constexpr = False,
    ):
        pid = tl.program_id(0)
        G = tl.num_programs(0)
        if BULK:
            # All 32 lanes supply the same 512-byte base and one uint4 payload each.
            lane = ((tl.arange(0, V) // 32) * 512).to(tl.int64)
        else:
            lane = (tl.arange(0, V) * 16).to(tl.int64)
        rb: tl.constexpr = H * 2  # bytes of one stream row
        step: tl.constexpr = V * 16  # bytes of one tile across all warps
        sb = slot_bytes.to(tl.int64)

        c = pid % nchan
        p = tl.load(pos_ptr + c)
        ring = order_ptr + c * WORLD
        next = tl.load(ring + (p + 1) % WORLD)
        my_flag = tl.load(flag_ptrs + rank).to(tl.pointer_type(tl.int32)) + pid
        succ_flag = tl.load(flag_ptrs + next).to(tl.pointer_type(tl.int32)) + pid
        mine = tl.load(data_addrs + rank) + par_off.to(tl.int64)
        nxt = tl.load(data_addrs + next) + par_off.to(tl.int64)

        # RS step 0: my partial sums of chunk order[p - 1] -> succ slot 0
        k = tl.load(ring + (p + WORLD - 1) % WORLD)
        b = tl.minimum(k * chunk, num_tokens)
        n = tl.minimum((k + 1) * chunk, num_tokens) - b
        for t in range(pid, tl.cdiv(n, BM), G):
            for lr in range(t * BM, tl.minimum(t * BM + BM, n)):
                g = (b + lr).to(tl.int64) * rb
                row = lr.to(tl.int64) * rb
                for j in tl.static_range(NT):
                    o = j * step + lane
                    xp = x_addr + g + o
                    lo, hi = _ld(xp, BULK)
                    _st(nxt + row + o, lo, hi, BULK, REMOTE=True)
        _signal(succ_flag, fbase + 1)

        # RS steps 1 .. W-2: add my partial sums to the received chunk, pass it on
        for s in range(1, WORLD - 1):
            _wait(my_flag, fbase + s, err_ptr, max_spin)
            k = tl.load(ring + (p + 2 * WORLD - s - 1) % WORLD)
            b = tl.minimum(k * chunk, num_tokens)
            n = tl.minimum((k + 1) * chunk, num_tokens) - b
            for t in range(pid, tl.cdiv(n, BM), G):
                for lr in range(t * BM, tl.minimum(t * BM + BM, n)):
                    g = (b + lr).to(tl.int64) * rb
                    row = lr.to(tl.int64) * rb
                    for j in tl.static_range(NT):
                        seg = j * step + lane
                        o = row + seg
                        src = mine + (s - 1) * sb + o
                        xp = x_addr + g + seg
                        lo, hi = _add_pair(_ld(src, BULK, RECV=True), _ld(xp, BULK))
                        _st(nxt + s * sb + o, lo, hi, BULK, REMOTE=True)
            _signal(succ_flag, fbase + s + 1)

        # owner: the last hop brings the sum of the other W - 1 ranks of my rows
        _wait(my_flag, fbase + WORLD - 1, err_ptr, max_spin)
        mb = tl.minimum(rank * chunk, num_tokens)
        mn = tl.minimum((rank + 1) * chunk, num_tokens) - mb
        last = mine + (WORLD - 2) * sb
        ag = nxt + (WORLD - 1) * sb
        rr = tl.arange(0, BM)
        i4 = tl.arange(0, 4)
        col = tl.arange(0, 32)
        orig = tl.where(col < 16, col + 8, tl.where(col < 24, col - 16, 0))  # mix column of col
        GM: tl.constexpr = BM * SPLITS
        split = pid % SPLITS
        for tile in range(pid // SPLITS, tl.cdiv(mn, GM), G // SPLITS):
            r0 = tile * GM + split * BM
            r1 = tl.minimum(r0 + BM, mn)
            if D_ONLY:
                for lr in range(r0, r1):
                    g = (mb + lr).to(tl.int64) * rb
                    row = lr.to(tl.int64) * rb
                    for j in tl.static_range(NT):
                        seg = j * step + lane
                        o = row + seg
                        xp = x_addr + g + seg
                        lo, hi = _add_pair(_ld(last + o, BULK, RECV=True), _ld(xp, BULK))
                        _st(out_addr + g + seg, lo, hi, BULK)
                        _st(ag + o, lo, hi, BULK, REMOTE=True)
            else:
                # A: mhc_post, the 4 new streams replace the old ones row by row
                for lr in range(r0, r1):
                    rp = res_addr + lr.to(tl.int64) * 4 * rb
                    xp = x_addr + (mb + lr).to(tl.int64) * rb
                    _post_row(last + lr.to(tl.int64) * rb, xp, rp, post_ptr, comb_ptr, lr, rb, lane, V, NT, BULK)
                if SPLITS > 1:
                    _group_ready(post_ready, tile, SPLITS)
                else:
                    tl.debug_barrier()

                # G: pre-norm GEMM of the tile, rows r0 + rr
                rows = r0 + rr
                rmask = rows < r1
                grows = tile * GM + tl.arange(0, GM)
                part_mix = tl.full((GM, 32), 0, tl.float32)
                part_sq = tl.full((GM,), 0, tl.float32)
                for k0 in tl.range(0, 4 * H // SPLITS, BK, num_stages=GEMM_STAGES):
                    ks = split * (4 * H // SPLITS) + k0 + tl.arange(0, BK)
                    a = tl.load(
                        res_ptr + grows[:, None].to(tl.int64) * (4 * H) + ks[None, :],
                        mask=grows[:, None] < mn, other=0.0, cache_modifier=".cg",
                    ).to(tl.float32)
                    w = tl.load(fn_ptr + col[None, :] * (4 * H) + ks[:, None])
                    part_mix += tl.dot(a, w, input_precision=DOT_PRECISION)
                    part_sq += tl.sum(a * a, 1)
                if SPLITS > 1:
                    storage = partial + tile.to(tl.int64) * SPLITS * GM * 32
                    dst = storage + split * GM * 32 + tl.arange(0, GM) * 32
                    packed = tl.where(col[None, :] == 24, part_sq[:, None], part_mix)
                    tl.store(dst[:, None] + col[None, :], packed)
                    _group_ready(mix_ready, tile, SPLITS)
                    acc = tl.full((BM, 32), 0, tl.float32)
                    for j in range(SPLITS):
                        src = storage + j * GM * 32 + (split * BM + rr) * 32
                        acc += tl.load(src[:, None] + col[None, :], cache_modifier=".cg")
                    sq = tl.sum(tl.where(col[None, :] == 24, acc, 0.0), 1)
                else:
                    acc = part_mix
                    sq = part_sq
                if DUMP:
                    tl.store(dump_ptr + rows[:, None] * 25 + orig[None, :], acc,
                             mask=rmask[:, None] & (col[None, :] < 24))
                    tl.store(dump_ptr + rows * 25 + 24, sq, mask=rmask)

                # B: coefficients
                s0 = tl.load(scale_ptr)
                s1 = tl.load(scale_ptr + 1)
                s2 = tl.load(scale_ptr + 2)
                scl = tl.where(orig < 4, s0, tl.where(orig < 8, s1, s2))
                bse = tl.load(base_ptr + orig, mask=col < 24, other=0.0)
                rms = tl.rsqrt(sq / (4 * H) + rms_eps)
                m = (acc * rms[:, None]) * scl[None, :] + bse[None, :]
                cm, pp = tl.split(tl.permute(tl.reshape(m, (BM, 2, 16)), (0, 2, 1)))
                cm = _sinkhorn(tl.reshape(cm, (BM, 4, 4)), sk_eps, REPEAT)
                pp = tl.reshape(pp, (BM, 4, 4))  # [:, 0, :] pre, [:, 1, :] post
                pre = tl.sigmoid(tl.sum(tl.where(i4[None, :, None] == 0, pp, 0.0), 1)) + pre_eps
                post = tl.sigmoid(tl.sum(tl.where(i4[None, :, None] == 1, pp, 0.0), 1)) * post_mult
                tl.store(post_ptr + rows[:, None] * 4 + i4[None, :], post, mask=rmask[:, None])
                cidx = rows[:, None, None] * 16 + i4[None, :, None] * 4 + i4[None, None, :]
                tl.store(comb_ptr + cidx, cm, mask=rmask[:, None, None])
                tl.store(pre_ptr + rows[:, None] * 4 + i4[None, :], pre, mask=rmask[:, None])
                tl.debug_barrier()

                # C: weighted sum + RMSNorm, y -> my out rows and the successor's AG slot
                for lr in range(r0, r1):
                    pb = pre_ptr + lr * 4
                    p0 = tl.load(pb)
                    p1 = tl.load(pb + 1)
                    p2 = tl.load(pb + 2)
                    p3 = tl.load(pb + 3)
                    row = lr.to(tl.int64) * rb
                    rp = res_addr + row * 4
                    out_row = out_addr + (mb + lr).to(tl.int64) * rb
                    _y_row(rp, w_addr, out_row, ag + row, rb, lane, p0, p1, p2, p3, H, V, NT, norm_eps, BULK)
        _signal(succ_flag, fbase + WORLD)

        # AG steps: chunk order[p - t] arrives in slot W - 2 + t; keep it, pass it on
        for t in range(1, WORLD):
            _wait(my_flag, fbase + WORLD - 1 + t, err_ptr, max_spin)
            k = tl.load(ring + (p + WORLD - t) % WORLD)
            b = tl.minimum(k * chunk, num_tokens)
            n = tl.minimum((k + 1) * chunk, num_tokens) - b
            for tt in range(pid, tl.cdiv(n, BM), G):
                for lr in range(tt * BM, tl.minimum(tt * BM + BM, n)):
                    g = (b + lr).to(tl.int64) * rb
                    row = lr.to(tl.int64) * rb
                    for j in tl.static_range(NT):
                        seg = j * step + lane
                        o = row + seg
                        dst = out_addr + g + seg
                        src = mine + (WORLD - 2 + t) * sb + o
                        lo, hi = _ld(src, BULK, RECV=True)
                        _st(dst, lo, hi, BULK)
                        if t < WORLD - 1:
                            _st(nxt + (WORLD - 1 + t) * sb + o, lo, hi, BULK, REMOTE=True)
            if t < WORLD - 1:
                _signal(succ_flag, fbase + WORLD + t)


# Triton resolves JIT helpers in module globals, not the enclosing class.
_group_ready = PpuPlatform._group_ready


@triton.jit
def _hcu_ag(out_addr, mine, nxt, my_flag, succ_flag, ring, p, err_ptr, num_tokens, chunk, sb,
            fbase, max_spin, pid, G, lane, WORLD: tl.constexpr, H: tl.constexpr, V: tl.constexpr,
            NT: tl.constexpr, BM: tl.constexpr):
    rb: tl.constexpr = H * 2
    step: tl.constexpr = V * 16
    _signal(succ_flag, fbase + WORLD)

    # AG steps: chunk order[p - t] arrives in slot W - 2 + t; keep it, pass it on
    for t in range(1, WORLD):
        _wait(my_flag, fbase + WORLD - 1 + t, err_ptr, max_spin)
        k = tl.load(ring + (p + WORLD - t) % WORLD)
        b = tl.minimum(k * chunk, num_tokens)
        n = tl.minimum((k + 1) * chunk, num_tokens) - b
        for tt in range(pid, tl.cdiv(n, BM), G):
            for lr in range(tt * BM, tl.minimum(tt * BM + BM, n)):
                g = (b + lr).to(tl.int64) * rb
                row = lr.to(tl.int64) * rb
                for j in tl.static_range(NT):
                    seg = j * step + lane
                    o = row + seg
                    lo, hi = _ld(mine + (WORLD - 2 + t) * sb + o, False, RECV=True)
                    _st(out_addr + g + seg, lo, hi, False)
                    if t < WORLD - 1:
                        _st(nxt + (WORLD - 1 + t) * sb + o, lo, hi, False, REMOTE=True)
        if t < WORLD - 1:
            _signal(succ_flag, fbase + WORLD + t)


class HcuPlatform(_MhcBase, _rs.HcuPlatform):
    """Hygon BW1101 (gfx938, 64 CUs, wave64) specialization."""

    warp_size = 64

    def default_nchannels(self, rings) -> int:
        nr = len(rings) if rings else 1
        return max(nr, (64 // nr) * nr)

    def tile_config(self, comm, num_tokens) -> Tuple[int, int, int, int]:
        # One CTA per communication stripe, independent of AITER's K partitioning.
        return 1, comm.block_m, comm.num_warps, comm.max_programs

    def launch_shape(self, comm, num_tokens) -> Tuple[int, int]:
        tiles = triton.cdiv(triton.cdiv(num_tokens, comm.world_size), comm.block_m)
        grid = min(comm.max_programs, max(1, tiles))
        return min(grid, comm.nchannels), grid

    @triton.jit(do_not_specialize=[
        "x_addr", "res_addr", "num_tokens", "chunk", "slot_bytes", "rank", "nchan", "fbase", "max_spin",
    ])
    def rs_mhc_post_ring_kernel(
        x_addr, res_addr, post_ptr, comb_ptr, data_addrs, flag_ptrs, order_ptr, pos_ptr, err_ptr,
        num_tokens, chunk, slot_bytes, rank, nchan, fbase, max_spin,
        WORLD: tl.constexpr, H: tl.constexpr, V: tl.constexpr, NT: tl.constexpr, BM: tl.constexpr,
        D_ONLY: tl.constexpr = False,
    ):
        pid = tl.program_id(0)
        G = tl.num_programs(0)
        lane = (tl.arange(0, V) * 16).to(tl.int64)
        rb: tl.constexpr = H * 2
        step: tl.constexpr = V * 16
        sb = slot_bytes.to(tl.int64)

        c = pid % nchan
        p = tl.load(pos_ptr + c)
        ring = order_ptr + c * WORLD
        next = tl.load(ring + (p + 1) % WORLD)
        my_flag = tl.load(flag_ptrs + rank).to(tl.pointer_type(tl.int32)) + pid
        succ_flag = tl.load(flag_ptrs + next).to(tl.pointer_type(tl.int32)) + pid
        mine = tl.load(data_addrs + rank)
        nxt = tl.load(data_addrs + next)

        # RS step 0: my partial sums of chunk order[p - 1] -> succ slot 0
        k = tl.load(ring + (p + WORLD - 1) % WORLD)
        b = tl.minimum(k * chunk, num_tokens)
        n = tl.minimum((k + 1) * chunk, num_tokens) - b
        for t in range(pid, tl.cdiv(n, BM), G):
            for lr in range(t * BM, tl.minimum(t * BM + BM, n)):
                g = (b + lr).to(tl.int64) * rb
                row = lr.to(tl.int64) * rb
                for j in tl.static_range(NT):
                    o = j * step + lane
                    lo, hi = _ld(x_addr + g + o, False)
                    _st(nxt + row + o, lo, hi, False, REMOTE=True)
        _signal(succ_flag, fbase + 1)

        # RS steps 1 .. W-2: add my partial sums to the received chunk, pass it on
        for s in range(1, WORLD - 1):
            _wait(my_flag, fbase + s, err_ptr, max_spin)
            k = tl.load(ring + (p + 2 * WORLD - s - 1) % WORLD)
            b = tl.minimum(k * chunk, num_tokens)
            n = tl.minimum((k + 1) * chunk, num_tokens) - b
            for t in range(pid, tl.cdiv(n, BM), G):
                for lr in range(t * BM, tl.minimum(t * BM + BM, n)):
                    g = (b + lr).to(tl.int64) * rb
                    row = lr.to(tl.int64) * rb
                    for j in tl.static_range(NT):
                        seg = j * step + lane
                        o = row + seg
                        lo, hi = _add_pair(_ld(mine + (s - 1) * sb + o, False, RECV=True), _ld(x_addr + g + seg, False))
                        _st(nxt + s * sb + o, lo, hi, False, REMOTE=True)
            _signal(succ_flag, fbase + s + 1)

        # owner: last hop brings the partial sum of the other W - 1 ranks for my rows
        _wait(my_flag, fbase + WORLD - 1, err_ptr, max_spin)
        mb = tl.minimum(rank * chunk, num_tokens)
        mn = tl.minimum((rank + 1) * chunk, num_tokens) - mb
        last = mine + (WORLD - 2) * sb
        for tile in range(pid, tl.cdiv(mn, BM), G):
            for lr in range(tile * BM, tl.minimum((tile + 1) * BM, mn)):
                xp = x_addr + (mb + lr).to(tl.int64) * rb
                if D_ONLY:
                    # In communication-only mode res_addr is the full output, not a residual shard.
                    row = lr.to(tl.int64) * rb
                    dst = res_addr + (mb + lr).to(tl.int64) * rb
                    for j in tl.static_range(NT):
                        seg = j * step + lane
                        lo, hi = _add_pair(_ld(last + row + seg, False, RECV=True), _ld(xp + seg, False))
                        _st(dst + seg, lo, hi, False)
                        _st(nxt + (WORLD - 1) * sb + row + seg, lo, hi, False, REMOTE=True)
                else:
                    rp = res_addr + lr.to(tl.int64) * 4 * rb
                    _post_row(last + lr.to(tl.int64) * rb, xp, rp, post_ptr, comb_ptr, lr, rb, lane, V, NT, False)
        if D_ONLY:
            _hcu_ag(res_addr, mine, nxt, my_flag, succ_flag, ring, p, err_ptr, num_tokens, chunk, sb,
                    fbase, max_spin, pid, G, lane, WORLD, H, V, NT, BM)

    @triton.jit(do_not_specialize=[
        "res_addr", "w_addr", "out_addr", "num_tokens", "chunk", "slot_bytes", "rank", "nchan",
        "rms_eps", "pre_eps", "sk_eps", "post_mult", "norm_eps", "fbase", "max_spin",
    ])
    def mhc_pre_norm_ag_ring_kernel(
        res_addr, w_addr, out_addr, post_ptr, comb_ptr, mix_ptr, sq_ptr, scale_ptr, base_ptr, dump_ptr, pre_ptr,
        data_addrs, flag_ptrs, order_ptr, pos_ptr, err_ptr, num_tokens, chunk, slot_bytes, rank, nchan,
        rms_eps, pre_eps, sk_eps, post_mult, norm_eps, fbase, max_spin,
        WORLD: tl.constexpr, H: tl.constexpr, V: tl.constexpr, NT: tl.constexpr, BM: tl.constexpr,
        SPLITS: tl.constexpr, REPEAT: tl.constexpr, DUMP: tl.constexpr,
    ):
        pid = tl.program_id(0)
        G = tl.num_programs(0)
        lane = (tl.arange(0, V) * 16).to(tl.int64)
        rb: tl.constexpr = H * 2
        sb = slot_bytes.to(tl.int64)

        c = pid % nchan
        p = tl.load(pos_ptr + c)
        ring = order_ptr + c * WORLD
        next = tl.load(ring + (p + 1) % WORLD)
        my_flag = tl.load(flag_ptrs + rank).to(tl.pointer_type(tl.int32)) + pid
        succ_flag = tl.load(flag_ptrs + next).to(tl.pointer_type(tl.int32)) + pid
        mine = tl.load(data_addrs + rank)
        nxt = tl.load(data_addrs + next)
        mb = tl.minimum(rank * chunk, num_tokens)
        mn = tl.minimum((rank + 1) * chunk, num_tokens) - mb
        ag = nxt + (WORLD - 1) * sb
        rr = tl.arange(0, BM)
        i4 = tl.arange(0, 4)
        col = tl.arange(0, 32)
        orig = tl.where(col < 16, col + 8, tl.where(col < 24, col - 16, 0))
        for tile in range(pid, tl.cdiv(mn, BM), G):
            r0 = tile * BM
            r1 = tl.minimum(r0 + BM, mn)
            rows = r0 + rr
            rmask = rows < mn
            # AITER stage 0 stores [split, local token, 24] in pre, post, comb order.
            acc = tl.full((BM, 32), 0, tl.float32)
            sq = tl.full((BM,), 0, tl.float32)
            for j in range(SPLITS):
                off = j * mn + rows
                acc += tl.load(mix_ptr + off[:, None] * 24 + orig[None, :],
                               mask=rmask[:, None] & (col[None, :] < 24), other=0.0)
                sq += tl.load(sq_ptr + off, mask=rmask, other=0.0)
            if DUMP:
                tl.store(dump_ptr + rows[:, None] * 25 + orig[None, :], acc,
                         mask=rmask[:, None] & (col[None, :] < 24))
                tl.store(dump_ptr + rows * 25 + 24, sq, mask=rmask)

            # B: sigmoid + Sinkhorn coefficients
            s0 = tl.load(scale_ptr)
            s1 = tl.load(scale_ptr + 1)
            s2 = tl.load(scale_ptr + 2)
            scl = tl.where(orig < 4, s0, tl.where(orig < 8, s1, s2))
            bse = tl.load(base_ptr + orig, mask=col < 24, other=0.0)
            rms = tl.rsqrt(sq / (4 * H) + rms_eps)
            m = (acc * rms[:, None]) * scl[None, :] + bse[None, :]
            cm, pp = tl.split(tl.permute(tl.reshape(m, (BM, 2, 16)), (0, 2, 1)))
            cm = _sinkhorn(tl.reshape(cm, (BM, 4, 4)), sk_eps, REPEAT)
            pp = tl.reshape(pp, (BM, 4, 4))
            pre = tl.sigmoid(tl.sum(tl.where(i4[None, :, None] == 0, pp, 0.0), 1)) + pre_eps
            post = tl.sigmoid(tl.sum(tl.where(i4[None, :, None] == 1, pp, 0.0), 1)) * post_mult
            tl.store(post_ptr + rows[:, None] * 4 + i4[None, :], post, mask=rmask[:, None])
            cidx = rows[:, None, None] * 16 + i4[None, :, None] * 4 + i4[None, None, :]
            tl.store(comb_ptr + cidx, cm, mask=rmask[:, None, None])
            tl.store(pre_ptr + rows[:, None] * 4 + i4[None, :], pre, mask=rmask[:, None])
            tl.debug_barrier()

            # C: weighted sum + RMSNorm, written to local out and successor AG slot
            for lr in range(r0, r1):
                pb = pre_ptr + lr * 4
                p0 = tl.load(pb)
                p1 = tl.load(pb + 1)
                p2 = tl.load(pb + 2)
                p3 = tl.load(pb + 3)
                row = lr.to(tl.int64) * rb
                rp = res_addr + row * 4
                out_row = out_addr + (mb + lr).to(tl.int64) * rb
                _y_row(rp, w_addr, out_row, ag + row, rb, lane, p0, p1, p2, p3, H, V, NT, norm_eps, False)
        _hcu_ag(out_addr, mine, nxt, my_flag, succ_flag, ring, p, err_ptr, num_tokens, chunk, sb,
                fbase, max_spin, pid, G, lane, WORLD, H, V, NT, BM)


class MetaxPlatform(_MhcBase, _rs.MetaxPlatform):
    pass


class KunlunPlatform(_MhcBase, _rs.KunlunPlatform):
    pass


class MthreadsPlatform(_MhcBase, _rs.MthreadsPlatform):
    pass


_PLATFORMS = {cls.name: cls for cls in (CudaPlatform, PpuPlatform, HcuPlatform, MetaxPlatform, KunlunPlatform,
                                        MthreadsPlatform)}


def _platform(name="auto"):
    if name == "auto":
        name = _rs._platform().name
    if name not in _PLATFORMS:
        raise ValueError(f"unknown platform {name!r}, choose from {tuple(_PLATFORMS)}")
    return _PLATFORMS[name]()


class _RingComm:
    """IPC ring for a caller-owned TP group. Unlike tutorial 10, close never destroys it."""

    def _setup(self, group, device, data_bytes, cpu_group, rings, nchannels, max_spin):
        self.group = group
        self.cpu_group = cpu_group or group
        self.world_size = W = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.device = torch.device(device)
        self.max_spin = max_spin
        self._seq = self._signals = 0
        self.closed = True
        if W < 2:
            raise ValueError("needs at least 2 ranks")
        self.rings = [list(r) for r in rings]
        if not self.rings or any(sorted(r) != list(range(W)) for r in self.rings):
            raise ValueError(f"expected ring permutations of the {W} ranks, got {rings}")
        self.max_programs = self.platform.api.get_device_properties(self.device).multi_processor_count
        self.nchannels = max(1, min(nchannels, self.max_programs))
        order = [self.rings[c % len(self.rings)] for c in range(self.nchannels)]
        self.order = torch.tensor(order, dtype=torch.int32, device=self.device)
        self.pos = torch.tensor([r.index(self.rank) for r in order], dtype=torch.int32, device=self.device)
        self.err = torch.zeros(1, dtype=torch.int32, device=self.device)

        # One flag per pid follows the data slots in the same IPC allocation.
        rt = self.platform
        rt.load_runtime()
        with rt.api.device(self.device):
            self._data = rt.malloc(data_bytes + self.max_programs * 4)
            self._opened = []
            try:
                rt.api.synchronize(self.device)
                mine = (rt.ipc_get(self._data), self.max_programs, order, data_bytes, *rt.ipc_meta(self))
                everyone = [None] * W
                dist.all_gather_object(everyone, mine, group=self.cpu_group)
                if any(e[1:] != mine[1:] for e in everyone):
                    raise RuntimeError("ranks have different SM counts, rings or slot sizes")
                data_ptrs = [self._data] * W
                for r, (handle, *_) in enumerate(everyone):
                    if r != self.rank:
                        data_ptrs[r] = rt.ipc_open(handle)
                        self._opened.append(data_ptrs[r])
                align = rt.ipc_align(self)
                if any(p % align for p in data_ptrs):
                    raise ValueError(f"{rt.name} IPC buffers must be {align}B aligned")
                self.data_addrs = torch.tensor(data_ptrs, dtype=torch.int64, device=self.device)
                self.flag_ptrs = torch.tensor([p + data_bytes for p in data_ptrs], dtype=torch.int64, device=self.device)
                dist.barrier(group=self.cpu_group)
            except Exception:
                self._release()
                raise
        self.closed = False

    def _next_call(self, signals):
        base = _rs._wrap_i32(self._signals)
        self._seq += 1
        self._signals += signals
        return base

    def row_range(self, num_tokens):
        return row_range(num_tokens, self.world_size, self.rank)

    def errors(self):
        return int(self.err.item())

    def _release(self):
        for ptr in self._opened:
            self.platform.ipc_close(ptr)
        self.platform.free(self._data)

    def close(self):
        if self.closed:
            return
        with self.platform.api.device(self.device):
            self.platform.api.synchronize(self.device)
            dist.barrier(group=self.cpu_group)
            self._release()
        self.closed = True


def pad_fn(fn: torch.Tensor) -> torch.Tensor:
    """[24, 4H] fp32 -> [32, 4H] in the kernel's row order (comb, pre, post, zeros)."""
    out = torch.zeros(MIX_PAD, fn.shape[1], dtype=torch.float32, device=fn.device)
    out[:MIX] = fn[_FN_ORDER]
    return out


class fused_rs_mhc_prenorm_big_ag(_RingComm):
    """IPC buffers and platform-specific mHC launcher for one TP group.

    max_tokens: largest T of a call. Each slot holds ceil(max_tokens / W) rows of H bf16.
    Use one stream and the same collective order on all ranks. For a subgroup pass rings in TP rank order.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device,
        max_tokens: int,
        hidden_size: int = 4096,
        hc_mult: int = 4,
        cpu_group: Optional[dist.ProcessGroup] = None,
        rings: Optional[Sequence[Sequence[int]]] = None,
        nchannels: Optional[int] = None,
        max_spin: int = 1 << 22,
        block_m: Optional[int] = None,
        block_k: Optional[int] = None,
        gemm_stages: Optional[int] = None,
        max_groups: Optional[int] = None,
        num_warps: Optional[int] = None,
        splits: Optional[int] = None,
        platform="auto",
    ):
        H, W = hidden_size, dist.get_world_size(group)
        nv = H // 8
        if hc_mult != HC or H < 256 or H % 256:
            raise ValueError(f"needs hc_mult 4 and H % 256 == 0, got {hc_mult} {H}")
        if isinstance(platform, _MhcBase):
            self.platform = platform
        elif isinstance(platform, _rs._Platform):
            self.platform = _platform(platform.name)
        else:
            self.platform = _platform(platform)
        if not self.platform.ipc_supported:
            raise NotImplementedError(f"{self.platform.name}: host IPC is unavailable")
        self.hidden_size = H
        self.max_tokens = max_tokens
        if isinstance(self.platform, HcuPlatform):
            if any(v is not None for v in (block_k, gemm_stages, splits, max_groups)):
                raise ValueError("block_k, gemm_stages, splits and max_groups are PPU-only; AITER selects HCU splits")
            if H != 4096:
                raise ValueError("HCU mHC requires H=4096 for the AITER projection")
            self.block_m = 16 if block_m is None else block_m
            self.num_warps = 4 if num_warps is None else num_warps
            if self.block_m < 1 or self.block_m & (self.block_m - 1):
                raise ValueError("block_m must be a positive power of two")
            v = self.num_warps * self.platform.warp_size
            if v < 1 or nv % v:
                raise ValueError(f"num_warps={self.num_warps} does not tile H={H}")
            self.nt = nv // v
            self.rs_post = self.platform.kernel(self.platform.rs_mhc_post_ring_kernel)
            self.norm_ag = self.platform.kernel(self.platform.mhc_pre_norm_ag_ring_kernel)
            self._projection = None
        elif isinstance(self.platform, PpuPlatform):
            self.kernel = self.platform.kernel(self.platform.rs_mhc_ag_ring_kernel)
            self.block_k = self.platform.default_block_k if block_k is None else block_k
            self.gemm_stages = self.platform.default_gemm_stages if gemm_stages is None else gemm_stages
            if self.gemm_stages < 1:
                raise ValueError("gemm_stages must be positive")
            self._auto_tile = self.platform.is_auto_tile(H, block_m, splits, num_warps, max_groups)
            self.splits, self.block_m, self.num_warps, self.max_groups = self.platform.default_tile_config(
                H, block_m, splits, num_warps, max_groups
            )
            if self.max_groups < 1:
                raise ValueError("max_groups must be positive")
            self.platform.validate_tile(H, self.splits, self.block_m, self.block_k, self.num_warps)
            self.bulk_lib = self.platform.prepare_runtime(device)
        else:
            raise NotImplementedError(f"{self.platform.name}: fused rs+mhc+ag kernel is not implemented")
        if rings is None:
            if W == dist.get_world_size():
                with self.platform.api.device(device):
                    rings, _ = self.platform.default_rings(W)
            else:
                rings = [list(range(W))]
        self.slot_elems = (max_tokens + W - 1) // W * H
        # With full RS then AG, completing either phase implies every peer entered it
        # and consumed the previous phase. Keep RS and AG slots disjoint.
        data_bytes = (2 * W - 2) * self.slot_elems * 2
        if isinstance(self.platform, PpuPlatform):
            data_bytes *= 2
        if nchannels is None:
            nchannels = self.platform.default_nchannels(rings)
        self._setup(group, device, data_bytes, cpu_group, rings, nchannels, max_spin)
        max_chunk = self.slot_elems // H
        self.pre_buf = torch.empty((max_chunk, HC), dtype=torch.float32, device=self.device)
        if isinstance(self.platform, PpuPlatform):
            max_part, ready_specs = self.platform.ready_plan(
                max_chunk, self._auto_tile, self.splits, self.block_m
            )
            self.partial = torch.empty(max_part, dtype=torch.float32, device=self.device)
            self._ready_by_splits = {}
            for sp, min_gm in ready_specs:
                ntiles = max(1, triton.cdiv(max_chunk, min_gm))
                self._ready_by_splits[sp] = (
                    torch.zeros(ntiles, dtype=torch.int32, device=self.device),
                    torch.zeros(ntiles, dtype=torch.int32, device=self.device),
                )
            self._fn_cache = {}

    def tile_config(self, num_tokens: int) -> Tuple[int, int, int, int]:
        """(splits, block_m, num_warps, max_groups) selected for ``num_tokens``."""
        return self.platform.tile_config(self, num_tokens)

    def launch_shape(self, num_tokens: int) -> Tuple[int, int]:
        """(channels, programs) of a call; the same on every rank."""
        return self.platform.launch_shape(self, num_tokens)

    def _fn(self, fn: torch.Tensor) -> torch.Tensor:
        # Keep the source alive so allocator reuse across token sizes cannot hit a stale pad.
        key = (fn, fn._version)
        if key not in self._fn_cache:
            self._fn_cache = {key: pad_fn(fn)}
        return self._fn_cache[key]

    def _prepare_three_stage(self, rows):
        if self._projection is not None and self._projection[1].shape[1] == rows:
            return self._projection
        from aiter.ops.tilelang.mhc.pre_big_fuse import get_block_info
        from aiter.ops.tilelang.mhc.pre_norm_fn_splitk_kernel import mhc_pre_gemm_sqrsum_splitk_kernel

        block = get_block_info(triton.cdiv(rows, 32) * 32, 16384, self.max_programs)
        splits = block.n_splits_pre
        gemm, _ = mhc_pre_gemm_sqrsum_splitk_kernel(
            24, 16384, split_k=splits, token_block=block.token_block,
            hidden_block=block.hidden_block, round_fn_to_tf32=True,
        )
        mix = torch.empty((splits, rows, MIX), device=self.device, dtype=torch.float32)
        sq = torch.empty((splits, rows), device=self.device, dtype=torch.float32)
        self._projection = gemm, mix, sq
        return self._projection

    def _launch_three_stage(self, x, out, res, post, comb, fn, scale, base, w, dump, eps, repeat):
        T, H = x.shape
        if (fn.shape != (MIX, HC * H) or fn.dtype != torch.float32 or not fn.is_contiguous()
                or scale.numel() != 3 or base.numel() != MIX or w.numel() != H):
            raise ValueError("invalid HCU three-stage projection weights")
        if any(t.device != x.device or not t.is_contiguous() for t in (fn, scale, base, w, post, comb, res, dump)):
            raise ValueError("HCU three-stage operands must be contiguous and on the input device")
        if any(t.data_ptr() % 16 for t in (x, res, w, out)):
            raise ValueError("x, residual, weight and output require 16-byte alignment")
        with self.platform.api.device(x.device):
            if self.platform.api.is_current_stream_capturing():
                raise RuntimeError("IPC ring signals require eager execution")
            b, e = self.row_range(T)
            rows = e - b
            gemm, mix, sq = self._prepare_three_stage(max(1, rows))
            grid, ipc, tile, fbase = self._hcu_launch_args(T)
            self.last_rs_kernel = self.rs_post[(grid,)](
                x.data_ptr(), res.data_ptr(), post, comb, *ipc, fbase, self.max_spin, **tile,
            )
            if rows:
                gemm(res.view(rows, HC * H), fn, mix, sq)
            self.last_kernel = self.norm_ag[(grid,)](
                res.data_ptr(), w.data_ptr(), out.data_ptr(), post, comb, mix, sq, scale, base, dump,
                self.pre_buf, *ipc, *eps, fbase, self.max_spin,
                SPLITS=mix.shape[0], REPEAT=repeat, DUMP=dump.numel() > 1, **tile,
            )
        return out

    def _hcu_launch_args(self, T):
        W, H = self.world_size, self.hidden_size
        nchan, grid = self.launch_shape(T)
        # RS and AG share one epoch and one stripe-to-peer map, including empty stripes.
        fbase = self._next_call(2 * W - 2)
        slot = self.slot_elems * 2
        ipc = (self.data_addrs, self.flag_ptrs, self.order, self.pos, self.err,
               T, triton.cdiv(T, W), slot, self.rank, nchan)
        tile = dict(WORLD=W, H=H, V=self.num_warps * self.platform.warp_size,
                    NT=self.nt, BM=self.block_m, num_warps=self.num_warps)
        return grid, ipc, tile, fbase

    def _launch_ppu(self, x, out, res, post, comb, fn, scale, base, w, dump, eps, repeat, d_only):
        T, H = x.shape
        W = self.world_size
        splits, block_m, num_warps, _ = self.tile_config(T)
        nchan, grid = self.launch_shape(T)
        if grid > self.max_programs:
            raise ValueError(f"grid={grid} exceeds allocated IPC flags ({self.max_programs})")
        alignment = self.platform.tensor_align(self)
        for t in (x, out, res, w):
            if t.numel() and t.data_ptr() % alignment:
                raise ValueError(f"x, out, residual and norm weight must be {alignment}B aligned")
        slot_bytes = self.slot_elems * 2
        V = num_warps * self.platform.warp_size
        nt = (H // 8) // V
        post_ready, mix_ready = self._ready_by_splits[splits]
        extra = self.platform.launch_kwargs(self, splits, num_warps)
        with self.platform.api.device(x.device):
            capturing = getattr(self.platform.api, "is_current_stream_capturing", None)
            if capturing is not None and capturing():
                raise RuntimeError("IPC ring signals require eager execution")
            parity = self._seq & 1
            fbase = self._next_call(2 * W - 2)
            self.last_kernel = self.kernel[(grid,)](
                x.data_ptr(), res.data_ptr(), w.data_ptr(), out.data_ptr(),
                res, post, comb, fn, scale, base, dump, self.pre_buf,
                self.partial, post_ready, mix_ready,
                self.data_addrs, self.flag_ptrs, self.order, self.pos, self.err,
                T, (T + W - 1) // W, slot_bytes, parity * (2 * W - 2) * slot_bytes,
                self.rank, nchan, *eps, fbase, self.max_spin,
                WORLD=W, H=H, V=V, NT=nt, BM=block_m, BK=self.block_k, REPEAT=repeat,
                D_ONLY=d_only, DUMP=dump.numel() > 1,
                SPLITS=splits, GEMM_STAGES=self.gemm_stages,
                num_warps=num_warps,
                launch_cooperative_grid=splits > 1,
                **extra,
            )
        return out

    def _check(self, x, out):
        assert not self.closed
        T, H = x.shape
        if H != self.hidden_size or x.dtype != torch.bfloat16 or not x.is_contiguous():
            raise ValueError(f"x must be contiguous [T, {self.hidden_size}] bf16")
        if T > self.max_tokens:
            raise ValueError(f"{T} tokens > max_tokens {self.max_tokens}")
        if out is None:
            out = torch.empty_like(x)
        elif out.shape != x.shape or out.dtype != torch.bfloat16 or out.device != x.device or not out.is_contiguous():
            raise ValueError(f"bad out {tuple(out.shape)}")
        return out

    def ring_d(self, x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """d = bf16 sum of x over the ranks, through the same ring (RS + AG of d)."""
        out = self._check(x, out)
        if x.shape[0] == 0:
            return out
        if isinstance(self.platform, HcuPlatform):
            if x.data_ptr() % 16 or out.data_ptr() % 16:
                raise ValueError("x and output require 16-byte alignment")
            with self.platform.api.device(x.device):
                if self.platform.api.is_current_stream_capturing():
                    raise RuntimeError("IPC ring signals require eager execution")
                grid, ipc, tile, fbase = self._hcu_launch_args(x.shape[0])
                self.last_kernel = self.rs_post[(grid,)](
                    x.data_ptr(), out.data_ptr(), None, None, *ipc, fbase, self.max_spin, D_ONLY=True, **tile,
                )
            return out
        z = torch.zeros(1, device=x.device, dtype=torch.float32)
        return self._launch_ppu(x, out, x, z, z, z, z, z, x, z, (0.0,) * 5, 1, True)

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        norm_eps: float,
        out: Optional[torch.Tensor] = None,
        dump: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """x: [T, H] partial sums. residual [Tl, 4, H] bf16, post [Tl, 4] / comb [Tl, 4, 4]
        fp32 are this rank's rows and get the new values in place. Returns BF16 y [T, H].
        dump: optional [Tl, 25] fp32 receiving the raw GEMM mix (24) and sq."""
        out = self._check(x, out)
        T, H = x.shape
        b, e = self.row_range(T)
        Tl = e - b
        if tuple(residual.shape) != (Tl, HC, H) or residual.dtype != torch.bfloat16:
            raise ValueError(f"residual must be [{Tl}, 4, {H}] bf16, got {tuple(residual.shape)}")
        if tuple(post.shape) != (Tl, HC) or tuple(comb.shape) != (Tl, HC, HC):
            raise ValueError(f"post must be [{Tl}, 4], comb [{Tl}, 4, 4]")
        for t in (residual, post, comb, norm_weight):
            if not t.is_contiguous():
                raise ValueError("tensors must be contiguous")
        if post.dtype != torch.float32 or comb.dtype != torch.float32:
            raise ValueError("post / comb must be fp32")
        if T == 0:
            return out
        if dump is None:
            dump = torch.zeros(1, device=x.device, dtype=torch.float32)
        if Tl == 0:  # zero-row owner: any valid addresses, never touched
            residual, post, comb = x, dump, dump
        eps = (rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, norm_eps)
        if isinstance(self.platform, HcuPlatform):
            return self._launch_three_stage(
                x, out, residual, post, comb, fn, hc_scale.float(), hc_base.float(), norm_weight.bfloat16(),
                dump, eps, sinkhorn_repeat,
            )
        return self._launch_ppu(
            x, out, residual, post, comb, self._fn(fn), hc_scale.float(), hc_base.float(),
            norm_weight.bfloat16(), dump, eps, sinkhorn_repeat, False,
        )


def _ref_ring_d(comm, xs):
    # Each row starts at its owner's successor, rounding to BF16 at every hop.
    W, T, _ = xs.shape
    bm = comm.tile_config(T)[1] if isinstance(comm.platform, PpuPlatform) else comm.block_m
    nchan, grid = comm.launch_shape(T)
    rows = torch.arange(T, device=xs.device)
    chunk = triton.cdiv(T, W)
    owner = rows // chunk
    channel = (rows % chunk // bm % grid) % nchan
    order = comm.order[channel].long()
    pos = order.argsort(1)[rows, owner]
    d = xs[order[rows, (pos + 1) % W], rows]
    for s in range(2, W + 1):
        d = (d.float() + xs[order[rows, (pos + s) % W], rows].float()).bfloat16()
    return d


def _ref_mhc(d, residual, post, comb, fn, scale, base, w, eps, repeat):
    new = (post[:, :, None] * d.float()[:, None, :] + torch.einsum("tij,tih->tjh", comb, residual.float())).bfloat16()
    nf = new.float().flatten(1)
    mix = nf @ fn.T
    sq = nf.square().sum(1)
    m = mix * torch.rsqrt(sq / nf.shape[1] + eps)[:, None]
    pre = torch.sigmoid(m[:, :4] * scale[0] + base[:4]) + eps
    post = torch.sigmoid(m[:, 4:8] * scale[1] + base[4:8]) * 2
    cm = (m[:, 8:] * scale[2] + base[8:]).reshape(-1, 4, 4).softmax(-1) + eps
    for i in range(repeat):
        if i:
            cm = cm / (cm.sum(2, keepdim=True) + eps)
        cm = cm / (cm.sum(1, keepdim=True) + eps)
    z = (pre[:, :, None] * new.float()).sum(1)
    inv = torch.rsqrt(z.square().mean(1, keepdim=True) + eps)
    return new, post, cm, (z.bfloat16().float() * inv * w.float()).bfloat16(), mix, sq


def _time(comm, fn, iters, reset=None):
    # Match the original benchmark: reset outside the window, then median of per-step rank maxima.
    api = comm.platform.api
    times = []
    for i in range(5 + iters):
        if reset is not None:
            reset()
        api.synchronize()
        dist.barrier()
        a, b = api.Event(enable_timing=True), api.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        api.synchronize()
        if i >= 5:
            times.append(a.elapsed_time(b) * 1e3)
    times = torch.tensor(times, device=comm.device)
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    return statistics.median(times.tolist())


def _run(comm, T, iters, baseline=False):
    W, H, device = comm.world_size, comm.hidden_size, comm.device
    b, e = comm.row_range(T)
    eps, repeat = 1e-6, 20
    gx = torch.Generator(device=device).manual_seed(123 + comm.rank)
    x = torch.randn(T, H, generator=gx, device=device).bfloat16()
    xs = [torch.empty_like(x) for _ in range(W)]
    dist.all_gather(xs, x)
    xs = torch.stack(xs)
    g = torch.Generator(device=device).manual_seed(321)
    residual = torch.randn(T, HC, H, generator=g, device=device).bfloat16()
    post = torch.rand(T, HC, generator=g, device=device) * 2
    comb = torch.rand(T, HC, HC, generator=g, device=device)
    fn = torch.randn(MIX, HC * H, generator=g, device=device) * 1e-2
    scale = torch.tensor([0.5, 0.7, 0.9], device=device)
    base = torch.randn(MIX, generator=g, device=device) * 0.1
    w = (1 + 0.1 * torch.randn(H, generator=g, device=device)).bfloat16()
    state = (residual[b:e], post[b:e], comb[b:e])
    local = [t.clone() for t in state]
    y = torch.empty_like(x)

    def reset():
        for dst, src in zip(local, state):
            dst.copy_(src)

    def fused(dump=None):
        comm(x, *local, fn, scale, base, w, eps, eps, eps, 2.0, repeat, eps, out=y, dump=dump)

    d = comm.ring_d(x)
    dump = torch.empty((max(1, e - b), MIX + 1), device=device, dtype=torch.float32)
    fused(dump)
    ref_d = _ref_ring_d(comm, xs)
    res, po, cm, ref_y, mix, sq = _ref_mhc(ref_d, residual, post, comb, fn, scale, base, w, eps, repeat)
    bad = [(d != ref_d).any()]
    for actual, expected, atol, rtol in (
        (local[0], res[b:e], 0.02, 0.016), (local[1], po[b:e], 0.01, 0.01),
        (local[2], cm[b:e], 0.01, 0.01), (y, ref_y, 0.02, 0.016),
        (dump[:e - b, :MIX], mix[b:e], 0.02, 0.01), (dump[:e - b, MIX], sq[b:e], 0.01, 1e-4),
    ):
        bad.append((~torch.isclose(actual.float(), expected.float(), atol=atol, rtol=rtol)).any())
    failures = torch.stack(bad + [comm.err[0] != 0]).int()
    dist.all_reduce(failures, op=dist.ReduceOp.MAX)
    if failures.any():
        raise AssertionError(f"T={T} failed [ring_d, residual, post, comb, y, mix, sq, timeout]: {failures.tolist()}")
    ring_us = _time(comm, lambda: comm.ring_d(x, out=d), iters)
    fused_us = _time(comm, fused, iters, reset)
    native_us = None
    if baseline:
        # Native pipeline: all_reduce the full [T, H] partial sum, then every rank runs
        # mhc_post + pre-norm GEMM + mhc_pre (Sinkhorn) + RMSNorm over all T rows
        # (W times the rows owned by the fused kernel), as in the original un-fused path.
        nat_x = torch.empty_like(x)
        nat_res = torch.empty_like(residual)
        nat_post = torch.empty_like(post)
        nat_comb = torch.empty_like(comb)

        def nat_reset():
            nat_x.copy_(x)
            nat_res.copy_(residual)
            nat_post.copy_(post)
            nat_comb.copy_(comb)

        def native():
            dist.all_reduce(nat_x)
            _ref_mhc(nat_x, nat_res, nat_post, nat_comb, fn, scale, base, w, eps, repeat)

        native_us = _time(comm, native, iters, nat_reset)
    dist.all_reduce(comm.err)
    if comm.errors():
        raise RuntimeError(f"T={T} ring timeouts: {comm.errors()}")
    if comm.rank == 0:
        extra = f" native={native_us:.1f} us" if native_us is not None else ""
        if isinstance(comm.platform, HcuPlatform):
            tile = f"three_stage BM={comm.block_m} AITER_splits={comm._projection[1].shape[0]}"
        else:
            tile = f"tile={comm.tile_config(T)}"
        print(f"T={T} PASS {tile} channels/grid={comm.launch_shape(T)} "
              f"ring_d={ring_us:.1f} us fused={fused_us:.1f} us{extra}", flush=True)


def main():
    platform = _platform(os.environ.get("RS_NORM_AG_PLATFORM", "auto"))
    if not platform.ipc_supported:
        raise NotImplementedError(f"{platform.name}: host IPC is unavailable")
    if os.environ["WORLD_SIZE"] != os.environ["LOCAL_WORLD_SIZE"]:
        raise ValueError("requires a single node")
    local = int(os.environ["LOCAL_RANK"])
    platform.api.set_device(local)
    device = torch.device(platform.device_type, local)
    tokens = [int(t) for t in os.environ.get("TOKENS", "1,512,1024,2048,4096,8192").split(",")]
    iters = int(os.environ.get("ITERS", "20"))
    if min(tokens) < 1 or iters < 1:
        raise ValueError("TOKENS and ITERS must be positive")

    def env_int(name):
        return int(os.environ[name]) if name in os.environ else None

    dist.init_process_group("nccl", device_id=device)
    try:
        ppu_options = {}
        if isinstance(platform, PpuPlatform):
            ppu_options = dict(splits=env_int("SPLITS"), block_k=env_int("BLOCK_K"),
                               gemm_stages=env_int("GEMM_STAGES"), max_groups=env_int("MAX_GROUPS"))
        comm = fused_rs_mhc_prenorm_big_ag(
            dist.group.WORLD, device, max(tokens), cpu_group=dist.new_group(backend="gloo"), platform=platform,
            nchannels=env_int("NCHANNELS"),
            block_m=env_int("BLOCK_M"),
            num_warps=env_int("NUM_WARPS"),
            **ppu_options,
        )
        try:
            if comm.rank == 0:
                detail = ("AITER" if isinstance(platform, HcuPlatform)
                          else f"bulk={bool(comm.bulk_lib)} bk={comm.block_k} stages={comm.gemm_stages}")
                print(f"{platform.name} W={comm.world_size} mode=ring peer=ipc {detail} rings={comm.rings}",
                      flush=True)
            baseline = os.environ.get("NATIVE_BASELINE", "0").lower() in ("1", "true", "yes")
            for T in tokens:
                _run(comm, T, iters, baseline)
        finally:
            comm.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
