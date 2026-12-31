"""
Intra-node fused collectives with norms.

Port of FlagGems ``fused/fused_rs_norm_ag.py``, two operations on one shared buffer:

* ``rs_norm_ag_kernel``: reduce-scatter + residual add + RMSNorm + all-gather for pure
  TP, replaces ``all_reduce(x); x, residual = fused_add_rms_norm(x, residual)``.
  gather=False stops after the norm (RS + add + RMSNorm, every rank keeps its rows).
* ``qkv_norm_ag_kernel``: the other end of gather=False for MLA. RMSNorm q / kv of the
  scattered qkv_a output and all-gather it, replaces ``all_gather; q_a_layernorm;
  kv_a_layernorm``.

Rank r owns rows [r * chunk, min(T, (r + 1) * chunk)), chunk = ceil(T / W). Program pid
handles local rows pid, pid + G, ... of every chunk. Two-shot RS sends each partial directly to
its row owner, which sums in fp32, adds the residual and applies RMSNorm. With gather=True
the owner sends its results to every peer. Each sender has a separate data slot per phase
and a single progress flag per pid on the receiver.

On the ring path, channel c is a ring order[c] over the ranks. Program pid belongs to
channel pid % C. Ring position p:
  RS step s = 0 .. W-2   send x + received partial of chunk order[p-s-1] -> succ slot s
  owner                  slot W-2 + my x + residual, RMSNorm, keep the residual
  AG step t = 0 .. W-2   forward my normed chunk (t = 0) or the one received -> succ slot W-1+t
Every send is followed by one flag write on the successor, so the receiver waits for
flag >= base + step. Flags only grow and are written with absolute values, so calls may
launch different grids. The parity of the data slots flips every call: a predecessor that
runs ahead into call n + 1 never touches what call n still reads. Every rank must make the
same calls in the same order on one stream, with the same collective mode.

RingComm(cuda_graph=True) keeps (parity, base) on the device so calls can be captured: the
last program of a call advances it for the next one. False (default) passes them as host
scalars and refuses capture.

Pass mode="ring" or mode="twoshot" to RingComm to select the collective for both kernels.
If mode is omitted, RS_NORM_AG_MODE overrides the platform default (ring on PPU, twoshot elsewhere).
RingComm also selects the host platform, ring orders and peer transport. The
launchers pass the peer address, receive load, remote store and flag operations as
constexpr JIT functions. IPC uses a peer address table. TLE uses a FlagCX window.
The default remote store is an ordinary masked store on all platforms.

Run from the repository root on one node with at least two GPUs:

    NPROC_PER_NODE=8 bash python/tutorials/tle/10-intra-node-rs-norm-ag.sh

Env: H (7168), Q / KV / D (1536 / 512 / 2112, DeepSeek-V3 MLA), DTYPE (bf16 / fp16),
TOKENS (comma list for the benchmark), ITERS, NCHANNELS, PEER (auto / tle / ipc),
RS_NORM_AG_PLATFORM (auto / ppu / hcu / metax / xpu / mthreads / cuda), RINGS (auto / identity / ppu810e), OUT_JSON (write the benchmark there),
COMPARE_FLAGGEMS (path of FlagGems fused_rs_norm_ag.py, benchmarked alongside).
TLE needs matching FlagTree/FlagCX runtime and device bitcode (FLAGCX_MODULE_PATH or
~/.flagtree/flagcx).
"""

import ctypes
import hashlib
import importlib.util
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

import triton
import triton.language as tl
from triton.language import core

try:
    import triton.experimental.tle.language as tle
except ImportError:  # vendor Triton without TLE: only the IPC path
    tle = None


@triton.jit
def _epoch_begin(state_ptr, host_parity, host_base, DEVICE_EPOCH: tl.constexpr):
    # (seq, parity, base) of this call: from call_state in graph mode, host scalars otherwise
    if DEVICE_EPOCH:
        seq = tl.load(state_ptr, cache_modifier=".cg")
        base = tl.load(state_ptr + 1, cache_modifier=".cg")
        parity = seq & 1
    else:
        seq = host_parity
        parity = host_parity
        base = host_base
    return seq, parity, base


@triton.jit
def _epoch_end(state_ptr, seq, base, signals, DEVICE_EPOCH: tl.constexpr):
    # graph mode: the last program to arrive advances call_state for the next call. Every
    # program read it at entry, before its arrival, so none of this call sees the new value;
    # the next call is a later kernel on the same stream and does.
    if DEVICE_EPOCH:
        tl.debug_barrier()
        arrived = tl.atomic_add(state_ptr + 2, 1)
        if arrived == tl.num_programs(0) - 1:
            tl.store(state_ptr, seq + 1)
            tl.store(state_ptr + 1, base + signals)
            tl.store(state_ptr + 2, 0)


@triton.jit
def _signal(flag, value):
    # all stores of this program are issued before thread 0 releases the flag
    tl.debug_barrier()
    tl.atomic_xchg(flag, value, sem="release", scope="sys")


@triton.jit
def _wait(flag, target, err_ptr, max_spin):
    # cas(-1, -1) is an acquire read that is not hoisted out of the loop; the
    # difference keeps the compare right across int32 wrap
    i = 0
    v = tl.atomic_cas(flag, -1, -1, sem="acquire", scope="sys")
    while ((v - target) < 0) & (i < max_spin):
        v = tl.atomic_cas(flag, -1, -1, sem="acquire", scope="sys")
        i += 1
    if i >= max_spin:
        tl.atomic_add(err_ptr, 1)
    tl.debug_barrier()


@triton.jit
def _ipc_ptr(ctx: tl.constexpr, peer_ptr, rank, dtype: tl.constexpr, offset):
    # IPC path: element `offset` of `rank`'s buffer
    return tl.load(peer_ptr + rank).to(tl.pointer_type(dtype)) + offset


@triton.jit
def _tle_ptr(ctx: tl.constexpr, peer_ptr, rank, dtype: tl.constexpr, offset):
    return tle.remote(ctx, shard_id=rank, space="device", dtype=dtype, offset=offset)


@triton.jit
def _recv_load(ptr, mask):
    return tl.load(ptr, mask=mask, other=0.0, cache_modifier=".cg")


@triton.jit
def _remote_store(ptr, value, mask):
    tl.store(ptr, value, mask=mask)


@triton.jit
def _direct_ag_store(y, offsets, mask, rank, peer_ptr, ag_pe, se, WORLD: tl.constexpr, dist_ctx: tl.constexpr,
                     PEER_PTR: tl.constexpr, REMOTE_STORE: tl.constexpr):
    for d in range(1, WORLD):
        peer = (rank + d) % WORLD
        dst = PEER_PTR(dist_ctx, peer_ptr, peer, y.dtype, ag_pe + (d - 1) * se)
        REMOTE_STORE(dst + offsets, y, mask=mask)


# fp8 AG: a row travels as H // 4 int32 words (four e4m3 codes each) plus one int32 (fp32 scale).
@triton.jit
def _quant_row(y, mask, FP8_MAX: tl.constexpr):
    # per-token scale = max(amax, 1e-10) / FP8_MAX
    s = tl.maximum(tl.max(tl.where(mask, tl.abs(y), 0.0)), 1e-10) / FP8_MAX
    return tl.clamp(y / s, -FP8_MAX, FP8_MAX), s


@triton.jit
def _pack_fp8(q, BLOCK_H: tl.constexpr):
    # four codes per int32; the shifted bytes do not overlap, so the sum is an OR
    c4 = tl.reshape(q.to(tl.uint8, bitcast=True).to(tl.int32), (BLOCK_H // 4, 4))
    return tl.sum(c4 << (tl.arange(0, 4) * 8)[None, :], axis=1)


@triton.jit
def _pack_bf16(y, BLOCK_N: tl.constexpr):
    # two 16-bit elements per int32 (little-endian)
    u2 = tl.reshape(y.to(tl.uint16, bitcast=True).to(tl.int32), (BLOCK_N // 2, 2))
    return tl.sum(u2 << (tl.arange(0, 2) * 16)[None, :], axis=1)


@triton.jit
def _quant_row_min_scale(y, mask, FP8_MAX: tl.constexpr, SCALE_MIN: tl.constexpr):
    s = tl.maximum(tl.max(tl.where(mask, tl.abs(y), 0.0)) / FP8_MAX, SCALE_MIN)
    return tl.clamp(y * (1.0 / s), -FP8_MAX, FP8_MAX), s


@triton.jit
def _scatter_qkv_fp8_row(
    q_fp8_32, q_scale_32, kv_32, kpe_32, kw_32, row, v, wc,
    Q4: tl.constexpr, KV2: tl.constexpr, R2: tl.constexpr, KW2: tl.constexpr,
    OFF_KV: tl.constexpr, OFF_KPE: tl.constexpr, OFF_KW: tl.constexpr, OFF_S: tl.constexpr,
    HAS_KW: tl.constexpr,
):
    tl.store(q_fp8_32 + row * Q4 + wc, v, mask=wc < Q4)
    tl.store(kv_32 + row * KV2 + (wc - OFF_KV), v, mask=(wc >= OFF_KV) & (wc < OFF_KPE))
    if R2 > 0:
        tl.store(kpe_32 + row * R2 + (wc - OFF_KPE), v, mask=(wc >= OFF_KPE) & (wc < OFF_KW))
    if HAS_KW:
        tl.store(kw_32 + row * KW2 + (wc - OFF_KW), v, mask=(wc >= OFF_KW) & (wc < OFF_S))
    tl.store(q_scale_32 + row + wc * 0, v, mask=wc == OFF_S)


@triton.jit
def _store_quant_row(q32_ptr, s32_ptr, row, v, wc, H4: tl.constexpr):
    # v: the H4 + 1 words of a received row
    tl.store(q32_ptr + row * H4 + wc, v, mask=wc < H4)
    tl.store(s32_ptr + row + wc * 0, v, mask=wc == H4)


@triton.jit
def _direct_ag_finish(out_ptr, mine, flag_ptr, peer_ptr, flag_off, rank, ready, num_tokens, chunk, se, cols, mask,
                      err_ptr, max_spin, WORLD: tl.constexpr, WIDTH: tl.constexpr, dist_ctx: tl.constexpr,
                      PEER_PTR: tl.constexpr, RECV_LOAD: tl.constexpr, SIGNAL: tl.constexpr, WAIT: tl.constexpr,
                      q_ptr=None, s_ptr=None, QUANT: tl.constexpr = False, BLOCK_W: tl.constexpr = 1):
    pid = tl.program_id(0)
    flags = pid * (WORLD - 1)
    for d in range(1, WORLD):
        peer = (rank + d) % WORLD
        SIGNAL(PEER_PTR(dist_ctx, peer_ptr, peer, tl.int32, flag_off + flags + d - 1), ready)
    for d in range(1, WORLD):
        WAIT(flag_ptr + flags + (d - 1), ready, err_ptr, max_spin)
        owner = (rank + WORLD - d) % WORLD
        begin = tl.minimum(owner * chunk, num_tokens)
        rows = tl.minimum((owner + 1) * chunk, num_tokens) - begin
        for lr in range(pid, rows, tl.num_programs(0)):
            if QUANT:
                H4: tl.constexpr = WIDTH // 4
                wc = tl.arange(0, BLOCK_W)
                r32 = lr.to(tl.int64) * (H4 + 1)
                v = RECV_LOAD(mine.to(tl.pointer_type(tl.int32)) + (d - 1) * (se // 2) + r32 + wc, mask=wc <= H4)
                _store_quant_row(q_ptr.to(tl.pointer_type(tl.int32)), s_ptr.to(tl.pointer_type(tl.int32)),
                                 (begin + lr).to(tl.int64), v, wc, H4)
            else:
                v = RECV_LOAD(mine + (d - 1) * se + lr.to(tl.int64) * WIDTH + cols, mask=mask)
                tl.store(out_ptr + (begin + lr).to(tl.int64) * WIDTH + cols, v, mask=mask)


@triton.jit
def _ring_ag_finish(out_ptr, mine, nxt, my_flag, succ_flag, ring, p, base, num_tokens, chunk, se, cols, mask,
                    err_ptr, max_spin, WORLD: tl.constexpr, WIDTH: tl.constexpr, RECV_LOAD: tl.constexpr,
                    REMOTE_STORE: tl.constexpr, SIGNAL: tl.constexpr, WAIT: tl.constexpr, q_ptr=None, s_ptr=None,
                    QUANT: tl.constexpr = False, BLOCK_W: tl.constexpr = 1):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    SIGNAL(succ_flag, base + 1)

    for t in range(1, WORLD):
        WAIT(my_flag, base + t, err_ptr, max_spin)
        k = tl.load(ring + (p + WORLD - t) % WORLD)
        b = tl.minimum(k * chunk, num_tokens)
        n = tl.minimum((k + 1) * chunk, num_tokens) - b
        for lr in range(pid, n, G):
            if QUANT:
                H4: tl.constexpr = WIDTH // 4
                wc = tl.arange(0, BLOCK_W)
                r32 = lr.to(tl.int64) * (H4 + 1)
                v = RECV_LOAD(mine.to(tl.pointer_type(tl.int32)) + (t - 1) * (se // 2) + r32 + wc, mask=wc <= H4)
                _store_quant_row(q_ptr.to(tl.pointer_type(tl.int32)), s_ptr.to(tl.pointer_type(tl.int32)),
                                 (b + lr).to(tl.int64), v, wc, H4)
                if t < WORLD - 1:
                    REMOTE_STORE(nxt.to(tl.pointer_type(tl.int32)) + t * (se // 2) + r32 + wc, v, mask=wc <= H4)
            else:
                row = lr.to(tl.int64) * WIDTH
                v = RECV_LOAD(mine + (t - 1) * se + row + cols, mask=mask)
                tl.store(out_ptr + (b + lr).to(tl.int64) * WIDTH + cols, v, mask=mask)
                if t < WORLD - 1:
                    REMOTE_STORE(nxt + t * se + row + cols, v, mask=mask)
        if t < WORLD - 1:
            SIGNAL(succ_flag, base + t + 1)


@triton.jit(do_not_specialize=[
    "num_tokens", "chunk", "slot_elems", "parity_elems", "flag_off", "host_parity", "host_base", "rank", "nchan",
    "eps", "max_spin"
])
def rs_norm_ag_kernel(
    x_ptr,  # [T, H] partial sums
    res_ptr,  # [rows of this rank, H], updated in place
    w_ptr,  # [H]
    out_ptr,  # [T, H], may alias x; QUANT: [rows of this rank, H]
    q_ptr,  # QUANT: fp8 of the normed rows, [T, H] with DO_AG else [rows of this rank, H]
    s_ptr,  # QUANT: fp32 scale of every row of q
    buf_ptr,  # local data slots (start of the shared buffer), x dtype
    flag_ptr,  # local flags: [pid] for ring, [pid, source slot] for twoshot
    peer_ptr,  # int64 [W], every rank's buffer (IPC path)
    order_ptr,  # int32 [C, W], ring of every channel
    pos_ptr,  # int32 [C], my position in every ring
    err_ptr,  # int32 [1], wait timeouts
    dist_ctx: tl.constexpr,  # FlagCX window (TLE path)
    num_tokens,
    chunk,
    slot_elems,
    flag_off,  # int32 offset of the flags in the shared buffer
    parity_elems,  # elements of one parity of data slots
    call_state_ptr,  # int32 [4] seq, base, arrivals (graph mode)
    host_parity,  # eager mode: parity and flag base of this call (int32, wraps)
    host_base,
    rank,
    nchan,
    eps,
    max_spin,
    WORLD: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    TWO_SHOT: tl.constexpr,
    DO_AG: tl.constexpr,  # False: stop after the norm, out holds only my rows
    QUANT: tl.constexpr,  # per-token fp8 codes + scale of the normed rows, AG'd in place of the rows with DO_AG
    FP8_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,  # QUANT without DO_AG: scale floor of vLLM's per-token fp8 quant
    BLOCK_W: tl.constexpr,  # QUANT: >= H / 4 + 1, the int32 words of a row on the wire
    PEER_PTR: tl.constexpr,
    RECV_LOAD: tl.constexpr,
    REMOTE_STORE: tl.constexpr,
    SIGNAL: tl.constexpr,
    WAIT: tl.constexpr,
    DEVICE_EPOCH: tl.constexpr,  # graph mode
):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_H)
    m = cols < H
    dt = x_ptr.dtype.element_ty
    H4: tl.constexpr = H // 4

    seq, parity, base = _epoch_begin(call_state_ptr, host_parity, host_base, DEVICE_EPOCH)
    pe = parity.to(tl.int64) * parity_elems
    se = slot_elems.to(tl.int64)
    mine = buf_ptr + pe
    ag_offset = (WORLD - 1) * se
    steps: tl.constexpr = 1 if TWO_SHOT else WORLD - 1

    if TWO_SHOT:
        flags = flag_ptr + pid * (WORLD - 1)
        remote_flag_off = flag_off + pid * (WORLD - 1)

        # Slot d - 1 on a receiver belongs to the source d ranks behind it.
        for d in range(1, WORLD):
            owner = (rank + d) % WORLD
            begin = tl.minimum(owner * chunk, num_tokens)
            rows = tl.minimum((owner + 1) * chunk, num_tokens) - begin
            dst = PEER_PTR(dist_ctx, peer_ptr, owner, dt, pe + (d - 1) * se)
            for lr in range(pid, rows, G):
                row = lr.to(tl.int64) * H
                v = tl.load(x_ptr + begin.to(tl.int64) * H + row + cols, mask=m)
                REMOTE_STORE(dst + row + cols, v, mask=m)
            SIGNAL(PEER_PTR(dist_ctx, peer_ptr, owner, tl.int32, remote_flag_off + d - 1), base + 1)

        for slot in range(WORLD - 1):
            WAIT(flags + slot, base + 1, err_ptr, max_spin)
    else:
        c = pid % nchan
        p = tl.load(pos_ptr + c)
        ring = order_ptr + c * WORLD
        nxt_rank = tl.load(ring + (p + 1) % WORLD)
        my_flag = flag_ptr + pid
        succ_flag = PEER_PTR(dist_ctx, peer_ptr, nxt_rank, tl.int32, flag_off + pid)
        nxt = PEER_PTR(dist_ctx, peer_ptr, nxt_rank, dt, pe)

        # RS step 0: my partial sums of chunk order[p - 1] -> succ slot 0
        k = tl.load(ring + (p + WORLD - 1) % WORLD)
        b = tl.minimum(k * chunk, num_tokens)
        n = tl.minimum((k + 1) * chunk, num_tokens) - b
        for lr in range(pid, n, G):
            v = tl.load(x_ptr + (b + lr).to(tl.int64) * H + cols, mask=m)
            REMOTE_STORE(nxt + lr.to(tl.int64) * H + cols, v, mask=m)
        SIGNAL(succ_flag, base + 1)

        # RS steps 1 .. W-2: add my partial sums to the received chunk, pass it on
        for s in range(1, WORLD - 1):
            WAIT(my_flag, base + s, err_ptr, max_spin)
            k = tl.load(ring + (p + 2 * WORLD - s - 1) % WORLD)
            b = tl.minimum(k * chunk, num_tokens)
            n = tl.minimum((k + 1) * chunk, num_tokens) - b
            for lr in range(pid, n, G):
                row = lr.to(tl.int64) * H
                # written by a peer: bypass L1
                acc = RECV_LOAD(mine + (s - 1) * se + row + cols, mask=m).to(tl.float32)
                acc += tl.load(x_ptr + (b + lr).to(tl.int64) * H + cols, mask=m).to(tl.float32)
                REMOTE_STORE(nxt + s * se + row + cols, acc.to(dt), mask=m)
            SIGNAL(succ_flag, base + s + 1)

        # owner: the last hop brings the sum of the other W - 1 ranks of my rows
        WAIT(my_flag, base + WORLD - 1, err_ptr, max_spin)

    mb = tl.minimum(rank * chunk, num_tokens)
    mn = tl.minimum((rank + 1) * chunk, num_tokens) - mb
    w = tl.load(w_ptr + cols, mask=m, other=0.0).to(tl.float32)
    for lr in range(pid, mn, G):
        row = lr.to(tl.int64) * H
        g = (mb + lr).to(tl.int64) * H
        x = tl.load(x_ptr + g + cols, mask=m, other=0.0).to(tl.float32)
        if TWO_SHOT:
            for slot in range(WORLD - 1):
                x += RECV_LOAD(mine + slot * se + row + cols, mask=m).to(tl.float32)
        else:
            x += RECV_LOAD(mine + (WORLD - 2) * se + row + cols, mask=m).to(tl.float32)
        x += tl.load(res_ptr + row + cols, mask=m, other=0.0).to(tl.float32)
        rrms = 1 / tl.sqrt(tl.sum(x * x) / H + eps)
        tl.store(res_ptr + row + cols, x.to(dt), mask=m)
        y = (x * rrms * w).to(dt)
        if QUANT and not DO_AG:
            tl.store(out_ptr + row + cols, y, mask=m)
            q, sc = _quant_row_min_scale(y.to(tl.float32), m, FP8_MAX, SCALE_MIN)
            tl.store(q_ptr + row + cols, q.to(q_ptr.dtype.element_ty), mask=m)
            tl.store(s_ptr + lr, sc)
        elif QUANT:
            tl.store(out_ptr + row + cols, y, mask=m)
            q, sc = _quant_row(y.to(tl.float32), m, FP8_MAX)
            words = _pack_fp8(q.to(q_ptr.dtype.element_ty), BLOCK_H)
            wi = tl.arange(0, BLOCK_H // 4)
            wm = wi < H4
            r32 = lr.to(tl.int64) * (H4 + 1)
            tl.store(q_ptr.to(tl.pointer_type(tl.int32)) + (mb + lr).to(tl.int64) * H4 + wi, words, mask=wm)
            tl.store(s_ptr + mb + lr, sc)
            scale_word = sc.to(tl.int32, bitcast=True)
            if TWO_SHOT:
                _direct_ag_store(words, r32 + wi, wm, rank, peer_ptr, (pe + ag_offset) // 2, se // 2, WORLD, dist_ctx,
                                 PEER_PTR, REMOTE_STORE)
                _direct_ag_store(scale_word, r32 + H4, True, rank, peer_ptr, (pe + ag_offset) // 2, se // 2, WORLD,
                                 dist_ctx, PEER_PTR, REMOTE_STORE)
            else:
                nxt32 = nxt.to(tl.pointer_type(tl.int32)) + ag_offset // 2
                REMOTE_STORE(nxt32 + r32 + wi, words, mask=wm)
                REMOTE_STORE(nxt32 + r32 + H4, scale_word, mask=True)
        elif DO_AG:
            tl.store(out_ptr + g + cols, y, mask=m)
            if TWO_SHOT:
                _direct_ag_store(y, row + cols, m, rank, peer_ptr, pe + ag_offset, se, WORLD, dist_ctx, PEER_PTR,
                                 REMOTE_STORE)
            else:
                REMOTE_STORE(nxt + ag_offset + row + cols, y, mask=m)
        else:
            tl.store(out_ptr + row + cols, y, mask=m)

    if DO_AG:
        if TWO_SHOT:
            _direct_ag_finish(out_ptr, mine + ag_offset, flag_ptr, peer_ptr, flag_off, rank, base + 2, num_tokens,
                              chunk, se, cols, m, err_ptr, max_spin, WORLD, H, dist_ctx, PEER_PTR, RECV_LOAD, SIGNAL,
                              WAIT, q_ptr, s_ptr, QUANT, BLOCK_W)
        else:
            _ring_ag_finish(out_ptr, mine + ag_offset, nxt + ag_offset, my_flag, succ_flag, ring, p, base + steps,
                            num_tokens, chunk, se, cols, m, err_ptr, max_spin, WORLD, H, RECV_LOAD, REMOTE_STORE,
                            SIGNAL, WAIT, q_ptr, s_ptr, QUANT, BLOCK_W)
        _epoch_end(call_state_ptr, seq, base, 2 * steps, DEVICE_EPOCH)
    else:
        _epoch_end(call_state_ptr, seq, base, steps, DEVICE_EPOCH)


@triton.jit(do_not_specialize=[
    "num_tokens", "chunk", "slot_elems", "parity_elems", "flag_off", "host_parity", "host_base", "rank", "nchan",
    "q_eps", "kv_eps", "max_spin"
])
def qkv_norm_ag_kernel(
    x_ptr,  # [rows of this rank, D] qkv_a output: [q | kv | rest]
    qw_ptr,  # [Q]
    kvw_ptr,  # [KV]
    out_ptr,  # [T, D]
    buf_ptr,  # local data slots (start of the shared buffer), out dtype
    flag_ptr,  # local flags: [pid] for ring, [pid, source slot] for twoshot
    peer_ptr,  # int64 [W], every rank's buffer (IPC path)
    order_ptr,  # int32 [C, W], ring of every channel
    pos_ptr,  # int32 [C], my position in every ring
    err_ptr,  # int32 [1], wait timeouts
    dist_ctx: tl.constexpr,  # FlagCX window (TLE path)
    num_tokens,
    chunk,
    slot_elems,
    flag_off,
    parity_elems,  # elements of one parity of data slots
    call_state_ptr,  # int32 [4] seq, base, arrivals (graph mode)
    host_parity,  # eager mode: parity and flag base of this call (int32, wraps)
    host_base,
    rank,
    nchan,
    q_eps,
    kv_eps,
    max_spin,
    WORLD: tl.constexpr,
    TWO_SHOT: tl.constexpr,
    D: tl.constexpr,
    Q: tl.constexpr,
    KV: tl.constexpr,
    BLOCK: tl.constexpr,
    PEER_PTR: tl.constexpr,
    RECV_LOAD: tl.constexpr,
    REMOTE_STORE: tl.constexpr,
    SIGNAL: tl.constexpr,
    WAIT: tl.constexpr,
    DEVICE_EPOCH: tl.constexpr,  # graph mode
):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    cols = tl.arange(0, BLOCK)
    in_row = cols < D
    is_q = cols < Q
    is_kv = (cols >= Q) & (cols < Q + KV)
    dt = out_ptr.dtype.element_ty

    seq, parity, base = _epoch_begin(call_state_ptr, host_parity, host_base, DEVICE_EPOCH)
    pe = parity.to(tl.int64) * parity_elems
    se = slot_elems.to(tl.int64)
    mine = buf_ptr + pe
    if not TWO_SHOT:
        c = pid % nchan
        p = tl.load(pos_ptr + c)
        ring = order_ptr + c * WORLD
        nxt_rank = tl.load(ring + (p + 1) % WORLD)
        my_flag = flag_ptr + pid
        succ_flag = PEER_PTR(dist_ctx, peer_ptr, nxt_rank, tl.int32, flag_off + pid)
        nxt = PEER_PTR(dist_ctx, peer_ptr, nxt_rank, dt, pe)

    wq = tl.load(qw_ptr + cols, mask=is_q, other=0.0).to(tl.float32)
    wkv = tl.load(kvw_ptr + (cols - Q), mask=is_kv, other=0.0).to(tl.float32)
    w = tl.where(is_q, wq, wkv)

    mb = tl.minimum(rank * chunk, num_tokens)
    mn = tl.minimum((rank + 1) * chunk, num_tokens) - mb
    for lr in range(pid, mn, G):
        x = tl.load(x_ptr + lr.to(tl.int64) * D + cols, mask=in_row, other=0.0).to(tl.float32)
        xx = x * x
        rq = 1 / tl.sqrt(tl.sum(tl.where(is_q, xx, 0.0)) / Q + q_eps)
        rkv = 1 / tl.sqrt(tl.sum(tl.where(is_kv, xx, 0.0)) / KV + kv_eps)
        y = tl.where(is_q, x * rq * w, tl.where(is_kv, x * rkv * w, x)).to(dt)
        tl.store(out_ptr + (mb + lr).to(tl.int64) * D + cols, y, mask=in_row)
        if TWO_SHOT:
            _direct_ag_store(y, lr.to(tl.int64) * D + cols, in_row, rank, peer_ptr, pe, se, WORLD, dist_ctx,
                             PEER_PTR, REMOTE_STORE)
        else:
            REMOTE_STORE(nxt + lr.to(tl.int64) * D + cols, y, mask=in_row)
    if TWO_SHOT:
        _direct_ag_finish(out_ptr, mine, flag_ptr, peer_ptr, flag_off, rank, base + 1, num_tokens, chunk, se, cols,
                          in_row, err_ptr, max_spin, WORLD, D, dist_ctx, PEER_PTR, RECV_LOAD, SIGNAL, WAIT)
        _epoch_end(call_state_ptr, seq, base, 1, DEVICE_EPOCH)
    else:
        _ring_ag_finish(out_ptr, mine, nxt, my_flag, succ_flag, ring, p, base, num_tokens, chunk, se, cols,
                        in_row, err_ptr, max_spin, WORLD, D, RECV_LOAD, REMOTE_STORE, SIGNAL, WAIT)
        _epoch_end(call_state_ptr, seq, base, WORLD - 1, DEVICE_EPOCH)


@triton.jit(do_not_specialize=[
    "num_tokens", "chunk", "slot_words", "parity_words", "flag_off", "host_parity", "host_base", "rank", "nchan",
    "q_eps", "kv_eps", "max_spin"
])
def qkv_norm_fp8_ag_kernel(
    qkv_ptr,  # [rows of this rank, Q + KV + R_PE] bf16/fp16
    kw_ptr,  # [rows of this rank, KW] bf16/fp16 (unused if not HAS_KW)
    qw_ptr,  # [Q]
    kvw_ptr,  # [KV]
    q_fp8_ptr,  # [T, Q] float8_e4m3fn
    q_scale_ptr,  # [T, 1] float32
    kv_ptr,  # [T, KV] dt
    kpe_ptr,  # [T, R_PE] dt
    kw_out_ptr,  # [T, KW] dt (unused if not HAS_KW)
    buf32_ptr,  # local data slots viewed as int32
    flag_ptr,  # local flags: [pid] for ring, [pid, source slot] for twoshot
    peer_ptr,  # int64 [W], every rank's buffer (IPC path)
    order_ptr,  # int32 [C, W], ring of every channel
    pos_ptr,  # int32 [C], my position in every ring
    err_ptr,  # int32 [1], wait timeouts
    dist_ctx: tl.constexpr,  # FlagCX window (TLE path)
    num_tokens,
    chunk,
    slot_words,  # int32 words per peer slot
    flag_off,
    parity_words,  # int32 words of one parity of data slots
    call_state_ptr,  # int32 [4] seq, base, arrivals (graph mode)
    host_parity,  # eager mode: parity and flag base of this call (int32, wraps)
    host_base,
    rank,
    nchan,
    q_eps,
    kv_eps,
    max_spin,
    WORLD: tl.constexpr,
    TWO_SHOT: tl.constexpr,
    Q: tl.constexpr,
    KV: tl.constexpr,
    R_PE: tl.constexpr,
    KW: tl.constexpr,
    HAS_KW: tl.constexpr,
    ROW_W: tl.constexpr,  # 16B-aligned int32 words per wire row
    BLOCK_Q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_R2: tl.constexpr,
    BLOCK_KW2: tl.constexpr,
    BLOCK_W: tl.constexpr,
    FP8_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    PEER_PTR: tl.constexpr,
    RECV_LOAD: tl.constexpr,
    REMOTE_STORE: tl.constexpr,
    SIGNAL: tl.constexpr,
    WAIT: tl.constexpr,
    DEVICE_EPOCH: tl.constexpr,  # graph mode
):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    dt = kv_ptr.dtype.element_ty
    qt = q_fp8_ptr.dtype.element_ty

    QKV_STRIDE: tl.constexpr = Q + KV + R_PE
    Q4: tl.constexpr = Q // 4
    KV2: tl.constexpr = KV // 2
    R2: tl.constexpr = R_PE // 2
    KW2: tl.constexpr = KW // 2
    OFF_Q: tl.constexpr = 0
    OFF_KV: tl.constexpr = Q4
    OFF_KPE: tl.constexpr = Q4 + KV2
    OFF_KW: tl.constexpr = Q4 + KV2 + R2
    OFF_S: tl.constexpr = Q4 + KV2 + R2 + KW2

    seq, parity, base = _epoch_begin(call_state_ptr, host_parity, host_base, DEVICE_EPOCH)
    pe_w = parity.to(tl.int64) * parity_words
    se_w = slot_words.to(tl.int64)
    mine_w = buf32_ptr + pe_w
    if not TWO_SHOT:
        c = pid % nchan
        p = tl.load(pos_ptr + c)
        ring = order_ptr + c * WORLD
        nxt_rank = tl.load(ring + (p + 1) % WORLD)
        my_flag = flag_ptr + pid
        succ_flag = PEER_PTR(dist_ctx, peer_ptr, nxt_rank, tl.int32, flag_off + pid)
        nxt_w = PEER_PTR(dist_ctx, peer_ptr, nxt_rank, tl.int32, pe_w)

    q_fp8_32 = q_fp8_ptr.to(tl.pointer_type(tl.int32))
    q_scale_32 = q_scale_ptr.to(tl.pointer_type(tl.int32))
    kv_32 = kv_ptr.to(tl.pointer_type(tl.int32))
    kpe_32 = kpe_ptr.to(tl.pointer_type(tl.int32))
    kw_out_32 = kw_out_ptr.to(tl.pointer_type(tl.int32))
    qkv_32 = qkv_ptr.to(tl.pointer_type(tl.int32))
    kw_in_32 = kw_ptr.to(tl.pointer_type(tl.int32))

    qc = tl.arange(0, BLOCK_Q)
    qm = qc < Q
    qi = tl.arange(0, BLOCK_Q // 4)
    qm4 = qi < Q4
    wq = tl.load(qw_ptr + qc, mask=qm, other=0.0).to(tl.float32)

    kvc = tl.arange(0, BLOCK_KV)
    kvm = kvc < KV
    kvi = tl.arange(0, BLOCK_KV // 2)
    kvm2 = kvi < KV2
    wkv = tl.load(kvw_ptr + kvc, mask=kvm, other=0.0).to(tl.float32)

    ri = tl.arange(0, BLOCK_R2)
    rm = ri < R2
    kwi = tl.arange(0, BLOCK_KW2)
    kwm = kwi < KW2

    mb = tl.minimum(rank * chunk, num_tokens)
    mn = tl.minimum((rank + 1) * chunk, num_tokens) - mb
    for lr in range(pid, mn, G):
        lr64 = lr.to(tl.int64)
        g_row = (mb + lr).to(tl.int64)
        r_w = lr64 * ROW_W

        # q_c: FP32 RMSNorm -> per-token FP8 quant
        x_q = tl.load(qkv_ptr + lr64 * QKV_STRIDE + qc, mask=qm, other=0.0).to(tl.float32)
        rq = tl.rsqrt(tl.sum(x_q * x_q) / Q + q_eps)
        q_val, q_sc = _quant_row_min_scale(x_q * rq * wq, qm, FP8_MAX, SCALE_MIN)
        q_words = _pack_fp8(q_val.to(qt), BLOCK_Q)
        sc_word = q_sc.to(tl.int32, bitcast=True)
        tl.store(q_fp8_32 + g_row * Q4 + qi, q_words, mask=qm4)
        tl.store(q_scale_ptr + g_row, q_sc)

        # kv_c: FP32 RMSNorm -> BF16/FP16
        x_kv = tl.load(qkv_ptr + lr64 * QKV_STRIDE + Q + kvc, mask=kvm, other=0.0).to(tl.float32)
        rkv = tl.rsqrt(tl.sum(x_kv * x_kv) / KV + kv_eps)
        kv_words = _pack_bf16((x_kv * rkv * wkv).to(dt), BLOCK_KV)
        tl.store(kv_32 + g_row * KV2 + kvi, kv_words, mask=kvm2)

        # k_pe: passthrough BF16/FP16 as int32 words
        if R2 > 0:
            kpe_words = tl.load(qkv_32 + lr64 * (QKV_STRIDE // 2) + (Q + KV) // 2 + ri, mask=rm)
            tl.store(kpe_32 + g_row * R2 + ri, kpe_words, mask=rm)

        # kw (optional indexer wk_weights_proj): passthrough BF16/FP16 as int32 words
        if HAS_KW:
            kw_words = tl.load(kw_in_32 + lr64 * KW2 + kwi, mask=kwm)
            tl.store(kw_out_32 + g_row * KW2 + kwi, kw_words, mask=kwm)

        if TWO_SHOT:
            for d in range(1, WORLD):
                peer = (rank + d) % WORLD
                dst = PEER_PTR(dist_ctx, peer_ptr, peer, tl.int32, pe_w + (d - 1) * se_w) + r_w
                REMOTE_STORE(dst + OFF_Q + qi, q_words, mask=qm4)
                REMOTE_STORE(dst + OFF_KV + kvi, kv_words, mask=kvm2)
                if R2 > 0:
                    REMOTE_STORE(dst + OFF_KPE + ri, kpe_words, mask=rm)
                if HAS_KW:
                    REMOTE_STORE(dst + OFF_KW + kwi, kw_words, mask=kwm)
                REMOTE_STORE(dst + OFF_S, sc_word, mask=True)
        else:
            dst = nxt_w + r_w
            REMOTE_STORE(dst + OFF_Q + qi, q_words, mask=qm4)
            REMOTE_STORE(dst + OFF_KV + kvi, kv_words, mask=kvm2)
            if R2 > 0:
                REMOTE_STORE(dst + OFF_KPE + ri, kpe_words, mask=rm)
            if HAS_KW:
                REMOTE_STORE(dst + OFF_KW + kwi, kw_words, mask=kwm)
            REMOTE_STORE(dst + OFF_S, sc_word, mask=True)

    wc = tl.arange(0, BLOCK_W)
    if TWO_SHOT:
        flags = pid * (WORLD - 1)
        for d in range(1, WORLD):
            peer = (rank + d) % WORLD
            SIGNAL(PEER_PTR(dist_ctx, peer_ptr, peer, tl.int32, flag_off + flags + d - 1), base + 1)
        for d in range(1, WORLD):
            WAIT(flag_ptr + flags + (d - 1), base + 1, err_ptr, max_spin)
            owner = (rank + WORLD - d) % WORLD
            begin = tl.minimum(owner * chunk, num_tokens)
            rows = tl.minimum((owner + 1) * chunk, num_tokens) - begin
            for lr in range(pid, rows, G):
                r_w = lr.to(tl.int64) * ROW_W
                v = RECV_LOAD(mine_w + (d - 1) * se_w + r_w + wc, mask=wc <= OFF_S)
                _scatter_qkv_fp8_row(q_fp8_32, q_scale_32, kv_32, kpe_32, kw_out_32, (begin + lr).to(tl.int64), v, wc,
                                     Q4, KV2, R2, KW2, OFF_KV, OFF_KPE, OFF_KW, OFF_S, HAS_KW)
        _epoch_end(call_state_ptr, seq, base, 1, DEVICE_EPOCH)
    else:
        SIGNAL(succ_flag, base + 1)
        for t in range(1, WORLD):
            WAIT(my_flag, base + t, err_ptr, max_spin)
            k = tl.load(ring + (p + WORLD - t) % WORLD)
            b = tl.minimum(k * chunk, num_tokens)
            n = tl.minimum((k + 1) * chunk, num_tokens) - b
            for lr in range(pid, n, G):
                r_w = lr.to(tl.int64) * ROW_W
                v = RECV_LOAD(mine_w + (t - 1) * se_w + r_w + wc, mask=wc <= OFF_S)
                _scatter_qkv_fp8_row(q_fp8_32, q_scale_32, kv_32, kpe_32, kw_out_32, (b + lr).to(tl.int64), v, wc,
                                     Q4, KV2, R2, KW2, OFF_KV, OFF_KPE, OFF_KW, OFF_S, HAS_KW)
                if t < WORLD - 1:
                    REMOTE_STORE(nxt_w + t * se_w + r_w + wc, v, mask=wc <= OFF_S)
            if t < WORLD - 1:
                SIGNAL(succ_flag, base + t + 1)
        _epoch_end(call_state_ptr, seq, base, WORLD - 1, DEVICE_EPOCH)


def ppu810e_rings(phys_ids: Sequence[int]) -> List[List[int]]:
    """pccl's 810E rings restricted to the PPUs of the group (rank i = phys_ids[i]).
    Keeps the rings whose every hop is still an ICN link; returns rank-space rings."""
    try:
        import yaml
    except ModuleNotFoundError as exc:
        raise ImportError("Loading the PPU 810E ring configuration requires PyYAML") from exc

    path = Path(__file__).resolve().parent / "config" / "topology" / "ppu810e.yml"
    with path.open(encoding="utf-8") as f:
        topology = yaml.safe_load(f)
    neighbors = topology["icn_neighbors"]
    where = {d: i for i, d in enumerate(phys_ids)}
    rings, fallback = [], []
    for full in topology["rings"]:
        r = [d for d in full if d in where]
        ok = all(r[(i + 1) % len(r)] in neighbors[r[i]] for i in range(len(r)))
        (rings if ok else fallback).append([where[d] for d in r])
    return rings or fallback


def row_range(num_tokens: int, world_size: int, rank: int) -> Tuple[int, int]:
    """[begin, end) rows of `rank`, chunk = ceil(T / W); trailing ranks may own 0 rows."""
    chunk = (num_tokens + world_size - 1) // world_size
    return min(num_tokens, rank * chunk), min(num_tokens, (rank + 1) * chunk)


def _wrap_i32(v: int) -> int:
    return (v + 2**31) % 2**32 - 2**31


class _CudaIpcHandle(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_byte * 64)]


class _Platform:
    """Host runtime policy and device callbacks. The CUDA defaults keep the original NVIDIA path."""

    name = "cuda"
    default_mode = "twoshot"
    soname = "libcudart.so"
    prefix = "cuda"
    device_type = "cuda"
    ipc_supported = True
    tle_supported = True
    fp8_supported = False
    recv_load = staticmethod(_recv_load)
    remote_store = staticmethod(_remote_store)
    signal = staticmethod(_signal)
    wait = staticmethod(_wait)

    @property
    def api(self):
        return getattr(torch, self.device_type)

    def load_runtime(self):
        # Bind the runtime torch already loaded, not a different SDK version on LD_LIBRARY_PATH.
        path = self.soname
        with open("/proc/self/maps") as maps:
            for line in maps:
                if "/" in line:
                    candidate = line[line.index("/"):].strip()
                    name = os.path.basename(candidate)
                    if (name == path or name.startswith(path + ".")) and "/stubs/" not in candidate:
                        path = candidate
                        break
        self.lib = ctypes.CDLL(path)
        self.fn("GetErrorString").restype = ctypes.c_char_p

    def fn(self, suffix):
        return getattr(self.lib, self.prefix + suffix)

    def check(self, status):
        if status:
            detail = self.fn("GetErrorString")(status)
            raise RuntimeError(f"{self.name} runtime error {status}: {detail!r}")

    def allocate(self, ptr, size):
        return self.fn("Malloc")(ptr, size)

    def malloc(self, nbytes):
        ptr, size = ctypes.c_void_p(), ctypes.c_size_t(nbytes)
        self.check(self.allocate(ctypes.byref(ptr), size))
        try:
            self.check(self.fn("Memset")(ptr, 0, size))
        except Exception:
            self.free(ptr.value)
            raise
        return ptr.value

    def free(self, ptr):
        self.check(self.fn("Free")(ctypes.c_void_p(ptr)))

    def ipc_get(self, ptr):
        handle = _CudaIpcHandle()
        self.check(self.fn("IpcGetMemHandle")(ctypes.byref(handle), ctypes.c_void_p(ptr)))
        return bytes(handle.internal)

    def ipc_open(self, raw):
        handle = _CudaIpcHandle.from_buffer_copy(raw)
        ptr = ctypes.c_void_p()
        self.check(self.fn("IpcOpenMemHandle")(ctypes.byref(ptr), handle, ctypes.c_uint(1)))
        return ptr.value

    def ipc_close(self, ptr):
        self.check(self.fn("IpcCloseMemHandle")(ctypes.c_void_p(ptr)))

    def default_rings(self, world):
        return [list(range(world))], "identity"

    def num_warps(self, block):
        return min(16, max(4, block // 256))
    
    def kernel(self, fn):
        return fn

    def kernel_args(self):
        return dict(RECV_LOAD=self.recv_load, REMOTE_STORE=self.remote_store, SIGNAL=self.signal, WAIT=self.wait)

class _EnvScopedKernel:
    """kernel[grid](...) with one env var set while it launches (and compiles), restored after.
    The env var, unlike triton.knobs, enters the disk cache key, so a binary built without
    the setting is never reused."""

    def __init__(self, fn, key, value):
        self.fn, self.key, self.value = fn, key, value

    def __getitem__(self, grid):
        launch = self.fn[grid]

        def run(*args, **kwargs):
            old = os.environ.get(self.key)
            os.environ[self.key] = self.value
            try:
                return launch(*args, **kwargs)
            finally:
                if old is None:
                    del os.environ[self.key]
                else:
                    os.environ[self.key] = old

        return run

class PpuPlatform(_Platform):
    name = "ppu"
    default_mode = "ring"
    tle_supported = False

    def default_rings(self, world):
        if "810E" in self.api.get_device_name():
            return ppu810e_rings(_phys_ids(world)), "ppu810e"
        return super().default_rings(world)

    # Opt-in warp I/O for the mHC tutorial, adapted from FlagGems fused_rs_norm_ag.py.
    # Full warps share a 512B-aligned base. Each lane supplies 16B as lo/hi.
    _BULK_SRC = textwrap.dedent(r"""
    #include <cuda_runtime.h>
    #if defined(__HGGC_ARCH__) && __HGGC_ARCH__ < 150
    #define RMT_ST(p, v) __ppu_remote_store_bulk_ncp_b32x4((void*)(p), v)
    #else
    #define RMT_ST(p, v) __ppu_remote_store_bulk_ncp_b32x4((void*)(p), v, 0)
    #endif
    typedef unsigned long long u64;
    #define U4(lo, hi) make_uint4((unsigned)(lo), (unsigned)((u64)(lo) >> 32), (unsigned)(hi), (unsigned)((u64)(hi) >> 32))
    #define LO(v) (long long)(((u64)(v).y << 32) | (v).x)
    #define HI(v) (long long)(((u64)(v).w << 32) | (v).z)
    #define API extern "C" __device__ __attribute__((used))
    API int ppu_rbulk_st(long long p, long long lo, long long hi) { RMT_ST(p, U4(lo, hi)); return 0; }
    API int ppu_bulk_st(long long p, long long lo, long long hi) { __ppu_global_stcg_bulk_b32x4((void*)p, U4(lo, hi)); return 0; }
    API long long ppu_bulk_ld_lo(long long p) { return LO(__ppu_global_ldcg_bulk_b32x4((const void*)p)); }
    API long long ppu_bulk_ld_hi(long long p) { return HI(__ppu_global_ldcg_bulk_b32x4((const void*)p)); }
    // written by peers: bypass L1
    API long long ppu_bulk_ldv_lo(long long p) { return LO(__ppu_global_ldcv_bulk_b32x4((const void*)p)); }
    API long long ppu_bulk_ldv_hi(long long p) { return HI(__ppu_global_ldcv_bulk_b32x4((const void*)p)); }
    """)

    _BULK_IR_FIX = textwrap.dedent(r'''
    import re, sys
    p = sys.argv[1]
    s = open(p).read()
    NAME = re.compile(r"@llvm\.ppu\.[\w.]*bulk[\w.]*?(b32x4|v4i32|b32x2|v2i32)[\w.]*\(")
    P8 = "i8 addrspace(1)*"
    out, n = [], 0
    for line in s.split("\n"):
        m = NAME.search(line)
        if P8 in line and m:
            P = "<%s x i32> addrspace(1)*" % ("4" if m.group(1) in ("b32x4", "v4i32") else "2")
            if line.lstrip().startswith("declare"):
                line = line.replace(P8, P)
            else:
                ind = line[: len(line) - len(line.lstrip())]
                for v in re.findall(re.escape(P8) + r" (%[\w.]+)", line):
                    c = "%%bulkc%d" % n
                    n += 1
                    out.append("%s%s = bitcast %s %s to %s" % (ind, c, P8, v, P))
                    line = line.replace("%s %s" % (P8, v), "%s %s" % (P, c), 1)
        out.append(line)
    open(p, "w").write("\n".join(out))
    ''')

    @staticmethod
    def _bulk_cache_dir() -> str:
        return os.environ.get("FLAGTREE_PPU_BULK_CACHE") or os.path.join(
            os.path.expanduser("~"), ".cache", "flagtree", "ppu_bulk"
        )

    @classmethod
    def build_bulk_lib(cls) -> str:
        """Bitcode of the bulk wrappers (nvcc, cached by source hash). Returns its path."""
        d = os.path.abspath(os.path.expanduser(cls._bulk_cache_dir()))
        version = subprocess.check_output(["nvcc", "--version"], text=True)
        key = hashlib.sha256((cls._BULK_SRC + "alwaysinline-v4" + version).encode()).hexdigest()[:16]
        out = os.path.join(d, f"ppu_bulk_{key}.bc")
        if os.path.exists(out):
            return out
        os.makedirs(d, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=d) as tmp:
            src = os.path.join(tmp, "ppu_bulk.cu")
            with open(src, "w") as f:
                f.write(cls._BULK_SRC)
            cmd = ["nvcc", "-arch=sm_80", "-rdc=true", "-c", src, "-o", os.path.join(tmp, "ppu_bulk.o")]
            subprocess.run(cmd + ["-keep", "-keep-dir", tmp], check=True, capture_output=True, cwd=tmp)
            bcs = [f for f in os.listdir(tmp) if f.endswith("-ppu001-opt.bc")]
            if not bcs:
                raise RuntimeError(f"nvcc left no ppu001 bitcode in {tmp}: {os.listdir(tmp)}")
            # the wrappers carry target-cpu/target-features, the Triton kernel does not, and
            # LLVM refuses to inline across that: every access stayed a function call
            sdk = "/usr/local/PPU_SDK/bin"
            ll = os.path.join(tmp, "ppu_bulk.ll")
            subprocess.run([f"{sdk}/llvm-dis", os.path.join(tmp, bcs[0]), "-o", ll], check=True)
            text = open(ll).read()
            text = re.sub(r' "target-(cpu|features)"="[^"]*"', "", text)
            # the O3 inliner still keeps them as calls: force it
            for g in set(re.findall(r"^define \S+ @ppu_\w+\([^)]*\) #(\d+)", text, re.M)):
                text = text.replace(f"attributes #{g} = {{ ", f"attributes #{g} = {{ alwaysinline ", 1)
            open(ll, "w").write(text)
            subprocess.run([f"{sdk}/llvm-as", ll, "-o", out + f".{os.getpid()}"], check=True)
            os.replace(out + f".{os.getpid()}", out)
        return out

    @classmethod
    def install_bulk_ir_fix(cls):
        """Wrap the PPU backend's irformatter so its output gets the bulk pointer types back.
        Only lines calling or declaring b32x4 bulk intrinsics change."""
        import triton.backends.ppu.compiler as ppu_compiler

        # Tutorials can load this class under different module names in one process.
        if getattr(ppu_compiler.get_irformatter, "_ppu_bulk_fix", False):
            return

        real = shlex.quote(str(ppu_compiler.get_irformatter()))
        d = os.path.abspath(os.path.expanduser(cls._bulk_cache_dir()))
        os.makedirs(d, exist_ok=True)
        fix = os.path.join(d, "bulk_ir_fix.py")
        wrap = os.path.join(d, f"irformatter_bulk_{os.getpid()}.sh")
        with open(fix + f".{os.getpid()}", "w") as f:
            f.write(cls._BULK_IR_FIX)
        os.replace(fix + f".{os.getpid()}", fix)
        with open(wrap, "w") as f:
            f.write(
                "#!/bin/bash\n"
                f'{real} "$@" || exit $?\n'
                'out=""; prev=""\n'
                'for a in "$@"; do [ "$prev" = "-o" ] && out="$a"; prev="$a"; done\n'
                f'exec {shlex.quote(sys.executable)} {shlex.quote(fix)} "$out"\n'
            )
        os.chmod(wrap, 0o755)

        def get_irformatter():
            return shlex.quote(wrap)

        get_irformatter._ppu_bulk_fix = True
        ppu_compiler.get_irformatter = get_irformatter

    def bulk_library(self, device, mode="auto"):
        if mode == "0":
            return None
        if "810E" not in self.api.get_device_name(device):
            if mode == "1":
                raise RuntimeError("PPU bulk requires an 810E target")
            return None
        path = self.build_bulk_lib()
        self.install_bulk_ir_fix()
        return path

    @staticmethod
    def _ext(name, args, ret, _semantic):
        # is_pure=False: stores have no used result, peer-slot loads must stay after the wait
        sig = (core.int64,) * len(args)
        return core.extern_elementwise("", "", args, {sig: (name, ret)}, is_pure=False, _semantic=_semantic)

    @staticmethod
    @core.extern
    def _rbulk_st(p, lo, hi, _semantic=None):
        return PpuPlatform._ext("ppu_rbulk_st", [p, lo, hi], core.int32, _semantic)

    @staticmethod
    @core.extern
    def _bulk_st(p, lo, hi, _semantic=None):
        return PpuPlatform._ext("ppu_bulk_st", [p, lo, hi], core.int32, _semantic)

    @staticmethod
    @core.extern
    def _ld_lo(p, _semantic=None):
        return PpuPlatform._ext("ppu_bulk_ld_lo", [p], core.int64, _semantic)

    @staticmethod
    @core.extern
    def _ld_hi(p, _semantic=None):
        return PpuPlatform._ext("ppu_bulk_ld_hi", [p], core.int64, _semantic)

    @staticmethod
    @core.extern
    def _ldv_lo(p, _semantic=None):
        return PpuPlatform._ext("ppu_bulk_ldv_lo", [p], core.int64, _semantic)

    @staticmethod
    @core.extern
    def _ldv_hi(p, _semantic=None):
        return PpuPlatform._ext("ppu_bulk_ldv_hi", [p], core.int64, _semantic)


class HcuPlatform(_Platform):
    name, soname, prefix = "hcu", "libamdhip64.so", "hip"
    default_mode = "ring"
    tle_supported = False
    fp8_supported = True

    def num_warps(self, block):
        # BW1101 uses 64 lanes per wave: four waves give 256 threads per program.
        return 4

    def allocate(self, ptr, size):
        # hipDeviceMallocUncached: coarse-grained hipMalloc breaks peer flag visibility.
        return self.fn("ExtMallocWithFlags")(ptr, size, ctypes.c_uint(3))
    
    def kernel(self, fn):
        # Buffer ops break these kernels on the AMD backend
        return _EnvScopedKernel(fn, "AMDGCN_USE_BUFFER_OPS", "0")


class MetaxPlatform(_Platform):
    name = "metax"
    default_mode = "ring"
    tle_supported = ipc_supported = False  # Native host IPC ABI has not been validated.


class KunlunPlatform(_Platform):
    name = "xpu"
    default_mode = "ring"
    # XPU3's default CreateGM2LM pass rejects our release/sys atomic_xchg.
    tle_supported = ipc_supported = False


class MthreadsPlatform(_Platform):
    name, device_type = "mthreads", "musa"
    default_mode = "ring"
    tle_supported = ipc_supported = False  # Native host IPC ABI has not been validated.


_PLATFORMS = {cls.name: cls for cls in (_Platform, PpuPlatform, HcuPlatform, MetaxPlatform, KunlunPlatform,
                                        MthreadsPlatform)}


def _platform(name="auto"):
    if name == "auto":
        try:
            from triton._flagtree_backend import FLAGTREE_BACKEND
        except ImportError:
            FLAGTREE_BACKEND = None
        name = FLAGTREE_BACKEND or ""
        if not name:
            target = triton.runtime.driver.active.get_current_target().backend
            if target == "cuda" and "PPU" in torch.cuda.get_device_name().upper():
                name = "ppu"
            else:
                name = target
        name = {"hip": "hcu", "amd": "hcu", "maca": "metax", "musa": "mthreads", "nvidia": "cuda"}.get(name, name)
    if name not in _PLATFORMS:
        raise ValueError(f"unknown platform {name!r}; choose RS_NORM_AG_PLATFORM from {tuple(_PLATFORMS)}")
    return _PLATFORMS[name]()


class _RawCuda:
    """Zero-copy torch view of raw device memory."""

    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {"data": (ptr, False), "shape": (nbytes, ), "typestr": "|u1", "version": 3}


class _IpcPeer:
    ptr = staticmethod(_ipc_ptr)
    ctx = None

    def __init__(self, platform):
        if not platform.ipc_supported:
            raise NotImplementedError(f"{platform.name}: host IPC is unavailable; use the compiler for offline checks")
        self.platform = platform
        platform.load_runtime()
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")

    def buffers(self, nbytes, device, world, rank):
        rt = self.platform
        self.local = rt.malloc(nbytes)
        self.opened = []
        try:
            buf = torch.as_tensor(_RawCuda(self.local, nbytes), device=device)
            if self.local != buf.data_ptr():
                raise RuntimeError("IPC buffer must alias its allocation")
            handles = [None] * world
            dist.all_gather_object(handles, rt.ipc_get(self.local))
            ptrs = [self.local] * world
            for r, h in enumerate(handles):
                if r != rank:
                    ptrs[r] = rt.ipc_open(h)
                    self.opened.append(ptrs[r])
            return buf, torch.tensor(ptrs, dtype=torch.int64, device=device)
        except Exception:
            self._release()
            raise

    def _release(self):
        for ptr in self.opened:
            self.platform.ipc_close(ptr)
        self.platform.free(self.local)

    def close(self):
        dist.barrier()
        self._release()
        dist.destroy_process_group()


class _TlePeer:
    ptr = staticmethod(_tle_ptr)

    def __init__(self):
        self.pool = tle.get_mem_pool()  # also initializes the process group
        if self.pool is None:
            raise RuntimeError("FlagCX memory pool unavailable")

    def buffers(self, nbytes, device, world, rank):
        with torch.cuda.use_mem_pool(self.pool):
            buf = torch.zeros(nbytes, dtype=torch.uint8, device=device)
        self.ctx = tle.create_dist_tensor(buf)
        return buf, torch.zeros(world, dtype=torch.int64, device=device)  # unused address table

    def close(self):
        tle.cleanup_communicator()


class RingComm:
    """Shared buffer and ring channels of every op below.

    One buffer per process: 2 parities of `parity_bytes` data slots, then one flag per pid
    (ring) or per pid and remote source (twoshot). Ops share the parity and the flag
    counter: any mix of calls is safe as long as every rank makes the same calls in the same
    order.

    peer: "tle" registers the buffer as a FlagCX window and reaches peers with tle.remote
    (TLE keeps one window per process, which is why every op lives in this buffer); "ipc"
    uses the platform allocator and IPC handles; "auto" takes tle when supported.
    rings: rank orders, one per distinct ring (default from platform); nchannels: channels per
    call, the rings repeat to fill them. cuda_graph: see the module docstring. Creation runs
    collectives: call it on every rank.
    """

    def __init__(
        self,
        parity_bytes: int,
        peer: str = "auto",
        rings: Optional[Sequence[Sequence[int]]] = None,
        nchannels: int = 16,
        max_spin: int = 1 << 22,
        platform="auto",
        cuda_graph: bool = False,
        mode: Optional[str] = None,
    ):
        self.platform = platform if isinstance(platform, _Platform) else _platform(platform)
        self.mode = os.environ.get("RS_NORM_AG_MODE", self.platform.default_mode) if mode is None else mode
        if self.mode not in ("ring", "twoshot"):
            raise ValueError(f"mode must be ring or twoshot, got {self.mode!r}")
        can_tle = self.platform.tle_supported and tle is not None and tle.communication.enabled
        if peer == "auto":
            peer = "tle" if can_tle else "ipc"
        if peer not in ("tle", "ipc"):
            raise ValueError(f"peer must be auto, tle or ipc, got {peer!r}")
        self.use_tle = peer == "tle"
        if self.use_tle and not can_tle:
            raise RuntimeError(f"{self.platform.name}: TLE device windows unavailable")
        self.peer = _TlePeer() if self.use_tle else _IpcPeer(self.platform)
        W, rank = dist.get_world_size(), dist.get_rank()
        if W < 2:
            raise ValueError("needs at least 2 ranks")
        self.world_size, self.rank = W, rank
        self.max_spin = max_spin
        self.device = torch.device(self.platform.device_type, self.platform.api.current_device())
        self.cuda_graph = bool(cuda_graph)
        self._seq = 0
        self._signals = 0
        self.closed = False

        if rings is None:
            rings, self.ring_kind = self.platform.default_rings(W)
        else:
            self.ring_kind = "custom"
        rings = [list(r) for r in rings]
        if not rings:
            raise ValueError("at least one ring is required")
        for r in rings:
            if sorted(r) != list(range(W)):
                raise ValueError(f"ring {r} is not a permutation of the {W} ranks")
        self.max_programs = self.platform.api.get_device_properties(self.device).multi_processor_count
        # a program waits on the same pid of its predecessor: every program of the grid
        # must be resident at once, so at most one per SM
        self.nchannels = max(1, min(nchannels, self.max_programs))
        order = [rings[c % len(rings)] for c in range(self.nchannels)]
        self.rings = rings
        self.order = torch.tensor(order, dtype=torch.int32, device=self.device)
        self.pos = torch.tensor([r.index(rank) for r in order], dtype=torch.int32, device=self.device)

        self.parity_bytes = triton.cdiv(parity_bytes, 512) * 512
        data_bytes = 2 * self.parity_bytes
        flags_per_pid = W - 1 if self.mode == "twoshot" else 1
        nbytes = data_bytes + self.max_programs * flags_per_pid * 4
        self.buf, self.peers = self.peer.buffers(nbytes, self.device, W, rank)
        self.flags = self.buf[data_bytes:].view(torch.int32)
        self.flag_off = data_bytes // 4
        self.err = torch.zeros(1, dtype=torch.int32, device=self.device)
        # graph mode: seq, flag base, programs arrived; local, every rank advances its own copy
        self.call_state = torch.zeros(4, dtype=torch.int32, device=self.device)
        # every flag buffer is zeroed before any peer can signal into it
        self.platform.api.synchronize()
        dist.barrier()

    def data(self, dtype: torch.dtype) -> torch.Tensor:
        return self.buf[:2 * self.parity_bytes].view(dtype)

    def call_args(self, signals: int) -> dict:
        """Kernel args locating the next call, which signals `signals` times."""
        if self.cuda_graph:
            return dict(call_state_ptr=self.call_state, host_parity=0, host_base=0, DEVICE_EPOCH=True)
        capturing = getattr(self.platform.api, "is_current_stream_capturing", None)
        if capturing is not None and capturing():
            raise RuntimeError("capturing a RingComm(cuda_graph=False) call: its replays would reuse the "
                               "parity and flag base of the capture; create it with cuda_graph=True")
        parity, base = self._seq & 1, _wrap_i32(self._signals)
        self._seq += 1
        self._signals += signals
        return dict(call_state_ptr=self.call_state, host_parity=parity, host_base=base, DEVICE_EPOCH=False)

    def row_range(self, num_tokens: int) -> Tuple[int, int]:
        return row_range(num_tokens, self.world_size, self.rank)

    def launch_shape(self, num_tokens: int) -> Tuple[int, int]:
        """(channels, programs) of a call with `num_tokens`; the same on every rank."""
        chunk = (num_tokens + self.world_size - 1) // self.world_size
        nchan = max(1, min(self.nchannels, chunk))
        per_chan = max(1, min(self.max_programs // nchan, triton.cdiv(chunk, nchan)))
        return nchan, nchan * per_chan

    def errors(self) -> int:
        """Wait timeouts so far (syncs the device)."""
        return int(self.err.item())

    def close(self):
        """Release the buffer and destroy the process group."""
        if self.closed:
            return
        self.closed = True
        self.platform.api.synchronize()
        self.peer.close()
        self.buf = self.flags = None

    def launch_args(self):
        return dict(TWO_SHOT=self.mode == "twoshot", dist_ctx=self.peer.ctx, PEER_PTR=self.peer.ptr,
                    **self.platform.kernel_args())


class fused_rs_add_rms_norm_ag:
    """Fused RS and norm with optional AG using the communicator's collective mode.

    gather=True (default): RS + add + RMSNorm + AG, replaces all_reduce + add norm.
    gather=False: RS + add + RMSNorm only, every rank keeps its normed rows.
    quant=True, gather=True: the AG carries per-token float8_e4m3fn codes of the normed rows and
    their fp32 scale, max(amax, 1e-10) / 448, instead of the rows: half the bytes. Returns
    (out, q, scale); out holds only the normed rows of this rank, q is [T, H], scale [T, 1].
    quant=True, gather=False: also quantizes the normed rows of this rank like vLLM's per-token fp8
    quant, scale max(amax / 448, 1 / (448 * 512)), to feed an fp8 GEMM. q is [e - b, H], scale [e - b, 1].
    """

    @staticmethod
    def parity_bytes(world_size: int, max_tokens: int, hidden_size: int, dtype: torch.dtype) -> int:
        # 2W - 2 slots of ceil(max_tokens / W) rows
        elt = torch.empty((), dtype=dtype).element_size()
        return (2 * world_size - 2) * triton.cdiv(max_tokens, world_size) * hidden_size * elt

    def __init__(self, comm: RingComm, max_tokens: int, hidden_size: int, dtype: torch.dtype = torch.bfloat16):
        W = comm.world_size
        if self.parity_bytes(W, max_tokens, hidden_size, dtype) > comm.parity_bytes:
            raise ValueError("comm buffer too small for this op")
        self.comm, self.hidden_size, self.dtype, self.max_tokens = comm, hidden_size, dtype, max_tokens
        self.slot_elems = triton.cdiv(max_tokens, W) * hidden_size
        self.parity_elems = comm.parity_bytes // torch.empty((), dtype=dtype).element_size()
        self.data = comm.data(dtype)

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out: Optional[torch.Tensor] = None,
        gather: bool = True,
        quant: bool = False,
        q: Optional[torch.Tensor] = None,
        scale: Optional[torch.Tensor] = None,
    ):
        """x: [T, H] partial sums, residual: this rank's rows (updated in place).
        gather=True: returns the normed full [T, H], written into x unless `out` is given.
        gather=False: returns the normed rows of this rank [e - b, H], written into
        x[b:e] unless `out` is given.
        quant=True: returns (out [e - b, H], q float8_e4m3fn, scale float32), q / scale hold T rows with
        gather else e - b."""
        comm = self.comm
        T, H = x.shape
        W = comm.world_size
        b, e = comm.row_range(T)
        if H != self.hidden_size or x.dtype != self.dtype:
            raise ValueError(f"expected [*, {self.hidden_size}] {self.dtype}, got {tuple(x.shape)} {x.dtype}")
        if T > self.max_tokens:
            raise ValueError(f"{T} tokens > max_tokens {self.max_tokens}")
        if tuple(residual.shape) != (e - b, H):
            raise ValueError(f"residual must hold rows [{b}, {e}), got {tuple(residual.shape)}")
        if not (x.is_contiguous() and residual.is_contiguous() and weight.is_contiguous()):
            raise ValueError("tensors must be contiguous")
        if quant and not comm.platform.fp8_supported:
            raise NotImplementedError(f"{comm.platform.name}: fp8 quant AG is only enabled on fp8_supported platforms")
        if quant and gather and not (x.element_size() == 2 and H % 4 == 0):
            # a row is H / 4 int32 words + a scale, and has to fit the H 16-bit elements of a slot row
            raise ValueError("quant AG needs a 16-bit x and H % 4 == 0")
        full = gather and not quant
        if out is None:
            out = x if full else x[b:e]
        elif tuple(out.shape) != ((T, H) if full else (e - b, H)) or not out.is_contiguous():
            raise ValueError(f"bad out shape {tuple(out.shape)}")
        if quant:
            rows = T if gather else e - b
            q = torch.empty((rows, H), dtype=torch.float8_e4m3fn, device=x.device) if q is None else q
            scale = torch.empty((rows, 1), dtype=torch.float32, device=x.device) if scale is None else scale
            if q.dtype != torch.float8_e4m3fn:
                raise ValueError(f"q must be float8_e4m3fn, got {q.dtype}")
        if T == 0:
            return (out, q, scale) if quant else out

        nchan, grid = comm.launch_shape(T)
        steps = 1 if comm.mode == "twoshot" else W - 1
        epoch = comm.call_args(2 * steps if gather else steps)
        BLOCK_H = triton.next_power_of_2(H)
        fp8_max = torch.finfo(torch.float8_e4m3fn).max if quant else 1.0
        comm.platform.kernel(rs_norm_ag_kernel)[(grid, )](
            x,
            residual if residual.numel() else x,
            weight,
            out if out.numel() else x,
            q if quant and q.numel() else x,
            scale if quant and scale.numel() else x,
            self.data,
            comm.flags,
            comm.peers,
            comm.order,
            comm.pos,
            comm.err,
            num_tokens=T,
            chunk=triton.cdiv(T, W),
            slot_elems=self.slot_elems,
            parity_elems=self.parity_elems,
            flag_off=comm.flag_off,
            rank=comm.rank,
            nchan=nchan,
            eps=eps,
            max_spin=comm.max_spin,
            WORLD=W,
            H=H,
            BLOCK_H=BLOCK_H,
            DO_AG=gather,
            QUANT=quant,
            FP8_MAX=fp8_max,
            SCALE_MIN=1.0 / (fp8_max * 512.0),
            BLOCK_W=triton.next_power_of_2(H // 4 + 1),
            num_warps=comm.platform.num_warps(BLOCK_H),
            **epoch,
            **comm.launch_args(),
        )
        return (out, q, scale) if quant else out


class fused_qkv_norm_ag:
    """Launcher of ``qkv_norm_ag_kernel`` on a ``RingComm``.

    The qkv_a output of MLA attention when its input is scattered: every rank holds the rows
    row_range(T, W, rank) of [T, D] = [q | kv | rest], q has q_dim columns, kv kv_dim.
    RMSNorm q and kv of those rows (rest, e.g. k_pe, is copied as is) and all-gather them.
    """

    @staticmethod
    def parity_bytes(world_size: int, max_tokens: int, row_dim: int, dtype: torch.dtype) -> int:
        # W - 1 slots of ceil(max_tokens / W) rows
        elt = torch.empty((), dtype=dtype).element_size()
        return (world_size - 1) * triton.cdiv(max_tokens, world_size) * row_dim * elt

    def __init__(self, comm: RingComm, max_tokens: int, q_dim: int, kv_dim: int, row_dim: int,
                 dtype: torch.dtype = torch.bfloat16):
        W = comm.world_size
        if q_dim <= 0 or kv_dim <= 0 or q_dim + kv_dim > row_dim:
            raise ValueError(f"bad split q {q_dim} + kv {kv_dim} of {row_dim}")
        if self.parity_bytes(W, max_tokens, row_dim, dtype) > comm.parity_bytes:
            raise ValueError("comm buffer too small for this op")
        self.comm, self.dtype, self.max_tokens = comm, dtype, max_tokens
        self.q_dim, self.kv_dim, self.row_dim = q_dim, kv_dim, row_dim
        self.slot_elems = triton.cdiv(max_tokens, W) * row_dim
        self.parity_elems = comm.parity_bytes // torch.empty((), dtype=dtype).element_size()
        self.data = comm.data(dtype)

    def __call__(
        self,
        x: torch.Tensor,
        num_tokens: int,
        q_weight: torch.Tensor,
        q_eps: float,
        kv_weight: torch.Tensor,
        kv_eps: float,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """x: [e - b, D] rows of this rank, num_tokens: T of the whole batch (same on every
        rank). Returns [T, D] with q and kv normed, in `out` if given."""
        comm = self.comm
        T, D, W = num_tokens, self.row_dim, comm.world_size
        b, e = comm.row_range(T)
        if tuple(x.shape) != (e - b, D) or x.dtype != self.dtype:
            raise ValueError(f"x must be rows [{b}, {e}) of [*, {D}] {self.dtype}, got {tuple(x.shape)} {x.dtype}")
        if T > self.max_tokens:
            raise ValueError(f"{T} tokens > max_tokens {self.max_tokens}")
        if q_weight.numel() != self.q_dim or kv_weight.numel() != self.kv_dim:
            raise ValueError("weights do not match q_dim / kv_dim")
        if out is None:
            out = torch.empty((T, D), dtype=self.dtype, device=x.device)
        elif tuple(out.shape) != (T, D) or not out.is_contiguous():
            raise ValueError(f"out must be a contiguous [{T}, {D}]")
        if not (x.is_contiguous() and q_weight.is_contiguous() and kv_weight.is_contiguous()):
            raise ValueError("tensors must be contiguous")
        if T == 0:
            return out

        epoch = comm.call_args(1 if comm.mode == "twoshot" else W - 1)
        nchan, grid = comm.launch_shape(T)
        BLOCK = triton.next_power_of_2(D)
        comm.platform.kernel(qkv_norm_ag_kernel)[(grid, )](
            x if x.numel() else out,
            q_weight,
            kv_weight,
            out,
            self.data,
            comm.flags,
            comm.peers,
            comm.order,
            comm.pos,
            comm.err,
            num_tokens=T,
            chunk=triton.cdiv(T, W),
            slot_elems=self.slot_elems,
            parity_elems=self.parity_elems,
            flag_off=comm.flag_off,
            rank=comm.rank,
            nchan=nchan,
            q_eps=q_eps,
            kv_eps=kv_eps,
            max_spin=comm.max_spin,
            WORLD=W,
            D=D,
            Q=self.q_dim,
            KV=self.kv_dim,
            BLOCK=BLOCK,
            num_warps=comm.platform.num_warps(BLOCK),
            **epoch,
            **comm.launch_args(),
        )
        return out


class fused_qkv_norm_fp8_ag:
    """HCU FP8 launcher of ``qkv_norm_fp8_ag_kernel`` on a ``RingComm``.

    Each rank holds its local rows [b, e) of qkv_a ([e - b, Q + KV + R_pe], 16-bit) and optional
    indexer kw ([e - b, KW], 16-bit). RMSNorm + per-token FP8 quantizes q_c, RMSNorms kv_c (bf16),
    passes k_pe and kw through (bf16), all-gathers them in one 16B-aligned int32 wire row, and
    scatters directly into contiguous per-field outputs (q_fp8, q_scale, kv_out, kpe_out, kw_out).
    """

    @staticmethod
    def row_words(q_dim: int, kv_dim: int, kpe_dim: int, kw_dim: int = 0) -> int:
        raw = q_dim // 4 + kv_dim // 2 + kpe_dim // 2 + kw_dim // 2 + 1
        return triton.cdiv(raw, 4) * 4

    @staticmethod
    def parity_bytes(world_size: int, max_tokens: int, q_dim: int, kv_dim: int, kpe_dim: int,
                     kw_dim: int = 0) -> int:
        rw = fused_qkv_norm_fp8_ag.row_words(q_dim, kv_dim, kpe_dim, kw_dim)
        return (world_size - 1) * triton.cdiv(max_tokens, world_size) * rw * 4

    def __init__(self, comm: RingComm, max_tokens: int, q_dim: int, kv_dim: int, kpe_dim: int,
                 kw_dim: int = 0, dtype: torch.dtype = torch.bfloat16):
        if not comm.platform.fp8_supported:
            raise NotImplementedError(f"{comm.platform.name}: fused_qkv_norm_fp8_ag is only enabled on fp8_supported platforms")
        W = comm.world_size
        if torch.empty((), dtype=dtype).element_size() != 2:
            raise ValueError(f"fused_qkv_norm_fp8_ag needs a 16-bit dtype, got {dtype}")
        if q_dim <= 0 or kv_dim <= 0 or kpe_dim < 0 or kw_dim < 0:
            raise ValueError(f"bad dims q={q_dim} kv={kv_dim} kpe={kpe_dim} kw={kw_dim}")
        if q_dim % 4 or kv_dim % 2 or kpe_dim % 2 or kw_dim % 2:
            raise ValueError(f"alignment: q%4==0 and kv,kpe,kw%2==0 required, got {q_dim},{kv_dim},{kpe_dim},{kw_dim}")
        if self.parity_bytes(W, max_tokens, q_dim, kv_dim, kpe_dim, kw_dim) > comm.parity_bytes:
            raise ValueError("comm buffer too small for this op")
        self.comm, self.dtype, self.max_tokens = comm, dtype, max_tokens
        self.q_dim, self.kv_dim, self.kpe_dim, self.kw_dim = q_dim, kv_dim, kpe_dim, kw_dim
        self.qkv_dim = q_dim + kv_dim + kpe_dim
        self._row_words = self.row_words(q_dim, kv_dim, kpe_dim, kw_dim)
        self.slot_words = triton.cdiv(max_tokens, W) * self._row_words
        self.parity_words = comm.parity_bytes // 4
        self.data32 = comm.data(torch.int32)

    def __call__(
        self,
        qkv: torch.Tensor,
        num_tokens: int,
        q_weight: torch.Tensor,
        q_eps: float,
        kv_weight: torch.Tensor,
        kv_eps: float,
        kw: Optional[torch.Tensor] = None,
        q_fp8: Optional[torch.Tensor] = None,
        q_scale: Optional[torch.Tensor] = None,
        kv_out: Optional[torch.Tensor] = None,
        kpe_out: Optional[torch.Tensor] = None,
        kw_out: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        comm = self.comm
        T, W = num_tokens, comm.world_size
        b, e = comm.row_range(T)
        has_kw = self.kw_dim > 0
        if tuple(qkv.shape) != (e - b, self.qkv_dim) or qkv.dtype != self.dtype:
            raise ValueError(f"qkv must be [{e - b}, {self.qkv_dim}] {self.dtype}, got {tuple(qkv.shape)} {qkv.dtype}")
        if has_kw:
            if kw is None or tuple(kw.shape) != (e - b, self.kw_dim) or kw.dtype != self.dtype:
                raise ValueError(f"kw must be [{e - b}, {self.kw_dim}] {self.dtype}")
            if not kw.is_contiguous():
                raise ValueError("kw must be contiguous")
        elif kw is not None:
            raise ValueError("kw provided for op with kw_dim == 0")
        if T > self.max_tokens:
            raise ValueError(f"{T} tokens > max_tokens {self.max_tokens}")
        if q_weight.numel() != self.q_dim or kv_weight.numel() != self.kv_dim:
            raise ValueError("weights do not match q_dim / kv_dim")
        if not (qkv.is_contiguous() and q_weight.is_contiguous() and kv_weight.is_contiguous()):
            raise ValueError("tensors must be contiguous")

        dev = qkv.device
        q_fp8 = torch.empty((T, self.q_dim), dtype=torch.float8_e4m3fn, device=dev) if q_fp8 is None else q_fp8
        q_scale = torch.empty((T, 1), dtype=torch.float32, device=dev) if q_scale is None else q_scale
        kv_out = torch.empty((T, self.kv_dim), dtype=self.dtype, device=dev) if kv_out is None else kv_out
        kpe_out = torch.empty((T, self.kpe_dim), dtype=self.dtype, device=dev) if kpe_out is None else kpe_out
        kw_out = (torch.empty((T, self.kw_dim), dtype=self.dtype, device=dev) if kw_out is None else kw_out) if has_kw else None
        if T == 0:
            return q_fp8, q_scale, kv_out, kpe_out, kw_out

        epoch = comm.call_args(1 if comm.mode == "twoshot" else W - 1)
        nchan, grid = comm.launch_shape(T)
        BLOCK_Q = triton.next_power_of_2(self.q_dim)
        BLOCK_KV = triton.next_power_of_2(self.kv_dim)
        BLOCK_R2 = triton.next_power_of_2(max(1, self.kpe_dim // 2))
        BLOCK_KW2 = triton.next_power_of_2(max(1, self.kw_dim // 2))
        BLOCK_W = triton.next_power_of_2(self._row_words)
        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        scale_min = 1.0 / (fp8_max * 512.0)

        comm.platform.kernel(qkv_norm_fp8_ag_kernel)[(grid, )](
            qkv if qkv.numel() else kv_out,
            kw if (has_kw and kw.numel()) else kv_out,
            q_weight,
            kv_weight,
            q_fp8,
            q_scale,
            kv_out,
            kpe_out if kpe_out.numel() else kv_out,
            kw_out if has_kw else kv_out,
            self.data32,
            comm.flags,
            comm.peers,
            comm.order,
            comm.pos,
            comm.err,
            num_tokens=T,
            chunk=triton.cdiv(T, W),
            slot_words=self.slot_words,
            parity_words=self.parity_words,
            flag_off=comm.flag_off,
            rank=comm.rank,
            nchan=nchan,
            q_eps=q_eps,
            kv_eps=kv_eps,
            max_spin=comm.max_spin,
            WORLD=W,
            Q=self.q_dim,
            KV=self.kv_dim,
            R_PE=self.kpe_dim,
            KW=self.kw_dim,
            HAS_KW=has_kw,
            ROW_W=self._row_words,
            BLOCK_Q=BLOCK_Q,
            BLOCK_KV=BLOCK_KV,
            BLOCK_R2=BLOCK_R2,
            BLOCK_KW2=BLOCK_KW2,
            BLOCK_W=BLOCK_W,
            FP8_MAX=fp8_max,
            SCALE_MIN=scale_min,
            num_warps=comm.platform.num_warps(max(BLOCK_Q, BLOCK_W)),
            **epoch,
            **comm.launch_args(),
        )
        return q_fp8, q_scale, kv_out, kpe_out, kw_out


# ---- references and benchmark ----


def _rms(z, w, eps):
    return z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + eps) * w.float()


def _rank_input(r, T, cols, dtype, seed):
    g = torch.Generator("cuda").manual_seed(seed * 1000003 + 7919 * r + T)
    return torch.empty(T, cols, dtype=dtype, device="cuda").uniform_(-1, 1, generator=g)


def _shared_input(T, cols, dtype, seed):
    g = torch.Generator("cuda").manual_seed(seed * 1000003 + T)
    return torch.randn(T, cols, dtype=dtype, device="cuda", generator=g)


def _assert_close(actual, expected, tol=5e-2, max_frac=1e-5, hard=0.25):
    # the ring rounds the partial sum to bf16 at every one of the W - 1 hops, the reference
    # sums in fp32 once: allow a few elements past `tol`, none past `hard`
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    if actual.numel() == 0:  # trailing ranks own no rows
        return
    a, e = actual.float(), expected.float()
    d = (a - e).abs()
    bad = d > tol + tol * e.abs()
    frac = bad.float().mean().item()
    if frac > max_frac or d.max().item() > hard or not torch.isfinite(a).all():
        raise AssertionError(f"mismatch: {bad.sum().item()} / {d.numel()} past {tol}, max abs diff {d.max().item()}")


def _check_rs(op, T, weight, eps, gather, seed):
    comm = op.comm
    W, rank, H, dt = comm.world_size, comm.rank, op.hidden_size, op.dtype
    b, e = comm.row_range(T)
    xs = [_rank_input(r, T, H, dt, seed) for r in range(W)]
    residual_full = _shared_input(T, H, dt, seed)
    # fp32 sum of every rank's x, then add + RMSNorm
    z = torch.stack(xs).float().sum(0) + residual_full.float()
    ref_out, ref_res = _rms(z, weight, eps).to(dt), z[b:e].to(dt)
    x, residual = xs[rank].clone(), residual_full[b:e].clone()
    out = op(x, residual, weight, eps, gather=gather)
    torch.cuda.synchronize()
    _assert_close(out, ref_out if gather else ref_out[b:e])
    _assert_close(residual, ref_res)


def _check_quant(op, T, weight, eps, seed, gather=True):
    comm = op.comm
    W, H, dt = comm.world_size, op.hidden_size, op.dtype
    b, e = comm.row_range(T)
    tag = f"T={T} fp8 {'AG' if gather else 'local'}"
    xs = [_rank_input(r, T, H, dt, seed) for r in range(W)]
    residual_full = _shared_input(T, H, dt, seed)
    x, residual = xs[comm.rank].clone(), residual_full[b:e].clone()
    out, q, scale = op(x, residual, weight, eps, gather=gather, quant=True)
    torch.cuda.synchronize()
    # the normed rows of this rank are what the plain call returns, up to rounding
    z = torch.stack(xs).float().sum(0) + residual_full.float()
    ref_out = _rms(z, weight, eps).to(dt)
    _assert_close(out, ref_out[b:e])
    if gather:
        # every rank must hold exactly what the owner of a row quantized
        q_all = [torch.empty_like(q.view(torch.uint8)) for _ in range(W)]
        s_all = [torch.empty_like(scale) for _ in range(W)]
        dist.all_gather(q_all, q.view(torch.uint8).contiguous())
        dist.all_gather(s_all, scale.contiguous())
        if not all(torch.equal(a, q_all[0]) for a in q_all) or not all(torch.equal(a, s_all[0]) for a in s_all):
            raise AssertionError(f"{tag}: ranks hold different q / scale")
        q, scale = q[b:e], scale[b:e]
    # reference: quantize the normed rows this rank returned, they are what the kernel quantized. A code may differ
    # only where the exact quotient sits on the midpoint of two adjacent codes: the fp32 division of the two
    # implementations then differs by an ulp and the tie goes the other way. +0 and -0 are the same value.
    if out.numel() == 0:  # trailing ranks own no rows
        return
    fmax = torch.finfo(torch.float8_e4m3fn).max
    amax = out.float().abs().amax(-1, keepdim=True)
    if gather:
        ref_s = amax.clamp_min(1e-10) / fmax
        quotient = (out.float() / ref_s).clamp(-fmax, fmax)
    else:
        ref_s = (amax / fmax).clamp_min(1.0 / (fmax * 512.0))
        quotient = (out.float() * (1.0 / ref_s)).clamp(-fmax, fmax)
    ref_q, mine_q = quotient.to(torch.float8_e4m3fn), q
    if (ref_s - scale).abs().div(ref_s).max().item() > 1e-5:
        raise AssertionError(f"{tag}: scale differs from the reference")
    differ = ref_q.float() != mine_q.float()
    rb, gb = ref_q.view(torch.uint8).short(), mine_q.view(torch.uint8).short()
    adjacent = (((rb & 0x7F) - (gb & 0x7F)).abs() == 1) & ((rb ^ gb) & 0x80 == 0)
    midpoint = (ref_q.float() + mine_q.float()) / 2
    on_tie = (quotient - midpoint).abs() <= 1e-6 * midpoint.abs()
    bad = differ & ~(adjacent & on_tie)
    if bad.any():
        raise AssertionError(f"{tag}: {bad.sum().item()} / {mine_q.numel()} codes differ from the reference "
                             f"away from a rounding tie")


def _check_qkv(op, T, qw, kvw, eps, seed):
    comm = op.comm
    b, e = comm.row_range(T)
    Q, KV, D, dt = op.q_dim, op.kv_dim, op.row_dim, op.dtype
    full = _shared_input(T, D, dt, seed)
    ref = full.float().clone()
    ref[:, :Q] = _rms(ref[:, :Q], qw, eps)
    ref[:, Q:Q + KV] = _rms(ref[:, Q:Q + KV], kvw, eps)
    out = op(full[b:e].contiguous(), T, qw, eps, kvw, eps)
    torch.cuda.synchronize()
    # no reduction: every rank must get exactly what the owner normed
    torch.testing.assert_close(out, ref.to(dt), atol=5e-2, rtol=5e-2)


def _check_qkv_fp8(op, T, qw, kvw, eps, seed):
    comm = op.comm
    W = comm.world_size
    b, e = comm.row_range(T)
    Q, KV, R_PE, KW, dt = op.q_dim, op.kv_dim, op.kpe_dim, op.kw_dim, op.dtype
    full_qkv = _shared_input(T, Q + KV + R_PE, dt, seed)
    full_kw = _shared_input(T, KW, dt, seed + 101) if KW else None
    q_fp8, q_scale, kv_out, kpe_out, kw_out = op(
        full_qkv[b:e].contiguous(), T, qw, eps, kvw, eps,
        kw=full_kw[b:e].contiguous() if KW else None,
    )
    torch.cuda.synchronize()
    tag = f"T={T} KW={KW} qkv norm+fp8+ag"
    checks = [("q_fp8", q_fp8), ("q_scale", q_scale), ("kv_out", kv_out), ("kpe_out", kpe_out)]
    if KW:
        checks.append(("kw_out", kw_out))
    for name, t in checks:
        raw = t.view(torch.uint8).contiguous() if t.dtype == torch.float8_e4m3fn else t.contiguous()
        gathered = [torch.empty_like(raw) for _ in range(W)]
        dist.all_gather(gathered, raw)
        if not all(torch.equal(a, gathered[0]) for a in gathered):
            raise AssertionError(f"{tag}: ranks hold different {name}")
    if T == 0:
        return
    ref_q = _rms(full_qkv[:, :Q].float(), qw, eps)
    ref_kv = _rms(full_qkv[:, Q:Q + KV].float(), kvw, eps).to(dt)
    torch.testing.assert_close(kv_out, ref_kv, atol=5e-2, rtol=5e-2)
    if R_PE and not torch.equal(kpe_out, full_qkv[:, Q + KV:Q + KV + R_PE]):
        raise AssertionError(f"{tag}: kpe mismatch")
    if KW and not torch.equal(kw_out, full_kw):
        raise AssertionError(f"{tag}: kw mismatch")
    fmax = torch.finfo(torch.float8_e4m3fn).max
    smin = 1.0 / (fmax * 512.0)
    ref_s = (ref_q.abs().amax(-1, keepdim=True) / fmax).clamp_min(smin)
    quotient = (ref_q * (1.0 / ref_s)).clamp(-fmax, fmax)
    ref_q8 = quotient.to(torch.float8_e4m3fn)
    if (ref_s - q_scale).abs().div(ref_s).max().item() > 1e-4:
        raise AssertionError(f"{tag}: q_scale differs from reference")
    differ = ref_q8.float() != q_fp8.float()
    rb, gb = ref_q8.view(torch.uint8).short(), q_fp8.view(torch.uint8).short()
    adjacent = (((rb & 0x7F) - (gb & 0x7F)).abs() == 1) & ((rb ^ gb) & 0x80 == 0)
    midpoint = (ref_q8.float() + q_fp8.float()) / 2
    on_tie = (quotient - midpoint).abs() <= 1e-4 * midpoint.abs()
    bad = differ & ~(adjacent & on_tie)
    if bad.any():
        raise AssertionError(f"{tag}: {bad.sum().item()} / {q_fp8.numel()} q_fp8 codes differ away from a rounding tie")


def _bench(fn, iters, reps=7, warmup=5):
    """us per call: median over reps of `iters` back-to-back calls, max over ranks."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        dist.barrier()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3 / iters)
    med = torch.tensor(statistics.median(times), device="cuda")
    dist.all_reduce(med, op=dist.ReduceOp.MAX)
    return med.item()


def _load_flaggems(path):
    spec = importlib.util.spec_from_file_location("flaggems_fused_rs_norm_ag", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _default_rings(platform, world):
    kind = os.environ.get("RINGS", "auto")
    if kind == "auto":
        return platform.default_rings(world)
    if kind == "identity":
        return [list(range(world))], kind
    if kind == "ppu810e" and platform.name == "ppu":
        return ppu810e_rings(_phys_ids(world)), kind
    raise ValueError(f"invalid RINGS={kind!r} for {platform.name}")


def _phys_ids(W):
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    return [int(d) for d in vis.split(",")][:W] if vis else list(range(W))


def main():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    platform = _platform(os.environ.get("RS_NORM_AG_PLATFORM", "auto"))
    platform.api.set_device(local_rank)
    W0 = int(os.environ["WORLD_SIZE"])
    if W0 != int(os.environ.get("LOCAL_WORLD_SIZE", W0)):
        raise ValueError("This tutorial is designed for a single node")
    H = int(os.environ.get("H", "7168"))
    Q, KV, D = (int(os.environ.get(k, v)) for k, v in (("Q", "1536"), ("KV", "512"), ("D", "2112")))
    R_PE = D - Q - KV
    KW = int(os.environ.get("KW", "160"))
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[os.environ.get("DTYPE", "bf16").lower()]
    tokens = [int(t) for t in os.environ.get("TOKENS", "1,8,32,128,512,2048,8192").split(",")]
    iters = int(os.environ.get("ITERS", "20"))
    nchannels = int(os.environ.get("NCHANNELS", "16"))
    T_max = max(tokens)
    eps = 1e-6
    rings, ring_kind = _default_rings(platform, W0)

    pb = max(fused_rs_add_rms_norm_ag.parity_bytes(W0, T_max, H, dtype),
             fused_qkv_norm_ag.parity_bytes(W0, T_max, D, dtype))
    if platform.fp8_supported:
        pb = max(pb, fused_qkv_norm_fp8_ag.parity_bytes(W0, T_max, Q, KV, R_PE, KW))
    comm = RingComm(
        pb,
        platform=platform,
        peer=os.environ.get("PEER", "auto"),
        rings=rings,
        nchannels=nchannels,
    )
    rank, W = comm.rank, comm.world_size
    log = print if rank == 0 else (lambda *a, **k: None)
    rs = fused_rs_add_rms_norm_ag(comm, T_max, H, dtype)
    qkv = fused_qkv_norm_ag(comm, T_max, Q, KV, D, dtype)
    qkv_fp8 = fused_qkv_norm_fp8_ag(comm, T_max, Q, KV, R_PE, 0, dtype) if platform.fp8_supported else None
    qkv_fp8_kw = fused_qkv_norm_fp8_ag(comm, T_max, Q, KV, R_PE, KW, dtype) if (platform.fp8_supported and KW) else None
    log(f"{platform.name} {platform.api.get_device_name()} W={W} {dtype} H={H} Q/KV/D={Q}/{KV}/{D} max_tokens={T_max} "
        f"peer={'tle' if comm.use_tle else 'ipc'} mode={comm.mode} rings={ring_kind}({len(comm.rings)}) "
        f"nchannels={comm.nchannels} SMs={comm.max_programs} buffer={comm.buf.numel() / 2**20:.0f} MiB")

    gw = torch.Generator("cuda").manual_seed(1)
    weight = torch.randn(H, dtype=dtype, device="cuda", generator=gw)
    qw = torch.randn(Q, dtype=dtype, device="cuda", generator=gw)
    kvw = torch.randn(KV, dtype=dtype, device="cuda", generator=gw)

    # odd sizes cover empty trailing ranks; growing then shrinking T changes the grid between
    # calls; the ops interleave on the shared buffer, parity and flags
    sizes = sorted({1, W - 1, W + 1, 37, 513, T_max} - {0})
    for T in sizes + sizes[::-1]:
        _check_rs(rs, T, weight, eps, gather=True, seed=1)
        _check_qkv(qkv, T, qw, kvw, eps, seed=2)
        _check_rs(rs, T, weight, eps, gather=False, seed=3)
        if platform.fp8_supported:
            _check_quant(rs, T, weight, eps, seed=4)
            _check_quant(rs, T, weight, eps, seed=7, gather=False)
            _check_qkv_fp8(qkv_fp8, T, qw, kvw, eps, seed=5)
            if qkv_fp8_kw is not None:
                _check_qkv_fp8(qkv_fp8_kw, T, qw, kvw, eps, seed=6)
    errs = torch.tensor(comm.errors(), device="cuda")
    dist.all_reduce(errs)
    if errs.item():
        raise RuntimeError(f"{errs.item()} wait timeouts")
    fp8_msg = " / rs+norm+fp8 ag / rs+norm+fp8 / qkv norm+fp8+ag" if platform.fp8_supported else ""
    log(f"correctness: rs+norm+ag / qkv norm+ag / rs+norm{fp8_msg}, T={sizes} up and down: pass")

    fg = None
    fg_path = os.environ.get("COMPARE_FLAGGEMS")
    if fg_path:
        fgm = _load_flaggems(fg_path)
        cpu = dist.new_group(backend="gloo")
        fg_rings = comm.rings if ring_kind == "ppu810e" else None
        fg = (fgm.fused_rs_add_rms_norm_ag(dist.group.WORLD, comm.device, T_max, H, dtype, cpu_group=cpu,
                                           rings=fg_rings, nchannels=nchannels),
              fgm.fused_qkv_norm_ag(dist.group.WORLD, comm.device, T_max, Q, KV, D, dtype, cpu_group=cpu,
                                    rings=fg_rings, nchannels=nchannels))

    results = []
    for T in tokens:
        b, e = comm.row_range(T)
        chunk = triton.cdiv(T, W)
        x = _rank_input(rank, T, H, dtype, 9)
        out = torch.empty_like(x)
        out_s = torch.empty(e - b, H, dtype=dtype, device="cuda")
        residual_full = _shared_input(T, H, dtype, 9)
        residual = residual_full[b:e].contiguous()
        xq = _shared_input(T, D, dtype, 10)[b:e].contiguous()
        qkv_out = torch.empty(T, D, dtype=dtype, device="cuda")
        # NCCL all_gather needs equal shards: pad to chunk rows
        xq_pad = torch.zeros(chunk, D, dtype=dtype, device="cuda")
        xq_pad[:e - b] = xq
        ag_out = torch.empty(W * chunk, D, dtype=dtype, device="cuda")
        xt = x.clone()  # all_reduce scratch: values blow up over the iterations, time does not

        def nccl_ar_norm():
            dist.all_reduce(xt)
            return _rms(xt.float() + residual_full.float(), weight, eps).to(dtype)

        def nccl_ag_norm():
            dist.all_gather_into_tensor(ag_out, xq_pad)
            # rank r's shard lands at rows [r * chunk, (r + 1) * chunk): the first T rows are the batch
            y = ag_out[:T].float()
            y[:, :Q] = _rms(y[:, :Q], qw, eps)
            y[:, Q:Q + KV] = _rms(y[:, Q:Q + KV], kvw, eps)
            return y.to(dtype)

        r = {"T": T}
        r["tle_rs_norm_ag_us"] = _bench(lambda: rs(x, residual, weight, eps, out=out), iters)
        r["tle_rs_norm_us"] = _bench(lambda: rs(x, residual, weight, eps, out=out_s, gather=False), iters)
        r["tle_qkv_norm_ag_us"] = _bench(lambda: qkv(xq, T, qw, eps, kvw, eps, out=qkv_out), iters)
        if platform.fp8_supported:
            xkw = _shared_input(T, KW, dtype, 11)[b:e].contiguous() if KW else None
            q_fp8_out = torch.empty(T, Q, dtype=torch.float8_e4m3fn, device="cuda")
            q_sc_out = torch.empty(T, 1, dtype=torch.float32, device="cuda")
            kv_out = torch.empty(T, KV, dtype=dtype, device="cuda")
            kpe_out = torch.empty(T, R_PE, dtype=dtype, device="cuda")
            kw_out = torch.empty(T, KW, dtype=dtype, device="cuda") if KW else None
            r["tle_rs_norm_fp8_ag_us"] = _bench(lambda: rs(x, residual, weight, eps, out=out_s, quant=True), iters)
            r["tle_qkv_norm_fp8_ag_us"] = _bench(
                lambda: qkv_fp8(xq, T, qw, eps, kvw, eps, q_fp8=q_fp8_out, q_scale=q_sc_out,
                                kv_out=kv_out, kpe_out=kpe_out), iters)
            if qkv_fp8_kw is not None:
                r["tle_qkv_kw_norm_fp8_ag_us"] = _bench(
                    lambda: qkv_fp8_kw(xq, T, qw, eps, kvw, eps, kw=xkw, q_fp8=q_fp8_out, q_scale=q_sc_out,
                                       kv_out=kv_out, kpe_out=kpe_out, kw_out=kw_out), iters)
        r["nccl_ar_us"] = _bench(lambda: dist.all_reduce(xt), iters)
        r["nccl_ar_norm_us"] = _bench(nccl_ar_norm, iters)
        r["nccl_ag_norm_us"] = _bench(nccl_ag_norm, iters)
        if fg:
            fg_rs, fg_qkv = fg
            r["fg_rs_norm_ag_us"] = _bench(lambda: fg_rs(x, residual, weight, eps, out=out), iters)
            r["fg_rs_norm_us"] = _bench(lambda: fg_rs(x, residual, weight, eps, out=out_s, gather=False), iters)
            r["fg_qkv_norm_ag_us"] = _bench(lambda: fg_qkv(xq, T, qw, eps, kvw, eps, out=qkv_out), iters)
        results.append(r)
        fgs = (f" FlagGems {r['fg_rs_norm_ag_us']:7.1f}" if fg else "")
        fgq = (f" FlagGems {r['fg_qkv_norm_ag_us']:7.1f}" if fg else "")
        fp8_rs = (f" | rs+norm+fp8 ag {r['tle_rs_norm_fp8_ag_us']:7.1f}" if platform.fp8_supported else "")
        fp8_qkv = (f" fp8 {r['tle_qkv_norm_fp8_ag_us']:7.1f}"
                   + (f" +kw {r['tle_qkv_kw_norm_fp8_ag_us']:7.1f}" if qkv_fp8_kw is not None else "")
                   if platform.fp8_supported else "")
        log(f"T={T:5d} | rs+norm+ag: flagtree {r['tle_rs_norm_ag_us']:7.1f}{fgs} AR+norm {r['nccl_ar_norm_us']:7.1f}"
            f" (AR {r['nccl_ar_us']:7.1f}) | rs+norm: flagtree {r['tle_rs_norm_us']:7.1f}"
            + (f" FlagGems {r['fg_rs_norm_us']:7.1f}" if fg else "") + fp8_rs +
            f" | qkv norm+ag: flagtree {r['tle_qkv_norm_ag_us']:7.1f}{fp8_qkv}{fgq} AG+norm {r['nccl_ag_norm_us']:7.1f}  (us)")
    errs = torch.tensor(comm.errors() + (sum(o.errors() for o in fg) if fg else 0), device="cuda")
    dist.all_reduce(errs)
    if errs.item():
        raise RuntimeError(f"{errs.item()} wait timeouts during the benchmark")
    out_json = os.environ.get("OUT_JSON")
    if rank == 0 and out_json:
        meta = {"W": W, "dtype": str(dtype), "H": H, "Q": Q, "KV": KV, "D": D, "iters": iters,
                "gpu": platform.api.get_device_name(), "platform": platform.name, "peer": "tle" if comm.use_tle else "ipc",
                "mode": comm.mode, "rings": ring_kind, "nchannels": comm.nchannels}
        with open(out_json, "w") as f:
            json.dump({"meta": meta, "results": results}, f, indent=1)

    if fg:
        for o in fg:
            o.close()
    comm.close()


if __name__ == "__main__":
    main()
