# Select the highest-scoring groups per row and expand them to token indices in output.
# As in mcoplib's sgl_kernel.kpool_topk_transform, the selected groups may appear in any order.
#
# Build a shared-memory histogram over the high bits of ordered score keys. Refine only
# the threshold bin; if the candidate list overflows, rescan the row for an exact cutoff.
# The CTA-local histogram follows the TLE approach in FlagGems fused/DSA/bin_topk.py.

from __future__ import annotations

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton import knobs


# ---------------------------------------------------------------------------
# key transforms
# ---------------------------------------------------------------------------


@triton.jit
def _okey(x):
    """Ordered uint32 key: unsigned order == float order (non-NaN)."""
    u = x.to(tl.uint32, bitcast=True)
    sign = u >> 31
    flip = (0 - sign) | 0x80000000
    return u ^ flip


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


@triton.jit
def _emit_one(row_out, pos, idx, valid, off, table_base,
              HAS_PT: tl.constexpr, HAS_OFF: tl.constexpr,
              POOL: tl.constexpr):
    """Write one POOL-wide group per selected element, one column at a time."""
    for q in tl.static_range(POOL):
        raw = idx * POOL + q
        if HAS_PT:
            val = tl.load(table_base + raw, mask=valid, other=-1)
        elif HAS_OFF:
            val = raw + off
        else:
            val = raw
        tl.store(row_out + pos * POOL + q, val, mask=valid)


@triton.jit
def _emit_tile(row_out, pos, idx, valid, off, table_base,
               HAS_PT: tl.constexpr, HAS_OFF: tl.constexpr,
               POOL: tl.constexpr, POOL_PAD: tl.constexpr):
    """Emit a group with a single 2-D load and store to avoid serial page-table lookups."""
    qs = tl.arange(0, POOL_PAD)
    raws = idx[:, None] * POOL + qs[None, :]
    keep = valid[:, None] & (qs[None, :] < POOL)
    if HAS_PT:
        val = tl.load(table_base + raws, mask=keep, other=-1)
    elif HAS_OFF:
        val = raws + off
    else:
        val = raws
    tl.store(row_out + pos[:, None] * POOL + qs[None, :], val, mask=keep)


@triton.jit
def _emit(row_out, pos, idx, valid, off, table_base,
          HAS_PT: tl.constexpr, HAS_OFF: tl.constexpr,
          POOL: tl.constexpr, POOL_PAD: tl.constexpr, TILE: tl.constexpr):
    """Choose column-wise or tiled emission according to the launch configuration."""
    if TILE:
        _emit_tile(row_out, pos, idx, valid, off, table_base, HAS_PT, HAS_OFF,
                   POOL, POOL_PAD)
    else:
        _emit_one(row_out, pos, idx, valid, off, table_base, HAS_PT, HAS_OFF,
                  POOL)


@triton.jit
def _scan_select(cnt, remain, NB: tl.constexpr, LOGB: tl.constexpr):
    """Return the largest bin b with count(d >= b) >= remain, and count(d > b).
    Use masked reductions to avoid a shared-memory prefix scan on this backend.
    """
    bk = tl.arange(0, NB)
    lo = 0
    hi = NB - 1
    for _ in tl.static_range(LOGB):
        mid = (lo + hi + 1) // 2
        ok = tl.sum(tl.where(bk >= mid, cnt, 0)) >= remain
        lo = tl.where(ok, mid, lo)
        hi = tl.where(ok, hi, mid - 1)
    n_gt = tl.sum(tl.where(bk > lo, cnt, 0))
    return lo, n_gt


@triton.jit
def _rescan_refine(row_score, length, n_tiles, t_bin, remain0,
                   SHIFT: tl.constexpr, BLOCK: tl.constexpr,
                   BINS: tl.constexpr):
    """Overflow fallback (v1, exact): 4 full-row rescan rounds."""
    pref = 0
    count_gt = 0
    remain = remain0
    for l in tl.static_range(4):
        shift = 24 - 8 * l
        hist_k = tl.zeros([256], tl.int32)
        n_active = 0
        for t in range(0, n_tiles):
            idx = t * BLOCK + tl.arange(0, BLOCK)
            m = idx < length
            x = tl.load(row_score + idx, mask=m, other=float("-inf"))
            key = _okey(x)
            # mask with the *configured* histogram width: hard-coding 0x7FF
            # here made `b == t_bin` unreachable when the coarse pass ran with
            # bins < 2048, which then emitted past the row (illegal access).
            b = (key >> SHIFT) & (BINS - 1)
            if l == 0:
                active = (b == t_bin) & m
            else:
                active = (b == t_bin) & (
                    (key >> (shift + 8)) == (pref >> (shift + 8))) & m
            byte_v = tl.where(active, (key >> shift) & 0xFF, 0)
            hist_k += tl.histogram(byte_v.to(tl.int32), 256)
            n_active += tl.sum(active.to(tl.int32))
        n_inactive = n_tiles * BLOCK - n_active
        hist_k = hist_k - tl.where(tl.arange(0, 256) < 1, n_inactive, 0)
        tb, n_gt = _scan_select(hist_k, remain, 256, 8)
        count_gt += n_gt
        remain -= n_gt
        # uint32 on purpose: `pref >> shift` must be a logical shift.
        pref = pref | (tb.to(tl.uint32) << shift)
    return pref, count_gt, remain


# ---------------------------------------------------------------------------
# kernel
# ---------------------------------------------------------------------------


@triton.jit
def kpool_topk_transform_kernel(
    score_ptr,
    lengths_ptr,
    out_ptr,
    page_table_ptr,
    offset_ptr,
    starts_ptr,
    seq_ptr,
    trow_ptr,
    width,
    out_cols,
    table_width,
    token_topk,
    group_topk,
    POOL: tl.constexpr,
    POOL_PAD: tl.constexpr,
    HAS_PT: tl.constexpr,
    HAS_OFF: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    HAS_TROW: tl.constexpr,
    BINS: tl.constexpr,
    LOG2_BINS: tl.constexpr,
    SHIFT0: tl.constexpr,
    HISTN: tl.constexpr,
    R0S: tl.constexpr,
    R0N: tl.constexpr,
    R1N: tl.constexpr,
    BLOCK: tl.constexpr,
    CAP: tl.constexpr,
    CAPP: tl.constexpr,
    WIDE: tl.constexpr,
    DIG: tl.constexpr,
    DIGW: tl.constexpr,
    SAMP: tl.constexpr,
    DROP1: tl.constexpr,
):
    row = tl.program_id(0)
    length = tl.load(lengths_ptr + row)
    start = tl.load(starts_ptr + row) if HAS_STARTS else 0
    off = tl.load(offset_ptr + row) if HAS_OFF else 0
    tail_n = tl.load(seq_ptr + row) % POOL if HAS_TAIL else 0

    row_score = score_ptr + row.to(tl.int64) * width + start.to(tl.int64)
    row_out = out_ptr + row.to(tl.int64) * out_cols
    table_base = (
        page_table_ptr
        + (tl.load(trow_ptr + row) if HAS_TROW else row).to(tl.int64) * table_width
    )

    lane = tl.arange(0, BLOCK)
    ones = tl.full([BLOCK], 1, tl.int32)

    # ---------------- early path: length <= group_topk (identity) -----------
    if length <= group_topk:
        limit = length * POOL + tail_n
        for c0 in range(0, out_cols, BLOCK):
            col = c0 + lane
            m = col < out_cols
            live = col < limit
            if HAS_PT:
                val = tl.load(table_base + col, mask=live, other=-1)
            elif HAS_OFF:
                val = col + off
            else:
                val = col
            val = tl.where(live, val, -1)
            tl.store(row_out + col, val, mask=m)
        return

    # With one surplus group, skip a single minimum and emit the rest.
    if DROP1 == 1 and length == group_topk + 1:
        d1l = tl.arange(0, 2 * CAPP)
        d1m = d1l < length
        d1x = tl.load(row_score + d1l, mask=d1m, other=float("inf"))
        d1min, d1idx = tl.min(d1x, axis=0, return_indices=True)
        d1cnt = tl.sum((d1m & (d1x == d1min)).to(tl.int32))
        if d1cnt == 1:
            # dense output slot = lane index with the removed one skipped
            d1valid = d1m & (d1l != d1idx)
            d1slot = d1l - (d1l > d1idx).to(tl.int32)
            _emit_one(row_out, d1slot, d1l, d1valid, off, table_base,
                      HAS_PT, HAS_OFF, POOL)
            return

    # ---------------- shared memory -----------------------------------------
    s_hist = tle.gpu.alloc([HISTN], dtype=tl.int32, layout=None,
                           scope=tle.gpu.smem, nv_mma_shared_layout=False)
    hist_ptr = tle.gpu.local_ptr(s_hist, (0,))
    # [0] output position counter, [1] staging counter, [2] tie counter
    s_ctr = tle.gpu.alloc([4], dtype=tl.int32, layout=None,
                          scope=tle.gpu.smem, nv_mma_shared_layout=False)
    ctr_ptr = tle.gpu.local_ptr(s_ctr, (0,))
    # Indices above the threshold bin go straight into output order; indices in
    # the threshold bin need refinement. Both lists fit uint16 because width is at
    # most 65536. The position counters remain 32-bit.
    s_sel = tle.gpu.alloc([CAPP], dtype=tl.uint16, layout=None,
                          scope=tle.gpu.smem, nv_mma_shared_layout=False)
    sel_ptr = tle.gpu.local_ptr(s_sel, (0,))
    s_sidx = tle.gpu.alloc([CAP], dtype=tl.uint16, layout=None,
                           scope=tle.gpu.smem, nv_mma_shared_layout=False)
    sidx_ptr = tle.gpu.local_ptr(s_sidx, (0,))
    # Cache the coarse digit in shared memory when it fits, saving a second global read.
    if DIG:
        s_dig = tle.gpu.alloc([DIGW], dtype=tl.uint16, layout=None,
                              scope=tle.gpu.smem, nv_mma_shared_layout=False)
        dig_ptr = tle.gpu.local_ptr(s_dig, (0,))

    n_tiles = tl.cdiv(length, BLOCK)
    hbins = tl.arange(0, BINS)

    # ---------------- pass 1: 11-bit ordered-key histogram -------------------
    for c in tl.range(0, tl.cdiv(BINS, BLOCK)):
        bins_off = c * BLOCK + lane
        tl.store(hist_ptr + bins_off, 0, mask=bins_off < BINS)
    cslots = tl.arange(0, 4)
    tl.store(ctr_ptr + cslots, 0)
    tl.debug_barrier()

    if WIDE > 0:
        # Whole row in one block: the ordered key stays in registers and the
        # staging pass below reuses it, so the row is read once instead of
        # twice (~49 us per read on prefill_63ki, and the second read does
        # not hit L2 -- the in-flight working set exceeds the 8 MB L2).
        lane_w = tl.arange(0, WIDE)
        ones_w = tl.full([WIDE], 1, tl.int32)
        mw = lane_w < length
        key_w = _okey(tl.load(row_score + lane_w, mask=mw, other=0.0))
        d_w = (tl.where(mw, key_w, 0) >> SHIFT0) & (BINS - 1)
        tl.atomic_add(hist_ptr + d_w, ones_w, mask=mw, sem="relaxed",
                      scope="cta")
    else:
        if SAMP > 0:
            # Sample a cutoff bin, classify the whole row, then check the exact counts.
            # If the sample misses the cutoff or the bin overflows, rescan the row.
            for t in tl.range(0, SAMP):
                # sample the row's tail; the complete pass walks backwards
                # from the same end, so those tiles are still in cache
                st = (n_tiles - 1) - (t * (n_tiles - 1)) // SAMP
                idx = st * BLOCK + lane
                m = idx < length
                x = tl.load(row_score + idx, mask=m, other=0.0)
                d = (tl.where(m, _okey(x), 0) >> SHIFT0) & (BINS - 1)
                tl.atomic_add(hist_ptr + d, ones, mask=m, sem="relaxed",
                              scope="cta")
            tl.debug_barrier()
            if HISTN == BINS:
                hs = s_hist.load()
            else:
                hs = tl.atomic_add(hist_ptr + hbins,
                                   tl.zeros([BINS], tl.int32),
                                   sem="relaxed", scope="cta")
            pres = tl.cumsum(hs, axis=0) - hs
            # Estimate the cutoff rank in proportion to the fraction sampled.
            tgt = (group_topk * (SAMP * BLOCK)) // length
            t_bin = tl.max(tl.where(pres <= SAMP * BLOCK - tgt, hbins, -1))
            acc_a = tl.zeros([BLOCK], tl.int32)
            acc_e = tl.zeros([BLOCK], tl.int32)
            for t in tl.range(0, n_tiles):
                idx = (n_tiles - 1 - t) * BLOCK + lane
                m = idx < length
                x = tl.load(row_score + idx, mask=m, other=0.0)
                key = _okey(x)
                d = (tl.where(m, key, 0) >> SHIFT0) & (BINS - 1)
                eq = m & (d == t_bin)
                above = m & (d > t_bin)
                keep = above | eq
                acc_a += above.to(tl.int32)
                acc_e += eq.to(tl.int32)
                pos = tl.atomic_add(ctr_ptr + 1 + eq.to(tl.int32), ones,
                                    mask=keep, sem="relaxed", scope="cta")
                # the threshold here is an estimate, so a slot can run past the end
                # of its list before the guard below rejects the row: saturate instead
                # of writing past the array (the row is rescanned, so a saturated
                # slot is never read).
                pos = tl.minimum(pos, tl.where(eq, CAP - 1, CAPP - 1))
                tl.store(tl.where(eq, sidx_ptr + pos, sel_ptr + pos),
                         idx.to(tl.uint16), mask=keep)
            # Reduce the two counts separately. Packing a tie count of 32768 or more
            # into the high half of a signed sum would overflow.
            count_above = tl.sum(acc_a)
            n_cand = tl.sum(acc_e)
        else:
            for t in tl.range(0, n_tiles):
                # Walk the tiles backwards here, forwards in pass 2: the tiles
                # pass 1 touches last are then the ones pass 2 asks for first
                # and are still in L2 (the in-flight set is ~128 KB per row,
                # far more than the 8 MB L2 divided by the ~200 resident CTAs,
                # so only the most recent tiles can hit). The histogram is a
                # sum, so the order cannot change its result, and pass 2 keeps
                # its order, so nothing observable moves. Measured: -1.7 us at
                # B=256, -3.8 us at B=1024 on the 32768-wide rows.
                idx = (n_tiles - 1 - t) * BLOCK + lane
                m = idx < length
                x = tl.load(row_score + idx, mask=m, other=0.0)
                d = (tl.where(m, _okey(x), 0) >> SHIFT0) & (BINS - 1)
                tl.atomic_add(hist_ptr + d, ones, mask=m, sem="relaxed",
                              scope="cta")
                if DIG:
                    # keep the digit so pass 2 needs no second global read.
                    # The array is a power-of-two window (the backend requires
                    # it), so a row longer than the window keeps the digit for
                    # the tiles that fit and pass 2 re-reads the rest; the
                    # branch is uniform per tile.
                    tl.store(dig_ptr + idx, d.to(tl.uint16), mask=m)
    tl.debug_barrier()

    if WIDE > 0 or SAMP == 0:
        # Read the histogram through buffer.load() or a zero-valued atomic add.
        # A plain tl.load can move above the relaxed shared-memory atomic updates.
        if HISTN == BINS:
            hcnt = s_hist.load()
        else:
            hcnt = tl.atomic_add(hist_ptr + hbins, tl.zeros([BINS], tl.int32),
                                 sem="relaxed", scope="cta")
        # The cutoff is the largest bin with at least group_topk elements at or above it.
        pre = tl.cumsum(hcnt, axis=0) - hcnt
        t_bin = tl.max(tl.where(pre <= length - group_topk, hbins, -1))
        # Short rows fit both counts in 16 bits, so one reduction suffices.
        if WIDE > 0:
            pack = tl.sum(tl.where(mw, (d_w > t_bin).to(tl.int32)
                                   | ((d_w == t_bin).to(tl.int32) << 16), 0))
        else:
            # Saturate the high field before shifting. Otherwise a large tie count
            # can set the sign bit and incorrectly pass the candidate capacity check.
            pack = tl.sum(tl.where(hbins > t_bin, hcnt, 0)
                          | (tl.minimum(tl.where(hbins == t_bin, hcnt, 0),
                                        0x7FFF) << 16))
        n_cand = pack >> 16
        count_above = pack & 0xFFFF
    remain0 = group_topk - count_above

    # The register-resident path is only valid while the row fits the block;
    # a longer row (which the interface implies cannot happen, since a row is
    # `width` columns wide and lengths index into it) falls into the exact
    # rescan fallback instead of silently truncating.
    #
    # The last two terms matter only on the sampled path, where `t_bin` is an
    # estimate. They are exactly the two conditions that make the staged set
    # contain the answer no matter what the estimate was: `count_above` <=
    # group_topk keeps the selected set inside the row, and count_above +
    # n_cand >= group_topk means the staged set can fill it. When both hold,
    # "everything above the bin, plus the top `remain0` of the bin" IS the
    # exact top-k for whatever bin was chosen -- the estimate does not have to
    # be the canonical threshold, it only has to bracket the answer.
    if (n_cand <= CAP) & (length <= WIDE) if WIDE > 0 else (
            (n_cand <= CAP) & (count_above <= group_topk)
            & (count_above + n_cand >= group_topk)):
        # Stage indices in shared memory so both output ranges can be written densely.
        if SAMP > 0:
            # Already staged: the merged pass above classified the row while
            # it built the histogram, so this pass has nothing left to do.
            pass
        elif WIDE > 0:
            # Reuse the keys in registers. The bucket determines both the counter and the list.
            d_w = (tl.where(mw, key_w, 0) >> SHIFT0) & (BINS - 1)
            eq_w = mw & (d_w == t_bin)
            keep_w = mw & (d_w >= t_bin)
            pos_w = tl.atomic_add(ctr_ptr + 1 + eq_w.to(tl.int32), ones_w,
                                  mask=keep_w, sem="relaxed", scope="cta")
            tl.store(tl.where(eq_w, sidx_ptr + pos_w, sel_ptr + pos_w),
                     lane_w.to(tl.uint16), mask=keep_w)
        elif DIG:
            # The digit staged by pass 1 classifies the element exactly, so
            # this pass reads 2 bytes per element from shared memory instead of
            # re-reading and re-keying the row from global (~49 us, and the
            # second read does not hit L2 -- the in-flight working set exceeds
            # the 8 MB L2). Only the <= CAP candidates need a full key, and
            # those are gathered by index after the barrier.
            for t in tl.range(0, n_tiles):
                idx = t * BLOCK + lane
                m = idx < length
                d = tl.load(dig_ptr + idx, mask=m, other=0).to(tl.int32)
                eq = m & (d == t_bin)
                keep = m & (d >= t_bin)
                pos = tl.atomic_add(ctr_ptr + 1 + eq.to(tl.int32), ones,
                                    mask=keep, sem="relaxed", scope="cta")
                tl.store(tl.where(eq, sidx_ptr + pos, sel_ptr + pos),
                         idx.to(tl.uint16), mask=keep)
        else:
            # Without staged digits, classification rereads the scores from global memory.
            for t in tl.range(0, n_tiles):
                idx = t * BLOCK + lane
                m = idx < length
                x = tl.load(row_score + idx, mask=m, other=0.0)
                key = _okey(x)
                d = (tl.where(m, key, 0) >> SHIFT0) & (BINS - 1)
                eq = m & (d == t_bin)
                keep = m & (d >= t_bin)
                pos = tl.atomic_add(ctr_ptr + 1 + eq.to(tl.int32), ones,
                                    mask=keep, sem="relaxed", scope="cta")
                tl.store(tl.where(eq, sidx_ptr + pos, sel_ptr + pos),
                         idx.to(tl.uint16), mask=keep)
        tl.debug_barrier()

        # ---------------- emit the selected set (dense positions) -----------
        # count_above is the exact population of d > t_bin, i.e. exactly the
        # number of slots pass 2 filled, so slots [0, count_above) are all
        # written and every output position is used once.
        plane = tl.arange(0, CAPP)
        live_ab = plane < count_above
        idx_a = tl.load(sel_ptr + plane, mask=live_ab, other=0).to(tl.int32)
        _emit(row_out, plane, idx_a, live_ab, off, table_base,
              HAS_PT, HAS_OFF, POOL, POOL_PAD, DIG)

        # ---------------- exact radix refine over the staged candidates -----
        clane = tl.arange(0, CAP)
        live = clane < n_cand
        cones = tl.full([CAP], 1, tl.int32)
        idx_b = tl.load(sidx_ptr + clane, mask=live, other=0).to(tl.int32)
        # Gather candidate keys by index to avoid storing every key during classification.
        key_b = _okey(tl.load(row_score + idx_b, mask=live, other=0.0))

        # Refine the remaining bits in two rounds; use the narrower scan first
        # since the second round is needed only for an overfull sub-bin.
        r0l = tl.arange(0, R0N)
        # seed the prefix with the shared high bits: round 1 compares
        # `key >> 11` against `pref >> 11`, so without them the active set
        # would be empty and the cutoff would degenerate to a prefix.
        pref = t_bin.to(tl.uint32) << SHIFT0
        remain = remain0
        # Use an exclusive prefix to locate the cutoff sub-bin.
        d0 = (key_b >> R0S) & (R0N - 1)
        tl.store(hist_ptr + r0l, 0)
        tl.debug_barrier()
        tl.atomic_add(hist_ptr + d0, cones, mask=live,
                      sem="relaxed", scope="cta")
        tl.debug_barrier()
        cnt0 = tl.atomic_add(hist_ptr + r0l, tl.zeros([R0N], tl.int32),
                             sem="relaxed", scope="cta")
        pre0 = tl.cumsum(cnt0, axis=0) - cnt0          # count of elements < b
        tb = tl.max(tl.where(pre0 <= n_cand - remain, r0l, -1))
        # Both counts over the [CAP] candidate block, packed into one
        # reduction (see the coarse select): counting per bin would be two
        # more 512-lane reductions for the same two numbers.
        pack = tl.sum(tl.where(live, (d0 > tb).to(tl.int32)
                               | ((d0 == tb).to(tl.int32) << 16), 0))
        n_eq = pack >> 16
        remain -= pack & 0xFFFF
        pref = pref | (tb.to(tl.uint32) << R0S)
        # ---- round 1: bits 10:0, only when the sub-bin overfills -----------
        # remain == n_eq means every element of the round-0 sub-bin is
        # admitted, so the low 11 bits never have to be ordered and the
        # cutoff is the sub-bin prefix itself (93% of rows at the GLM
        # prefill shape, 100% of the decode ones).
        full = remain == n_eq
        # One slot left in the cutoff sub-bin: the largest active key IS the
        # exact cutoff, so a single [CAP] max replaces the whole round-1
        # histogram (the firing row's remain is often 1).
        if (full == 0) & (remain == 1):
            actm = live & ((key_b >> R0S) == (pref >> R0S))
            pref = tl.max(tl.where(actm, key_b, 0))
        # With two entries left, two max reductions are exact as well. If the
        # maximum occurs twice, it is the cutoff; otherwise the second
        # distinct maximum is the cutoff.
        if (full == 0) & (remain == 2):
            act2 = live & ((key_b >> R0S) == (pref >> R0S))
            max1 = tl.max(tl.where(act2, key_b, 0))
            nmax1 = tl.sum((act2 & (key_b == max1)).to(tl.int32))
            max2 = tl.max(tl.where(act2 & (key_b < max1), key_b, 0))
            pref = tl.where(nmax1 >= 2, max1, max2)
            remain -= tl.where(nmax1 >= 2, 0, 1)
        if (full == 0) & (remain > 2):
            # the active set must share every already-fixed bit, i.e. bits
            # >= 11. A wider window would let in the neighbouring digit and
            # move the cutoff up by one rank block.
            act = live & ((key_b >> R0S) == (pref >> R0S))
            # 11 bits -> the full BINS width; unlike round 0 this one is
            # skipped for almost every row, so its width is not worth a
            # dispatch of its own.
            rl1 = tl.arange(0, R1N)
            tl.debug_barrier()
            tl.store(hist_ptr + rl1, 0)
            tl.debug_barrier()
            tl.atomic_add(hist_ptr + (key_b & (R1N - 1)), cones, mask=act,
                          sem="relaxed", scope="cta")
            tl.debug_barrier()
            cnt1 = tl.atomic_add(hist_ptr + rl1, tl.zeros([R1N], tl.int32),
                                 sem="relaxed", scope="cta")
            pre1 = tl.cumsum(cnt1, axis=0) - cnt1
            tot = tl.sum(cnt1)
            # largest b with count(d >= b) >= remain <=> pre(b) <= tot - remain
            tb1 = tl.max(tl.where(pre1 <= tot - remain, rl1, -1))
            remain -= tl.sum(tl.where(rl1 > tb1, cnt1, 0))
            pref = pref | tb1.to(tl.uint32)
            # REQUIRED before the next histogram clear: without it a fast
            # warp clears bins a slow warp is still reading back, and the
            # row silently loses selected groups.
            tl.debug_barrier()

        cut_key = pref  # bits 31:0: shared high bits | refined low 21 bits
        # skipped round 1: the whole sub-bin is in, so admit ties with it and
        # leave the tie budget at zero
        tie_budget = tl.where(full, 0, remain)

        # ---------------- emit the staged candidates ------------------------
        # ctr[0] now only numbers the candidates (it starts at zero, the
        # selected set no longer draws from it); ctr[3] rations the ties.
        # When round 1 was skipped the sub-bin's members are distinct keys that
        # are all admitted, so `key >= cut_key` (not `>`) is the right test.
        sel = live & ((key_b > cut_key) | ((key_b == cut_key) & full))
        tie = live & (key_b == cut_key) & (full == 0)
        tpos = tl.atomic_add(ctr_ptr + 3 + tl.zeros([CAP], tl.int32), cones,
                             mask=tie, sem="relaxed", scope="cta")
        tie_ok = tie & (tpos < tie_budget)
        # Strict winners and accepted ties share one counter because output order is unspecified.
        take = sel | tie_ok
        pos = tl.atomic_add(ctr_ptr + tl.zeros([CAP], tl.int32), cones,
                            mask=take, sem="relaxed", scope="cta")
        _emit(row_out, count_above + pos, idx_b, take, off, table_base,
              HAS_PT, HAS_OFF, POOL, POOL_PAD, DIG)
    else:
        # ---------------- overflow fallback: exact full-row rescan ----------
        # (no tl.cumsum here: two scans with differing layouts in one loop
        #  break ConvertTritonGPUToLLVM on this backend; smem atomics are also
        #  the cheaper way to place output positions anyway)
        if SAMP > 0:
            # Sampling leaves no exact histogram. Clear the bins and rebuild them before the rescan.
            for c in tl.range(0, tl.cdiv(BINS, BLOCK)):
                bins_off = c * BLOCK + lane
                tl.store(hist_ptr + bins_off, 0, mask=bins_off < BINS)
            tl.debug_barrier()
            for t in tl.range(0, n_tiles):
                idx = (n_tiles - 1 - t) * BLOCK + lane
                m = idx < length
                x = tl.load(row_score + idx, mask=m, other=0.0)
                d = (tl.where(m, _okey(x), 0) >> SHIFT0) & (BINS - 1)
                tl.atomic_add(hist_ptr + d, ones, mask=m, sem="relaxed",
                              scope="cta")
            tl.debug_barrier()
            if HISTN == BINS:
                hcnt_l = s_hist.load()
            else:
                hcnt_l = tl.atomic_add(hist_ptr + hbins,
                                       tl.zeros([BINS], tl.int32),
                                       sem="relaxed", scope="cta")
            pre_l = tl.cumsum(hcnt_l, axis=0) - hcnt_l
            t_l = tl.max(tl.where(pre_l <= length - group_topk, hbins, -1))
            pack_l = tl.sum(tl.where(hbins > t_l, hcnt_l, 0)
                            | (tl.minimum(tl.where(hbins == t_l, hcnt_l, 0),
                                          0x7FFF) << 16))
            rem_l = group_topk - (pack_l & 0xFFFF)
        else:
            t_l = t_bin
            rem_l = remain0
        cut_key, count_gt, remain = _rescan_refine(
            row_score, length, n_tiles, t_l, rem_l, SHIFT0, BLOCK,
                BINS)

        for t in tl.range(0, n_tiles):
            idx = t * BLOCK + lane
            m = idx < length
            x = tl.load(row_score + idx, mask=m, other=float("-inf"))
            key = _okey(x)
            d = (tl.where(m, key, 0) >> SHIFT0) & (BINS - 1)
            in_bin = (d == t_l) & m
            above = ((d > t_l) & m) | (in_bin & (key > cut_key))
            tie = in_bin & (key == cut_key)
            pos_a = tl.atomic_add(ctr_ptr + tl.zeros([BLOCK], tl.int32), ones,
                                  mask=above, sem="relaxed", scope="cta")
            _emit_one(row_out, pos_a, idx, above, off, table_base,
                      HAS_PT, HAS_OFF, POOL)
            tpos = tl.atomic_add(ctr_ptr + 3 + tl.zeros([BLOCK], tl.int32),
                                 ones, mask=tie, sem="relaxed", scope="cta")
            tie_ok = tie & (tpos < remain)
            pos_t = tl.atomic_add(ctr_ptr + tl.zeros([BLOCK], tl.int32), ones,
                                  mask=tie_ok, sem="relaxed", scope="cta")
            _emit_one(row_out, pos_t, idx, tie_ok, off, table_base,
                      HAS_PT, HAS_OFF, POOL)

    # ---------------- tail + padding ---------------------------------------
    if HAS_TAIL:
        s = tl.arange(0, POOL_PAD)
        col = token_topk + s
        mtail = s < tail_n
        raw_tail = length * POOL + s
        if HAS_PT:
            val = tl.load(table_base + raw_tail, mask=mtail, other=-1)
        elif HAS_OFF:
            val = raw_tail + off
        else:
            val = raw_tail
        tl.store(row_out + col, val, mask=mtail)
        # columns [token_topk + tail_n, out_cols) must be -1; out_cols is
        # token_topk + POOL - 1, so never write past s == POOL - 1.
        pad = (s >= tail_n) & (s < POOL - 1)
        tl.store(row_out + col, tl.full((POOL_PAD,), -1, tl.int32), mask=pad)


# Split wide rows across CTAs when a small batch cannot fill the device.
# Compute per-segment histograms, merge them per row, classify each segment,
# then refine and emit per row. Kernel boundaries synchronize the stages.


@triton.jit
def _split_pre_kernel(score_ptr, lengths_ptr, starts_ptr, meta_ptr,
                      width, group_topk,
                      HAS_STARTS: tl.constexpr, BINS: tl.constexpr,
                      SHIFT0: tl.constexpr, BLOCK: tl.constexpr):
    """One CTA per row: full-row histogram + threshold, straight into meta.

    This is the fused form of K1+K2 for rows that are not wide enough for the
    per-segment histogram to pay (W=8192): it avoids the global histogram
    round-trip.  Rows with length <= group_topk are left to K4's identity path
    and get no meta entry.
    """
    row = tl.program_id(0)
    length = tl.load(lengths_ptr + row)
    if length <= group_topk:
        return
    start = tl.load(starts_ptr + row) if HAS_STARTS else 0
    row_score = score_ptr + row.to(tl.int64) * width + start.to(tl.int64)
    lane = tl.arange(0, BLOCK)
    ones = tl.full([BLOCK], 1, tl.int32)
    hbins = tl.arange(0, BINS)
    s_hist = tle.gpu.alloc([BINS], dtype=tl.int32, layout=None,
                           scope=tle.gpu.smem, nv_mma_shared_layout=False)
    hist_ptr = tle.gpu.local_ptr(s_hist, (0,))
    for c in tl.range(0, tl.cdiv(BINS, BLOCK)):
        bo = c * BLOCK + lane
        tl.store(hist_ptr + bo, 0, mask=bo < BINS)
    tl.debug_barrier()
    n_tiles = tl.cdiv(length, BLOCK)
    for t in tl.range(0, n_tiles):
        idx = (n_tiles - 1 - t) * BLOCK + lane
        m = idx < length
        x = tl.load(row_score + idx, mask=m, other=0.0)
        d = (tl.where(m, _okey(x), 0) >> SHIFT0) & (BINS - 1)
        tl.atomic_add(hist_ptr + d, ones, mask=m, sem="relaxed", scope="cta")
    tl.debug_barrier()
    hcnt = s_hist.load()
    pre = tl.cumsum(hcnt, axis=0) - hcnt
    t_bin = tl.max(tl.where(pre <= length - group_topk, hbins, -1))
    pack = tl.sum(tl.where(hbins > t_bin, hcnt, 0)
                  | (tl.minimum(tl.where(hbins == t_bin, hcnt, 0),
                                0x7FFF) << 16))
    tl.store(meta_ptr + row.to(tl.int64) * 5 + 0, t_bin)
    tl.store(meta_ptr + row.to(tl.int64) * 5 + 1, pack & 0xFFFF)
    tl.store(meta_ptr + row.to(tl.int64) * 5 + 2, pack >> 16)
    tl.store(meta_ptr + row.to(tl.int64) * 5 + 3, 0)
    tl.store(meta_ptr + row.to(tl.int64) * 5 + 4, 0)


@triton.jit
def _split_hist_kernel(score_ptr, lengths_ptr, starts_ptr, phist_ptr,
                       width,
                       NSEG: tl.constexpr, HAS_STARTS: tl.constexpr,
                       BINS: tl.constexpr, SHIFT0: tl.constexpr,
                       BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // NSEG
    seg = pid % NSEG
    length = tl.load(lengths_ptr + row)
    start = tl.load(starts_ptr + row) if HAS_STARTS else 0
    row_score = score_ptr + row.to(tl.int64) * width + start.to(tl.int64)
    chunk = tl.cdiv(length, NSEG)
    lo = seg * chunk
    hi = tl.minimum(lo + chunk, length)

    lane = tl.arange(0, BLOCK)
    ones = tl.full([BLOCK], 1, tl.int32)
    hbins = tl.arange(0, BINS)
    s_hist = tle.gpu.alloc([BINS], dtype=tl.int32, layout=None,
                           scope=tle.gpu.smem, nv_mma_shared_layout=False)
    hist_ptr = tle.gpu.local_ptr(s_hist, (0,))
    for c in tl.range(0, tl.cdiv(BINS, BLOCK)):
        bo = c * BLOCK + lane
        tl.store(hist_ptr + bo, 0, mask=bo < BINS)
    tl.debug_barrier()

    n_tiles = tl.cdiv(hi - lo, BLOCK)
    for t in tl.range(0, n_tiles):
        idx = lo + t * BLOCK + lane
        m = idx < hi
        x = tl.load(row_score + idx, mask=m, other=0.0)
        d = (tl.where(m, _okey(x), 0) >> SHIFT0) & (BINS - 1)
        tl.atomic_add(hist_ptr + d, ones, mask=m, sem="relaxed", scope="cta")
    tl.debug_barrier()
    hcnt = s_hist.load()
    tl.store(phist_ptr + pid.to(tl.int64) * BINS + hbins, hcnt)


@triton.jit
def _split_merge_kernel(phist_ptr, lengths_ptr, meta_ptr,
                        group_topk,
                        NSEG: tl.constexpr, BINS: tl.constexpr):
    row = tl.program_id(0)
    length = tl.load(lengths_ptr + row)
    hbins = tl.arange(0, BINS)
    hcnt = tl.zeros([BINS], tl.int32)
    for s in tl.static_range(NSEG):
        hcnt += tl.load(phist_ptr + (row * NSEG + s).to(tl.int64) * BINS
                        + hbins)
    pre = tl.cumsum(hcnt, axis=0) - hcnt
    t_bin = tl.max(tl.where(pre <= length - group_topk, hbins, -1))
    # same saturation as the single-CTA path: the tie-bin field must not reach
    # the sign bit, or `n_cand` reads back small and the guard lies.
    pack = tl.sum(tl.where(hbins > t_bin, hcnt, 0)
                  | (tl.minimum(tl.where(hbins == t_bin, hcnt, 0),
                                0x7FFF) << 16))
    tl.store(meta_ptr + row.to(tl.int64) * 5 + 0, t_bin)
    tl.store(meta_ptr + row.to(tl.int64) * 5 + 1, pack & 0xFFFF)
    tl.store(meta_ptr + row.to(tl.int64) * 5 + 2, pack >> 16)
    # K3 hands out slot bases with one global atomic per segment, so the two
    # per-row counters have to start at zero for this call.
    tl.store(meta_ptr + row.to(tl.int64) * 5 + 3, 0)
    tl.store(meta_ptr + row.to(tl.int64) * 5 + 4, 0)


@triton.jit
def _split_classify_kernel(score_ptr, lengths_ptr, starts_ptr, meta_ptr,
                           sel_all_ptr, cand_all_ptr,
                           width,
                           NSEG: tl.constexpr, HAS_STARTS: tl.constexpr,
                           BINS: tl.constexpr, SHIFT0: tl.constexpr,
                           group_topk,
                           CAP: tl.constexpr, CAPP: tl.constexpr,
                           BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // NSEG
    seg = pid % NSEG
    length = tl.load(lengths_ptr + row)
    # Rows shorter than the selection are handled by K4's identity path and
    # never got a meta entry from the pre-pass.
    if length <= group_topk:
        return
    start = tl.load(starts_ptr + row) if HAS_STARTS else 0
    row_score = score_ptr + row.to(tl.int64) * width + start.to(tl.int64)
    t_bin = tl.load(meta_ptr + row.to(tl.int64) * 5 + 0)
    chunk = tl.cdiv(length, NSEG)
    lo = seg * chunk
    hi = tl.minimum(lo + chunk, length)

    lane = tl.arange(0, BLOCK)
    ones = tl.full([BLOCK], 1, tl.int32)
    s_ctr = tle.gpu.alloc([4], dtype=tl.int32, layout=None,
                          scope=tle.gpu.smem, nv_mma_shared_layout=False)
    ctr_ptr = tle.gpu.local_ptr(s_ctr, (0,))
    s_sel = tle.gpu.alloc([CAPP], dtype=tl.uint16, layout=None,
                          scope=tle.gpu.smem, nv_mma_shared_layout=False)
    sel_ptr = tle.gpu.local_ptr(s_sel, (0,))
    s_cand = tle.gpu.alloc([CAP], dtype=tl.uint16, layout=None,
                           scope=tle.gpu.smem, nv_mma_shared_layout=False)
    cand_ptr = tle.gpu.local_ptr(s_cand, (0,))
    tl.store(ctr_ptr + tl.arange(0, 4), 0)
    tl.debug_barrier()

    n_tiles = tl.cdiv(hi - lo, BLOCK)
    for t in tl.range(0, n_tiles):
        idx = lo + t * BLOCK + lane
        m = idx < hi
        x = tl.load(row_score + idx, mask=m, other=0.0)
        key = _okey(x)
        d = (tl.where(m, key, 0) >> SHIFT0) & (BINS - 1)
        eq = m & (d == t_bin)
        keep = m & (d >= t_bin)
        pos = tl.atomic_add(ctr_ptr + 1 + eq.to(tl.int32), ones,
                            mask=keep, sem="relaxed", scope="cta")
        tl.store(tl.where(eq, cand_ptr + pos, sel_ptr + pos),
                 idx.to(tl.uint16), mask=keep & (pos < tl.where(eq, CAP, CAPP)))
    tl.debug_barrier()

    # Read the two counters with a BLOCK-wide masked atomic (a narrow smem
    # access does not lower on this backend) and pack them in one reduction.
    # A plain load is not usable here: the backend does not model the relaxed
    # smem atomics as writes, so it would be hoisted (the histogram bug).
    cvals = tl.atomic_add(ctr_ptr + lane, tl.zeros([BLOCK], tl.int32),
                          mask=lane < 4, sem="relaxed", scope="cta")
    packed_cnt = tl.sum(tl.where(lane == 1, cvals, 0)
                        | (tl.where(lane == 2, cvals, 0) << 16))
    sel_cnt = packed_cnt & 0xFFFF
    cand_cnt = packed_cnt >> 16
    # One global atomic per segment reserves this segment's slice of the
    # row's concatenated list; the per-row counter was zeroed by K2.
    base_s = tl.atomic_add(meta_ptr + row.to(tl.int64) * 5 + 3, sel_cnt)
    base_c = tl.atomic_add(meta_ptr + row.to(tl.int64) * 5 + 4, cand_cnt)
    lp = tl.arange(0, CAPP)
    lv = tl.load(sel_ptr + lp, mask=lp < sel_cnt, other=0).to(tl.int32)
    tl.store(sel_all_ptr + row.to(tl.int64) * CAPP + base_s + lp, lv,
             mask=lp < sel_cnt)
    cp = tl.arange(0, CAP)
    cv = tl.load(cand_ptr + cp, mask=cp < cand_cnt, other=0).to(tl.int32)
    tl.store(cand_all_ptr + row.to(tl.int64) * CAP + base_c + cp, cv,
             mask=(cp < cand_cnt) & (base_c + cp < CAP))


@triton.jit
def _split_finish_kernel(score_ptr, lengths_ptr, out_ptr, page_table_ptr,
                         offset_ptr, seq_ptr, trow_ptr, starts_ptr,
                         meta_ptr, sel_all_ptr, cand_all_ptr,
                         width, out_cols, table_width, token_topk,
                         group_topk,
                         NSEG: tl.constexpr, POOL: tl.constexpr,
                         POOL_PAD: tl.constexpr, HAS_PT: tl.constexpr,
                         HAS_OFF: tl.constexpr, HAS_TAIL: tl.constexpr,
                         HAS_STARTS: tl.constexpr, HAS_TROW: tl.constexpr,
                         BINS: tl.constexpr, SHIFT0: tl.constexpr,
                         HISTN: tl.constexpr,
                         R0S: tl.constexpr, R0N: tl.constexpr,
                         R1N: tl.constexpr,
                         CAP: tl.constexpr, CAPP: tl.constexpr,
                         BLOCK: tl.constexpr, ETILE: tl.constexpr):
    row = tl.program_id(0)
    length = tl.load(lengths_ptr + row)
    start = tl.load(starts_ptr + row) if HAS_STARTS else 0
    off = tl.load(offset_ptr + row) if HAS_OFF else 0
    tail_n = tl.load(seq_ptr + row) % POOL if HAS_TAIL else 0
    row_score = score_ptr + row.to(tl.int64) * width + start.to(tl.int64)
    row_out = out_ptr + row.to(tl.int64) * out_cols
    table_base = (
        page_table_ptr
        + (tl.load(trow_ptr + row) if HAS_TROW else row).to(tl.int64)
        * table_width
    )
    lane = tl.arange(0, BLOCK)
    ones = tl.full([BLOCK], 1, tl.int32)

    # ---------------- early path: length <= group_topk (identity) -----------
    if length <= group_topk:
        limit = length * POOL + tail_n
        for c0 in range(0, out_cols, BLOCK):
            col = c0 + lane
            m = col < out_cols
            live = col < limit
            if HAS_PT:
                val = tl.load(table_base + col, mask=live, other=-1)
            elif HAS_OFF:
                val = col + off
            else:
                val = col
            val = tl.where(live, val, -1)
            tl.store(row_out + col, val, mask=m)
        return

    t_bin = tl.load(meta_ptr + row.to(tl.int64) * 5 + 0)
    count_above = tl.load(meta_ptr + row.to(tl.int64) * 5 + 1)
    n_cand = tl.load(meta_ptr + row.to(tl.int64) * 5 + 2)
    remain0 = group_topk - count_above

    s_hist = tle.gpu.alloc([HISTN], dtype=tl.int32, layout=None,
                           scope=tle.gpu.smem, nv_mma_shared_layout=False)
    hist_ptr = tle.gpu.local_ptr(s_hist, (0,))
    s_ctr = tle.gpu.alloc([4], dtype=tl.int32, layout=None,
                          scope=tle.gpu.smem, nv_mma_shared_layout=False)
    ctr_ptr = tle.gpu.local_ptr(s_ctr, (0,))
    tl.store(ctr_ptr + tl.arange(0, 4), 0)
    tl.debug_barrier()

    if n_cand <= CAP:
        # ---------------- emit the selected set -----------------------------
        plane = tl.arange(0, CAPP)
        live_ab = plane < count_above
        idx_a = tl.load(sel_all_ptr + row.to(tl.int64) * CAPP + plane,
                        mask=live_ab, other=0).to(tl.int32)
        _emit(row_out, plane, idx_a, live_ab, off, table_base,
              HAS_PT, HAS_OFF, POOL, POOL_PAD, ETILE)

        # ---------------- exact radix refine over the candidates ------------
        clane = tl.arange(0, CAP)
        live = clane < n_cand
        cones = tl.full([CAP], 1, tl.int32)
        idx_b = tl.load(cand_all_ptr + row.to(tl.int64) * CAP + clane,
                        mask=live, other=0).to(tl.int32)
        key_b = _okey(tl.load(row_score + idx_b, mask=live, other=0.0))

        r0l = tl.arange(0, R0N)
        pref = t_bin.to(tl.uint32) << SHIFT0
        remain = remain0
        d0 = (key_b >> R0S) & (R0N - 1)
        tl.store(hist_ptr + r0l, 0)
        tl.debug_barrier()
        tl.atomic_add(hist_ptr + d0, cones, mask=live,
                      sem="relaxed", scope="cta")
        tl.debug_barrier()
        cnt0 = tl.atomic_add(hist_ptr + r0l, tl.zeros([R0N], tl.int32),
                             sem="relaxed", scope="cta")
        pre0 = tl.cumsum(cnt0, axis=0) - cnt0
        tb = tl.max(tl.where(pre0 <= n_cand - remain, r0l, -1))
        packr = tl.sum(tl.where(live, (d0 > tb).to(tl.int32)
                                | ((d0 == tb).to(tl.int32) << 16), 0))
        n_eq = packr >> 16
        remain -= packr & 0xFFFF
        pref = pref | (tb.to(tl.uint32) << R0S)
        full = remain == n_eq
        # One slot left in the cutoff sub-bin: the largest active key IS the
        # exact cutoff, so a single [CAP] max replaces the whole round-1
        # histogram (the firing row's remain is often 1).
        if (full == 0) & (remain == 1):
            actm = live & ((key_b >> R0S) == (pref >> R0S))
            pref = tl.max(tl.where(actm, key_b, 0))
        # With two entries left, two max reductions are exact as well. If the
        # maximum occurs twice, it is the cutoff; otherwise the second
        # distinct maximum is the cutoff.
        if (full == 0) & (remain == 2):
            act2 = live & ((key_b >> R0S) == (pref >> R0S))
            max1 = tl.max(tl.where(act2, key_b, 0))
            nmax1 = tl.sum((act2 & (key_b == max1)).to(tl.int32))
            max2 = tl.max(tl.where(act2 & (key_b < max1), key_b, 0))
            pref = tl.where(nmax1 >= 2, max1, max2)
            remain -= tl.where(nmax1 >= 2, 0, 1)
        if (full == 0) & (remain > 2):
            act = live & ((key_b >> R0S) == (pref >> R0S))
            rl1 = tl.arange(0, R1N)
            tl.debug_barrier()
            tl.store(hist_ptr + rl1, 0)
            tl.debug_barrier()
            tl.atomic_add(hist_ptr + (key_b & (R1N - 1)), cones, mask=act,
                          sem="relaxed", scope="cta")
            tl.debug_barrier()
            cnt1 = tl.atomic_add(hist_ptr + rl1, tl.zeros([R1N], tl.int32),
                                 sem="relaxed", scope="cta")
            pre1 = tl.cumsum(cnt1, axis=0) - cnt1
            tot = tl.sum(cnt1)
            tb1 = tl.max(tl.where(pre1 <= tot - remain, rl1, -1))
            remain -= tl.sum(tl.where(rl1 > tb1, cnt1, 0))
            pref = pref | tb1.to(tl.uint32)
            tl.debug_barrier()
        cut_key = pref
        tie_budget = tl.where(full, 0, remain)

        sel = live & ((key_b > cut_key) | ((key_b == cut_key) & full))
        tie = live & (key_b == cut_key) & (full == 0)
        tpos = tl.atomic_add(ctr_ptr + 3 + tl.zeros([CAP], tl.int32), cones,
                             mask=tie, sem="relaxed", scope="cta")
        tie_ok = tie & (tpos < tie_budget)
        take = sel | tie_ok
        pos = tl.atomic_add(ctr_ptr + tl.zeros([CAP], tl.int32), cones,
                            mask=take, sem="relaxed", scope="cta")
        _emit(row_out, count_above + pos, idx_b, take, off, table_base,
              HAS_PT, HAS_OFF, POOL, POOL_PAD, ETILE)
    else:
        # ---------------- overflow fallback: exact full-row rescan ----------
        n_tiles = tl.cdiv(length, BLOCK)
        cut_key, count_gt, remain = _rescan_refine(
            row_score, length, n_tiles, t_bin, remain0, SHIFT0, BLOCK, BINS)
        for t in tl.range(0, n_tiles):
            idx = t * BLOCK + lane
            m = idx < length
            x = tl.load(row_score + idx, mask=m, other=float("-inf"))
            key = _okey(x)
            d = (tl.where(m, key, 0) >> SHIFT0) & (BINS - 1)
            in_bin = (d == t_bin) & m
            above = ((d > t_bin) & m) | (in_bin & (key > cut_key))
            tie = in_bin & (key == cut_key)
            pos_a = tl.atomic_add(ctr_ptr + tl.zeros([BLOCK], tl.int32), ones,
                                  mask=above, sem="relaxed", scope="cta")
            _emit_one(row_out, pos_a, idx, above, off, table_base,
                      HAS_PT, HAS_OFF, POOL)
            tpos = tl.atomic_add(ctr_ptr + 3 + tl.zeros([BLOCK], tl.int32),
                                 ones, mask=tie, sem="relaxed", scope="cta")
            tie_ok = tie & (tpos < remain)
            pos_t = tl.atomic_add(ctr_ptr + tl.zeros([BLOCK], tl.int32), ones,
                                  mask=tie_ok, sem="relaxed", scope="cta")
            _emit_one(row_out, pos_t, idx, tie_ok, off, table_base,
                      HAS_PT, HAS_OFF, POOL)

    # ---------------- tail + padding ---------------------------------------
    if HAS_TAIL:
        s = tl.arange(0, POOL_PAD)
        col = token_topk + s
        mtail = s < tail_n
        raw_tail = length * POOL + s
        if HAS_PT:
            val = tl.load(table_base + raw_tail, mask=mtail, other=-1)
        elif HAS_OFF:
            val = raw_tail + off
        else:
            val = raw_tail
        tl.store(row_out + col, val, mask=mtail)
        pad = (s >= tail_n) & (s < POOL - 1)
        tl.store(row_out + col, tl.full((POOL_PAD,), -1, tl.int32), mask=pad)


# ---------------------------------------------------------------------------
# host wrapper
# ---------------------------------------------------------------------------


# C500 AP count: one wave of one program per AP. Above this the tiled path is
# better off keeping two CTAs resident per AP.
ONE_WAVE = 104


def _next_pow2(v: int) -> int:
    p = 1
    while p < v:
        p *= 2
    return p


# Cache the compiled kernel to avoid rebinding launch arguments on repeat calls.
# The key includes all specialization and launch options except the eight data
# pointers. Reuse requires the same 16-byte pointer alignment as compilation.
_LAUNCH_CACHE: dict = {}
_TENSOR_ARGS = ("score_ptr", "lengths_ptr", "out_ptr", "page_table_ptr",
                "offset_ptr", "starts_ptr", "seq_ptr", "trow_ptr")
_DIST_LITE = None

# Scratch for the split path, keyed by (device, batch, NSEG, group_topk, cap,
# capp).  Reused across calls: the benchmark captures the wrapper into a CUDA
# graph after warmup, and an allocation during capture would be unsafe.
_SPLIT_CACHE: dict = {}


def _split_topk(score, lengths, output, pool_size, page_table,
                topk_indices_offset, row_starts, seq_lens,
                page_table_row_index, width, out_cols, table_width,
                token_topk, group_topk, nseg, block, cap, capp,
                r0s, r0n, r1n, pre_pass=0) -> None:
    """One row across `nseg` CTAs: partial hist -> merge -> classify -> finish."""
    batch = score.shape[0]
    dev = score.device
    key = (dev.index if dev.index is not None else -1, batch, nseg,
           group_topk, cap, capp, pre_pass)
    ent = _SPLIT_CACHE.get(key)
    if ent is None:
        n = batch * nseg
        ent = (
            None if pre_pass else
            torch.empty((n, 2048), dtype=torch.int32, device=dev),
            torch.empty((batch, 5), dtype=torch.int32, device=dev),
            torch.empty((batch, capp), dtype=torch.int32, device=dev),
            torch.empty((batch, cap), dtype=torch.int32, device=dev),
        )
        _SPLIT_CACHE[key] = ent
    phist, meta, sell, candl = ent
    so = row_starts if row_starts is not None else lengths
    po = page_table if page_table is not None else score
    oo = topk_indices_offset if topk_indices_offset is not None else lengths
    qo = seq_lens if seq_lens is not None else lengths
    to = page_table_row_index if page_table_row_index is not None else lengths

    if pre_pass:
        _split_pre_kernel[(batch,)](
            score, lengths, so, meta, width, group_topk,
            HAS_STARTS=row_starts is not None, BINS=2048, SHIFT0=21,
            BLOCK=block, num_warps=8)
    else:
        _split_hist_kernel[(batch * nseg,)](
            score, lengths, so, phist, width,
            NSEG=nseg, HAS_STARTS=row_starts is not None, BINS=2048,
            SHIFT0=21, BLOCK=block, num_warps=8)
        _split_merge_kernel[(batch,)](
            phist, lengths, meta, group_topk,
            NSEG=nseg, BINS=2048, num_warps=8)
    _split_classify_kernel[(batch * nseg,)](
        score, lengths, so, meta, sell, candl, width,
        NSEG=nseg, HAS_STARTS=row_starts is not None, BINS=2048, SHIFT0=21,
        group_topk=group_topk, CAP=cap, CAPP=capp, BLOCK=block,
        num_warps=8)
    _split_finish_kernel[(batch,)](
        score, lengths, output, po, oo, qo, to, so,
        meta, sell, candl,
        width, out_cols, table_width, token_topk, group_topk,
        NSEG=nseg, POOL=pool_size, POOL_PAD=_next_pow2(pool_size),
        HAS_PT=page_table is not None, HAS_OFF=topk_indices_offset is not None,
        HAS_TAIL=seq_lens is not None, HAS_STARTS=row_starts is not None,
        HAS_TROW=page_table_row_index is not None, BINS=2048, SHIFT0=21,
        HISTN=max(2048, r0n),
        R0S=r0s, R0N=r0n, R1N=r1n,
        CAP=cap, CAPP=capp, BLOCK=block, ETILE=(1 if batch <= 2 else 0),
        num_warps=8)


def _dist_lite() -> bool:
    """True when the JIT path would pass distributed-runtime launch args."""
    global _DIST_LITE
    if _DIST_LITE is None:
        try:
            from triton.runtime._distributed import DistributedRtContext
            _DIST_LITE = bool(DistributedRtContext().is_lite_mode)
        except Exception:  # noqa: BLE001 - unknown -> never take the fast path
            _DIST_LITE = True
    return _DIST_LITE


def _hooks_idle() -> bool:
    """True when no launch hook would observe the launch.

    The hooks are `HookChain` objects, not None, once any tool has asked for
    them; an empty chain does nothing, so it counts as idle and the direct
    launch can skip building the launch metadata the JIT path would build.
    """
    for hook in (knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook):
        if hook is None:
            continue
        calls = getattr(hook, "calls", True)
        if calls:
            return False
    return True


def _direct_launch(key, tensors, grid0) -> bool:
    """Re-launch the cached kernel for `key`; False means "use the JIT path"."""
    ent = _LAUNCH_CACHE.get(key)
    if ent is None or _DIST_LITE:
        return False
    if not _hooks_idle():
        return False
    run, fn, pk, tpl, slot, get_stream, dev = ent
    ptr = 0
    for t in tensors:
        ptr |= t.data_ptr()
    if ptr & 15:  # alignment specialization of the stored binary no longer holds
        return False
    args = list(tpl)
    for i, t in zip(slot, tensors):
        args[i] = t
    run(grid0, 1, 1, get_stream(dev), fn, pk, None, None, None, *args)
    return True


# Cache bound arguments by shape and flags to skip host dispatch on repeat calls.
_FAST_LAUNCH: dict = {}


def _fast_key(score, lengths, output, pool_size, page_table, topk_indices_offset,
              row_starts, seq_lens, page_table_row_index, block, bins, shift0,
              cap, num_warps, num_stages):
    """Match tensor metadata and launch options before reusing a binary."""
    tensors = (score, lengths, output, page_table, topk_indices_offset,
               row_starts, seq_lens, page_table_row_index)
    metadata = tuple(None if tensor is None else
                     (tensor.device, tensor.dtype, tuple(tensor.shape), tensor.stride())
                     for tensor in tensors)
    return (metadata, pool_size, block, bins, shift0, cap, num_warps, num_stages)


def _fast_launch(key, score, lengths, output, page_table, topk_indices_offset,
                 row_starts, seq_lens, page_table_row_index) -> bool:
    """Re-launch a cached binary for `key`; False means "run the full path"."""
    ent = _FAST_LAUNCH.get(key)
    if ent is None or not _hooks_idle() or _dist_lite():
        return False
    run, fn, pk, args, quick, slot, get_stream, dev = ent
    po = score if page_table is None else page_table
    oo = lengths if topk_indices_offset is None else topk_indices_offset
    so = lengths if row_starts is None else row_starts
    qo = lengths if seq_lens is None else seq_lens
    to = lengths if page_table_row_index is None else page_table_row_index
    # the cached binary was compiled for 16-byte-aligned pointers
    if ((score.data_ptr() | lengths.data_ptr() | output.data_ptr() | po.data_ptr()
         | oo.data_ptr() | so.data_ptr() | qo.data_ptr() | to.data_ptr()) & 15):
        return False
    if quick:
        args[0:8] = (score, lengths, output, po, oo, so, qo, to)
    else:                                   # non-contiguous slots: patch one by one
        args[slot[0]] = score
        args[slot[1]] = lengths
        args[slot[2]] = output
        args[slot[3]] = po
        args[slot[4]] = oo
        args[slot[5]] = so
        args[slot[6]] = qo
        args[slot[7]] = to
    run(score.shape[0], 1, 1, get_stream(dev), fn, pk, None, None, None, *args)
    return True


def _cache_fast_launch(key, kern, kargs, kkw) -> None:
    """Install the lean re-entry for `key` (same binder the JIT path uses)."""
    if kern is None or key in _FAST_LAUNCH or _dist_lite():
        return
    if not _hooks_idle():
        return
    try:
        from triton.runtime import driver
        dev = driver.active.get_current_device()
        binder = kpool_topk_transform_kernel.device_caches[dev][4]
        params = binder(*kargs, **kkw)[0]
        names = list(params)
        slots = tuple(names.index(n) for n in _TENSOR_ARGS)
        # the eight tensor params are the leading arguments -> one slice store
        contiguous_slots = slots == (0, 1, 2, 3, 4, 5, 6, 7)
        args = list(params.values())
        _FAST_LAUNCH[key] = (kern.run, kern.function, kern.packed_metadata, args,
                             contiguous_slots, slots,
                             driver.active.get_current_stream, dev)
    except Exception:  # noqa: BLE001 - an unusable cache is not an error
        return


def _cache_launch(key, kern, kargs, kkw, grid0) -> None:
    """Store the compiled kernel + its bound argument template for `key`."""
    if kern is None or key in _LAUNCH_CACHE or _dist_lite():
        return
    if not _hooks_idle():
        return
    try:
        from triton.runtime import driver
        dev = driver.active.get_current_device()
        binder = kpool_topk_transform_kernel.device_caches[dev][4]
        params = binder(*kargs, **kkw)[0]
        names = list(params)
        slot = tuple(names.index(n) for n in _TENSOR_ARGS)
        tpl = list(params.values())
        if any(tpl[i].data_ptr() & 15 for i in slot):
            return
        _LAUNCH_CACHE[key] = (kern.run, kern.function, kern.packed_metadata,
                              tpl, slot, driver.active.get_current_stream, dev)
    except Exception:  # noqa: BLE001 - an unusable cache is not an error
        return


def fast_kpool_topk_transform_fused(
    score: torch.Tensor,
    lengths: torch.Tensor,
    output: torch.Tensor,
    pool_size: int,
    page_table: torch.Tensor | None = None,
    topk_indices_offset: torch.Tensor | None = None,
    row_starts: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
    page_table_row_index: torch.Tensor | None = None,
    *,
    block: int = 4096,
    bins: int = 2048,
    shift0: int = 21,
    cap: int = 2048,
    num_warps: int = 8,
    num_stages: int = 3,
) -> None:
    """Select pooled groups and write their expanded token indices into output."""
    fkey = _fast_key(score, lengths, output, pool_size, page_table,
                     topk_indices_offset, row_starts, seq_lens,
                     page_table_row_index, block, bins, shift0, cap,
                     num_warps, num_stages)
    if _FAST_LAUNCH and _fast_launch(fkey, score, lengths, output, page_table,
                                     topk_indices_offset, row_starts, seq_lens,
                                     page_table_row_index):
        return

    if score.dtype != torch.float32:
        raise NotImplementedError("score must be float32")
    if score.stride(-1) != 1:
        raise NotImplementedError("score last dim must be contiguous")
    if pool_size < 1:
        raise ValueError("pool_size must be >= 1")

    batch = score.shape[0]
    if batch == 0:
        return

    out_cols = output.shape[1]
    tail_cols = (pool_size - 1) if seq_lens is not None else 0
    token_topk = out_cols - tail_cols
    if token_topk % pool_size:
        raise ValueError("token_topk must be divisible by pool_size")
    group_topk = token_topk // pool_size

    width = score.stride(0)
    # floor at one thread-block: a block narrower than the thread count fails
    # to lower on this backend (same quirk as the narrow smem accesses)
    wide = max(_next_pow2(int(score.shape[1])), 512)
    # Budget shared memory for both candidate lists and the backend's load staging
    # buffer. A wider block helps small grids without a page table; a narrower one
    # leaves room for more resident CTAs or page-table data.
    if ((4096 < wide <= 8192 or wide > 49152) and batch <= ONE_WAVE
            and page_table is None):
        block = 8192
    if wide <= 1024:
        # Short rows fit in registers. Smaller blocks issue fewer inactive lanes.
        block = min(block, 2048)
    if wide <= 1024 or 4096 < wide <= 16384:
        cap = min(cap, 512)
    elif wide > 49152:
        # On wide rows, increase candidate capacity to avoid frequent full-row rescans.
        cap = max(cap, 2048)
    else:
        # A capacity of 1024 keeps two CTAs resident at these intermediate widths.
        cap = min(cap, 1024)
    # Sampling lets a single full pass both count and classify a wide row.
    # The exact counts determine whether the estimated cutoff can be used.
    samp = 0
    if 16384 < wide <= 49152:
        # Use the larger sampled candidate buffer only when enough rows are in flight.
        if batch > ONE_WAVE:
            cap = max(cap, 2048)
            samp = 2
    # A narrower first radix digit keeps the mandatory scan cheap.
    r0bits = 10
    # Exact 16K rows in a single wave benefit from a wider first radix digit.
    if int(score.shape[1]) == 16384 and batch <= ONE_WAVE:
        r0bits = 11
    r0s = shift0 - r0bits
    r0n = 1 << r0bits
    r1n = 1 << r0s
    histn = max(bins, r0n)

    if wide > 4096:
        # Limit pipeline depth when several CTAs share an AP to control register pressure.
        num_stages = min(num_stages, 2)
    SMEM_BUDGET = 65536 - block * 4

    def _fits(c):
        # The two staging lists hold element indices at two bytes each, so the
        # candidate capacity costs c * 2 and the selected set next_pow2(group_topk)
        # * 2. The digit array (when the wrapper decides to keep one) is the
        # wide*2 term.
        return (bins * 4 + 16 + c * 2 + _next_pow2(group_topk) * 2
                + wide * 2) <= SMEM_BUDGET

    # Stage digits only when the entire row fits and the occupancy cost is acceptable.
    dig = 0
    if r0bits < 12 and 1024 < wide <= 16384 and batch <= ONE_WAVE:
        for c in (cap, 1024, 512):
            if c <= cap and _fits(c):
                cap, dig = c, 1
                break
    table_width = page_table.stride(0) if page_table is not None else 0
    po = page_table if page_table is not None else score
    oo = topk_indices_offset if topk_indices_offset is not None else lengths
    so = row_starts if row_starts is not None else lengths
    qo = seq_lens if seq_lens is not None else lengths
    to = page_table_row_index if page_table_row_index is not None else lengths

    # Split wide rows when the grid has too few rows to occupy all APs.
    if batch <= ONE_WAVE and wide >= 16384:
        # Use two segments just below the 16K boundary and three just above it
        # to avoid issuing an extra mostly masked tile.
        if 16125 <= int(score.shape[1]) <= 16384:
            nseg = 2
        elif int(score.shape[1]) == 16385:
            nseg = 3
        else:
            nseg = 16 if batch <= 4 else (4 if wide <= 49152 else 8)
        # One segment should be about one tile: a wider tile leaves half its
        # lanes predicated off, which is issued work on this AP (D16).
        _chunk = (int(score.shape[1]) + nseg - 1) // nseg
        sblock = min(4096, max(512, 1 << (_chunk.bit_length() - 1)))
        _split_topk(score, lengths, output, pool_size, page_table,
                    topk_indices_offset, row_starts, seq_lens,
                    page_table_row_index, width, out_cols, table_width,
                    token_topk, group_topk, nseg, sblock, cap,
                    _next_pow2(group_topk), r0s, r0n, r1n)
        return

    kargs = (score, lengths, output, po, oo, so, qo, to, width, out_cols,
             table_width, token_topk, group_topk)
    # Everything the launch depends on except the eight pointers (see the
    # fast-launch comment above `_direct_launch`).
    lkey = (fkey, score.dtype, lengths.dtype, output.dtype, batch, score.shape[1],
            width, out_cols, table_width, token_topk, group_topk, pool_size,
            page_table is not None, topk_indices_offset is not None,
            seq_lens is not None, row_starts is not None,
            page_table_row_index is not None, block, bins, shift0, cap,
            num_warps, num_stages, samp)
    if _LAUNCH_CACHE and _direct_launch(lkey, kargs[:8], batch):
        return

    kkw = dict(
        POOL=pool_size,
        POOL_PAD=_next_pow2(pool_size),
        HAS_PT=page_table is not None,
        HAS_OFF=topk_indices_offset is not None,
        HAS_TAIL=seq_lens is not None,
        HAS_STARTS=row_starts is not None,
        HAS_TROW=page_table_row_index is not None,
        BINS=bins,
        LOG2_BINS=bins.bit_length() - 1,
        SHIFT0=shift0,
        HISTN=histn,
        R0S=r0s,
        R0N=r0n,
        R1N=r1n,
        BLOCK=block,
        CAP=cap,
        CAPP=_next_pow2(group_topk),
        # Keep short rows in registers. Wider rows would keep too many values live across the scan.
        WIDE=wide if wide <= 1024 else 0,
        # On long rows, keep two-byte digits in shared memory when the histogram,
        # lists and backend staging buffer leave enough space.
        DIG=dig,
        DIGW=wide if dig else 1,
        SAMP=samp,
        # Drop-one fast path: only reachable when a row can hold exactly one
        # group more than it selects, i.e. width <= group_topk + 1.  Gated on
        # the visible width so the extra reductions are not even compiled for
        # the wide bands (they would only add register pressure there).
        DROP1=(1 if (int(score.shape[1]) <= group_topk + 1
                    and seq_lens is None) else 0),
        num_warps=num_warps,
        num_stages=num_stages,
    )
    kern = kpool_topk_transform_kernel[(batch,)](*kargs, **kkw)
    _cache_launch(lkey, kern, kargs, kkw, batch)
    _cache_fast_launch(fkey, kern, kargs, kkw)


dsa_kpool_topk_transform = fast_kpool_topk_transform_fused

