"""
id3 ``fast_topk_transform_fused`` on TLE-Raw -- target shape case
=================================================================

sglang's DSv3.2 top-k select + page-table transform, written as one
per-row streaming raw kernel.  This file is the triton_gcu test-tree port of
``triton_kernel_gcu/kernels/sglang/v0_5_21_fast_topk_transform_fused.py`.

The case ledger is the op_helper one, ported 1:1 (same seeds, same input construction),
so every id3 target shape is covered -- fp32, ``k = 2048``.
The 35 cases are listed in the "case ledger" section below.

The three seq mappings (decode / prefill-bs-1 / prefill-cu) are picked from
(``row_starts is None``, ``prefill_bs``) exactly as the production op does, but
they are resolved **here** (``seq_vec``) rather than inside raw.

Algorithm (see the .tops header for the long version):

    1 pass row sweep (keyify -> ``key >= piv`` -> popc count + scatter the
      column numbers into a VDMEM candidate buffer, in column order)
      |- cnt == k        -> emit_all      (candidate buffer already holds the answer)
      |- k < cnt <= cap  -> emit_cand     (raise u* inside the candidate buffer)
      '- otherwise       -> bisect_row + emit_row_direct (exact fallback)
    n <= k (naive)       -> copy src[0..n) + (-1) tail

Ties: u* is the k-th largest, the first ``need`` columns in ascending column order are taken,
output is ascending by column and mapped through ``src_page_table`` -- bit-identical to the
torch reference below.

The candidate buffer (``cap`` keys + ``cap`` columns + a boundary band, per sub-thread)
is allocated by the Triton side with ``tle.gpu.alloc`` and handed in through
``local_ptr``: the raw region must not declare ``__local__`` arrays, both
start at VDMEM offset 0 and would silently overlap.

Running::

    python 08-fast-topk-transform-fused.py                    # quick validate (14 cases)
    python 08-fast-topk-transform-fused.py --validate         # all 35 cases (CI)
    python 08-fast-topk-transform-fused.py --benchmark        # 23 perf targets + CSV gate
    python 08-fast-topk-transform-fused.py --benchmark --update-baseline
    python 08-fast-topk-transform-fused.py --cases idx1 idx8  # pick cases

Persistent loop location: the *outer* row loop lives **here**, in TLE-Struct
(``for t in tl.range(0, tmax)``); each call carries a **row tile**
(``ROW_TILE`` rows).  The tile layout is row-level: TLE-Raw maps its natural
per-sub-thread slice to rows, so this file never names a warp count, a
sub-thread id, or a per-warp slot.  Stage-1 (``fttf_row_raw_stage1``)
converges the rows and only marks exact-fallback rows; stage-2
(``fttf_row_raw_stage2``) is called unconditionally and repairs them.
Cross-row pivot state and the exact-fallback flag use per-sub-thread pointer
channels (full-view ``local_ptr``).  Raw writes them in its private spill, so
Struct must not read the backing ``state_buf`` / ``flag_buf`` after the call.
"""

import argparse
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
import triton.experimental.tle.language.raw as tle_raw
from triton.experimental.tle.raw import dialect

DEVICE = triton.runtime.driver.active.get_active_torch_device()

_TOPS = Path(__file__).with_name("08-fast-topk-transform-fused.tops")

# ---- operator constants ---------------------------------------------------
TOPK = 2048           # k is the compile-time TOK, as in the id3 production op
DTYPE = torch.float32

# ---- kernel configuration (production defaults) ---------------------------
NPROG = 48            # grid: 2 hardware threads per SIP on 24 SIPs
# Rows per program per persistent step.  This is an algorithmic row-tile width,
# not a warp count: the outer loop below only knows "ROW_TILE rows", while
# TLE-Raw owns the row-ticket -> sub-thread mapping and all per-sub-thread slots.
# Current form is one row per worker; raw rejects any other split via
# `nsub == threadDim.x`, so ROW_TILE also has to be the launch worker count.
ROW_TILE = 4
BIAS = 300000         # key-space margin of the cross-row pivot pipe; it is the
                      # fallback for "BIAS_ELEMS (128) candidates" before spacing
                      # is learned -- raw derives the spacing guess as
                      # bias / BIAS_ELEMS, so keep the two in sync.
SAMPLE_S = tl.constexpr(1024)   # cold-start sample window (cap on the sample size)
CAP = 11 * TOPK // 4  # candidate buffer capacity: tight pivot gives cnt = k + O(100)
BAND = 2048           # boundary band per sub-thread
# The sample is keyified into the *key region* as scratch, and each sub-thread
# owns only CAP slots here. Enforce the real invariant: SAMPLE_S > CAP would run
# past this sub-thread's slice.
assert int(SAMPLE_S) <= CAP, (int(SAMPLE_S), CAP)
# Per-sub-thread slots for the cross-row pipe state; raw reads 4 and self-checks
# `st_d0 >= 4`.  ROW_TILE * STATE  must stay a power of two for
# `tl.arange(0, ROW_TILE * STATE)`.
STATE = 4

# ---- stage graph ---------------------------------------------------------
# The only form: stage-1 does everything and *defers* only the rare
# exact-fallback rows (writes the flag through its pointer channel instead of
# dst); stage-2 is called unconditionally and skips unflagged rows.  The second
# (mostly empty) call
# costs +0.3% -- i.e. free.  The exact fallback is covered by the adversarial
# all-tie case in the ledger (`idx35`), not by test entries in the
# production raw file.

# per-program VDMEM candidate storage: three buffers (key / index / band),
# ROW_TILE * (2*cap + band) * 4B = 208 KiB of payload; with the 2 KiB per-alloc
# alignment the observed `warp_shared_memory_size` is 214 KiB.
# Budget: <= 448 KiB per program still gives 2 programs/SIP (hardware.md 2);
# a *full-view* local_ptr would be charged ~6x (raw-operand-contract 1.2),
# which is why the candidate buffers are handed over as uniform scalar pointers.
_VDMEM_BYTES = ROW_TILE * (2 * CAP + BAND) * 4
assert _VDMEM_BYTES <= 448 * 1024, _VDMEM_BYTES


# ---------------------------------------------------------------------------
# raw regions -- two entries only.  The row -> src-sequence mapping (decode vs
# prefill cu lookup) lives in TLE-Struct.
# ---------------------------------------------------------------------------
def _entry(extern_func_name):
    @dialect(name="tops", file=_TOPS, extern_func_name=extern_func_name, deferred=True)
    def _region(*args, **kwargs):
        ...
    return _region


_E_STAGE1 = _entry("fttf_row_raw_stage1")
_E_STAGE2 = _entry("fttf_row_raw_stage2")


# The raw ABI still calls its last operand `nsub`; this file passes ROW_TILE
# through it only as the raw-side operand/row-slot self-check.  The kernel body
# never names a warp count or a sub-thread id.
@triton.jit
def _fttf_kernel(score, lengths, row_starts, src, dst, cu,
                 batch, stride_score, stride_src,
                 prefill_bs, has_row_starts,
                 K_: tl.constexpr, CAP_: tl.constexpr, NPROG_: tl.constexpr,
                 ROW_TILE_: tl.constexpr, BAND_: tl.constexpr, BIAS_: tl.constexpr,
                 STATE_: tl.constexpr, SEQ_MODE: tl.constexpr,
                 SEQ_STEPS: tl.constexpr):
    pid = tl.program_id(0)

    key_buf = tle.gpu.alloc((ROW_TILE_ * CAP_,), dtype=tl.int32,
                            scope=tle.gpu.smem, nv_mma_shared_layout=False)
    idx_buf = tle.gpu.alloc((ROW_TILE_ * CAP_,), dtype=tl.int32,
                            scope=tle.gpu.smem, nv_mma_shared_layout=False)
    band_buf = tle.gpu.alloc((ROW_TILE_ * BAND_,), dtype=tl.int32,
                             scope=tle.gpu.smem, nv_mma_shared_layout=False)
    key_ptr = tle.gpu.local_ptr(key_buf, (0,))
    idx_ptr = tle.gpu.local_ptr(idx_buf, (0,))
    band_ptr = tle.gpu.local_ptr(band_buf, (0,))
    # Argument order must match FTTF_RAW_SIG in the .tops, literally.  Grid and
    # seq constants are not passed: `cu` / `prefill_bs` are Struct-side
    # knowledge; the final `nsub` operand is only raw's self-check/row-slot
    # count and is fed `ROW_TILE`, not a launch warp property.
    args = [score, src, dst, key_ptr, idx_ptr, band_ptr,
            batch, stride_score, stride_src,
            tl.full([], K_, tl.int32),
            tl.full([], CAP_, tl.int32),
            tl.full([], BAND_, tl.int32),
            tl.full([], BIAS_, tl.int32),
            tl.full([], SAMPLE_S, tl.int32)]

    state_buf = tle.gpu.alloc((ROW_TILE_ * STATE_,), dtype=tl.int32,
                              scope=tle.gpu.smem, nv_mma_shared_layout=False)
    flag_buf = tle.gpu.alloc((ROW_TILE_,), dtype=tl.int32,
                             scope=tle.gpu.smem, nv_mma_shared_layout=False)
    u_buf = tle.gpu.alloc((ROW_TILE_,), dtype=tl.int32,
                          scope=tle.gpu.smem, nv_mma_shared_layout=False)

    state_ptr = tle.gpu.local_ptr(
        state_buf, (tl.arange(0, ROW_TILE_ * STATE_),))
    flag_ptr = tle.gpu.local_ptr(flag_buf, (tl.arange(0, ROW_TILE_),))
    u_ptr = tle.gpu.local_ptr(u_buf, (tl.arange(0, ROW_TILE_),))

    # One row tile per persistent step.  The (ROW_TILE,) rank-1 tile is a
    # row-level value; TLE-Raw receives its natural per-sub-thread slice and
    # decides how those tickets map to its workers.  No warp count, sub-thread
    # id, or per-warp slot is encoded here.
    row_lane = tl.arange(0, ROW_TILE_)
    tmax = (batch + NPROG_ * ROW_TILE_ - 1) // (NPROG_ * ROW_TILE_)
    for t in tl.range(0, tmax, num_stages=1):
        b_vec = (pid + t * NPROG_) * ROW_TILE_ + row_lane
        live = b_vec < batch

        n_vec = tl.load(lengths + b_vec, mask=live, other=1)
        row_start_vec = tl.load(
            row_starts + b_vec, mask=live & (has_row_starts == 1), other=0)
        # ---- row -> src sequence: pure data flow, kept in TLE-Struct ----
        # decode: seq = b; prefill_bs == 1: seq = 0; otherwise the row lives in
        # segment c with cu[c] <= b < cu[c+1] (cu is non-decreasing).
        if SEQ_MODE == 0:
            seq_vec = b_vec
        elif SEQ_MODE == 1:
            seq_vec = b_vec * 0
        else:
            lo = b_vec * 0
            hi = b_vec * 0 + (prefill_bs - 1)
            for _ in range(SEQ_STEPS):
                mid = (lo + hi + 1) >> 1
                ok = tl.load(cu + mid) <= b_vec
                lo = tl.where(ok, mid, lo)
                hi = tl.where(ok, hi, mid - 1)
            # `lo` is the last c in [0, pb-1] with cu[c] <= b; the row is in
            # segment lo iff b < cu[lo+1] (cu has pb+1 entries), else the
            # segment is empty.
            nxt = tl.load(cu + lo + 1)
            seq_vec = tl.where(b_vec < nxt, lo, 0)
        seq_vec = tl.where(live, seq_vec, 0)
        has_state = (t > 0).to(tl.int32)
        extra = [has_state, state_ptr, b_vec, n_vec, row_start_vec, seq_vec, flag_ptr, u_buf,
                 tl.full([], ROW_TILE_, tl.int32)]
        tle_raw.call(_E_STAGE1, args + extra, output_indices=[3])
        # Read stage-1's u* back from the real DSM slot as a (ROW_TILE,) row
        # tile.  Measured -0.05% vs the raw->raw pointer channel.
        uval = tl.load(u_ptr)
        extra2 = [has_state, state_ptr, b_vec, n_vec, row_start_vec, seq_vec, flag_ptr, uval,
                  tl.full([], ROW_TILE_, tl.int32)]
        tle_raw.call(_E_STAGE2, args + extra2, output_indices=[])

# ---------------------------------------------------------------------------
# host side
# ---------------------------------------------------------------------------


def run(score, lengths, dst, src, cu, row_starts=None):
    """In-place ``dst`` transform (one launch)."""
    batch = int(score.size(0))
    prefill_bs = int(cu.numel()) - 1
    is_decode = row_starts is None and prefill_bs == batch
    has_row_starts = row_starts is not None
    rs = row_starts if row_starts is not None else cu
    seq_mode = 0 if is_decode else (1 if prefill_bs == 1 else 2)
    # trace-time step count for the cu bisection (SEQ_MODE 2 only)
    seq_steps = max(1, (prefill_bs - 1).bit_length())
    _fttf_kernel[(NPROG,)](
        score, lengths, rs, src, dst, cu,
        batch, int(score.stride(0)), int(src.stride(0)),
        prefill_bs, int(has_row_starts),
        K_=TOPK, CAP_=CAP, NPROG_=NPROG, ROW_TILE_=ROW_TILE, BAND_=BAND, BIAS_=BIAS,
        STATE_=STATE, SEQ_MODE=seq_mode, SEQ_STEPS=seq_steps,
        num_warps=ROW_TILE, num_stages=1,
    )
    return dst


# ---------------------------------------------------------------------------
# case ledger -- mirrors op_helper/ops/sglang/v0_5_21_fast_topk_transform_fused.py
# (same seeds, same construction) so the kurama gate covers every id3 target
# shape, not a single dense one:
#
#   idx1       2026-11-19 perf target: B=46, L=89262, pb=1, row_starts;
#              every row has n > 32768 -> streaming single-row path
#   idx2..6    the 2026-11-13 user shapes A..E (src width W < k -> naive path)
#   idx7..12   the original 6 regression cases: extend (pb=64) / decode /
#              target-verify (pb=8) / mixed lengths incl. zero-length rows /
#              non-compact score+src strides / B=1 smoke
#   idx13..34  22 OpTrace perf targets: rows=4096, cols=4096..86016 step 4096
#              (21 cases) + (3246, 89262); prefill causal, row_starts=0,
#              lengths[b] = (cols - rows) + b + 1, cu=[0, rows]
#   idx35      non-perf adversarial case: all-equal scores, every n > CAP, so
#              the normal entry lands in exact fallback on every row
#              (stage-2 + emit_row_direct tie order).
# ---------------------------------------------------------------------------
def _make_cu(batch, prefill_bs, g):
    """Uneven split of [0, batch) into ``prefill_bs`` segments."""
    if prefill_bs == batch:
        return torch.arange(0, batch + 1, dtype=torch.int32)
    seg = torch.full((prefill_bs,), batch // prefill_bs, dtype=torch.int64)
    seg[: batch % prefill_bs] += 1
    return torch.cat([torch.zeros(1, dtype=torch.int32),
                      seg.cumsum(0).to(torch.int32)])


def _make_case(batch, cols, prefill_bs, has_row_starts, seed, *,
               mixed_lengths=False, noncompact_src=False,
               noncompact_score=False, with_zero_length=False):
    """Same construction as the op_helper builder; dst preset to 777777."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    rs_pad = 2048 if has_row_starts else 0
    score_alloc = torch.randn(
        batch, cols + rs_pad + (17 if noncompact_score else 0),
        generator=g, dtype=torch.float32)
    # row stride may exceed cols on purpose
    score = score_alloc[:, :cols]
    if not noncompact_score and not rs_pad:
        score = score.contiguous()

    if mixed_lengths:
        lengths = torch.randint(1, cols - rs_pad + 1, (batch,), generator=g,
                                dtype=torch.int64)
        lengths[::2] = torch.randint(1, 2049, ((batch + 1) // 2,), generator=g,
                                     dtype=torch.int64)
        if with_zero_length and batch >= 4:
            lengths[0] = 0
            lengths[3] = 0
        lengths = lengths.to(torch.int32)
    else:
        lengths = torch.full((batch,), cols - rs_pad, dtype=torch.int32)

    row_starts = None
    if has_row_starts:
        row_starts = torch.randint(0, rs_pad + 1, (batch,), generator=g,
                                   dtype=torch.int32)

    cu_seqlens_q = _make_cu(batch, prefill_bs, g)

    # src: random permutation over a 4x pool (a global KV page pool), W = max(n)
    W = max(int(lengths.max().item()), 2048)
    pool = W * 4
    perm = torch.randperm(pool, generator=g)[:W].to(torch.int32)
    if noncompact_src:
        src_alloc = torch.randint(-1, pool, (prefill_bs, W + 33), generator=g,
                                  dtype=torch.int32)
        src_alloc[:, :W] = perm.unsqueeze(0)
        src = src_alloc[:, :W]             # row stride W+33, stride(1) == 1
    else:
        src = perm.unsqueeze(0).expand(prefill_bs, W).contiguous()

    return {
        "score": score,
        "lengths": lengths,
        "dst_page_table": torch.full((batch, TOPK), 777777, dtype=torch.int32),
        "src_page_table": src,
        "cu_seqlens_q": cu_seqlens_q,
        "row_starts": row_starts,
    }


def _make_user_case(tag, seed):
    """The five 2026-11-13 user shapes (src width W = max(lengths) < k)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    if tag == "A":      # (4, 100)
        score = torch.randn(4, 100, generator=g)
        lengths = torch.tensor([100, 64, 33, 1], dtype=torch.int32)
        src = torch.randint(0, 1000, (4, 100), generator=g, dtype=torch.int32)
        cu = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)
    elif tag == "B":    # (2, 512)
        score = torch.randn(2, 512, generator=g)
        lengths = torch.tensor([512, 300], dtype=torch.int32)
        src = torch.randint(0, 1000, (2, 512), generator=g, dtype=torch.int32)
        cu = torch.tensor([0, 1, 2], dtype=torch.int32)
    elif tag == "C":    # (3, 1500)
        score = torch.randn(3, 1500, generator=g)
        lengths = torch.tensor([1500, 900, 40], dtype=torch.int32)
        src = torch.randint(0, 100000, (3, 1500),
                            generator=g, dtype=torch.int32)
        cu = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    elif tag == "D":    # (200, 2048), pb=2 -> prefill (pfn) branch
        score = torch.randn(200, 2048, generator=g)
        lengths = torch.randint(1, 101, (200,), generator=g,
                                dtype=torch.int64).to(torch.int32)
        src = torch.randint(0, 1000, (2, 100), generator=g, dtype=torch.int32)
        cu = torch.tensor([0, 100, 200], dtype=torch.int32)
    elif tag == "E":    # (1, 2048), src only (1, 1)
        score = torch.randn(1, 2048, generator=g)
        lengths = torch.tensor([1], dtype=torch.int32)
        src = torch.randint(0, 1000, (1, 1), generator=g, dtype=torch.int32)
        cu = torch.tensor([0, 1], dtype=torch.int32)
    else:
        raise ValueError(f"unknown user shape tag: {tag}")
    return {
        "score": score,
        "lengths": lengths,
        "dst_page_table": torch.full((score.size(0), TOPK), 777777,
                                     dtype=torch.int32),
        "src_page_table": src,
        "cu_seqlens_q": cu,
        "row_starts": None,
    }


# 22 OpTrace perf targets (2026-11-18): prefill causal, n covers the naive,
# cached (<= 32768) and streaming (> 32768) paths.
_OPTRACE_22 = ([(4096, 4096 + 4096 * i) for i in range(21)]
               + [(3246, 89262)])


def _make_optrace_case(rows, cols, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    score = torch.randn(rows, cols, generator=g, dtype=torch.float32)
    lengths = (cols - rows + torch.arange(1, rows + 1)).to(torch.int32)
    row_starts = torch.zeros(rows, dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, rows], dtype=torch.int32)
    pool = cols * 4
    perm = torch.randperm(pool, generator=g)[:cols].to(torch.int32)
    src = perm.unsqueeze(0).expand(1, cols).contiguous()
    return {
        "score": score,
        "lengths": lengths,
        "dst_page_table": torch.full((rows, TOPK), 777777, dtype=torch.int32),
        "src_page_table": src,
        "cu_seqlens_q": cu_seqlens_q,
        "row_starts": row_starts,
    }


def _make_tie_case(rows, cols, seed):
    """All-equal valid scores; ``n > CAP`` forces the normal entry through the
    exact fallback (pivot rescue cannot settle on a tie plateau)."""
    assert cols - rows + 1 > CAP, (rows, cols, CAP)
    case = _make_optrace_case(rows, cols, seed)
    case["score"].zero_()
    return case


def _case_builders():
    b = [
        ("idx1", lambda: _make_optrace_case(46, 89262, 20261119)),
        ("idx2", lambda: _make_user_case("A", 20261113)),
        ("idx3", lambda: _make_user_case("B", 20261114)),
        ("idx4", lambda: _make_user_case("C", 20261115)),
        ("idx5", lambda: _make_user_case("D", 20261116)),
        ("idx6", lambda: _make_user_case("E", 20261117)),
        ("idx7", lambda: _make_case(512, 32768, 64, True, 20261101)),
        ("idx8", lambda: _make_case(512, 32768, 512, False, 20261102)),
        ("idx9", lambda: _make_case(256, 8192, 8, False, 20261103)),
        ("idx10", lambda: _make_case(64, 16384, 12, True, 20261104,
                                     mixed_lengths=True,
                                     with_zero_length=True)),
        ("idx11", lambda: _make_case(32, 8192, 8, True, 20261105,
                                     noncompact_src=True,
                                     noncompact_score=True)),
        ("idx12", lambda: _make_case(1, 4096, 1, True, 20261106)),
    ]
    for tag, (rows, cols) in enumerate(_OPTRACE_22, start=1):
        b.append((f"idx{tag + 12}",
                  lambda rows=rows, cols=cols, tag=tag:
                  _make_optrace_case(rows, cols, 20261118 + tag)))
    # Non-perf adversarial case: all-equal scores + n > CAP keep the normal
    # entry on the exact-fallback path (stage-2 and emit_row_direct tie order).
    b.append(("idx35", lambda: _make_tie_case(64, 8192, 20261203)))
    return dict(b)


_CASE_BUILDERS = _case_builders()
_CASE_ORDER = list(_CASE_BUILDERS)
# perf ledger = idx1 + the 22 OpTrace shapes (what the production perf runs)
_PERF_CASES = ["idx1"] + [f"idx{i}" for i in range(13, 35)]
# Functional coverage set: all user / regression / tie-fallback cases plus the
# OpTrace path boundaries -- smallest cached (idx13), cached/streaming edge
# (idx20/idx21), and the widest streaming target (idx34).  The intermediate
# 4096-wide OpTrace steps repeat the same paths with only a width increment,
# so they stay available through --cases / --benchmark without lengthening
# --validate.
_VALIDATE_CASES = (
    ["idx1"] + [f"idx{i}" for i in range(2, 13)]
    + ["idx13", "idx20", "idx21", "idx34", "idx35"]
)
# bare run (aggregate runner: 300 s per script) = small smoke set covering the
# streaming perf target, a user shape, a small regression case and the
# adversarial exact-fallback case.
_QUICK_CASES = ["idx1", "idx2", "idx12", "idx35"]


# ---------------------------------------------------------------------------
# golden / validation
# ---------------------------------------------------------------------------
def _topk_columns(values, k):
    """Return the selected columns in ascending order.

    This is deliberately the slow, obvious version:

    * ``n <= k``: every column is selected, so return ``0 .. n-1``;
    * ``n > k``: stable descending sort, take the first ``k``, then sort the
      selected columns ascending for the operator output order.

    ``stable=True`` is what implements the tie rule: equal scores keep the
    smaller column first.
    """
    n = int(values.numel())
    if n <= k:
        return torch.arange(n, dtype=torch.int64)
    top = torch.sort(values, descending=True, stable=True).indices[:k]
    return torch.sort(top).values


def reference(case):
    """CPU golden: top-k columns per row, then gather through ``src``.

    One row at a time; no chunking or performance tricks.  Read this as the
    operator definition, not as a fast implementation.
    """
    score = case["score"]
    lengths = case["lengths"].tolist()
    src = case["src_page_table"]
    cu = case["cu_seqlens_q"]
    row_starts = case["row_starts"]
    batch = int(score.size(0))
    k = TOPK

    # row -> sequence: decode uses the row id; prefill finds the cu segment.
    prefill_bs = int(cu.numel()) - 1
    is_decode = row_starts is None and prefill_bs == batch
    if is_decode:
        seq_of_row = list(range(batch))
    else:
        rows = torch.arange(batch, dtype=torch.int64)
        seq_of_row = (torch.searchsorted(cu.to(torch.int64), rows,
                                         right=True) - 1).tolist()

    out = torch.full((batch, k), -1, dtype=torch.int32)
    for i in range(batch):
        n = int(lengths[i])
        if n <= 0:
            continue
        start = 0 if row_starts is None else int(row_starts[i])
        values = score[i, start:start + n]
        cols = _topk_columns(values, k)
        out[i, :cols.numel()] = src[seq_of_row[i], cols].to(torch.int32)
    return out


def _to_device(case):
    return {
        "score": case["score"].to(DEVICE),
        "lengths": case["lengths"].to(DEVICE),
        "src": case["src_page_table"].to(DEVICE),
        "cu": case["cu_seqlens_q"].to(DEVICE),
        "rs": None if case["row_starts"] is None else case["row_starts"].to(DEVICE),
        "dst": case["dst_page_table"].to(DEVICE),
    }


def _launch_args(dev):
    return (dev["score"], dev["lengths"], dev["dst"], dev["src"], dev["cu"],
            dev["rs"])


def check_case(name):
    case = _CASE_BUILDERS[name]()
    want = reference(case)
    dev = _to_device(case)
    del case                       # free the host score before the launch
    out = run(*_launch_args(dev))
    _sync()
    got = out.cpu()
    del dev
    diff = got != want
    ndiff = int(diff.sum(dtype=torch.int32).item())
    print(f"  {name:<6} {tuple(want.shape)} {'OK ' if ndiff == 0 else 'FAIL'} "
          f"ndiff={ndiff}")
    if ndiff:
        bad = torch.nonzero(diff.any(dim=1)).flatten()[:8].tolist()
        for i in bad:
            print(f"    row {i}: got {got[i, :8].tolist()} "
                  f"want {want[i, :8].tolist()}")
    return ndiff == 0


def _sync():
    try:
        import torch_gcu  # noqa: F401  (registers torch.gcu)
    except ImportError:
        pass
    if hasattr(torch, "gcu"):
        torch.gcu.synchronize()
    else:
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# benchmark / perf gate
# ---------------------------------------------------------------------------
# raw/tops/08-*.py -> gcu_tle/, which owns data/
_GCU_TLE_DIR = Path(__file__).resolve().parents[2]
_BENCH_CSV = "fttf-row-raw.csv"
_BASELINE_CSV = _GCU_TLE_DIR / "data" / "baseline_fttf-row-raw.csv"
# The gate compares absolute milliseconds, so the baseline has to come from the
# machine that gates.  It is anchored on a dev box (gcu400); the shared CI
# runner is up to ~1.4x slower on throughput-bound rows (same situation as
# `05-sort.py`, see its comment).  Re-anchor in the gating environment with
# `--benchmark --update-baseline`, then tighten this.  Until then the threshold
# is deliberately loose: it catches a real regression (falling into the exact
# bisect path, losing the raw kernel / -O3, losing the vset_mb tail) which is
# >=1.5x, not a few percent of machine noise.
_BENCH_REGRESSION = 0.60
_CSV_FIELDS = ("case", "dtype", "rows", "cols")
_CSV_COLUMNS = _CSV_FIELDS + ("FTTF-Raw (ms)",)


def bench_case(name):
    """Timing of one case in milliseconds (cold-cache, min of ``rep``)."""
    case = _CASE_BUILDERS[name]()
    rows, cols = int(case["score"].size(0)), int(case["score"].size(1))
    dev = _to_device(case)
    del case
    a = _launch_args(dev)
    run(*a)
    _sync()
    # `min` (not the default mean): the maxes seen on this box come from host
    # interference, not the kernel, and the gate is an absolute-ms comparison.
    ms = triton.testing.do_bench(lambda: run(*a),
                                 warmup=25, rep=100, return_mode="min")
    gbs = (rows * cols * 4 + rows * TOPK * 4) / (ms * 1e-3) / 1e9
    print(f"  {name:<6} {rows:5d}x{cols:<6d} {ms * 1e3:9.1f} us "
          f"({gbs:6.0f} GB/s in+out)")
    return ms, (rows, cols)


def _read_csv(path):
    import csv

    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path, rows):
    import csv

    if not rows:
        raise SystemExit("no benchmark rows to write")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _gate(current, baseline):
    """Row-by-row millisecond gate (same CSV layout as ``data/baseline_*.csv``).

    Self-contained on purpose: the pandas-based
    ``utils.benchmark_utils.validate_benchmark`` used by ``05-sort.py`` needs a
    pandas build that matches the installed numpy (not always true on a dev
    box).  Semantics are identical: a row more than ``_BENCH_REGRESSION``
    slower than its baseline fails the run; a current row without a baseline
    also fails.
    """
    base = {tuple(str(r[f]) for f in _CSV_FIELDS): r for r in baseline}
    ok = True
    for cur_row in current:
        key = tuple(str(cur_row[f]) for f in _CSV_FIELDS)
        base_row = base.get(key)
        if base_row is None:
            print(f"  FAIL  no baseline match for {key}")
            ok = False
            continue
        cur = float(cur_row["FTTF-Raw (ms)"])
        ref = float(base_row["FTTF-Raw (ms)"])
        ratio = cur / ref if ref else float("inf")
        verdict = "PASS" if ratio <= 1.0 + _BENCH_REGRESSION else "FAIL"
        if verdict == "FAIL":
            ok = False
        print(f"  {verdict}  {key[0]:<6} {key[2]}x{key[3]}: current={cur:.6f} "
              f"baseline={ref:.6f} ratio={ratio:.2f} "
              f"(threshold={1.0 + _BENCH_REGRESSION:.2f})")
    return ok


def run_benchmark(update_baseline=False, cases=None):
    """Measure the selected id3 perf targets, write the CSV, gate vs baseline."""
    import shutil

    cases = list(_PERF_CASES if cases is None else cases)
    print(f"== benchmark: {len(cases)} id3 perf targets, fp32, k={TOPK} ==")
    rows = []
    for name in cases:
        ms, (r, c) = bench_case(name)
        rows.append({"case": name, "dtype": str(DTYPE).replace("torch.", ""),
                     "rows": r, "cols": c,
                     "FTTF-Raw (ms)": f"{float(ms):.6f}"})
    _write_csv(_BENCH_CSV, rows)
    print(f"\nwrote {_BENCH_CSV}")

    if update_baseline:
        _BASELINE_CSV.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_BENCH_CSV, _BASELINE_CSV)
        print(f"updated baseline {_BASELINE_CSV}")
        return True

    ok = _gate(rows, _read_csv(_BASELINE_CSV))
    print(f"\nperformance {'PASS' if ok else 'FAIL'} vs {_BASELINE_CSV.name} "
          f"(threshold +{_BENCH_REGRESSION:.0%})")
    return ok


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true",
                        help="functional check over the id3 case ledger (CI)")
    parser.add_argument("--benchmark", action="store_true",
                        help="timing table + CSV gate vs data/baseline_fttf-row-raw.csv")
    parser.add_argument("--update-baseline", action="store_true",
                        help="with --benchmark: write the measured CSV as the new "
                             "baseline instead of comparing")
    parser.add_argument("--cases", nargs="+", metavar="NAME",
                        help=f"restrict to these case names ({_CASE_ORDER[0]}.."
                        f"{_CASE_ORDER[-1]})")
    args = parser.parse_args(argv)
    if args.update_baseline and not args.benchmark:
        parser.error("--update-baseline requires --benchmark")
    if args.update_baseline and args.cases:
        parser.error("--update-baseline cannot be combined with --cases")

    if args.cases:
        unknown = [n for n in args.cases if n not in _CASE_BUILDERS]
        if unknown:
            parser.error(f"unknown case(s): {', '.join(unknown)}")

    if args.benchmark:
        cases = [n for n in _PERF_CASES
                 if args.cases is None or n in args.cases]
        if not cases:
            parser.error("no performance cases selected; choose from "
                         f"{', '.join(_PERF_CASES)}")
        return 0 if run_benchmark(args.update_baseline, cases) else 1

    names = args.cases or (_VALIDATE_CASES if args.validate else _QUICK_CASES)
    print(f"== validate: {len(names)} id3 case(s), fp32, k={TOPK}, "
          f"struct-driven row loop ==")
    ok = True
    for name in names:
        ok &= check_case(name)
    print(f"\nfunctional {'PASS' if ok else 'FAIL'} ({len(names)} case(s))")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
