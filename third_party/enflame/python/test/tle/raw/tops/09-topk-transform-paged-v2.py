"""
id4 ``topk_transform_paged_v2`` on TLE-Raw -- target shape case
===============================================================

This is the triton_gcu test-tree port of the sglang v0.5.21 DeepSeek-V4
``topk_transform_paged_v2`` kernel.  The implementation is the TLE-Raw
prototype from ``triton_kernel_gcu/kernels/sglang/_topk_paged_raw_v1`` (id4)
merged with the production row-tile / two-stage structure of the id3 case
``08-fast-topk-transform-fused``:

  * TLE-Struct owns the persistent row loop, the row tile (``ROW_TILE`` rows
    per call) and the scalar per-row length.
  * TLE-Raw owns one row per worker: keyify -> pivot sweep -> candidate epi,
    the exact fallback, and the optional page-table + raw-index outputs.
  * ``k`` is a runtime scalar (``0 < k <= 2048``), exactly as in id4.
  * ``page_tables`` and ``out_raw_indices`` are optional.  ``n_pages == 0``
    means "no page table" (identity column output); ``has_raw == 0`` means
    "no second output".

The case ledger is a 1:1 port of the **latest**
``op_helper/ops/sglang/v0_5_21_topk_transform_paged_v2.py`` -- all 25 targets,
including the decode targets (B={1,6} x L={64,89280}) and the large
B=768 / L=262272 network targets, plus one all-equal ``adv1`` case that
forces the exact fallback.  The authoritative production target is sglang
v0.5.21 for GLM-5.3: the task acceptance set is op_helper ``idx1/idx6/idx7``
with a 200 us target.  In the latest ledger those are (1,64) pt_only,
B=768 capture and B=768 literal capture; idx2..5 are the other latest target
shapes and idx8 is the previous network target, measured as references.
Ties are resolved by (key descending, column ascending); the output is
ascending by column and padded with -1.

Algorithm (see the .tops header for the long version)::

    1 pass row sweep (keyify -> key >= piv -> popc count + scatter columns)
      |- cnt == k        -> emit_all      (candidate buffer already exact)
      |- k < cnt <= cap  -> emit_cand     (raise u* inside candidate buffer)
      '- otherwise       -> bisect_row + emit_row_direct (exact fallback)
    n <= k (naive)       -> paged(col) for col < n, then -1 tail

Running::

    python 09-topk-transform-paged-v2.py                    # quick validate
    python 09-topk-transform-paged-v2.py --validate         # 25 targets + adv1 (CI)
    python 09-topk-transform-paged-v2.py --benchmark        # target/reference + CSV gate
    python 09-topk-transform-paged-v2.py --benchmark --update-baseline
    python 09-topk-transform-paged-v2.py --cases idx1 idx6  # pick cases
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

_TOPS = Path(__file__).with_name("09-topk-transform-paged-v2.tops")

# ---- operator / kernel configuration --------------------------------------
DTYPE = torch.float32
NPROG = 48             # 2 hardware threads per SIP on 24 SIPs
ROW_TILE = 4           # one row per worker; raw enforces nsub == threadDim.x
CAP = 8192             # candidate capacity; id4 max k=2048 + room for sample 3σ
BAND = 2048            # boundary band per sub-thread
SAMPLE_S = tl.constexpr(1024)  # cold-start sample window (<= CAP)
BIAS = 300000          # fallback key-space margin before spacing is learned
STATE = 4              # cross-row pipe state slots per sub-thread

assert CAP >= 2048, CAP
assert SAMPLE_S <= CAP, (SAMPLE_S, CAP)
_VDMEM_BYTES = ROW_TILE * (2 * CAP + BAND) * 4
assert _VDMEM_BYTES <= 448 * 1024, _VDMEM_BYTES


# ---------------------------------------------------------------------------
# raw regions -- two entries, same row-tile ABI as the id3 case
# ---------------------------------------------------------------------------
def _entry(extern_func_name):
    @dialect(name="tops", file=_TOPS, extern_func_name=extern_func_name,
             deferred=True)
    def _region(*args, **kwargs):
        ...

    return _region


_E_STAGE1 = _entry("tpaged_row_raw_stage1")
_E_STAGE2 = _entry("tpaged_row_raw_stage2")


@triton.jit
def _tpaged_kernel(score, lengths, pt, dst, raw_out, batch, ncol,
                   stride_score, k, n_pages, page_bits, page_mask, has_raw,
                   CAP_: tl.constexpr, NPROG_: tl.constexpr,
                   ROW_TILE_: tl.constexpr, BAND_: tl.constexpr,
                   BIAS_: tl.constexpr, STATE_: tl.constexpr):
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

    # Argument order must match TPAGED_RAW_SIG in the .tops literally.
    args = [score, pt, dst, raw_out, key_ptr, idx_ptr, band_ptr,
            batch, ncol, stride_score,
            tl.full([], k, tl.int32),
            tl.full([], CAP_, tl.int32),
            tl.full([], BAND_, tl.int32),
            tl.full([], BIAS_, tl.int32),
            tl.full([], SAMPLE_S, tl.int32),
            tl.full([], page_bits, tl.int32),
            tl.full([], page_mask, tl.int32),
            tl.full([], n_pages, tl.int32),
            tl.full([], has_raw, tl.int32)]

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

    row_lane = tl.arange(0, ROW_TILE_)
    tmax = (batch + NPROG_ * ROW_TILE_ - 1) // (NPROG_ * ROW_TILE_)
    for t in tl.range(0, tmax, num_stages=1):
        b_vec = (pid + t * NPROG_) * ROW_TILE_ + row_lane
        live = b_vec < batch
        n_vec = tl.load(lengths + b_vec, mask=live, other=1)
        has_state = (t > 0).to(tl.int32)
        extra = [has_state, state_ptr, b_vec, n_vec, flag_ptr, u_buf,
                 tl.full([], ROW_TILE_, tl.int32)]
        # Output index 4 is key_ptr: the candidate buffer written by raw.
        tle_raw.call(_E_STAGE1, args + extra, output_indices=[4])
        uval = tl.load(u_ptr)
        extra2 = [has_state, state_ptr, b_vec, n_vec, flag_ptr, uval,
                  tl.full([], ROW_TILE_, tl.int32)]
        tle_raw.call(_E_STAGE2, args + extra2, output_indices=[])


# ---------------------------------------------------------------------------
# host side
# ---------------------------------------------------------------------------
def run(score, lengths, pt, dst, raw_out, page_size):
    """In-place ``dst`` (and optional ``raw_out``) for one launch."""
    batch = int(score.size(0))
    ncol = int(score.size(1))
    k = int(dst.size(1))
    n_pages = 0 if pt is None else int(pt.size(1))
    assert page_size > 0 and (page_size & (page_size - 1)) == 0, page_size
    page_bits = int(page_size).bit_length() - 1
    page_mask = int(page_size) - 1
    has_raw = 0 if raw_out is None else 1
    pt_arg = dst if pt is None else pt
    raw_arg = dst if raw_out is None else raw_out
    _tpaged_kernel[(NPROG,)](
        score, lengths, pt_arg, dst, raw_arg,
        batch, ncol, int(score.stride(0)), k, n_pages,
        page_bits, page_mask, has_raw,
        CAP_=CAP, NPROG_=NPROG, ROW_TILE_=ROW_TILE, BAND_=BAND,
        BIAS_=BIAS, STATE_=STATE,
        num_warps=ROW_TILE, num_stages=1,
    )
    return dst, raw_out


# ---------------------------------------------------------------------------
# case ledger -- mirrors op_helper/ops/sglang/v0_5_21_topk_transform_paged_v2.py
# (latest construction and target shapes; the op yields 25 cases, plus adv1)
# ---------------------------------------------------------------------------
TGT_B, TGT_L, TGT_K, TGT_PS = 768, 262272, 2048, 64
TGT_NREQ = TGT_B // 6
BIG_B, BIG_L, BIG_K, BIG_PS = 512, 65536, 2048, 64


def _make_page_tables(batch, n_pages, g):
    """Non-identity page table: each row is a random permutation + base 12345."""
    rows = []
    for _ in range(batch):
        perm = torch.randperm(n_pages, generator=g, dtype=torch.int64) + 12345
        rows.append(perm.to(torch.int32))
    return torch.stack(rows)


def _make_metadata(batch):
    meta = torch.zeros((batch + 1, 2), dtype=torch.int32)
    meta[0, 0] = 32768
    return meta


def _target_verify_lens(nreq, max_len, g, mode="target"):
    ctx = torch.zeros(nreq, dtype=torch.int64)
    if mode == "target":
        n_short = nreq // 5
        ctx[n_short:] = torch.randint(1, TGT_K + 1, (nreq - n_short,),
                                      generator=g, dtype=torch.int64)
        n_long = nreq // 3
        ctx[n_long:] = torch.randint(TGT_K + 1, max_len - 6 + 1,
                                     (nreq - n_long,), generator=g,
                                     dtype=torch.int64)
    elif mode == "capture":
        ctx = torch.randint(0, 4097, (nreq,), generator=g,
                            dtype=torch.int64)
    elif mode == "trivial":
        pass
    else:
        raise ValueError(mode)
    lens = (ctx.repeat_interleave(6)
            + torch.arange(1, 7, dtype=torch.int64).repeat(nreq))
    return lens.clamp(max=max_len)


def _case(batch, max_len, topk, page_size, seq_lens, mode="dual", scores=None,
          seed=20261205):
    has_pt = mode in ("dual", "pt_only")
    has_raw = mode == "dual"
    g = torch.Generator(device="cpu").manual_seed(seed)
    if scores is None:
        scores = torch.randn(batch, max_len, generator=g, dtype=torch.float32)
    n_pages = (max_len + int(page_size) - 1) // int(page_size)
    return {
        "scores": scores,
        "seq_lens": seq_lens.to(torch.int32),
        "page_tables": _make_page_tables(batch, n_pages, g)
        if has_pt else None,
        "out_page_indices": torch.full((batch, topk), 777777,
                                       dtype=torch.int32),
        "page_size": int(page_size),
        "metadata": _make_metadata(batch),
        "out_raw_indices": torch.full((batch, topk), 777777,
                                      dtype=torch.int32)
        if has_raw else None,
        "topk": int(topk),
    }


def _tie_case(seed=20261231):
    """Adversarial all-equal scores: n > CAP forces the exact-fallback row path
    (stage-2 + emit_row_direct tie order)."""
    case = _case(8, 8192, 512, 64,
                 torch.full((8,), 8192, dtype=torch.int64), "dual", seed=seed)
    case["scores"].zero_()
    return case


def _case_builders():
    b = []
    # idx1..4: latest op_helper decode targets (task-book shapes 1-4):
    # B={1,6} outer, L={64,89280} inner, k=2048, ps=64, pt_only, full rows.
    tag = 1
    for cols in (64, 89280):
        for rows in (1, 6):
            seed = 20261125 + tag
            b.append((f"idx{tag}", lambda rows=rows, cols=cols, seed=seed:
                      _case(rows, cols, 2048, 64,
                            torch.full((rows,), cols, dtype=torch.int64),
                            "pt_only", seed=seed)))
            tag += 1
    # idx5: latest network target, mixed target-verify lengths, dual.
    g = torch.Generator(device="cpu").manual_seed(20261117)
    b.append(("idx5", lambda lens=_target_verify_lens(TGT_NREQ, TGT_L, g):
              _case(TGT_B, TGT_L, TGT_K, TGT_PS, lens, "dual",
                    seed=20261117)))
    # idx6: latest network target, capture / new-request row distribution.
    g = torch.Generator(device="cpu").manual_seed(20261118)
    b.append(("idx6", lambda lens=_target_verify_lens(TGT_NREQ, TGT_L, g,
                                                      "capture"):
              _case(TGT_B, TGT_L, TGT_K, TGT_PS, lens, "dual",
                    seed=20261118)))
    # idx7: latest literal capture, all rows are draft positions 1..6.
    b.append(("idx7", lambda: _case(
        TGT_B, TGT_L, TGT_K, TGT_PS,
        torch.arange(1, 7, dtype=torch.int64).repeat(TGT_NREQ), "dual",
        seed=20261116)))
    # idx8: previous network target, B=512 L=65536, mixed rows.
    g = torch.Generator(device="cpu").manual_seed(20261115)
    lens = torch.zeros(BIG_B, dtype=torch.int64)
    n_short = BIG_B // 5
    lens[n_short:] = torch.randint(1, BIG_K + 1, (BIG_B - n_short,),
                                   generator=g, dtype=torch.int64)
    n_long = BIG_B // 3
    lens[n_long:] = torch.randint(BIG_K + 1, BIG_L + 1, (BIG_B - n_long,),
                                  generator=g, dtype=torch.int64)
    b.append(("idx8", lambda lens=lens: _case(
        BIG_B, BIG_L, BIG_K, BIG_PS, lens, "dual", seed=20261115)))
    # idx9/10: register4 / register2 length boundaries.
    g = torch.Generator(device="cpu").manual_seed(20261110)
    b.append(("idx9", lambda lens=torch.randint(
        0, 16384 + 1, (128,), generator=g, dtype=torch.int64): _case(
            128, 16384, 2048, 64, lens, "dual", seed=20261110)))
    g = torch.Generator(device="cpu").manual_seed(20261111)
    b.append(("idx10", lambda lens=torch.randint(
        0, 8192 + 1, (128,), generator=g, dtype=torch.int64): _case(
            128, 8192, 2048, 64, lens, "pt_only", seed=20261111)))
    # idx11..13: k scan {64, 512, 1024}, pt_only.
    for tag, topk in enumerate((64, 512, 1024), start=11):
        g = torch.Generator(device="cpu").manual_seed(20261200 + tag)
        lens = torch.randint(1, 8192 + 1, (32,), generator=g,
                             dtype=torch.int64)
        b.append((f"idx{tag}", lambda topk=topk, lens=lens, tag=tag: _case(
            32, 8192, topk, 128, lens, "pt_only", seed=20261200 + tag)))
    # idx14..16: page-size scan {1, 32, 256}, dual.
    lens = torch.tensor([0, 1, 33, 255, 256, 1023, 1024, 4095],
                        dtype=torch.int64)
    for tag, page_size in enumerate((1, 32, 256), start=14):
        b.append((f"idx{tag}", lambda page_size=page_size, tag=tag: _case(
            8, 4096, 256, page_size, lens, "dual", seed=20261200 + tag)))
    # idx17..20: seq_lens distributions, including zero rows and all > k.
    b.append(("idx17", lambda: _case(
        16, 2048, 512, 64, torch.zeros(16, dtype=torch.int64), "dual",
        seed=20261217)))
    g = torch.Generator(device="cpu").manual_seed(20261218)
    b.append(("idx18", lambda lens=torch.randint(
        0, 512 + 1, (16,), generator=g, dtype=torch.int64): _case(
            16, 2048, 512, 64, lens, "dual", seed=20261218)))
    b.append(("idx19", lambda: _case(
        16, 2048, 512, 64,
        torch.tensor([0, 1, 511, 512, 513, 1000, 2047, 2048] * 2,
                     dtype=torch.int64), "dual", seed=20261219)))
    g = torch.Generator(device="cpu").manual_seed(20261220)
    b.append(("idx20", lambda lens=torch.randint(
        513, 2048 + 1, (16,), generator=g, dtype=torch.int64): _case(
            16, 2048, 512, 64, lens, "dual", seed=20261220)))
    # idx21: no page table, out is the raw column indices; non-compact scores.
    g = torch.Generator(device="cpu").manual_seed(20261221)
    full = torch.randn(16, 8192 + 2, generator=g, dtype=torch.float32)
    scores = full[:, :8192]
    lens = torch.randint(1, 8192 + 1, (16,), generator=g, dtype=torch.int64)
    b.append(("idx21", lambda scores=scores, lens=lens: _case(
        16, 8192, 512, 64, lens, "no_pt", scores=scores, seed=20261221)))
    # idx22..25: B=1 / B=1024, non-power-of-two k=100, k=2047.
    b.append(("idx22", lambda: _case(
        1, 10000, 2048, 256, torch.tensor([10000], dtype=torch.int64),
        "dual", seed=20261222)))
    g = torch.Generator(device="cpu").manual_seed(20261223)
    b.append(("idx23", lambda lens=torch.randint(
        0, 2048 + 1, (1024,), generator=g, dtype=torch.int64): _case(
            1024, 2048, 64, 64, lens, "dual", seed=20261223)))
    b.append(("idx24", lambda: _case(
        4, 3000, 100, 4, torch.tensor([0, 100, 1500, 3000],
                                      dtype=torch.int64), "dual",
        seed=20261224)))
    b.append(("idx25", lambda: _case(
        2, 8192, 2047, 32, torch.tensor([8192, 2047], dtype=torch.int64),
        "dual", seed=20261225)))
    # Extra non-target adversarial case: all-equal keys + n > CAP exercise the
    # exact fallback and the stage-2 tie ordering (the 25 targets above are all
    # random data and usually take the candidate path).
    b.append(("adv1", lambda: _tie_case()))
    return dict(b)


_CASE_BUILDERS = _case_builders()
_CASE_ORDER = list(_CASE_BUILDERS)
assert len(_CASE_ORDER) == 26, (len(_CASE_ORDER), _CASE_ORDER[-3:])
# Task acceptance set (sglang v0.5.21 / GLM-5.3): latest op_helper idx1/6/7,
# <=200 us.  Their latest shapes are (1,64) pt_only, B=768 capture and B=768
# literal capture.  The latest ledger also marks idx1..4 as decode targets and
# idx5..7 as network targets; idx2..5 and idx8 are measured as references.
_TARGET_CASES = ("idx1", "idx6", "idx7")
_TARGET_US = 200.0
_PERF_CASES = [f"idx{i}" for i in range(1, 9)]
# Bare invocation is the smoke path (the aggregate runner has a 300 s timeout):
# decode pt_only, mixed/zero seq_lens, no_pt/noncompact, non-power-of-two k and
# the tie fallback.  The full scenario ledger stays under --validate / --cases.
_QUICK_CASES = ["idx1", "idx19", "idx21", "idx24", "adv1"]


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


def _page_cols(pt_row, cols, page_size):
    """Map logical columns through one batch row of the page table."""
    if pt_row is None:
        return cols.to(torch.int32)

    bits = int(page_size).bit_length() - 1
    mask = int(page_size) - 1
    page = (cols >> bits).clamp(max=int(pt_row.numel()) - 1)
    return ((pt_row[page] << bits) | (cols & mask)).to(torch.int32)


def reference(case):
    """CPU golden: top-k columns per row, then page-table transform.

    One row at a time; no chunking or performance tricks.  Read this as the
    operator definition, not as a fast implementation.  Returns
    ``(out_page_indices, out_raw_indices_or_None)``.
    """
    score = case["scores"]
    lengths = case["seq_lens"].tolist()
    pt = case["page_tables"]
    k = int(case["topk"])
    page_size = int(case["page_size"])
    batch, ncol = int(score.size(0)), int(score.size(1))
    out = torch.full((batch, k), -1, dtype=torch.int32)
    want_raw = (None if case["out_raw_indices"] is None
                else torch.full((batch, k), -1, dtype=torch.int32))

    for i in range(batch):
        n = max(0, min(int(lengths[i]), ncol))
        if n <= 0:
            continue
        cols = _topk_columns(score[i, :n], k)
        pt_row = None if pt is None else pt[i]
        out[i, :cols.numel()] = _page_cols(pt_row, cols, page_size)
        if want_raw is not None:
            want_raw[i, :cols.numel()] = cols.to(torch.int32)
    return out, want_raw


def _to_device_score(score):
    """Move to GCU while preserving the CPU row stride.

    ``Tensor.to`` may compact a strided view (idx21 deliberately uses a score
    row stride of 8194), so rebuild the backing storage when that happens.
    """
    cpu_stride = tuple(score.stride())
    dev = score.to(DEVICE)
    if tuple(dev.stride()) == cpu_stride:
        return dev
    batch, ncol = score.shape
    if len(cpu_stride) != 2 or cpu_stride[1] != 1 or cpu_stride[0] < ncol:
        raise RuntimeError(f"cannot preserve score stride {cpu_stride}")
    backing = torch.empty((batch, cpu_stride[0]), dtype=score.dtype,
                          device=DEVICE)
    backing[:, :ncol].copy_(score)
    return backing[:, :ncol]


def _to_device(case):
    return {
        "score": _to_device_score(case["scores"]),
        "lengths": case["seq_lens"].to(DEVICE),
        "pt": None if case["page_tables"] is None else
        case["page_tables"].to(DEVICE),
        "dst": case["out_page_indices"].to(DEVICE),
        "raw": None if case["out_raw_indices"] is None else
        case["out_raw_indices"].to(DEVICE),
        "page_size": case["page_size"],
    }


def _launch_args(dev):
    return (dev["score"], dev["lengths"], dev["pt"], dev["dst"], dev["raw"],
            dev["page_size"])


def check_case(name):
    case = _CASE_BUILDERS[name]()
    want, want_raw = reference(case)
    dev = _to_device(case)
    del case                       # free host scores before the launch
    got, got_raw = run(*_launch_args(dev))
    _sync()
    got = got.cpu()
    ndiff = int((got != want).sum(dtype=torch.int32).item())
    ndiff_raw = 0
    if want_raw is not None:
        got_raw = got_raw.cpu()
        ndiff_raw = int((got_raw != want_raw).sum(dtype=torch.int32).item())
    del dev
    ok = ndiff == 0 and ndiff_raw == 0
    print(f"  {name:<6} {tuple(want.shape)} {'OK ' if ok else 'FAIL'} "
          f"ndiff={ndiff} raw_ndiff={ndiff_raw}")
    if not ok:
        for label, g, w in (("page", got, want),
                            ("raw", got_raw if want_raw is not None else None,
                             want_raw)):
            if g is None:
                continue
            diff = (g != w).any(dim=1)
            bad = torch.nonzero(diff).flatten()[:8].tolist()
            for i in bad:
                print(f"    {label} row {i}: got {g[i, :8].tolist()} "
                      f"want {w[i, :8].tolist()}")
    return ok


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
# raw/tops/09-*.py -> gcu_tle/, which owns data/
_GCU_TLE_DIR = Path(__file__).resolve().parents[2]
_BENCH_CSV = "tpaged-v2-raw.csv"
_BASELINE_CSV = _GCU_TLE_DIR / "data" / "baseline_tpaged-v2-raw.csv"
_BENCH_REGRESSION = 0.60
_CSV_FIELDS = ("case", "dtype", "rows", "cols", "k")
_CSV_COLUMNS = _CSV_FIELDS + ("TPaged-Raw (ms)",)


def bench_case(name):
    """Timing of one case in milliseconds (min of ``rep``)."""
    case = _CASE_BUILDERS[name]()
    rows, cols = int(case["scores"].size(0)), int(case["scores"].size(1))
    k = int(case["topk"])
    dev = _to_device(case)
    del case
    a = _launch_args(dev)
    run(*a)
    _sync()
    ms = triton.testing.do_bench(lambda: run(*a),
                                 warmup=25, rep=100, return_mode="min")
    gbs = (rows * cols * 4 + rows * k * 4) / (ms * 1e-3) / 1e9
    tag = ""
    if name in _TARGET_CASES:
        verdict = "PASS" if ms * 1e3 <= _TARGET_US else "MISS"
        tag = f"  target<={_TARGET_US:.0f}us:{verdict}"
    print(f"  {name:<6} {rows:5d}x{cols:<6d} k={k:<4d} {ms * 1e3:9.1f} us "
          f"({gbs:6.0f} GB/s in+out){tag}")
    return ms, (rows, cols, k)


def _read_csv(path):
    import csv

    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path, rows):
    import csv

    if not rows:
        raise SystemExit("no benchmark rows to write")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_COLUMNS,
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _gate(current, baseline):
    base = {tuple(str(r[f]) for f in _CSV_FIELDS): r for r in baseline}
    ok = True
    for cur_row in current:
        key = tuple(str(cur_row[f]) for f in _CSV_FIELDS)
        base_row = base.get(key)
        if base_row is None:
            print(f"  FAIL  no baseline match for {key}")
            ok = False
            continue
        cur = float(cur_row["TPaged-Raw (ms)"])
        ref = float(base_row["TPaged-Raw (ms)"])
        ratio = cur / ref if ref else float("inf")
        verdict = "PASS" if ratio <= 1.0 + _BENCH_REGRESSION else "FAIL"
        if verdict == "FAIL":
            ok = False
        print(f"  {verdict}  {key[0]:<6} {key[2]}x{key[3]} k={key[4]}: "
              f"current={cur:.6f} baseline={ref:.6f} ratio={ratio:.2f} "
              f"(threshold={1.0 + _BENCH_REGRESSION:.2f})")
    return ok


def run_benchmark(update_baseline=False, cases=None):
    import shutil

    cases = list(_PERF_CASES if cases is None else cases)
    print(f"== benchmark: {len(cases)} id4 perf cases "
          f"(targets {'/'.join(_TARGET_CASES)} <= {_TARGET_US:.0f}us), fp32 ==")
    rows = []
    for name in cases:
        ms, (r, c, k) = bench_case(name)
        rows.append({"case": name, "dtype": str(DTYPE).replace("torch.", ""),
                     "rows": r, "cols": c, "k": k,
                     "TPaged-Raw (ms)": f"{float(ms):.6f}"})
    _write_csv(_BENCH_CSV, rows)
    target_rows = [r for r in rows if r["case"] in _TARGET_CASES]
    if target_rows:
        met = sum(float(r["TPaged-Raw (ms)"]) * 1e3 <= _TARGET_US
                  for r in target_rows)
        print(f"\ntarget check: {met}/{len(target_rows)} target cases "
              f"<= {_TARGET_US:.0f}us")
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
                        help="functional check over the id4 case ledger (CI)")
    parser.add_argument("--benchmark", action="store_true",
                        help="timing table + CSV gate vs "
                             "data/baseline_tpaged-v2-raw.csv")
    parser.add_argument("--update-baseline", action="store_true",
                        help="with --benchmark: write the measured CSV as the "
                             "new baseline instead of comparing")
    parser.add_argument("--cases", nargs="+", metavar="NAME",
                        help=f"restrict to these case names "
                             f"({_CASE_ORDER[0]}..{_CASE_ORDER[-1]})")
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

    names = args.cases or (_CASE_ORDER if args.validate else _QUICK_CASES)
    print(f"== validate: {len(names)} id4 case(s), fp32, "
          f"struct-driven row loop ==")
    ok = True
    for name in names:
        ok &= check_case(name)
    print(f"\nfunctional {'PASS' if ok else 'FAIL'} ({len(names)} case(s))")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
