"""
Stable argsort over the last dimension on Enflame GCU400
========================================================

Level-1 (L1-resident) stable LSD radix **argsort**: 05-sort's kernel driven
with the value export switched off.  topsop does the same -- ``topsatenArgSort``
dispatches to ``sort_host_gcu400<false, T, Index>``, i.e. sort with
``EXPORT_VALUE=false``, not a second kernel:

    step   topsop                                    triton (05-sort.py)
    ----   ------                                    ------
    S1     cvtToUint + index fill -> L1              key transform + L1 store
    S2     for shift in 0, 5, ..., 5*(NPASS-1):
    S2a      unroll_radix_cntbase                    tl.histogram((key>>shift)&31)
    S2b      mradix_r_base + block_sum prefix        tle.cumsum(cnt, axis=0)
    S2c      mradix_w_base + unroll_radix_offset     stable_rank_scatter(.iota) (.tops)
    S3     index row -> global (no value store)      tl.load + tl.store

The index column is an iota payload carried through the passes next to the key,
so S3 writes only the int32 index row: one full row store per row is saved and
``_from_key`` is not compiled.  This script is therefore a **driver**: it loads
the sibling ``05-sort.py`` and launches its level-1 kernel with
``EXPORT_VALUE=False`` -- ``_sort_l1_radix`` for rows up to 32768 lanes and
``_sort_l1_nonpow2`` (four rank-1 physical arenas) for rows in (32768, 56832];
the kernels, the ``.tops`` declarations and the device unit exist once, in 05.

Contract: ``torch.argsort(x, dim=-1, stable=True, descending=...)`` exactly,
for every dtype 05-sort's key transform covers (fp32/fp16/bf16/int32/int16/
int8/uint8/bool).  Indices are int64 (torch convention), written in place by S3
under both torch_gcu int64 layouts -- narrow (compact int32 storage, the default
runtime) and real 8-byte lanes (``TORCH_GCU_ENABLE_INT64_AND_UINT64``) -- so
there is no widening pass in either mode; see ``_index_output``.

Signed zeros: ``-0.0`` and ``+0.0`` compare equal, so a *stable* argsort orders
them by position, while the radix key puts ``-0.0`` just below ``+0.0`` and a
row holding both comes back in key order.  That is 05-sort's documented
behaviour; the matrix keeps the two zeros on different rows.  Every other tie
-- including NaN / +inf / -inf -- is exact.

Usage
-----
    python 07-l1-argsort.py                    # reduced matrix (raw/tops CI case)
    python 07-l1-argsort.py --validate         # full correctness matrix
    python 07-l1-argsort.py --validate --descending
"""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import torch
import triton

DEVICE = triton.runtime.driver.active.get_active_torch_device()

# 05-sort's default: S1/S3 are stream copies and S2 is one 32-bin scan plus a
# rank per pass, so more sub-threads only add the fences a staged prefix needs.
NUM_WARPS = 1

# Everything 05-sort's key transform handles (64-bit types would need a second
# digit plane).  ``bool`` is viewed as uint8 for the kernel, as 05 does.
SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.int16, torch.int8, torch.uint8,
                    torch.bool)

# ---------------------------------------------------------------------------
# Device unit: the sibling 05-sort
# ---------------------------------------------------------------------------


def _load_sort05():
    """Import the sibling ``05-sort.py`` (it has a ``__main__`` guard)."""
    path = Path(__file__).resolve().parent / "05-sort.py"
    spec = importlib.util.spec_from_file_location("l1_sort_05", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_SORT = _load_sort05()

# Level-1 row budget: power-of-two rows stop at 32768 lanes (`BLOCK_N` extent),
# non-power-of-two rows use 05-sort's physical-arena kernel up to 56832 lanes
# (measured VDMEM capacity; see 05-sort's `L1_NONPOW2_MAX`).
DEFAULT_MAX_BLOCK_N = _SORT.L1_NONPOW2_MAX

# ---------------------------------------------------------------------------
# Index output: which tensor the kernel writes
# ---------------------------------------------------------------------------

_NARROW_QUERY = None


def _int64_is_narrow(t):
    """Was ``t`` allocated with narrow (compact int32) int64 storage?

    torch_gcu records the decision on the storage at allocation and exposes it
    per tensor; the environment is only a fallback, because
    ``AllowINT64AndUINT64Ctx`` can flip it mid-process.
    """
    global _NARROW_QUERY
    if _NARROW_QUERY is None:
        try:
            from torch_gcu import _C as _gcu_c
        except ImportError:
            _gcu_c = None
        _NARROW_QUERY = getattr(_gcu_c, "_is_gcu_narrow_type", False)
    if _NARROW_QUERY:
        return bool(_NARROW_QUERY(t))
    env = os.environ.get("TORCH_GCU_ENABLE_INT64_AND_UINT64", "")
    if env in ("true", "false"):
        return env == "false"
    try:
        enabled = int(env or 0) != 0
    except ValueError:
        enabled = False
    return not enabled


def _compact_int32_view(t64):
    """Metadata-only int32 alias of a narrow int64 tensor's value row.

    ``view(torch.int32)`` reports 2N words, but only the first N are the values
    (the compact layout), hence the flat take before reshaping.
    """
    flat = t64.view(-1)
    return flat.view(torch.int32)[:flat.numel()].view(t64.shape)


def _index_output(x, out_idx):
    """Pick what the kernel writes and what to return.

    S3 writes both int64 layouts in place, so no widening pass is needed:

    - int32 ``out_idx``: written directly;
    - narrow int64 result (default runtime): the kernel writes its int32 value
      row through the compact alias;
    - real int64 result (``TORCH_GCU_ENABLE_INT64_AND_UINT64``): the kernel
      writes the tensor itself; ``tl.store`` widens the int32 payload to the
      pointer's element type.

    Any other ``out_idx`` (non-contiguous, other dtype/device) gets an int32
    scratch that ``_finish_idx`` copies into it.

    Returns ``(result, write_target)``; ``result`` is None for the scratch path.
    """
    if out_idx is not None and out_idx.dtype == torch.int32:
        return None, out_idx
    if out_idx is None:
        cand = torch.empty(x.shape, device=x.device, dtype=torch.int64)
    elif (out_idx.dtype == torch.int64 and out_idx.is_contiguous() and out_idx.device == x.device):
        cand = out_idx
    else:
        return None, torch.empty(x.shape, device=x.device, dtype=torch.int32)
    if not _int64_is_narrow(cand):
        return cand, cand
    return cand, _compact_int32_view(cand)


def _result(out64, out_idx, idx_out):
    """The in-place result, or the int32 scratch widened by ``_finish_idx``."""
    if out64 is not None:
        return out64
    return _SORT._finish_idx(out_idx, idx_out)


# ---------------------------------------------------------------------------
# Kernel entry
# ---------------------------------------------------------------------------


def _row_shape(x):
    """``(row width, row count)`` of a contiguous tensor."""
    if x.ndim < 1:
        raise ValueError("argsort requires at least one dimension")
    if not x.is_contiguous():
        raise ValueError("input must be contiguous (call .contiguous())")
    n = x.shape[-1]
    if n == 0:
        raise ValueError("sorting an empty dimension is not supported")
    return n, x.numel() // n


def argsort_last_dim(x, descending=False, out_idx=None, max_block_n=DEFAULT_MAX_BLOCK_N, num_warps=NUM_WARPS):
    """Stable argsort along the last dim; returns int64 ``indices``."""
    n, n_seg = _row_shape(x)
    orig_dtype = x.dtype
    if orig_dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"{orig_dtype} is not supported: the radix rank is a 32-bit "
                         f"operation (use {', '.join(str(d) for d in SUPPORTED_DTYPES)})")
    if orig_dtype == torch.bool:
        x = x.view(torch.uint8)
    if num_warps not in (1, 2, 4):
        raise ValueError(f"num_warps must be 1/2/4, got {num_warps}")

    # 05-sort's geometry, unchanged: padded row width, pad tail pinned to the
    # extreme that sorts last, and N rounded up to whole 512 B key rows so the
    # histogram and the rank can stop at N_ALIGN.
    block_n = max(512 // x.element_size(), triton.next_power_of_2(n))
    n_align = -(-n // 128) * 128
    trim = n_align < block_n
    l1_limit = min(max_block_n, _SORT.L1_NONPOW2_MAX)
    if n <= _SORT.L1_POW2_MAX:
        if block_n > max_block_n:
            raise ValueError(f"N={n} needs BLOCK_N={block_n} > max_block_n={max_block_n}; "
                             f"this is the level-1 (L1-resident, power-of-two extent) path "
                             f"only")
    elif n > l1_limit:
        raise ValueError(f"N={n} exceeds the level-1 non-power-of-two row budget "
                         f"max_block_n={max_block_n} (kernel cap {_SORT.L1_NONPOW2_MAX}); "
                         f"this is the level-1 (L1-resident) path only")

    out64, idx_out = _index_output(x, out_idx)
    if n == 1:
        idx_out.zero_()
        return _result(out64, out_idx, idx_out)

    # EXPORT_VALUE=False is a constexpr, so S3's value store and `_from_key`
    # are not compiled; both output arguments name the index row.
    grid = (min(_SORT.GRID_SIZE, n_seg), )
    if n <= _SORT.L1_POW2_MAX:
        _SORT._sort_l1_radix[grid](
            x,
            idx_out,
            idx_out,
            n,
            n_align,
            n_seg,
            BLOCK_N=block_n,
            DESC=descending,
            EXPORT_VALUE=False,
            PAD_VALUE=_SORT.pad_value_for(orig_dtype, descending),
            TRIM=trim,
            RADIX_BITS=_SORT.RADIX_BITS,
            NW=num_warps,
            num_warps=num_warps,
            num_stages=1,
        )
    else:
        _SORT._sort_l1_nonpow2[grid](
            x,
            idx_out,
            idx_out,
            n,
            n_seg,
            NA=n_align,
            DESC=descending,
            EXPORT_VALUE=False,
            PAD_VALUE=_SORT.pad_value_for(orig_dtype, descending),
            RADIX_BITS=_SORT.RADIX_BITS,
            NW=num_warps,
            num_warps=num_warps,
            num_stages=1,
        )
    return _result(out64, out_idx, idx_out)


# ---------------------------------------------------------------------------
# Correctness matrix
# ---------------------------------------------------------------------------

# 05-sort's set plus the widest rows 07 accepts.  (1024, 1) is the degenerate
# N == 1 launch; 16x1537, 64x12345, 16x20000 and 2x16384 leave whole pad rows,
# so they run the trimmed path while the rest keep the constant-length path.
# The last three rows are above `L1_POW2_MAX` and exercise `_sort_l1_nonpow2`
# (n_align 32896/49152/56832); `2x56832` is the measured L1 capacity ceiling.
VALIDATE_SHAPES = [
    (1024, 1),
    (16, 128),
    (16, 512),
    (16, 1000),
    (16, 1537),
    (8, 1024),
    (4, 4096),
    (64, 12345),
    (16, 20000),
    (2, 16384),
    (1, 32768),
    (16, 32769),
    (4, 49152),
    (2, 56832),
]

VALIDATE_DTYPES = list(SUPPORTED_DTYPES)
VALIDATE_MODES = ["random", "dups", "special"]

# Curated covering set (avoid the redundant dtype x shape x mode Cartesian
# product): every dtype runs the power-of-two trimmed / constant-length paths,
# the non-power-of-two path and all three value modes; every remaining shape
# runs once on float32, plus int8 for the widest row geometry.
VALIDATE_CASES = ([(dtype, 16, 128, "random")
                   for dtype in VALIDATE_DTYPES] + [(dtype, 16, 512, mode)
                                                    for dtype in VALIDATE_DTYPES
                                                    for mode in ("dups", "special")] + [(dtype, 16, 1537, "random")
                                                                                        for dtype in VALIDATE_DTYPES] +
                  [(dtype, 16, 32769, "random")
                   for dtype in VALIDATE_DTYPES] + [(torch.float32, rows, cols, "random") for rows, cols in (
                       (1024, 1),
                       (16, 1000),
                       (8, 1024),
                       (4, 4096),
                       (64, 12345),
                       (16, 20000),
                       (2, 16384),
                       (1, 32768),
                       (4, 49152),
                       (2, 56832),
                   )] + [(torch.int8, 4, 49152, "random")])
# Small smoke set for the aggregate raw/tops runner.
QUICK_CASES = [
    (torch.float32, 16, 128, "random"),
    (torch.int32, 16, 512, "dups"),
    (torch.float32, 16, 32769, "special"),
]


def _make_input(rows, cols, dtype, mode):
    if dtype == torch.bool:
        # only two values, so `dups` is the same distribution as `random`
        x = torch.rand((rows, cols), device=DEVICE) > 0.5
        if mode == "special":
            x[0, 0] = False
            if cols > 1:
                x[0, 1] = True
        return x
    if mode == "random":
        if dtype.is_floating_point:
            return torch.randn((rows, cols), device=DEVICE, dtype=dtype)
        info = torch.iinfo(dtype)
        return torch.randint(info.min, info.max, (rows, cols), device=DEVICE, dtype=dtype)
    if mode == "dups":
        base = torch.randint(0, 4, (rows, cols), device=DEVICE)
        x = (base * 0.5).to(dtype) if dtype.is_floating_point else base.to(dtype)
        x[0, 0] = torch.tensor(0, device=DEVICE, dtype=dtype)
        return x
    if mode == "special":
        # NaN / +-inf / +-0 for floats, min/max for ints.  Only positive NaN
        # is in contract: a negative-signed NaN bit pattern would order below
        # -inf after the key transform (torch's stable sort agrees on the
        # *order* of equal NaNs, but the monotone key does not map -NaN as a
        # value comparison would; keep it out of the matrix).  Same for the
        # signed zeros: they are placed on different rows.
        if dtype.is_floating_point:
            x = torch.randn((rows, cols), device=DEVICE, dtype=dtype)
            vals = [float("nan"), float("inf"), float("-inf"), 0.0]
            if rows > 1:
                # ``-0.0`` ties with ``+0.0``, and the key puts ``-0.0`` first
                # where torch keeps index order -- so the two zeros must not
                # share a row (see the module header's signed-zero note).
                # With rows == 1 there is no other row to put it in.
                vals.append(-0.0)
            for i, v in enumerate(vals):
                x[i % rows, i % cols] = v
            return x
        info = torch.iinfo(dtype)
        x = torch.randint(info.min, info.max, (rows, cols), device=DEVICE, dtype=dtype)
        x[0, 0] = info.min
        if cols > 1:
            x[0, 1] = info.max
        return x
    raise ValueError(mode)


def _bits(t):
    """Bit view of a floating tensor, for exact comparisons on the CPU."""
    return t.view(torch.int32 if t.element_size() == 4 else torch.int16)


def _assert_bits_equal(got, ref, tag):
    if got.shape != ref.shape:
        raise AssertionError(f"{tag}: shape mismatch {got.shape} vs {ref.shape}")
    if not torch.equal(got, ref):
        bad = (got != ref).nonzero()
        raise AssertionError(f"{tag}: {bad.shape[0]}/{got.numel()} elements differ, "
                             f"first at {bad[0].tolist() if bad.numel() else '?'}")


def _check_argsort(x, idx, descending, tag):
    """Verify one result against ``torch.sort(stable=True)``, on the CPU.

    Device-side comparisons end in a torch.all(bool) reduction that poisons
    GCU400 (the next cooperative launch aborts), so every tensor is moved to
    the CPU first.
    """
    xc = x.detach().to("cpu")
    ic = idx.detach().to("cpu")

    ref_v, ref_i = torch.sort(xc, dim=-1, descending=descending, stable=True)
    if not torch.equal(ic, ref_i.long()):
        bad = (ic != ref_i.long()).nonzero()
        raise AssertionError(f"{tag}: {bad.shape[0]}/{ic.numel()} indices differ, "
                             f"first at {bad[0].tolist() if bad.numel() else '?'}")

    # The gathered values must be the sorted values, bit-exact (NaN / +-0).
    # Gather the *bit view*: this torch build's CPU bf16 gather canonicalizes
    # NaN payloads (0x7fff -> 0xffff), while an integer gather is a pure copy.
    if xc.dtype.is_floating_point:
        _assert_bits_equal(_bits(xc).gather(-1, ic), _bits(ref_v), f"gather {tag}")
    else:
        _assert_bits_equal(xc.gather(-1, ic), ref_v, f"gather {tag}")


def validate(descending=False, quick=False, num_warps=NUM_WARPS, max_block_n=DEFAULT_MAX_BLOCK_N):
    selected = QUICK_CASES if quick else VALIDATE_CASES
    total = 0
    for dtype, rows, cols, mode in selected:
        x = _make_input(rows, cols, dtype, mode)
        idx = argsort_last_dim(x, descending=descending, max_block_n=max_block_n, num_warps=num_warps)
        _check_argsort(x, idx, descending, f"{dtype} {rows}x{cols}/{mode} "
                       f"desc={descending} nw={num_warps}")
        total += 1
        print(f"  PASS  {str(dtype):>16}  {rows:5d}x{cols:<6d} "
              f"{mode:<8} desc={descending} nw={num_warps}")
    print(f"\n{total} cases passed (descending={descending}, "
          f"quick={quick}, nw={num_warps})")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true", help="run the correctness matrix (used by CI)")
    parser.add_argument("--quick", action="store_true", help="reduced correctness matrix")
    parser.add_argument("--descending", action="store_true", help="descending order (default ascending)")
    parser.add_argument("--num-warps", type=int, default=NUM_WARPS, choices=[1, 2, 4],
                        help="sub-threads per CTA (default 1)")
    args = parser.parse_args(argv)

    if not args.validate:
        # Bare ``python 07-l1-argsort.py`` is the raw/tops smoke case driven by
        # ``test_tops_scripts.py``: reduced matrix, inside 300 s.
        args.validate = True
        args.quick = True

    print(f"== validate (quick={args.quick}, descending={args.descending}) ==")
    validate(descending=args.descending, quick=args.quick, num_warps=args.num_warps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
