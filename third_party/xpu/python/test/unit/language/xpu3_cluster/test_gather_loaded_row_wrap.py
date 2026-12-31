"""Regression test for a gather whose row number Inductor wraps for negative
indices.

An advanced index whose row number is read from memory is lowered as
`row = tl.where(row < 0, row + size, row)` followed by `table[row]`. The
condition of that select is not lane-uniform, so ScalarAnalysis recorded the
select as lane-varying and the gather was read with one DMA per lane. The
condition only compares the loaded row, so every row of the index still picks
one arm as a whole. The arms are joined, and the gather keeps the runs of its
index, 16 lanes in the kernels below.

* The row table is read through `8 * (x // 4224) + (x % 128) // 16`, the form
  the gather takes when it is fused with a transposed read: eight row numbers
  per 128 lanes.
* The row table is read through `x // 528`, the form the same gather takes
  once the transpose is materialized.
* The row number is narrowed to int32 before it is wrapped.
* The wrap is written with other arithmetic: a subtraction, a negation, a
  division; it adds a size that is a kernel argument instead of a constant;
  it offsets both arms; or its condition combines two comparisons.

A row load whose mask changes inside a row is also checked: the first lane of
every 16-lane row is masked and gets 0, so the row of that lane is not the row
of the lanes next to it. Such a wrap does not keep whole rows, and the gather
is not read per row: it falls back to one DMA per lane, and the lanes that are
read still get their own row. XBLOCK 1024 is left out of this case because
with 16 lanes per core the row load itself is read wrongly there, with or
without the wrap.

Half of the row numbers are negative. The output must equal PyTorch indexing,
where a negative row counts from the end. The last test reads the states of
the compiled kernel: the gather must be read per run of 16 lanes and neither
load per lane.
"""

import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import triton
import triton.language as tl

ROWS = 4096
COLS = 528
XBLOCKS = (1024, 4096, 8192)
XBLOCKS_MASKED = (2048, 8192)
CASES = 0


@triton.jit
def _gather_rows_blocked(idx_ptr, tab_ptr, out_ptr, xnumel, XBLOCK: tl.constexpr):
    ROWS: tl.constexpr = 4096
    COLS: tl.constexpr = 528
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    x0 = xindex % 128
    x1 = (xindex // 128) % 33
    x2 = xindex // 4224
    row = tl.load(idx_ptr + (8 * x2 + (x0 // 16)), eviction_policy="evict_last")
    row = tl.where(row < 0, row + ROWS, row)
    v = tl.load(tab_ptr + (16 * x1 + COLS * row + (x0 % 16)))
    tl.store(out_ptr + xindex, v)


@triton.jit
def _gather_rows_strided(idx_ptr, tab_ptr, out_ptr, xnumel, XBLOCK: tl.constexpr):
    ROWS: tl.constexpr = 4096
    COLS: tl.constexpr = 528
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    row = tl.load(idx_ptr + (xindex // COLS), eviction_policy="evict_last")
    row = tl.where(row < 0, row + ROWS, row)
    v = tl.load(tab_ptr + (COLS * row + xindex % COLS))
    tl.store(out_ptr + xindex, v)


@triton.jit
def _gather_rows_truncated(idx_ptr, tab_ptr, out_ptr, xnumel, XBLOCK: tl.constexpr):
    ROWS: tl.constexpr = 4096
    COLS: tl.constexpr = 528
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    x0 = xindex % 128
    x1 = (xindex // 128) % 33
    x2 = xindex // 4224
    row = tl.load(idx_ptr + (8 * x2 + (x0 // 16)), eviction_policy="evict_last")
    row = row.to(tl.int32)
    row = tl.where(row < 0, row + ROWS, row)
    v = tl.load(tab_ptr + (16 * x1 + COLS * row + (x0 % 16)))
    tl.store(out_ptr + xindex, v)


@triton.jit
def _gather_rows_masked(idx_ptr, tab_ptr, out_ptr, xnumel, XBLOCK: tl.constexpr):
    ROWS: tl.constexpr = 4096
    COLS: tl.constexpr = 528
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    x0 = xindex % 128
    x1 = (xindex // 128) % 33
    x2 = xindex // 4224
    live = (x0 % 16) >= 1
    row = tl.load(idx_ptr + (8 * x2 + (x0 // 16)), live, other=0, eviction_policy="evict_last")
    row = tl.where(row < 0, row + ROWS, row)
    v = tl.load(tab_ptr + (16 * x1 + COLS * row + (x0 % 16)))
    tl.store(out_ptr + xindex, v, live)


@triton.jit
def _read_row(idx_ptr, xindex):
    x0 = xindex % 128
    x2 = xindex // 4224
    return tl.load(idx_ptr + (8 * x2 + (x0 // 16)), eviction_policy="evict_last")


@triton.jit
def _read_table(tab_ptr, out_ptr, xindex, row):
    COLS: tl.constexpr = 528
    x0 = xindex % 128
    x1 = (xindex // 128) % 33
    v = tl.load(tab_ptr + (16 * x1 + COLS * row + (x0 % 16)))
    tl.store(out_ptr + xindex, v)


@triton.jit
def _wrap_sub(idx_ptr, tab_ptr, out_ptr, xnumel, XBLOCK: tl.constexpr):
    ROWS: tl.constexpr = 4096
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    row = _read_row(idx_ptr, xindex)
    row = tl.where(row >= ROWS, row - ROWS, row)
    _read_table(tab_ptr, out_ptr, xindex, row)


@triton.jit
def _wrap_neg(idx_ptr, tab_ptr, out_ptr, xnumel, XBLOCK: tl.constexpr):
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    row = _read_row(idx_ptr, xindex)
    row = tl.where(row < 0, -row - 1, row)
    _read_table(tab_ptr, out_ptr, xindex, row)


@triton.jit
def _wrap_runtime(idx_ptr, tab_ptr, size, out_ptr, xnumel, XBLOCK: tl.constexpr):
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    row = _read_row(idx_ptr, xindex)
    row = tl.where(row < 0, row + size, row)
    _read_table(tab_ptr, out_ptr, xindex, row)


@triton.jit
def _wrap_both_arms(idx_ptr, tab_ptr, out_ptr, xnumel, XBLOCK: tl.constexpr):
    ROWS: tl.constexpr = 4096
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    row = _read_row(idx_ptr, xindex)
    row = tl.where(row < 0, row + ROWS, row + 1)
    _read_table(tab_ptr, out_ptr, xindex, row)


@triton.jit
def _wrap_two_conditions(idx_ptr, tab_ptr, out_ptr, xnumel, XBLOCK: tl.constexpr):
    ROWS: tl.constexpr = 4096
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    row = _read_row(idx_ptr, xindex)
    row = tl.where((row < 0) | (row >= ROWS), (row + ROWS) % ROWS, row)
    _read_table(tab_ptr, out_ptr, xindex, row)


@triton.jit
def _wrap_div(idx_ptr, tab_ptr, out_ptr, xnumel, XBLOCK: tl.constexpr):
    ROWS: tl.constexpr = 4096
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    row = _read_row(idx_ptr, xindex)
    row = tl.where(row < 0, row // 2 + ROWS // 2, row)
    _read_table(tab_ptr, out_ptr, xindex, row)


# The other forms of the wrap: the kernel, what it does to the row number as
# PyTorch arithmetic, the range the row numbers are taken from, and the
# arguments the kernel takes between the table and the output.
FORMS = (
    (_wrap_sub, lambda r: torch.where(r >= ROWS, r - ROWS, r), (0, 2 * ROWS), ()),
    (_wrap_neg, lambda r: torch.where(r < 0, -r - 1, r), (-ROWS // 2, ROWS // 2), ()),
    (_wrap_runtime, lambda r: torch.where(r < 0, r + ROWS, r), (-ROWS // 2, ROWS // 2), (ROWS, )),
    (_wrap_both_arms, lambda r: torch.where(r < 0, r + ROWS, r + 1), (-ROWS // 2, ROWS // 2 - 1), ()),
    (_wrap_two_conditions, lambda r: torch.where((r < 0) | (r >= ROWS),
                                                 (r + ROWS) % ROWS, r), (-ROWS // 2, 3 * ROWS // 2), ()),
    # `//` in Triton rounds towards zero for signed integers, so -1 // 2 is 0:
    # the offset is ROWS // 2, which keeps every row inside the table.
    (_wrap_div, lambda r: torch.where(r < 0,
                                      torch.div(r, 2, rounding_mode="trunc") + ROWS // 2, r), (-ROWS // 2, ROWS // 2),
     ()),
)


def _wrap(row):
    row = row.to(torch.int64)
    return torch.where(row < 0, row + ROWS, row)


def _ref_rows(idx, tab, n, wrap):
    """The gather with its row number transformed by `wrap`."""
    x = torch.arange(n, device=idx.device)
    x0, x1, x2 = x % 128, (x // 128) % 33, x // 4224
    row = wrap(idx[8 * x2 + x0 // 16])
    return tab.reshape(-1)[16 * x1 + COLS * row + x0 % 16]


def _ref_blocked(idx, tab, n):
    return _ref_rows(idx, tab, n, _wrap)


def _ref_strided(idx, tab, n):
    x = torch.arange(n, device=idx.device)
    row = _wrap(idx[x // COLS])
    return tab.reshape(-1)[COLS * row + x % COLS]


def _run(name, kernel, idx, tab, ref, n):
    global CASES
    out = torch.full((n, ), float("nan"), device=idx.device)
    for xblock in XBLOCKS:
        kernel[(n // xblock, )](idx, tab, out, n, XBLOCK=xblock, num_warps=1)
        torch.cuda.synchronize()
        if not torch.equal(out, ref):
            bad = int((out != ref).sum())
            raise AssertionError(f"{name}: {bad} of {n} elements differ from PyTorch indexing "
                                 f"(XBLOCK={xblock}, index dtype={idx.dtype})")
        out.fill_(float("nan"))
        CASES += 1
    print(f"PASS: {name} (index dtype={idx.dtype})")


def test_gather_blocked_row_load():
    n, m = 8192 * 16, 256
    torch.manual_seed(0)
    tab = torch.randn(ROWS, COLS, device="cuda")
    for dtype in (torch.int32, torch.int64):
        idx = (torch.arange(m, device="cuda") - m // 2).to(dtype)
        _run("gather with the row table read through "
             "8 * (x // 4224) + (x % 128) // 16", _gather_rows_blocked, idx, tab, _ref_blocked(idx, tab, n), n)


def test_gather_strided_row_load():
    n, m = 8192 * 4, 63
    torch.manual_seed(0)
    tab = torch.randn(ROWS, COLS, device="cuda")
    for dtype in (torch.int32, torch.int64):
        idx = (torch.arange(m, device="cuda") - m // 2).to(dtype)
        _run("gather with the row table read through x // 528", _gather_rows_strided, idx, tab,
             _ref_strided(idx, tab, n), n)


def test_gather_truncated_row_load():
    n, m = 8192 * 16, 256
    torch.manual_seed(0)
    tab = torch.randn(ROWS, COLS, device="cuda")
    for dtype in (torch.int32, torch.int64):
        idx = (torch.arange(m, device="cuda") - m // 2).to(dtype)
        _run("gather with the row table read through " + "8 * (x // 4224) + (x % 128) // 16 and narrowed to int32",
             _gather_rows_truncated, idx, tab, _ref_blocked(idx, tab, n), n)


def test_gather_masked_row_load():
    n, m = 8192 * 16, 256
    torch.manual_seed(0)
    tab = torch.randn(ROWS, COLS, device="cuda")
    # No row is 0: a lane that wrongly took the row of a masked lane next to
    # it would read row 0 and could not match by chance.
    idx = (torch.arange(1, m + 1, device="cuda") - m // 2).to(torch.int64)
    ref = _ref_blocked(idx, tab, n)
    live = (torch.arange(n, device="cuda") % 16) >= 1
    global CASES
    for xblock in XBLOCKS_MASKED:
        out = torch.full((n, ), float("nan"), device="cuda")
        _gather_rows_masked[(n // xblock, )](idx, tab, out, n, XBLOCK=xblock, num_warps=1)
        torch.cuda.synchronize()
        bad = int((out[live] != ref[live]).sum())
        if bad or not torch.isnan(out[~live]).all():
            raise AssertionError(f"{bad} of {int(live.sum())} stored elements differ from "
                                 f"PyTorch indexing, or a masked lane was stored "
                                 f"(XBLOCK={xblock}, index dtype={idx.dtype})")
        CASES += 1
    print(f"PASS: gather with a mask that changes inside a row "
          f"(index dtype={idx.dtype})")


def test_gather_other_wrap_forms():
    n, m = 8192 * 16, 65536
    torch.manual_seed(0)
    tab = torch.randn(ROWS, COLS, device="cuda")
    global CASES
    for kernel, wrap, (low, high), extra in FORMS:
        idx = torch.randint(low, high, (m, ), device="cuda", dtype=torch.int64)
        ref = _ref_rows(idx, tab, n, wrap)
        for xblock in (1024, 8192):
            out = torch.full((n, ), float("nan"), device="cuda")
            kernel[(n // xblock, )](idx, tab, *extra, out, n, XBLOCK=xblock, num_warps=1)
            torch.cuda.synchronize()
            if not torch.equal(out, ref):
                bad = int((out != ref).sum())
                raise AssertionError(f"{kernel.fn.__name__}: {bad} of {n} elements differ "
                                     f"from PyTorch indexing (XBLOCK={xblock})")
            CASES += 1
        print(f"PASS: gather with the wrap of {kernel.fn.__name__} "
              f"(index dtype=int64)")


UNKNOWN, LOCALLY_CONTINUOUS = -1, 3


def _ttxir_of(kernel, xblock, args):
    """Inspect this specialization even with binary-only caching and concealed IR."""
    from triton.backends.xpu.compiler import XPUBackend

    make_ttxir = XPUBackend.make_ttxir
    with TemporaryDirectory() as tmp:
        snapshot = Path(tmp) / "gather.mlir"

        def capture(*stage_args, **kwargs):
            mod = make_ttxir(*stage_args, **kwargs)
            mod.create_location_snapshot(str(snapshot))
            return mod

        # A fresh JIT function avoids reusing a kernel from the value tests.
        with patch.object(XPUBackend, "make_ttxir", staticmethod(capture)), \
                patch.object(triton.knobs.compilation, "always_compile", True):
            fresh = triton.jit(kernel.fn)
            fresh[(args[-1] // xblock, )](*args, XBLOCK=xblock, num_warps=1)
            torch.cuda.synchronize()
        text = snapshot.read_text()
    assert f"tensor<{xblock}x!tt.ptr<f32>" in text and "!tt.ptr<i64, 0>" in text
    return text


def _gm2lm_states(ttxir, elem_type):
    """offsetState of every gm2lm whose pointer reads `elem_type`."""
    states = []
    for line in ttxir.splitlines():
        if '"triton_xpu.gm2lm"' in line and f"!tt.ptr<{elem_type}, 0>" in line:
            states.append(int(re.search(r"offsetState = (-?\d+)", line).group(1)))
    return states


def test_gather_is_read_per_run():
    """The gather is read per run of 16 lanes, and neither load per lane.

    This is what the change is for; the cases above only check the values.
    The states are read from the compiled kernel, so the test does not depend
    on how busy the device is. Timings are in bench_gather_loaded_row_wrap.py.
    """
    n, m = 8192 * 16, 65536
    torch.manual_seed(0)
    tab = torch.randn(ROWS, COLS, device="cuda")
    out = torch.empty(n, device="cuda")
    kernels = [(_gather_rows_blocked, (0, ROWS), ())]
    kernels += [(kernel, (low, high), extra) for kernel, _, (low, high), extra in FORMS]
    for kernel, (low, high), extra in kernels:
        # Row numbers from the range the wrap of the kernel is written for.
        idx = torch.randint(low, high, (m, ), device="cuda", dtype=torch.int64)
        for xblock in (4096, 8192):
            ttxir = _ttxir_of(kernel, xblock, (idx, tab, *extra, out, n))
            gather = _gm2lm_states(ttxir, "f32")
            row_load = _gm2lm_states(ttxir, "i64")
            if gather != [LOCALLY_CONTINUOUS] or row_load == [UNKNOWN]:
                raise AssertionError(f"{kernel.fn.__name__}, XBLOCK={xblock}: offsetState of "
                                     f"the gather is {gather} (LocallyContinuous = "
                                     f"{LOCALLY_CONTINUOUS} expected) and of the row load is "
                                     f"{row_load} (Unknown = {UNKNOWN} is one DMA per lane)")
    print(f"PASS: the gather is read per run of 16 lanes for {len(kernels)} "
          f"forms of the wrap, with 64 and 128 lanes per core")


if __name__ == "__main__":
    test_gather_blocked_row_load()
    test_gather_strided_row_load()
    test_gather_truncated_row_load()
    test_gather_masked_row_load()
    test_gather_other_wrap_forms()
    test_gather_is_read_per_run()
    print(f"PASS: {CASES} gather-row cases with the negative-index wrap")
