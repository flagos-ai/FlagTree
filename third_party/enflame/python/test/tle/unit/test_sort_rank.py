"""The sort's stable group rank: ``raw/tops/stable_rank.h.inc`` entry points.

The rank is the one step of the level-1 radix sort Triton cannot spell as
hardware.  It lives in the shared device unit that ``raw/tops/05-sort.tops``
includes, reached through TLE-Raw's deferred call, so this test is the only
place the device code itself is checked: ``05-sort.py`` exercises only the fused
``stable_rank_scatter`` form and would leave ``stable_rank`` untested.

Each case checks the definition the entries implement::

    digit(i) = (labels[i] >> shift) & ((1 << radix_bits) - 1)
    off[i]   = bases[digit(i)] + #{ j < i : digit(j) == digit(i) }

``stable_rank`` writes ``off`` itself; ``stable_rank_scatter``
scatters two payload rows through those same offsets, so its answer is a
permutation of the payload rather than the offsets.  The scatter entry takes
the sub-thread that drives MRADIX as its trailing ``tid`` argument; this
single-SIP test kernel passes ``0`` (level 2 S2c passes its warp-specialize
worker's start id instead).

The prefix ``bases`` is passed as a *plain tensor*, not a row: it is a
per-thread value, and the caller should not have to stage it in L1 to hand it
over.  A tensor operand always uses the TLE tensor-DSL ABI -- pointer + rank
dims + strides -- the same form the vector-add / softmax demos declare, so the
entries take ``bases_dim0`` / ``bases_stride0`` and assert that the value is one
contiguous vector of at least ``BINS`` bins.  ``memory_space(..., "register")``
is only a placement hint (keep the value in the per-thread buffer instead of a
shared row); it does not select the ABI.

A value produced by a 32-lane load is one *slice* per sub-thread once
``num_warps > 1`` (8 bins at 4), which the entries reject.  So the test
replicates the prefix -- ``tl.reshape(tl.broadcast_to(v, (NW, BINS)), (NW *
BINS,))`` -- which is exactly what ``_whole_prefix`` in ``05-sort.py`` does:
a pure layout op that makes every sub-thread's buffer a whole 32-bin row.

``nvec`` is the row length in 128-element vectors (the unit answers whole 512 B
vectors), so every row here is a multiple of ``VEC_LEN``.  ``num_warps`` 4 keeps
the multi-sub-thread case covered: the entries add no barrier of their own (only
one sub-thread -- ``0`` here -- drives the unit), so the caller brackets the call
with the barrier
the launch kind calls for (``_barrier`` in ``05-sort.py``: a plain launch is
``tl.debug_barrier``; a cluster launch is ``tle.distributed_barrier(mesh)``).
This kernel is a plain launch, so it asks for the SIP-local one.  The barrier is
always emitted: ``TleToTritonGCUPass`` erases it when the region runs on one
sub-thread, so there is no ``num_warps > 1`` branch here.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
import triton.experimental.tle.language.raw as tle_raw
from triton.experimental.tle.raw import dialect

DEVICE = triton.runtime.driver.active.get_active_torch_device()

# The shared device unit, compiled through the tutorial's `.tops` entry: the
# GCU backend only collects raw sources whose path ends with `.tops`
# (`collectTopsSourceFiles` in gcu_compiler/lib/Target/LLVM/GCU/Target.cpp), so
# `stable_rank.h.inc` cannot be a dialect `file=` itself -- it is included.
_TOPS_DIR = Path(__file__).resolve().parents[1] / "raw" / "tops"
_SORT_TOPS = _TOPS_DIR / "05-sort.tops"
_SHARED_INC = _TOPS_DIR / "stable_rank.h.inc"
_TOPS_FLAGS = [f"-I{_TOPS_DIR}"]

# One L1 row of the rank unit: 128 32-bit lanes = 512 B.
VEC_LEN = tl.constexpr(128)
BINS = tl.constexpr(32)
RADIX_BITS = tl.constexpr(5)

# The entries, exercised one per case.
MODE_RANK = tl.constexpr(0)
MODE_SCATTER = tl.constexpr(1)
MODE_SCATTER_IOTA = tl.constexpr(2)


@dialect(name="tops", file=_SORT_TOPS, extern_func_name="stable_rank",
         extra_flags=_TOPS_FLAGS, extra_source_files=[_SHARED_INC],
         deferred=True)
def _stable_rank(*args, **kwargs):
    """``stable_rank(out_row, label_row, bases, nvec, shift, radix_bits)``
    with ``output_indices=[0]``: element offsets only."""
    ...


@dialect(name="tops", file=_SORT_TOPS,
         extern_func_name="stable_rank_scatter",
         extra_flags=_TOPS_FLAGS, extra_source_files=[_SHARED_INC],
         deferred=True)
def _stable_rank_scatter(*args, **kwargs):
    """``stable_rank_scatter(dst0, dst1, src0, src1, bases, nvec, shift,
    radix_bits, tid)`` with ``output_indices=[0, 1]``: ``tid`` is the sub-thread
    that drives MRADIX (``0`` for this single-SIP kernel)."""
    ...


@dialect(name="tops", file=_SORT_TOPS,
         extern_func_name="stable_rank_scatter_iota",
         extra_flags=_TOPS_FLAGS, extra_source_files=[_SHARED_INC],
         deferred=True)
def _stable_rank_scatter_iota(*args, **kwargs):
    """``stable_rank_scatter_iota(dst0, dst1, src0, bases, nvec, idx_base,
    shift, radix_bits, tid)`` with ``output_indices=[0, 1]``: pass 0's scatter,
    where ``dst1`` receives ``idx_base + iota`` instead of a loaded row."""
    ...


@triton.jit
def _barrier(mesh, USE_CLUSTER: tl.constexpr):
    """
    This kernel is a plain launch (one program is one SIP), so ``USE_CLUSTER``
    is False and the barrier is ``tl.debug_barrier``.
    The cluster-launch form would be ``tle.distributed_barrier(mesh)``.
    """
    if USE_CLUSTER:
        tle.distributed_barrier(mesh)
    else:
        tl.debug_barrier()


@triton.jit
def _rank_kernel(labels_ptr, bases_ptr, out_ptr,
                 N: tl.constexpr, SHIFT: tl.constexpr, MODE: tl.constexpr,
                 NW: tl.constexpr, IDX_BASE: tl.constexpr):
    """One row of labels -> rank offsets (``MODE_RANK``) or scattered payload.

    The payload is the label row itself, so the scatter answer is a permutation
    of the input and comparable with the reference: rank keeps
    ``[bases[d] + rank-in-bin]`` order, exactly the stable order of the digit.
    """
    off = tl.arange(0, N)
    labels = tl.load(labels_ptr + off)
    # A value, not a staged L1 row: the rank takes the prefix as a plain tensor
    # operand, and the compiler passes the address of its buffer together with
    # dim0 / stride0 (the header declares them).  The entry reads only the first
    # ``BINS`` slots, and asserts that ``dim0`` covers them.
    bins = tl.arange(0, BINS)
    # `register` is a placement hint only: it keeps the value in the per-thread
    # buffer instead of a shared row.  The raw-call ABI is the tensor-DSL one
    # either way.  Annotate the load itself, not the cast: a cast between
    # same-width ints emits no op, so an attribute set on the cast is dropped
    # with it.
    prefix = tle.gpu.memory_space(
        tl.load(bases_ptr + bins, mask=bins < BINS, other=0), "register"
    ).to(tl.uint32)
    # One whole copy per sub-thread (`_whole_prefix` in 05-sort.py): without
    # this, `num_warps > 1` hands the entry one slice of the 32 bins and the
    # entry's `bases_dim0 >= BINS` check aborts.
    bases = tl.reshape(tl.broadcast_to(tl.reshape(prefix, (1, BINS)), (NW, BINS)),
                       (NW * BINS,))

    lab_row = tle.gpu.alloc([N], dtype=tl.uint32, scope=tle.gpu.smem)  # type: ignore[arg-type]
    out_row = tle.gpu.alloc([N], dtype=tl.uint32, scope=tle.gpu.smem)  # type: ignore[arg-type]
    tl.store(tle.gpu.local_ptr(lab_row, (off,)), labels.to(tl.uint32))
    # The entries add no barrier of their own, so the caller brackets the call:
    # once so the unit can see the row staged above, once (below) so this
    # sub-thread sees what it scattered.  `USE_CLUSTER=False` is the plain
    # launch this kernel is (see the module docstring); at one sub-thread the
    # compiler drops the barrier.
    _barrier(None, USE_CLUSTER=False)

    if MODE == MODE_RANK:
        tle_raw.call(
            _stable_rank,
            [tle.gpu.local_ptr(out_row, (0,)),
             tle.gpu.local_ptr(lab_row, (0,)),
             bases, N // VEC_LEN, SHIFT, RADIX_BITS],
            output_indices=[0])
        _barrier(None, USE_CLUSTER=False)
        res = tl.load(tle.gpu.local_ptr(out_row, (off,)))
    elif MODE == MODE_SCATTER:
        # src1 -> dst1 rides the offsets computed for src0, so ranking the label
        # row into itself would alias; use a second row for the payload.
        pay_row = tle.gpu.alloc([N], dtype=tl.uint32, scope=tle.gpu.smem)  # type: ignore[arg-type]
        dst_row = tle.gpu.alloc([N], dtype=tl.uint32, scope=tle.gpu.smem)  # type: ignore[arg-type]
        tl.store(tle.gpu.local_ptr(pay_row, (off,)),
                 tl.load(labels_ptr + off).to(tl.uint32))
        _barrier(None, USE_CLUSTER=False)
        tle_raw.call(
            _stable_rank_scatter,
            [tle.gpu.local_ptr(out_row, (0,)),
             tle.gpu.local_ptr(dst_row, (0,)),
             tle.gpu.local_ptr(lab_row, (0,)),
             tle.gpu.local_ptr(pay_row, (0,)),
             bases, N // VEC_LEN, SHIFT, RADIX_BITS, 0],
            output_indices=[0, 1])
        _barrier(None, USE_CLUSTER=False)
        # dst1 is the payload row, i.e. the labels in rank order.
        res = tl.load(tle.gpu.local_ptr(dst_row, (off,)))
    else:
        # Pass-0 form: dst1 is the identity row generated by the entry, with
        # `IDX_BASE` as the global index of lane 0 of `src0`.
        dst_row = tle.gpu.alloc([N], dtype=tl.uint32, scope=tle.gpu.smem)  # type: ignore[arg-type]
        _barrier(None, USE_CLUSTER=False)
        tle_raw.call(
            _stable_rank_scatter_iota,
            [tle.gpu.local_ptr(out_row, (0,)),
             tle.gpu.local_ptr(dst_row, (0,)),
             tle.gpu.local_ptr(lab_row, (0,)),
             bases, N // VEC_LEN, IDX_BASE, SHIFT, RADIX_BITS, 0],
            output_indices=[0, 1])
        _barrier(None, USE_CLUSTER=False)
        res = tl.load(tle.gpu.local_ptr(dst_row, (off,)))
    tl.store(out_ptr + off, res.to(tl.int32))


def _digit(labels: torch.Tensor, shift: int) -> torch.Tensor:
    return (labels.long() >> shift) & (int(BINS) - 1)


def _reference(labels: torch.Tensor, shift: int):
    """``(offsets, labels-in-rank-order)`` on the host, straight from the spec."""
    digit = _digit(labels, shift)
    cnt = torch.bincount(digit, minlength=int(BINS))
    bases = torch.cat([torch.zeros(1, dtype=torch.long), cnt.cumsum(0)[:-1]])
    seen = torch.zeros(int(BINS), dtype=torch.long)
    rank = torch.empty_like(labels, dtype=torch.long)
    for i in range(labels.numel()):
        d = int(digit[i])
        rank[i] = int(bases[d]) + int(seen[d])
        seen[d] += 1
    scattered = torch.zeros(labels.numel(), dtype=torch.long)
    scattered[rank] = labels.long()
    return rank, scattered


def _bases_row(labels: torch.Tensor, shift: int) -> torch.Tensor:
    """The prefix the ABI reads: ``BINS`` entries, padded to ``VEC_LEN``."""
    cnt = torch.bincount(_digit(labels, shift), minlength=int(BINS))
    bases = torch.cat([torch.zeros(1, dtype=torch.long), cnt.cumsum(0)[:-1]])
    row = torch.zeros(int(VEC_LEN), dtype=torch.int32)
    row[:int(BINS)] = bases.to(torch.int32)
    return row.to(torch.int32)


@pytest.mark.parametrize("mode", [0, 1, 2],
                         ids=["rank", "scatter", "scatter_iota"])
@pytest.mark.parametrize("num_warps", [1, 4])
@pytest.mark.parametrize("n,shift", [(128, 0), (1024, 0), (1024, 5)])
def test_stable_rank_entries(mode, num_warps, n, shift):
    torch.manual_seed(0)
    # Two 5-bit planes exist in every row, so the shift=5 case ranks the second
    # one instead of a plane that is uniformly zero.
    lo = torch.randint(0, int(BINS), (n,), dtype=torch.int32)
    hi = torch.randint(0, int(BINS), (n,), dtype=torch.int32)
    labels = lo | (hi << int(RADIX_BITS))
    bases = _bases_row(labels, shift)

    def to_dev(t):
        return t.to(DEVICE)

    out = torch.zeros(n, dtype=torch.int32).to(DEVICE)
    idx_base = n + 3
    _rank_kernel[(1,)](to_dev(labels), to_dev(bases), out,
                       N=n, SHIFT=shift, MODE=mode,
                       NW=num_warps, IDX_BASE=idx_base,
                       num_warps=num_warps, num_stages=1)

    rank, scattered = _reference(labels, shift)
    if mode == MODE_RANK:
        want = rank
    elif mode == MODE_SCATTER:
        want = scattered
    else:
        want = torch.zeros(n, dtype=torch.long)
        want[rank] = torch.arange(n, dtype=torch.long) + idx_base
    torch.testing.assert_close(out.cpu(), want.to(torch.int32),
                               msg=f"mode={mode} num_warps={num_warps} "
                                   f"n={n} shift={shift}")


def _load_05_sort():
    """Import the ``raw/tops/05-sort.py`` tutorial as a module (not a script)."""
    spec = importlib.util.spec_from_file_location("gcu_tle_05_sort",
                                                  _TOPS_DIR / "05-sort.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_sort_keeps_one_cta_per_sip():
    """The grid comes from ``sip_count``; extra rows must still sort.

    MRADIX is SIP-shared and not reentrant, so a launch must never have more
    CTAs than usable SIPs.  CI's runner is a VM on a reduced board reporting
    fewer SIPs, so this drives twice as many rows as SIPs through the host
    entry point and checks every one.
    """
    sort = _load_05_sort()
    sip = torch.gcu.get_device_properties(DEVICE.index).sip_count
    assert sort.GRID_SIZE == sip, "the grid must come from the device's sip_count"

    rows = 2 * sip
    n = 128
    torch.manual_seed(0)
    x = torch.randn((rows, n), device=DEVICE, dtype=torch.float32)
    out_v, out_i = sort.sort_last_dim(x)

    want_v, want_i = torch.sort(x.cpu(), dim=-1, stable=True)
    assert torch.equal(out_v.cpu(), want_v)
    assert torch.equal(out_i.cpu(), want_i)
