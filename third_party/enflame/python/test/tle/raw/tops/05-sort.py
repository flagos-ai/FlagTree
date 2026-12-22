"""
Stable sort / argsort over the last dimension on Enflame GCU400
===============================================================

Level-1 (L1-resident) stable LSD radix sort: one CTA owns one row segment and
keeps it in L1 for the whole radix loop, laid out like topsop's level-1 radix
sort (``topsop/lib/kernel/cc_kernel/sort/sort_kernel_impl_gcu400.h``):

    step   topsop                                    triton
    ----   ------                                    ------
    S1     cvtToUint + index fill -> L1              key transform + L1 store
    S2     for shift in 0, 5, ..., 5*(NPASS-1):
    S2a      unroll_radix_cntbase                    tl.histogram((key>>shift)&31)
    S2b      mradix_r_base + block_sum prefix        tle.cumsum(cnt, axis=0)
    S2c      mradix_w_base + unroll_radix_offset     stable_rank_scatter (.tops)
    S3     cvtToDst -> global                        inverse transform + store

S2c is the one step Triton cannot spell as hardware.  It is the stable group
rank of the shared device unit ``stable_rank.h.inc`` (see that file for the
contract), compiled beside this tutorial and linked into the kernel.  The fused
entry ranks and scatters in one pass, so the offsets never reach a row; the
rank itself stays the primitive, so argsort, top-k and moe_align share it and
differ only in what they scatter.

Padding lanes are pinned to the all-ones key and sort behind every real element
of every digit plane, so the visible range is exactly ``[0, N)`` and the
histogram needs no pad correction.  The padding only reaches the next whole
512 B key row: S2a hands that width to ``tl.histogram`` as a prefix mask, which
the fusion pass folds into the count's ``size_in``, and S2c hands the same width
to the rank as ``nvec``.  A power-of-two ``BLOCK_N`` therefore never costs whole
extra rows per pass (64x8193 is 25% faster from that alone).  The digit width is
tied to the MRADIX hardware register (5 bits), not tuned as a parameter.

Rows in (32768, 56832] take the non-power-of-two level-1 kernel
(``_sort_l1_nonpow2``): `tl.arange` forces a power-of-two row extent, so the
ping-pong rows are four separate rank-1 physical arenas of ``n_align`` lanes
(physical allocations have no power-of-two extent check and no ``alias=``),
S1/S3 walk them in 2048-lane tiles, S2a counts with the raw
``stable_rank_hist`` entry (no ``tl.histogram`` scratch) and S2c ranks/scatters
directly over ``n_align / 128`` key vectors.

Pass 0's index row is always the identity, so both level-1 kernels and level 2
call ``stable_rank_scatter_iota`` on pass 0: the entry generates
``idx_base + iota`` in registers instead of reading a staged index row, saving
the S1 index store and one full-row read on pass 0.  Later passes use
``stable_rank_scatter`` on the index row pass 0 wrote.

Level 2 (cluster-resident) runs the same radix loop on rows that do not fit in
one SIP's L1: one program is one cluster of six SIPs, the row lives in the
cluster shared buffer (CSB), each SIP owns 1/6 of the row and the six 32-bin
histograms meet in a 6x32 mailbox in that buffer.  That is topsop's level-2
layout (`sort_kernel_gcu400_level2_device_func`), and it raises the row limit
from the L1 limit (32768 power-of-two extent, 56832 non-power-of-two arenas)
to 262144 elements (the buffer holds two key rows and
two index rows, and Triton sizes a shared allocation with a power-of-two
shape).  `sort_last_dim` routes a row to L2 when it exceeds the L1 limit, or
when the caller asks for it.

L2 is the level-1 body with a `tle.shard_id` slice.  Only the steps that have
no Triton equivalent are raw entries; the rest are their level-1 Triton form:

  S1   the key transform (``_to_key``) and the row move from the global row
       into the SIP's CSB slice, as a ``S1_TILE``-lane tile loop: full tiles
       unmasked, only the tail tile carrying the ``nlive``/``nwrite`` prefix
       masks.
  S2a  the raw ``stable_rank_hist`` entry over the SIP's ``[sip*LPS, ...)``
       key-vector window, in its own one-warp ``tle.gpu.warp_specialize``
       worker: it is handed the window base and its width in whole 128-lane
       vectors (``nvec``), drives the MRADIX unit from the sub-thread named by
       ``tid`` (the partition start id; ``mradix_w_base`` -> ``mradix_cntbase``
       -> ``mradix_r_base``) and stores the 32 counts into this SIP's mailbox
       vector.  No digit tile and no partial tail row.
  S2b+S2c  a one-warp ``tle.gpu.warp_specialize`` worker: the six-cell
       exchange and the 32-bin prefix are Triton (``tle.cumsum``), and only
       the MRADIX rank+scatter is the raw ``stable_rank_scatter`` entry (the
       same entry level 1 uses, with ``tid`` = the partition start id).  Pass
       0 uses ``stable_rank_scatter_iota`` with ``idx_base = src_head`` -- the
       global index of lane 0 of this SIP's window -- so S1 does not write the
       index row at all.
  S3   the inverse transform (``_from_key``) and the row move back out, the
       same ``S1_TILE``-lane loop as S1.

``tle.distributed_barrier(mesh)`` between the stages is the cross-SIP
rendezvous, which lowers to ``gcu.cluster_barrier`` and then to
``tops_syncthreads`` -- the rendezvous of a whole cluster, i.e. the six SIPs
that make up one block here.  (``tl.debug_barrier`` is only
``tops_syncsubthreads``, the sub-threads of one SIP, so it cannot publish a
histogram to the other five SIPs.)

Usage
-----
    python 05-sort.py                     # reduced matrix (raw/tops CI case)
    python 05-sort.py --validate          # full L1 matrix + reduced L2 matrix
    python 05-sort.py --validate-l2       # full L2 correctness matrix (CI)
    python 05-sort.py --benchmark         # timing tables + CSV gates vs baseline
    python 05-sort.py --benchmark --update-baseline   # refresh the baselines
    python 05-sort.py --benchmark-l2 --dtype float32
                                          # level-2 timing table only
"""

import argparse
import shutil
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
import triton.experimental.tle.language.raw as tle_raw
from triton.experimental.tle.raw import dialect
from triton.language.core import builtin

DEVICE = triton.runtime.driver.active.get_active_torch_device()

# One digit per pass.  The GCU MRADIX register is a 32-bin unit; 5 bits per
# pass is the hardware radix width, not a free tuning knob.
RADIX_BITS = 5

# Warps per CTA.  S1 (L3->L1) and S3 (L1->L3) are bandwidth-bound and gain
# nothing, but S2 -- the radix loop, and the dominating part -- is a scan +
# histogram + rank per pass, so more warps are worth supporting.
#
# S2c's entry needs the whole 32-bin prefix in the sub-thread that drives
# MRADIX (sub-thread 0), and `tl.histogram`/`tle.cumsum` keep the counts and
# prefix one slice per sub-thread (32 bins over 4 warps = 8 each).  The entry
# asserts `bases_dim0 >= 32`, so a sliced value must never reach it.  Rather
# than staging the prefix in a shared row (a store + a barrier per pass),
# `_whole_prefix` replicates it: broadcasting the 32 bins to one copy per
# sub-thread makes every sub-thread's own buffer a whole contiguous 32-bin row
# (`dim0 == 32` at 1, 2 and 4 warps -- measured), so the value crosses the same
# `ptr + dim0 + stride0` ABI it does at num_warps == 1, with no staging, no
# fence, and no kernel-side branch on the warp count.
#
# 1 stays the default because more warps do not pay: S1/S3 are stream copies
# and S2 is one 32-bin scan plus a rank per pass.  Measured
# (nw=1 -> 2 -> 4, fp32): 1024x512 0.139/0.888/0.931 ms (0.139/0.523/0.574
# fp16), 256x4096 0.108/0.291/0.301 (0.061/0.170/0.176 fp16), 64x16384
# 0.091/0.142/0.143 (0.056/0.086/0.086 fp16).  Rows are the parallel axis
# (one CTA per SIP), so the row-short shapes pay the fences most.
NUM_WARPS = 1

# ---------------------------------------------------------------------------
# GCU400 launch geometry and row budgets
# ---------------------------------------------------------------------------
# The chip is 4 clusters (SIC) of 6 SIPs each, 24 SIPs in all.  A SIP is one
# hardware thread and the unit a plain `grid=(G,)` launch fills; a cluster is
# the unit a `tle.device_mesh({"block_cluster": [...]})` launch fills, and on
# that path the grid is a *cluster* count (see `L2_*` below and the skill's
# cluster-launch reference).
#
# All three come from the driver, not from a hardcoded full card, for the same
# reason `GRID_SIZE` does: CI's runner is a VM on a reduced/virtualized board,
# which exposes fewer SIPs -- and the cluster launch has to be sized to what
# the board actually fills.  The mapping is the driver's own: `sip_count` is the
# total (one CTA per SIP for level 1), `multi_processor_count` is the number of
# SICs (clusters) and `max_threads_per_multi_processor` the hardware threads per
# SIC (SIPs per cluster, i.e. the cluster mesh width).  `main()` prints them so a
# CI log shows the reduced-board numbers.
_PROPS = torch.gcu.get_device_properties(DEVICE.index)
GCU400_CLUSTERS = _PROPS.multi_processor_count          # SIC: cluster count
GCU400_SIPS_PER_CLUSTER = _PROPS.max_threads_per_multi_processor  # SIPs / SIC

# One CTA per SIP: MRADIX's state (mradix_w_base/offset, cntbase) is SIP-shared
# and not reentrant, so co-resident CTAs corrupt each other's rank.  A reduced
# or virtualized board exposes fewer SIPs than a full card (CI's runner does),
# so take the count from the driver instead of hardcoding 24.  A
# two-program-per-SIP schedule would need DSM <= 448KB and is not compiled
# correctly for this kernel today either.
GRID_SIZE = _PROPS.sip_count

# The two memory sizes a row can live in, from the topsop GCU400 sort host
# (`GCU_VDMEM_SIZE` / `GCU_CSB_SIZE` in
# topsop/lib/kernel/cc_kernel/sort/sort_host_gcu400.tops): one SIP's L1 (VDMEM)
# and one cluster's shared buffer (CSB).
GCU400_VDMEM_BYTES = 896 * 1024      # 0xE0000
GCU400_CSB_BYTES = 6 * 1024 * 1024   # 0x600000

# Live 32-bit rows per sorted row: two key rows and two index rows, ping-ponged
# across the radix passes.  This is topsop's `space_nums` (4 for a 32-bit key);
# same divisor, same two buffers.
SORT_ROWS_PER_ROW = 4


def _floor_pow2(v):
    """Largest power of two ``<= v`` (``tl.arange`` needs a power-of-two extent)."""
    return 1 << (v.bit_length() - 1)


# Largest row that fits one SIP's L1: topsop divides VDMEM by the live rows and
# the key width (57344 elements).  Triton's `tl.arange(0, BLOCK_N)` forces a
# power-of-two extent, so the usable ceiling is the floor power of two --
# 32768.  That is the measured maximum too: BLOCK_N = 32768 compiles and is
# correct, while BLOCK_N = 65536 asks for 1376256 B and fails with
# `OutOfResources: dsm memory, Hardware limit: 917504`.
L1_POW2_MAX = _floor_pow2(GCU400_VDMEM_BYTES // (SORT_ROWS_PER_ROW * 4))
# Non-power-of-two L1 rows use four rank-1 physical arenas (no 2**k extent
# check) and a tiled S1/S2c/S3 loop; the production cap measured on GCU400 is
# 56832 lanes.  Four arenas of 56832 32-bit lanes need 4 x 227328 B (each
# physical allocation rounds up to a 2 KiB boundary) plus the 2 KiB count cell,
# which fits the 917504 B (896 KiB) VDMEM; the next 128-lane vector (57344)
# asks for 919552 B and fails `OutOfResources`.  The row is rounded to whole
# 128-lane key vectors, so the host budget check works on `n_align`.
L1_NONPOW2_MAX = 56832
# Legacy name kept for the L1 buffer limit documented in references/sort-l2.md;
# the automatic level-1 route now covers the non-power-of-two path too.
DEFAULT_MAX_BLOCK_N = L1_NONPOW2_MAX

# ---------------------------------------------------------------------------
# Key transform: value bits -> order preserving unsigned key
# ---------------------------------------------------------------------------

@triton.jit
def _to_key(x):
    """Monotone ascending unsigned key of ``x`` (bit-exact, dtype generic)."""
    x_ty = x.dtype
    nbits: tl.constexpr = x_ty.primitive_bitwidth
    utype = tl.dtype(f"uint{nbits}")
    u = x.to(utype, bitcast=True)

    if x_ty.is_floating():
        hi: tl.constexpr = 1 << (nbits - 1)
        s = u >> (nbits - 1)
        m = tl.where(s != 0, tl.full((1,), 0xFFFFFFFF, utype),
                     tl.full((1,), hi, utype))
        u = u ^ m
    elif x_ty.is_int_signed():
        u = u ^ tl.full((1,), 1 << (nbits - 1), utype)
    return u


@triton.jit
def _from_key(k, out_dtype):
    """Inverse of ``_to_key`` (used to restore the value after sorting)."""
    nbits: tl.constexpr = k.dtype.primitive_bitwidth
    utype = tl.dtype(f"uint{nbits}")
    if out_dtype.is_floating():
        hi: tl.constexpr = 1 << (nbits - 1)
        s = k >> (nbits - 1)
        m = tl.where(s != 0, tl.full((1,), hi, utype),
                     tl.full((1,), 0xFFFFFFFF, utype))
        k = k ^ m
    elif out_dtype.is_int_signed():
        k = k ^ tl.full((1,), 1 << (nbits - 1), utype)
    return k.to(out_dtype, bitcast=True)


# ---------------------------------------------------------------------------
# Device unit: the stable group rank (`stable_rank.h.inc`)
# ---------------------------------------------------------------------------
#
# 05-sort.tops only pins the shared device units.  `extra_flags` gives topscc the
# include path (the source is compiled from a temporary copy) and
# `extra_source_files` puts the shared text into the Triton cache key.
_TOPS_DIR = Path(__file__).resolve().parent
_SORT_TOPS = _TOPS_DIR / "05-sort.tops"
_SHARED_TOPS = _TOPS_DIR / "stable_rank.h.inc"
_TOPS_FLAGS = [f"-I{_TOPS_DIR}"]

#: One key vector: 128 32-bit lanes = 512 B.
L2_VEC_LEN = 128
VEC_LEN = tl.constexpr(L2_VEC_LEN)


@dialect(name="tops", file=_SORT_TOPS,
         extern_func_name="stable_rank_scatter",
         extra_flags=_TOPS_FLAGS, extra_source_files=[_SHARED_TOPS],
         deferred=True)
def _edsl_stable_rank_scatter(*args, **kwargs):
    """``stable_rank_scatter(dst0, dst1, src0, src1, bases, nvec, shift,
    radix_bits, tid)`` with ``output_indices=[0, 1]``: rank and scatter in one
    pass, so the offsets never reach a row.  L1 and L2 share this entry; ``tid``
    selects the sub-thread that drives MRADIX (0 for a single-SIP launch, the
    warp-specialize worker partition's start id for L2 S2c)."""
    ...


@dialect(name="tops", file=_SORT_TOPS,
         extern_func_name="stable_rank_scatter_iota",
         extra_flags=_TOPS_FLAGS, extra_source_files=[_SHARED_TOPS],
         deferred=True)
def _edsl_stable_rank_scatter_iota(*args, **kwargs):
    """``stable_rank_scatter_iota(dst0, dst1, src0, bases, nvec, idx_base,
    shift, radix_bits, tid)`` with ``output_indices=[0, 1]``: pass 0's scatter,
    where the second payload row is the identity ``idx_base + iota`` generated in
    registers instead of loaded from a staged index row."""
    ...


@dialect(name="tops", file=_SORT_TOPS,
         extern_func_name="stable_rank_hist",
         extra_flags=_TOPS_FLAGS, extra_source_files=[_SHARED_TOPS],
         deferred=True)
def _edsl_stable_rank_hist(*args, **kwargs):
    """``stable_rank_hist(cnt_row, keys, nvec, shift, radix_bits, tid)`` with
    ``output_indices=[0]``: the 32-bin digit histogram of ``nvec`` 128-lane
    vectors, counted by the MRADIX unit (``mradix_cntbase`` ->
    ``mradix_r_base``).  One masked 32-lane vector store lands the counts.
    ``tid`` is the sub-thread that drives MRADIX -- the S2a worker partition's
    start id, the same convention as ``stable_rank_scatter``."""
    ...


@triton.jit
def _whole_prefix(prefix, NW: tl.constexpr, BINS: tl.constexpr):
    """Replicate a ``BINS``-bin prefix into one whole copy per sub-thread.

    ``tle.cumsum`` and ``tl.histogram`` answer one slice per sub-thread, so the
    raw rank entry -- which requires ``bases_dim0 >= BINS`` in one contiguous
    row -- would see only its own slice.  Broadcasting the value to ``NW``
    copies makes every sub-thread's buffer a whole ``BINS``-lane row, so the
    entry reads the value through the ordinary tensor operand ABI at any
    ``num_warps``.  At ``NW == 1`` the broadcast is a pure layout operation --
    one copy at zero width is the value itself, no instruction -- which is the
    default launch width.  A wider launch does materialise the copies, and that
    is still cheaper than staging the prefix in a shared row (a store plus a
    barrier).
    """
    return tl.reshape(tl.broadcast_to(tl.reshape(prefix, (1, BINS)), (NW, BINS)),
                      (NW * BINS,))


@triton.jit
def _barrier(mesh, USE_CLUSTER: tl.constexpr):
    """The ordering primitive the launch kind calls for.

    ``USE_CLUSTER`` is the L2 (cluster-launch) kernel: one program is one
    cluster of six SIPs, and ordering across them needs the block-wide
    rendezvous, ``tle.distributed_barrier(mesh)`` -> ``gcu.cluster_barrier`` ->
    ``tops_syncthreads``.  ``tl.debug_barrier`` is only ``tops_syncsubthreads``
    (the sub-threads of one SIP), so it cannot publish a histogram to the other
    five SIPs.

    The L1 kernel is a plain launch: one program is one SIP, so what its raw
    entries need is the sub-thread barrier, ``tl.debug_barrier``; it passes
    ``mesh=None`` and that path never touches the argument.

    ``USE_CLUSTER`` is a constexpr, so each kernel folds to exactly one of
    the two and no runtime branch reaches IR.  Both are also safe to call when
    the region has a single warp: ``TleToTritonGCUPass`` drops a
    ``gpu.barrier`` whose enclosing region runs on one sub-thread (the
    cluster-barrier path is unaffected -- it is a different op), so there is no
    need to guard the call sites with ``num_warps > 1``.
    """
    if USE_CLUSTER:
        tle.distributed_barrier(mesh)
    else:
        tl.debug_barrier()


@triton.jit
def _l2_ws_noop():
    """No-op function used as the empty default region of warp_specialize.

    An empty default region (only ``ttg.warp_yield``) marks an in-place reuse
    ``tle.gpu.warp_specialize``: worker partitions run on the kernel's own
    warps in declaration order from warp 0.  S2a and S2b+S2c need only one
    warp, so each WS has a single 1-warp work partition and the remaining
    kernel warps run the empty default region and fall through.
    """
    pass


@triton.jit
def _l2_s2a_ws_worker(mbox, ksrc, mcell, src_head, nvec, shift,
                      TID: tl.constexpr, RADIX: tl.constexpr):
    """S2a on the reuse worker partition's single sub-thread: raw MRADIX count.

    The in-place reuse worker is the first worker partition, so its start id
    is warp 0 (``TID=0``) -- the same convention ``stable_rank_scatter`` uses
    for S2c.  The remaining kernel warps run the empty default region.  The counts
    land in this SIP's mailbox cell straight out of the MRADIX registers; the
    cluster barrier after the WS makes them visible to the whole cluster.  The
    count and the scatter must walk the same ``[sip*LPS, ...)`` window (see
    ``_l2_lps``).
    """
    tle_raw.call(
        _edsl_stable_rank_hist,
        [tle.gpu.local_ptr(mbox, (mcell,)),
         tle.gpu.local_ptr(ksrc, (src_head,)),
         nvec, shift, RADIX, TID],
        output_indices=[0])


@triton.jit
def _l2_s2c_ws_worker(mbox, vsrc, isrc, vdst, idst, sip, src_head, nvec,
                      TID: tl.constexpr, VEC_LEN: tl.constexpr,
                      SIPS: tl.constexpr, BINS: tl.constexpr,
                      SHIFT: tl.constexpr, RADIX: tl.constexpr,
                      IOTA: tl.constexpr):
    """S2b + S2c on the reuse worker partition's single sub-thread, in Triton.

    The worker owns exactly one warp (warp 0 of the in-place reuse WS), so the
    whole 32-bin row lives on this one sub-thread: the six masked DSM loads
    from the mailbox, the two running sums (``total`` over the cluster,
    ``earlier`` over the SIPs before this one), the 32-bin exclusive prefix
    and the rank + scatter are all ordinary Triton or a single raw call.  This
    is the level-1 body's shape (``tl.histogram`` -> ``tle.cumsum`` ->
    ``stable_rank_scatter``) with the histogram replaced by the six-cell
    cluster exchange -- which is the point: a rank-1 32-lane ``tle.cumsum`` at
    ``num_warps=4`` always takes the master-thread path (``deslice`` +
    ``gpu.barrier`` + serial scan + ``slice``), but inside this one-warp
    partition it is the same single 32-lane scan level 1 uses.

    Only the MRADIX rank+scatter stays hardware, through
    ``stable_rank_scatter`` (the same entry level 1 uses): that entry's guard
    is ``subThreadIdx.x == tid`` with ``tid`` = this partition's start id,
    which is warp 0 (``TID=0``) in the in-place reuse layout.  The base
    crosses the ordinary tensor-operand ABI and, at one warp, ``dim0`` is the
    whole 32 bins, so no ``_whole_prefix`` replication is needed.

    The cluster barriers stay outside the WS: the caller publishes the mailbox
    before it and reads the scattered row after it.
    """
    blane = tl.arange(0, BINS)
    total = tl.zeros((BINS,), tl.int32)
    earlier = tl.zeros((BINS,), tl.int32)
    # Unrolled on purpose: a runtime `range` carries `total`/`earlier` through
    # loop TAR spill buffers (memref<32xi32> alloc + tar_load/tar_store per
    # iteration); `tl.static_range` turns the six cells into constant offsets
    # (`getMemRefBasePtr` strided path, `cluster-launch.md` §4.3) and keeps both
    # sums in registers.  Measured: 128x65536 f32 2.720 -> 2.600 ms (-4.4%),
    # int8 0.976 -> 0.944 ms, 64x131072 f32 -2.6%, 32x262144 f32 -1.3%.
    for j in tl.static_range(0, SIPS):
        cj = tl.load(tle.gpu.local_ptr(mbox, (j * VEC_LEN + blane,)))
        total += cj
        earlier += tl.where(j < sip, cj, 0)
    pre, _ = tle.cumsum(total, axis=0)
    bases = tle.gpu.memory_space((pre + earlier).to(tl.uint32), "register")
    if IOTA:
        # Pass 0: the index row is the identity over the whole row, so this
        # SIP's window generates `src_head + iota` instead of loading `isrc`.
        tle_raw.call(
            _edsl_stable_rank_scatter_iota,
            [tle.gpu.local_ptr(vdst, (0,)),
             tle.gpu.local_ptr(idst, (0,)),
             tle.gpu.local_ptr(vsrc, (src_head,)),
             bases, nvec, src_head, SHIFT, RADIX, TID],
            output_indices=[0, 1])
    else:
        tle_raw.call(
            _edsl_stable_rank_scatter,
            [tle.gpu.local_ptr(vdst, (0,)),
             tle.gpu.local_ptr(idst, (0,)),
             tle.gpu.local_ptr(vsrc, (src_head,)),
             tle.gpu.local_ptr(isrc, (src_head,)),
             bases, nvec, SHIFT, RADIX, TID],
            output_indices=[0, 1])


# ---------------------------------------------------------------------------
# Level 2: cluster-resident radix sort
# ---------------------------------------------------------------------------
#
# A row past the L1 limit is sorted by one cluster of six SIPs.  The row lives
# in the cluster shared buffer (CSB) instead of one SIP's L1, and every SIP
# addresses that buffer with the same base -- which is what makes a scatter
# compute its destination once for the whole row instead of once per SIP.
#
# The buffer is an ordinary `tle.gpu.alloc` row carrying the
# `ttg.local_alloc.mesh_share` marker: the backend keeps one cluster-wide copy
# at a constant offset instead of a per-SIP replica, and every `local_ptr` into
# it is then the same address in all six SIPs.  The backend has shipped that
# allocation form for a while (it is what `tle.pipe` and `tle.remote` allocate
# through), but TLE's Python surface has no kwarg for it, so the marker is set
# on the handle here; `_mesh_share` is the whole of the level-2-specific device
# plumbing, and the collector that sizes the pool reads the same attribute.
#
# The staged steps are: S1 and S3 as Triton tile loops (`_to_key`/`_from_key`
# plus a `tl.store`), and S2a + S2b+S2c each in a one-warp
# `tle.gpu.warp_specialize` worker.  S2a is the raw `stable_rank_hist` count
# entry (see the S2a block below); in S2b+S2c the only raw part is the MRADIX
# rank+scatter entry `stable_rank_scatter` in `stable_rank.h.inc` (with `tid`
# = the partition start id).  S2a
# counts this SIP's `[sip*LPS, ...)` window by key vector and lands the 32
# counts in its own mailbox vector.
# The block-wide barrier between them is Triton's own
# `tle.distributed_barrier(mesh)`.  The six-way
# split is plain SPMD: every SIP runs this body with the same tensor shapes and
# takes its slice of the row from `tle.shard_id`, so no device code knows about
# SIPs.  The six 32-bin histograms meet in a 6x32 mailbox in the same buffer,
# one barrier apart, and S2c gets the row pointer shifted to the SIP's slice so
# the global ranks are written exactly once.
#
# The buffer holds two key rows and two index rows of 32 bits, and Triton sizes
# a shared allocation with a power-of-two shape, so the widest row is 262144
# elements (~4 MiB); the row is rounded up to whole 512 B key vectors, so the
# lanes in [N, N_ALIGN) are pads that sort behind every real element.
_L2_MESH = tle.device_mesh(
    {"block_cluster": [("cluster_x", GCU400_SIPS_PER_CLUSTER)]})
# One program is one cluster, so the launch geometry is the two GCU400
# constants above: GCU400_SIPS_PER_CLUSTER SIPs of one cluster cooperate, and
# GCU400_CLUSTERS programs cover the whole card; more programs only queue
# behind them.  Both come from the driver, so a reduced board launches fewer
# (see the constants' comment).
L2_SIPS = GCU400_SIPS_PER_CLUSTER
# Constexpr copy of the cluster width for device code: `@triton.jit` globals
# must be `tl.constexpr` instances, and the host keeps the plain int.
L2_SIPS_CONST = tl.constexpr(L2_SIPS)
L2_BLOCKS = GCU400_CLUSTERS
# Mailbox cells: the cluster's SIP count rounded up to a power of two (six on a
# full card, so eight).  A power-of-two extent is what Triton needs for the
# allocation; the cells past `L2_SIPS` are never addressed.
L2_MBOX_CELLS = tl.constexpr(triton.next_power_of_2(L2_SIPS))
# Warps per CTA on the cluster launch.  S1/S3 use the extra sub-threads:
# Triton splits each `S1_TILE` tile of the tile loop across them, the same
# parallelism topsop gets by striping the row over
# `blockDim.x * DEFAULT_SUBTHREAD_NUM = 24` workers.  The radix entries do not:
# S2a/S2b+S2c run in the one-warp `tle.gpu.warp_specialize` workers below.
#
# Measured: S1+S3 alone is 0.147 ms on 128x65536 f32 at nw=4.
L2_NUM_WARPS = 4
# S2a and S2b+S2c run in in-place reuse `tle.gpu.warp_specialize` workers
# configured with one warp each (empty no-op default region), while the rest
# of the kernel keeps `L2_NUM_WARPS` (S1/S3 unchanged).  Each WS has a single
# 1-warp work partition that reuses kernel warp 0 (start id 0, raw `TID` = 0);
# the remaining three kernel warps run the empty default region.  The launch
# stays `num_warps=4` (`ttg.total-num-warps=4`).  One warp is
# what makes the whole 32-bin row land on a single sub-thread, so
# `tle.cumsum` is the cheap single 32-lane scan instead of the master-thread
# path it takes at the launch width (see the S2b block), and the count's
# mailbox write is the raw MRADIX one instead of a shared 32-lane bounce.  The
# cluster barriers stay outside the WS calls, in the launch partition.
# The per-SIP slice is rounded up to this many lanes, so the six-way split
# wastes at most 127 lanes (one 512 B key vector) per SIP.  That quantum is
# also what the count and the scatter walk, and both are paid per 128-lane
# vector, so a tighter split is directly cheaper: at 64K it is 86 vectors
# instead of the 88 a 1024-lane quantum gives.
L2_SPAN_QUANTUM = 128
# The count and the scatter must share one partition of each row, because S2b
# adds up the counts of the SIPs *before* this one: the ranks are only right
# when this SIP's elements really do follow the elements of SIPs 0..sip-1.  The
# partition is a contiguous window of whole 128-lane key vectors per SIP (see
# `_l2_lps`), which is also what lets it be balanced: a whole-tile split could
# only round the tile count up six ways, wasting 3.125% of every pass on the
# benchmark shapes.
#
# The raw count entry (`stable_rank_hist`) addresses that window directly by
# key vector: it is handed the window base and the number of whole 128-lane
# vectors (`nvec`), so the balanced partition needs no power-of-two lane tile
# and no prefix mask.
def _l2_lps(n_align):
    """Key vectors per SIP in the count/scatter partition -- a *compile-time*
    value.

    This is topsop's ``loop_per_sip = uint_cnt / thread_num``: SIP ``i`` owns
    the *contiguous* vector window ``[i*lps, (i+1)*lps)`` clipped at the row, so
    the six-way split wastes at most ``6*lps - nvec`` vectors rather than the
    ``ceil(nvec/lps)*lps`` an even chunk would -- 0.2% to 0.8% on the benchmark
    shapes instead of the 3.125% a whole-tile split costs.

    It must come from the row's real ``n_align``, not the power-of-two
    ``BLOCK_N``: a row just over a power of two (``N=65537`` needs
    ``BLOCK_N=131072`` but is ``n_align=65664`` lanes) would otherwise give every
    SIP the window of a double-width row and pay 2x on the stage that is ~80% of
    the kernel.  The launcher knows ``n_align``, so it passes the result in as a
    constexpr; the kernel's runtime ``NVEC = N_ALIGN / 128`` is the same number.
    """
    return -(-(n_align // L2_VEC_LEN) // L2_SIPS)


# Largest row: two key + two index rows of BLOCK_N 32-bit lanes must fit the
# 6 MiB cluster buffer, and BLOCK_N is the next power of two of N_ALIGN.  Same
# division as level 1, one level up: CSB / live rows / 4 bytes = 393216
# elements, floored to the power-of-two extent 262144.
L2_MAX_N = _floor_pow2(GCU400_CSB_BYTES // (SORT_ROWS_PER_ROW * 4))


@builtin
def _mesh_share(buf, _semantic=None):
    """Mark a shared allocation as one cluster-wide copy (no per-SIP replica).

    Same attribute the backend's `mesh_share` lowering looks for; without it a
    shared allocation inside a cluster launch is replicated per SIP, which is
    exactly what a cross-SIP scatter cannot use.
    """
    buf.handle.set_attr("ttg.local_alloc.mesh_share",
                        _semantic.builder.get_bool_attr(True))
    return buf


def l2_plan(n, vec_elems=128):
    """``(n_align, block_n, span)`` for a row of ``n`` elements.

    ``n_align`` is the row rounded up to whole 512 B key vectors -- the sorted
    universe, pads included -- ``block_n`` the power-of-two buffer extent, and
    ``span`` the width of one SIP's slice.  SIP ``s`` starts at lane
    ``s * span`` and its slice is clipped at ``n_align``: six slices of
    ``ceil(n_align / 6)`` lanes, rounded up the same way.

    ``vec_elems`` is one source vector in elements (512 B of the input dtype).
    Rounded up to it, every slice starts on a source-vector boundary, which is
    what lets the S1/S3 pass move whole 512 B vectors (topsop's
    ``sort_dims_align = AlignUp(sort_dims, vlen * thread_num)``).  At 32-bit
    input it is 128 lanes and the rounding is a no-op.
    """
    n_align = -(-n // L2_VEC_LEN) * L2_VEC_LEN
    span = -(-n_align // L2_SIPS)
    span = -(-span // L2_SPAN_QUANTUM) * L2_SPAN_QUANTUM
    span = -(-span // vec_elems) * vec_elems
    return n_align, triton.next_power_of_2(n_align), span


@triton.jit(do_not_specialize=["N", "N_ALIGN", "n_seg"])
def _sort_l2_radix(
    in_ptr, out_val_ptr, out_idx_ptr,
    N, N_ALIGN, n_seg,
    DESC: tl.constexpr,
    BLOCK_N: tl.constexpr,       # power-of-two buffer extent, >= N_ALIGN
    SPAN: tl.constexpr,          # lanes per SIP slice, a multiple of 128
    LPS: tl.constexpr,           # key vectors per SIP in count/scatter (see _l2_lps)
    RADIX_BITS: tl.constexpr,
    mesh: tl.constexpr,
    # Warps per CTA as a constexpr, the launch's `L2_NUM_WARPS`.  The WS
    # workers reuse these warps in place and start at warp 0, so the raw
    # entries get `TID=0` (see `stable_rank_hist` / `stable_rank_scatter`).
    NW: tl.constexpr = 4,
):
    """One row per cluster: S1 + radix passes + S3, the level-1 body six times.

    ``tle.shard_id`` is the SIP coordinate: every SIP runs the same program with
    the same shapes and offsets its row pointers by its own slice, so the body
    below is written once.  ``n_seg`` rows are dealt round robin over the
    ``num_programs`` clusters.

    S1/S3 are a Triton tile loop over the SIP's slice (`_to_key` / `_from_key`
    plus a masked store, see `S1_TILE`); S2a (raw `stable_rank_hist`) and
    S2b+S2c (Triton exchange/prefix, raw `stable_rank_scatter`) each run in
    its own one-warp `tle.gpu.warp_specialize` worker.  ``num_warps`` is 4
    (see ``L2_NUM_WARPS``): Triton splits each S1/S3 tile over the sub-threads.
    """
    KEY_DTYPE: tl.constexpr = tl.uint32
    IDX_DTYPE: tl.constexpr = tl.int32
    SIPS: tl.constexpr = L2_SIPS_CONST
    # The cluster histogram mailbox: one whole 512 B vector per SIP, so a SIP's
    # 32 counts (`1 << RADIX_BITS` of them) sit at `sip * VEC_LEN` and the
    # worker reads them back with a masked 32-lane vector access, reading what
    # the count entry wrote.
    # Eight cells keep the extent a power of two.  The cluster width itself is a
    # driver value (`SIPS`, not always six), so the extent is the power-of-two
    # ceiling of that width instead of a literal 8.
    MBOX: tl.constexpr = L2_MBOX_CELLS * VEC_LEN
    # One bin count per digit (`1 << RADIX_BITS`): the lane extent of a
    # histogram / prefix vector and the width the six-cell exchange walks.
    BINS_C: tl.constexpr = 1 << RADIX_BITS

    x_ty = in_ptr.dtype.element_ty
    nbits: tl.constexpr = x_ty.primitive_bitwidth
    NPASS: tl.constexpr = (nbits + RADIX_BITS - 1) // RADIX_BITS

    # The cluster shared key/index rows.  `mesh_share` is what makes them one
    # copy with one address in every SIP (see the block comment).
    vbuf = tle.gpu.alloc([2, BLOCK_N], dtype=KEY_DTYPE, scope=tle.gpu.smem)
    ibuf = tle.gpu.alloc([2, BLOCK_N], dtype=IDX_DTYPE, scope=tle.gpu.smem)
    mbox = tle.gpu.alloc([MBOX], dtype=IDX_DTYPE, scope=tle.gpu.smem)
    _mesh_share(vbuf)
    _mesh_share(ibuf)
    _mesh_share(mbox)

    sip = tle.shard_id(mesh, "cluster_x")  # type: ignore[arg-type]
    head = sip * SPAN

    # This SIP's S1/S3 slice: `SPAN` lanes, which `l2_plan` rounded up to whole
    # source vectors (512 B of the input dtype), so the slice starts on a vector
    # boundary.  `NLIVE` are real elements, the rest is the [N, N_ALIGN) pad
    # band.  The slice may run past `N_ALIGN` by up to one source vector; those
    # lanes are still inside the power-of-two key rows and nothing reads them
    # (the count/scatter window stops at `NVEC` key vectors).
    nlive = tl.maximum(tl.minimum(N - head, SPAN), 0)
    # The lanes of the slice that belong to the key rows: the six slices overlap
    # at the row end (`6 * SPAN >= N_ALIGN`), and the last SIP's slice must stop
    # at `N_ALIGN` or its pad band would run past the key rows.  S1 fills
    # [NLIVE, nwrite) with the all-ones key; everything at or past `nwrite` in
    # the slice is past the key rows and gets no write at all.
    nwrite = tl.maximum(tl.minimum(N_ALIGN - head, SPAN), 0)
    # S1/S3 walk the slice in `S1_TILE`-lane tiles.  `SPAN` is not a power of two
    # (65536 rows -> 11008), which `tl.arange` rejects, so the tile is a fixed
    # power of two and the last one carries the prefix masks.  The loop bound is
    # a runtime `range` on purpose: `tl.static_range` unrolls the tiles and is
    # measurably slower on the wide rows.  Keeping the tile smaller than the
    # slice is what keeps the register/DSM footprint from growing with the row:
    # one `next_pow2(SPAN)` tile does not fit at 262144 rows (DSM OOM), and
    # larger tiles (16384/32768) lose on the 131072/262144-row shapes.
    S1_TILE: tl.constexpr = 8192
    S1_NT: tl.constexpr = (SPAN + S1_TILE - 1) // S1_TILE

    # The count/scatter partition: `LPS` contiguous key vectors of the row per
    # SIP, SIP 0 first.  This is topsop's `loop_per_sip`, and it is the same
    # window for both stages by construction, which is the invariant S2b
    # depends on (see the block comment at `_l2_lps`).
    NVEC = N_ALIGN // VEC_LEN
    sip_vec = sip * LPS
    # A short row leaves the tail SIPs with `sip_vec >= NVEC` and `nvec == 0`,
    # and the entry must never be handed a pointer past the row (it would
    # compute a base outside the buffer even though it touches nothing).
    nvec = tl.maximum(tl.minimum(sip_vec + LPS, NVEC) - sip_vec, 0)
    src_head = tl.minimum(sip_vec, NVEC) * VEC_LEN
    # This SIP's mailbox cell, 512 B aligned: the counts of one SIP land in the
    # first 32 lanes of that vector, which S2b reads back.
    mcell = sip * VEC_LEN

    # `tl.program_id(0)` is the *block* id, not the cluster id: the cluster
    # launch adds the `cluster_x` axis, so the hardware block is
    # `cluster * SIPS + sip` and `tle.shard_id` is `program_id % SIPS` (see
    # `tle/language/distributed.py`).  The grid is a cluster count
    # (`num_programs == grid * SIPS`), so both sides divide by SIPS.
    pid = tl.program_id(0) // SIPS
    nclusters = tl.num_programs(0) // SIPS
    nrows = tl.cdiv(n_seg - pid, nclusters)

    for r in range(0, nrows, 1):
        seg = pid + r * nclusters
        base = seg * N

        # S1: L3 -> registers -> cluster buffer, with the key transform inline
        # (topsop cvtToUint).  Each SIP writes its own slice; together they lay
        # down the whole key and index rows.  Lanes in [N, N_ALIGN) are pads and
        # get the all-ones key, so they sort behind every real element.
        #
        # Plain Triton: a `S1_TILE`-lane tile loop over the slice, `nlive` marks
        # the real elements and `nwrite` where the key rows stop.
        #
        # The full tiles carry no mask at all and only the tail tiles do.  A
        # masked tile lowers to `vector.maskedload` + `arith.select` on every
        # tile, and at `L2_NUM_WARPS=4` that costs a few percent on the wide
        # 32-bit rows; leaving `nt_full` unmasked keeps the mask cost to the
        # tail tiles.
        nt_full = tl.maximum((nlive + (S1_TILE - 1)) // S1_TILE - 1, 0)
        for t in range(0, nt_full):
            slane = t * S1_TILE + tl.arange(0, S1_TILE)
            skey = _to_key(tl.load(in_ptr + base + head + slane)).to(KEY_DTYPE)
            if DESC:
                skey = skey ^ tl.full((1,), 0xFFFFFFFF, KEY_DTYPE)
            tl.store(tle.gpu.local_ptr(vbuf.slot(0), (head + slane,)), skey)
        for t in range(nt_full, S1_NT):
            slane = t * S1_TILE + tl.arange(0, S1_TILE)
            svalid = slane < nlive
            swrite = slane < nwrite
            sraw = tl.load(in_ptr + base + head + slane, mask=svalid, other=0)
            skey = _to_key(sraw).to(KEY_DTYPE)
            if DESC:
                skey = skey ^ tl.full((1,), 0xFFFFFFFF, KEY_DTYPE)
            skey = tl.where(svalid, skey, tl.full((1,), 0xFFFFFFFF, KEY_DTYPE))
            tl.store(tle.gpu.local_ptr(vbuf.slot(0), (head + slane,)), skey,
                     mask=swrite)
        _barrier(mesh, USE_CLUSTER=True)

        # S2: the per-digit radix loop (topsop's shift loop).
        for p in tl.static_range(0, NPASS):
            src = p % 2
            dst = 1 - src
            shift = p * RADIX_BITS

            # S2a: histogram of this SIP's key-vector window (topsop
            # unroll_radix_cntbase), one count per bin, then one masked
            # 32-lane store into this SIP's mailbox cell.  It runs in a
            # single 1-warp in-place reuse `tle.gpu.warp_specialize` worker
            # (`_l2_s2a_ws_worker`, warp 0); the other three kernel warps run
            # the empty default region, so the count's mailbox write stays the
            # raw MRADIX store.
            #
            # The raw entry is handed the SIP's window base (`src_head`) and
            # its width in whole key vectors (`nvec`), i.e. the balanced
            # `[sip*LPS, ...)` window clipped at the row.  It drives the MRADIX
            # unit from the sub-thread named by `TID` (warp 0 after in-place
            # reuse) -- `mradix_w_base`, `mradix_cntbase` per 128-lane vector,
            # `mradix_r_base` -- and stores the 32 counts into the first lanes
            # of this SIP's mailbox vector.  No digit tile and no partial tail
            # row: the entry addresses key vectors directly (see `_l2_lps`).
            tle.gpu.warp_specialize(
                [(_l2_ws_noop, ()),
                 (_l2_s2a_ws_worker,
                  (mbox, vbuf.slot(src), mcell, src_head, nvec, shift,
                   0, RADIX_BITS))],
                [1],
                [8],
            )

            # The S2a counts must be visible to the whole cluster before any
            # SIP's worker reads them: this is the publish barrier, and it stays
            # in the launch partition.
            _barrier(mesh, USE_CLUSTER=True)

            # S2b + S2c: publish the six histograms and take back the two
            # values this SIP needs -- the exclusive prefix of the global
            # histogram (topsop mradix_r_base + the 32-bin prefix scan) and the
            # number of equal digits in the SIPs before it -- then scatter with
            # them.  Both steps run in a single 1-warp in-place reuse
            # `tle.gpu.warp_specialize` worker (`_l2_s2c_ws_worker`, warp 0);
            # the other three kernel warps run the empty default region:
            # one warp owns the whole 32-bin row, so the six-cell exchange and
            # the 32-bin prefix are the level-1 body's shape -- `tle.cumsum`
            # over 32 lanes is the cheap single scan here, where at the launch
            # `num_warps` it is the master-thread path (`isScanDimSplit`: the
            # 32 lanes are split across the sub-threads) -- and the masked DSM
            # loads and `tl.where` are ordinary tile ops.  The scatter is the
            # raw MRADIX entry `stable_rank_scatter`, which takes `tid` (warp 0
            # after in-place reuse) instead of assuming sub-thread 0
            # incorrectly, so only the rank+scatter stays hardware.
            #
            # `src` is this SIP's window and `nvec` its width; `dst` stays at
            # the row base because the ranks are global.  Count and scatter walk
            # the same `[sip*LPS, ...)` window, which is what makes the
            # SIPs-before contribution correct.  Both cluster barriers stay
            # outside the WS call: one before, so the mailbox is published, one
            # after, so no SIP overwrites it until every scatter is done.
            tle.gpu.warp_specialize(
                [(_l2_ws_noop, ()),
                 (_l2_s2c_ws_worker,
                  (mbox, vbuf.slot(src), ibuf.slot(src),
                   vbuf.slot(dst), ibuf.slot(dst), sip, src_head, nvec,
                   0, VEC_LEN, SIPS, BINS_C, shift, RADIX_BITS,
                   p == 0))],
                [1],
                [8],
            )

            # The worker writes every lane of the destination row, so the
            # default partition must not read it -- and no SIP may rewrite the
            # mailbox -- until every SIP is done.
            _barrier(mesh, USE_CLUSTER=True)

        # S3: cluster buffer -> registers -> L3, with the inverse transform
        # inline (topsop cvtToDst).  The sorted universe is [0, N), so the pads
        # never reach the output.  Same `S1_TILE`-lane tile loop as S1, over the
        # same slice, and the same unmasked-full / masked-tail split.
        cur = NPASS % 2
        _kty: tl.constexpr = tl.dtype(f"uint{nbits}")
        for t in range(0, nt_full):
            slane = t * S1_TILE + tl.arange(0, S1_TILE)
            okey = tl.load(tle.gpu.local_ptr(vbuf.slot(cur), (head + slane,)))
            oidx = tl.load(tle.gpu.local_ptr(ibuf.slot(cur), (head + slane,)))
            ukey = okey
            if DESC:
                ukey = ukey ^ tl.full((1,), 0xFFFFFFFF, KEY_DTYPE)
            tl.store(out_val_ptr + base + head + slane,
                     _from_key(ukey.to(_kty), x_ty))
            tl.store(out_idx_ptr + base + head + slane, oidx)
        for t in range(nt_full, S1_NT):
            slane = t * S1_TILE + tl.arange(0, S1_TILE)
            svalid = slane < nlive
            okey = tl.load(tle.gpu.local_ptr(vbuf.slot(cur), (head + slane,)),
                           mask=svalid, other=0)
            oidx = tl.load(tle.gpu.local_ptr(ibuf.slot(cur), (head + slane,)),
                           mask=svalid, other=0)
            ukey = okey
            if DESC:
                ukey = ukey ^ tl.full((1,), 0xFFFFFFFF, KEY_DTYPE)
            oval = _from_key(ukey.to(_kty), x_ty)
            tl.store(out_val_ptr + base + head + slane, oval, mask=svalid)
            tl.store(out_idx_ptr + base + head + slane, oidx, mask=svalid)
        _barrier(mesh, USE_CLUSTER=True)


# ---------------------------------------------------------------------------
# The five-step kernel
# ---------------------------------------------------------------------------

@triton.jit(do_not_specialize=["N", "N_ALIGN", "n_seg"])
def _sort_l1_radix(
    in_ptr, out_val_ptr, out_idx_ptr,
    N, N_ALIGN, n_seg,
    BLOCK_N: tl.constexpr,       # padded row width, >= N and >= VLEN
    DESC: tl.constexpr,
    EXPORT_VALUE: tl.constexpr,
    PAD_VALUE: tl.constexpr,
    TRIM: tl.constexpr,          # the pad covers whole 128-lane rows (see S2a)
    RADIX_BITS: tl.constexpr,
    NW: tl.constexpr,            # == the launch num_warps; sizes the prefix copy
):
    """One CTA per row segment; S2 is the per-digit radix loop.

    S2a is ``tl.histogram``, S2b is ``tle.cumsum`` and S2c is the shared
    ``stable_rank.h.inc`` call, so the algorithm layer stays aligned with topsop
    and the hardware rank stays in one place.

    ``N_ALIGN`` is ``ceil(N/128) * 128``: the row rounded up to whole 512 B key
    rows.  Both S2a (through the histogram's ``size_in``) and S2c (through
    ``nvec``) stop there instead of at the power-of-two ``BLOCK_N``, so the
    padded lanes only exist between ``N`` and ``N_ALIGN``, never as whole
    extra rows.
    """
    KEY_DTYPE: tl.constexpr = tl.uint32  # type: ignore[assignment]
    IDX_DTYPE: tl.constexpr = tl.int32  # type: ignore[assignment]

    BINS: tl.constexpr = 1 << RADIX_BITS  # type: ignore[assignment, operator]

    x_ty = in_ptr.dtype.element_ty
    nbits: tl.constexpr = x_ty.primitive_bitwidth
    BPE: tl.constexpr = nbits // 8
    VLEN: tl.constexpr = 512 // BPE
    NPASS: tl.constexpr = (nbits + RADIX_BITS - 1) // RADIX_BITS
    kty = tl.dtype(f"uint{nbits}")
    full: tl.constexpr = (1 << nbits) - 1  # type: ignore[assignment, operator]

    tl.static_assert(BLOCK_N % VLEN == 0)

    lane = tl.arange(0, BLOCK_N)

    # Two ping-pong buffers indexed by the (compile-time) pass parity.  Keys are
    # always 32-bit, so the same uint32 buffer serves every input dtype and
    # S1/S3 transform in registers instead of staging a second tile.
    vbuf = tle.gpu.alloc([2, BLOCK_N], dtype=KEY_DTYPE, scope=tle.gpu.smem)  # type: ignore[arg-type]
    ibuf = tle.gpu.alloc([2, BLOCK_N], dtype=IDX_DTYPE, scope=tle.gpu.smem)  # type: ignore[arg-type]

    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    nrows = tl.cdiv(n_seg - pid, num_programs)

    for r in range(0, nrows, 1):
        seg = pid + r * num_programs
        base = seg * N
        valid = lane < N
        # Whole 512 B key rows only: S2a counts `size_in = N_ALIGN` and S2c
        # moves `nvec = N_ALIGN / 128` rows.  Lanes in [N, N_ALIGN) are pads.
        trim = lane < N_ALIGN

        # S1: L3 -> registers -> L1, with the key transform inline (topsop
        # cvtToUint).  The padded tail is pinned to the all-ones key: it is
        # never a visible element, sorts behind every real element, and its bin
        # base therefore always sits above the real lanes.
        raw = tl.load(in_ptr + base + lane, mask=valid, other=PAD_VALUE)
        skey = _to_key(raw).to(KEY_DTYPE)
        if DESC:
            skey = skey ^ tl.full((1,), full, KEY_DTYPE)
        skey = tl.where(valid, skey, tl.full((1,), full, KEY_DTYPE))

        tl.store(tle.gpu.local_ptr(vbuf.slot(0), (lane,)), skey)

        # S2: the per-digit radix loop (topsop's shift loop).
        for p in tl.static_range(0, NPASS):
            src = p % 2
            dst = 1 - src
            shift = p * RADIX_BITS

            # S2a: histogram (topsop unroll_radix_cntbase).  `register` keeps
            # the counts in a private buffer so SROA folds the histogram into
            # registers.  A prefix mask (`lane < n`) folds into the histogram's
            # `size_in` (TritonFusion buildHistogramCountOperands), so the
            # count loop runs ceil(N/128) whole 512 B rows and never needs a
            # partial (masked) tail row; the pads inside the last row are the
            # all-ones key too and only move their own rank.  TRIM is a
            # constexpr, so a 2**k row keeps the constant-length count.
            #
            # This whole-row 32-bin pattern is the one the GCU lowering
            # fuses into `mradix_cntbase` + `mradix_r_base`.
            key = tl.load(tle.gpu.local_ptr(vbuf.slot(src), (lane,)))
            digit = ((key >> shift) & (BINS - 1)).to(tl.int32)
            if TRIM:
                cnt = tl.histogram(digit, BINS, mask=trim)
            else:
                cnt = tl.histogram(digit, BINS)
            cnt = tle.gpu.memory_space(cnt, "register")

            # S2b: exclusive prefix (topsop mradix_r_base).  One sub-thread
            # owns all 32 bins, so the scan is a single 32-lane op.  `register`
            # is a placement hint only: it keeps the prefix in a per-thread
            # buffer instead of writing it back to a shared row.  The raw-call
            # ABI does not depend on it -- S2c hands the value over as a plain
            # tensor operand and the entry declares the tensor-DSL
            # (ptr + dim0 + stride0) form.
            block_sum, _total = tle.cumsum(cnt, axis=0)
            block_sum = tle.gpu.memory_space(block_sum, "register")

            # S2c: stable rank + scatter (topsop mradix_w_base +
            # unroll_radix_offset).  One entry ranks and moves both payload
            # rows, so the offsets never reach a row.  `nvec` is the row width
            # in 128-lane rows, i.e. ceil(N/128) -- the entry's own contract --
            # so hand it the real width, not the padded one.  Pass 0 keeps the
            # full width: it lays the pad tail of *both* ping-pong rows down
            # once, and every later pass leaves [N_ALIGN, BLOCK_N) untouched.
            #
            # `_whole_prefix` gives every sub-thread a whole 32-bin copy, which
            # is what the entry's `bases_dim0 >= 32` contract needs at any
            # `num_warps`; see the `NUM_WARPS` note above.
            bases = tle.gpu.memory_space(
                _whole_prefix(block_sum.to(tl.uint32), NW, BINS), "register")
            # Only sub-thread 0 drives MRADIX, so with more than one warp the
            # rows are read and written by one sub-thread while the others are
            # still in S1 or already in S3.  Two fences keep that ordered: one
            # so the source rows every sub-thread just wrote are visible to
            # sub-thread 0, one so nobody reads the destination rows until it
            # has scattered them.  `_barrier` picks the SIP-local one here (a
            # plain launch: `tl.debug_barrier`); `TleToTritonGCUPass` erases it
            # when the region runs on one sub-thread, so no `NW > 1` guard is
            # needed.
            # Pass 0's payload is the identity row, so the entry generates it
            # (`stable_rank_scatter_iota`) instead of reading a staged index
            # row: S1 does not write `ibuf.slot(0)` at all, and pass 0 does not
            # load `src1`.  Every later pass reads the index row pass 0 wrote.
            nvec = (BLOCK_N // VEC_LEN if p == 0 or not TRIM
                    else N_ALIGN // VEC_LEN)
            _barrier(None, USE_CLUSTER=False)
            if p == 0:
                tle_raw.call(
                    _edsl_stable_rank_scatter_iota,
                    [tle.gpu.local_ptr(vbuf.slot(dst), (0,)),
                     tle.gpu.local_ptr(ibuf.slot(dst), (0,)),
                     tle.gpu.local_ptr(vbuf.slot(src), (0,)),
                     bases, nvec, 0, shift, RADIX_BITS, 0],
                    output_indices=[0, 1])
            else:
                tle_raw.call(
                    _edsl_stable_rank_scatter,
                    [tle.gpu.local_ptr(vbuf.slot(dst), (0,)),
                     tle.gpu.local_ptr(ibuf.slot(dst), (0,)),
                     tle.gpu.local_ptr(vbuf.slot(src), (0,)),
                     tle.gpu.local_ptr(ibuf.slot(src), (0,)),
                     bases, nvec, shift, RADIX_BITS, 0],
                    output_indices=[0, 1])
            _barrier(None, USE_CLUSTER=False)

        # S3: L1 -> registers -> L3, with the inverse transform inline (topsop
        # cvtToDst).
        cur = NPASS % 2
        if EXPORT_VALUE:
            key = tl.load(tle.gpu.local_ptr(vbuf.slot(cur), (lane,)))
            if DESC:
                key = key ^ tl.full((1,), full, KEY_DTYPE)
            val = _from_key(key.to(kty), x_ty)
            tl.store(out_val_ptr + base + lane, val, mask=valid)

        idx = tl.load(tle.gpu.local_ptr(ibuf.slot(cur), (lane,)))
        tl.store(out_idx_ptr + base + lane, idx, mask=valid)


# ---------------------------------------------------------------------------
# Level 1 non-power-of-two rows (physical arenas + tiled S1/S3)
# ---------------------------------------------------------------------------

@triton.jit(do_not_specialize=["N", "n_seg"])
def _sort_l1_nonpow2(
    in_ptr, out_val_ptr, out_idx_ptr,
    N, n_seg,
    NA: tl.constexpr,            # row extent in lanes: ceil(N/128)*128
    DESC: tl.constexpr,
    EXPORT_VALUE: tl.constexpr,
    PAD_VALUE: tl.constexpr,
    RADIX_BITS: tl.constexpr,
    NW: tl.constexpr,
):
    """Level 1 for rows above ``L1_POW2_MAX``: one CTA per row, four rank-1
    physical arenas instead of `[2, BLOCK_N]` power-of-two rows.

    ``tl.arange`` requires a power-of-two extent, so the power-of-two kernel
    stops at 32768 lanes even though one SIP's VDMEM holds 16 B/lane x 56832
    lanes (four physical arenas plus the count cell).  A rank-1 allocation with
    ``nv_mma_shared_layout=False`` is a plain linear arena of any length; S1/S3
    walk it in `S13`-lane tiles, S2a counts with the raw `stable_rank_hist`
    entry (no per-pass `tl.histogram` scratch) and S2c ranks/scatters directly
    over ``NA // 128`` vectors.  The ping-pong rows are four separate arenas
    because physical arenas do not support `alias=`; the static pass parity
    picks the source/destination pair in Python/Triton compile time.
    """
    KEY_DTYPE: tl.constexpr = tl.uint32  # type: ignore[assignment]
    IDX_DTYPE: tl.constexpr = tl.int32  # type: ignore[assignment]
    BINS: tl.constexpr = 1 << RADIX_BITS  # type: ignore[assignment, operator]
    VLEN: tl.constexpr = VEC_LEN
    S13: tl.constexpr = 2048
    NT: tl.constexpr = (NA + S13 - 1) // S13
    NVEC: tl.constexpr = NA // VLEN

    tl.static_assert(NA % VLEN == 0)

    x_ty = in_ptr.dtype.element_ty
    nbits: tl.constexpr = x_ty.primitive_bitwidth
    NPASS: tl.constexpr = (nbits + RADIX_BITS - 1) // RADIX_BITS
    kty = tl.dtype(f"uint{nbits}")
    full: tl.constexpr = (1 << nbits) - 1  # type: ignore[assignment, operator]

    kv = tle.gpu.alloc([NA], dtype=KEY_DTYPE, scope=tle.gpu.smem,
                       nv_mma_shared_layout=False)  # type: ignore[arg-type]
    ki = tle.gpu.alloc([NA], dtype=IDX_DTYPE, scope=tle.gpu.smem,
                       nv_mma_shared_layout=False)  # type: ignore[arg-type]
    kv2 = tle.gpu.alloc([NA], dtype=KEY_DTYPE, scope=tle.gpu.smem,
                        nv_mma_shared_layout=False)  # type: ignore[arg-type]
    ki2 = tle.gpu.alloc([NA], dtype=IDX_DTYPE, scope=tle.gpu.smem,
                        nv_mma_shared_layout=False)  # type: ignore[arg-type]
    cnt_cell = tle.gpu.alloc([VLEN], dtype=tl.int32, scope=tle.gpu.smem)  # type: ignore[arg-type]

    i13 = tl.arange(0, S13)
    ib = tl.arange(0, BINS)
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    nrows = tl.cdiv(n_seg - pid, num_programs)

    for r in range(0, nrows, 1):
        seg = pid + r * num_programs
        base = seg * N

        # S1: L3 -> key arena, in S13-lane tiles.  `tf.where` pins the pad band
        # [N, NA) to the all-ones key; unlike the fused `tl.histogram` path the
        # count goes through the raw MRADIX entry, so the select does not
        # break a fusion pattern.
        for t in tl.range(0, NT):
            o = t * S13 + i13
            live = o < N
            inb = o < NA
            raw = tl.load(in_ptr + base + o, mask=live, other=PAD_VALUE)
            skey = _to_key(raw).to(KEY_DTYPE)
            if DESC:
                skey = skey ^ tl.full((1,), full, KEY_DTYPE)
            skey = tl.where(live, skey, tl.full((1,), full, KEY_DTYPE))
            tl.store(tle.gpu.local_ptr(kv, (o,)), skey, mask=inb)

        # S2: per-digit radix passes.  `kv`/`ki` and `kv2`/`ki2` are the two
        # ping-pong stages; the pass parity is compile time.
        for p in tl.static_range(0, NPASS):
            shift = p * RADIX_BITS
            if p % 2 == 0:
                vsrc = kv
                isrc = ki
                vdst = kv2
                idst = ki2
            else:
                vsrc = kv2
                isrc = ki2
                vdst = kv
                idst = ki

            # S2a: raw MRADIX count over all NVEC key vectors into cnt_cell.
            _barrier(None, USE_CLUSTER=False)
            tle_raw.call(
                _edsl_stable_rank_hist,
                [tle.gpu.local_ptr(cnt_cell, (0,)),
                 tle.gpu.local_ptr(vsrc, (0,)),
                 NVEC, shift, RADIX_BITS, 0],
                output_indices=[0])
            _barrier(None, USE_CLUSTER=False)
            cnt = tl.load(tle.gpu.local_ptr(cnt_cell, (ib,)))
            cnt = tle.gpu.memory_space(cnt, "register")
            block_sum, _total = tle.cumsum(cnt, axis=0)
            block_sum = tle.gpu.memory_space(block_sum, "register")
            bases = tle.gpu.memory_space(
                _whole_prefix(block_sum.to(tl.uint32), NW, BINS), "register")

            # S2c: pass 0 generates the index row in the entry; later passes
            # scatter the index row pass 0 wrote.
            _barrier(None, USE_CLUSTER=False)
            if p == 0:
                tle_raw.call(
                    _edsl_stable_rank_scatter_iota,
                    [tle.gpu.local_ptr(vdst, (0,)),
                     tle.gpu.local_ptr(idst, (0,)),
                     tle.gpu.local_ptr(vsrc, (0,)),
                     bases, NVEC, 0, shift, RADIX_BITS, 0],
                    output_indices=[0, 1])
            else:
                tle_raw.call(
                    _edsl_stable_rank_scatter,
                    [tle.gpu.local_ptr(vdst, (0,)),
                     tle.gpu.local_ptr(idst, (0,)),
                     tle.gpu.local_ptr(vsrc, (0,)),
                     tle.gpu.local_ptr(isrc, (0,)),
                     bases, NVEC, shift, RADIX_BITS, 0],
                    output_indices=[0, 1])
            _barrier(None, USE_CLUSTER=False)

        # S3: final arena -> L3, same S13-lane tile loop.
        # Pass `p` writes slot `1 - p % 2`, so after `NPASS` passes the
        # result sits in slot `NPASS % 2` (the same `cur = NPASS % 2`
        # convention as the power-of-two kernel).
        if NPASS % 2 == 1:
            vfin = kv2
            ifin = ki2
        else:
            vfin = kv
            ifin = ki
        for t in tl.range(0, NT):
            o = t * S13 + i13
            live = o < N
            if EXPORT_VALUE:
                key = tl.load(tle.gpu.local_ptr(vfin, (o,)), mask=live, other=0)
                if DESC:
                    key = key ^ tl.full((1,), full, KEY_DTYPE)
                val = _from_key(key.to(kty), x_ty)
                tl.store(out_val_ptr + base + o, val, mask=live)
            idx = tl.load(tle.gpu.local_ptr(ifin, (o,)), mask=live, other=0)
            tl.store(out_idx_ptr + base + o, idx, mask=live)


# ---------------------------------------------------------------------------
# Host wrapper
# ---------------------------------------------------------------------------

def pad_value_for(dtype: torch.dtype, descending: bool):
    """Padding value: the extreme that sorts last in the chosen order."""
    if dtype == torch.bool:
        return 0 if descending else 1
    if dtype.is_floating_point:
        return float("-inf") if descending else float("inf")
    info = torch.iinfo(dtype)
    return info.min if descending else info.max


def _row_shape(x: torch.Tensor):
    """``(row width, row count)`` of a 2-D-contiguous tensor."""
    if x.ndim < 1:
        raise ValueError("sort requires at least one dimension")
    if not x.is_contiguous():
        raise ValueError("input must be contiguous (call .contiguous())")
    n = x.shape[-1]
    if n == 0:
        raise ValueError("sorting an empty dimension is not supported")
    return n, x.numel() // n


def sort_last_dim(x: torch.Tensor, descending: bool = False,
                  out_vals: torch.Tensor | None = None,
                  out_idx: torch.Tensor | None = None,
                  max_block_n: int = DEFAULT_MAX_BLOCK_N,
                  level: int | None = None):
    """Stable sort along the last dim. Returns ``(values, indices)``.

    Routing follows the topsop GCU400 sort host: a row that fits one SIP's L1
    (``n <= max_block_n``, capped at ``L1_NONPOW2_MAX`` for non-power-of-two
    rows and ``L1_POW2_MAX`` for the power-of-two extent) runs level 1 -- the
    power-of-two kernel up to 32768 lanes, the physical-arena kernel above it;
    a wider row runs level 2 in one cluster's shared buffer, up to ``L2_MAX_N``.
    Beyond that there is no level 3 (topsop spills to a workspace tensor and a
    separate kernel), so the call raises instead of silently degrading.

    ``level`` overrides the choice for testing: 1 forces level 1 (and raises if
    the row does not fit), 2 forces level 2 (and raises if the row is too
    narrow for the six-SIP split), and ``None`` -- the default -- routes by
    width.

    ``indices`` is ``int64`` (torch convention); internally the ping-pong
    buffers stay 32-bit so the L1 budget is unaffected.
    """
    n, n_seg = _row_shape(x)
    orig_dtype = x.dtype
    is_bool = orig_dtype == torch.bool
    if is_bool:
        x = x.view(torch.uint8)
    if orig_dtype in (torch.int64, torch.uint64, torch.float64):
        raise ValueError(
            f"{orig_dtype} values are not supported: the radix rank is a "
            f"32-bit operation (float64/int64 would need two digit planes)")

    if level not in (None, 1, 2):
        raise ValueError(f"level must be 1, 2 or None, got {level!r}")

    # BLOCK_N is the compile-time padded row width of the power-of-two kernel:
    # max(VLEN, next_pow2(N)), hence BLOCK_N >= N.  The extra lanes are padding
    # and sort last.  Rows past L1_POW2_MAX use the non-power-of-two kernel,
    # which is sized by n_align instead (for wider dtypes VLEN > 128, but the
    # non-power-of-two arena always uses 128-lane key vectors: the raw entries
    # work on 32-bit keys, 512 B per vector).
    block_n = max(512 // x.element_size(), triton.next_power_of_2(n))
    n_align = -(-n // 128) * 128
    trim = n_align < block_n

    # topsop's two checks, in its order: level 1 while the row fits one SIP's
    # L1, level 2 while it fits one cluster's CSB, refuse above that.  The old
    # power-of-two L1 path is still bounded by `block_n`; the non-power-of-two
    # path is bounded by `n` (its arena is `n_align`, up to L1_NONPOW2_MAX).
    l1_limit = min(max_block_n, L1_NONPOW2_MAX)
    if level == 1:
        use_l2 = False
    elif level == 2:
        use_l2 = True
    else:
        if n <= L1_POW2_MAX:
            use_l2 = block_n > max_block_n
        else:
            use_l2 = n > l1_limit

    if use_l2:
        if block_n > L2_MAX_N:
            raise ValueError(
                f"N={n} (BLOCK_N={block_n}) exceeds the level-2 cluster buffer: "
                f"one cluster of {L2_SIPS} SIPs holds {L2_MAX_N} 32-bit lanes "
                f"per row ({GCU400_CSB_BYTES // 1024} KiB CSB / "
                f"{SORT_ROWS_PER_ROW} live rows / 4 bytes).  Wider rows are not "
                f"supported by this kernel; split the dimension and sort the "
                f"pieces, or use the topsop level-3 workspace path.")
    elif n <= L1_POW2_MAX:
        if block_n > max_block_n:
            raise ValueError(
                f"N={n} needs BLOCK_N={block_n} > max_block_n={max_block_n}: "
                f"the level-1 power-of-two kernel keeps the row in one SIP's "
                f"L1 ({GCU400_VDMEM_BYTES // 1024} KiB VDMEM / "
                f"{SORT_ROWS_PER_ROW} live rows / 4 bytes covers "
                f"{GCU400_VDMEM_BYTES // (SORT_ROWS_PER_ROW * 4)} elements, and "
                f"a power-of-two extent caps it at {L1_POW2_MAX}).  Pass "
                f"level=2 (up to {L2_MAX_N}) or use the automatic routing.")
    else:
        if n > l1_limit:
            raise ValueError(
                f"N={n} exceeds the level-1 non-power-of-two row budget "
                f"max_block_n={max_block_n} (kernel cap {L1_NONPOW2_MAX} "
                f"lanes in one SIP's {GCU400_VDMEM_BYTES // 1024} KiB VDMEM: "
                f"4 rows x 4 B + compiler fixed scratch).  Pass level=2 "
                f"(up to {L2_MAX_N}) or use the automatic routing.")

    if out_vals is None:
        out_vals = torch.empty_like(x)
    elif is_bool:
        out_vals = out_vals.view(torch.uint8)
    # The index ping-pong buffers are int32.  The GCU int32 -> int64 vector
    # widening mislays the high words for a single-vector row, so the widening
    # is a plain host copy in `_finish_idx`.
    if out_idx is not None and out_idx.dtype == torch.int32:
        idx32 = out_idx
    else:
        idx32 = torch.empty(x.shape, device=x.device, dtype=torch.int32)

    if n == 1:
        # degenerate: one element per row, no radix pass needed
        out_vals.copy_(x)
        idx32.zero_()
        if is_bool:
            out_vals = out_vals.view(orig_dtype)
        return out_vals, _finish_idx(out_idx, idx32)

    if use_l2:
        # Six slices of whole 512 B key vectors; the buffer is the row rounded
        # up to whole key vectors, then to a power of two.  `l2_span` is the
        # S1/S3 slice; the count and the scatter use the balanced per-SIP
        # vector window of `_l2_lps` instead (see the comment at that helper).
        l2_n_align, l2_block_n, l2_span = l2_plan(n, vec_elems=512 // x.element_size())
        # Each slice is rounded up, so a row that is not much wider than one
        # slice leaves the tail SIPs with `head >= n_align`: no lanes, hence a
        # zero-vector rank call.  Automatic routing never gets here (such a row
        # is far below `max_block_n` and takes level 1); only a forced `level=2`
        # can, so tell the caller to drop the override.
        if (L2_SIPS - 1) * l2_span >= l2_n_align:
            raise ValueError(
                f"N={n} is too small for the level-2 layout: the row is spread "
                f"over {L2_SIPS} SIPs of {l2_span}-lane slices, and a row this "
                f"narrow leaves the tail SIPs with no lanes.  Automatic routing "
                f"would pick level 1 here; drop level=2 (or pass level=1).")
        _sort_l2_radix[(min(L2_BLOCKS, n_seg),)](
            x, out_vals, idx32,
            n, l2_n_align, n_seg,
            DESC=descending,
            BLOCK_N=l2_block_n,
            SPAN=l2_span,
            LPS=_l2_lps(l2_n_align),
            RADIX_BITS=RADIX_BITS,
            mesh=_L2_MESH,
            NW=L2_NUM_WARPS,
            num_warps=L2_NUM_WARPS, num_ctas=1,
        )
    elif n <= L1_POW2_MAX:
        _sort_l1_radix[(min(GRID_SIZE, n_seg),)](
            x, out_vals, idx32,
            n, n_align, n_seg,
            BLOCK_N=block_n,
            DESC=descending,
            EXPORT_VALUE=True,
            PAD_VALUE=pad_value_for(orig_dtype, descending),
            TRIM=trim,
            RADIX_BITS=RADIX_BITS,
            NW=NUM_WARPS,
            num_warps=NUM_WARPS, num_stages=1,
        )
    else:
        _sort_l1_nonpow2[(min(GRID_SIZE, n_seg),)](
            x, out_vals, idx32,
            n, n_seg,
            NA=n_align,
            DESC=descending,
            EXPORT_VALUE=True,
            PAD_VALUE=pad_value_for(orig_dtype, descending),
            RADIX_BITS=RADIX_BITS,
            NW=NUM_WARPS,
            num_warps=NUM_WARPS, num_stages=1,
        )

    if is_bool:
        out_vals = out_vals.view(orig_dtype)
    return out_vals, _finish_idx(out_idx, idx32)


def _finish_idx(out_idx, idx32):
    """Widen the 32-bit internal index to the caller's dtype on the host."""
    if out_idx is None:
        return idx32.to(torch.int64)
    if out_idx.dtype != torch.int32:
        out_idx.copy_(idx32)
    return out_idx


# ---------------------------------------------------------------------------
# Correctness matrix
# ---------------------------------------------------------------------------

# (rows, cols) -- level-1 rows.  The first ten use the power-of-two kernel
# (`BLOCK_N <= 32768`): `16x1537`, `64x12345` and `16x20000` leave whole pad
# rows, so they run the trimmed path (BLOCK_N 2048/16384/32768 with n_align
# 1664/12416/20096) while the rest keep the constant-length path.  The last
# four are above `L1_POW2_MAX` and take the physical-arena non-power-of-two
# kernel (`n_align` 32896/40960/49152/56832); `2x56832` is the measured L1
# capacity ceiling.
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
    # --- non-power-of-two L1 (physical arenas) ---------------------------
    (16, 32769),   # 32768 + 1, one pad lane in the last key vector
    (16, 40960),   # 5 x 8192, whole 128-lane vectors, no pad lane
    (16, 49152),   # 6 x 8192, exactly 384 key vectors (no rounding)
    (2, 56832),    # capacity ceiling (444 key vectors, 4 arenas fit VDMEM)
]

VALIDATE_DTYPES = [
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
    torch.bool,
]

VALIDATE_MODES = ["random", "dups", "special"]

# Curated covering set (the full dtype x shape x mode Cartesian product is
# redundant).  Every dtype runs the power-of-two constant-length and trimmed
# paths, the non-power-of-two physical-arena path, and all three value modes;
# every remaining shape runs once on float32, plus int8 for the widest
# non-power-of-two geometry.
VALIDATE_CASES = (
    [(dtype, 16, 128, "random") for dtype in VALIDATE_DTYPES]
    + [(dtype, 16, 512, mode) for dtype in VALIDATE_DTYPES
       for mode in ("dups", "special")]
    + [(dtype, 16, 1537, "random") for dtype in VALIDATE_DTYPES]
    + [(dtype, 16, 32769, "random") for dtype in VALIDATE_DTYPES]
    + [(torch.float32, rows, cols, "random") for rows, cols in (
        (1024, 1),
        (16, 1000),
        (8, 1024),
        (4, 4096),
        (64, 12345),
        (16, 20000),
        (2, 16384),
        (16, 40960),
        (16, 49152),
        (2, 56832),
    )]
    + [(torch.int8, 16, 49152, "random")]
)
# Small smoke set for the aggregate raw/tops runner.
QUICK_CASES = [
    (torch.float32, 16, 128, "random"),
    (torch.int32, 16, 512, "dups"),
    (torch.float32, 16, 32769, "special"),
]

# Level 2 rows: one row per cluster of six SIPs, kept in the 6 MiB cluster
# shared buffer, so N may go past the L1 limit (56832 lanes).  The rows that are
# not multiples of the 512 B input vector run the masked tail and the pad lanes
# of the last key vector; the widest row is the widest power-of-two buffer that
# still fits two key and two index rows of a 4-byte dtype in 6 MiB (262144).
L2_VALIDATE_SHAPES = [
    (8, 65536),
    (4, 131072),
    (2, 262144),
    (5, 65537),
    (3, 70001),
    # --- the six-way split's own edges --------------------------------
    # 49153 is one lane over a tile-aligned row: `n_align` 49280 is 385 key
    # vectors, so a balanced per-SIP window would be 65/65/65/65/65/60 and the
    # tail SIP is short.  The count and the scatter must agree on that window
    # or the ranks are silently wrong in a way that still looks like a sort
    # (both stages read the same `[sip*LPS, ...)` split, see `_l2_lps`).
    # (Rows 32769/40960/49152 now live in the level-1 matrix: automatic
    # routing sends them to the physical-arena kernel, not level 2.)
    (16, 49153),
    # Past a power of two and not a multiple of any tile: 200064 lanes of
    # 262144 buffer, 1563 key vectors over six SIPs.
    (3, 200001),
    # --- the output row base is not 512 B aligned -------------------------
    # `65408 * 2 = 130816` bytes is 256 B off a 512 B boundary, while the row is
    # a whole number of 128-lane key vectors (no partial tail).  This catches a
    # *wide* index store: the hardware splits a store wider than 512 B into
    # 512 B sub-blocks that must each be 512 B aligned, so writing the int32
    # index row in the source width mislays one lane per sub-block (measured:
    # row 1's first 128 columns).  int32 input cannot hit it (a 128-lane step is
    # 512 B there), so pair this with `torch.int16`/`torch.int8` rows.
    (4, 65408),
    # A row base 4 B off with a partial tail as well: 65409 int32 lanes round to
    # `n_align` 65536, so the last source vector is clipped.
    (4, 65409),
]
L2_VALIDATE_DTYPES = VALIDATE_DTYPES

# Curated L2 matrix: all dtypes cover the reduced-row aligned shape in every
# mode and the masked-tail shape on random; the remaining shapes run once on
# float32, while the 65408 unaligned-row case keeps the 2-byte and 1-byte
# widths that expose a wide index store misalignment.
L2_VALIDATE_CASES = (
    [(dtype, 4, 65536, mode) for dtype in L2_VALIDATE_DTYPES
     for mode in VALIDATE_MODES]
    + [(dtype, 5, 65537, "random") for dtype in L2_VALIDATE_DTYPES]
    + [
        (torch.int16, 4, 65408, "random"),
        (torch.int8, 4, 65408, "random"),
        (torch.int8, 4, 65409, "random"),
    ]
    + [(torch.float32, rows, cols, "random") for rows, cols in (
        (8, 65536),
        (4, 131072),
        (2, 262144),
        (3, 70001),
        (16, 49153),
        (3, 200001),
        (4, 65409),
    )]
)
# One case per element size plus the unaligned-row regression for the smoke
# runner.
L2_QUICK_CASES = [
    (torch.float32, 4, 65536, "random"),
    (torch.int16, 4, 65408, "random"),
    (torch.int8, 5, 65537, "special"),
]


def _make_input(rows, cols, dtype, mode):
    if dtype == torch.bool:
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
        return torch.randint(info.min, info.max, (rows, cols),
                             device=DEVICE, dtype=dtype)
    if mode == "dups":
        # heavy duplicates + boundary values: exercises stability and the
        # per-bucket scatter under many equal digits
        base = torch.randint(0, 4, (rows, cols), device=DEVICE)
        x = (base * 0.5).to(dtype) if dtype.is_floating_point else base.to(dtype)
        x[0, 0] = torch.tensor(0, device=DEVICE, dtype=dtype)
        return x
    if mode == "special":
        # NaN / +-inf / +-0 for floats, min/max for ints
        if dtype.is_floating_point:
            x = torch.randn((rows, cols), device=DEVICE, dtype=dtype)
            for i, v in enumerate([float("nan"), float("inf"),
                                   float("-inf"), 0.0, -0.0]):
                x[i % rows, i % cols] = v
            return x
        info = torch.iinfo(dtype)
        x = torch.randint(info.min, info.max, (rows, cols),
                          device=DEVICE, dtype=dtype)
        x[0, 0] = info.min
        if cols > 1:
            x[0, 1] = info.max
        return x
    raise ValueError(mode)


def _assert_same(got, ref, what):
    if not torch.equal(got, ref):
        bad = (got != ref).nonzero()
        raise AssertionError(
            f"{what} mismatch ({bad.shape[0]}/{got.numel()} elements), "
            f"first at {bad[0].tolist() if bad.numel() else '?'}")


def validate(descending=False, max_block_n=DEFAULT_MAX_BLOCK_N, quick=False,
             level=None, shapes=None, dtypes=None, cases=None):
    if cases is not None:
        selected = cases
    elif shapes is not None or dtypes is not None:
        shapes = VALIDATE_SHAPES if shapes is None else shapes
        dtypes = VALIDATE_DTYPES if dtypes is None else dtypes
        selected = [(dtype, rows, cols, mode)
                    for dtype in dtypes
                    for rows, cols in shapes
                    for mode in VALIDATE_MODES]
    else:
        selected = QUICK_CASES if quick else VALIDATE_CASES
    total = 0
    for dtype, rows, cols, mode in selected:
        x = _make_input(rows, cols, dtype, mode)
        tv, ti = torch.sort(x, dim=-1, descending=descending,
                            stable=True)
        gv, gi = sort_last_dim(x, descending=descending,
                               max_block_n=max_block_n, level=level)
        if dtype.is_floating_point:
            # NaN positions are defined by the stable order, so the bit
            # pattern must match exactly; compare bitwise.
            xb = gv.view(torch.int32 if gv.element_size() == 4
                         else torch.int16)
            rb = tv.view(torch.int32 if tv.element_size() == 4
                         else torch.int16)
            _assert_same(xb, rb,
                         f"values bits {dtype} {rows}x{cols}/{mode}")
        else:
            _assert_same(gv, tv, f"values {dtype} {rows}x{cols}/{mode}")
        _assert_same(gi, ti.long(),
                     f"indices {dtype} {rows}x{cols}/{mode}")
        total += 1
        print(f"  PASS  {str(dtype):>16}  {rows:5d}x{cols:<6d} "
              f"{mode:<8} desc={descending}")
    print(f"\n{total} cases passed (descending={descending}, "
          f"max_block_n={max_block_n}, level={level})")


def validate_l2(descending=False, quick=False):
    """Level-2 matrix: rows past the L1 limit, one row per cluster."""
    validate(descending=descending, level=2,
             cases=L2_QUICK_CASES if quick else L2_VALIDATE_CASES)

# ---------------------------------------------------------------------------
# Benchmark (same table shape as tutorials/03-topk.py)
# ---------------------------------------------------------------------------

BENCH_SHAPES = [
    (1024, 512),
    (256, 4096),
    (64, 16384),
]
BENCH_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
BENCH_PROVIDERS = ["tle", "torch"]
BENCH_NAMES = ["Triton-TLE-Radix", "Torch-Sort"]
BENCH_STYLES = [("blue", "-"), ("orange", "-")]

# `raw/tops/05-sort.py` -> `gcu_tle/`, which owns `data/` and `utils/`.
_GCU_TLE_DIR = Path(__file__).resolve().parents[2]
_BENCH_CSV = "sort-l1-radix-vs-torch.csv"
_BASELINE_CSV = _GCU_TLE_DIR / "data" / "baseline_sort-l1-radix-vs-torch.csv"
# The gate compares absolute milliseconds, so the baseline is whatever the gate's
# machine measures -- here the CI case's shared gcu400 runner, not a dev box.
# That runner is 1.1x-1.4x slower on the two throughput-bound rows (256x4096,
# 64x16384) while the latency-bound 1024x512 row agrees to within ~4%, so a local
# run lands at ~0.73-0.98 of the baseline instead of ~1.0.  Re-anchor with
# `--update-baseline` in the environment that gates.  Only `Triton-TLE-Radix` is
# validated; `Torch-Sort` is reference only (CI's torch_gcu takes a much slower
# stable-sort path than a dev box's, 5x on the narrow rows).
# A row may get this much slower than the measured baseline before CI fails.
_BENCH_REGRESSION = 0.10


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["rows", "cols"],
        x_vals=BENCH_SHAPES,
        x_log=True,
        line_arg="provider",
        line_vals=BENCH_PROVIDERS,
        line_names=BENCH_NAMES,
        styles=BENCH_STYLES,
        ylabel="ms",
        plot_name="sort-l1-radix-vs-torch",
        args={},
    ))
def benchmark(rows, cols, provider, dtype):
    x = _make_input(rows, cols, dtype, "random")
    out_vals = torch.empty_like(x)
    out_idx = torch.empty(x.shape, device=x.device, dtype=torch.int32)
    if provider == "tle":
        def run():
            sort_last_dim(x, out_vals=out_vals, out_idx=out_idx)
    else:
        def run():
            torch.sort(x, dim=-1, stable=True)

    ms, min_ms, max_ms = triton.testing.do_bench(
        run, quantiles=[0.5, 0.2, 0.8], warmup=25, rep=100)
    return ms, max_ms, min_ms


# Level-2 rows: past the L1 limit (56832 lanes), three row counts that spread
# over the four clusters evenly (8/4/2 rows per cluster).
L2_BENCH_SHAPES = [
    (128, 65536),
    (64, 131072),
    (32, 262144),
]
L2_BENCH_DTYPES = [
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
]
# `raw/tops/05-sort.py` -> `gcu_tle/`, which owns `data/` and `utils/`.
_L2_BENCH_CSV = "sort-l2-radix-vs-torch.csv"
_L2_BASELINE_CSV = _GCU_TLE_DIR / "data" / "baseline_sort-l2-radix-vs-torch.csv"
# Level 2 uses the same checked-in absolute baseline gate as level 1:
# `data/baseline_sort-l2-radix-vs-torch.csv` is the measured reference and only
# `Triton-TLE-Radix` is validated.  `Torch-Sort` is reference only because its
# topsop implementation can be updated independently, which would move a
# live-ratio gate without any change in our kernel.  Re-anchor with
# `--update-baseline` in the environment that gates.


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["rows", "cols"],
        x_vals=L2_BENCH_SHAPES,
        x_log=True,
        line_arg="provider",
        line_vals=BENCH_PROVIDERS,
        line_names=BENCH_NAMES,
        styles=BENCH_STYLES,
        ylabel="ms",
        plot_name="sort-l2-radix-vs-torch",
        args={},
    ))
def benchmark_l2(rows, cols, provider, dtype):
    x = _make_input(rows, cols, dtype, "random")
    out_vals = torch.empty_like(x)
    out_idx = torch.empty(x.shape, device=x.device, dtype=torch.int32)
    if provider == "tle":
        def run():
            sort_last_dim(x, out_vals=out_vals, out_idx=out_idx, level=2)
    else:
        def run():
            torch.sort(x, dim=-1, stable=True)

    ms, min_ms, max_ms = triton.testing.do_bench(
        run, quantiles=[0.5, 0.2, 0.8], warmup=25, rep=100)
    return ms, max_ms, min_ms


def _parse_dtypes(text):
    if not text:
        return BENCH_DTYPES
    return [getattr(torch, name.strip()) for name in text.split(",")
            if name.strip()]


def _dtype_name(dtype):
    return str(dtype).rsplit(".", 1)[-1]


def run_benchmark(dtypes=None, update_baseline=False):
    """Measure, write the CSV, and gate against the checked-in baseline.

    Same shape as ``tutorials/03-topk.py``: the ``perf_report`` table is also
    written to ``sort-l1-radix-vs-torch.csv`` and compared row by row with
    ``data/baseline_sort-l1-radix-vs-torch.csv`` (the measured reference).  A
    row that gets more than ``_BENCH_REGRESSION`` slower fails the run, so CI
    catches a real regression instead of just printing numbers.  The torch
    column is the reference, not a gate.
    """
    import pandas as pd

    frames = []
    for dtype in dtypes or BENCH_DTYPES:
        df = benchmark.run(print_data=True, return_df=True, dtype=dtype)
        df.insert(0, "dtype", _dtype_name(dtype))
        frames.append(df)
    current = pd.concat(frames, ignore_index=True)
    current.to_csv(_BENCH_CSV, index=False, float_format="%.6f")
    print(f"\nwrote {_BENCH_CSV}")

    if update_baseline:
        _BASELINE_CSV.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_BENCH_CSV, _BASELINE_CSV)
        print(f"updated baseline {_BASELINE_CSV}")
        return True

    # `utils` sits two levels up: gcu_tle/raw/tops/05-sort.py -> gcu_tle/.
    sys.path.insert(0, str(_GCU_TLE_DIR))
    from utils.benchmark_utils import validate_benchmark

    ok = validate_benchmark(
        current_csv=_BENCH_CSV,
        baseline_csv=str(_BASELINE_CSV),
        dimension_fields=["dtype", "rows", "cols"],
        regression_threshold=_BENCH_REGRESSION,
        exclude_cols=["Torch-Sort"],
    )
    print(f"\nperformance {'PASS' if ok else 'FAIL'} vs {_BASELINE_CSV.name} "
          f"(threshold +{_BENCH_REGRESSION:.0%})")
    return ok


def run_benchmark_l2(dtypes=None, update_baseline=False):
    """Measure level 2, write the CSV, and gate against the checked-in baseline.

    Same gate as ``run_benchmark``: the ``perf_report`` table is written to
    ``sort-l2-radix-vs-torch.csv`` and compared row by row with
    ``data/baseline_sort-l2-radix-vs-torch.csv``.  A row that gets more than
    ``_BENCH_REGRESSION`` slower fails the run.  Only ``Triton-TLE-Radix`` is
    validated; the ``Torch-Sort`` column is reference only.
    """
    import pandas as pd

    frames = []
    for dtype in dtypes or L2_BENCH_DTYPES:
        df = benchmark_l2.run(print_data=True, return_df=True, dtype=dtype)
        df.insert(0, "dtype", _dtype_name(dtype))
        frames.append(df)
    current = pd.concat(frames, ignore_index=True)
    current.to_csv(_L2_BENCH_CSV, index=False, float_format="%.6f")
    print(f"\nwrote {_L2_BENCH_CSV}")

    if update_baseline:
        _L2_BASELINE_CSV.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_L2_BENCH_CSV, _L2_BASELINE_CSV)
        print(f"updated baseline {_L2_BASELINE_CSV}")
        return True

    sys.path.insert(0, str(_GCU_TLE_DIR))
    from utils.benchmark_utils import validate_benchmark

    ok = validate_benchmark(
        current_csv=_L2_BENCH_CSV,
        baseline_csv=str(_L2_BASELINE_CSV),
        dimension_fields=["dtype", "rows", "cols"],
        regression_threshold=_BENCH_REGRESSION,
        exclude_cols=["Torch-Sort"],
    )
    print(f"\nlevel-2 performance {'PASS' if ok else 'FAIL'} vs "
          f"{_L2_BASELINE_CSV.name} (threshold +{_BENCH_REGRESSION:.0%})")
    return ok


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true",
                        help="run the level-1 correctness matrix plus the "
                             "reduced level-2 matrix (used by CI)")
    parser.add_argument("--validate-l2", action="store_true",
                        help="run the full level-2 correctness matrix")
    parser.add_argument("--benchmark", action="store_true",
                        help="run both timing tables and gate them")
    parser.add_argument("--benchmark-l2", action="store_true",
                        help="run only the level-2 timing table (with "
                             "--update-baseline: rewrite only the level-2 "
                             "baseline)")
    parser.add_argument("--update-baseline", action="store_true",
                        help="with --benchmark / --benchmark-l2: write the "
                             "measured CSV as the new baseline instead of "
                             "comparing")
    parser.add_argument("--quick", action="store_true",
                        help="reduced correctness matrix")
    parser.add_argument("--descending", action="store_true")
    parser.add_argument("--max-block-n", type=int,
                        default=DEFAULT_MAX_BLOCK_N)
    parser.add_argument("--dtype", default=None,
                        help="comma-separated torch dtypes for the benchmark, "
                             "e.g. float16,bfloat16,float32")
    args = parser.parse_args(argv)

    # Always print the launch geometry.  The CI runner is a VM on a reduced
    # board, so these are not the full-card 4/6/24 -- they are what the kernel
    # will actually size its grids and cluster mesh to, and a CI log has to
    # show them to make a result reproducible.
    print(f"== device geometry: GCU400_CLUSTERS={GCU400_CLUSTERS} "
          f"GCU400_SIPS_PER_CLUSTER={GCU400_SIPS_PER_CLUSTER} "
          f"GRID_SIZE={GRID_SIZE} "
          f"(L2: {L2_BLOCKS} programs x {L2_SIPS} SIPs, "
          f"L2_NUM_WARPS={L2_NUM_WARPS}, S2a and S2b+S2c in 1-warp WS workers) ==")

    if (not args.validate and not args.validate_l2 and not args.benchmark
            and not args.benchmark_l2):
        # Bare ``python 05-sort.py`` is the raw/tops smoke case driven by
        # ``test_tops_scripts.py``; keep it on the reduced matrix so the
        # aggregate runner stays inside its per-script timeout.
        args.validate = True
        args.quick = True

    if args.validate:
        print(f"== validate (descending={args.descending}) ==")
        validate(descending=args.descending, max_block_n=args.max_block_n,
                 quick=args.quick)
        # Level 2 is cheaper per case (one row per cluster) but compiles its own
        # three entries, so the full matrix is its own case (`--validate-l2`).
        print(f"== validate level 2 (descending={args.descending}) ==")
        validate_l2(descending=args.descending, quick=True)
    if args.validate_l2:
        print(f"== validate level 2, full matrix "
              f"(descending={args.descending}) ==")
        validate_l2(descending=args.descending, quick=args.quick)
    if args.benchmark:
        print("== benchmark, level 1 ==")
        ok = run_benchmark(_parse_dtypes(args.dtype),
                           update_baseline=args.update_baseline)
        print("== benchmark, level 2 ==")
        ok = run_benchmark_l2(update_baseline=args.update_baseline) and ok
        if not ok:
            return 1
    elif args.benchmark_l2:
        print("== benchmark, level 2 ==")
        if not run_benchmark_l2(update_baseline=args.update_baseline):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
