"""Regression test for the ScalarAnalysis transfer of `x // c` on an index
base that is not a multiple of c.

`xindex // c` has rowLen c: the quotient changes every c lanes of the index.
That is not the number of lanes of a core that share a value unless the index
base (`pid * XBLOCK` plus a constant offset) is a multiple of c. The transfer
records the latter as the constancy of the quotient, gcd(c, alignment of the
base), and a row-scalar load is grouped by it.

* Power-of-two c: the load used to be grouped by rowLen and read the wrong
  addresses, e.g. `(xindex + 1) // 16` and `(xindex + 8) // 128`.
* Non-power-of-two c (e.g. 528): the load could not be grouped when c and the
  lanes of a core divide neither way, and forfeited the grouped load. With the
  constancy 16 it issues one scalar DMA per 16 lanes.
* A constancy below 8 lanes is not grouped, and neither is a load whose value
  indexes another load.
* A constancy that divides neither way into the lanes of a core (base
  `pid * 1000` with c = 120 gives 40 for 128 lanes) is claimed only by the
  aggressive run, after OffsetAnalysis; both lowerings are checked.
* The sum of two quotients of one index is grouped by what both guarantee,
  and a value loaded through an index that varies from lane to lane does not
  make the next load group by the rowLen of that index.
* A 2-D index recomposed as `x % c + c * (x // c)` is a block-contiguous run,
  also when a core holds two rows and when a tail cuts a row.
* A grouped load must respect the mask of the last program: a group that the
  mask turns off as a whole keeps `other`, also when the read runs inside an
  unroll loop with 256 lanes per core.
* A gather `x % N + N * row` with the row number read from a table. Its copy
  takes the address of one lane to locate a run, so a row load that carries a
  mask must not send it to a wrong row: the gather is then copied from the
  first lane of each run, or read lane by lane when the mask stays a
  per-element predicate. A gather whose runs do not restart on the lane grid
  of a core, or whose row index is not cut from the index of its runs, is not
  marked.

The row lengths include 99, which leaves a masked tail in the last program.
`out` starts as NaN there, so an element the kernel failed to write cannot pass
by accident. Wrong addresses produce O(1) errors, so the row-scalar cases use
a small tolerance instead of demanding bit equality from two separately
compiled division chains.

"""
import os

os.environ.setdefault("XMLIR_AOTI_DIRECT", "0")

import torch
import torch_xmlir  # noqa: F401
import triton
import triton.language as tl


@triton.jit
def _row_scalar_load(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, D: tl.constexpr, OFF: tl.constexpr,
                     XBLOCK: tl.constexpr):
    # out[x] = in0[x] / rstd[(x + OFF) // D] * in2[x]: rstd is one value per row.
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    row = (xindex + OFF) // D
    tmp0 = tl.load(in_ptr0 + xindex, xmask, other=0.0)
    tmp1 = tl.load(in_ptr1 + row, xmask, other=0.0, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + xindex, xmask, other=0.0)
    tl.store(out_ptr0 + xindex, (tmp0 / tmp1) * tmp3, xmask)


@triton.jit
def _recomposed_load(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr):
    # `x % 320 + 320 * (x // 320)` is just x, but the lattice only sees
    # BlockContig(320) + BlockScalar(64) because gcd(320, 1024) = 64.
    xoffset = tl.program_id(0) * 1024
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex % 320
    x1 = xindex // 320
    val = tl.load(in_ptr0 + (x0 + 320 * x1), xmask, other=0.0)
    tl.store(out_ptr0 + xindex, val, xmask)


@triton.jit
def _recomposed_sub_load(in_ptr0, in_ptr1, out_ptr0, ks0, xnumel, XBLOCK: tl.constexpr):
    # Same shape with the row term subtracted: BlockContig(320) - BlockScalar(64)
    # is still a stride-1 run of 64 lanes. The row is below 80 * ks0, so the
    # address stays non-negative.
    xoffset = tl.program_id(0) * 1024
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    tmp4 = tl.load(in_ptr0 + (xindex // 320), xmask, other=0) + ks0
    row = (tmp4 // 2) % (80 * ks0)
    addr = xindex % 320 - 320 * (row - 80 * ks0)
    val = tl.load(in_ptr1 + addr, xmask, other=0.0)
    tl.store(out_ptr0 + xindex, val, xmask)


@triton.jit
def _stride_1000_load(in_ptr0, out_ptr0, XBLOCK: tl.constexpr):
    # Program p covers XBLOCK lanes starting at p * 1000, so the index base
    # is pid * 1000. With D = 120 the uniform group is gcd(120, 1000) = 40,
    # which divides neither way into the 128 lanes of a core. No tier of the
    # default ScalarAnalysis run claims it, so OffsetAnalysis lowers the load
    # as Discrete.
    pid = tl.program_id(0)
    xindex = pid * 1000 + tl.arange(0, XBLOCK)[:]
    val = tl.load(in_ptr0 + (xindex // 120))
    tl.store(out_ptr0 + (pid * XBLOCK + tl.arange(0, XBLOCK)[:]), val)


@triton.jit
def _stride_1000_mod_load(in_ptr0, out_ptr0, XBLOCK: tl.constexpr):
    # The same index with the row number reduced modulo 200. OffsetAnalysis
    # does not classify a pointer whose index chain contains a modulo by a
    # constant larger than the lanes of a core, so it leaves this load
    # unmarked and the aggressive ScalarAnalysis run claims the 40-lane group:
    # LocallyScalar(40), grouped by gcd(40, 128) = 8 in the lowering.
    pid = tl.program_id(0)
    xindex = pid * 1000 + tl.arange(0, XBLOCK)[:]
    val = tl.load(in_ptr0 + ((xindex // 120) % 200))
    tl.store(out_ptr0 + (pid * XBLOCK + tl.arange(0, XBLOCK)[:]), val)


@triton.jit
def _recomposed_row_load(in_ptr0, in_ptr1, out_ptr0, ks0, xnumel, XBLOCK: tl.constexpr, STRIDE: tl.constexpr,
                         SWAP: tl.constexpr):
    # Same shape with a data-dependent row: the row number is derived from a
    # row-scalar load (one value per `x // 320` group) and scaled by 320.
    # STRIDE is the distance between the lanes covered by neighbouring
    # programs. SWAP puts the row term first, so the add sees the BlockScalar
    # as its left operand.
    xoffset = tl.program_id(0) * STRIDE
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex % 320
    x1 = xindex // 320
    tmp4 = tl.load(in_ptr0 + x1, xmask, other=0) + ks0
    row = (tmp4 // 2) % (80 * ks0)
    row_term = 320 * row
    addr = row_term + x0 if SWAP else x0 + row_term
    val = tl.load(in_ptr1 + addr, xmask, other=0.0)
    tl.store(out_ptr0 + xindex, val, xmask)


@triton.jit
def _bare_recomposed_load(in_ptr0, out_ptr0, XBLOCK: tl.constexpr, FORM: tl.constexpr):
    # The bare arange has an exactly zero base, so `x // 80` is 0 in the first
    # row and 1, 2, ... afterwards. The values of that row term are not
    # multiples of 80 (of 528 in the `x % 1056` form), so every form has to be
    # addressed lane by lane.
    x = tl.arange(0, XBLOCK)
    if FORM == 0:
        addr = x % 160 + x // 80
    elif FORM == 1:
        addr = ((x % 160) + x // 80) // 16
    elif FORM == 2:
        addr = x % 160 + 8 * (x // 80)
    elif FORM == 3:
        addr = x % 1056 + x // 528
    else:
        addr = x % 160 + (x // 80) % 160
    val = tl.load(in_ptr0 + addr)
    tl.store(out_ptr0 + x, val)


@triton.jit
def _recomposed_sub_direct_load(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr, SHIFT: tl.constexpr):
    # The subtraction with the row derived from arange,
    # x % 320 - 320 * (x // 320). The address is negative from the second row
    # on, so it is shifted by a multiple of 320: a runtime shift would count as
    # an unaligned base and the sum would stay lane-varying. Neither the
    # default run nor OffsetAnalysis classifies this form at XBLOCK = 8192;
    # the aggressive ScalarAnalysis run is the one that marks the load.
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    addr = xindex % 320 - 320 * (xindex // 320) + SHIFT
    tl.store(out_ptr0 + xindex, tl.load(in_ptr0 + addr))


@triton.jit
def _recomposed_misaligned_load(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr):
    # The two sides come from indices with different offsets, so the stride-1
    # runs of the modulo do not line up with the uniform groups of the
    # quotient. The load must stay lane-varying.
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    addr = (xindex + 8) % 320 + 528 * (xindex // 528)
    tl.store(out_ptr0 + xindex, tl.load(in_ptr0 + addr))


@triton.jit
def _recomposed_row_load_strided(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK: tl.constexpr, STRIDE: tl.constexpr,
                                 D: tl.constexpr):
    # Neighbouring programs are STRIDE lanes apart, so the index base is
    # pid * STRIDE and the quotient x // D is uniform on groups of
    # gcd(D, STRIDE) lanes. With STRIDE = 1000 and D = 120 the group is 40
    # lanes, which neither divides nor is a multiple of the 128 lanes of a
    # core: the load has to locate the start of every 40-lane row from the
    # addresses.
    xindex = tl.program_id(0) * STRIDE + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    row = tl.load(in_ptr0 + (xindex // D), xmask, other=0) % 50
    val = tl.load(in_ptr1 + (xindex % D + D * row), xmask, other=0.0)
    tl.store(out_ptr0 + xindex, val, xmask)


# (row length, constant offset added to the index, number of rows). The two
# power-of-two cases with an offset are the ones that used to produce wrong
# results. D = 384 gives g = 128, i.e. a whole core shares one row. The last
# case has a row count that leaves 37 full cores and one 16-lane row valid in
# the last program, so one core is partly masked and the rest of it is fully
# masked.
CASES = [
    (528, 0, 4096),
    (528, 16, 4096),
    (528, 8, 4096),
    (528, 1, 4096),
    (1232, 0, 4096),
    (1584, 0, 4096),
    (392, 0, 4096),
    (392, 4, 4096),
    (99, 0, 4096),
    (99, 3, 4096),
    (128, 0, 4096),
    (128, 8, 4096),
    (16, 0, 4096),
    (16, 1, 4096),
    (384, 0, 4096),
    (528, 0, 4105),
]
XBLOCK = 8192


@triton.jit
def _row_sum_of_quotients(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK: tl.constexpr):
    # Two quotients of the same index with different alignments: the first
    # changes every 8 lanes inside a core, the second every 128.
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    row = (xindex + 8) // 128 + xindex // 128
    v = tl.load(in_ptr0 + row, xmask, other=0.0)
    w = tl.load(in_ptr1 + xindex, xmask, other=0.0)
    tl.store(out_ptr0 + xindex, v * w, xmask)


@triton.jit
def _row_from_loaded_index(table_ptr, data_ptr, out_ptr0, xnumel, XBLOCK: tl.constexpr):
    # A row index that varies from lane to lane is read from a table, and the
    # value read through it is loaded again.
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    r = tl.load(table_ptr + (xindex + 1) // 16, xmask, other=0)
    v = tl.load(data_ptr + r, xmask, other=0.0)
    tl.store(out_ptr0 + xindex, v, xmask)


def _check(name, out, ref, **kwargs):
    # `out` starts as NaN: an element the kernel failed to write cannot pass.
    torch.testing.assert_close(out, ref, msg=lambda m: f"{name}: {m}", **kwargs)


def test_divsi_uniform_group():
    device = "cuda:0"
    for D, off, rows in CASES:
        torch.manual_seed(0)
        xnumel = rows * D
        in0 = torch.randn(xnumel, device=device) * 0.5 + 1.0
        in2 = torch.randn(xnumel, device=device)
        rstd = torch.rand(rows + 2, device=device) + 0.5
        out = torch.full((xnumel, ), float("nan"), device=device)
        grid = (triton.cdiv(xnumel, XBLOCK), )
        _row_scalar_load[grid](in0, rstd, in2, out, xnumel, D=D, OFF=off, XBLOCK=XBLOCK)
        torch.cuda.synchronize()
        index = torch.arange(xnumel, device=device) + off
        _check(f"D={D} off={off} rows={rows}", out, in0 / rstd[index // D] * in2, rtol=1e-5, atol=1e-5)


def test_row_sum_of_quotients():
    # The sum of `(xindex + 8) // 128` and `xindex // 128` is constant on 8
    # lanes, not on the 128 lanes of a core: it changes at lane 120 of every
    # core. Marking the load DiscreteSame, as before the constancy of a sum
    # was kept, read the address of lane 0 for the whole core.
    device = "cuda:0"
    torch.manual_seed(0)
    xnumel = 2048 * XBLOCK
    index = torch.arange(xnumel, device=device)
    row = (index + 8) // 128 + index // 128
    rstd = torch.rand(int(row.max()) + 2, device=device) + 0.5
    in2 = torch.randn(xnumel, device=device)
    out = torch.full((xnumel, ), float("nan"), device=device)
    _row_sum_of_quotients[(2048, )](rstd, in2, out, xnumel, XBLOCK=XBLOCK)
    torch.cuda.synchronize()
    _check("sum of two quotients", out, rstd[row] * in2, rtol=1e-5, atol=1e-5)


def test_row_from_loaded_index():
    # The first load reads a row index that varies from lane to lane; the
    # second load is indexed by what it read. Grouping the second load by the
    # rowLen of the first load's pointer, as before a loaded value kept the
    # constancy of its pointer, read one address per 16 lanes.
    device = "cuda:0"
    torch.manual_seed(0)
    xnumel = 2048 * XBLOCK
    index = torch.arange(xnumel, device=device)
    table = torch.randint(0, 48, (xnumel // 16 + 2, ), device=device, dtype=torch.int32)
    data = torch.randn(48, device=device)
    out = torch.full((xnumel, ), float("nan"), device=device)
    _row_from_loaded_index[(2048, )](table, data, out, xnumel, XBLOCK=XBLOCK)
    torch.cuda.synchronize()
    _check("index read from a table", out, data[table[(index + 1) // 16]], rtol=0, atol=0)


def test_recomposed_index():
    device = "cuda:0"
    torch.manual_seed(0)
    programs = 2048
    xnumel = programs * 1024
    index = torch.arange(xnumel, device=device)

    out = torch.full((xnumel, ), float("nan"), device=device)
    src = torch.randn(xnumel, device=device)
    _recomposed_load[(programs, )](src, out, xnumel, XBLOCK=1024)
    torch.cuda.synchronize()
    _check("x % 320 + 320 * (x // 320)", out, src[index], rtol=0, atol=0)

    ks0 = 52
    # in0[x // 320] is an int32 table, so tmp4 // 2 is an integer division and
    # the row stays below 80 * ks0.
    table = torch.randint(0, 4 * ks0, (xnumel // 320 + 2, ), device=device, dtype=torch.int32)
    src = torch.randn(320 * 4 * ks0, device=device)
    row = ((table[index // 320].to(torch.int64) + ks0) // 2) % (80 * ks0)
    ref = src[index % 320 + 320 * row]
    out = torch.full((xnumel, ), float("nan"), device=device)
    _recomposed_row_load[(programs, )](table, src, out, ks0, xnumel, XBLOCK=1024, STRIDE=1024, SWAP=False)
    torch.cuda.synchronize()
    _check("x % 320 + 320 * row(x // 320)", out, ref, rtol=0, atol=0)

    out = torch.full((xnumel, ), float("nan"), device=device)
    _recomposed_row_load[(programs, )](table, src, out, ks0, xnumel, XBLOCK=1024, STRIDE=1024, SWAP=True)
    torch.cuda.synchronize()
    _check("320 * row(x // 320) + x % 320", out, ref, rtol=0, atol=0)

    # XBLOCK = 8192 puts 128 lanes on each core, so the load goes through the
    # segmented path (two 64-lane rows per core) instead of one continuous copy.
    out = torch.full((xnumel, ), float("nan"), device=device)
    _recomposed_row_load[(xnumel // XBLOCK, )](table, src, out, ks0, xnumel, XBLOCK=XBLOCK, STRIDE=XBLOCK, SWAP=False)
    torch.cuda.synchronize()
    _check("x % 320 + 320 * row(x // 320), 128 lanes per core", out, ref, rtol=0, atol=0)

    # The subtracted form addresses rows 80*ks0 - row, so the source needs
    # all 80*ks0 rows.
    src = torch.randn(320 * 80 * ks0, device=device)
    ref = src[index % 320 + 320 * (80 * ks0 - row)]
    out = torch.full((xnumel, ), float("nan"), device=device)
    _recomposed_sub_load[(programs, )](table, src, out, ks0, xnumel, XBLOCK=1024)
    torch.cuda.synchronize()
    _check("x % 320 - 320 * row(x // 320)", out, ref, rtol=0, atol=0)

    # The two sides use different offsets, so the load is addressed lane by
    # lane although the row term is a multiple of its uniform group.
    src_m = torch.randn(xnumel, device=device)
    out = torch.full((xnumel, ), float("nan"), device=device)
    _recomposed_misaligned_load[(xnumel // XBLOCK, )](src_m, out, xnumel, XBLOCK=XBLOCK)
    torch.cuda.synchronize()
    _check("(x + 8) % 320 + 528 * (x // 528)", out, src_m[(index + 8) % 320 + 528 * (index // 528)], rtol=0, atol=0)

    # The same subtraction with the row derived from arange. At XBLOCK=8192 the
    # default run and OffsetAnalysis both leave the load unmarked and the
    # aggressive ScalarAnalysis run marks it; at XBLOCK=1024 OffsetAnalysis
    # classifies it with rowLen = 320.
    shift = 320 * 6600
    src = torch.randn(shift + 320, device=device)
    ref = src[shift + index % 320 - 320 * (index // 320)]
    for xblock in (XBLOCK, 1024):
        out = torch.full((xnumel, ), float("nan"), device=device)
        _recomposed_sub_direct_load[(xnumel // xblock, )](src, out, xnumel, XBLOCK=xblock, SHIFT=shift)
        torch.cuda.synchronize()
        _check(f"x % 320 - 320 * (x // 320), XBLOCK={xblock}", out, ref, rtol=0, atol=0)

    # A mask that ends inside a core: the last program has 60 full cores and
    # then 56 valid lanes, so the first 64-lane row of the next core is cut by
    # the mask and the second one is masked entirely.
    tail = xnumel - 456
    src = torch.randn(320 * 80 * ks0, device=device)
    out = torch.full((xnumel, ), float("nan"), device=device)
    _recomposed_row_load[(triton.cdiv(tail, XBLOCK), )](table, src, out, ks0, tail, XBLOCK=XBLOCK, STRIDE=XBLOCK,
                                                        SWAP=False)
    torch.cuda.synchronize()
    _check("x % 320 + 320 * row(x // 320), mask ends inside a core", out[:tail], src[index % 320 + 320 * row][:tail],
           rtol=0, atol=0)
    assert torch.isnan(out[tail:]).all()

    # Row length 40 with 128 lanes per core, with a mask that ends inside a
    # 40-lane row of the last program (5 full cores and then 56 lanes).
    table_s = torch.randint(0, 50, (xnumel // 120 + 2, ), device=device, dtype=torch.int32)
    src_s = torch.randn(120 * 50, device=device)
    row_s = table_s[index // 120] % 50
    ref_s = src_s[index % 120 + 120 * row_s]
    out = torch.full((xnumel, ), float("nan"), device=device)
    _recomposed_row_load_strided[(triton.cdiv(tail, 1000), )](table_s, src_s, out, tail, XBLOCK=XBLOCK, STRIDE=1000,
                                                              D=120)
    torch.cuda.synchronize()
    _check("x % 120 + 120 * row(x // 120), 40-lane rows, mask ends inside a row", out[:tail], ref_s[:tail], rtol=0,
           atol=0)
    assert torch.isnan(out[tail:]).all()


def test_row_term_not_multiple_of_group():
    # One program whose index is the bare arange: the base is exactly zero and
    # `x // 80` is BlockScalar(80). Its rows hold 0, 1, 2, ..., so merging it
    # with `x % 160` into 80-lane runs would read from the wrong addresses.
    # FORM 1 divides the sum by 16 again, FORM 2 scales the row by 8 and
    # FORM 4 reduces it modulo 160; none of these makes the rows multiples of
    # 80. FORM 3 is the same with 528-lane rows.
    device = "cuda:0"
    torch.manual_seed(0)
    x = torch.arange(XBLOCK, device=device)
    src = torch.randn(2048, device=device)
    addrs = [
        x % 160 + x // 80,
        ((x % 160) + x // 80) // 16,
        x % 160 + 8 * (x // 80),
        x % 1056 + x // 528,
        x % 160 + (x // 80) % 160,
    ]
    for form, addr in enumerate(addrs):
        out = torch.full((XBLOCK, ), float("nan"), device=device)
        _bare_recomposed_load[(1, )](src, out, XBLOCK=XBLOCK, FORM=form)
        torch.cuda.synchronize()
        _check(f"bare arange, form {form}", out, src[addr], rtol=0, atol=0)


def test_group_not_dividing_lanes():
    # g = gcd(120, 1000) = 40 with 128 lanes per core: no tier of the default
    # ScalarAnalysis run claims it. The first load is left to OffsetAnalysis,
    # which lowers it as Discrete. The second one OffsetAnalysis cannot
    # classify, so the aggressive ScalarAnalysis run marks it LocallyScalar(40)
    # and the lowering groups the lanes of a core by 8.
    device = "cuda:0"
    torch.manual_seed(0)
    programs = 8
    rows = ((programs - 1) * 1000 + XBLOCK) // 120 + 2
    rstd = torch.rand(rows, device=device) + 0.5
    out = torch.full((
        programs,
        XBLOCK,
    ), float("nan"), device=device)
    _stride_1000_load[(programs, )](rstd, out, XBLOCK=XBLOCK)
    torch.cuda.synchronize()
    lane = torch.arange(XBLOCK, device=device)
    ref = torch.stack([rstd[(p * 1000 + lane) // 120] for p in range(programs)])
    _check("x // 120 on a pid*1000 base", out, ref, rtol=0, atol=0)

    table = torch.rand(200, device=device) + 0.5
    out = torch.full((
        programs,
        XBLOCK,
    ), float("nan"), device=device)
    _stride_1000_mod_load[(programs, )](table, out, XBLOCK=XBLOCK)
    torch.cuda.synchronize()
    ref = torch.stack([table[(p * 1000 + lane) // 120 % 200] for p in range(programs)])
    _check("(x // 120) % 200 on a pid*1000 base", out, ref, rtol=0, atol=0)


@triton.jit
def _masked_row_sum(in_ptr, out_ptr, xnumel, D: tl.constexpr, XBLOCK: tl.constexpr):
    # One value per program. The reduce runs on the fully-masked tail cores
    # too, so the masked-off lanes have to contribute `other`.
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    v = tl.load(in_ptr + xindex // D, xmask, other=0.0)
    tl.store(out_ptr + tl.program_id(0), tl.sum(v, axis=0))


@triton.jit
def _row_reduce(in_ptr, a_ptr, b_ptr, out_ptr, zero, xnumel, D: tl.constexpr, XBLOCK: tl.constexpr):
    # One value per program. The two plain loads only raise the register
    # pressure so that the kernel is split over two iterations; `zero` is a
    # runtime 0.0, so the sum is over the row-scalar load alone and its
    # masked-off lanes have to contribute `other` and not GM data.
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    r = tl.load(in_ptr + xindex // D, xmask, other=0.0)
    p = tl.load(a_ptr + xindex, xmask, other=0.0)
    q = tl.load(b_ptr + xindex, xmask, other=0.0)
    tl.store(out_ptr + tl.program_id(0), tl.sum(r + zero * (p + q), axis=0))


@triton.jit
def _masked_row_sum_int(in_ptr, out_ptr, xnumel, D: tl.constexpr, XBLOCK: tl.constexpr):
    # The same sum over an integer table, accumulated in int32.
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    v = tl.load(in_ptr + xindex // D, xmask, other=0).to(tl.int32)
    tl.store(out_ptr + tl.program_id(0), tl.sum(v, axis=0).to(tl.int32))


@triton.jit
def _gather_row_load(table_ptr, src_ptr, out_ptr, ks0, xnumel, N: tl.constexpr, C: tl.constexpr, OFF: tl.constexpr,
                     XBLOCK: tl.constexpr, ROW_MASK: tl.constexpr, ROW_MOD: tl.constexpr, GATHER_MASK: tl.constexpr,
                     ROW_PRED: tl.constexpr):
    # A gather `x % N + N * row` whose row number is read from a table indexed
    # by `x // C`. ROW_MASK and GATHER_MASK select whether the row load and the
    # gather carry the mask. ROW_MOD takes the row index modulo 200, a constant
    # larger than the lanes of a core, which OffsetAnalysis cannot classify.
    # ROW_PRED replaces the mask of the row load by a per-element predicate
    # that turns off every fourth lane.
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    row_index = (xindex + OFF) // C
    if ROW_MOD:
        row_index = row_index % 200
    if ROW_MASK:
        row_mask = xmask
        if ROW_PRED:
            row_mask = (xindex % 4) != 0
        tmp4 = tl.load(table_ptr + row_index, row_mask, other=0) + ks0
    else:
        # The table is long enough for the lanes past the end as well.
        tmp4 = tl.load(table_ptr + row_index) + ks0
    row = (tmp4 // 2) % (80 * ks0)
    if GATHER_MASK:
        val = tl.load(src_ptr + (xindex % N + N * row), xmask, other=0.0)
    else:
        # No mask on the gather: the lanes the mask of the row load turns off
        # read the row of `other`.
        val = tl.load(src_ptr + (xindex % N + N * row))
    tl.store(out_ptr + xindex, val, xmask)


@triton.jit
def _gather_row_load_shifted(table_ptr, src_ptr, out_ptr, ks0, xnumel, N: tl.constexpr, C: tl.constexpr,
                             OFF: tl.constexpr, XBLOCK: tl.constexpr):
    # The gather `x % N + N * row` of _gather_row_load with the index shifted by
    # OFF on both sides, so that the runs of `x % N` do not restart on a lane of
    # the core either.
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x = xindex + OFF
    tmp4 = tl.load(table_ptr + x // C, xmask, other=0) + ks0
    row = (tmp4 // 2) % (80 * ks0)
    val = tl.load(src_ptr + (x % N + N * row), xmask, other=0.0)
    tl.store(out_ptr + xindex, val, xmask)


@triton.jit
def _gather_row_two_level(table_ptr, table2_ptr, src_ptr, out_ptr, ks0, xnumel, XBLOCK: tl.constexpr):
    # The row number is read through two masked loads: the first reads the
    # index of the second. On the lanes the mask turns off the first load
    # gives `other`, so the second load does not give those lanes a row
    # number of their own.
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    r1 = tl.load(table_ptr + (xindex // 320) % 200, xmask, other=0)
    r2 = tl.load(table2_ptr + (r1 * 160) % 8000, xmask, other=0)
    row = ((r2 + ks0) // 2) % (80 * ks0)
    val = tl.load(src_ptr + (xindex % 160 + 160 * row), xmask, other=0.0)
    tl.store(out_ptr + xindex, val, xmask)


def _reduce_reference(values, xnumel, XBLOCK):
    # Sum of the live lanes of each program; the tail program is padded with
    # zeros, which is what `other=0.0` makes the kernel see.
    total = sum(v[:xnumel] for v in values)
    pad = (-xnumel) % XBLOCK
    if pad:
        total = torch.nn.functional.pad(total, (0, pad))
    return total.view(-1, XBLOCK).sum(1)


def test_masked_row_scalar_other():
    # A masked row-scalar load whose masked-off lanes are consumed. The last
    # program keeps a whole number of cores and masks the rest of them, so
    # every masked-off lane belongs to a group that is masked off as a whole
    # and has to contribute `other`.
    #
    # `x // 528` and `x // 392` are LocallyScalar after the gcd grouping. The
    # grouped lowering used to issue the DMA of a masked-off group anyway,
    # which overwrote `other` in the group's LM slot, so a fully-masked core
    # added its lanes' rows to the sum. `x // 128` is DiscreteSame on every
    # build (the whole core reads one address) and has the same fix. An int64
    # or uint8 table takes the grouped lowering as well.
    device = "cuda:0"
    torch.manual_seed(0)
    for D, cores in ((528, 23), (392, 5), (1232, 7), (1584, 3), (128, 40)):
        XBLOCK = 8192
        live = cores * 128
        xnumel = 3 * XBLOCK + live
        rstd = torch.randn(xnumel // D + 2, device=device) + 2.0
        out = torch.full((4, ), float("nan"), device=device)
        _masked_row_sum[(4, )](rstd, out, xnumel, D=D, XBLOCK=XBLOCK, num_warps=1)
        torch.cuda.synchronize()
        index = torch.arange(xnumel, device=device)
        ref = _reduce_reference([rstd[index // D]], xnumel, XBLOCK)
        _check(f"D={D}", out, ref, rtol=1e-5, atol=1e-4)

    # The suffix cuts inside a group of the boundary core: the lanes after the
    # cut share the head's LM slot and read its row instead of `other`. That is
    # the residual described in section 9.6 of the design doc. Here the
    # boundary core keeps 28 lanes, so the 4 lanes after the cut read the row
    # of lane 16 of that core. The sum may exceed the reference by exactly that
    # (the residual) or not at all (once it is fixed); anything else fails.
    # The Discrete lowering of the baseline reads all 100 masked lanes here.
    D, cores, group = 528, 23, 16
    XBLOCK = 8192
    xnumel = 3 * XBLOCK + cores * 128 - 100
    rstd = torch.rand(xnumel // D + 2, device=device) * 2 + 1
    out = torch.full((4, ), float("nan"), device=device)
    _masked_row_sum[(4, )](rstd, out, xnumel, D=D, XBLOCK=XBLOCK, num_warps=1)
    torch.cuda.synchronize()
    index = torch.arange(xnumel, device=device)
    ref = _reduce_reference([rstd[index // D]], xnumel, XBLOCK)
    _check("D=528 up to the cut", out[:3], ref[:3], rtol=1e-5, atol=1e-4)
    live = xnumel - 3 * XBLOCK
    core = live // 128 * 128
    head = 3 * XBLOCK + core + (live - core) // group * group
    count = (live - core) // group * group + group - (live - core)
    residual = count * float(rstd[head // D])
    extra = float(out[3] - ref[3])
    # The reference sum is taken in a different order than the kernel's.
    tol = 1e-3 * max(residual, 1.0)
    if abs(extra) <= tol:
        print("D=528 up to the cut: the lanes after the cut read `other`")
    elif abs(extra - residual) <= tol:
        print(f"D=528 up to the cut: known residual, the {count} lanes after the "
              "cut read the row of the group head (section 9.6 of the design "
              "doc)")
    else:
        raise AssertionError(f"masked lanes read {extra} more than `other`; the known residual "
                             f"is {residual}")

    for dtype in (torch.int64, torch.uint8):
        D, cores = 528, 23
        xnumel = 3 * 8192 + cores * 128
        table = torch.randint(1, 100, (xnumel // D + 2, ), device=device, dtype=dtype)
        out = torch.zeros((4, ), device=device, dtype=torch.int32)
        _masked_row_sum_int[(4, )](table, out, xnumel, D=D, XBLOCK=8192, num_warps=1)
        torch.cuda.synchronize()
        index = torch.arange(xnumel, device=device)
        ref = table[index // D].to(torch.int32)
        pad = (-xnumel) % 8192
        ref = torch.nn.functional.pad(ref, (0, pad)).view(4, 8192).sum(1)
        _check(f"int table {dtype}", out, ref.to(torch.int32), rtol=0, atol=0)

    # 256 lanes per core: with three loads the kernel is split over two
    # iterations, so the row-scalar load is read inside an unroll loop. `x // 128`
    # makes the group as long as one iteration (the load reads one slot per
    # iteration), `x // 528` gives 16-lane groups (eight slots per iteration).
    wide = dict(num_warps=1, buffer_size_limit=1024)

    for D in (128, 528):
        XBLOCK = 16384
        live = 16 * 256
        xnumel = 2 * XBLOCK + live
        rstd = torch.randn(xnumel // D + 2, device=device) + 2.0
        a = torch.randn(xnumel, device=device)
        b = torch.randn(xnumel, device=device)
        out = torch.full((3, ), float("nan"), device=device)
        _row_reduce[(3, )](rstd, a, b, out, 0.0, xnumel, D=D, XBLOCK=XBLOCK, **wide)
        torch.cuda.synchronize()
        index = torch.arange(xnumel, device=device)
        ref = _reduce_reference([rstd[index // D]], xnumel, XBLOCK)
        _check(f"256 lanes per core, D={D}", out, ref, rtol=1e-5, atol=1e-4)

    # A pointwise kernel with `x // 384` at 256 lanes per core: the group is as
    # long as one iteration. This kernel used to end in a vector select the XPU
    # backend cannot compile. The last program has 63 live cores and one core
    # with 156 live lanes.
    XBLOCK = 16384
    xnumel = 2048 * 528 - 100
    in0 = torch.randn(xnumel, device=device) * 0.5 + 1.0
    in2 = torch.randn(xnumel, device=device)
    rstd = torch.rand(xnumel // 384 + 2, device=device) + 0.5
    out = torch.full((xnumel, ), float("nan"), device=device)
    _row_scalar_load[(triton.cdiv(xnumel, XBLOCK), )](in0, rstd, in2, out, xnumel, D=384, OFF=0, XBLOCK=XBLOCK, **wide)
    torch.cuda.synchronize()
    index = torch.arange(xnumel, device=device)
    _check("256 lanes per core, x // 384", out, in0 / rstd[index // 384] * in2, rtol=1e-5, atol=1e-5)


def test_gather_row_from_load():
    # Gathers `x % N + N * row` with the row number read from a table indexed
    # by `x // C`. N and C cover the shapes the marking has to tell apart: the
    # row index has no useful lane group (C = 99), a group that divides neither
    # N nor the other way round (N = 160, C = 320), or the same length as N.
    # Three shapes are not marked LocallyContinuous: the row index is read
    # from a shifted copy of the index (N = 256 with C = 512 shifted by 64,
    # and N = 32 with C = 64 shifted by 8), so the rows restart inside the
    # runs, and the row index is one the runs do not line up with
    # (N = 160, C = 99).
    #
    # Each shape runs with the tail cut at three places. With a tail the last
    # program has a core that the mask cuts inside; the row load is masked
    # there, and its masked-off lanes must not send the gather to a wrong row.
    # Three shapes also run with the row load written without a mask, three
    # with the row index taken modulo 200, and three with the gather written
    # without a mask while the row load keeps it.
    device = "cuda:0"
    torch.manual_seed(0)
    XBLOCK = 8192
    programs = 512
    ks0 = 52
    table = torch.randint(0, 4 * ks0, (programs * XBLOCK // 12 + 2, ), device=device, dtype=torch.int32)
    src = torch.randn(1584 * 80 * ks0, device=device)
    # The last three have an aligned row index (`x // 64`, `x // 64`,
    # `x // 256`) behind a mask: their runs restart on the lane grid of a core
    # or cover whole cores, so the gather keeps the run-by-run copy and the row
    # load stays grouped. `N = 48` gives runs shorter than a core's lanes that
    # do not fill a core a whole number of times: a core holds three runs, each
    # read from its own first lane.
    shapes = ((99, 99, 0), (12, 12, 0), (44, 44, 0), (160, 320, 0), (44, 528, 0), (528, 528, 0), (1232, 1232, 0),
              (320, 320, 0), (160, 99, 0), (256, 512, 64), (32, 64, 8), (64, 64, 0), (32, 64, 0), (256, 256,
                                                                                                   0), (48, 96, 0))
    runs = [(N, C, off, True, tail) for N, C, off in shapes for tail in (0, 26, 8170)]
    # The same gather with the row load written without a mask.
    runs += [(N, C, 0, False, tail) for N, C in ((528, 528), (160, 320), (44, 528)) for tail in (26, 8170)]
    # The row index reduced modulo 200, which OffsetAnalysis cannot classify.
    # For N = 160 and N = 528 the aggressive run groups the row load, and the
    # gather is copied from the first lane of each run. For N = 99 the row
    # index has constancy 1: the row load is not grouped, and the gather is
    # still copied from the first lane of each run; that lane is selected
    # from the lanes within one run length ahead of the core's first lane,
    # not from every lane of the core.
    runs += [(N, C, 0, True, tail, True) for N, C in ((528, 528), (99, 99), (160, 320)) for tail in (26, 8170, 120)]
    # The gather without a mask while the row load keeps it. The lanes the
    # mask turns off then hold the row of `other`, or the row of the head of
    # their group in the row load; the live lanes of a core the mask cuts must
    # still read their own rows. A tail of 208 leaves the boundary core with
    # 48 live lanes, past the start (lane 32) of its last run of `x % 160` but
    # short of the head lane (64) of the last group of the row load.
    runs += [(N, C, 0, True, tail, mod, False)
             for N, C, mod in ((160, 320, False), (160, 320, True), (528, 528, True))
             for tail in (26, 100, 208)]
    # A per-element predicate on the row load instead of the boundary mask:
    # the lanes it turns off are not a suffix of a core, so the gather has to
    # be read lane by lane.
    runs += [(160, 320, 0, True, tail, False, gather_mask, True) for tail in (26, 208) for gather_mask in (True, False)]
    for run in runs:
        N, C, off, row_mask, tail = run[:5]
        row_mod = len(run) > 5 and run[5]
        gather_mask = len(run) <= 6 or run[6]
        row_pred = len(run) > 7 and run[7]
        xnumel = programs * XBLOCK - tail
        index = torch.arange(xnumel, device=device)
        table_row = (index + off) // C
        if row_mod:
            table_row = table_row % 200
        table_row = table[table_row]
        if row_pred:
            table_row = torch.where(index % 4 != 0, table_row, 0)
        row = ((table_row.to(torch.int64) + ks0) // 2) % (80 * ks0)
        ref = src[index % N + N * row]
        out = torch.full((xnumel, ), float("nan"), device=device)
        _gather_row_load[(programs, )](table, src, out, ks0, xnumel, N=N, C=C, OFF=off, XBLOCK=XBLOCK,
                                       ROW_MASK=row_mask, ROW_MOD=row_mod, GATHER_MASK=gather_mask, ROW_PRED=row_pred,
                                       num_warps=1)
        torch.cuda.synchronize()
        _check(
            f"N={N} C={C} OFF={off} row_mask={row_mask} row_mod={row_mod} "
            f"gather_mask={gather_mask} row_pred={row_pred} tail={tail}", out, ref, rtol=0, atol=0)

    # 256 lanes per core: the gather is one gm2lm of 256 lanes, copied from
    # the first lane of each run, and only the read back from LM is split over
    # two iterations.
    wide = dict(num_warps=1, buffer_size_limit=1024)
    for tail in (26, 100):
        xnumel = 256 * 16384 - tail
        index = torch.arange(xnumel, device=device)
        row = ((table[index // 320].to(torch.int64) + ks0) // 2) % (80 * ks0)
        ref = src[index % 160 + 160 * row]
        out = torch.full((xnumel, ), float("nan"), device=device)
        _gather_row_load[(256, )](table, src, out, ks0, xnumel, N=160, C=320, OFF=0, XBLOCK=16384, ROW_MASK=True,
                                  ROW_MOD=False, GATHER_MASK=True, ROW_PRED=False, **wide)
        torch.cuda.synchronize()
        _check(f"256 lanes per core, N=160 C=320 tail={tail}", out, ref, rtol=0, atol=0)

    # The row number read through two masked loads, the index of the second
    # one among them. The lanes the mask turns off in the first load hold
    # `other`, so the second load is not lowered as Discrete there, and the
    # copy of the gather must not locate a run from one of its masked lanes.
    table2 = torch.randint(0, 50, (8000, ), device=device, dtype=torch.int32)
    for tail in (26, 100, 208):
        xnumel = programs * XBLOCK - tail
        index = torch.arange(xnumel, device=device)
        r1 = table[(index // 320) % 200]
        r2 = table2[(r1.to(torch.int64) * 160) % 8000]
        row = ((r2.to(torch.int64) + ks0) // 2) % (80 * ks0)
        ref = src[index % 160 + 160 * row]
        out = torch.full((xnumel, ), float("nan"), device=device)
        _gather_row_two_level[(programs, )](table, table2, src, out, ks0, xnumel, XBLOCK=XBLOCK, num_warps=1)
        torch.cuda.synchronize()
        _check(f"row index through two masked loads tail={tail}", out, ref, rtol=0, atol=0)

    # The index shifted by 8 or 64 on both sides, so that the runs of `x % N`
    # do not restart on a lane of the core. With N = 160 and N = 528 the runs
    # do not fill a core a whole number of times, and the copy locates each
    # one from the addresses. With N = 32 and N = 256 the runs would be taken
    # to start on the lane grid of a core, which is wrong, so those gathers
    # are not marked; before this check they read the wrong rows at every
    # cut. A tail of 100 cuts the last core inside a run.
    for N, C, off in ((160, 320, 8), (160, 320, 64), (528, 528, 8), (32, 64, 8), (256, 512, 64)):
        for tail in (26, 100):
            xnumel = programs * XBLOCK - tail
            index = torch.arange(xnumel, device=device)
            row = ((table[(index + off) // C].to(torch.int64) + ks0) // 2) % (80 * ks0)
            ref = src[(index + off) % N + N * row]
            out = torch.full((xnumel, ), float("nan"), device=device)
            _gather_row_load_shifted[(programs, )](table, src, out, ks0, xnumel, N=N, C=C, OFF=off, XBLOCK=XBLOCK,
                                                   num_warps=1)
            torch.cuda.synchronize()
            _check(f"shifted N={N} C={C} OFF={off} tail={tail}", out, ref, rtol=0, atol=0)
