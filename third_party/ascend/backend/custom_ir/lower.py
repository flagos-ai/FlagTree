"""Wave 0 lowering core: allocate, synthesize sync, then gate on L1/L2.

Three stages, each independently auditable:

`allocate`  — deterministic first-fit with 32 B alignment. Offsets are
              *materialized* into the Custom IR as `placement={"offset": …}`,
              and then re-read back from `cake_ir.effects.allocations` to prove
              the verifier sees the same layout the allocator chose. An arena
              overflow is a hard rejection (`CapacityError`), never a silent
              truncation and never a silently dropped buffer.

`synthesize_sync` — the rule table, kept separate from schedule construction so
              Stage O4 can diff the emitted flag list against the edge list
              statement by statement. Deleting one rule entry must be caught by
              L2, so the table is the single point of truth with no fallback.

`gate`      — `cake_ir.verify.analyze`, which runs L1 (S1–S8 static) and L2
              (event_sim + boundary_sim). Its verdict is passed through
              unmodified: there is no way to downgrade `counterexample` to a
              warning, and `inconclusive` is never treated as a pass.
"""
from __future__ import annotations

import dataclasses
import secrets

from . import contract
from .errors import (CapacityError, EjectionBlocked, Inconclusive, LoweringError,
                     UNSUPPORTED_OP, Verdict)
from .ir import MAX_TILE_BYTES, MAX_TILE_REPEATS, TARGETS, Program

ALIGN = 32

# (producer pipe, consumer pipe) -> event id. Event ids are per (src, dst) pipe
# pair on this hardware and must stay below the 8 available events; Wave 0 uses
# one channel per pair at generation 0. An absent key means "this edge has no
# licensed rule" and the lowering refuses to invent one.
SYNC_RULES = {
    ("MTE2", "V"): 0,      # UB filled by DMA, consumed by the vector unit
    ("V", "MTE3"): 0,      # vector output, consumed by the store-out DMA
    ("MTE3", "MTE2"): 0,   # buffer reuse across iterations (ping-pong)
    ("V", "V"): 0,         # vector self-dependency across UB buffers
    ("V", "S"): 0,         # Wave 2: reduced UB value read into an S-register
    ("MTE2", "MTE3"): 0,   # DMA relay with no vector consumer
    ("MTE2", "MTE1"): 0,   # cube staging (Wave 1)
    ("MTE1", "M"): 0,
    ("M", "FIX"): 0,
    ("FIX", "MTE3"): 0,
}


@dataclasses.dataclass(frozen=True)
class Placement:
    bid: str
    space: str
    dtype: str
    extent: int
    offset: int
    nbytes: int
    align: int
    shape: tuple = ()       # on-chip view shape (a gapped row is (1, extent))


@dataclasses.dataclass(frozen=True)
class Edge:
    src_pipe: str
    dst_pipe: str
    buf: str
    channel: tuple      # cake_ir channel tuple
    after: int          # tile index the edge departs from
    before: int         # tile index the edge arrives at
    kind: str           # "RAW" | "WAR"
    site_after: int     # MLIR line of the producer
    site_before: int    # MLIR line of the consumer
    has_set: bool = True    # False only under an injected single-half fault
    has_wait: bool = True


@dataclasses.dataclass(frozen=True)
class Lowered:
    program: Program
    placements: tuple
    edges: tuple
    schedule: object
    arena_bytes: dict
    capacity: dict
    target_name: str
    # How this schedule was built, so `gate()` can rebuild it from the program
    # and prove the `schedule` field really is what that program lowers to
    # (Round-3 P0-6). Recorded rather than re-derived from a default: a lowered
    # program built with a shrunken rule table or an injected fault must rebuild
    # *that* schedule, not the default one.
    rules: object = None
    inject_faults: tuple = ()
    # (tile index, pipe) pairs where a `PipeBarrier<PIPE_V>` precedes the tile.
    # A `V->V` SetFlag is not a hard event on this hardware (S6 rejects it), so a
    # chained second vector op over the first one's output has to be ordered by a
    # pipe barrier instead. Derived from the program, so `statement_plan` and the
    # text reconciler agree on exactly where it goes.
    barriers: tuple = ()


def _align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


def _active_expr(t, block):
    """`clamp(bound - pid*extent, 0, extent)` as a cake_ir expression.

    Built here — not inside the emitter — so the number that reaches
    `DataCopyExtParams._blk_len` and the number the parser proved are literally
    the same two integers. The expression is kept whole (rather than bound to a
    local) so the emitted statement is self-contained and the reconciler can read
    the bound straight out of the text it is about to hand bisheng.
    """
    from cake_ir.expr import lift, make
    return make("min", lift(t.extent),
                make("max", lift(0), make("sub", lift(t.bound),
                                          make("mul", block, lift(t.extent)))))


def vector_barriers(program: Program) -> tuple:
    """Tile indices where a `PipeBarrier<PIPE_V>` must precede the tile.

    Wave 0 never needed one: its single vector op read buffers the DMA had just
    filled, which is what the `MTE2->V` flag is for. Wave 1's chained form
    (`(x+y)*2.0`) has a vector op *reading a vector op's output*, and that edge
    has no hard event on AIV — cake_ir's S6 refuses `('local','V','V',…)`
    outright, so `b.link` is not available and inventing an event id is not an
    option either. The hardware's own intra-pipe ordering primitive is
    `PipeBarrier<PIPE_V>`, emitted by `b.barrier("pipe", ("V",))`.

    Derived from the tile list (a compute tile reading a buffer a *previous*
    compute tile wrote) rather than from a hand-kept flag, so the plan the text
    reconciler checks cannot drift from the schedule.
    """
    written_by_v: dict = {}
    out = []
    for idx, t in enumerate(program.tiles):
        if t.kind == "compute":
            if any(written_by_v.get(s) is not None for s in t.srcs):
                out.append((idx, "V"))
            written_by_v[t.buf] = idx
        elif t.kind == "load":
            written_by_v.pop(t.buf, None)
    return tuple(out)


def tail_guard_expr(t, block):
    """`active > 0` — the condition a masked tile's statement is issued under.

    A masked tile's length is `clamp(K - pid*N, 0, N)`, and for a bound that ends
    before the last block of the grid that clamp is **zero** for every block past
    the tail (e.g. `maskk` with N=300000 on a 48-block grid: blocks 37..47 own no
    live element at all). A zero-length copy is not an issuable instruction on
    this hardware, and cake_ir agrees — S4 refuses a live extent of 0 — so the
    statement is guarded rather than issued with a length that means "nothing".

    The guard is emitted for *every* masked tile, not only for the tiles that can
    provably reach zero. One shape for every masked statement is what lets the
    reconciler prove the guard is present and operative on each of them; a
    sometimes-guarded form would make "no guard" invisible on the tiles that kept
    one. cake_ir enumerates both branches of an `ir.If` (boundary_sim tightens the
    predicate's bounds in each arm), so the zero-length arm is *proved* to issue
    nothing rather than being skipped by the simulator.
    """
    from cake_ir.expr import lift, make
    return make("gt", _active_expr(t, block), lift(0))


def _emit_tile(b, r, handles, t, idx: int, program: Program) -> None:
    """Emit one admitted tile into the active AIV role.

    A masked tile goes inside its `active > 0` guard (see `tail_guard_expr`); an
    unmasked tile is emitted bare. The `b.if_` sits *inside* `b.build`'s per-tile
    step, so cake_ir still numbers the guarded statement as one statement —
    `// AIV:<n>.yes.0` — and the plan the reconciler holds keeps its indices.
    """
    if t.masked:
        with b.if_(tail_guard_expr(t, r.block)):
            _emit_tile_body(b, r, handles, t)
        return
    _emit_tile_body(b, r, handles, t)


def _emit_tile_body(b, r, handles, t) -> None:
    """The one statement a tile becomes, without its tail guard."""
    if t.kind == "load":
        dst = handles[t.buf]
        src = _gm_view(b, handles[t.param], r, t)
        if t.masked:
            b.copy(dst, src, kind="pad", valid=(_active_expr(t, r.block),), pad=t.other)
        else:
            b.copy(dst, src)
    elif t.kind == "store":
        dst = _gm_view(b, handles[t.param], r, t)
        if t.masked:
            b.copy(dst, handles[t.buf], kind="pad", valid=(_active_expr(t, r.block),))
        else:
            b.copy(dst, handles[t.buf])
    elif t.kind == "compute":
        args = [handles[s] for s in t.srcs]
        if t.scalar is not None:
            args.append(t.scalar)
        if t.masked:
            b.vec(t.op, handles[t.buf], *args, valid=(_active_expr(t, r.block),))
        else:
            b.vec(t.op, handles[t.buf], *args)
    elif t.kind == "reduce":
        # A 1-D sum over a UB row, folded through an explicit scratch buffer.
        # `b.reduce` emits the `ReduceSum`; the `PipeBarrier<PIPE_V>` after it
        # orders the fold against the DMA that publishes its result — a V->MTE3
        # SetFlag alone does not order the write of `dst` against the copy of it.
        # The destination view is rank-0 (`origin=(0,0)`) so cake_ir sizes the
        # Reduce as a scalar into the first element of the 32 B staging block;
        # the block's remaining lanes are never read (the `DataCopyPad` below
        # moves 4 bytes), so the lane extent is the whole block and only [0] is
        # ever observed.
        dst = b.view(handles[t.buf], shape=(), origin=(0, 0))
        b.reduce(t.op, dst, handles[t.srcs[0]], 0, t.extent, handles[t.scratch])
        b.barrier("pipe", ("V",))
    elif t.kind == "store_scalar":
        # Publish the reduced value with a 4-byte `DataCopyPad` on MTE3 *and not*
        # the S-unit `SetValue` Wave 2 started with. The S store is a
        # non-coherent read-modify-write of the surrounding 32 B line: 48 blocks
        # writing `out[0..47]` (192 B, inside one cache line) lose each other's
        # writes — measured on 910C, ~7-31 of 48 slots persisted, a different
        # subset per run. The pad copy is a DMA that touches only its 4 bytes;
        # measured exact 48/48 over 20 consecutive runs. cake_ir requires the
        # source to be a 32 B-row UB view and the GM destination to be the
        # `(1, 1)` window onto `out[block]`, which is what `pad_cols` carries.
        pad = b.view(handles[t.staging], shape=(1, t.pad_cols))
        gm = handles[t.param].rows(r.block, 1).cols(0, t.blk_elems)
        b.copy(gm, pad, kind="pad", valid=(1, t.blk_elems))
    else:
        raise LoweringError(f"tile at commonir L{t.site}: unknown kind {t.kind!r}")


def _gm_view(b, handle, r, t):
    """The GM slice one tile addresses: `[block*row_stride, +extent)`.

    A dense row uses the 1-D row handle cake_ir builds for `param[block]`. A
    gapped row needs a 2-D view (`rows(block, 1).cols(0, extent)`) because the
    emitted descriptor is `DataCopyParams{nBurst=1, lenBurst=extent, gap=...}`
    over a declared `(grid, row_stride)` parameter — and that is also what makes
    the emitter print `block * row_stride` as the base offset instead of
    `block * extent`, i.e. the gap is skipped rather than copied.
    """
    view = handle[r.block] if t.row_stride == t.extent else \
        handle.rows(r.block, 1).cols(0, t.extent)
    return view


def allocate(program: Program, capacity: dict) -> tuple:
    """First-fit over each space, in first-touch order, 32 B aligned.

    Deterministic by construction: the visit order is the order buffers first
    appear in the admitted tile list, and first-fit over a sorted span list has
    no tie-breaking freedom.
    """
    used: dict = {}
    out = []
    for decl in program.buffers:
        cap = capacity.get(decl.space)
        if cap is None:
            raise LoweringError(f"{decl.bid}: unknown arena {decl.space}")
        nbytes = decl.nbytes
        # Bound each vector buffer by the hardware envelope this path was proved
        # for, not only by total UB. A single in-place buffer could otherwise
        # reach 768 repeats (196608 B) — inside UB, but past the 384-repeat
        # range that was measured exact on the device. Refusing here keeps
        # "verified" meaning "verified", and makes the limit explicit rather
        # than a latent assumption about how large a Muls the SDK will split.
        if decl.space == "UB" and nbytes > MAX_TILE_BYTES:
            raise Inconclusive(
                "unbounded_scalar", f"{decl.bid}",
                f"buffer {decl.bid} is {nbytes} B ({nbytes // 256} repeats of 256 B) "
                f"but the proved Wave 0 envelope is {MAX_TILE_BYTES} B "
                f"({MAX_TILE_REPEATS} repeats); larger tiles are untested on 910C")
        offset = 0
        for lo, hi, _ in sorted(used.get(decl.space, [])):
            if offset + nbytes <= lo:
                break
            offset = _align_up(hi)
        offset = _align_up(offset)
        end = offset + nbytes
        if end > cap:
            raise CapacityError(decl.space, end, cap, decl.bid)
        used.setdefault(decl.space, []).append((offset, end, decl.bid))
        out.append(Placement(decl.bid, decl.space, decl.dtype, decl.extent,
                             offset, nbytes, ALIGN, tuple(decl.shape)))
    arena = {s: max(e for _, e, _ in spans) for s, spans in used.items()}
    return tuple(out), arena


def accesses(t) -> tuple:
    """(buffer, mode) pairs for one tile, in program order.

    `Tile.buf` is a *destination* for load/compute and a *source* for store, so
    the mode cannot be inferred from the kind alone — a store that reused a
    destination slot it never wrote would be a WAR, not a WAW. A compute tile may
    read any number of operands (Wave 1's `vadd` reads two).
    """
    if t.kind == "load":
        return ((t.buf, "w"),)
    if t.kind == "compute":
        return tuple((b, "r") for b in t.srcs) + ((t.buf, "w"),)
    if t.kind == "store":
        return ((t.buf, "r"),)
    if t.kind == "reduce":
        # A reduce consumes its source tile on V and lands the scalar in a UB
        # slot the MTE3 publish reads. Modelled as read-src/write-dst so the
        # MTE2->V flag before it and the V->MTE3 flag after it both fall out of
        # the dataflow graph rather than being hand-placed.
        return tuple((b, "r") for b in t.srcs) + ((t.buf, "w"),)
    if t.kind == "store_scalar":
        return ((t.buf, "r"),)
    raise LoweringError(f"tile: unknown kind {t.kind!r}")


def dataflow_edges(program: Program) -> list:
    """RAW/WAR/WAW edges over buffers, in tile order. This is the only sync source."""
    last_writer: dict = {}       # bid -> (tile index, pipe)
    last_reader: dict = {}       # bid -> tile index
    edges = []
    for idx, t in enumerate(program.tiles):
        for bid, mode in accesses(t):
            if mode == "r":
                pw = last_writer.get(bid)
                if pw is not None and pw[1] != t.pipe:
                    edges.append((pw[0], idx, pw[1], t.pipe, bid, "RAW",
                                  program.tiles[pw[0]].site, t.site))
            else:
                pw = last_writer.get(bid)
                if pw is not None and pw[1] != t.pipe:
                    edges.append((pw[0], idx, pw[1], t.pipe, bid, "WAW",
                                  program.tiles[pw[0]].site, t.site))
                pr = last_reader.get(bid)
                if pr is not None and program.tiles[pr].pipe != t.pipe:
                    edges.append((pr, idx, program.tiles[pr].pipe, t.pipe, bid, "WAR",
                                  program.tiles[pr].site, t.site))
        for bid, mode in accesses(t):
            if mode == "r":
                last_reader[bid] = idx
            else:
                last_writer[bid] = (idx, t.pipe)
    seen, out = set(), []
    for e in edges:                     # a WAR and a RAW can name the same pair
        key = (e[0], e[1], e[2], e[3], e[4])
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out


def synthesize_sync(program: Program, rules: dict | None = None) -> tuple:
    """Apply the rule table to the dataflow edges. No edge, no flag; no fallback.

    `rules` exists so Stage O4 (and the negative tests) can shrink the table and
    prove that L2 catches the resulting program. It defaults to SYNC_RULES and
    there is no code path that fills in a missing rule.
    """
    table = SYNC_RULES if rules is None else rules
    out = []
    for after, before, src, dst, buf, kind, sa, sb in dataflow_edges(program):
        flag = table.get((src, dst))
        if flag is None:
            raise Inconclusive(
                "unsupported_op", f"L{sb}",
                f"no licensed sync rule for {kind} {src}->{dst} on {buf}; "
                f"refusing to emit an unproven synchronization")
        out.append(Edge(src, dst, buf, ("local", src, dst, flag), after, before,
                        kind, sa, sb))
    return tuple(out)


def licensed_flags(edges) -> tuple:
    """The flag pairs the schedule actually emits: one per (producer, consumer) pair.

    Wave 1 made this a real distinction. A two-input `vadd` has *two* dataflow
    edges into the compute tile (one per loaded buffer) but needs **one**
    `SetFlag<HardEvent::MTE2_V>`: both copies are issued in program order on the
    single MTE2 queue, so the flag raised after the last of them means every
    earlier one has landed as well. Emitting a flag per buffer is not merely
    redundant — cake_ir's R2 rejects the second generation on the same channel,
    and (measured on the simulator) deleting the *first* of such a pair is not a
    bug at all: the wait on the last flag already orders it.

    So the grouping is where the sync budget is decided, and it is derived from
    the edge list alone (no hidden state), which is what lets `statement_plan`
    reproduce it exactly for the text reconciliation. A flag belongs after the
    **last** producer feeding that consumer, which is where it is emitted.
    """
    groups: dict = {}
    for i, e in enumerate(edges):
        key = (e.before, e.src_pipe, e.dst_pipe)
        if key not in groups:
            groups[key] = []
        groups[key].append(i)
    out = []
    for (before, src, dst), idxs in sorted(groups.items()):
        rep = edges[max(idxs)]           # the last producer of this consumer
        out.append((before, src, dst, rep.channel[3], rep, tuple(idxs)))
    return tuple(out)


def build(program: Program, *, target_name: str = "dav-2201",
          aiv: int | None = None, cake=None, rules: dict | None = None,
          inject_faults: tuple = ()) -> Lowered:
    """Lower an admitted Program into a cake_ir Schedule plus its metadata.

    `inject_faults` entries are pipe pairs `(src, dst)`; every licensed flag on
    that pair is deleted before the schedule is built, so the program L2 verifies
    is the program that would be emitted.
    """
    cake = cake or contract.import_cake()
    from cake_ir.builder import _load_target, schedule as new_schedule
    from cake_ir.effects import allocations

    # Only targets this pair has been proved for. cake_ir happens to have a
    # dav-3510 descriptor, so `_load_target("dav-3510")` *succeeds* and would
    # produce a schedule verified against a different generation's capacities
    # and stamped with whatever arch the emitter happened to hardcode.
    if target_name not in TARGETS:
        raise Inconclusive(UNSUPPORTED_OP, "target",
                           f"target {target_name!r} is not admitted; Wave 0 is proved only "
                           f"for {sorted(TARGETS)} (refusing to lower or stamp across "
                           f"generations)")
    target = _load_target(target_name)
    caps = target.capabilities()["capacities"]
    placements, arena = allocate(program, caps)
    edges = synthesize_sync(program, rules)
    flags = licensed_flags(edges)
    for fault in inject_faults:
        if fault not in {(e.src_pipe, e.dst_pipe) for e in edges}:
            raise LoweringError(f"inject_faults: no licensed edge {fault}")
        edges = tuple(e for e in edges if (e.src_pipe, e.dst_pipe) != fault)
        flags = tuple(f for f in flags if (f[1], f[2]) != fault)

    grid = program.grid
    aiv = grid if aiv is None else aiv
    if aiv != grid:
        raise LoweringError(f"AIV count {aiv} != grid {grid}: Wave 0 is one program per core")

    b = new_schedule(program.name, target_name, aic=0, aiv=aiv)
    # A parameter's GM view is `(grid, row pitch)`; a row stride of `pitch`
    # addresses `block * pitch`. Wave 2 adds a per-parameter pitch (a row of
    # `COLS` elements next to one scalar per block). A scalar column keeps the
    # 2-D `(grid, 1)` form so `out[block]` is a `(1, 1)` window the 4-byte
    # `DataCopyPad` can address; the copy's `blockLen` is what makes it one
    # element, not the declared shape.
    handles = {}
    for p in program.params:
        pitch = p.pitch
        handles[p.py_name] = b.param(p.py_name, p.dtype, (grid, pitch), access=p.access)

    by_before: dict = {}
    for before, src, dst, ev, rep, _idxs in flags:
        by_before.setdefault(before, []).append((src, dst, ev, rep))
    barriers = vector_barriers(program)
    barrier_at = {idx: pipe for idx, pipe in barriers}

    with b.role("AIV") as r:
        # Local buffers are declared inside the role: cake_ir records the owning
        # engine on the Buffer, and S2 rejects a UB buffer with no owner.
        for pl in placements:
            handles[pl.bid] = b.buffer(pl.bid, pl.space, pl.dtype, pl.shape,
                                       align=pl.align, placement={"offset": pl.offset})
        for idx, t in enumerate(program.tiles):
            # Flags land *before* the consumer that needs them, which is where
            # the last producer of each pipe pair leaves them.
            for src, dst, ev, _rep in by_before.get(idx, ()):
                b.link(("local", src, dst, ev), 0)
            if idx in barrier_at:
                b.barrier("pipe", (barrier_at[idx],))
            _emit_tile(b, r, handles, t, idx, program)
    sched = b.finish()

    # The offset the allocator chose must be the offset the verifier and the
    # emitter both see. If they ever diverge, every downstream proof is about a
    # different program, so this is a hard failure rather than a warning.
    allocs = allocations(sched, target, {})
    for pl in placements:
        got = allocs[pl.bid].offset
        if got != pl.offset:
            raise LoweringError(
                f"{pl.bid}: placement offset {pl.offset} not honoured (verifier sees {got}); "
                f"refusing to emit")
    return Lowered(program, placements, edges, sched, arena,
                   {k: caps[k] for k in arena}, target_name,
                   rules=None if rules is None else dict(rules),
                   inject_faults=tuple(inject_faults), barriers=barriers)


_SEAL_KEY = secrets.token_bytes(32)


def _payload(receipt) -> str:
    import json
    return json.dumps({
        "l1": receipt.l1, "l2": receipt.l2, "l1_static": receipt.l1_static,
        "l2_sim": receipt.l2_sim, "status": receipt.status, "arch": receipt.arch,
        "target_name": receipt.target_name, "contract_digest": receipt.contract_digest,
        "identity": receipt.identity, "pins_descriptor": receipt.pins_descriptor,
        "pins_recipes": receipt.pins_recipes, "rules": list(receipt.rules),
        # Round-3 P2-2: `cost` is verification evidence like every other field.
        # Leaving it outside the payload let `dataclasses.replace(r,
        # cost={"forged": True})` keep a valid seal, so a receipt could cite
        # arithmetic the verifier never produced. Canonicalized (sorted keys,
        # compact separators, str leaves) so dict ordering cannot change the seal.
        "cost": json.dumps(receipt.cost, sort_keys=True, separators=(",", ":"),
                           default=str),
    }, sort_keys=True)


def _seal(receipt) -> str:
    """HMAC over the receipt, keyed with a process-private key.

    Round-2 P1-1: the old seal was a plain SHA-256 over fields the caller can
    read, so `dataclasses.replace(r, pins_descriptor="", seal=r.expected_seal())`
    produced a "verified" receipt with no pins at all. A key that never leaves
    this module cannot be recomputed by a caller, so a receipt whose fields were
    edited is detectably not one this module issued.

    The seal is one of *two* defences: `eject.emit()` also re-runs `gate()` and
    compares every field, so even a receipt issued by this module for a
    different program/target is refused.
    """
    import hashlib
    import hmac
    return hmac.new(_SEAL_KEY, _payload(receipt).encode(), hashlib.sha256).hexdigest()


def seal_is_valid(receipt) -> bool:
    """True only for a receipt this module sealed and nobody has edited since."""
    import hmac
    try:
        return hmac.compare_digest(receipt.seal, _seal(receipt))
    except Exception:
        return False


@dataclasses.dataclass(frozen=True)
class GateReceipt:
    """Proof that `gate()` ran on *this* program, for *this* target/contract.

    Not a dict. `emit()` used to read `evidence["l1"]` and trust it, so a caller
    could pass `{"l1": "FAKE", "l2": "FAKE", "pins": {"descriptor": "bogus"}}`
    and get exactly that text in the verification header. Here the fields are
    computed inside `gate()` from the verifier's own report, the type cannot be
    constructed with a forged verdict (`__post_init__` re-checks the invariant),
    and `seal` is an HMAC under a process-private key binding the receipt to the
    program identity, the target, and the read-only contract digest. `emit()`
    re-runs `gate()` and compares every field, so neither mutation/construction
    nor a reseal reproduces a passing receipt.
    """
    l1: str                 # "PASS"
    l2: str                 # "FULL"
    l1_static: str          # "complete"
    l2_sim: str             # "no_counterexample"
    status: str             # "valid"
    arch: str               # derived from the validated target
    target_name: str
    contract_digest: str
    identity: str           # lower.identity(lowered)
    pins_descriptor: str
    pins_recipes: str
    rules: tuple
    cost: dict
    seal: str               # HMAC over every field above (module-private key)

    def __post_init__(self) -> None:
        if (self.l1, self.l2, self.l1_static, self.l2_sim, self.status) != (
                "PASS", "FULL", "complete", "no_counterexample", "valid"):
            raise ValueError(f"GateReceipt cannot record a non-passing verdict: {self}")

    def describe(self) -> dict:
        """The audit-facing view (a fresh dict; mutating it affects nothing)."""
        return {"status": self.status, "l1_static": self.l1_static,
                "l2_sim": self.l2_sim, "l1": self.l1, "l2": self.l2,
                "rules": list(self.rules), "pins": {"descriptor": self.pins_descriptor,
                                                   "recipes": self.pins_recipes},
                "cost": self.cost, "identity": self.identity, "arch": self.arch,
                "target_name": self.target_name, "contract_digest": self.contract_digest}


def schedule_digest(lowered: Lowered) -> str:
    """Canonical digest of the *schedule* that will actually be emitted.

    `Program.contract()` describes the admitted IR, but the emitter consumes the
    cake_ir `Schedule` built from it. Two different programs can share a
    contract-shaped identity if only the schedule differs (Round-2 P0-6: a
    schedule rebuilt from a module with a different scalar was swapped into a
    lowered program and the original receipt was accepted). So the identity must
    cover the schedule itself, serialized by cake_ir's own canonical form.
    """
    import hashlib
    import json
    payload = json.dumps(lowered.schedule.to_dict(), sort_keys=True,
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def identity(lowered: Lowered) -> str:
    """Digest of the exact program the evidence is supposed to describe.

    `emit()` stamps whatever evidence dict it is handed, so a caller could pair
    a passing bundle with a different (or broken) schedule. `gate()` records
    this digest and `emit()` recomputes it, which binds the stamp to the
    program rather than to the caller's word. cake_ir re-verifies too, but the
    stamp must be truthful on this side as well.

    Covers the admitted program, the placement layout, the licensed edges *and*
    the serialized schedule: any of those being substituted for another
    program's is a different emission under the same stamp.
    """
    import hashlib
    h = hashlib.sha256()
    h.update(lowered.program.contract().encode())
    h.update(f"|sched:{schedule_digest(lowered)}".encode())
    for pl in lowered.placements:
        h.update(f"|{pl.bid}:{pl.space}@{pl.offset}+{pl.nbytes}".encode())
    for e in lowered.edges:
        h.update(f"|{e.src_pipe}>{e.dst_pipe}:{e.buf}:{e.kind}:{e.before}".encode())
    for idx, pipe in lowered.barriers:
        h.update(f"|barrier:{idx}:{pipe}".encode())
    return h.hexdigest()


def rebuild(lowered: Lowered, *, cake=None) -> Lowered:
    """Lower `lowered.program` again, from scratch, with the same construction.

    Round-3 P0-6: `identity()` covers the serialized schedule, but a caller can
    put a *different* schedule into a `Lowered` and then call `gate()` on it —
    the receipt is freshly sealed, so it really does describe the emission, and
    the emission really does implement the substituted schedule. The only thing
    that is false is the implicit claim "this schedule is what `program` lowers
    to". This function is how that claim gets checked rather than assumed.
    """
    return build(lowered.program, target_name=lowered.target_name,
                 cake=cake, rules=lowered.rules,
                 inject_faults=lowered.inject_faults)


def gate(lowered: Lowered, *, cake=None) -> GateReceipt:
    """L1 + L2 fail-closed verification. Returns an unforgeable receipt."""
    cake = cake or contract.import_cake()
    from cake_ir.verify import analyze

    # Bind the schedule to the program *before* verifying it. A schedule that
    # was swapped in (or edited) is a program this gate was never asked about,
    # so proving properties of it would be proving them about the wrong kernel
    # while the stamp names the right one.
    expected = rebuild(lowered, cake=cake)
    if schedule_digest(lowered) != schedule_digest(expected):
        raise Inconclusive(
            UNSUPPORTED_OP, "schedule",
            f"the schedule in this Lowered is not the one {lowered.program.name!r} lowers "
            f"to (digest {schedule_digest(lowered)[:16]} != "
            f"{schedule_digest(expected)[:16]}); L1/L2 would prove the substituted "
            f"schedule while the stamp names the admitted program")
    if identity(lowered) != identity(expected):
        raise Inconclusive(
            UNSUPPORTED_OP, "schedule",
            "placements/edges in this Lowered differ from what the admitted program "
            "lowers to; refusing to verify a bundle that was assembled by hand")

    try:
        report = analyze(lowered.schedule)
    except ValueError as err:      # cake_ir.require raises ValueError
        raise Inconclusive("unsupported_op", "L1", f"static admission refused: {err}") from err

    static = report.evidence.get("static", {})
    bounded = report.evidence.get("bounded_sim", {})
    if not (report.status == "valid"
            and static.get("status") == "complete"
            and isinstance(bounded, dict)
            and bounded.get("verdict") == "no_counterexample"):
        raise EjectionBlocked(report.status,
                              list(report.diagnostics) or [report.status])
    if static.get("pins") != bounded.get("pins"):
        raise EjectionBlocked("pin_mismatch",
                              [{"rule": "pins", "message": "L1 and L2 disagree on target pins"}])
    pins = static.get("pins") or {}
    arch = TARGETS[lowered.target_name][0]
    # The module's own hacc.target must agree with the target we lowered for;
    # otherwise the proof is about a different chip than the source asked for.
    # `parse()` already refused unknown SoCs, so this is the *cross*-check, and
    # it is done again here because `Lowered` can be constructed by hand.
    if getattr(lowered.program, "arch", None) != arch:
        raise Inconclusive(UNSUPPORTED_OP, "target",
                           f"module was built for {lowered.program.arch!r} but this descent "
                           f"targets {lowered.target_name!r} ({arch}); refusing to stamp a "
                           f"proof about one chip onto a kernel for another")
    receipt = GateReceipt(
        l1="PASS", l2="FULL",
        l1_static=static.get("status"), l2_sim=bounded.get("verdict"),
        status=report.status, arch=arch, target_name=lowered.target_name,
        contract_digest=contract.digest(),
        identity=identity(lowered),
        pins_descriptor=str(pins.get("descriptor", "")),
        pins_recipes=str(pins.get("recipes", "")),
        rules=tuple(static.get("rules") or ()),
        cost=report.evidence.get("cost", {}),
        seal="")
    return dataclasses.replace(receipt, seal=_seal(receipt))


def expected_receipt(lowered: Lowered, *, cake=None) -> GateReceipt:
    """Re-run the whole gate from scratch and return the receipt it *would* issue.

    This is what `emit()` compares a caller-supplied receipt against. Re-deriving
    the fields is strictly stronger than re-checking the seal: even a receipt
    issued by this module for another program, another target, or a cake_ir
    that has since changed compares unequal field by field.
    """
    return gate(lowered, cake=cake)
