"""Ejection: stamped Ascend C out of a verified Custom IR program.

The gatekeeper ordering is the whole point, so it is enforced structurally:

  1. `gate()` must return L1=PASS and L2=FULL for *this* schedule;
  2. only then is `cake_ir.eject` called, and its own independent gate is allowed
     to run again (two gates, not one);
  3. the emitted text is then *re-read* and reconciled against the Custom IR:
     every surviving tile must own exactly one provenance comment, every sync
     edge exactly one SetFlag and one WaitFlag, and the count must match. A
     mismatch means the emitter and the IR disagree, which blocks the ejection
     even though the verifier passed.

Step 3 is what makes "delete one sync line, get caught on the spot" true at the
*source* level rather than only at the IR level: the reconciliation compares the
text we are about to hand to bisheng against the edge list we proved.
"""
from __future__ import annotations

import dataclasses
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import contract
from .errors import EjectionBlocked, LoweringError
from .ir import TARGETS, Program
from .lower import Lowered, identity as _identity

ARCH = "DAV_2201"
BISHENG_ARCH = "dav-c220-vec"

class Emission:
    source: str
    path: Path | None
    stamp: str
    sites: tuple            # (statement comment, mlir line, tile index)
    edge_count: int
    set_count: int
    wait_count: int
    contract_digest: str
    pins: str


def find_devkit() -> Path:
    """Locate the CANN toolkit that bisheng was built against."""
    env = os.environ.get("ASCEND_HOME_PATH")
    roots = [Path(env) / "aarch64-linux"] if env else []
    roots += sorted(Path("/usr/local/Ascend").glob("cann-*/aarch64-linux"))
    for r in roots:
        if (r / "include" / "kernel_operator.h").is_file() or \
           (r / "asc" / "include" / "kernel_operator.h").is_file():
            return r
    raise LoweringError(
        "no CANN toolkit with kernel_operator.h found; set ASCEND_HOME_PATH")


def include_flags(devkit: Path) -> list:
    cands = ["include", "asc/include", "asc/include/basic_api",
             "ascendc/include/basic_api", "tikcpp/tikcfw",
             "tikcpp/tikcfw/interface", "tikcpp/tikcfw/impl"]
    out = []
    for c in cands:
        p = devkit / c
        if p.is_dir():
            out += ["-I", str(p)]
    if not out:
        raise LoweringError(f"{devkit}: no include directories found")
    return out


def _stamp(lowered: Lowered, receipt, digest: str) -> str:
    """Every field comes from the verified receipt, never from a literal."""
    return (f"// flagtree-verify: L1={receipt.l1}, L2={receipt.l2}, "
            f"arch={receipt.arch}, contract={digest[:16]}, "
            f"l1-static={receipt.l1_static}, l2-sim={receipt.l2_sim}, "
            f"target={receipt.target_name}\n"
            f"// custom-ir: program={lowered.program.name}, grid={lowered.program.grid}, "
            f"tiles={len(lowered.program.tiles)}, sync-edges={len(lowered.edges)}, "
            f"ub={lowered.arena_bytes.get('UB', 0)}/{lowered.capacity.get('UB', 0)} B\n"
            f"// custom-ir: digest={lowered.program.contract()[:32]}\n"
            f"// custom-ir: pin={receipt.pins_descriptor[:32]}")


def statement_plan(lowered: Lowered) -> tuple:
    """The exact statement sequence the emitter must produce, in order.

    cake_ir numbers its `// AIV:<n>` comments by *statement*, not by tile, so a
    tile index is not a key into the emitted text. This plan is that key: it is
    built from the Custom IR alone and each entry must appear once, in order.

    Entries:
        ("set", src, dst, licensed_event_id)
        ("wait", src, dst, licensed_event_id)
        ("barrier", pipe)
        ("tile", tile_index, pipe)
        ("reduce", tile_index, pipe)          # the `ReduceSum` of a reduce tile

    Wave 2's row-sum is the first tile that is **not** one statement. A `reduce`
    tile emits `ReduceSum` *and* the `PipeBarrier<PIPE_V>` that orders the fold
    against the DMA that publishes its result — two numbered statements. A
    `store_scalar` tile is a single `DataCopyPad` (4-byte UB->GM copy on MTE3),
    so it plans as one `tile` whose body the pad checker inspects. cake_ir
    numbers statements, not tiles, so the plan is expanded to the statement
    level here; every entry must still appear once, in order, or the reconciler
    refuses.

    The event id is carried because it is the thing a forged/stale flag body
    gets wrong; without it the reconciler can only see that *a* SetFlag exists,
    not that it is the one the rule table licensed.

    Flags come from `lower.licensed_flags` — one per (producer, consumer) pipe
    pair, not one per dataflow edge — so a two-input `vadd` plans exactly one
    `MTE2->V` pair even though it has two `MTE2->V` edges. The barrier entries
    come from `lower.vector_barriers`, i.e. from the same derivation the schedule
    was built with.
    """
    from .lower import licensed_flags
    flags = licensed_flags(lowered.edges)
    by_before: dict = {}
    for before, src, dst, ev, _rep, _idxs in flags:
        by_before.setdefault(before, []).append((src, dst, ev))
    barrier_at = dict(lowered.barriers)
    plan = []
    for idx, t in enumerate(lowered.program.tiles):
        for src, dst, ev in by_before.get(idx, ()):
            plan.append(("set", src, dst, ev))
            plan.append(("wait", src, dst, ev))
        if idx in barrier_at:
            plan.append(("barrier", barrier_at[idx]))
        if t.kind == "reduce":
            # `b.reduce` then the V barrier inside `_emit_tile_body`.
            plan.append(("reduce", idx, t.pipe))
            plan.append(("barrier", "V"))
        elif t.kind == "store_scalar":
            # A single 4-byte UB->GM `DataCopyPad` inside the body.
            plan.append(("scalar_store", idx, t.pipe))
        else:
            plan.append(("tile", idx, t.pipe))
    return tuple(plan)



_STATEMENT = re.compile(
    r"^(?P<indent>\s*)// AIV:(?P<idx>\d+)"
    # A masked tile is issued inside its `active > 0` arm, and cake_ir numbers the
    # statement inside a branch as `<idx>.yes.<n>`. The *statement* number is
    # still the plan index — a branch does not consume a number — so the path is
    # captured to prove the guard is where it should be, not to renumber.
    r"(?P<path>\.(?:yes|no)\.\d+)?"
    r" (?P<what>.+)$", re.M)

# The `if ((<expr>)) {` line cake_ir prints for a guarded statement.
_GUARD_LINE = re.compile(r"^\s*if\s*\(\((?P<expr>.*)\)\)\s*\{\s*$")

# Two target dialects emit the same statement with different spelling, so the
# body checks key on *families* of instruction names rather than one target's
# exact text. `dav-2201` uses the Ascend C wrappers (DataCopy/Muls/
# SetFlag<HardEvent::..>); `dav-2201-bare` uses the raw intrinsics
# (copy_gm_to_ubuf/vmuls/set_flag(PIPE_..)). Both must be validated, or the
# stricter target is the only one actually guarded.
_FLAG_ASCENDC = re.compile(r"\b(Set|Wait)Flag<HardEvent::(\w+)_(\w+)>\((\d+)\)")
_FLAG_BARE = re.compile(r"\b(set|wait)_flag\(\s*PIPE_(\w+)\s*,\s*PIPE_(\w+)\s*,\s*EVENT_ID(\d+)\s*\)")
# `PipeBarrier<PIPE_V>();` / `pipe_barrier(PIPE_V);` — the intra-pipe ordering
# primitive. A `V->V` SetFlag is not a hard event on AIV (S6 refuses it), so a
# chained vector op is ordered by this instead of by a flag, and the reconciler
# has to know it is an instruction rather than stray code.
_BARRIER = re.compile(r"\b(PipeBarrier|pipe_barrier)\s*<\s*PIPE_(\w+)\s*>?\s*\(")
_COPY_LOAD = re.compile(r"\b(DataCopy|DataCopyPad|copy_gm_to_ubuf)\s*\(")
_COPY_STORE = re.compile(r"\b(DataCopy|DataCopyPad|copy_ubuf_to_gm)\s*\(")
_VEC_OP = {
    op: re.compile(r"\b(" + "|".join(names) + r")\s*\(")
    for op, names in {
        "mul": ("Muls", "Mul", "vmuls", "vmul"),
        "add": ("Adds", "Add", "vadds", "vadd"),
        "sub": ("Subs", "Sub", "vsubs", "vsub"),
        "div": ("Divs", "Div", "vdivs", "vdiv"),
        "max": ("Maxs", "Max", "vmaxs", "vmax"),
        "min": ("Mins", "Min", "vmins", "vmin"),
        "abs": ("Abs", "vabs"), "exp": ("Exp", "vexp"),
        "log": ("Ln", "Log", "vln"), "sqrt": ("Sqrt", "vsqrt"),
        "rsqrt": ("Rsqrt", "vrsqrt"), "neg": ("Muls", "vmuls"),
    }.items()
}
# A line that clearly *does* something to data. Used to prove every such line
# sits inside an anchored statement block, so a stray instruction cannot hide in
# the preamble.
_ANY_ACTION = re.compile(
    r"\b(DataCopy|DataCopyPad|copy_gm_to_ubuf|copy_ubuf_to_gm|Muls|Mul|Adds|Add|Subs|Sub|"
    r"Divs|Div|Maxs|Max|Mins|Min|vmuls|vmul|vadds|vadd|vsubs|vsub|vdivs|vdiv|"
    r"vmaxs|vmax|vmins|vmin|SetFlag|WaitFlag|set_flag|wait_flag)\s*[<(]")


def _parse_flags(line: str) -> list:
    """Every flag statement on one line, as (kind, src, dst, event_id).

    Normalizes the Ascend C and bare dialects to one shape so the reconciler
    compares against the licensed edge list without caring which target ran.
    """
    out = []
    for kind, a, b, ev in _FLAG_ASCENDC.findall(line):
        out.append((kind.lower(), a, b, int(ev)))
    for kind, a, b, ev in _FLAG_BARE.findall(line):
        out.append((kind, a, b, int(ev)))
    return out


_COMMENT_BLOCK = re.compile(r"/\*.*?\*/", re.S)
_COMMENT_LINE = re.compile(r"//[^\n]*")

# C++ Translation Phase 2 removes every backslash-newline *before* comments are
# stripped (phase 3). A line-splicing comment therefore swallows the following
# line: `// disable\nSetFlag<...>(0);` written as `// disable \` + newline +
# `SetFlag<...>(0);` is *one logical comment line*, so the SetFlag is disabled —
# while a naive comment stripper sees an intact instruction (Round-3 P1-2).
# Wave 0's emitter never needs a continuation, so any such splice in the text we
# are asked to reconcile is a mutation by construction and is refused outright.
# Refusing is stronger than modelling phase 2: modelling it would mean deciding
# whether a splice inside a comment is "legitimate formatting", and there is no
# legitimate case here to preserve.
_LINE_SPLICE = re.compile(r"\\[ \t]*\r?\n")


def _reject_line_splicing(text: str, where: str) -> None:
    m = _LINE_SPLICE.search(text)
    if m is None:
        return
    line = text.count("\n", 0, m.start()) + 1
    raise EjectionBlocked("emit_mismatch", [{
        "rule": "reconcile",
        "message": f"{where}: line continuation (backslash-newline) at line {line}; "
                   f"C++ splices this before removing comments, so the following line "
                   f"is not an executable statement even though it looks like one"}],
        )


def _code(text: str) -> str:
    """The text with every comment removed — *the* text that must be reconciled.

    Round-2 P1-2: `// SetFlag<HardEvent::MTE2_V>(0);` kept its anchor comment and
    satisfied a check that searched the raw body, so commenting out a
    synchronization line disabled it while still "matching" the plan. Every
    executable check here runs on comment-stripped text, and the statement
    counters run on it too, so a commented-out instruction counts as deleted.

    Round-3 P1-2: stripping comments is only sound if no line was spliced first.
    Callers that are gates must have already run `_reject_line_splicing`; this
    function asserts it so a new call site cannot silently reintroduce the hole.
    """
    _reject_line_splicing(text, "source")
    # Round-4 P1-2: single-pass left-to-right lexical comment stripper.
    # Regex-stripping /* */ before // let `// /*\nMuls(...);\n// */` swallow an
    # executable statement between two line comments. Scanning left to right
    # honors string/char literals and treats `//` to EOL before any `/*` inside
    # that line comment can open a block comment.
    out = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = text[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(text[i])
                    i += 1
                elif c == quote:
                    break
        elif ch == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            start_line = text.count("\n", 0, i) + 1
            end = text.find("*/", i + 2)
            if end < 0:
                raise EjectionBlocked("emit_mismatch", [{
                    "rule": "reconcile",
                    "message": f"unterminated block comment starting at line {start_line}",
                }])
            # Preserve line breaks so line numbers stay informative if needed.
            out.append("\n" * text.count("\n", i, end + 2))
            i = end + 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _calls(code: str) -> list:
    """`(name, arg_text)` for every call in the code, paren-balanced."""
    out = []
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", code):
        depth, i = 0, m.end() - 1
        while i < len(code):
            if code[i] == "(":
                depth += 1
            elif code[i] == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        out.append((m.group(1), code[m.end():i]))
    return out


def _float_literals(argtext: str) -> list:
    """Every C++ float literal, as (token, value) — *with its sign*.

    Round-3 P0-6: the pattern used to start at the first digit, so `-2.0f`
    yielded the token `2.0f` and value `2.0`. A schedule rebuilt from a module
    with `-2.000000e+00` could therefore be emitted under a multiply-by-+2
    contract and pass reconciliation: the emitted arithmetic was a negation and
    the check saw "2.0". The sign is part of the literal, so it is part of the
    token and of the value.
    """
    pat = r"(?<![\w.])([-+]?)(\d+\.\d*(?:[eE][-+]?\d+)?[fFlL]?)"
    out = []
    for sign, tok in re.findall(pat, argtext):
        body = tok.rstrip("fFlL")
        out.append((sign + tok, float(body) if not sign else float(sign + body)))
    return out


def _ints(argtext: str) -> list:
    return [int(tok) for tok in re.findall(r"(?<![\w.])(\d+)(?![\w.])", argtext)]


def _blocks(text: str) -> tuple:
    """Split the emitted text at its `// AIV:<n>` anchors.

    Returns (preamble_lines, [(anchor_lineno, idx, what, guard, body_lines)]).

    A statement's body is the braced region that immediately follows its anchor
    — not "everything up to the next anchor", which would make the last
    statement swallow the kernel's and launcher's closing braces. Taking the
    balanced region keeps each body self-contained so brace balance and "no
    instruction outside a block" are meaningful.

    `guard` is the `if ((…)) {` condition a masked statement is issued under, or
    `None` for a bare one. It is read off the line that opens the enclosing
    brace, so the reconciler can prove the guard is *present and is the clamp*
    rather than trusting that some `if` happens to sit nearby.
    """
    lines = text.splitlines()
    marks = [(i, int(m.group("idx")), m.group("what"))
             for i, line in enumerate(lines) if (m := _STATEMENT.match(line))]
    preamble = lines[:marks[0][0]] if marks else lines
    blocks = []
    for n, (lineno, _idx, what) in enumerate(marks):
        limit = marks[n + 1][0] if n + 1 < len(marks) else len(lines)
        j, depth = lineno + 1, 0
        # Skip to the block's opening brace (blank/comment lines are not code),
        # then take lines until its depth returns to zero.
        while j < limit and "{" not in lines[j]:
            j += 1
        if j < limit:
            while j < limit:
                depth += lines[j].count("{") - lines[j].count("}")
                j += 1
                if depth <= 0:
                    break
        blocks.append((lineno, _idx, what, _enclosing_guard(lines, lineno), lines[lineno + 1:j]))
    return preamble, blocks


def _enclosing_guard(lines: list, lineno: int):
    """The `if ((…))` condition whose brace the anchor at `lineno` sits inside.

    Walking *backwards* from the anchor and stopping at the first unbalanced `}`
    is what distinguishes "this statement is guarded" from "an earlier, already
    closed `if` appears above it". An anchor nested inside a `for`/`if` the
    emitter did not licence therefore has no guard of its own and is reported as
    bare, which is what the per-tile check needs.
    """
    depth = 0
    for k in range(lineno - 1, -1, -1):
        line = lines[k]
        m = _GUARD_LINE.match(line)
        if m and depth == 0:
            return m.group("expr")
        depth += line.count("}") - line.count("{")
        if depth < 0:
            return None
    return None


def _require(cond, idx, message):
    if not cond:
        raise EjectionBlocked("emit_mismatch", [{
            "rule": "reconcile", "message": f"statement {idx}: {message}"}])


def _check_body(idx: int, item: tuple, body: list, prog, lowered, offsets: dict) -> None:
    """Prove one emitted statement body really implements its Custom IR tile.

    The anchor comments are only as trustworthy as the text under them. A
    tampered body — a deleted DataCopy, a shifted GM row stride, a flipped event
    id, a changed scalar literal — keeps the comment intact while handing
    bisheng a different program. Each field that changes *which memory* or
    *which arithmetic* runs is therefore checked against the IR, not the comment.

    All matching is on comment-stripped code and on *token values*, never on
    substrings: `12.0f` does not contain the token `2.0f` once literals are
    parsed as numbers, and `10240` is not the token `1024`.
    """
    code = _code("\n".join(body))
    if item[0] == "barrier":
        (pipe,) = item[1:]
        found = _BARRIER.findall(code)
        _require(len(found) == 1, idx,
                 f"expected exactly one pipe barrier on {pipe}, found {len(found)}; "
                 f"the ordering between the two vector ops was deleted or duplicated")
        _require(found[0][1] == pipe, idx,
                 f"barrier is on PIPE_{found[0][1]}, licensed barrier is on PIPE_{pipe}")
        _require(code.count("{") == code.count("}"), idx, "unbalanced braces in barrier body")
        return
    if item[0] != "tile":
        if item[0] in ("reduce", "scalar_store"):
            _check_reduce_statement(idx, item, body, prog, lowered)
            return
        kind, a, b, event = item
        want = "set" if kind == "set" else "wait"
        flags = [f for f in _parse_flags(code) if f[0] == want]
        _require(len(flags) == 1, idx,
                 f"expected exactly one {want}_flag instruction implementing "
                 f"{a}->{b}, found {len(flags)} (a commented-out flag is not a flag)")
        _kind, got_a, got_b, got_ev = flags[0]
        _require((got_a, got_b) == (a, b), idx,
                 f"flag pipes read {got_a}->{got_b}, licensed edge is {a}->{b}")
        _require(got_ev == event, idx,
                 f"event id {got_ev} does not match the licensed rule id {event}")
        return

    t = prog.tiles[item[1]]
    calls = _calls(code)
    names = [n for n, _ in calls]
    if t.kind == "load":
        _require(any(n in ("DataCopy", "DataCopyPad", "copy_gm_to_ubuf") for n in names), idx,
                 "load tile has no DataCopy/DataCopyPad/copy_gm_to_ubuf; the body was "
                 "emptied or the copy removed")
        # A masked load is the only form that may move fewer than `extent`
        # elements, and it must be the `pad` recipe: `DataCopy` with a runtime
        # length would be the *unmasked* instruction with a shorter count, which
        # is a different (and unproved) tail treatment.
        if t.masked:
            _require(any(n in ("DataCopyPad", "copy_gm_to_ubuf") for n in names), idx,
                     "masked load was emitted as a plain DataCopy; the tail bound would "
                     "be a length rather than a pad")
        else:
            _require(not any(n == "DataCopyPad" for n in names), idx,
                     "unmasked load was emitted as DataCopyPad; the IR has no bound for it")
    elif t.kind == "store":
        _require(any(n in ("DataCopy", "DataCopyPad", "copy_ubuf_to_gm") for n in names), idx,
                 "store tile has no DataCopy/DataCopyPad/copy_ubuf_to_gm; the body was "
                 "emptied or the copy removed")
        if t.masked:
            _require(any(n in ("DataCopyPad", "copy_ubuf_to_gm") for n in names), idx,
                     "masked store was emitted as a plain DataCopy; the tail bound would "
                     "be a length rather than a pad")
        else:
            _require(not any(n == "DataCopyPad" for n in names), idx,
                     "unmasked store was emitted as DataCopyPad; the IR has no bound for it")
    elif t.kind == "compute":
        fam = _VEC_OP.get(t.op)
        _require(fam is not None and bool(fam.search(code)), idx,
                 f"compute tile op={t.op!r} has no matching vector instruction")
        # Tensor-tensor ops must name *both* operands' UB offsets; a body that
        # reads the same buffer twice would compute `x+x` from a `x+y` tile.
        if len(t.srcs) == 2:
            _require(not any(n in _ELEMWISE_COUNT + _ELEMWISE_REP for n in names), idx,
                     f"two-operand op={t.op!r} was emitted as a scalar form "
                     f"({sorted(set(names) & set(_ELEMWISE_COUNT + _ELEMWISE_REP))}); "
                     f"the second tensor operand was dropped")
    else:
        _require(False, idx, f"unknown tile kind {t.kind!r}")

    # The block's braces must be balanced and it must contain at least one
    # terminated instruction, so `{ }` cannot pass as a body.
    _require(code.count("{") == code.count("}"), idx, "unbalanced braces in statement body")
    _require(";" in code, idx,
             "statement body contains no terminated instruction")

    if t.param is not None:
        _require(re.search(rf"\b{re.escape(t.param)}\b", code), idx,
                 f"body does not reference parameter {t.param!r} (ABI slot shifted?)")
        # The block row is `block * row_stride`; changing the stride silently
        # re-points every core at a different row. Token-exact: `* 10240` is a
        # different stride from `* 1024`, not a substring of it. For a gapped row
        # the stride is the pitch (e.g. 2560), *not* the extent (2048) — the
        # whole point of `strided2d` is that the gap is skipped.
        strides = re.findall(r"block\)\s*\*\s*(\d+)", code)
        _require(strides and all(int(n) == t.row_stride for n in strides), idx,
                 f"row stride(s) {strides} are not `block * {t.row_stride}`; the GM offset "
                 f"was altered")

    # How much data this block moves or computes must equal the tile extent.
    # Shrinking `DataCopy(..., 1024)` to 1 compiles (and silently copies one
    # element), so the length is derived from the calls themselves rather than
    # searched for as a number that "appears somewhere".
    moved = _elements_moved(calls, t.dtype, masked=t.masked)
    if not t.masked:
        _require(moved == t.extent, idx,
                 f"statements move/compute {moved} elements, tile extent is {t.extent}; "
                 f"the movement length was altered")

    if t.masked:
        _check_bound(idx, t, code, calls)

    if t.scalar is not None:
        # Compare *values*, not spellings: the old check looked for the text
        # "2.0f", which `12.0f` does not contain but `12.0f` obviously replaces.
        lits = {v for _, v in _float_literals(code)}
        _require(lits == {float(t.scalar)}, idx,
                 f"scalar literal(s) {sorted(lits)} != {float(t.scalar)}; the constant "
                 f"was altered")

    for bid in (t.buf, *t.srcs):
        off = offsets.get(bid, 0)
        if bid and off:
            _require(re.search(rf"(?<![\w.]){off}(?![\w.])", code), idx,
                     f"buffer {bid} offset {off} missing; on-chip placement was altered")


_REDUCE_OP = {"sum": ("ReduceSum", "WholeReduceSum", "BlockReduceSum",
                      "reduce_sum", "whole_reduce_sum", "block_reduce_sum")}


def _check_reduce_statement(idx: int, item: tuple, body: list, prog, lowered) -> None:
    """Prove one of the two Wave 2 reduction statements implements its tile.

    `reduce`         — the fold: `ReduceSum(dst, src, scratch, extent)` with the
                       exact three UB slots and the exact element count.
    `scalar_store`   — the byte-exact 4-byte publish: a `DataCopyPad` whose
                       `blockLen` is 4 (one element), *never* a full-block
                       `DataCopy` (which would move 32 B and clobber
                       `out[block+1..+7]`) and never an S-unit `SetValue` (a
                       non-coherent read-modify-write of the surrounding line
                       that loses concurrent neighbouring writes).

    Each is checked on comment-stripped code and on token values, so an altered
    op name, a swapped source buffer, a changed fold length, a 32 B store
    substituted for the scalar one, or a widened pad length is refused rather
    than reconciled by a comment that happens to say the right thing.
    """
    code = _code("\n".join(body))
    t = prog.tiles[item[1]]
    offsets = {pl.bid: pl.offset for pl in lowered.placements}
    calls = _calls(code)
    names = [n for n, _ in calls]

    if item[0] == "reduce":
        fam = _REDUCE_OP.get(t.op)
        _require(fam is not None, idx,
                 f"reduce tile op={t.op!r} is not a named fold")
        hit = [n for n in names if n in fam]
        _require(bool(hit), idx,
                 f"reduce tile (op={t.op!r}) has no matching fold instruction; the body "
                 f"was emptied or the fold removed")
        # The source, dst and scratch UB offsets must all be named — otherwise the
        # emitted fold reads the wrong tile or folds through the wrong scratch.
        for bid in (t.srcs[0], t.buf, t.scratch):
            off = offsets.get(bid, 0)
            if off:
                _require(re.search(rf"(?<![\w.]){off}(?![\w.])", code), idx,
                         f"reduce buffer {bid} offset {off} missing; the fold's "
                         f"operand placement was altered")
        # The fold length is the *last argument of the fold call*, not a number
        # that appears somewhere in the body: `ReduceSum(..., 1024)` also declares
        # its source tensor with a `1024` element count, so a body shortened to
        # `ReduceSum(..., 512)` still contains 1024 and a "find the number" check
        # passes on it. The call's own argument is what the fold actually sums.
        fold_calls = [(n, a) for n, a in calls if n in fam]
        _require(bool(fold_calls), idx,
                 f"reduce tile (op={t.op!r}) has no parsable fold call")
        lengths = []
        for _n, argtext in fold_calls:
            args = _split_call_args(argtext)
            tail = _arg_ints(args[-1]) if args else [None]
            lengths.append(tail[0])
        _require(lengths == [t.extent], idx,
                 f"reduce fold length(s) {lengths} are not the tile extent {t.extent}; "
                 f"the fold was shortened or widened")
        return

    # scalar_store: the byte-exact 4-byte DMA publish.
    _require(any(n in ("DataCopyPad", "copy_ubuf_to_gm_align_b32",
                       "copy_ubuf_to_gm_align_b16", "copy_ubuf_to_gm_align_b8")
                 for n in names), idx,
             "scalar_store statement is not a DataCopyPad; the reduced value was not "
             "published by a byte-exact DMA")
    # A full-block `DataCopy` (or the bare 32 B ubuf->gm form) would clobber
    # out[block+1..block+7]; only the pad form carries an element-granular length.
    _require(not any(n in ("SetValue", "set_value") for n in names), idx,
             "scalar_store was emitted as an S-unit SetValue; that is a non-coherent "
             "read-modify-write of the surrounding cache line and loses concurrent "
             "neighbouring writes (the race the DMA form exists to avoid)")
    _require(any(n in ("SetGlobalBuffer", "set_global_buffer") for n in names), idx,
             "scalar_store statement does not bind a GlobalTensor; the GM address was "
             "not set")
    # The DMA must move exactly one element. `DataCopyExtParams{blockCount,
    # blockLen, …}` states it structurally: blockCount is the leading field, and
    # blockLen is `_blk_len = (1 * <elem_bytes>)`, so the copy is one burst of
    # 4 bytes onto `out[block]`. Anything else moves more than the one element.
    elem_bytes = _BITS[t.dtype] // 8
    ext = re.search(r"DataCopyExtParams\s+\w+\s*\{([^}]*)\}", code)
    _require(ext is not None, idx,
             "scalar_store has no DataCopyExtParams; the pad geometry is unstated")
    block_count = re.sub(r"\s+", "", ext.group(1).split(",")[0])
    _require(re.fullmatch(r"static_cast<uint16_t>\(static_cast<int64_t>\(static_cast<int32_t>\(1\)\)\)",
                          block_count) is not None, idx,
             f"scalar_store pad blockCount is {block_count!r}, not a single burst; it "
             f"would write more than out[block]")
    _require(re.search(rf"_blk_len\s*=\s*static_cast<uint32_t>\(\(static_cast<int64_t>"
                       rf"\(static_cast<int32_t>\(1\)\)\)\s*\*\s*{elem_bytes}\)", code) is not None, idx,
             f"scalar_store pad blockLen is not {elem_bytes} bytes ({t.dtype}); the "
             f"copy would move a whole 32 B block past out[block]")
    # The store row must be `block * 1`, i.e. out[block], not a shifted slot.
    strides = re.findall(r"block\)\s*\*\s*(\d+)", code)
    _require(strides and all(int(n) == t.row_stride for n in strides), idx,
             f"scalar-store stride(s) {strides} are not `block * {t.row_stride}`; the "
             f"output slot was altered")
    # The parameter must be named.
    _require(t.param is not None and re.search(rf"\b{re.escape(t.param)}\b", code), idx,
             f"scalar_store body does not reference parameter {t.param!r} (ABI slot shifted?)")
    return


_BITS = {"f32": 32, "f16": 16, "bf16": 16, "i8": 8, "u8": 8, "i16": 16,
         "u16": 16, "i32": 32, "u32": 32, "i64": 64, "u64": 64}

# One hardware repeat covers 256 B, so a bare-dialect `v*` call of `rep`
# repeats touches `rep * 256 / sizeof(dtype)` elements. cake_ir splits a long
# tile into several such calls (255 + 129 for 24576 f32), so the *sum* is what
# must equal the extent.
REPEAT_BYTES = 256
# The DMA's burst length unit — a *different* 32 B from the vector repeat's
# 256 B, and confusing the two is numerically invisible for f32 and a 2048-element
# row (2048*4/32 == 2048*4/256 * 8), but not in general.
BLOCK_BYTES = 32

_ELEMWISE_COUNT = ("Muls", "Adds", "Subs", "Divs", "Maxs", "Mins")
_ELEMWISE_REP = ("vmuls", "vadds", "vsubs", "vdivs", "vmaxs", "vmins")


def _arg_ints(argtext: str) -> list:
    """Integer-valued arguments, each required to be a bare integer literal.

    A 2-D copy states its element count as a product of two casts —
    `static_cast<int32_t>(1) * static_cast<int32_t>(2048)` — because it is
    `shape[0] * shape[1]`. That product is evaluated exactly here (integer
    arithmetic on literal factors, no float) rather than skipped, so a 2-D tile's
    count is *checked* like a 1-D one instead of falling out of the sum.
    """
    out = []
    for arg in _split_call_args(argtext):
        m = re.fullmatch(r"static_cast<int32_t>\(\s*(\d+)\s*\)", arg) or \
            re.fullmatch(r"(\d+)", arg)
        if m:
            out.append(int(m.group(1)))
            continue
        factors = re.fullmatch(
            r"static_cast<int32_t>\(\s*(\d+)\s*\)\s*"
            r"\*\s*static_cast<int32_t>\(\s*(\d+)\s*\)", arg)
        if factors:
            out.append(int(factors.group(1)) * int(factors.group(2)))
            continue
        out.append(None)
    return out


def _elements_moved(calls: list, dtype: str, masked: bool = False) -> int:
    """Elements this block moves or computes, summed over its instructions.

    A *masked* tile moves only `active` elements, which is a runtime value, so the
    static accounting would read 0 (or, worse, the constant it happened to find).
    Those tiles are checked separately by `_check_bound`, which compares the whole
    clamp expression; here they contribute nothing and `_check_body` runs the
    equality only for unmasked tiles.

    Two descriptor forms exist and both are counted:
      * `DataCopy(dst, src, <count>)`            — 1-D, count is elements;
      * `DataCopy(dst, src, DataCopyParams{nBurst, lenBurst, srcGap, dstGap})` —
        2-D, `lenBurst` is in 32 B blocks and `nBurst` rows are copied, so
        `nBurst * lenBurst * 32 B / sizeof(dtype)` elements.
    Only `lenBurst` counts: the gaps are *skipped* memory, which is exactly the
    property `strided2d` is proving.
    """
    bits = _BITS[dtype]
    per_rep = REPEAT_BYTES * 8 // bits
    total = 0
    for name, argtext in calls:
        args = _split_call_args(argtext)
        ints = _arg_ints(argtext)
        if name in ("DataCopy", "copy_gm_to_ubuf", "copy_ubuf_to_gm"):
            if name == "DataCopy":
                params = [a for a in args if a.startswith("DataCopyParams")]
                if params:
                    total += _burst_elements(params[0], bits)
                elif len(ints) >= 3 and ints[2] is not None:
                    total += ints[2]                 # (dst, src, count)
            elif len(ints) >= 5:
                burst = [ints[3], ints[4]]           # (sid, nBurst, lenBurst, ...)
                if None not in burst:
                    # lenBurst counts 32 B blocks, unlike a vector repeat.
                    total += burst[0] * burst[1] * 32 * 8 // bits
        elif name in _ELEMWISE_COUNT and len(ints) >= 4 and ints[3] is not None:
            total += ints[3]                     # (dst, src, scalar, count)
        elif name in _ELEMWISE_REP and len(ints) >= 4 and ints[3] is not None:
            total += ints[3] * per_rep          # (dst, src, scalar, rep, ...)
        elif name in _BINARY_COUNT and len(ints) >= 4 and ints[3] is not None:
            total += ints[3]                     # (dst, lhs, rhs, count)
        elif name in _BINARY_REP and len(ints) >= 5 and ints[4] is not None:
            total += ints[4] * per_rep          # (dst, lhs, rhs, rep, ...)
    return total


_BINARY_COUNT = ("Add", "Sub", "Mul", "Div", "Max", "Min")
_BINARY_REP = ("vadd", "vsub", "vmul", "vdiv")


def _burst_elements(params_text: str, bits: int) -> int:
    """Elements in a `DataCopyParams{nBurst, lenBurst, srcGap, dstGap}` literal.

    `lenBurst` is stated in 32 B blocks (the DMA's addressing unit), not in
    elements and not in 256 B vector repeats — the two are numerically equal for a
    few shapes, which is exactly how a *repeat*-based formula would pass by luck.
    """
    m = re.search(r"\{([^{}]*)\}", params_text)
    if not m:
        return 0
    vals = [v.strip() for v in m.group(1).split(",")]
    if len(vals) < 2 or not all(v.isdigit() for v in vals[:2]):
        return 0
    return int(vals[0]) * int(vals[1]) * BLOCK_BYTES * 8 // bits


def _split_call_args(argtext: str) -> list:
    out, depth, cur = [], 0, []
    for ch in argtext:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def _norm_expr(text: str) -> str:
    """Whitespace-free form of one C++ expression, for comparing emitted text."""
    return re.sub(r"\s+", "", text)


def _cast_groups(flat: str, cast: str = "static_cast<int64_t>(") -> list:
    """Every balanced parenthesised group following `cast`, in order.

    The emitted clamp is wrapped exactly like this by cake_ir
    (`static_cast<int64_t>((…)) * elem_bytes`), so walking the casts is how the
    reconciler finds the expression that became the byte count without depending
    on the statement's overall spelling (which differs between pad and vector forms).
    """
    out, i = [], 0
    while True:
        j = flat.find(cast, i)
        if j < 0:
            return out
        k, depth = j + len(cast), 1
        while k < len(flat) and depth:
            depth += {"(": 1, ")": -1}.get(flat[k], 0)
            k += 1
        out.append(flat[j + len(cast):k - 1])
        i = k


def _check_tail_guard(idx: int, t, guard) -> None:
    """A masked tile must be issued under `active > 0`; an unmasked one under nothing.

    Two directions, because each one alone is a hole:

      * a masked tile whose guard disappeared would issue a copy of *zero* length
        on the blocks past the tail. cake_ir refuses that schedule (S4), so the
        text reaching bisheng would contradict the text the proof was about;
      * an unmasked tile that acquired a guard would simply not run on the
        blocks the condition excludes — a silently missing row, which no
        arithmetic check downstream would attribute to the branch.

    The condition is compared as an expression rebuilt from the IR, not searched
    for: `active > 1`, `>= 0`, or a clamp with a shifted bound all keep a
    plausible-looking `if` in place.
    """
    from .ir import mask_extent_expr
    if not t.masked:
        _require(guard is None, idx,
                 f"unmasked tile is issued under a guard {(guard or '')[:80]!r}; the schedule "
                 f"has no branch here, so those blocks would silently do nothing")
        return
    _require(guard is not None, idx,
             "masked tile carries no `active > 0` guard; a block whose active length is "
             "0 would issue a zero-length copy, which is not what was proved")
    # `_GUARD_LINE` captures what is between the printer's `((` and `))`, i.e. the
    # condition itself, so the comparison is against the bare `active > 0`.
    want = _norm_expr(f"{mask_extent_expr(t.extent, t.bound)} > static_cast<int32_t>(0)")
    _require(_norm_expr(guard) == want, idx,
             f"tail guard {_norm_expr(guard)[:140]!r} is not the proved "
             f"`active > 0` ({want[:140]!r}); the condition the statement runs under "
             f"was altered")


def _check_bound(idx: int, t, code: str, calls: list) -> None:
    """The emitted active length must be `clamp(bound - block*extent, 0, extent)`.

    This is the Wave 1 tail proof at the *text* level. The IR has already proved
    `active = clamp(K - pid*N, 0, N)` against the mask predicate; what can still
    go wrong between the proof and bisheng is the emitted byte count. A widened
    clamp, a swapped operand order, a bound edited to `K+1`, or a `* 4` changed to
    `* 8` all compile and all reach outside the tail — so the length is matched
    against the expression rebuilt from the IR's own two integers, not against
    "some number near K".

    A copy states the length as `_blk_len = (int64_t)(clamp) * elem_bytes`; a
    vector op states it as its last argument. The copy form is required to exist
    (a constant there is the failure this check is for); the vector form is only
    compared for the ops that carry a count.
    """
    from .ir import mask_extent_expr
    flat = _norm_expr(code)
    want = _norm_expr(mask_extent_expr(t.extent, t.bound))
    if t.kind in ("load", "store"):
        found = 0
        for expr in _cast_groups(flat):
            if "scalar_min(" not in expr:
                continue
            found += 1
            _require(expr.strip("()") == want.strip("()"), idx,
                     f"active-length expression {expr[:160]!r} is not the clamp the mask "
                     f"proved ({want[:160]!r}); the tail bound or its operand order was "
                     f"altered")
        _require(found > 0, idx,
                 "masked statement carries no clamp-shaped active length; the tail bound "
                 "was replaced by a constant")

    for name, argtext in calls:
        if name not in (_ELEMWISE_COUNT + _ELEMWISE_REP
                        + ("Add", "Sub", "Mul", "Div", "Max", "Min",
                           "vadd", "vsub", "vmul", "vdiv")):
            continue
        # The last argument is the element count. It must be the clamp, never a
        # bare constant — a masked compute over the full tile would consume the
        # padded lanes the masked load only *nearly* filled.
        args = _split_call_args(argtext)
        _require(args, idx, f"{name} has no arguments")
        last = _norm_expr(args[-1])
        _require(last == want, idx,
                 f"masked {name} count {last[:120]!r} is not the proven clamp "
                 f"{want[:120]!r}; the active length was altered")


def _norm(text: str) -> str:
    """Comment-free, whitespace-normalized code — the part that is *executable*.

    Two texts with the same `_norm` differ only in comments and layout, which
    is exactly the freedom the annotation pass is allowed to use. Everything
    else — an added instruction, a removed flag, a changed operand — is a
    different program and shows up here.
    """
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in _code(text).splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _first_difference(have: str, want: str) -> str:
    a, b = _norm(have).splitlines(), _norm(want).splitlines()
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return f"line {i + 1} of executable code: emitted {x[:100]!r}, expected {y[:100]!r}"
    if len(a) != len(b):
        extra = a[len(b):] or b[len(a):]
        return (f"executable line count {len(a)} != {len(b)}; difference starts at "
                f"{extra[0][:100]!r}")
    return "texts differ only in whitespace that normalization removed"


def _reference(lowered: Lowered, cake=None) -> str:
    """The emitter's own output for this schedule, produced independently here.

    `_annotate` is the last gate before bisheng, so it does not trust that the
    text it was handed came from this schedule: it asks cake_ir to emit the
    schedule again and requires the two to agree line for line once comments
    are removed. That single comparison is what makes "insert an instruction
    between two anchored blocks", "comment out a SetFlag" and every operand
    edit a rejection rather than a heuristic to be defeated one field at a time.
    """
    cake = cake or contract.import_cake()
    from cake_ir.eject import eject as cake_eject
    return cake_eject(lowered.schedule, allow_partial=False)


def _annotate(text: str, lowered: Lowered, receipt, cake=None) -> tuple:
    """Insert CommonIR provenance above every device statement, then reconcile.

    Reconciliation is positional, structural *and* textual. Positional: the
    emitted statement list must equal `statement_plan()`, entry for entry.
    Structural: each anchored block's body is checked against the Custom IR
    (`_check_body`). Textual: with comments removed, the whole text must be
    byte-for-byte the program cake_ir emits for *this* schedule — the check
    that cannot be walked past one operand at a time because it compares
    everything that is not a comment.

    `receipt` is mandatory: provenance comments are only meaningful under a
    verified receipt, and an annotation pass that can be run without one is a
    way to launder unverified text into a stamped file.
    """
    from .lower import GateReceipt, seal_is_valid
    if not isinstance(receipt, GateReceipt):
        raise EjectionBlocked("evidence_mismatch", [{
            "rule": "stamp",
            "message": f"_annotate() requires the verified GateReceipt, got "
                       f"{type(receipt).__name__}; reconciliation without a receipt "
                       f"cannot be trusted"}])
    if not seal_is_valid(receipt):
        raise EjectionBlocked("evidence_mismatch", [{
            "rule": "stamp",
            "message": "_annotate() receipt was not issued by lower.gate() for these "
                       "fields (seal mismatch)"}])

    prog = lowered.program
    plan = statement_plan(lowered)
    offsets = {pl.bid: pl.offset for pl in lowered.placements}

    # Before anything else: no line may hide the next one behind a splice. This
    # is the gate that has to catch it, because `_norm()` (which compares this
    # text against a fresh cake_ir ejection) is only sound once the text is known
    # to contain no preprocessor continuations (Round-3 P1-2).
    _reject_line_splicing(text, "annotated text")

    preamble, blocks = _blocks(text)
    if not blocks:
        raise EjectionBlocked("emit_mismatch", [{
            "rule": "reconcile",
            "message": "emitted 0 statements, verified plan has "
                       f"{len(plan)} (the emitter stopped numbering statements)"}])
    if len(blocks) != len(plan):
        raise EjectionBlocked("emit_mismatch", [{
            "rule": "reconcile",
            "message": f"emitted {len(blocks)} statements, verified plan has {len(plan)}"}])

    # The text must be this schedule's emission, comments aside.
    reference = _reference(lowered, cake)
    if _norm(text) != _norm(reference):
        raise EjectionBlocked("emit_mismatch", [{
            "rule": "reconcile",
            "message": "annotated text is not this schedule's emission: "
                       + _first_difference(text, reference)}])

    # No instruction may exist outside an anchored statement. A stray DataCopy
    # or vector op in the preamble would otherwise run with no provenance line.
    for lineno, line in enumerate(preamble):
        if _ANY_ACTION.search(_code(line)):
            raise EjectionBlocked("emit_mismatch", [{
                "rule": "reconcile",
                "message": f"instruction outside any statement block at line "
                           f"{lineno + 1}: {line.strip()[:80]!r}"}])

    out = []
    seen = []
    n_set = n_wait = 0
    lines = text.splitlines()
    by_lineno = {lineno: (i, what, guard, body)
                 for i, (lineno, _idx, what, guard, body) in enumerate(blocks)}
    for lineno, line in enumerate(lines):
        if lineno in by_lineno:
            idx, what, guard, body = by_lineno[lineno]
            m = _STATEMENT.match(line)
            _require(idx == int(m.group("idx")), idx,
                     f"statement numbering gap at {idx}: emitter said AIV:{m.group('idx')}")
            item = plan[idx]
            _check_body(idx, item, body, prog, lowered, offsets)
            if item[0] == "set":
                n_set += 1
            elif item[0] == "wait":
                n_wait += 1
            if item[0] == "tile":
                t = prog.tiles[item[1]]
                _require(t.pipe in what, idx,
                         f"should be tile {item[1]} on {t.pipe} but reads {what!r}")
                _check_tail_guard(idx, t, guard)
                src = f"// src: commonir L{t.site} (tile {item[1]}, {t.kind}/{t.pipe})"
            elif item[0] == "barrier":
                # Only a masked tile is issued under a branch. A barrier (or flag)
                # that acquired one would be an ordering statement the schedule
                # does not contain, reached by a condition nobody proved.
                _require(guard is None, idx,
                         f"barrier is issued under a guard {(guard or '')[:80]!r}; the schedule "
                         f"has no branch around its ordering")
                pipe = item[1]
                _require("Barrier" in what and pipe in what, idx,
                         f"should be a Barrier on {pipe} but reads {what!r}")
                src = (f"// src: synthesized PipeBarrier<PIPE_{pipe}> "
                       f"(chained vector op, no hard V->V event on AIV)")
            elif item[0] in ("reduce", "scalar_store"):
                # Wave 2 reduction statements: one tile expands into several
                # numbered statements, so each is anchored to the same MLIR site
                # and labelled with the part of the tile it implements.
                _require(guard is None, idx,
                         f"{item[0]} is issued under a guard {(guard or '')[:80]!r}; a "
                         f"reduction is not a masked tile and has no branch around it")
                t = prog.tiles[item[1]]
                want_kw = {"reduce": ("Reduce", "fold"),
                           "scalar_store": ("pad", "Copy")}[item[0]]
                _require(any(k in what for k in want_kw), idx,
                         f"should be a {item[0]} statement ({want_kw[0]}) but reads {what!r}")
                src = (f"// src: commonir L{t.site} (tile {item[1]}, {t.kind}/{t.pipe} "
                       f"— {item[0]} statement)")
            else:
                _require(guard is None, idx,
                         f"{item[0]} flag is issued under a guard {(guard or '')[:80]!r}; the "
                         f"schedule has no branch around its synchronization")
                kind, a, b, _ev = item
                want_kw = "SetFlag" if kind == "set" else "WaitFlag"
                pipe = a if kind == "set" else b
                _require(what.startswith(want_kw) and pipe in what, idx,
                         f"should be {want_kw} on {pipe} but reads {what!r}")
                site = next((e.site_before if kind == "wait" else e.site_after
                             for e in lowered.edges
                             if e.src_pipe == a and e.dst_pipe == b), 0)
                src = (f"// src: synthesized {kind.upper()} {a}->{b} "
                       f"(rule SYNC_RULES[{a!r}, {b!r}], commonir L{site})")
            out.append(f"{m.group('indent')}{src}")
            seen.append((idx, item, what))
        out.append(line)
    body = "\n".join(out) + "\n"

    want_set = sum(1 for e in plan if e[0] == "set")
    want_wait = sum(1 for e in plan if e[0] == "wait")
    if (n_set, n_wait) != (want_set, want_wait):
        raise EjectionBlocked("emit_mismatch", [{
            "rule": "reconcile",
            "message": f"emitted {n_set} SetFlag/{n_wait} WaitFlag but the verified plan "
                       f"licenses {want_set}/{want_wait}"}])
    return body, tuple(seen), n_set, n_wait


@dataclasses.dataclass(frozen=True)
class Emission:
    source: str
    path: Path | None
    stamp: str
    sites: tuple            # (statement comment, mlir line, tile index)
    edge_count: int
    set_count: int
    wait_count: int
    contract_digest: str
    pins: str


def _target_pins(lowered: Lowered, cake) -> dict:
    """The pins cake_ir itself holds for this target, read from cake_ir.

    Round-2 P1-1: the receipt's pins were only ever compared against the text as
    a *substring*, so `pins_descriptor=""` passed (every string contains the
    empty string) and `pins_recipes` was never compared at all. Re-deriving the
    pins from cake_ir's target object and requiring exact equality closes both.
    """
    from cake_ir.builder import _load_target
    return _load_target(lowered.target_name).pins


def _verify_receipt(lowered: Lowered, receipt, cake) -> None:
    """Re-run the gate and require the receipt to say exactly what it says.

    Three layers, strongest last:

      1. the receipt must be a `GateReceipt` sealed with this module's private
         key, so a caller cannot construct or edit one (P1-1);
      2. every field must equal what re-running `lower.gate()` on *this*
         program produces right now — verdict, identity (which covers the
         serialized schedule), contract digest, target, arch, and both pins;
      3. the pins must equal cake_ir's own pins for the target, and neither may
         be empty, so a receipt cannot cite a descriptor nothing verified.

    Re-running the gate is deliberate: it re-executes L1+L2 rather than trusting
    a hash the caller can read.
    """
    from .lower import GateReceipt, expected_receipt, seal_is_valid

    if not isinstance(receipt, GateReceipt):
        raise EjectionBlocked("evidence_mismatch", [{
            "rule": "stamp",
            "message": f"emit() requires a GateReceipt from lower.gate(), got "
                       f"{type(receipt).__name__}; a caller-supplied mapping cannot "
                       f"be stamped"}])
    if not seal_is_valid(receipt):
        raise EjectionBlocked("evidence_mismatch", [{
            "rule": "stamp", "message": "receipt seal does not match its own fields"}])

    # Cheap, precise checks first: these re-derive from this program and say
    # exactly which claim is wrong ("another program's receipt" reports
    # `identity`, not a downstream counterexample).
    pins = _target_pins(lowered, cake)
    checks = {
        "identity": (_identity(lowered), receipt.identity),
        "contract digest": (contract.digest(), receipt.contract_digest),
        "target": (lowered.target_name, receipt.target_name),
        "arch": (TARGETS[lowered.target_name][0], receipt.arch),
        "descriptor pin": (str(pins.get("descriptor", "")), receipt.pins_descriptor),
        "recipe pin": (str(pins.get("recipes", "")), receipt.pins_recipes),
    }
    for what, (expect, got) in checks.items():
        if expect != got:
            raise EjectionBlocked("evidence_mismatch", [{
                "rule": "stamp",
                "message": f"receipt {what} does not describe this emission: "
                           f"have {got!r}, expected {expect!r}"}])
    # No empty pin may be cited, even if both sides are empty: an empty pin
    # would stamp `// custom-ir: pin=` with nothing behind it.
    if not receipt.pins_descriptor or not receipt.pins_recipes:
        raise EjectionBlocked("pin_mismatch", [{
            "rule": "stamp",
            "message": "receipt carries an empty target pin; nothing was verified"}])

    # Then re-run the gate itself, so the verdict fields are compared against a
    # freshly executed L1+L2 rather than against a hash the caller can read.
    want = expected_receipt(lowered, cake=cake)
    for what, (expect, got) in {
            "l1": (want.l1, receipt.l1), "l2": (want.l2, receipt.l2),
            "l1_static": (want.l1_static, receipt.l1_static),
            "l2_sim": (want.l2_sim, receipt.l2_sim),
            "status": (want.status, receipt.status),
            "rules": (want.rules, receipt.rules),
            # Round-3 P2-2: cost is evidence too. It is now inside the seal, and
            # it is also compared against the fresh run so a receipt cannot cite
            # cost numbers no verifier produced.
            "cost": (want.cost, receipt.cost)}.items():
        if expect != got:
            raise EjectionBlocked("evidence_mismatch", [{
                "rule": "stamp",
                "message": f"receipt {what} does not describe this emission: "
                           f"have {got!r}, expected {expect!r}"}])


def emit(lowered: Lowered, receipt, *, out_dir: Path | None = None,
         cake=None) -> Emission:
    """Gate, eject, annotate, reconcile. Raises rather than emitting on doubt.

    The stamp is only as good as the binding between the receipt and *this*
    program, so that binding is checked first (`_verify_receipt`). cake_ir's own
    gate runs after (defence in depth) but it cannot know which receipt we
    intend to cite.

    There is deliberately no `allow_partial` knob. cake_ir's partial mode emits
    `// CAKE-Verify: L1=PASS, L2=PARTIAL` and would sit underneath this header's
    `L2=FULL`, i.e. two stamps contradicting each other. Wave 0 requires full
    L2, so the knob is refused rather than forwarded.
    """
    cake = cake or contract.import_cake()
    from cake_ir.eject import EjectionError, eject as cake_eject

    _verify_receipt(lowered, receipt, cake)

    # cake_ir re-verifies independently; its pins must equal the receipt's, so a
    # descriptor that verified under a different target cannot be cited here.
    try:
        src = cake_eject(lowered.schedule, allow_partial=False)
    except EjectionError as err:
        raise EjectionBlocked("eject", [{"rule": "cake_ir", "message": str(err)}]) from err
    if "L2=PARTIAL" in src:                 # belt and braces against a changed default
        raise EjectionBlocked("partial_verification", [{
            "rule": "stamp",
            "message": "cake_ir reported a partial L2; this path only stamps full L2"}])
    # Exact equality against a non-empty pin, never a substring: `"" in src` is
    # always true, which is how an empty pin used to reach the stamp.
    pins = _target_pins(lowered, cake)
    for what, value in (("descriptor", pins.get("descriptor")),
                        ("recipes", pins.get("recipes")),
                        ("receipt descriptor", receipt.pins_descriptor),
                        ("receipt recipes", receipt.pins_recipes)):
        if not value or str(value) not in src:
            raise EjectionBlocked("pin_mismatch", [{
                "rule": "stamp",
                "message": f"the {what} pin this receipt verified is empty or is not "
                           f"the one cake_ir emitted for this schedule"}])

    digest = contract.digest()
    stamp = _stamp(lowered, receipt, digest)
    body, sites, n_set, n_wait = _annotate(src, lowered, receipt, cake)
    final = stamp + "\n" + body

    path = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{lowered.program.name}.cce"
        path.write_text(final)
    return Emission(final, path, stamp, sites, len(lowered.edges), n_set, n_wait,
                    digest, receipt.pins_descriptor)


# ---------------------------------------------------------------------------
# bisheng
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Build:
    """Both halves of one bisheng run.

    `so` is the host shared object (DYN, AArch64): it carries `launch_<name>` and
    the aicore blob, and has **no** `__CCE_KernelArgSize` section.
    `object` is the relocatable device object built from the same source with
    `--cce-aicore-only -c`; that is where bisheng records the launch ABI, so it
    is the artifact the ABI check has to read (Round-2 P1-4).
    """
    so: Path
    cce: Path
    command: list
    stdout: str
    sha256: str
    object: Path | None = None
    object_sha256: str = ""
    # The flagtree64 device object: the native-flat object re-signed to the launch
    # ABI FlagTree's `NPUDriver` packs, plus the `__FlagTree_ArgLayout` proof
    # section. This is the artifact a native `@triton.jit` launch returns (Goal A).
    flagtree_object: Path | None = None
    flagtree_sha256: str = ""


def _run_bisheng(cmd: list, timeout: int, tmpdir=None) -> str:
    # bisheng's LLVM driver creates empty `/tmp/<kernel>-<6hex>` scratch dirs via
    # `llvm::sys::fs::createUniqueDirectory`. They are not ours to enumerate or
    # reap, so point TMPDIR at the per-compile `tmpdir` (a TemporaryDirectory the
    # caller already holds) and they land there and vanish with it.
    env = {**os.environ, "TMPDIR": str(tmpdir)} if tmpdir is not None else None
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    if proc.returncode != 0:
        raise LoweringError(
            "bisheng failed:\n" + proc.stdout[-4000:] + proc.stderr[-4000:])
    return proc.stdout + proc.stderr


def _assert_source_matches_disk(emission: Emission) -> None:
    """bisheng must compile the bytes the gate verified, not whatever is on disk.

    Round-3 P1-6: `emit()` writes `emission.source` to `emission.path`, and both
    compile helpers then handed that *path* to bisheng. Anything that rewrote the
    `.cce` between the two — a stale file, an editor, a race — meant the artifact
    was built from source the verifier never saw, while the stamp claimed
    otherwise. Read it back and refuse on any difference, before bisheng runs.
    """
    if emission.path is None:
        raise LoweringError("emission has no on-disk path; pass out_dir to emit()")
    try:
        disk = Path(emission.path).read_bytes()
    except OSError as err:
        raise EjectionBlocked("evidence_mismatch", [{
            "rule": "stamp",
            "message": f"cannot read back the emitted source {emission.path}: {err}"}]) from err
    want = emission.source.encode("utf-8")
    if disk != want:
        raise EjectionBlocked("evidence_mismatch", [{
            "rule": "stamp",
            "message": f"{emission.path} on disk is not the source that was verified "
                       f"(disk sha256 {hashlib.sha256(disk).hexdigest()[:16]} != "
                       f"emission {hashlib.sha256(want).hexdigest()[:16]}); "
                       f"refusing to compile bytes the gate never saw"}])


def _stage_verified_source(emission: Emission, stem: str, tmpdir: str) -> Path:
    """Materialize the verified in-memory `emission.source` into a private 0o700 dir.

    Round-4 P1-6: eliminates the check-to-use staging window between
    `_assert_source_matches_disk(emission)` and `bisheng` opening the source path.
    External mutation of `emission.path` after the disk check cannot alter the bytes
    passed to `bisheng` because `bisheng` only reads this freshly written private
    read-only copy created directly from `emission.source`.
    """
    os.chmod(tmpdir, 0o700)
    staged = Path(tmpdir) / f"{stem}.cce"
    staged.write_bytes(emission.source.encode("utf-8"))
    os.chmod(staged, 0o400)
    return staged


def compile_cce(emission: Emission, *, out_dir: Path, bisheng: str | None = None,
                extra_flags: tuple = (), timeout: int = 600) -> Build:
    """bisheng -xcce --cce-aicore-arch=dav-c220-vec, with the build manifest."""
    if emission.path is None:
        raise LoweringError("emission has no on-disk path; pass out_dir to emit()")
    _assert_source_matches_disk(emission)
    exe = bisheng or shutil.which("bisheng")
    if not exe:
        raise LoweringError("bisheng not on PATH")
    devkit = find_devkit()
    stem = Path(emission.path).stem
    so = Path(out_dir) / (stem + ".so")
    with tempfile.TemporaryDirectory(prefix="flagevo_cce_") as tmpdir:
        staged = _stage_verified_source(emission, stem, tmpdir)
        cmd = [exe, "-xcce", str(staged), f"--cce-aicore-arch={BISHENG_ARCH}",
               "-O2", "-std=c++17", "-fPIC", "-shared",
               *include_flags(devkit),
               "-L", str(devkit / "lib64"), "-lruntime", "-lascendcl",
               *extra_flags, "-o", str(so)]
        out = _run_bisheng(cmd, timeout, tmpdir)
    blob = so.read_bytes()
    return Build(so, Path(emission.path), cmd, out, hashlib.sha256(blob).hexdigest())


def compile_device_object(emission: Emission, *, out_dir: Path,
                          bisheng: str | None = None, extra_flags: tuple = (),
                          timeout: int = 600) -> Build:
    """The relocatable device object — the artifact that states the launch ABI."""
    if emission.path is None:
        raise LoweringError("emission has no on-disk path; pass out_dir to emit()")
    _assert_source_matches_disk(emission)
    exe = bisheng or shutil.which("bisheng")
    if not exe:
        raise LoweringError("bisheng not on PATH")
    devkit = find_devkit()
    stem = Path(emission.path).stem
    obj = Path(out_dir) / (stem + ".o")
    with tempfile.TemporaryDirectory(prefix="flagevo_obj_") as tmpdir:
        staged = _stage_verified_source(emission, stem, tmpdir)
        cmd = [exe, "-xcce", str(staged), f"--cce-aicore-arch={BISHENG_ARCH}",
               "--cce-aicore-only", "-c",
               "-O2", "-std=c++17",
               *include_flags(devkit), *extra_flags, "-o", str(obj)]
        out = _run_bisheng(cmd, timeout, tmpdir)
    blob = obj.read_bytes()
    return Build(obj, Path(emission.path), cmd, out, hashlib.sha256(blob).hexdigest())


# ---------------------------------------------------------------------------
# flagtree64 launch ABI (Goal A / closes U1)
# ---------------------------------------------------------------------------
#
# Measured on 910C (`waves/wave00/probe/abi/receipt.json`, `waves/wave02/probe/`):
# FlagTree's `make_launcher` packs a `__attribute__((packed))` struct of
# `{void* ffts_addr; void* syncBlockLock; void* workspace_addr; <user args>;
# int32 gridX, gridY, gridZ;}` and passes `&struct, sizeof(struct)` to
# `rtKernelLaunch`. bisheng records that `sizeof` in `__CCE_KernelArgSize`, so
# the note is not a constant — it is `align8(24 + 8*P + 12)` for `P` user
# pointers (the two `aligned(8)` leading pointers make the trailing `int32`
# triad round the block up to a multiple of 8):
#
#     P=2  addk,stride   -> align8(52) = 0x38   (== the installed native addk npubin)
#     P=3  vadd,maskk    -> align8(60) = 0x40   (== the native add_kernel npubin)
#
# The earlier hard-coded 0x40 was right only for 3-pointer kernels. A kernel
# declared `void k(GM_ADDR,GM_ADDR)` under this struct reads its user pointers
# at offset 24/32, so the emitted `(GM_ADDR p0, GM_ADDR p1)` must be rewritten
# to `(ffts, sync, workspace, p0, p1, gridX, gridY, gridZ)` with the SAME body.
#
# The wrapped object is the *ET_REL* device object bisheng emits (`-c`). Linking
# it with ld.lld injects a 32 KiB `.data`/`.bl_uninit` and a non-zero entry and
# faults on-device ("Illegal instruction ... UUB"); the relocatable object is
# the artifact `NPUUtils.load_binary` actually launches (proven: shifted-pointer
# and real-vadd both `bad_elems == 0` on silicon with the driver-packed struct).

FLAGTREE_GRID_TYPES = 3  # gridX, gridY, gridZ — driver.py `grid_info`


def flagtree_note_bytes(num_user_ptrs: int) -> int:
    """`sizeof` driver.py's packed launch struct for a kernel with P user pointers."""
    return _align_note(24 + 8 * num_user_ptrs + 4 * FLAGTREE_GRID_TYPES)


def _align_note(n: int) -> int:
    return (n + 7) // 8 * 8


def _kernel_def_re(name: str) -> "re.Pattern":
    return re.compile(
        r'extern\s+"C"\s+__global__\s+__aicore__\s+void\s+'
        + re.escape(name)
        + r'\s*\(([^)]*)\)\s*\{')


def flagtree_wrap(emission: Emission, num_user_ptrs: int) -> str:
    """Rewrite the verified kernel's signature to the flagtree64 launch ABI.

    Only the parameter list of the FIRST `extern "C" __global__ __aicore__ void
    <name>(...)` is changed; the body bytes (and the host `launch_<name>` shim,
    which is not part of a `--cce-aicore-only` build) are untouched. The exact
    `__FlagTree_ArgLayout` tag section is prepended so `abi.assert_flagtree_npubin`
    can prove the offset, not merely the size.

    Fail-closed: the signature must already be exactly `(GM_ADDR p0, …,
    GM_ADDR p{P-1})` in order — anything else (extra scalars, a different pointer
    count, a renamed parameter) is refused rather than wrapped, because the
    offset proof in `__FlagTree_ArgLayout` only holds for that exact prefix.
    """
    m = _kernel_def_re(emission_name(emission)).search(emission.source)
    if not m:
        raise EjectionBlocked("flagtree64", [{
            "rule": "signature",
            "message": "no `extern \"C\" __global__ __aicore__ void <name>(...)` "
                       "kernel definition found to wrap for the flagtree64 ABI"}])
    params = [p.strip() for p in m.group(1).split(",") if p.strip()]
    want = [f"GM_ADDR p{i}" for i in range(num_user_ptrs)]
    if params != want:
        raise EjectionBlocked("flagtree64", [{
            "rule": "signature",
            "message": f"kernel parameters {params!r} are not the exact prefix "
                       f"{want!r} the flagtree64 offset proof (p0@24) requires"}])
    lead = ["GM_ADDR ffts_addr", "GM_ADDR syncBlockLock", "GM_ADDR workspace_addr"]
    grid = ["int32_t gridX", "int32_t gridY", "int32_t gridZ"]
    new_sig = "extern \"C\" __global__ __aicore__ void " + emission_name(emission) + \
              "(" + ", ".join(lead + params + grid) + ") {"
    # Substitute only the matched definition (the body follows the `{`).
    src = emission.source
    head, body = src[:m.start()], src[m.start():]
    body = _kernel_def_re(emission_name(emission)).sub(
        new_sig + "\n    (void)ffts_addr; (void)syncBlockLock; (void)workspace_addr;"
        " (void)gridX; (void)gridY; (void)gridZ;", body, count=1)
    tag = ("extern \"C\" __attribute__((section(\"__FlagTree_ArgLayout\"), used, "
           "visibility(\"default\")))\n"
           "const char __flagevo_layout[16] = "
           "{'f','l','a','g','t','r','e','e','6','4',':','p','0','@','2','4'};\n")
    src = head + tag + body
    return _rewrap_launcher_shim(src, emission_name(emission), num_user_ptrs)


def _rewrap_launcher_shim(src: str, name: str, num_user_ptrs: int) -> str:
    """Replace the host `launch_<name>` shim with a flagtree64-consistent one.

    The shim is not part of a `--cce-aicore-only` device build, but bisheng still
    parses it in the same translation unit, and the original shim calls the
    now-8-argument kernel with 2 arguments. The replacement forwards the three
    leading `GM_ADDR`s and the grid, matching the wrapped `__global__` exactly,
    so the translation unit compiles and the device object is unchanged by it.
    """
    ptrs = "".join(f", static_cast<uint8_t*>(p{i})" for i in range(num_user_ptrs))
    new_shim = (
        "extern \"C\" void launch_" + name + "(" +
        ", ".join(f"void* p{i}" for i in range(num_user_ptrs)) +
        ", uint32_t block_dim, void* stream) {\n"
        f"    {name}<<<block_dim, nullptr, stream>>>(nullptr, nullptr, nullptr"
        + ptrs + ", static_cast<int32_t>(block_dim), 1, 1);\n}\n")
    pat = re.compile(
        r'extern\s+"C"\s+void\s+launch_' + re.escape(name) + r'\s*\([^)]*\)\s*\{[^}]*\}\s*')
    new_src, n = pat.subn(new_shim, src, count=1)
    if n != 1:
        raise EjectionBlocked("flagtree64", [{
            "rule": "signature",
            "message": f"expected exactly one `launch_{name}` shim to rewrite for the "
                       f"flagtree64 call, found {n}; refusing to emit a translation "
                       f"unit whose host shim calls the kernel with the wrong arity"}])
    return new_src


def emission_name(emission: Emission) -> str:
    """The kernel symbol, recovered from the emitted `launch_<name>` shim."""
    m = re.search(r'extern\s+"C"\s+void\s+launch_(\w+)\s*\(', emission.source)
    if not m:
        raise EjectionBlocked("flagtree64", [{
            "rule": "signature",
            "message": "emitted source has no `launch_<name>` shim; the kernel "
                       "symbol cannot be recovered to wrap it"}])
    return m.group(1)


def compile_flagtree64(emission: Emission, *, out_dir: Path,
                       bisheng: str | None = None, timeout: int = 600) -> Build:
    """Build the flagtree64 device object from a *verified* emission.

    The wrap is applied to `emission.source` (the bytes the gate verified), then
    staged exactly like `compile_device_object` and compiled `--cce-aicore-only
    -c`. No HIVM tool is invoked: this is bisheng on the Ascend C that cake_ir
    emitted. The note is checked against `flagtree_note_bytes(P)` so a wrapper
    that produced the wrong parameter count is refused here, not on the device.
    """
    if emission.path is None:
        raise LoweringError("emission has no on-disk path; pass out_dir to emit()")
    name = emission_name(emission)
    nptr = _user_pointer_count(emission)
    wrapped = flagtree_wrap(emission, nptr)
    _reject_line_splicing(wrapped, "flagtree64 wrapped source")
    exe = bisheng or shutil.which("bisheng")
    if not exe:
        raise LoweringError("bisheng not on PATH")
    devkit = find_devkit()
    stem = Path(emission.path).stem
    obj = Path(out_dir) / (stem + ".flagtree64.o")
    want_note = flagtree_note_bytes(nptr)
    with tempfile.TemporaryDirectory(prefix="flagevo_ft64_") as tmpdir:
        os.chmod(tmpdir, 0o700)
        staged = Path(tmpdir) / f"{stem}.cce"
        staged.write_text(wrapped)
        os.chmod(staged, 0o400)
        cmd = [exe, "-xcce", str(staged), f"--cce-aicore-arch={BISHENG_ARCH}",
               "--cce-aicore-only", "-c", "-O2", "-std=c++17",
               *include_flags(devkit), "-o", str(obj)]
        out = _run_bisheng(cmd, timeout, tmpdir)
    blob = obj.read_bytes()
    from . import abi                       # local import: avoid an import cycle
    try:
        got = abi.kernel_arg_bytes(blob)
    except abi.AbiUnknown as err:
        raise EjectionBlocked("flagtree64", [{
            "rule": "signature",
            "message": f"flagtree64 device object has no readable "
                       f"__CCE_KernelArgSize: {err}"}]) from err
    if got != want_note:
        raise EjectionBlocked("flagtree64", [{
            "rule": "signature",
            "message": f"flagtree64 device object declares a {got:#x}-byte argument "
                       f"block; the {nptr}-pointer wrap must declare {want_note:#x} "
                       f"(= sizeof driver.py's packed struct)"}])
    return Build(obj, Path(emission.path), cmd, out, hashlib.sha256(blob).hexdigest())


def _user_pointer_count(emission: Emission) -> int:
    """Count the kernel's `GM_ADDR pN` parameters, in order, from the definition."""
    m = _kernel_def_re(emission_name(emission)).search(emission.source)
    if not m:
        raise EjectionBlocked("flagtree64", [{
            "rule": "signature",
            "message": "no kernel definition to count user pointers from"}])
    params = [p.strip() for p in m.group(1).split(",") if p.strip()]
    n = 0
    for p in params:
        if p == f"GM_ADDR p{n}":
            n += 1
        else:
            break
    return n
