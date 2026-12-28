"""Strict SSA-text importer for FlagTree CommonIR (`tile.*`) into CAKE Custom IR.

Why a text parser and not the MLIR Python bindings: the in-process bindings in
`triton._C.libtriton` register only `tt`/`arith`/`scf`. `tile` is not
registered, so `parse_mlir_module` rejects every `tile.*` op
("Dialect `tile' not found for custom op 'tile.alloc'"). Rebuilding libtriton
is blocked on this host (no clang), so the importer reads the textual form that
`triton-opt --triton-to-commonir` emits.

The parser is deliberately narrow and Fail-Closed. Anything it cannot prove
becomes an `Inconclusive` value, never a guess:

  * a memory region is admitted only if it is either the Wave 0 contiguous row
    ``block * N + [0, N)`` or the Wave 1 gapped row ``block * S + [0, N)`` with
    ``S >= N`` and a 32 B-aligned gap (``S * elem_bytes % 32 == 0``); a dynamic
    bound, a non-unit lane stride, or an index that is not affine in the block
    id is rejected with `unbounded_scalar` / `non_affine_index`;
  * a masked copy is admitted only when its predicate is exactly
    ``pid * N + lane < K`` for a *static* ``K`` and both the load and the store
    of the same value carry that same predicate. The emitted copy length is then
    ``clamp(K - pid*N, 0, N)``, so no byte at or past element ``K`` is ever
    read or written. A block-dependent (runtime) bound, a different predicate on
    the load and the store, or a non-constant ``other`` is refused;
  * elementwise ops take either one local tensor and one recorded constant, or
    two local tensors of matching dtype/extent (Wave 1 `vadd`/`vsub`/...);
  * every op carries its source line number, which becomes the `site` string
    that L1/L2 diagnostics and the per-statement provenance comments cite.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re

from .errors import (
    Inconclusive,
    LoweringError,
    NON_AFFINE_INDEX,
    UNBOUNDED_SCALAR,
    UNMASKED_SCALAR_STORE,
    UNSUPPORTED_ALIASING,
    UNSUPPORTED_OP,
)

__all__ = ["Param", "Region", "Tile", "Program", "parse", "SPACE_IDS", "SPACE_NAMES"]

# CommonIR MemorySpace enum -> cake_ir space name. The four generic spaces have
# no Ascend storage class; Wave 0 refuses them rather than guessing.
SPACE_IDS = {0: "GM", 1: "L1", 2: "L0A", 3: "L0B", 4: "L0C", 5: "UB"}
SPACE_NAMES = {"gm": "GM", "l1": "L1", "l0a": "L0A", "l0b": "L0B", "l0c": "L0C", "ub": "UB"}

DTYPES = frozenset({"f32", "f16", "bf16", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"})
BITS = {"f32": 32, "f16": 16, "bf16": 16, "i8": 8, "u8": 8, "i16": 16,
        "u16": 16, "i32": 32, "u32": 32, "i64": 64, "u64": 64}

# Integer width of the index algebra we admit, and the range a *fully
# evaluated* expression must stay inside.
I32 = 1 << 31

# Longest vector tile this Wave 0 path has been proved for *on 910C hardware*.
#
# A UB vector op processes 256 B per hardware repeat, so 384 repeats is 98304 B
# for a 32-bit dtype: 2 buffers x 98304 = 196608 B = the whole UB. That is the
# largest tile the two-buffer load/compute/store schedule can express, and it is
# the largest extent measured exact on the device (128/192/384 rep all matched).
# `Muls`/`vmuls` here is the Level-2 `(..., count)` form (mask-count mode, 64-bit
# counter per CANN kernel_utils_base.h), so the uint8 repeat ceiling does NOT
# bind — but the hardware envelope we actually verified does. Extents past this
# are refused rather than assumed, and would in any case overflow UB.
MAX_TILE_REPEATS = 384
MAX_TILE_BYTES = MAX_TILE_REPEATS * 256          # 98304 B per buffer

# The only targets this importer+emitter pair is proved for. `arch` in the
# verification stamp is derived from here, never written as a literal, so a
# cross-generation target cannot be stamped with 910C's name.
TARGETS = {
    # cake_ir target name -> (stamp arch, bisheng --cce-aicore-arch)
    "dav-2201": ("DAV_2201", "dav-c220-vec"),
    "dav-2201-bare": ("DAV_2201", "dav-c220-vec"),
}

# SoC name (the `hacc.target` attribute triton-opt writes into the module, and
# `NPUOptions.arch` downstream) -> the one arch family this path is proved on.
#
# Round-2 P0-7: the importer used to ignore that attribute entirely, so a
# module compiled for Ascend950 descended happily and was stamped `DAV_2201` —
# the capacities, the 48-AIV launch geometry and the 256 B repeat all belong to
# 910C. Only chips actually measured on this bench are listed; anything else is
# refused rather than mapped by name similarity (`Ascend910_9381` is *not*
# `Ascend910_9382`, and neither is `Ascend950`).
SOC_FAMILIES = {
    "Ascend910_9382": "DAV_2201",      # 910C, the silicon every Wave 0 number is from
}


def target_for_soc(soc: str) -> str:
    """`Ascend910_9382` -> `dav-2201`; anything unproven is an Inconclusive.

    The compiler stage calls this with `NPUOptions.arch` so the target handed to
    `descent()` is the target the user actually asked for, and an unset/foreign
    arch is a refusal instead of a silent fall back to the 910C default.
    """
    family = SOC_FAMILIES.get(soc)
    if family is None:
        raise Inconclusive(
            UNSUPPORTED_OP, "target",
            f"arch {soc!r} is not a SoC this path is proved for "
            f"({sorted(SOC_FAMILIES)}); refusing to lower or stamp across generations")
    for name, (arch, _cce) in TARGETS.items():
        if arch == family:
            return name
    raise Inconclusive(UNSUPPORTED_OP, "target",
                       f"no Custom IR target for arch family {family}")

# arith float op -> cake_ir Vector op
ELEMWISE = {"mulf": "mul", "addf": "add", "subf": "sub", "divf": "div",
            "maximumf": "max", "minimumf": "min"}


# ---------------------------------------------------------------------------
# Admitted program model (this is the vocabulary the emitter consumes)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Param:
    name: str           # MLIR arg name, e.g. "arg0"
    py_name: str        # stable identifier, e.g. "p0"
    dtype: str
    shape: tuple        # (rows, cols)
    access: str         # "r" | "w"
    site: int
    width: int | None = None   # per-param row pitch; None -> the program width

    @property
    def pitch(self) -> int:
        return self.shape[1] if self.width is None else self.width


@dataclasses.dataclass(frozen=True)
class Region:
    """`block * cols + [0, cols)` over a (rows, cols) param, unit stride."""
    cols: int

    @property
    def extent(self) -> int:
        return self.cols


@dataclasses.dataclass(frozen=True)
class BufferDecl:
    """An on-chip buffer that survived lowering, with its storage class."""
    bid: str
    space: str              # "UB" | "L1" | "L0A" | "L0B" | "L0C"
    dtype: str
    extent: int             # flat element count (drives size and allocation)
    shape: tuple = ()       # on-chip view shape; (extent,) unless scalar or gapped
    scalar: bool = False    # a rank-0 view: `b.buffer(..., ())`, the reduce slot

    def __post_init__(self) -> None:
        # A rank-0 view (a reduced scalar's UB slot) must stay `()`: cake_ir sizes
        # its `Reduce` destination by the declared shape, and declaring `(1,)`
        # makes the verifier see a one-element *tensor* destination whose live
        # shape then exceeds the view. Every other empty shape is the ordinary
        # flat `(extent,)` case Wave 0/1 used.
        if not self.shape and not self.scalar:
            object.__setattr__(self, "shape", (self.extent,))

    @property
    def nbytes(self) -> int:
        return (self.extent * BITS[self.dtype] + 7) // 8


@dataclasses.dataclass(frozen=True)
class Tile:
    """One admitted tile-level operation, in program order.

    `row_stride` is the element pitch between consecutive block starts in the GM
    parameter. It equals `extent` for a dense row (Wave 0) and is strictly larger
    for a gapped row (Wave 1 `strided2d`); `lower`/`eject` cite it wherever Wave 0
    cited `extent`, so the emitted `block * S` offset and the proof's stride are
    the same number by construction.

    `bound`/`other` describe a statically masked copy: the predicate is exactly
    `pid * extent + lane < bound`, so the copy length is
    `clamp(bound - pid * extent, 0, extent)` and no byte at or past element
    `bound` is ever touched. `other` is the pad value the mask requires on the
    load side (and must be absent on the store side).
    """
    kind: str               # "load" | "store" | "compute" | "reduce" | "store_scalar"
    pipe: str               # "MTE2" | "MTE3" | "V"
    buf: str                # destination / subject buffer id
    srcs: tuple = ()        # operand buffer ids, in program order (compute/reduce)
    param: str | None = None   # param py_name for load/store/store_scalar
    dtype: str = "f32"
    extent: int = 0         # element count
    op: str | None = None   # vector op name ("sum" for a reduce)
    scalar: float | None = None
    site: int = 0
    row_stride: int = 0     # element pitch between block starts (0 -> extent)
    bound: int | None = None   # static mask bound K: active = clamp(K - pid*extent, 0, extent)
    other: float | None = None  # pad value for the masked load
    scratch: str | None = None  # UB scratch buffer id a reduce folds through
    scratch_extent: int = 0     # static element count of that scratch buffer
    # The 32 B block of UB a reduced value is published from (`store_scalar`).
    # `pad_cols` is that block's column count, `blk_elems` the single element
    # the DMA actually writes; the copy is `DataCopyPad` UB->GM with
    # `blockLen = 4` so exactly those 4 bytes land in the output.
    staging: str | None = None
    pad_cols: int = 0
    blk_elems: int = 0

    def __post_init__(self) -> None:
        if not self.row_stride:
            object.__setattr__(self, "row_stride", self.extent)

    @property
    def src(self) -> str | None:
        """First compute operand (Wave 0 called this the whole operand list)."""
        return self.srcs[0] if self.srcs else None

    @property
    def gapped(self) -> bool:
        return self.row_stride != self.extent

    @property
    def masked(self) -> bool:
        return self.bound is not None


def mask_extent_expr(extent: int, bound: int) -> str:
    """The exact clamp expression cake_ir emits for `clamp(bound - pid*extent, 0, extent)`.

    Written out here (rather than "any expression that looks like a clamp") so the
    emitter's reconciliation can require the *byte count it hands bisheng* to be
    this expression, built from the same two numbers the parser proved. A widened
    or reordered clamp is then a different string, not a plausible one.
    """
    return (f"scalar_min(static_cast<int32_t>({extent}), "
            f"scalar_max(static_cast<int32_t>(0), "
            f"(static_cast<int32_t>({bound}) - (block * static_cast<int32_t>({extent})))))")


@dataclasses.dataclass(frozen=True)
class Program:
    name: str
    params: tuple
    tiles: tuple
    buffers: tuple          # BufferDecl, in first-touch order
    grid: int
    width: int              # GM row pitch in elements (== tile extent for dense rows)
    arch: str               # arch family declared by the module's hacc.target
    source: str
    source_lines: tuple

    def contract(self) -> str:
        """Stable digest of the *admitted* program, embedded in the stamp."""
        payload = {
            "name": self.name,
            "grid": self.grid,
            "arch": self.arch,
            "width": self.width,
            "params": [[p.py_name, p.dtype, list(p.shape), p.access, p.width] for p in self.params],
            "buffers": [[b.bid, b.space, b.dtype, b.extent, list(b.shape)]
                        for b in self.buffers],
            "tiles": [[t.kind, t.pipe, t.buf, list(t.srcs), t.param, t.dtype, t.extent,
                       t.op, t.scalar, t.site, t.row_stride, t.bound, t.other,
                       t.scratch, t.scratch_extent]
                      for t in self.tiles],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------
# Internal SSA value kinds
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class _Scalar:
    """Affine scalar in the block id: `coef * block + const`.

    `overflow` records that some *intermediate* in the expression left the i32
    range. The final coefficient/const can still look innocent — that is exactly
    the algebraic-cancellation case (`muli %0, 2^30` then `subi %x, %x`) — so
    the taint is carried and refused at admission instead of being simplified
    away into a value that appears provable.
    """
    coef: int
    const: int
    overflow: bool = False


def _wire_span(s: _Scalar, grid: int) -> tuple:
    """Closed interval the source's i32 value takes over block ids [0, grid)."""
    end = s.coef * (grid - 1) + s.const
    return (min(s.const, end), max(s.const, end))


def _fits_i32(s: _Scalar, grid: int) -> bool:
    lo, hi = _wire_span(s, grid)
    return -I32 <= lo and hi < I32


def _mul(a: _Scalar, b: _Scalar, grid: int) -> _Scalar:
    """`arith.muli` over i32, tainting when the *wire* value would wrap.

    The check is on the value this node actually computes for some block id,
    not on the simplified coefficient: `muli %pid, 2^30` on a 4-block grid
    reaches 2^31 at block 2 and wraps, even though a later `subi %x, %x`
    cancels it back to a tidy 0. Cancelling first and testing after is exactly
    the mistake that let an overflowing kernel be admitted as affine.
    """
    out = _Scalar(a.coef * b.const + b.coef * a.const, a.const * b.const,
                  a.overflow or b.overflow)
    return dataclasses.replace(out, overflow=out.overflow or not _fits_i32(out, grid))


def _add(a: _Scalar, b: _Scalar, sign: int, grid: int) -> _Scalar:
    """`arith.addi`/`subi` over i32, with the same wire-value taint."""
    out = _Scalar(a.coef + sign * b.coef, a.const + sign * b.const,
                  a.overflow or b.overflow)
    return dataclasses.replace(out, overflow=out.overflow or not _fits_i32(out, grid))


def _lane_span(s: _Scalar, lane: int, extent: int, grid: int) -> tuple:
    """Closed interval the *whole index value* takes over blocks x lanes.

    Round-2 P2-1: `s` alone only covers the block term. The value the hardware
    evaluates is `coef*block + const + lane*i` for `i` in `[0, extent)`, and it
    is that value — not the simplified addend — that must stay inside i32. The
    auditor's counterexample is exactly this gap: `splat(2^31-1)` added to
    `arange(0,1024)` has addend 2^31-1 (fits), but at lane 1 it is 2^31 and
    wraps. A later `+ (-(2^31-1))` cancels the *addend* back to 0, so checking
    only the addend accepts a kernel that wraps on the way there.
    """
    lo, hi = _wire_span(s, grid)
    l0, l1 = min(0, lane * (extent - 1)), max(0, lane * (extent - 1))
    return (lo + l0, hi + l1)


def _fits_lanes(s: _Scalar, lane: int, extent: int, grid: int) -> bool:
    lo, hi = _lane_span(s, lane, extent, grid)
    return -I32 <= lo and hi < I32


def _range(addend: _Scalar, lane: int, extent: int, grid: int) -> "_IRange":
    """Build an `_IRange`, tainting it when the lane term pushes it out of i32."""
    return _IRange(0, extent,
                   dataclasses.replace(addend,
                                       overflow=addend.overflow
                                       or not _fits_lanes(addend, lane, extent, grid)),
                   lane)

@dataclasses.dataclass(frozen=True)
class _IRange:
    """`start + [0, extent)` indices, plus a per-lane affine addend.

    `lane` is the coefficient of the per-lane index variable. Wave 0 admits
    exactly `lane == 1` (unit stride); anything else — stride-2 by adding two
    ranges, or a broadcast where every lane is the same element (`lane == 0`)
    — is a different memory access and is refused rather than approximated.
    """
    start: int
    extent: int
    addend: _Scalar
    lane: int = 1


@dataclasses.dataclass(frozen=True)
class _ParamPtr:
    param: Param

    @property
    def dtype(self) -> str:
        return self.param.dtype


@dataclasses.dataclass(frozen=True)
class _ScalarPtr:
    """`param + (coef * block + const)`: a pointer to ONE element.

    Wave 2 row-sum produces this from `%3 = tt.addptr %arg0, %2` where `%2` is
    the scalar `block * COLS`. It is deliberately distinct from `_PtrSplat`: a
    scalar pointer addresses a single element (the base of a row, or the single
    slot a reduced result is written to), never a lanewise span.
    """
    param: Param
    offset: _Scalar


@dataclasses.dataclass(frozen=True)
class _PtrSplat:
    """`splat(ptr)` — every lane holds the same pointer.

    `base` is either a bare parameter (`splat(%arg0)` in a Wave 0/1 kernel) or a
    scalar pointer (`splat(%arg0 + block*COLS)`, the Wave 2 row base). Keeping
    both in one node means the downstream `addptr` and `tile.copy` see the same
    shape of value either way and cannot take a Wave 0 path for a row-sum
    pointer just because the base expression is richer.
    """
    base: "_ParamPtr | _ScalarPtr"
    extent: int

    @property
    def param(self) -> Param:
        return self.base.param


@dataclasses.dataclass(frozen=True)
class _PtrTensor:
    """`splat(ptr) + arange(0, extent)` — a lanewise pointer span.

    The lane addend lives in `range`; any *block* term lives in `base`, which
    for a row-sum is the `_ScalarPtr` holding `block * COLS`. Splitting them
    this way is what lets the row load prove "block b reads exactly row b"
    without re-deriving the block term from the lane addend.
    """
    base: "_ParamPtr | _ScalarPtr"
    range: _IRange

    @property
    def param(self) -> Param:
        return self.base.param

    def flat(self, grid: int) -> _IRange:
        """The whole address as one `_IRange`: lane addend + base block term.

        `_admit_block_stride` and the mask comparison reason about a single
        affine addend, so a scalar base's `block*COLS` is folded in here. The
        fold uses `_add`, which carries the i32 overflow taint, so a base that
        would wrap is still refused downstream rather than lost in the join.
        """
        if not isinstance(self.base, _ScalarPtr):
            return self.range
        return _range(_add(self.range.addend, self.base.offset, 1, grid),
                      self.range.lane, self.range.extent, grid)


@dataclasses.dataclass(frozen=True)
class _ReduceResult:
    """The scalar an admitted `tt.reduce` produced, tied to the UB slot it landed in.

    Carrying the destination buffer id is what lets the scalar `tt.store` prove
    it is writing *this* reduction's value and nothing else.
    """
    bid: str
    dtype: str


@dataclasses.dataclass(frozen=True)
class _BufRef:
    bid: str
    space: str
    dtype: str
    extent: int
    shape: tuple = ()
    scalar: bool = False    # rank-0 view (the reduce destination slot)


@dataclasses.dataclass(frozen=True)
class _TensorView:
    bid: str


@dataclasses.dataclass(frozen=True)
class _Const:
    value: float
    extent: int
    dtype: str


@dataclasses.dataclass(frozen=True)
class _Mask:
    """A static lane predicate `index < bound`, tied to the range it guards.

    The range is carried so a mask cannot be reused for a *different* memory
    region: `tile.copy` requires the predicate's range to be exactly the copy's
    pointer range, component for component. `bound` is a compile-time integer —
    a block-dependent bound is refused at the `cmpi`, not approximated here.
    """
    range: _IRange
    bound: int


# ---------------------------------------------------------------------------
# Line patterns. Each line matches exactly one of these or it is a fail-closed
# rejection; there is no heuristic fallback.
# ---------------------------------------------------------------------------

_RX = {
    "sig": re.compile(r"tt\.func\s+public\s+@([A-Za-z_][\w$]*)\s*\((.*?)\)\s*attributes", re.S),
    "arg": re.compile(r"%(\w+)\s*:\s*!tt\.ptr<(\w+)>"),
    "assign": re.compile(r"^\s*%([\w$]+)\s*=\s*(.+?)\s*$"),
    "pid": re.compile(r"tt\.get_program_id\s+([xyz])\s*:"),
    "const_int": re.compile(r"arith\.constant\s+(-?\d+)\s*:\s*[iu]\d+\s*$"),
    "const_flt": re.compile(r"arith\.constant\s+(-?[\d.]+(?:[eE][-+]?\d+)?)\s*:\s*(f16|bf16|f32)\s*$"),
    "const_dense": re.compile(r"arith\.constant\s+dense<(-?[\d.]+(?:[eE][-+]?\d+)?)>\s*:\s*tensor<([^>]*)>"),
    "range": re.compile(r"tt\.make_range\s*\{end\s*=\s*(-?\d+)\s*:\s*[iu]\d+,\s*start\s*=\s*(-?\d+)\s*:\s*[iu]\d+\}\s*:\s*tensor<(\d+)x[iu]\d+>"),
    "splat_idx": re.compile(r"tt\.splat\s+%(\w+)\s*:\s*[iu]\d+\s*->\s*tensor<(\d+)x[iu]\d+>"),
    "splat_ptr": re.compile(r"tt\.splat\s+%(\w+)\s*:\s*!tt\.ptr<(\w+)>\s*->\s*tensor<(\d+)x!tt\.ptr<(\w+)>>"),
    "addptr": re.compile(r"tt\.addptr\s+%(\w+),\s*%(\w+)\s*:"),
    "binop": re.compile(r"arith\.(addi|subi|muli)\s+%(\w+),\s*%(\w+)\s*:"),
    "fltop": re.compile(r"arith\.(mulf|addf|subf|divf|maximumf|minimumf)\s+%(\w+),\s*%(\w+)\s*:\s*tensor<([^>]*)>"),
    "alloc": re.compile(r"tile\.alloc\s*\{space\s*=\s*(\d+)\s*:\s*[iu]\d+\}\s*:\s*<\[([^\]]*)\],\s*(\w+),\s*(\w+)>"),
    "to_tensor": re.compile(r"tile\.to_tensor\s+%(\w+)\s*:\s*<\[([^\]]*)\],\s*(\w+),\s*(\w+)>\s*->\s*tensor<([^>]*)>"),
    "store_tensor": re.compile(r"tile\.store_tensor\s+%(\w+)\s*->\s*%(\w+)\s*:"),
    "copy": re.compile(r"tile\.copy\s+%(\w+)\s*->\s+%(\w+)\s*(.*)$"),
    # Wave 2 row-sum: a `tt.reduce` region is first collapsed to one synthetic
    # line (`%8 = tt.reduce %7 axis=0 combiner=addf ...`) by `_collapse_reduces`,
    # then admitted here. Only the `addf` combiner and axis 0 over a 1-D tile
    # reach this regex; every other region is left intact and refused below.
    "reduce": re.compile(
        r"tt\.reduce\s+%(\w+)\s+axis\s*=\s*(\d+)\s+combiner\s*=\s*(\w+)\s*:\s*"
        r"\(tensor<([^>]*)>\)\s*->\s*(\w+)"),
    # `%0 = tt.addptr %out_ptr, %row : !tt.ptr<f32>, i32` — a scalar pointer to a
    # single GM element (Wave 2 row-sum base / result slot).
    "scalar_addptr": re.compile(
        r"tt\.addptr\s+%(\w+),\s*%(\w+)\s*:\s*!tt\.ptr<(\w+)>,\s*i\d+\s*$"),
    # `tt.store %9, %8 : !tt.ptr<f32>` — a scalar store of a reduced value.
    "store_scalar": re.compile(r"tt\.store\s+%(\w+),\s*%(\w+)\s*:\s*!tt\.ptr<(\w+)>\s*$"),
    # `tile.copy %a -> %b mask %m : tensor<8192xi1> other %c : tensor<8192xf32> : ...`
    # and the store form without `other`. Both clauses are matched explicitly so
    # an unrecognised spelling in between falls through as "unrecognised copy
    # form" rather than being silently treated as unmasked.
    "copy_mask": re.compile(
        r"^mask\s+%(\w+)\s*:\s*tensor<(\d+)xi1>"
        r"(?:\s+other\s+%(\w+)\s*:\s*tensor<([^>]*)>)?\s*:"),
    # `arith.cmpi slt, %4, %cst_1 : tensor<8192xi32>` — the mask predicate.
    "cmpi": re.compile(r"arith\.cmpi\s+(\w+)\s*,\s*%(\w+)\s*,\s*%(\w+)\s*:\s*tensor<([^>]*)>"),
    # `module attributes {hacc.target = #hacc.target<"Ascend910_9382">}` — the
    # attribute FlagTree's code generator sets from `options.arch`, i.e. the
    # chip the module was built for. Ignoring it was Round-2 P0-7. Round-3 P1-5
    # made the *lookup* strict: it must appear in the module's own attribute
    # dictionary, on comment-stripped text.
    "soc": re.compile(r"#hacc\.target<\s*\"([^\"]*)\"\s*>"),
    "hacc_target_attr": re.compile(
        r"(?<![A-Za-z0-9_.$])hacc\.target\s*=\s*#hacc\.target<\s*\"([^\"]*)\"\s*>"),
    # `module` + optional `attributes { ... }` clause + the body's `{`. The
    # attribute dictionary has braces of its own, so the clause is matched
    # explicitly instead of "everything up to the first `{`" — otherwise
    # `module attributes {hacc.target = ...} {` yields attrs="" and the target
    # check refuses a perfectly valid module. A dictionary nested deeper than
    # one level simply does not match, which refuses rather than guesses.
    "module_header": re.compile(
        r"^[ \t]*module\b(?P<attrs>[ \t]*(?:attributes[ \t]*\{[^{}]*\})?)[ \t]*\{", re.M),
    "mlir_comment": re.compile(r"//[^\n]*"),
}

# MLIR block comments nest (`/* /* */ */` is one comment), so a regex cannot
# strip them. A depth counter can, and it also has to drop string literals from
# consideration — a `//` inside `"..."` is not a comment. Wave 0's inputs have no
# strings, but the stripper is written for the grammar rather than the sample so
# that adding one later does not silently disable the target check.
_MLIR_STR = re.compile(r'"(?:[^"\\]|\\.)*"')


def strip_mlir_comments(text: str) -> str:
    """Remove MLIR comments, preserving line structure and string literals.

    Block comments nest in MLIR, so this is a small scanner rather than a regex.
    String literals are copied through verbatim (and a `//` inside one is not
    treated as a comment), because the value I need — the SoC in
    `#hacc.target<"...">` — *is* a string literal. Newlines inside comments are
    kept so line numbers in messages stay honest.
    """
    out, i, depth, n = [], 0, 0, len(text)
    while i < n:
        two = text[i:i + 2]
        if depth == 0 and two == "/*":
            depth = 1
            i += 2
            continue
        if depth:
            if two == "/*":
                depth += 1
                i += 2
            elif two == "*/":
                depth -= 1
                i += 2
            else:
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        if two == "//":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if text[i] == '"':
            m = _MLIR_STR.match(text, i)
            if m:
                out.append(m.group(0))
                i = m.end()
                continue
        out.append(text[i])
        i += 1
    return "".join(out)

_SKIP_PREFIX = ("//", "#loc", "module", "attributes", "^bb", "}", "tt.func", "tt.return")


def _shape(text: str) -> tuple:
    parts = [d.strip() for d in text.split("x") if d.strip()]
    if not parts or not all(d.isdigit() for d in parts):
        raise LoweringError(f"non-static shape in tensor<{text}>")
    return tuple(int(d) for d in parts)


def _tensor_type(text: str) -> tuple:
    """`1024xf32` -> ((1024,), 'f32'). The dtype is the trailing component."""
    parts = [d.strip() for d in text.split("x") if d.strip()]
    if len(parts) < 2 or parts[-1] not in DTYPES:
        raise LoweringError(f"unreadable tensor type tensor<{text}>")
    dims = parts[:-1]
    if not all(d.isdigit() for d in dims):
        raise LoweringError(f"non-static shape in tensor<{text}>")
    return tuple(int(d) for d in dims), parts[-1]


def _dtype(ty: str) -> str:
    ty = ty.strip()
    if ty not in DTYPES:
        raise LoweringError(f"unsupported dtype {ty!r}")
    return ty


def _elems(shape: tuple) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def _split_args(argtext: str) -> list:
    """Split an MLIR argument list on top-level commas (types contain `<...>`)."""
    out, depth, cur = [], 0, []
    for ch in argtext:
        if ch in "<([{":
            depth += 1
        elif ch in ">)]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur))
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

# `%8 = "tt.reduce"(%7) <{axis = 0 : i32}> ({` ... `}) : (tensor<1024xf32>) -> f32`
_REDUCE_OPEN = re.compile(
    r"^\s*%(\w+)\s*=\s*\"tt\.reduce\"\s*\(\s*%(\w+)\s*\)\s*<\s*\{\s*axis\s*=\s*(\d+)\s*:\s*i\d+\s*\}\s*>")
_REDUCE_CLOSE = re.compile(r"^\s*\}\)\s*:\s*\(\s*tensor<([^>]*)>\s*\)\s*->\s*(\w+)\s*$")
_REDUCE_ARITH = re.compile(r"arith\.(\w+)\s+%\w+,\s*%\w+\s*:\s*(\w+)")
_REDUCE_RET = re.compile(r"tt\.reduce\.return\s+%\w+\s*:\s*(\w+)")


def _collapse_reduces(lines: list) -> list:
    """Rewrite each collapse-able `tt.reduce` region into one synthetic line.

    The admitted shape is a single-combiner, single-result reduction:

        %8 = "tt.reduce"(%7) <{axis = 0 : i32}> ({
        ^bb0(%a: f32, %b: f32):
          %10 = arith.addf %a, %b : f32     <- ANY single arith combiner is kept
          tt.reduce.return %10 : f32
        }) : (tensor<1024xf32>) -> f32

    and becomes `%8 = tt.reduce %7 axis = 0 combiner = <op> : (tensor<1024xf32>) -> f32`,
    which the main loop admits (or refuses, if the combiner is not `addf`). The
    synthetic line takes the open line's position so every downstream line number
    (cited as `commonir L<n>`) still points at the reduction in the original text.

    Anything that does not fit this exact region shape — a different op spelling, a
    region that would be ambiguous to parse, a mismatched close — is left
    untouched, so the main loop sees the raw `tt.reduce ...` text and refuses it
    with a precise reason rather than a guess. This is a *formatter*, not an
    admission: it never decides that a reduction is supported.
    """
    out, i, n = [], 0, len(lines)
    while i < n:
        m = _REDUCE_OPEN.match(lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        res, src, axis = m.group(1), m.group(2), int(m.group(3))
        # Scan the region body; bail out (leave the raw text) on anything unusual.
        j, combiner, ret_ty, ok = i + 1, None, None, True
        while j < n:
            body = lines[j]
            if _REDUCE_CLOSE.match(body):
                close = _REDUCE_CLOSE.match(body)
                region_ty, result_ty = close.group(1), close.group(2)
                break
            am = _REDUCE_ARITH.search(body)
            rm = _REDUCE_RET.search(body)
            if am is not None:
                if combiner is not None:      # more than one combiner op
                    ok = False
                combiner = am.group(1)
            if rm is not None:
                ret_ty = rm.group(1)
            j += 1
        else:
            ok = False
        if not ok or combiner is None or ret_ty is None:
            out.append(lines[i])
            i += 1
            continue
        # Only an int axis is parseable here; result scalar type must equal the
        # combiner's operand type (a region that returns a width-2 tensor, e.g.,
        # is a multi-result reduce and is not collapsed).
        if ret_ty != result_ty:
            out.append(lines[i])
            i += 1
            continue
        out.append(f"%{res} = tt.reduce %{src} axis = {axis} combiner = {combiner} "
                   f": (tensor<{region_ty}>) -> {result_ty}")
        i = j + 1
    return out


def parse(text: str, *, grid: int) -> Program:
    """Parse a CommonIR module into a Program.

    Raises `Inconclusive` for anything the Wave 0 contract cannot prove and
    `LoweringError` for malformed input. Neither is ever converted into an
    ejection by a caller that honours this contract.
    """
    if grid < 1:
        raise LoweringError(f"grid must be >= 1, got {grid}")
    lines = text.splitlines()
    # Collapse admitted `tt.reduce` regions into one synthetic line BEFORE the
    # line loop and target scan. The collapse keeps the region's open-line
    # position and only ever *removes* reduction-region text, so it cannot move
    # or hide a `#hacc.target` (which lives in the module header, outside any
    # function body) nor change any surviving line's number.
    lines = _collapse_reduces(lines)

    name, params = None, None
    argtext = None
    for i, line in enumerate(lines, start=1):
        m = _RX["sig"].search(line)
        if not m:
            continue
        name, argtext = m.group(1), m.group(2)
        args = list(_RX["arg"].finditer(argtext))
        if not args:
            raise LoweringError("kernel declares no pointer parameters")
        # Every declared argument must be a pointer this design knows how to
        # map to the emitted ABI. The old code silently kept only the ones that
        # matched `!tt.ptr<...>` and renumbered them p0..pN, so an argument
        # between two pointers (e.g. an unused i32) shifted every later
        # position: the launcher passed p0,p1 while the kernel read different
        # slots. Refuse the signature instead of guessing which args survive.
        declared = [a.strip() for a in _split_args(argtext)]
        if len(declared) != len(args):
            raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                               f"kernel declares {len(declared)} argument(s) but only "
                               f"{len(args)} are !tt.ptr; non-pointer arguments have no "
                               f"ABI slot in this design")
        params = [Param(a.group(1), f"p{j}", _dtype(a.group(2)), (), "r", i)
                  for j, a in enumerate(args)]
        break
    if params is None:
        raise LoweringError("no `tt.func public` definition found")

    # ---- the module's declared target --------------------------------------
    # The importer used to ignore `hacc.target` completely: a module built for
    # Ascend950 descended, verified and was stamped `arch=DAV_2201`, even though
    # every capacity, the 48-AIV geometry and the 256 B repeat in that proof are
    # 910C's. Bind the module to a proved SoC before anything else is admitted.
    #
    # Round-3 P1-5: the attribute must be in the *module header's* attribute
    # dictionary, on comment-stripped text. Searching the raw text let a comment
    # (`// #hacc.target<"Ascend910_9382">` above a bare `module {`) satisfy a
    # check whose whole purpose is to prove the module really declares a target.
    code = strip_mlir_comments(text)
    header = _RX["module_header"].search(code)
    attrs = header.group("attrs") if header else None
    socs = _RX["hacc_target_attr"].findall(attrs) if attrs is not None else []
    if not socs:
        raise Inconclusive(UNSUPPORTED_OP, "module",
                           "module header declares no #hacc.target<...> attribute; the "
                           "target cannot be cross-checked against the compilation target, "
                           "so this path refuses to guess which chip it is proving for")
    # A target mentioned anywhere else (an unrelated op's attribute, a nested
    # module) is not the module's target and must not be able to disagree with
    # or stand in for it. Counted rather than compared by value: a decoy that
    # names the *same* SoC is still a second statement of the target, and a
    # value comparison would silently accept it.
    if len(_RX["soc"].findall(code)) != len(socs):
        raise Inconclusive(UNSUPPORTED_OP, "module",
                           f"#hacc.target appears outside the module header "
                           f"({len(_RX['soc'].findall(code))} occurrences, "
                           f"{len(socs)} in the header); the module's own target is "
                           f"ambiguous and this path refuses to pick one")
    if len(set(socs)) != 1:
        raise Inconclusive(UNSUPPORTED_OP, "module",
                           f"module declares conflicting hacc.target attributes {socs}")
    soc = socs[0]
    arch = SOC_FAMILIES.get(soc)
    if arch is None:
        raise Inconclusive(UNSUPPORTED_OP, "module",
                           f"module target {soc!r} is not a SoC this path is proved for "
                           f"({sorted(SOC_FAMILIES)}); capacities, launch geometry and the "
                           f"vector repeat bound would all be 910C's, so the proof would "
                           f"describe different silicon than the one being compiled for")

    vals: dict = {p.name: _ParamPtr(p) for p in params}
    tiles: list = []
    bufs: dict = {}
    producer: dict = {}
    access: dict = {p.py_name: "r" for p in params}
    # Per-parameter row pitch, set by the tile that addresses the parameter (a
    # scalar-pointer load pins it to the row width R; a scalar store pins it to
    # 1). Absent -> the program-wide width, exactly as Wave 0/1 declared it.
    pwidth: dict = {}
    counter = [0]

    def need(vid, site):
        if vid not in vals:
            raise LoweringError(f"L{site}: use of undefined SSA value %{vid}")
        return vals[vid]

    def new_buf(space, dtype, extent, shape=(), scalar=False):
        bid = f"buf{counter[0]}"
        counter[0] += 1
        bufs[bid] = _BufRef(bid, space, dtype, extent, shape, scalar)
        return bufs[bid]

    for i, raw in enumerate(lines, start=1):
        s = raw.strip()
        if not s or s.startswith(_SKIP_PREFIX):
            continue

        m = _RX["assign"].match(s)
        lhs = m.group(1) if m else None
        rhs = m.group(2) if m else s

        # ---- control / index algebra --------------------------------------
        m = _RX["pid"].search(rhs)
        if m:
            if lhs is None:
                raise LoweringError(f"L{i}: program_id without a result")
            # The emitter maps the block id to `GetBlockIdx()`, which is the
            # X axis. Admitting y/z and quietly binding them to X would make
            # every row of a 2D/3D grid read row blockIdx.x — silently wrong,
            # so the axis is checked rather than ignored.
            axis = m.group(1)
            if axis != "x":
                raise Inconclusive(NON_AFFINE_INDEX, f"L{i}",
                                   f"tt.get_program_id {axis} is not admissible in Wave 0: "
                                   f"the emitter binds the block id to the X axis "
                                   f"(GetBlockIdx()) and has no y/z launch geometry")
            vals[lhs] = _Scalar(1, 0)
            continue

        m = _RX["const_int"].search(rhs)
        if m:
            vals[lhs] = _Scalar(0, int(m.group(1)))
            continue

        m = _RX["const_flt"].search(rhs)
        if m:
            vals[lhs] = _Const(float(m.group(1)), 1, m.group(2))
            continue

        m = _RX["const_dense"].search(rhs)
        if m:
            dims, ty = _tensor_type(m.group(2))
            vals[lhs] = _Const(float(m.group(1)), _elems(dims), ty)
            continue

        m = _RX["range"].search(rhs)
        if m:
            end, start, extent = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if end - start != extent:
                raise Inconclusive(NON_AFFINE_INDEX, f"L{i}",
                                   f"make_range spans [{start},{end}) but declares extent {extent}")
            vals[lhs] = _IRange(start, extent, _Scalar(0, 0))
            continue

        m = _RX["splat_idx"].search(rhs)
        if m:
            src = need(m.group(1), i)
            if not isinstance(src, _Scalar):
                raise Inconclusive(NON_AFFINE_INDEX, f"L{i}", "splat of a non-scalar index")
            # A splat is a *broadcast*: every lane holds the same value, i.e.
            # lane coefficient 0. It is legitimate as the block term
            # (`splat(block*N) + arange(0,N)` is the standard contiguous row),
            # so it is representable — but on its own it addresses one element
            # N times, which is a different memory access than the contiguous
            # DataCopy the emitter writes. Carry lane=0 and let the address
            # admission decide; a splat that never acquires a unit-stride lane
            # is refused there, not approximated into a contiguous run.
            vals[lhs] = _range(src, 0, int(m.group(2)), grid)
            continue

        m = _RX["splat_ptr"].search(rhs)
        if m:
            base = need(m.group(1), i)
            if not isinstance(base, (_ParamPtr, _ScalarPtr)):
                raise LoweringError(f"L{i}: splat of a non-pointer value")
            if m.group(2) != m.group(4):
                raise LoweringError(f"L{i}: splat changes pointer dtype")
            vals[lhs] = _PtrSplat(base, int(m.group(3)))
            continue

        m = _RX["binop"].search(rhs)
        if m:
            a, b = need(m.group(2), i), need(m.group(3), i)
            op = m.group(1)
            if isinstance(a, _Scalar) and isinstance(b, _Scalar):
                if op == "muli":
                    if a.coef and b.coef:
                        raise Inconclusive(NON_AFFINE_INDEX, f"L{i}",
                                           "product of two block-dependent values is quadratic")
                    vals[lhs] = _mul(a, b, grid)
                else:
                    sign = 1 if op == "addi" else -1
                    vals[lhs] = _add(a, b, sign, grid)
                continue
            if isinstance(a, _IRange) and isinstance(b, _IRange) and op == "addi":
                if a.extent != b.extent:
                    raise Inconclusive(NON_AFFINE_INDEX, f"L{i}",
                                       f"index ranges of different extent: {a.extent} vs {b.extent}")
                if a.start + b.start != 0:
                    raise Inconclusive(NON_AFFINE_INDEX, f"L{i}",
                                       f"index ranges start at {a.start} and {b.start}; "
                                       f"the sum must start at 0")
                # `arange + arange` sums the lane coefficients. `+arange` twice
                # is stride 2, not a contiguous region, so the summed lane
                # coefficient must stay exactly 1.
                lane = a.lane + b.lane
                if lane != 1:
                    raise Inconclusive(NON_AFFINE_INDEX, f"L{i}",
                                       f"lane coefficient {lane} != 1; index is "
                                       f"{'stride-' + str(lane) if lane > 1 else 'broadcast'}, "
                                       f"not the contiguous region the emitter writes")
                vals[lhs] = _range(_add(a.addend, b.addend, 1, grid), lane,
                                   a.extent, grid)
                continue
            if isinstance(a, _IRange) and isinstance(b, _Scalar) and op == "addi":
                if a.start != 0:
                    raise Inconclusive(NON_AFFINE_INDEX, f"L{i}",
                                       f"index range starts at {a.start}, not 0")
                vals[lhs] = _range(_add(a.addend, b, 1, grid), a.lane, a.extent, grid)
                continue
            if isinstance(a, _Scalar) and isinstance(b, _IRange) and op == "addi":
                # Commutative; the emitter emits `splat + arange` in either SSA
                # order, so the scalar-on-the-left form must be admitted by the
                # same rule *and* carry the same overflow check.
                if b.start != 0:
                    raise Inconclusive(NON_AFFINE_INDEX, f"L{i}",
                                       f"index range starts at {b.start}, not 0")
                vals[lhs] = _range(_add(a, b.addend, 1, grid), b.lane, b.extent, grid)
                continue
            raise Inconclusive(NON_AFFINE_INDEX, f"L{i}",
                               f"arith.{op} is not affine over {type(a).__name__}/"
                               f"{type(b).__name__}")

        m = _RX["addptr"].search(rhs)
        if m:
            base, off = need(m.group(1), i), need(m.group(2), i)
            if isinstance(base, _ParamPtr) and isinstance(off, _Scalar):
                # Wave 2 row-sum: `param + (coef*block + const)` — a pointer to a
                # single GM element. Only a bare row base (`coef == row width`,
                # proved against the parameter at copy time) or the block-id slot
                # the reduced scalar is stored to (`coef == 1`) is meaningful, and
                # each is checked at the copy/store that consumes it.
                if off.overflow:
                    raise Inconclusive(UNBOUNDED_SCALAR, f"L{i}",
                                       "scalar pointer offset left the i32 range before "
                                       "simplifying; the emitted address would wrap")
                vals[lhs] = _ScalarPtr(base.param, off)
                continue
            if not isinstance(base, _PtrSplat):
                raise LoweringError(f"L{i}: addptr base is not a pointer splat")
            if not isinstance(off, _IRange):
                raise LoweringError(f"L{i}: addptr offset is not an index range")
            if off.start != 0:
                raise Inconclusive(NON_AFFINE_INDEX, f"L{i}",
                                   f"addptr offset range starts at {off.start}")
            if base.extent != off.extent:
                raise LoweringError(f"L{i}: addptr extent {off.extent} != splat {base.extent}")
            # The lane coefficient must survive into the pointer: resetting it
            # to the default 1 here would make every downstream stride/broadcast
            # check pass vacuously, which is how a `splat`-only index (all lanes
            # the same address) was admitted as a contiguous copy.
            vals[lhs] = _PtrTensor(base.base, _range(off.addend, off.lane, off.extent, grid))
            continue

        # ---- tile ops ------------------------------------------------------
        m = _RX["alloc"].search(rhs)
        if m:
            sid = int(m.group(1))
            if sid not in SPACE_IDS:
                raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                   f"MemorySpace {sid} is a generic Triton space with no "
                                   f"Ascend storage class; run --tile-resolve-memory-space")
            shape = _shape(m.group(2))
            b = new_buf(SPACE_IDS[sid], _dtype(m.group(3)), _elems(shape), shape)
            vals[lhs] = b
            continue

        m = _RX["to_tensor"].search(rhs)
        if m:
            b = need(m.group(1), i)
            if not isinstance(b, _BufRef):
                raise LoweringError(f"L{i}: to_tensor operand is not a buffer")
            want = _elems(_tensor_type(m.group(5))[0])
            if want != b.extent:
                raise LoweringError(f"L{i}: to_tensor view {want} != buffer extent {b.extent}")
            vals[lhs] = _TensorView(b.bid)
            continue

        m = _RX["store_tensor"].search(rhs)
        if m:
            tv, b = need(m.group(1), i), need(m.group(2), i)
            if not isinstance(tv, _TensorView) or not isinstance(b, _BufRef):
                raise LoweringError(f"L{i}: store_tensor operands must be tensor and buffer")
            # `tile.store_tensor` is a rename, not a data movement: it gives the
            # producer's result a buffer identity. Retarget the producing tile at
            # the destination buffer and drop the intermediate allocation, so the
            # allocator never sees a slot that only exists to be renamed away.
            src = bufs[tv.bid]
            if (src.space, src.dtype, src.extent) != (b.space, b.dtype, b.extent):
                raise Inconclusive(UNSUPPORTED_ALIASING, f"L{i}",
                                   f"store_tensor reinterprets {src.space}/{src.dtype}[{src.extent}]"
                                   f" as {b.space}/{b.dtype}[{b.extent}]")
            k = producer.get(tv.bid)
            if k is None:
                raise Inconclusive(UNSUPPORTED_ALIASING, f"L{i}",
                                   "store_tensor of a value with no producing tile")
            tiles[k] = dataclasses.replace(tiles[k], buf=b.bid)
            producer.pop(tv.bid, None)
            producer[b.bid] = k
            bufs.pop(tv.bid, None)
            vals[lhs] = _TensorView(b.bid)
            continue

        m = _RX["fltop"].search(rhs)
        if m:
            a, b = need(m.group(2), i), need(m.group(3), i)
            op = ELEMWISE[m.group(1)]
            locals_ = [v for v in (a, b) if isinstance(v, _TensorView)]
            consts = [v for v in (a, b) if isinstance(v, _Const)]
            if len(locals_) == 1 and len(consts) == 1:
                tv, k = locals_[0], consts[0]
                sb = bufs[tv.bid]
                if sb.space != "UB":
                    raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                       f"arith.{m.group(1)} on {sb.space} is not a Vector op")
                if k.extent not in (1, sb.extent):
                    raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                       f"constant extent {k.extent} != tile extent {sb.extent}")
                dst = new_buf(sb.space, sb.dtype, sb.extent, sb.shape)
                tiles.append(Tile(kind="compute", pipe="V", buf=dst.bid, srcs=(tv.bid,),
                                  param=None, dtype=dst.dtype, extent=dst.extent, op=op,
                                  scalar=k.value, site=i))
            elif len(locals_) == 2 and not consts:
                # Wave 1: tensor-tensor elementwise (`vadd`/`vsub`/`vmul`/`vdiv`).
                #
                # Both operands must be UB tensors of the *same* dtype and extent:
                # `Add(dst, x, y, n)` is one instruction over `n` elements, so a
                # shorter or differently-typed operand would make the emitted
                # element count describe only one of the two reads. `maximumf`/
                # `minimumf` are included because `Max`/`Min` take the same shape.
                x, y = bufs[locals_[0].bid], bufs[locals_[1].bid]
                for name, sb in (("lhs", x), ("rhs", y)):
                    if sb.space != "UB":
                        raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                           f"arith.{m.group(1)} {name} operand lives in "
                                           f"{sb.space}, not UB; only the vector unit can "
                                           f"combine two local tensors")
                if (x.dtype, x.extent) != (y.dtype, y.extent):
                    raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                       f"arith.{m.group(1)} operands are {x.dtype}[{x.extent}] "
                                       f"and {y.dtype}[{y.extent}]; tensor-tensor elementwise "
                                       f"needs one element count for the single emitted "
                                       f"instruction")
                shape = x.shape if len(x.shape) == len(y.shape) else ()
                dst = new_buf(x.space, x.dtype, x.extent, shape)
                tiles.append(Tile(kind="compute", pipe="V", buf=dst.bid,
                                  srcs=(locals_[0].bid, locals_[1].bid), param=None,
                                  dtype=dst.dtype, extent=dst.extent, op=op, site=i))
            else:
                raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                   f"arith.{m.group(1)} needs either one local tensor and one "
                                   f"dense constant, or two local tensors; got "
                                   f"{[type(v).__name__ for v in (a, b)]}")
            producer[dst.bid] = len(tiles) - 1
            vals[lhs] = _TensorView(dst.bid)
            continue

        m = _RX["cmpi"].search(rhs)
        if m:
            pred, a, b = m.group(1), need(m.group(2), i), need(m.group(3), i)
            if pred != "slt":
                raise Inconclusive(NON_AFFINE_INDEX, f"L{i}",
                                   f"arith.cmpi {pred!r} is not a `lane < bound` mask predicate; "
                                   f"only a static lower bound can be proved to bound the bytes "
                                   f"the emitted copy touches")
            # The bound arrives one of two ways, both static:
            #   * `arith.constant 393079 : i32` splatted by `tt.splat` — a scalar
            #     constant that went through the index algebra, so it is a
            #     `_Scalar` with coefficient 0;
            #   * `arith.constant dense<393079> : tensor<Nxi32>` — what
            #     triton-to-commonir actually emits for a `tl.constexpr` bound,
            #     carried as a tensor-shaped constant.
            # Anything else is block-dependent or runtime and is refused.
            bound = None
            if isinstance(a, _IRange) and isinstance(b, _Scalar):
                if b.coef != 0 or b.overflow:
                    raise Inconclusive(NON_AFFINE_INDEX, f"L{i}",
                                       f"mask bound is block-dependent (coefficient {b.coef}); a "
                                       f"runtime bound has no compile-time active length, so the "
                                       f"emitted copy could not be proved in-bounds")
                bound = b.const
            elif isinstance(a, _IRange) and isinstance(b, _Const):
                if float(b.value) != int(b.value):
                    raise Inconclusive(NON_AFFINE_INDEX, f"L{i}",
                                       f"mask bound {b.value!r} is not an integer")
                if b.extent != a.extent:
                    raise Inconclusive(NON_AFFINE_INDEX, f"L{i}",
                                       f"mask bound tensor has extent {b.extent}, predicate "
                                       f"range has {a.extent}")
                bound = int(b.value)
            if bound is None:
                raise Inconclusive(NON_AFFINE_INDEX, f"L{i}",
                                   f"mask predicate compares {type(a).__name__} < "
                                   f"{type(b).__name__}; the admitted form is "
                                   f"index < static constant")
            vals[lhs] = _Mask(a, bound)
            continue

        m = _RX["copy"].search(rhs)
        if m:
            src, dst = need(m.group(1), i), need(m.group(2), i)
            tail = (m.group(3) or "").strip()
            mask, other, other_ty = None, None, None
            if tail.startswith("mask"):
                mm = _RX["copy_mask"].match(tail)
                if mm is None:
                    raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                       f"masked tile.copy must be `mask %m : tensor<Nxi1>` "
                                       f"optionally followed by `other %c`; got {tail[:80]!r}, "
                                       f"and a masked copy with no provable predicate is refused")
                mask = need(mm.group(1), i)
                if not isinstance(mask, _Mask):
                    raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                       "tile.copy mask operand is not an `index < K` predicate")
                if int(mm.group(2)) != mask.range.extent:
                    raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                       f"mask tensor extent {mm.group(2)} != predicate extent "
                                       f"{mask.range.extent}")
                if mm.group(3) is not None:
                    other = need(mm.group(3), i)
                    other_ty = _tensor_type(mm.group(4))[1]
                    if not isinstance(other, _Const):
                        raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                           "mask `other` operand is not a dense constant; only a "
                                           "recorded pad value can be proved into the emission")
                    if other.extent not in (1, mask.range.extent):
                        raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                           f"`other` extent {other.extent} != tile extent "
                                           f"{mask.range.extent}")

            if isinstance(src, _ScalarPtr) and isinstance(dst, _BufRef):
                # Wave 2 row-sum load: `ub <- x[block*R .. +extent)`, i.e. the
                # full contiguous row `R` (=dst.extent) starting at the scalar
                # base `param + coef*block + const`. The row base must be exactly
                # `block * row_width` (coef == the row width R, const 0), which is
                # what makes block b read row b and nothing else.
                if dst.space != "UB":
                    raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                       f"GM->{dst.space} staging is Wave 1 (direct GM access only)")
                if mask is not None or other is not None:
                    raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                       "a masked scalar-pointer row load is not admitted; the "
                                       "row-sum input is a full contiguous row")
                R = dst.extent
                off = src.offset
                if off.const != 0:
                    raise Inconclusive(NON_AFFINE_INDEX, f"L{i}",
                                       f"row base has a non-zero constant term {off.const}; the "
                                       f"admitted base is block * {R}")
                if off.coef != R:
                    raise Inconclusive(NON_AFFINE_INDEX, f"L{i}",
                                       f"row base offset is block * {off.coef}, not block * {R} "
                                       f"(the row width); consecutive rows would overlap or leave "
                                       f"a gap the reduction does not account for")
                prm = src.param
                access[prm.py_name] = "r"
                # This parameter is one row wide: its declared shape is (grid, R).
                pwidth[prm.py_name] = R
                _set_shape(bufs, dst.bid, R, R, i)
                tiles.append(Tile(kind="load", pipe="MTE2", buf=dst.bid, param=prm.py_name,
                                  dtype=dst.dtype, extent=R, site=i, row_stride=R))
                producer[dst.bid] = len(tiles) - 1
                _check_grid(prm, R, i)
                continue
            if isinstance(src, _PtrTensor) and isinstance(dst, _BufRef):
                if dst.space != "UB":
                    raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                       f"GM->{dst.space} staging is Wave 1 (direct GM access only)")
                # `flat` folds a scalar base's block term into the lane addend,
                # so a row-sum `splat(x + block*COLS) + arange(0,COLS)` is
                # admitted by the same contiguity rule as a bare `splat(x)`.
                frng = src.flat(grid)
                extent, stride = _admit_block_stride(frng, dst.extent, dst.dtype, i)
                _check_mask_region(mask, frng, extent, dst.extent, dst.dtype, i)
                if other is not None and other_ty != dst.dtype:
                    raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                       f"pad value dtype {other_ty} != tile dtype {dst.dtype}")
                prm = src.param
                access[prm.py_name] = "r"
                if isinstance(src.base, _ScalarPtr):
                    # This parameter is one row wide: its declared shape is (grid, R).
                    pwidth[prm.py_name] = stride
                _set_shape(bufs, dst.bid, extent, stride, i)
                tiles.append(Tile(kind="load", pipe="MTE2", buf=dst.bid, param=prm.py_name,
                                  dtype=dst.dtype, extent=dst.extent, site=i,
                                  row_stride=stride,
                                  bound=None if mask is None else mask.bound,
                                  other=None if other is None else other.value))
                producer[dst.bid] = len(tiles) - 1
                _check_grid(prm, stride, i)
            elif isinstance(src, _BufRef) and isinstance(dst, _PtrTensor):
                if src.space != "UB":
                    raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                       f"{src.space}->GM staging is Wave 1 (direct GM access only)")
                frng = dst.flat(grid)
                extent, stride = _admit_block_stride(frng, src.extent, src.dtype, i)
                _check_mask_region(mask, frng, extent, src.extent, src.dtype, i)
                if other is not None:
                    raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                       "a store carries no `other`: there is no lane to fill, and "
                                       "a pad value on the write side would mean the mask is "
                                       "being used as a fill instead of a bound")
                prm = dst.param
                access[prm.py_name] = "w"
                if isinstance(dst.base, _ScalarPtr):
                    pwidth[prm.py_name] = stride
                _set_shape(bufs, src.bid, extent, stride, i)
                tiles.append(Tile(kind="store", pipe="MTE3", buf=src.bid, param=prm.py_name,
                                  dtype=src.dtype, extent=src.extent, site=i,
                                  row_stride=stride,
                                  bound=None if mask is None else mask.bound))
                _check_grid(prm, stride, i)
            else:
                raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                   "copy between two local buffers (L1 staging) is Wave 1")
            continue

        # ---- Wave 2 row-sum: reduce + scalar store ------------------------ #
        m = _RX["reduce"].search(rhs)
        if m:
            src_v = need(m.group(1), i)
            axis, combiner = int(m.group(2)), m.group(3)
            dims, rdtype = _tensor_type(m.group(4))
            ret_ty = m.group(5)
            if not isinstance(src_v, _TensorView):
                raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                   "tt.reduce operand is not a UB tensor (E2->UB staging is Wave 2)")
            sb = bufs[src_v.bid]
            if sb.space != "UB":
                raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                   f"tt.reduce operand lives in {sb.space}, not UB")
            if combiner != "addf":
                raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                   f"tt.reduce combiner {combiner!r} is not admitted; only a "
                                   f"floating sum (arith.addf -> ReduceSum) is in the Wave 2 "
                                   f"row-sum contract")
            if len(dims) != 1 or dims[0] != sb.extent:
                raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                   f"tt.reduce over tensor<{m.group(4)}> but the source tile is "
                                   f"[{sb.extent}]; only a full 1-D reduction is admitted")
            if axis != 0:
                raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                   "tt.reduce axis != 0 is a multi-axis reduction (not Wave 2)")
            if ret_ty != rdtype or ret_ty != sb.dtype:
                raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                   f"tt.reduce returns {ret_ty} from a {sb.dtype} tile; a dtype "
                                   f"change through the reduction is not admitted")
            # dst: the reduced value lands in a rank-0 UB slot. A scalar GM write
            # from it is NOT byte-exact on this hardware: an S-unit `SetValue`
            # writeback is a non-coherent RMW of the surrounding 32 B line, so
            # 48 concurrent blocks writing `out[0..47]` into a single 192 B
            # region lose writes (measured on 910C: ~7-31 of 48 persisted, a
            # different subset every run). The slot is therefore sized to one
            # 32 B block so the value can be *stored by DMA* (`DataCopyPad`,
            # 4 bytes) instead — the path proven exact 48/48, 20/20 runs. The
            # read view stays rank-0 (a `(1,)` view would make cake_ir size the
            # Reduce destination as a tensor and the live shape would overflow).
            width_bytes = BITS[rdtype] // 8
            slot = max(1, -(-32 // width_bytes))   # elements in one 32 B block
            # Declared as a real `(1, slot)` view so the same buffer serves both
            # the rank-0 reduce destination and the `(1, slot)` MTE3 pad source.
            sbuf = new_buf("UB", rdtype, slot, (1, slot))
            # scratch: the 32 B-aligned UB work buffer the flat fold reads/writes.
            # cake_ir's recipe sizes it as `repeats * width` bytes, where one
            # 256 **byte** repeat covers `256 / (bits/8)` elements (= 64 for f32)
            # and `repeats = ceil(extent / that)`. So the buffer holds one partial
            # per repeat, and the fold must be a whole number of repeats — a
            # partial final repeat would read/write past the source tile.
            lanes = 256 // width_bytes             # elements per 256 B repeat (64 for f32)
            if sb.extent % lanes:
                raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                   f"reduction length {sb.extent} is not a multiple of {lanes} "
                                   f"(one 256 B repeat); the emitted fold would spill past the tile")
            repeats = sb.extent // lanes
            work_bytes = repeats * width_bytes
            work = -(-work_bytes // 32) * 32       # round up to a 32 B block
            scratch = new_buf("UB", rdtype, work // width_bytes, (work // width_bytes,))
            tiles.append(Tile(kind="reduce", pipe="V", buf=sbuf.bid, srcs=(src_v.bid,),
                              dtype=rdtype, extent=sb.extent, op="sum", site=i,
                              scratch=scratch.bid, scratch_extent=work // width_bytes))
            producer[sbuf.bid] = len(tiles) - 1
            vals[lhs] = _ReduceResult(sbuf.bid, rdtype)
            continue

        m = _RX["store_scalar"].search(rhs)
        if m:
            ptr_v, val = need(m.group(1), i), need(m.group(2), i)
            if not isinstance(val, _ReduceResult):
                raise Inconclusive(UNMASKED_SCALAR_STORE, f"L{i}",
                                   "scalar tt.store source is not an admitted tt.reduce result; "
                                   "only a reduced value is stored as a scalar in Wave 2")
            if not isinstance(ptr_v, _ScalarPtr):
                raise Inconclusive(UNMASKED_SCALAR_STORE, f"L{i}",
                                   "scalar tt.store destination is not a scalar pointer")
            off = ptr_v.offset
            if off.const != 0 or off.coef != 1:
                raise Inconclusive(NON_AFFINE_INDEX, f"L{i}",
                                   f"scalar store slot is block * {off.coef} + {off.const}, not "
                                   f"block (each block writes out[block] and nothing else)")
            prm = ptr_v.param
            access[prm.py_name] = "w"
            pwidth[prm.py_name] = 1               # one scalar per block row
            if val.dtype != prm.dtype:
                raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                                   f"reduced value is {val.dtype} but out param is {prm.dtype}")
            # Publish the reduced value with a 4-byte `DataCopyPad` from the 32 B
            # block the reduce landed in. The store runs on MTE3 (a DMA), not the
            # S unit, so it does not do the non-coherent read-modify-write of the
            # surrounding cache line that loses concurrent neighbouring writes.
            stage = bufs[val.bid]
            tiles.append(Tile(kind="store_scalar", pipe="MTE3", buf=val.bid,
                              param=prm.py_name, dtype=val.dtype, extent=1, site=i,
                              row_stride=1, staging=val.bid,
                              pad_cols=stage.extent, blk_elems=1))
            continue

        # ---- everything else fails closed with a precise reason ----------- #
        if "tt.reduce" in rhs:
            raise Inconclusive(UNSUPPORTED_OP, f"L{i}",
                               "tt.reduce region is not a single-combiner 1-D reduction; "
                               "Tier-4 escalation required (only the Wave 2 row-sum form — "
                               "arith.addf over a 1-D tile, axis 0 — is admitted here)")
        if "tt.atomic" in rhs:
            raise Inconclusive(UNSUPPORTED_OP, f"L{i}", "atomics are not admitted in Wave 0")
        if "tt.store" in rhs:
            raise Inconclusive(UNMASKED_SCALAR_STORE, f"L{i}",
                               "scalar tt.store is not raised to CommonIR")
        if "tt.load" in rhs:
            raise Inconclusive(UNSUPPORTED_OP, f"L{i}", "tt.load was not raised to tile.copy")
        raise Inconclusive(UNSUPPORTED_OP, f"L{i}", f"unrecognised op: {s[:140]}")

    # ---- finalise --------------------------------------------------------- #
    live = {t.buf for t in tiles} | {s for t in tiles for s in t.srcs}
    # A reduce's scratch buffer is live too, or it would be dropped from the
    # decls and the emitted `ReduceSum` would cite an unallocated slot.
    live |= {t.scratch for t in tiles if t.scratch}
    bufs = {b: v for b, v in bufs.items() if b in live}
    if not tiles:
        raise Inconclusive(UNSUPPORTED_OP, "L1", "module lowers to zero device operations")
    if not any(t.kind in ("store", "store_scalar") for t in tiles):
        raise Inconclusive(UNSUPPORTED_OP, "L1",
                           "kernel has no store; nothing observable to verify")
    tiles = _check_mask_pairs(tiles)

    def _pitch(t: "Tile") -> int:
        if t.param is None:
            return t.extent
        # `row_stride` is the GM pitch; the width of a *gapped* row is the pitch,
        # so the declared param shape covers the whole region the kernel addresses
        # (gaps included) and not only the copied part.
        return t.row_stride

    width = max([bufs[b].extent for b in live if b in bufs]
                + [_pitch(t) for t in tiles])
    # Each parameter's declared row pitch: the tile that addresses it pins it
    # (a scalar-pointer row load -> the row width R, a scalar store -> 1); a
    # parameter no tile pinned keeps the program-wide width, byte-identical to
    # Wave 0/1. `pwidth` is filled by exactly the Wave 2 scalar tiles, so every
    # Wave 0/1 parameter is unchanged.
    out = tuple(dataclasses.replace(p, shape=(grid, pwidth.get(p.py_name, width)),
                                    access=access[p.py_name], width=pwidth.get(p.py_name, width))
                for p in params)
    if not any(p.access == "r" for p in out):
        raise Inconclusive(UNSUPPORTED_ALIASING, "L1",
                           "kernel never reads a parameter; result is not a function of the input")
    # A parameter no tile touches still occupies an ABI slot in the emitted
    # `launch_<name>(void* p0, void* p1, ...)`. Emitting it is harmless only if
    # the caller knows to pass a placeholder, which it does not; the earlier
    # behaviour was to drop it and shift every later argument. Refuse instead.
    used = {t.param for t in tiles if t.param}
    dangling = [p.name for p in out if p.py_name not in used]
    if dangling:
        raise Inconclusive(UNSUPPORTED_OP, f"L{params[0].site}",
                           f"parameter(s) {dangling} are declared but never used by any "
                           f"tile; dropping them would shift the emitted kernel's ABI")
    decls, seen = [], set()
    for t in tiles:
        for bid in (t.buf, *t.srcs, t.scratch):
            if bid and bid not in seen:
                seen.add(bid)
                b = bufs[bid]
                decls.append(BufferDecl(bid, b.space, b.dtype, b.extent, b.shape, b.scalar))
    return Program(name=name, params=out, tiles=tuple(tiles), buffers=tuple(decls),
                   grid=grid, width=width, arch=arch, source=text,
                   source_lines=tuple(lines))


def _check_mask_pairs(tiles: list) -> list:
    """A bounded value may only be stored back with the same bound.

    Returns the tile list with each compute's bound *propagated* from its operand,
    so the emitted vector op is bounded by the same `active` its input was.

    Two independent facts have to hold for a masked tail to be safe, and neither
    follows from the other:

      * a masked *store* must not write past `K` — that is the property the
        guard-band acceptance measures (`guard_corrupted == 0`);
      * a masked *load* must not read past `K` either, or a tail block would read
        past the end of the tensor.

    A program that masks the load with one bound and the store with another would
    satisfy each locally while leaving the region between the two bounds in an
    undefined state; one that masks only the *load* would read a bounded tail and
    then write all `extent` elements, i.e. out of bounds.

    The bound therefore travels with the *value*, not with a buffer id: the
    load/store pair of a masked kernel usually sits on different buffers (and
    different parameters — one read, one written), so a per-buffer table would
    compare nothing with nothing. Walking the tiles in program order and carrying
    the bound through each compute is what actually links them.
    """
    bound_of: dict = {}          # buffer id -> mask bound it was produced under
    out = []
    for t in tiles:
        if t.kind == "load":
            bound_of[t.buf] = t.bound
        elif t.kind == "reduce":
            # A reduction collapses the whole tile to one scalar; a masked input
            # (partial tail) would make that scalar a sum over an unpredicated
            # subset, so it is refused rather than folded with the bound dropped.
            src_b = bound_of.get(t.srcs[0])
            if src_b is not None:
                raise Inconclusive(UNSUPPORTED_OP, f"L{t.site}",
                                   f"reduce of {t.srcs[0]} whose load was masked under bound "
                                   f"{src_b}; a partial-row reduction has no proved value")
            bound_of[t.buf] = None
        elif t.kind == "compute":
            seen = {bound_of.get(s) for s in t.srcs}
            if len(seen) > 1:
                raise Inconclusive(UNSUPPORTED_OP, f"L{t.site}",
                                   f"arith op mixes operands produced under different mask "
                                   f"bounds {sorted(map(str, seen))}; the result has no single "
                                   f"active length")
            b = seen.pop() if seen else None
            bound_of[t.buf] = b
            # The compute inherits the bound. Without this the vector op would run
            # over the whole tile while the masked load filled only `active`
            # lanes — reading (and storing) lanes the load never wrote. cake_ir's
            # R1 catches exactly that as an uninitialized read, and it is right to.
            if b is not None and t.bound is None:
                t = dataclasses.replace(t, bound=b)
        elif t.kind == "store_scalar":
            # A scalar store writes one element regardless of any lane bound; it
            # can only store a reduced value, which carries no bound (checked at
            # the reduce above). Nothing to propagate.
            pass
        else:  # store
            src_bound = bound_of.get(t.buf)
            if t.masked and src_bound is None:
                raise Inconclusive(UNSUPPORTED_OP, f"L{t.site}",
                                   f"store of {t.buf} is masked but the value was produced "
                                   f"unmasked; the tail's contents are undefined and the bound "
                                   f"describes nothing that was proved")
            if not t.masked and src_bound is not None:
                raise Inconclusive(UNSUPPORTED_OP, f"L{t.site}",
                                   f"store of {t.buf} is unmasked but the value was loaded under "
                                   f"bound {src_bound}; writing the full tile would write "
                                   f"{t.extent} elements, past the bound the load respected")
            if t.masked and src_bound != t.bound:
                raise Inconclusive(UNSUPPORTED_OP, f"L{t.site}",
                                   f"store mask bound {t.bound} != the {src_bound} the value was "
                                   f"loaded under for {t.buf}; the loaded and stored regions "
                                   f"would disagree and the difference is neither written nor "
                                   f"proved")
        out.append(t)
    return out


def _admit_block_stride(rng: _IRange, extent: int, dtype: str, site: int) -> tuple:
    """Admit exactly `block * S + 1 * arange(0, extent)` + 0, and return (extent, S).

    Every component is checked because each one changes *which* memory the
    emitter's copy touches:
      * `lane != 1`  -> stride-N or broadcast, not a contiguous run;
      * `const != 0` -> an offset slice;
      * `coef < extent` -> rows that overlap: block `b`'s copy would end inside
        block `b+1`'s region, so writing one row would clobber another;
      * `coef > extent` -> a gapped row (`strided2d`). Admitted only when the gap
        is a whole number of 32 B blocks, because the emitted 2D `DataCopyParams`
        states `lenBurst`/`srcGap`/`dstGap` in 32 B units and a sub-block gap
        would be silently rounded into the copied region;
      * `overflow`   -> i32 wrap that simplification hid.
    """
    if rng.start != 0:
        raise Inconclusive(NON_AFFINE_INDEX, f"L{site}",
                           f"index range starts at {rng.start}, not 0")
    if rng.extent != extent:
        raise Inconclusive(NON_AFFINE_INDEX, f"L{site}",
                           f"tile extent {rng.extent} != buffer extent {extent}")
    if rng.lane != 1:
        what = ("all lanes address one element (a splat broadcast)" if rng.lane == 0
                else f"lane stride {rng.lane}")
        raise Inconclusive(NON_AFFINE_INDEX, f"L{site}",
                           f"lane coefficient {rng.lane} != 1: {what}; only "
                           f"+1*arange(0,{extent}) is the contiguous region the emitted "
                           f"copy touches")
    a = rng.addend
    if a.overflow:
        raise Inconclusive(UNBOUNDED_SCALAR, f"L{site}",
                           f"index expression left the i32 range before simplifying "
                           f"(coefficient {a.coef}, constant {a.const}); the emitted kernel "
                           f"would evaluate it in i32 and wrap")
    if a.const != 0:
        raise Inconclusive(NON_AFFINE_INDEX, f"L{site}",
                           f"index has a non-zero constant term {a.const} (offset slice)")
    if a.coef < extent:
        raise Inconclusive(NON_AFFINE_INDEX, f"L{site}",
                           f"row pitch {a.coef} < tile extent {extent}: consecutive blocks' "
                           f"regions overlap, so lowering one row would write into another")
    if a.coef != extent:
        bits = BITS[dtype]
        if (a.coef * bits) % 256:
            raise Inconclusive(NON_AFFINE_INDEX, f"L{site}",
                               f"row pitch {a.coef} elements is {a.coef * bits // 8} B, not a "
                               f"multiple of 32 B; the emitted DataCopyParams states the gap "
                               f"in 32 B units, so a sub-block gap cannot be expressed exactly")
    return extent, a.coef


def _check_mask_region(mask, rng: _IRange, extent: int, buf_extent: int, dtype: str,
                       site: int) -> None:
    """A mask may only guard the very region the copy it decorates touches.

    `tile.copy` carries the predicate as a separate SSA value, so a mask computed
    for one row could be attached to a copy of another. The bound would then hold
    for a different address range and the emitted `active` length would be
    describing the wrong bytes. The predicate is therefore required to be
    component-identical to the copy's own index range.
    """
    if mask is None:
        return
    r, m = rng, mask.range
    if (r.start, r.extent, r.lane, r.addend) != (m.start, m.extent, m.lane, m.addend):
        raise Inconclusive(UNSUPPORTED_OP, f"L{site}",
                           f"mask predicate is computed over {m.extent} elements with addend "
                           f"({m.addend.coef}, {m.addend.const}) / lane {m.lane}, but the copy "
                           f"it decorates addresses {r.extent} elements with addend "
                           f"({r.addend.coef}, {r.addend.const}) / lane {r.lane}; the bound "
                           f"would describe a different region than the one being copied")
    if extent != buf_extent:
        raise Inconclusive(NON_AFFINE_INDEX, f"L{site}",
                           f"masked copy extent {extent} != buffer extent {buf_extent}")
    if not 0 <= mask.bound:
        raise Inconclusive(UNSUPPORTED_OP, f"L{site}",
                           f"mask bound {mask.bound} is negative; `active = clamp(K - pid*N, ...)` "
                           f"would make the emitted length depend on a value outside the "
                           f"proved domain")


def _set_shape(bufs: dict, bid: str, extent: int, stride: int, site: int) -> None:
    """Record the on-chip view shape a gapped (2D) copy needs.

    A gapped row is copied with a 2D descriptor (`nBurst=1, lenBurst=extent`), so
    cake_ir's S4 check compares the copy's live view against the declared buffer
    shape. Declaring `(1, extent)` rather than `(extent,)` is the same bytes
    viewed as one row — a rank change, not an aliasing change — and it is what the
    emitted `DataCopyParams{1, ...}` means.
    """
    b = bufs[bid]
    if b.extent != extent:
        raise Inconclusive(NON_AFFINE_INDEX, f"L{site}",
                           f"buffer {bid} holds {b.extent} elements but the copy moves {extent}")
    want = (1, extent) if stride != extent else (extent,)
    if b.shape and b.shape != want and _elems(b.shape) == _elems(want):
        bufs[bid] = dataclasses.replace(b, shape=want)


def _check_grid(prm: Param, cols: int, site: int) -> None:
    """The param must be addressable as `grid` rows of `cols` columns."""
    if not isinstance(cols, int) or cols < 1:
        raise Inconclusive(UNBOUNDED_SCALAR, f"L{site}", f"non-static tile width {cols!r}")
