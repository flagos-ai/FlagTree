# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Closed-form local-window planning from compiler-exported address expressions.

Only integer shape/PID/address expressions are evaluated on the host. Tensor
values never enter the planner. Program/loop domains and access sets remain
symbolic. Both dies borrow native storage or prepare proven windows directly
from logical roots. Compact strided stores are copied back from owned windows,
preserving holes and aliases. Unsupported proofs retain the original full-buffer
bridge; immutable roots use their separate replica cache.

Planning separates exact element footprints from their enclosing allocation
windows: alias/dependency checks and owned write-back use exact sets, while an
input copy may include gaps inside the window. The supported symbolic proof does
not enumerate program IDs or loop iterations; static tensor lanes are still
evaluated. Construction plans without allocation, entry establishes ready data
and binds pointers/origins, and exit completes exact writes before releasing
storage. No operator-specific placement logic or tensor-value inspection is used.

Storage identity alone does not establish a common pointer origin. Independent
aliases (for example detached tails without _base) are rebased to a complete
dense root using verified storage-byte offsets and pointer differences. The
same coordinates drive dependency checks, windows, origins, replicas and writes.
Normalized groups are installed only after all local proofs succeed; otherwise
the shared bridge retains the original argument descriptors and pointers.
"""

import json
import math
import operator
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from itertools import product, zip_longest

from .access_regions import (
    Affine,
    Condition,
    Footprint,
    UnsupportedLocalAccess,
    bounds,
    count,
    restrict,
    scalar,
    span,
    symbol,
)
from .buffer_bridge import AutoBufferPlan, BoundPointer
from .eager import canonical_grid, validate_registered_writes


def local_signature(signature):
    """Append (die1 pointer, origin0, origin1) before the launcher adds grid."""
    result = dict(signature)
    next_index = max(signature, default=-1) + 1
    for ty in signature.values():
        if ty.startswith("*"):
            for extra in (ty, "i64", "i64"):
                result[next_index] = extra
                next_index += 1
    return result


@dataclass(frozen=True)
class _Value:
    """Static tensor lanes of integer or affine values, in row-major order."""

    shape: tuple
    flat: tuple

    def item(self):
        if self.shape:
            raise UnsupportedLocalAccess("non-scalar address expression")
        return self.flat[0]


def _broadcast(value, shape):
    if len(value.shape) > len(shape):
        raise UnsupportedLocalAccess("address expression broadcast mismatch")
    padded = (1, ) * (len(shape) - len(value.shape)) + value.shape
    if any(a != b and a != 1 for a, b in zip(padded, shape)):
        raise UnsupportedLocalAccess("address expression broadcast mismatch")
    if value.shape == shape:
        return value.flat
    strides = [math.prod(padded[i + 1:]) if n != 1 else 0 for i, n in enumerate(padded)]
    return tuple(value.flat[sum(i * s for i, s in zip(index, strides))] for index in product(*(range(n)
                                                                                               for n in shape)))


def _elementwise(function, shape, *values):
    inferred = []
    for dims in zip_longest(*(reversed(v.shape) for v in values), fillvalue=1):
        nonunit = set(dims) - {1}
        if len(nonunit) > 1:
            raise UnsupportedLocalAccess("address expression broadcast mismatch")
        inferred.append(next(iter(nonunit), 1))
    if tuple(reversed(inferred)) != shape:
        raise UnsupportedLocalAccess("address expression shape mismatch")
    return _Value(shape, tuple(map(function, *(_broadcast(v, shape) for v in values))))


def _signed_quotient(a, b):
    if b == 0:
        raise UnsupportedLocalAccess("zero divisor in address expression")
    # MLIR truncates toward zero; Python // rounds negative quotients down.
    magnitude = abs(a) // abs(b)
    return -magnitude if (a < 0) != (b < 0) else magnitude


_BINARY = {
    "arith.addi": operator.add,
    "arith.subi": operator.sub,
    "arith.muli": operator.mul,
    "arith.andi": operator.and_,
    "arith.ori": operator.or_,
    "arith.minsi": min,
    "arith.maxsi": max,
}
_COMPARISONS = {
    "eq": operator.eq,
    "ne": operator.ne,
    "slt": operator.lt,
    "sle": operator.le,
    "sgt": operator.gt,
    "sge": operator.ge,
    "ult": operator.lt,
    "ule": operator.le,
    "ugt": operator.gt,
    "uge": operator.ge,
}


def _transpose(value, order, shape):
    if sorted(order) != list(range(len(value.shape))) or tuple(value.shape[i] for i in order) != shape:
        raise UnsupportedLocalAccess("invalid transpose order or shape")
    strides = [math.prod(value.shape[i + 1:]) for i in order]
    indices = product(*(range(n) for n in shape))
    return _Value(shape, tuple(value.flat[sum(i * s for i, s in zip(index, strides))] for index in indices))


def _transform(node, shape, args):
    value = args[0]
    if node["op"] in ("tt.splat", "tt.broadcast"):
        return _Value(shape, _broadcast(value, shape))
    if node["op"] == "tt.expand_dims":
        axis = node["axis"]
        if not -len(value.shape) - 1 <= axis <= len(value.shape):
            raise UnsupportedLocalAccess("invalid expand-dims axis")
        axis %= len(value.shape) + 1
        return _Value(value.shape[:axis] + (1, ) + value.shape[axis:], value.flat)
    if node["op"] == "tt.reshape":
        return _Value(shape, value.flat)
    return _transpose(value, node["order"], shape)


def _select(condition, left, right):
    if not isinstance(condition, int):
        raise UnsupportedLocalAccess("non-affine address selection")
    return left if condition else right


def _binary(function, left, right, domain):
    if function in (operator.and_, operator.or_):
        if isinstance(left, Affine) or isinstance(right, Affine):
            raise UnsupportedLocalAccess("non-affine bitwise address expression")
        return function(left, right)
    if not isinstance(left, (int, Affine)) or not isinstance(right, (int, Affine)):
        raise UnsupportedLocalAccess("non-affine address arithmetic")
    if function in (min, max):
        low, high = bounds(left - right, domain)
        if high <= 0:
            return left if function is min else right
        if low >= 0:
            return right if function is min else left
        raise UnsupportedLocalAccess("piecewise affine minimum/maximum")
    return function(left, right)


def _divide(op, shape, args):
    if any(not isinstance(v, int) for arg in args for v in arg.flat):
        raise UnsupportedLocalAccess("non-affine integer division")
    if any(v == 0 for v in args[1].flat):
        raise UnsupportedLocalAccess("zero divisor in address expression")
    function = _signed_quotient if op == "arith.divsi" else lambda a, b: a - _signed_quotient(a, b) * b
    return _elementwise(function, shape, *args)


class _Evaluator:
    """Evaluate static lanes and affine program/loop expressions without enumeration."""

    def __init__(self, graph, arguments, grid):
        if not graph.get("supported"):
            raise UnsupportedLocalAccess(graph.get("reason", "missing access graph"))
        self.nodes = graph["nodes"]
        self.arguments = arguments
        self.grid = grid
        self.domain = {}

    def _leaf(self, node, shape, pid, induction):
        op = node["op"]
        if op == "arg":
            try:
                return _Value((), (operator.index(self.arguments[node["index"]]), ))
            except TypeError as error:
                raise UnsupportedLocalAccess("non-integer scalar dependency") from error
        if op == "const":
            return _Value(shape, (node["value"], ) * math.prod(shape))
        if op == "pid":
            return _Value((), (pid[node["axis"]], ))
        if op == "grid":
            return _Value((), (self.grid[node["axis"]], ))
        if op == "iv":
            return _Value((), (induction[node["index"]], ))
        count = max(0, node["end"] - node["start"])
        if shape != (count, ):
            raise UnsupportedLocalAccess("address expression shape mismatch")
        return _Value(shape, tuple(range(node["start"], node["end"])))

    def _compare(self, node, shape, args):
        predicate = node["predicate"]
        if predicate not in _COMPARISONS:
            raise UnsupportedLocalAccess("unsupported integer predicate: " + predicate)
        if any(not isinstance(v, (int, Affine)) for arg in args for v in arg.flat):
            raise UnsupportedLocalAccess("non-affine comparison")
        if predicate.startswith("u") and any(bounds(v, self.domain)[0] < 0 for arg in args for v in arg.flat):
            raise UnsupportedLocalAccess("unsigned comparison of negative values")
        if predicate.startswith("s") and self.nodes[node["args"][0]]["bits"] == 1:
            # Signless i1 true is -1 in a signed comparison, not +1.
            args = [_Value(arg.shape, tuple(-v for v in arg.flat)) for arg in args]

        def compare(left, right):
            if isinstance(left, int) and isinstance(right, int):
                return _COMPARISONS[predicate](left, right)
            if not isinstance(left, (int, Affine)) or not isinstance(right, (int, Affine)):
                raise UnsupportedLocalAccess("non-affine comparison")
            kind = predicate[1:] if predicate.startswith(("s", "u")) else predicate
            return Condition(((left - right, kind), ))

        return _elementwise(compare, shape, *args)

    def _cast(self, node, shape, args):
        if any(not isinstance(v, (int, Affine)) for v in args[0].flat):
            raise UnsupportedLocalAccess("non-affine address cast")
        if node["op"] == "arith.extui" and any(bounds(v, self.domain)[0] < 0 for v in args[0].flat):
            raise UnsupportedLocalAccess("unsigned extension of negative values")
        if node["op"] == "arith.extsi" and self.nodes[node["args"][0]]["bits"] == 1:
            return _elementwise(operator.neg, shape, *args)
        # A truncation requiring wraparound fails the result-range check below.
        return args[0]

    def _calculate(self, node, shape, args, pid, induction):
        op = node["op"]
        if op in ("arg", "const", "pid", "grid", "iv", "tt.make_range"):
            return self._leaf(node, shape, pid, induction)
        if op in ("tt.splat", "tt.broadcast", "tt.expand_dims", "tt.reshape", "tt.trans"):
            return _transform(node, shape, args)
        if op in _BINARY:
            function = _BINARY[op]
            if node["bits"] == 1 and op in ("arith.minsi", "arith.maxsi"):
                function = max if op == "arith.minsi" else min
            return _elementwise(lambda a, b: _binary(function, a, b, self.domain), shape, *args)
        if op in ("arith.divsi", "arith.remsi"):
            return _divide(op, shape, args)
        if op == "arith.cmpi":
            return self._compare(node, shape, args)
        if op == "arith.select":
            return _elementwise(_select, shape, *args)
        if op in ("arith.extsi", "arith.extui", "arith.trunci"):
            return self._cast(node, shape, args)
        raise UnsupportedLocalAccess("unsupported access expression: " + op)

    def _evaluate_node(self, node, args, pid, induction):
        shape, bits = tuple(node["shape"]), node["bits"]
        if any(n < 0 for n in shape) or not 1 <= bits <= 64:
            raise UnsupportedLocalAccess("invalid address expression type")
        value = self._calculate(node, shape, args, pid, induction)
        if value.shape != shape or len(value.flat) != math.prod(shape):
            raise UnsupportedLocalAccess("address expression shape mismatch")
        low, high = (0, 1) if bits == 1 else (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
        if any(bounds(v, self.domain)[0] < low or bounds(v, self.domain)[1] > high for v in value.flat):
            raise UnsupportedLocalAccess("integer overflow in address expression")
        return value

    def evaluate(self, index, pid, induction, cache):
        pending = [index]
        while pending:
            current = pending[-1]
            if current in cache:
                pending.pop()
                continue
            if not 0 <= current < len(self.nodes):
                raise UnsupportedLocalAccess("invalid access expression")
            node = self.nodes[current]
            references = node.get("args", ())
            if any(not 0 <= arg < current for arg in references):
                raise UnsupportedLocalAccess("access graph must be an ordered acyclic graph")
            missing = [arg for arg in references if arg not in cache]
            if missing:
                pending.extend(missing)
                continue
            cache[current] = self._evaluate_node(node, [cache[arg] for arg in references], pid, induction)
            pending.pop()
        return cache[index]


def _program_boxes(dimensions, begin, end):
    """Cover a linear PID range with a few disjoint boxes (at most three axes)."""
    if begin >= end:
        return
    if len(dimensions) == 1:
        yield (range(begin, end), )
        return
    plane = math.prod(dimensions[:-1])
    first, last = begin // plane, (end - 1) // plane
    if first == last:
        for box in _program_boxes(dimensions[:-1], begin % plane, (end - 1) % plane + 1):
            yield (*box, range(first, first + 1))
        return
    if begin % plane:
        for box in _program_boxes(dimensions[:-1], begin % plane, plane):
            yield (*box, range(first, first + 1))
        first += 1
    full_end = end // plane
    if first < full_end:
        yield (*(range(n) for n in dimensions[:-1]), range(first, full_end))
    if end % plane:
        for box in _program_boxes(dimensions[:-1], 0, end % plane):
            yield (*box, range(last, last + 1))


def _context_binding(evaluator, contexts, pid, domain):
    """Restrict rectangular domains; loops add a symbolic IV instead of iterating."""
    induction = {}
    for context in contexts:
        evaluator.domain = domain
        cache = {}

        def value(index):
            return evaluator.evaluate(index, pid, induction, cache).item()

        if context["kind"] == "if":
            domain = restrict(value(context["condition"]), domain, context["then"])
            if domain is None:
                return None
        elif context["kind"] == "for":
            begin, end, step = (scalar(value(context[k]), domain) for k in ("lower", "upper", "step"))
            if step <= 0:
                raise UnsupportedLocalAccess("non-positive loop step")
            if begin >= end:
                return None
            key = ("iv", context["id"])
            domain = {**domain, key: range(begin, end, step)}
            induction = {**induction, context["id"]: symbol(key, domain)}
        else:
            raise UnsupportedLocalAccess("unsupported memory control flow")
    return domain, induction


def _affine_lane_coefficients(offsets):
    """Return ``(base, coeffs)`` if ``offsets`` is exact-affine in static lane axes, else None."""
    shape = offsets.shape
    flat = offsets.flat
    if not shape or len(flat) <= 1:
        return None
    base = flat[0]
    if not isinstance(base, (int, Affine)):
        return None
    base_const = base.constant if isinstance(base, Affine) else base
    base_terms = base.terms if isinstance(base, Affine) else ()
    rank = len(shape)
    axis_strides = [math.prod(shape[a + 1:]) for a in range(rank)]
    coeffs = []
    for axis, dim in enumerate(shape):
        if dim <= 1:
            coeffs.append(0)
            continue
        neighbor = flat[axis_strides[axis]]
        if isinstance(neighbor, Affine):
            if neighbor.terms != base_terms:
                return None
            coeffs.append(neighbor.constant - base_const)
        elif isinstance(neighbor, int) and not base_terms:
            coeffs.append(neighbor - base_const)
        else:
            return None
    # Verify every lane matches base + sum(coeff[a] * coord[a]) exactly.
    for idx, value in enumerate(flat):
        rem = idx
        delta = 0
        for axis in range(rank):
            stride = axis_strides[axis]
            coord, rem = divmod(rem, stride)
            delta += coord * coeffs[axis]
        if base_terms:
            if not isinstance(value, Affine) or value.terms != base_terms or value.constant != base_const + delta:
                return None
        else:
            if not isinstance(value, int) or value != base_const + delta:
                return None
    return base, tuple(coeffs)


def _domain_key(domain):
    return tuple(sorted((k, (v.start, count(v), v.step)) for k, v in domain.items()))


def _try_folded_lane_regions(offsets, masks, domain):
    """Fold affine static tensor lanes into the symbolic domain for exact Span proofs.

    Returns a list of exact Spans when every lane group forms a rectangular box
    admitting closed-form Spans, or ``None`` to fall back to per-lane evaluation.
    """
    folded = _affine_lane_coefficients(offsets)
    if folded is None:
        return None
    base, coeffs = folded
    shape = offsets.shape
    rank = len(shape)
    axis_strides = [math.prod(shape[a + 1:]) for a in range(rank)]

    # Fast path when all lanes share an identical mask object/value.
    first_mask = masks[0]
    uniform_mask = all(m == first_mask for m in masks)
    if uniform_mask:
        selected = restrict(first_mask, domain)
        if selected is None:
            return []
        terms = dict(base.terms) if isinstance(base, Affine) else {}
        base_const = base.constant if isinstance(base, Affine) else base
        ext_domain = dict(selected)
        for axis, (dim, coeff) in enumerate(zip(shape, coeffs)):
            if dim > 1 and coeff != 0:
                key = ("lane", axis)
                ext_domain[key] = range(0, dim)
                terms[key] = coeff
        expr = Affine(base_const, tuple(sorted(terms.items()))) if terms else base_const
        try:
            return [span(expr, ext_domain)]
        except UnsupportedLocalAccess:
            return None

    # General path: group active lanes by their exact restricted domain.
    groups = {}
    for idx, mask in enumerate(masks):
        selected = restrict(mask, domain)
        if selected is None:
            continue
        rem = idx
        coords = []
        for axis in range(rank):
            coord, rem = divmod(rem, axis_strides[axis])
            coords.append(coord)
        key = _domain_key(selected)
        entry = groups.get(key)
        if entry is None:
            groups[key] = [selected, [tuple(coords)]]
        else:
            entry[1].append(tuple(coords))

    if not groups:
        return []

    base_terms = dict(base.terms) if isinstance(base, Affine) else {}
    base_const = base.constant if isinstance(base, Affine) else base
    regions = []

    def _emit_box(sel_domain, coords):
        lows = [min(c[a] for c in coords) for a in range(rank)]
        highs = [max(c[a] for c in coords) for a in range(rank)]
        expected = math.prod(hi - lo + 1 for lo, hi in zip(lows, highs))
        if len(coords) != expected:
            return False
        terms = dict(base_terms)
        const = base_const
        ext_domain = dict(sel_domain)
        for axis, (lo, hi, coeff) in enumerate(zip(lows, highs, coeffs)):
            if coeff == 0:
                continue
            if lo == hi:
                const += lo * coeff
            else:
                key = ("lane", axis)
                ext_domain[key] = range(lo, hi + 1)
                terms[key] = coeff
        expr = Affine(const, tuple(sorted(terms.items()))) if terms else const
        try:
            regions.append(span(expr, ext_domain))
            return True
        except UnsupportedLocalAccess:
            return False

    # If a partially-masked tail splits a single axis (e.g. rm < M on the last tile),
    # decompose into disjoint full interior domain + tail point so each piece is dense.
    if len(groups) == 2:
        (sel_a, coords_a), (sel_b, coords_b) = groups.values()
        if _emit_box(sel_a, coords_a) and _emit_box(sel_b, coords_b):
            return regions
        regions.clear()
        # Try peeling the common sub-domain (interior tiles) from the superset domain.
        diff_keys = [k for k in sel_a if sel_a[k] != sel_b.get(k)]
        if len(diff_keys) == 1:
            dk = diff_keys[0]
            ra, rb = sel_a[dk], sel_b[dk]
            # Identify wider vs narrower range on the single differing axis.
            len_a, len_b = count(ra), count(rb)
            if ra.step == rb.step and ra.start == rb.start and len_a != len_b:
                if len_a > len_b:
                    wide_sel, wide_coords, narrow_sel, narrow_coords = sel_a, coords_a, sel_b, coords_b
                    narrow_len = len_b
                else:
                    wide_sel, wide_coords, narrow_sel, narrow_coords = sel_b, coords_b, sel_a, coords_a
                    narrow_len = len_a
                tail_start = narrow_sel[dk].start + narrow_len * narrow_sel[dk].step
                tail_range = range(tail_start, wide_sel[dk].stop, wide_sel[dk].step)
                if count(tail_range) > 0:
                    tail_sel = {**wide_sel, dk: tail_range}
                    if (_emit_box(narrow_sel, wide_coords + narrow_coords) and _emit_box(tail_sel, wide_coords)):
                        return regions
                    regions.clear()
        return None

    for sel_domain, coords in groups.values():
        if not _emit_box(sel_domain, coords):
            return None
    return regions


def _selected_offsets(evaluator, access, pid, domain, induction):
    evaluator.domain = domain
    cache = {}
    offsets = evaluator.evaluate(access["offset"], pid, induction, cache)
    if access["mask"] >= 0:
        mask = evaluator.evaluate(access["mask"], pid, induction, cache)
        masks = _broadcast(mask, offsets.shape)
    else:
        masks = (True, ) * len(offsets.flat)
    folded = _try_folded_lane_regions(offsets, masks, domain)
    if folded is not None:
        return Footprint(folded).compact(transpose=False)
    regions = []
    for offset, mask in zip(offsets.flat, masks):
        selected = restrict(mask, domain)
        if selected is not None:
            regions.append(span(offset, selected))
    return Footprint(regions).compact(transpose=False)


def _box_footprints(evaluator, accesses, box, result):
    domain = {("pid", axis): values for axis, values in enumerate(box)}
    pid = tuple(symbol(("pid", axis), domain) for axis in range(3))
    for access in accesses:
        if not 0 <= access["argument"] < len(result):
            raise ValueError("EVAS access graph argument is outside the signature")
        context = _context_binding(evaluator, access["contexts"], pid, domain)
        if context is not None:
            narrowed, induction = context
            target = result[access["argument"]]["write" if access["write"] else "read"]
            target.update(_selected_offsets(evaluator, access, pid, narrowed, induction))


# Bounded LRU cache for closed-form host footprint proofs. Pointer tensor
# arguments are excluded from the key so repeated launches over different
# allocations with identical geometry, scalar parameters and grid reuse the
# symbolic proof without re-evaluating static tensor lanes in Python.
# Negative proofs (UnsupportedLocalAccess) are cached separately so repeated
# shared-fallback launches raise the identical diagnostic in O(1) without
# re-running the symbolic evaluator or polluting the positive cache budget.
_FOOTPRINT_CACHE = OrderedDict()
_NEGATIVE_FOOTPRINT_CACHE = OrderedDict()
_IMMUTABLE_GRAPH_META = OrderedDict()
_FOOTPRINT_CACHE_LOCK = threading.Lock()
_FOOTPRINT_CACHE_MAX = 2048
_NEGATIVE_FOOTPRINT_CACHE_MAX = 2048
_IMMUTABLE_GRAPH_META_MAX = 2048


def _clone_footprints(footprints):
    """Return fresh Footprint objects so caller compaction/updates stay isolated."""
    return [[{"read": Footprint(access["read"].spans), "write": Footprint(access["write"].spans)}
             for access in die]
            for die in footprints]


def precompute_graph_cache_meta(graph):
    """Precompute canonical (graph_key, arg_indices) once for an immutable graph."""
    if not isinstance(graph, dict) or not graph.get("supported"):
        return None
    nodes = graph.get("nodes")
    if not isinstance(nodes, (list, tuple)):
        return None
    arg_indices = tuple(
        sorted({
            node["index"]
            for node in nodes
            if isinstance(node, dict) and node.get("op") == "arg" and isinstance(node.get("index"), int)
        }))
    try:
        graph_key = json.dumps(graph, sort_keys=True, separators=(",", ":"))
    except TypeError:
        return None
    return (graph_key, arg_indices)


def register_immutable_graph(graph):
    """Cache serialized key/arg_indices for a compiler-owned immutable graph dict."""
    if not isinstance(graph, dict) or not graph.get("supported"):
        return None
    gid = id(graph)
    with _FOOTPRINT_CACHE_LOCK:
        entry = _IMMUTABLE_GRAPH_META.get(gid)
        if entry is not None and entry[0] is graph:
            _IMMUTABLE_GRAPH_META.move_to_end(gid)
            return entry[1]
    meta = precompute_graph_cache_meta(graph)
    if meta is not None:
        with _FOOTPRINT_CACHE_LOCK:
            _IMMUTABLE_GRAPH_META[gid] = (graph, meta)
            _IMMUTABLE_GRAPH_META.move_to_end(gid)
            while len(_IMMUTABLE_GRAPH_META) > _IMMUTABLE_GRAPH_META_MAX:
                _IMMUTABLE_GRAPH_META.popitem(last=False)
    return meta


def _footprint_cache_key(graph, arguments, grid):
    """Build a pointer-independent cache key, or None if uncacheable/invalid.

    Only scalar arguments actually referenced by ``arg`` nodes enter the key.
    Unsupported graphs or non-integer scalar arguments bypass the cache so
    ``_Evaluator`` raises the exact same diagnostic on every call.
    """
    graph_meta = None
    if isinstance(graph, dict):
        gid = id(graph)
        with _FOOTPRINT_CACHE_LOCK:
            entry = _IMMUTABLE_GRAPH_META.get(gid)
            if entry is not None and entry[0] is graph:
                graph_meta = entry[1]
    if graph_meta is None:
        graph_meta = precompute_graph_cache_meta(graph)
        if graph_meta is None:
            return None
    graph_key, arg_indices = graph_meta
    scalar_values = []
    n_args = len(arguments)
    for index in arg_indices:
        if not 0 <= index < n_args:
            return None
        try:
            scalar_values.append(operator.index(arguments[index]))
        except TypeError:
            return None
    return (graph_key, n_args, tuple(scalar_values), grid)


def access_footprints(graph, arguments, grid):
    """Return result[die][argument] with read/write Footprint objects.

    Offsets are relative to each pointer argument, in elements. Runtime scalar
    arguments and grid specialize the exported address DAG; tensors are not read.
    Linear PID ranges are covered by boxes, loop IVs remain symbolic and masks
    narrow each static lane's domain before forming its exact progression.

    UnsupportedLocalAccess requests the shared-buffer path for a graph outside
    this representation. Alias, root bounds and cross-die dependencies are
    checked later, after view offsets have been translated to their common root.
    """
    grid = canonical_grid(grid)
    cache_key = _footprint_cache_key(graph, arguments, grid)
    if cache_key is not None:
        with _FOOTPRINT_CACHE_LOCK:
            cached = _FOOTPRINT_CACHE.get(cache_key)
            if cached is not None:
                _FOOTPRINT_CACHE.move_to_end(cache_key)
                return _clone_footprints(cached)
            neg_reason = _NEGATIVE_FOOTPRINT_CACHE.get(cache_key)
            if neg_reason is not None:
                _NEGATIVE_FOOTPRINT_CACHE.move_to_end(cache_key)
                raise UnsupportedLocalAccess(neg_reason)
    total = math.prod(grid)
    try:
        evaluator = _Evaluator(graph, arguments, grid)
        result = [[{"read": Footprint(), "write": Footprint()} for _ in arguments] for _ in range(2)]
        if not graph["accesses"]:
            return result
        split = (total + 1) // 2
        for die, (begin, end) in enumerate(((0, split), (split, total))):
            for box in _program_boxes(grid, begin, end):
                _box_footprints(evaluator, graph["accesses"], box, result[die])
            for access in result[die]:
                access["read"].compact()
                access["write"].compact()
    except UnsupportedLocalAccess as error:
        if cache_key is not None:
            reason = str(error)
            with _FOOTPRINT_CACHE_LOCK:
                _NEGATIVE_FOOTPRINT_CACHE[cache_key] = reason
                _NEGATIVE_FOOTPRINT_CACHE.move_to_end(cache_key)
                while len(_NEGATIVE_FOOTPRINT_CACHE) > _NEGATIVE_FOOTPRINT_CACHE_MAX:
                    _NEGATIVE_FOOTPRINT_CACHE.popitem(last=False)
        raise
    if cache_key is not None:
        stored = _clone_footprints(result)
        with _FOOTPRINT_CACHE_LOCK:
            _FOOTPRINT_CACHE[cache_key] = stored
            _FOOTPRINT_CACHE.move_to_end(cache_key)
            while len(_FOOTPRINT_CACHE) > _FOOTPRINT_CACHE_MAX:
                _FOOTPRINT_CACHE.popitem(last=False)
    return result


_quarantined = []


def recover_local_temporaries():
    """Release failed local plans only after completion; never retry write-back."""
    for plan in list(_quarantined):
        plan.normal.runtime.synchronize(plan.normal.device)
        plan._release_local()
        _quarantined.remove(plan)


def _is_local_root(descriptor):
    if descriptor.detached_view:
        return False
    root = descriptor.root
    return (root.is_contiguous() and root.storage_offset() == 0
            and root.numel() * root.element_size() == descriptor.root_bytes)


def _unwindowable_broadcast(descriptor):
    """A stride-0 view of a singleton split allocation needs special handling.

    Singleton split storage has no two-shard unzip (``_allocation_shards`` keeps a
    single piece), so a window that reaches die 1 cannot be copied from a
    per-die physical piece. Ordinary sharded roots keep two pieces and their
    proven local windows.
    """
    return (descriptor.materialize and len(descriptor.pieces) < 2
            and any(size > 1 and stride == 0 for size, stride in zip(descriptor.shape, descriptor.strides)))


def _rebase_view(view, descriptor):
    """Rebase one alias; physical identity was already checked by storage grouping.

    offset_bytes is relative to view.root, not the group's root. Require the
    roots' storage offsets, pointers and described extents to agree before
    translating it. Keep tensor/shape/strides and physical allocation metadata.
    """
    if view.root is descriptor.root:
        return view
    shift = (int(view.root.storage_offset()) * view.root.element_size() -
             int(descriptor.root.storage_offset()) * descriptor.root.element_size())
    if (int(view.root.data_ptr()) != int(descriptor.root.data_ptr()) + shift
            or not 0 <= shift <= shift + view.root_bytes <= descriptor.root_bytes):
        raise UnsupportedLocalAccess("local aliases lack a verifiable common root offset")
    return replace(view, root=descriptor.root, offset_bytes=shift + view.offset_bytes, root_bytes=descriptor.root_bytes)


def _local_group(group):
    """Build a normalized copy without changing the shared fallback's groups."""
    # A detached tail may precede the complete allocation in argument order.
    descriptor = next((view for _, view in group["positions"] if _is_local_root(view)), group["descriptor"])
    return dict(group, descriptor=descriptor,
                positions=[(position, _rebase_view(view, descriptor)) for position, view in group["positions"]])


def _validate_root(descriptor, previous):
    if not _is_local_root(descriptor):
        raise UnsupportedLocalAccess("local windows need a dense zero-offset logical root")
    for other in previous:
        if any(
                max(a, c) < min(b, d)
                for a, b in descriptor.physical_ranges
                for c, d in other["descriptor"].physical_ranges):
            raise UnsupportedLocalAccess("local windows require unambiguous alias groups")


def _group_footprints(group, graph, footprints):
    """Translate view-relative offsets into one common root before checking aliases."""
    root = group["descriptor"].root
    positions = group["positions"]
    if len(positions) == 1:
        position, view = positions[0]
        if graph["element_bytes"][position] != view.itemsize:
            raise UnsupportedLocalAccess("pointer element size disagrees with tensor dtype")
        if view.dtype != root.dtype or view.itemsize != root.element_size():
            raise UnsupportedLocalAccess("mixed-dtype aliases need a byte-level access proof")
        if view.offset_bytes % view.itemsize:
            raise UnsupportedLocalAccess("unaligned view offset")
        base = view.offset_bytes // view.itemsize
        if base == 0:
            return [{"read": footprints[die][position]["read"], "write": footprints[die][position]["write"]}
                    for die in range(2)]
        return [{
            "read": footprints[die][position]["read"].shifted(base),
            "write": footprints[die][position]["write"].shifted(base),
        } for die in range(2)]
    merged = [{"read": Footprint(), "write": Footprint()} for _ in range(2)]
    for position, view in positions:
        if graph["element_bytes"][position] != view.itemsize:
            raise UnsupportedLocalAccess("pointer element size disagrees with tensor dtype")
        if view.dtype != root.dtype or view.itemsize != root.element_size():
            raise UnsupportedLocalAccess("mixed-dtype aliases need a byte-level access proof")
        if view.offset_bytes % view.itemsize:
            raise UnsupportedLocalAccess("unaligned view offset")
        base = view.offset_bytes // view.itemsize
        for die in range(2):
            for role in ("read", "write"):
                merged[die][role].update(footprints[die][position][role].shifted(base))
    for access in merged:
        access["read"].compact()
        access["write"].compact()
    return merged


def _validate_dependencies(merged, elements):
    for die in range(2):
        used = merged[die]["read"] | merged[die]["write"]
        if used and (used.bounds[0] < 0 or used.bounds[1] > elements):
            raise ValueError("EVAS access lies outside the logical root")
        if merged[die]["write"].intersects(merged[1 - die]["read"] | merged[1 - die]["write"]):
            raise ValueError("EVAS local plan has a cross-die read/write dependence")


class LocalBufferPlan:
    """Bind proven windows on both dies, with a full-buffer shared fallback.

    Construction only validates and plans. Entry borrows native windows or copies
    required reads directly to their consumer die; proven write-only windows need
    no pre-copy. Exit writes back only proven stores from owned windows. Registered
    immutable roots retain their separate full-replica cache and budget.

    One contiguous window encloses each root/die's exact read/write footprints.
    Its holes are not stores and must survive write-back. Unrepresentable proofs
    select the shared bridge; proven bounds/effect/dependency violations raise
    before allocation. local_report describes windows and owned/borrowed payload
    bytes, not actual SDK transfer volume. Completion failures retain the plan's
    storage and references until recovery establishes safe release.
    """

    def __init__(self, signature, arguments, contract, graph, grid, runtime=None):
        self.signature = signature
        self.arguments = tuple(arguments)
        self.normal = AutoBufferPlan(signature, arguments, contract, runtime=runtime)
        self.read_groups = []
        self.local_temporaries = []
        self.windows = []
        self.bindings = list(arguments)
        self._active = False
        self._input_synchronized = False
        self._kernel_synchronized = False
        self._writeback_copied = False
        self.local_report = {"mode": "shared", "reason": "", "prepared_arguments": []}
        self._reset_report()
        dimensions = canonical_grid(grid)
        total = math.prod(dimensions)
        self.local_report["program_ranges"] = [[0, (total + 1) // 2], [(total + 1) // 2, total]]
        try:
            self._plan(graph, dimensions)
        except UnsupportedLocalAccess as error:
            self.windows.clear()
            self.read_groups.clear()
            self.local_report["reason"] = str(error)

    @property
    def temporaries(self):
        # Shared-path allocations retain their original bridge diagnostic.
        return self.normal.temporaries

    def _reset_report(self):
        self.local_report.update(windows=[], die0_bytes=0, die1_bytes=0, borrowed_die0_bytes=0, borrowed_die1_bytes=0)

    def _validate_effects(self, footprints):
        """A graph/effects disagreement must not authorize caching or skip a store."""
        for die in footprints:
            for role, access in zip(self.normal.roles, die):
                if access["read"] and "r" not in role:
                    raise ValueError("EVAS local reads disagree with argument access roles")
                if access["write"] and "w" not in role:
                    raise ValueError("EVAS local writes disagree with argument access roles")

    def _plan_group(self, group, merged):
        # Any alias position may carry stride-0 geometry, not just the group descriptor.
        # 82c makes die-0 singleton windows safe without flattening or unzip.
        # Keep the fallback for writes and whenever die 1 would need the same
        # singleton broadcast allocation. A stride-0 write has aliased logical
        # destinations, and there is still no physical die-1 piece to copy.
        if (any(_unwindowable_broadcast(view) for _, view in group["positions"])
                and (group["write"] or merged[1]["read"] or merged[1]["write"])):
            raise UnsupportedLocalAccess(
                "local windows cannot prove singleton broadcast access is read-only and die-0 local")
        _validate_dependencies(merged, group["descriptor"].root.numel())
        if not group["write"]:
            dies = tuple(die for die in (0, 1) if merged[die]["read"])
            if dies:
                self.read_groups.append((group, dies))
        for die, access in enumerate(merged):
            used = access["read"] | access["write"]
            if not used:
                continue
            segments = access["write"].spans
            begin, end = used.bounds
            self.windows.append(
                dict(group=group, die=die, begin=begin, end=end, segments=segments, read=bool(access["read"])))

    def _plan(self, graph, grid):
        if self.normal.roles is None:
            raise UnsupportedLocalAccess("local windows require verified access roles")
        if any(
                ty.startswith("*") and role != "none" and getattr(getattr(value, "device", None), "type", None) == "cpu"
                for ty, value, role in zip(self.signature.values(), self.arguments, self.normal.roles)):
            raise UnsupportedLocalAccess("CPU arguments require shared-buffer staging")
        for position, (ty, value) in enumerate(zip(self.signature.values(), self.arguments)):
            if (ty.startswith("*") and self.normal.roles[position] != "none"
                    and (value is None or isinstance(value, int))):
                raise UnsupportedLocalAccess("raw or null pointer lacks a local allocation descriptor")
        footprints = access_footprints(graph, self.arguments, grid)
        self._validate_effects(footprints)
        if not self.normal.descriptors:
            raise UnsupportedLocalAccess("local windows require tensor descriptors")
        groups = [_local_group(group) for group in self.normal.groups.values()]
        for i, group in enumerate(groups):
            _validate_root(group["descriptor"], groups[:i])
            self._plan_group(group, _group_footprints(group, graph, footprints))
        # Commit normalized copies only after every proof succeeds. Shared-path
        # fallback must retain the original descriptors and pointer bindings.
        self.normal.groups = {group["descriptor"].storage_key: group for group in groups}
        self.local_report["mode"] = "local"

    def _bind_arguments(self, by_die):
        """Keep die 0 in the original slots; append each pointer's die1/origin0/origin1."""
        self.bindings = list(self.normal.bindings)
        extra = []
        for position, ty in enumerate(self.signature.values()):
            if not ty.startswith("*"):
                continue
            original = (self.bindings[position], 0)
            left = by_die[0].get(position, by_die[1].get(position, original))
            right = by_die[1].get(position, left)
            self.bindings[position] = left[0]
            extra.extend((right[0], left[1], right[1]))
        self.bindings.extend(extra)

    def _bind_local(self):
        by_die = ({}, {})
        for window in self.windows:
            if "prepared" in window["group"]:
                continue
            pointer = int(window["temporary"].data_ptr())
            for position, view in window["group"]["positions"]:
                origin = window["begin"] - view.offset_bytes // view.itemsize
                by_die[window["die"]][position] = (BoundPointer(view, pointer), origin)
        for group in self.normal.groups.values():
            if "prepared" not in group:
                continue
            for die, replica in enumerate(group["prepared"]):
                for position, view in group["positions"]:
                    by_die[die][position] = (BoundPointer(view, int(replica.data_ptr()) + view.offset_bytes), 0)
        self._bind_arguments(by_die)

    def prepare_registered(self):
        """Prepare only registered read-only roots, without entering local windows."""
        if self._active or self in _quarantined or self.normal.temporaries:
            raise RuntimeError("EVAS local plan is active or awaiting recovery")
        for group in self.normal.groups.values():
            group.pop("prepared", None)
        cache = validate_registered_writes(self.normal)
        self.local_report["prepared_arguments"] = []
        if cache is None or self.normal.roles is None or self.local_report["mode"] != "local":
            return
        for group, dies in self.read_groups:
            ready = cache.acquire(group["descriptor"].root, dies=dies)
            if ready is None:
                continue
            by_die = dict(zip(dies, ready))
            # An unused die's ABI slot can borrow the other consumer's pointer.
            group["prepared"] = (by_die.get(0, ready[0]), by_die.get(1, ready[0]))
            self.local_report["prepared_arguments"].extend(list(self.signature)[p] for p, _ in group["positions"])

    def _materialize_window(self, window):
        """Borrow native storage, or copy reads; exact store proofs need no pre-copy."""
        runtime = self.normal.runtime
        descriptor = window["group"]["descriptor"]
        begin, end, die = window["begin"], window["end"], window["die"]
        temporary = runtime.borrow_local(descriptor, begin, end, die)
        borrowed = temporary is not None
        if not borrowed:
            temporary = runtime.allocate_local(descriptor, end - begin, die)
            self.local_temporaries.append(temporary)
        # Retain every buffer before copy_ can enqueue work and then fail.
        window.update(temporary=temporary, borrowed=borrowed)
        copied = not borrowed and window["read"]
        if copied:
            source, target = runtime.local_copy_views(descriptor, begin, temporary)
            runtime.copy(target, source)
        counter = f"borrowed_die{die}_bytes" if borrowed else f"die{die}_bytes"
        self.local_report[counter] += (end - begin) * descriptor.itemsize
        self.local_report["windows"].append(
            dict(
                arguments=[p for p, _ in window["group"]["positions"]],
                begin=begin,
                end=end,
                write_segments=[[item.start, item.last + 1, item.step] for item in window["segments"]],
                affinity=die,
                borrowed=borrowed,
            ))
        return copied

    def _materialize_local(self):
        self._reset_report()
        runtime = self.normal.runtime
        runtime.synchronize(self.normal.device)
        copied = False
        for window in self.windows:
            if "prepared" not in window["group"]:
                copied = self._materialize_window(window) or copied
        if copied:
            runtime.synchronize(self.normal.device)
        self._input_synchronized = True
        self._bind_local()

    def __enter__(self):
        self.prepare_registered()
        self._active = True
        self._input_synchronized = False
        self._kernel_synchronized = False
        self._writeback_copied = False
        try:
            if self.local_report["mode"] == "local":
                self._materialize_local()
            else:
                self.normal.__enter__()
                self._input_synchronized = self.normal._input_synchronized
                self._bind_arguments(({}, {}))
            return self
        except BaseException:
            self._finish(sys.exc_info())
            raise

    def _release_local(self):
        self.local_temporaries.clear()
        for window in self.windows:
            window.pop("temporary", None)
            window.pop("borrowed", None)
        for group in self.normal.groups.values():
            group.pop("prepared", None)
        self.bindings = list(self.arguments)
        self._active = False
        self._input_synchronized = False
        self._kernel_synchronized = False
        self._writeback_copied = False

    def _finish(self, error):
        if self.local_report["mode"] == "shared":
            try:
                self.normal._kernel_synchronized = self._kernel_synchronized
                return self.normal.__exit__(*error)
            finally:
                self.bindings = list(self.arguments)
                self._active = False
                self._input_synchronized = False
                self._kernel_synchronized = False
                self._writeback_copied = False
        need_sync = (error[0] is not None or self._writeback_copied or not self._kernel_synchronized)
        if need_sync:
            try:
                self.normal.runtime.synchronize(self.normal.device)
            except BaseException:
                if self not in _quarantined:
                    _quarantined.append(self)
                raise
        self._release_local()
        return False

    def _writeback(self):
        """Copy exact store progressions, preserving holes inside each window.

        Borrowed writes are already native. An owned progression uses matching
        strided root/window views and one logical copy; the SDK determines its
        internal transfers. Completion is fenced by _finish before release.
        """
        windows = [w for w in self.windows if "temporary" in w and not w["borrowed"] and w["segments"]]
        if not windows:
            return
        runtime = self.normal.runtime
        if not self._kernel_synchronized:
            runtime.synchronize(self.normal.device)
        self._writeback_copied = True
        for window in windows:
            for region in window["segments"]:
                size = region.last - region.start + 1
                temporary = runtime.flat_view(window["temporary"], region.start - window["begin"], size)
                target, source = runtime.local_copy_views(window["group"]["descriptor"], region.start, temporary,
                                                          region.step)
                runtime.copy(target, source)

    def __exit__(self, exc_type, exc_value, traceback):
        error = (exc_type, exc_value, traceback)
        if self.local_report["mode"] == "shared":
            return self._finish(error)
        try:
            if exc_type is None:
                self._writeback()
        except BaseException:
            self._finish(sys.exc_info())
            raise
        return self._finish(error)


def make_buffer_plan(signature, arguments, contract, local_access=None, grid=None, runtime=None):
    if local_access is not None and local_access.get("abi"):
        return LocalBufferPlan(signature, arguments, contract, local_access, grid, runtime)
    plan = AutoBufferPlan(signature, arguments, contract, runtime=runtime)
    validate_registered_writes(plan)
    return plan
