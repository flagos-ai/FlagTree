# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Closed-form integer access sets; no program, loop or element-set expansion.

Affine expressions use rectangular integer domains. A footprint is a union of
arithmetic progressions, compacted without enumerating their elements. Unsupported
non-rectangular constraints or sparse multidimensional sums request the shared
runtime path instead of attempting an unbounded host proof.

A domain maps PID/loop keys to positive-step ranges. Offsets and strides are in
pointer elements, not bytes. Each static tensor lane contributes an exact Span;
Footprint preserves their union, while its bounds describe only the enclosing
allocation window. Bounds must not replace the exact set in dependency checks or
write-back: a strided footprint can leave holes inside that window.

The planner uses bounds, compaction and intersection without iterating elements.
Explicit Footprint iteration is intended for small diagnostic/reference cases.
Cost depends on the number of expressions, static lanes and stored progressions;
compaction is exact but does not promise a minimal or disjoint representation.
This module uses only the Python standard library and performs no tensor copies.
"""

import bisect
import math
from dataclasses import dataclass
from itertools import groupby


class UnsupportedLocalAccess(ValueError):
    """The access cannot be proved in the supported closed-form representation."""


def count(values):
    """Count a positive-step range without len()'s platform-size restriction."""
    return max(0, (values.stop - values.start + values.step - 1) // values.step)


def _ceil_div(a, b):
    return -(-a // b)


def affine(constant, terms):
    terms = tuple(sorted((key, value) for key, value in terms.items() if value))
    return Affine(constant, terms) if terms else constant


@dataclass(frozen=True)
class Affine:
    """Constant plus integer coefficients of independent PID/loop variables.

    Terms are (variable key, coefficient) pairs; values come from the caller's
    rectangular domain. Multiplication by a varying value is not affine here.
    """

    constant: int
    terms: tuple

    def __add__(self, other):
        if isinstance(other, int):
            return Affine(self.constant + other, self.terms)
        if not isinstance(other, Affine):
            raise UnsupportedLocalAccess("non-affine address arithmetic")
        terms = dict(self.terms)
        for key, value in other.terms:
            terms[key] = terms.get(key, 0) + value
        return affine(self.constant + other.constant, terms)

    __radd__ = __add__

    def __neg__(self):
        return affine(-self.constant, {key: -value for key, value in self.terms})

    def __sub__(self, other):
        return self + -other

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        if not isinstance(other, int):
            raise UnsupportedLocalAccess("nonlinear address product")
        return affine(self.constant * other, {key: value * other for key, value in self.terms})

    __rmul__ = __mul__

    def bounds(self, domain):
        low = high = self.constant
        for key, coefficient in self.terms:
            values = domain[key]
            first, last = values.start, values.start + (count(values) - 1) * values.step
            a, b = coefficient * first, coefficient * last
            low += min(a, b)
            high += max(a, b)
        return low, high


def bounds(value, domain):
    if isinstance(value, Affine):
        return value.bounds(domain)
    if isinstance(value, Condition):
        return 0, 1
    return int(value), int(value)


def scalar(value, domain):
    low, high = bounds(value, domain)
    if low != high:
        raise UnsupportedLocalAccess("non-constant loop bound")
    return low


def symbol(key, domain):
    values = domain[key]
    return values.start if count(values) == 1 else Affine(0, ((key, 1), ))


def _clip(values, low, high):
    begin = max(0, _ceil_div(low - values.start, values.step))
    end = min(count(values), (high - values.start) // values.step + 1)
    return range(values.start + begin * values.step, values.start + max(begin, end) * values.step, values.step)


def _linear_constraint(expression, predicate, domain):
    if predicate in ("gt", "ge"):
        return _linear_constraint(-expression, "lt" if predicate == "gt" else "le", domain)
    low, high = bounds(expression, domain)
    verdicts = {
        "lt": (high < 0, low >= 0),
        "le": (high <= 0, low > 0),
        "eq": (low == high == 0, high < 0 or low > 0),
        "ne": (high < 0 or low > 0, low == high == 0),
    }
    yes, no = verdicts[predicate]
    if yes or no:
        return domain if yes else None
    if not isinstance(expression, Affine) or len(expression.terms) != 1 or predicate == "ne":
        raise UnsupportedLocalAccess("non-rectangular address condition")
    key, coefficient = expression.terms[0]
    values = domain[key]
    lo, hi = values.start, values.start + (count(values) - 1) * values.step
    if predicate == "eq":
        quotient, remainder = divmod(-expression.constant, coefficient)
        if remainder:
            return None
        lo, hi = max(lo, quotient), min(hi, quotient)
    else:
        target = -1 if predicate == "lt" else 0
        if coefficient > 0:
            hi = min(hi, (target - expression.constant) // coefficient)
        else:
            lo = max(lo, _ceil_div(target - expression.constant, coefficient))
    clipped = _clip(values, lo, hi)
    return {**domain, key: clipped} if count(clipped) else None


@dataclass(frozen=True)
class Condition:
    """Conjunction of affine comparisons that can restrict a rectangular domain.

    Globally true/false clauses are folded. Otherwise each clause must narrow
    one variable without introducing holes. Negating multiple clauses would
    require a disjunction and therefore requests the shared path.
    """

    clauses: tuple

    def restrict(self, domain, enabled=True):
        if not enabled:
            if len(self.clauses) != 1:
                raise UnsupportedLocalAccess("disjunctive address condition")
            expression, predicate = self.clauses[0]
            inverse = {"lt": "ge", "le": "gt", "gt": "le", "ge": "lt", "eq": "ne", "ne": "eq"}
            return _linear_constraint(expression, inverse[predicate], domain)
        for expression, predicate in self.clauses:
            domain = _linear_constraint(expression, predicate, domain)
            if domain is None:
                return None
        return domain

    def __and__(self, other):
        if isinstance(other, int):
            return self if other else False
        if isinstance(other, Condition):
            return Condition(self.clauses + other.clauses)
        raise UnsupportedLocalAccess("non-boolean address condition")

    __rand__ = __and__

    def __or__(self, other):
        if isinstance(other, int):
            return True if other else self
        raise UnsupportedLocalAccess("disjunctive address condition")

    __ror__ = __or__

    def __bool__(self):
        raise UnsupportedLocalAccess("symbolic condition requires domain restriction")


def restrict(value, domain, enabled=True):
    if isinstance(value, Condition):
        return value.restrict(domain, enabled)
    if isinstance(value, Affine):
        value = scalar(value, domain)
    return domain if bool(value) == enabled else None


@dataclass(frozen=True)
class Span:
    """Nonempty progression start + step*k, 0 <= k < count, with step > 0."""

    start: int
    step: int
    count: int

    @property
    def last(self):
        return self.start + (self.count - 1) * self.step

    def intersects(self, other):
        """Test finite-set overlap using bounds and congruences, without expansion."""
        low, high = max(self.start, other.start), min(self.last, other.last)
        common = math.gcd(self.step, other.step)
        delta = other.start - self.start
        if low > high or delta % common:
            return False
        modulus = other.step // common
        multiplier = (delta // common * pow(self.step // common, -1, modulus)) % modulus
        first = self.start + self.step * multiplier
        period = self.step * modulus
        first += _ceil_div(low - first, period) * period
        return first <= high


def span(value, domain):
    """Return an exact progression, or reject sums needing a richer region form.

    Negative coefficients reverse their domain contribution. Several dimensions
    collapse only when their strides cover one progression without holes.
    """
    if isinstance(value, int):
        return Span(int(value), 1, 1)
    if not isinstance(value, Affine):
        raise UnsupportedLocalAccess("non-affine address result")
    base, dimensions = value.constant, []
    for key, coefficient in value.terms:
        values = domain[key]
        size = count(values)
        base += coefficient * values.start
        stride = coefficient * values.step
        if stride < 0:
            base += stride * (size - 1)
        if size > 1:
            dimensions.append((abs(stride), size))
    if not dimensions:
        return Span(base, 1, 1)
    dimensions.sort()
    stride, size = dimensions[0]
    for step, length in dimensions[1:]:
        if step % stride or step > stride * size:
            raise UnsupportedLocalAccess("sparse multidimensional affine access")
        size += (length - 1) * (step // stride)
    return Span(base, stride, size)


def _merge_residues(spans):
    result = []

    def key(item):
        return item.step, item.start % item.step

    for _, group in groupby(sorted(spans, key=lambda item: (*key(item), item.start)), key):
        current = None
        for item in group:
            if current is None:
                current = item
            elif item.start <= current.last + current.step:
                current = Span(current.start, current.step,
                               (max(current.last, item.last) - current.start) // current.step + 1)
            else:
                result.append(current)
                current = item
        if current is not None:
            result.append(current)
    return result


def _merge_cycles(spans):
    result = []

    def key(item):
        return item.step, item.start // item.step

    for (period, _), group in groupby(sorted(spans, key=lambda item: (*key(item), item.start)), key):
        items = list(group)
        width = len(items)
        step = period // width
        if period % width or any(item.start != items[0].start + i * step for i, item in enumerate(items)):
            result.extend(items)
            continue
        height = min(item.count for item in items)
        result.append(Span(items[0].start, step, width * height))
        result.extend(
            Span(item.start + height * period, period, item.count - height) for item in items if item.count > height)
    return result


def _transpose_strided_blocks(spans):
    """Rewrite tall-width contiguous strided blocks into fewer contiguous row spans.

    When W > H spans share (step=P, count=H) and have consecutive starts
    s0, s0+1, ..., s0+W-1 (e.g. a 2D tile column-split across dies), replacing
    the W strided spans with H contiguous step-1 spans preserves the exact
    element set while shrinking span counts and turning strided write-backs into
    contiguous DMA copies.
    """
    result = []
    # Group by (step, count) for strided multi-element progressions (step > 1, count > 1).
    strided = []
    for item in spans:
        if item.step > 1 and item.count > 1:
            strided.append(item)
        else:
            result.append(item)
    if not strided:
        return result

    def key(item):
        return item.step, item.count

    for (period, height), group in groupby(sorted(strided, key=lambda item: (item.step, item.count, item.start)), key):
        items = list(group)
        i = 0
        n = len(items)
        while i < n:
            j = i + 1
            base = items[i].start
            while j < n and items[j].start == base + (j - i):
                j += 1
            width = j - i
            if width > height:
                for row in range(height):
                    result.append(Span(base + row * period, 1, width))
            else:
                result.extend(items[i:j])
            i = j
    return result


def _merge_points(spans):
    result = [item for item in spans if item.count != 1]
    points = sorted(set(item.start for item in spans if item.count == 1))
    start = 0
    while start < len(points):
        end = start + 1
        step = points[end] - points[start] if end < len(points) else 1
        while end < len(points) and points[end] == points[start] + (end - start) * step:
            end += 1
        result.append(Span(points[start], step, end - start))
        start = end
    return result


def _drop_subsumed(spans):
    """Drop spans whose entire integer range is already covered by a step-1 span."""
    contiguous = [s for s in spans if s.step == 1]
    if not contiguous or len(spans) <= len(contiguous):
        return spans
    # Merge contiguous intervals (already sorted/merged by _merge_residues, but be safe).
    contiguous.sort(key=lambda s: s.start)
    intervals = []
    for s in contiguous:
        lo, hi = s.start, s.last
        if intervals and lo <= intervals[-1][1] + 1:
            if hi > intervals[-1][1]:
                intervals[-1] = (intervals[-1][0], hi)
        else:
            intervals.append((lo, hi))
    result = [Span(lo, 1, hi - lo + 1) for lo, hi in intervals]
    starts = [lo for lo, _ in intervals]
    for s in spans:
        if s.step == 1:
            continue
        idx = bisect.bisect_right(starts, s.start) - 1
        if idx >= 0 and s.last <= intervals[idx][1]:
            continue
        result.append(s)
    return result


class Footprint:
    """Exact union of progressions, which may still overlap after compaction.

    Production consumers use compact spans for overlap checks and write-back.
    Iteration and comparison with Python sets support small reference tests;
    they enumerate elements and are not part of the planner's proof algorithm.
    """

    def __init__(self, spans=()):
        self.spans = list(spans)

    def compact(self, *, transpose=True):
        """Coalesce supported residue/point patterns without changing the union."""
        if len(self.spans) <= 1:
            return self
        spans = _drop_subsumed(_merge_cycles(_merge_residues(self.spans)))
        if transpose and len(spans) > 1:
            spans = _transpose_strided_blocks(spans)
        if len(spans) > 1:
            spans = _drop_subsumed(_merge_residues(_merge_points(spans)))
        self.spans = spans
        return self

    def update(self, other):
        self.spans.extend(other.spans)

    def shifted(self, offset):
        return Footprint(Span(item.start + offset, item.step, item.count) for item in self.spans)

    def __bool__(self):
        return bool(self.spans)

    def __or__(self, other):
        return Footprint((*self.spans, *other.spans)).compact()

    def intersects(self, other):
        if not self.spans or not other.spans:
            return False
        # Fast O(N+M) bounding-box rejection before pairwise checks.
        if (max(s.last for s in self.spans) < min(s.start for s in other.spans)
                or max(s.last for s in other.spans) < min(s.start for s in self.spans)):
            return False
        # Fast O(N+M) path when both footprints share a single common stride (common in strided grids).
        if len(self.spans) * len(other.spans) > 64:
            left_steps = {s.step for s in self.spans}
            right_steps = {s.step for s in other.spans}
            if len(left_steps) == 1 and left_steps == right_steps:
                step = next(iter(left_steps))
                by_res = {}
                for s in other.spans:
                    by_res.setdefault(s.start % step, []).append(s)
                for left in self.spans:
                    candidates = by_res.get(left.start % step)
                    if candidates and any(left.start <= r.last and r.start <= left.last for r in candidates):
                        return True
                return False
        return any(left.intersects(right) for left in self.spans for right in other.spans)

    @property
    def bounds(self):
        """Return the enclosing [begin, end) window of a nonempty footprint."""
        return min(item.start for item in self.spans), max(item.last for item in self.spans) + 1

    def __iter__(self):
        for item in self.spans:
            yield from range(item.start, item.start + item.step * item.count, item.step)

    def __contains__(self, value):
        return any(item.start <= value <= item.last and (value - item.start) % item.step == 0 for item in self.spans)

    def __eq__(self, other):
        if not isinstance(other, (set, frozenset)):
            return NotImplemented
        if any(item.count > len(other) for item in self.spans):
            return False
        return all(value in other for value in self) and all(value in self for value in other)
