# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Exact compact-set arithmetic checked against small independent Python sets.

Requires only Python 3.10+ and pytest. Large-domain checks inspect compact results
without enumerating programs, iterations or tensor elements.
"""

import importlib.util
import operator
import random
import sys

import pytest
from evas_test_support import BACKEND_ROOT


@pytest.fixture
def regions(monkeypatch):
    path = BACKEND_ROOT / 'access_regions.py'
    spec = importlib.util.spec_from_file_location('_evas_access_regions_test', path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def elements(item):
    return set(range(item.start, item.start + item.step * item.count, item.step))


def test_progression_intersections_match_independent_set_oracle(regions):
    rng = random.Random(719)
    for _ in range(2000):
        left = regions.Span(rng.randrange(-30, 30), rng.randrange(1, 12), rng.randrange(1, 30))
        right = regions.Span(rng.randrange(-30, 30), rng.randrange(1, 12), rng.randrange(1, 30))
        assert left.intersects(right) == bool(elements(left) & elements(right))


def test_compaction_preserves_exact_union_for_irregular_and_overlapping_regions(regions):
    rng = random.Random(113)
    for _ in range(1000):
        spans = [
            regions.Span(rng.randrange(-20, 20), rng.randrange(1, 12), rng.randrange(1, 12))
            for _ in range(rng.randrange(1, 20))
        ]
        expected = set().union(*(elements(item) for item in spans))
        compact = regions.Footprint(spans).compact()
        assert set(compact) == expected
        assert compact.bounds == (min(expected), max(expected) + 1)
        assert all(value in compact for value in expected)


@pytest.mark.parametrize('predicate', ['lt', 'le', 'gt', 'ge', 'eq', 'ne'])
def test_domain_restriction_matches_signed_integer_predicates(regions, predicate):
    functions = dict(lt=operator.lt, le=operator.le, gt=operator.gt, ge=operator.ge, eq=operator.eq, ne=operator.ne)
    rng = random.Random(81)
    key = ('pid', 0)
    for _ in range(200):
        values = range(rng.randrange(-10, 0), rng.randrange(1, 12), rng.randrange(1, 4))
        coefficient, constant = rng.randrange(-4, 5), rng.randrange(-12, 13)
        expression = regions.affine(constant, {key: coefficient})
        expected = {value for value in values if functions[predicate](coefficient * value + constant, 0)}
        condition = regions.Condition(((expression, predicate), ))
        try:
            narrowed = condition.restrict({key: values})
        except regions.UnsupportedLocalAccess:
            assert predicate == 'ne'  # a hole inside an interval is intentionally unsupported
        else:
            assert (set() if narrowed is None else set(narrowed[key])) == expected


def test_dense_affine_sums_collapse_without_expansion(regions):
    p, i = ('pid', 0), ('iv', 0)
    domain = {p: range(100_000_000), i: range(4)}
    expression = regions.affine(3, {p: 8, i: 2})
    result = regions.span(expression, domain)
    assert (result.start, result.step, result.count) == (3, 2, 400_000_000)
    negative = regions.span(-expression, domain)
    assert negative.start == -result.last and negative.step == 2 and negative.count == result.count


def test_sparse_multidimensional_sum_requests_shared_path_without_enumerating(regions):
    p, i = ('pid', 0), ('iv', 0)
    domain = {p: range(1_000_000_000), i: range(2)}
    with pytest.raises(regions.UnsupportedLocalAccess, match='sparse multidimensional'):
        regions.span(regions.affine(0, {p: 10, i: 2}), domain)


def test_partial_final_block_compacts_exactly_without_writing_past_tail(regions):
    spans = [regions.Span(lane, 128, 1_000_000 + int(lane < 17)) for lane in range(128)]
    result = regions.Footprint(spans).compact()
    assert len(result.spans) == 1
    assert result.bounds == (0, 128_000_017)
    assert result.spans[0].step == 1 and result.spans[0].count == 128_000_017


def test_large_coprime_progressions_intersect_without_element_expansion(regions):
    left = regions.Span(0, 1_000_003, 1_000_000_000)
    right = regions.Span(1, 1_000_033, 1_000_000_000)
    assert left.intersects(right)
    assert not regions.Span(0, 2, 1_000_000_000).intersects(regions.Span(1, 2, 1_000_000_000))
