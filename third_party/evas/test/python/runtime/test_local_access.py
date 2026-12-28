# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Address-analysis regressions runnable without NumPy, torch or a native build."""

import importlib
import sys
from types import ModuleType

import pytest
from evas_test_support import BACKEND_ROOT


@pytest.fixture
def local(monkeypatch):
    package_name = "_evas_local_access_test"
    package = ModuleType(package_name)
    package.__path__ = [str(BACKEND_ROOT)]
    monkeypatch.setitem(sys.modules, package_name, package)
    # Block accidental imports even when the runner already has NumPy installed.
    monkeypatch.setitem(sys.modules, "numpy", None)
    module = importlib.import_module(f"{package_name}.local_shards")
    yield module
    for name in list(sys.modules):
        if name.startswith(package_name + "."):
            monkeypatch.delitem(sys.modules, name)


class Graph:

    def __init__(self):
        self.nodes = []
        self.accesses = []

    def node(self, op, *args, shape=(), bits=32, **attributes):
        self.nodes.append(dict(op=op, args=list(args), shape=list(shape), bits=bits, **attributes))
        return len(self.nodes) - 1

    def access(self, offset, *, argument=0, mask=-1, write=False, contexts=()):
        self.accesses.append(
            {"argument": argument, "offset": offset, "mask": mask, "write": write, "contexts": contexts})

    def run(self, local, arguments=(0, ), grid=(1, 1, 1)):
        return local.access_footprints({"supported": True, "nodes": self.nodes, "accesses": self.accesses}, arguments,
                                       grid)


def matrix_offsets(graph):
    rows = graph.node("tt.make_range", start=0, end=3, shape=(3, ))
    columns = graph.node("tt.make_range", start=0, end=4, shape=(4, ))
    rows = graph.node("tt.expand_dims", rows, axis=-1, shape=(3, 1))
    columns = graph.node("tt.expand_dims", columns, axis=0, shape=(1, 4))
    stride = graph.node("arg", index=1)
    scaled = graph.node("arith.muli", rows, stride, shape=(3, 1))
    offsets = graph.node("arith.addi", scaled, columns, shape=(3, 4))
    return rows, columns, offsets


def test_two_dimensional_broadcast_mask_tracks_exact_elements(local):
    graph = Graph()
    rows, columns, offsets = matrix_offsets(graph)
    row_limit = graph.node("const", value=2)
    col_limit = graph.node("const", value=3)
    row_mask = graph.node("arith.cmpi", rows, row_limit, predicate="slt", bits=1, shape=(3, 1))
    col_mask = graph.node("arith.cmpi", columns, col_limit, predicate="slt", bits=1, shape=(1, 4))
    mask = graph.node("arith.andi", row_mask, col_mask, shape=(3, 4), bits=1)
    graph.access(offsets, mask=mask)
    result = graph.run(local, arguments=(0, 10))
    assert result[0][0] == {"read": {0, 1, 2, 10, 11, 12}, "write": set()}
    assert result[1][0] == {"read": set(), "write": set()}


def test_transpose_then_reshape_preserves_lane_order_under_mask(local):
    graph = Graph()
    _, _, offsets = matrix_offsets(graph)
    transposed = graph.node("tt.trans", offsets, order=[1, 0], shape=(4, 3))
    flat = graph.node("tt.reshape", transposed, shape=(12, ))
    lanes = graph.node("tt.make_range", start=0, end=12, shape=(12, ))
    limit = graph.node("const", value=5)
    mask = graph.node("arith.cmpi", lanes, limit, predicate="slt", bits=1, shape=(12, ))
    graph.access(flat, mask=mask, write=True)
    assert graph.run(local, arguments=(0, 10))[0][0] == {"read": set(), "write": {0, 10, 20, 1, 11}}


@pytest.mark.parametrize("op,divisor,expected", [
    ("arith.divsi", 3, {-2, -1}),
    ("arith.divsi", -3, {1, 2}),
    ("arith.remsi", 3, {-2, -1, 0}),
    ("arith.remsi", -3, {-2, -1, 0}),
])
def test_signed_division_and_remainder_use_truncation(local, op, divisor, expected):
    graph = Graph()
    values = graph.node("tt.make_range", start=-7, end=-2, shape=(5, ))
    divisor = graph.node("const", value=divisor)
    graph.access(graph.node(op, values, divisor, shape=(5, )))
    assert graph.run(local)[0][0]["read"] == expected


def test_select_and_bitwise_address_expressions(local):
    graph = Graph()
    lanes = graph.node("tt.make_range", start=0, end=8, shape=(8, ))
    three = graph.node("const", value=3)
    one = graph.node("const", value=1)
    sixteen = graph.node("const", value=16)
    low = graph.node("arith.andi", lanes, three, shape=(8, ))
    mask = graph.node("arith.cmpi", low, one, predicate="eq", bits=1, shape=(8, ))
    high = graph.node("arith.ori", lanes, sixteen, shape=(8, ))
    selected = graph.node("arith.select", mask, high, lanes, shape=(8, ))
    graph.access(selected)
    assert graph.run(local)[0][0]["read"] == {0, 17, 2, 3, 4, 21, 6, 7}


@pytest.mark.parametrize("op,expected", [("arith.extsi", {-1, 0}), ("arith.extui", {0, 1})])
def test_boolean_extension_preserves_signedness(local, op, expected):
    graph = Graph()
    lanes = graph.node("tt.make_range", start=0, end=4, shape=(4, ))
    limit = graph.node("const", value=2)
    mask = graph.node("arith.cmpi", lanes, limit, predicate="slt", bits=1, shape=(4, ))
    graph.access(graph.node(op, mask, shape=(4, )))
    assert graph.run(local)[0][0]["read"] == expected


def test_loop_and_branch_contexts_assign_accesses_to_the_consuming_die(local):
    graph = Graph()
    pid = graph.node("pid", axis=0)
    zero = graph.node("const", value=0)
    one = graph.node("const", value=1)
    eight = graph.node("const", value=8)
    stride = graph.node("arg", index=2)
    upper = graph.node("arith.addi", graph.node("grid", axis=0), one)
    induction = graph.node("iv", index=0)
    base = graph.node("arith.muli", pid, eight)
    offset = graph.node("arith.addi", base, graph.node("arith.muli", induction, stride))
    condition = graph.node("arith.cmpi", pid, one, predicate="slt", bits=1)
    loop = {"kind": "for", "id": 0, "lower": zero, "upper": upper, "step": one}
    graph.access(offset, contexts=[{"kind": "if", "condition": condition, "then": True}, loop])
    graph.access(offset, argument=1, write=True, contexts=[{"kind": "if", "condition": condition, "then": False}, loop])
    result = graph.run(local, arguments=(0, 0, 2), grid=(2, 1, 1))
    assert result[0][0] == {"read": {0, 2, 4}, "write": set()}
    assert result[1][1] == {"read": set(), "write": {8, 10, 12}}
    assert result[1][0]["read"] == set()
    assert result[0][1]["write"] == set()


@pytest.mark.parametrize("failure", ["overflow", "zero divisor", "empty zero divisor", "unsigned comparison", "shape"])
def test_unsafe_or_unbounded_address_proofs_are_rejected(local, failure):
    graph = Graph()
    if failure == "overflow":
        value = graph.node("const", value=(1 << 63) - 1, bits=64)
        offset = graph.node("arith.addi", value, graph.node("const", value=1, bits=64), bits=64)
    elif failure in ("zero divisor", "empty zero divisor"):
        shape = (0, ) if failure == "empty zero divisor" else ()
        numerator = graph.node("const", value=4, shape=shape)
        offset = graph.node("arith.divsi", numerator, graph.node("const", value=0), shape=shape)
    elif failure == "unsigned comparison":
        offset = graph.node("arith.cmpi", graph.node("const", value=-1), graph.node("const", value=0), predicate="ult",
                            bits=1)
    elif failure == "shape":
        rows = graph.node("const", value=1, shape=(100, 1))
        columns = graph.node("const", value=1, shape=(1, 100))
        offset = graph.node("arith.addi", rows, columns, shape=(1, ))
    graph.access(offset)
    with pytest.raises(local.UnsupportedLocalAccess):
        graph.run(local)


def test_empty_broadcast_and_scalar_false_mask_have_no_accesses(local):
    for empty in (False, True):
        graph = Graph()
        if empty:
            value = graph.node("const", value=1, shape=(1, ))
            offset = graph.node("tt.broadcast", value, shape=(0, ))
            mask = -1
        else:
            offset = graph.node("tt.make_range", start=0, end=4, shape=(4, ))
            mask = graph.node("const", value=0, bits=1)
        graph.access(offset, mask=mask)
        assert graph.run(local)[0][0] == {"read": set(), "write": set()}


@pytest.mark.parametrize("predicate,expected", [("slt", 1), ("sle", 1), ("sgt", 0), ("sge", 0)])
def test_signed_boolean_comparisons_interpret_true_as_minus_one(local, predicate, expected):
    graph = Graph()
    one, zero = graph.node("const", value=1, bits=1), graph.node("const", value=0, bits=1)
    graph.access(graph.node("arith.cmpi", one, zero, predicate=predicate, bits=1))
    assert graph.run(local)[0][0]["read"] == {expected}


@pytest.mark.parametrize("op,expected", [("arith.minsi", 1), ("arith.maxsi", 0)])
def test_signed_boolean_minmax_preserves_bit_patterns(local, op, expected):
    graph = Graph()
    one, zero = graph.node("const", value=1, bits=1), graph.node("const", value=0, bits=1)
    graph.access(graph.node(op, one, zero, bits=1))
    assert graph.run(local)[0][0]["read"] == {expected}


def test_deep_ordered_address_graph_does_not_use_python_recursion(local):
    graph = Graph()
    offset = graph.node("const", value=0)
    one = graph.node("const", value=1)
    for _ in range(1500):
        offset = graph.node("arith.addi", offset, one)
    graph.access(offset)
    assert graph.run(local)[0][0]["read"] == {1500}


@pytest.mark.parametrize("reference", [1, 2])
def test_cyclic_and_forward_address_references_are_rejected(local, reference):
    graph = Graph()
    zero = graph.node("const", value=0)
    graph.access(graph.node("arith.addi", zero, reference))
    with pytest.raises(local.UnsupportedLocalAccess, match="ordered acyclic"):
        graph.run(local)


def test_unknown_memory_context_uses_the_shared_fallback_signal(local):
    graph = Graph()
    graph.access(graph.node("const", value=0), contexts=[{"kind": "while"}])
    with pytest.raises(local.UnsupportedLocalAccess, match="unsupported memory control flow"):
        graph.run(local)


def test_range_extent_is_checked_before_allocating_its_values(local, monkeypatch):
    original = range

    def bounded_range(*args):
        result = original(*args)
        assert len(result) <= 1024, "invalid shape must be rejected before expanding a large range"
        return result

    monkeypatch.setattr(local, "range", bounded_range, raising=False)
    graph = Graph()
    graph.access(graph.node("tt.make_range", start=0, end=10_000_000, shape=(1, )))
    with pytest.raises(local.UnsupportedLocalAccess, match="shape mismatch"):
        graph.run(local)


def test_large_grid_uses_actual_analysis_cost_instead_of_a_program_cap(local):
    graph = Graph()
    graph.access(graph.node("pid", axis=0))
    result = graph.run(local, grid=(4097, 1, 1))
    assert result[0][0]["read"] == set(range(2049))
    assert result[1][0]["read"] == set(range(2049, 4097))


@pytest.mark.parametrize("kind,depth", [("if", 1500), ("for", 80)])
def test_nested_contexts_have_no_fixed_depth_or_python_recursion_limit(local, kind, depth):
    graph = Graph()
    zero = graph.node("const", value=0)
    one = graph.node("const", value=1)
    if kind == "if":
        contexts = [{"kind": "if", "condition": one, "then": True} for _ in range(depth)]
    else:
        contexts = [{"kind": "for", "id": i, "lower": zero, "upper": one, "step": one} for i in range(depth)]
    graph.access(graph.node("const", value=7), contexts=contexts)
    assert graph.run(local)[0][0]["read"] == {7}


def test_large_empty_access_graph_needs_no_program_enumeration(local):
    result = Graph().run(local, grid=(100_000_000, 1, 1))
    assert all(die[0] == {"read": set(), "write": set()} for die in result)


def test_large_loop_with_no_enabled_accesses_is_pruned_without_iteration(local):
    graph = Graph()
    zero = graph.node("const", value=0)
    one = graph.node("const", value=1)
    upper = graph.node("const", value=1_000_000_000)
    contexts = [
        {"kind": "for", "id": 0, "lower": zero, "upper": upper, "step": one},
        {"kind": "if", "condition": zero, "then": True},
    ]
    graph.access(zero, contexts=contexts)
    assert graph.run(local)[0][0] == {"read": set(), "write": set()}


def test_billion_program_grid_is_represented_by_two_progressions(local):
    graph = Graph()
    graph.access(graph.node('pid', axis=0))
    result = graph.run(local, grid=(1_000_000_000, 1, 1))
    assert result[0][0]['read'].bounds == (0, 500_000_000)
    assert result[1][0]['read'].bounds == (500_000_000, 1_000_000_000)
    assert all(len(die[0]['read'].spans) == 1 for die in result)


def test_billion_iteration_loop_is_analyzed_algebraically(local):
    graph = Graph()
    zero = graph.node('const', value=0)
    upper = graph.node('const', value=1_000_000_000)
    one = graph.node('const', value=1)
    induction = graph.node('iv', index=0)
    graph.access(induction, contexts=[dict(kind='for', id=0, lower=zero, upper=upper, step=one)])
    result = graph.run(local)[0][0]['read']
    assert result.bounds == (0, 1_000_000_000) and len(result.spans) == 1


@pytest.mark.parametrize('grid', [(4, 3, 2), (5, 3, 3), (1, 7, 3)])
def test_multidimensional_grid_keeps_exact_linear_die_partition(local, grid):
    graph = Graph()
    px, py, pz = (graph.node('pid', axis=axis) for axis in range(3))
    rows = graph.node('arith.muli', py, graph.node('const', value=grid[0]))
    planes = graph.node('arith.muli', pz, graph.node('const', value=grid[0] * grid[1]))
    offset = graph.node('arith.addi', px, graph.node('arith.addi', rows, planes))
    graph.access(offset)
    total = grid[0] * grid[1] * grid[2]
    split = (total + 1) // 2
    result = graph.run(local, grid=grid)
    assert result[0][0]['read'] == set(range(split))
    assert result[1][0]['read'] == set(range(split, total))


def test_symbolic_tail_mask_clips_program_domain_without_padding_reads(local):
    graph = Graph()
    lanes = graph.node('tt.make_range', start=0, end=128, shape=(128, ))
    pid = graph.node('pid', axis=0)
    base = graph.node('arith.muli', pid, graph.node('const', value=128))
    offsets = graph.node('arith.addi', base, lanes, shape=(128, ))
    limit = graph.node('const', value=128_000_017)
    mask = graph.node('arith.cmpi', offsets, limit, predicate='slt', bits=1, shape=(128, ))
    graph.access(offsets, mask=mask)
    result = graph.run(local, grid=(1_000_001, 1, 1))
    assert result[0][0]['read'].bounds == (0, 500_001 * 128)
    assert result[1][0]['read'].bounds == (500_001 * 128, 128_000_017)
    assert len(result[1][0]['read'].spans) == 1


def test_non_affine_large_grid_falls_back_structurally_instead_of_enumerating(local):
    graph = Graph()
    pid = graph.node('pid', axis=0)
    graph.access(graph.node('arith.muli', pid, pid, bits=64))
    with pytest.raises(local.UnsupportedLocalAccess, match='nonlinear address product'):
        graph.run(local, grid=(100_000_000, 1, 1))


def test_affine_masks_and_loops_match_small_independent_enumeration(local):
    import random

    rng = random.Random(231)
    accepted = 0
    for _ in range(200):
        programs, iterations = rng.randrange(1, 8), rng.randrange(1, 6)
        pc, ic, bias, limit = rng.randrange(-4, 5), rng.randrange(-4, 5), rng.randrange(-8, 9), rng.randrange(-5, 30)
        graph = Graph()
        zero = graph.node('const', value=0)
        one = graph.node('const', value=1)
        upper = graph.node('const', value=iterations)
        pid, iv = graph.node('pid', axis=0), graph.node('iv', index=0)
        p = graph.node('arith.muli', pid, graph.node('const', value=pc))
        i = graph.node('arith.muli', iv, graph.node('const', value=ic))
        base = graph.node('arith.addi', graph.node('arith.addi', p, i), graph.node('const', value=bias))
        offsets = graph.node('arith.addi', base, graph.node('tt.make_range', start=0, end=4, shape=(4, )), shape=(4, ))
        mask = graph.node('arith.cmpi', offsets, graph.node('const', value=limit), predicate='slt', bits=1, shape=(4, ))
        graph.access(offsets, mask=mask, contexts=[dict(kind='for', id=0, lower=zero, upper=upper, step=one)])
        try:
            result = graph.run(local, grid=(programs, 1, 1))
        except local.UnsupportedLocalAccess:
            continue
        accepted += 1
        split = (programs + 1) // 2
        for die, pids in enumerate((range(split), range(split, programs))):
            expected = {
                pc * p + ic * i + bias + lane
                for p in pids
                for i in range(iterations)
                for lane in range(4)
                if pc * p + ic * i + bias + lane < limit
            }
            assert result[die][0]['read'] == expected
    assert accepted >= 80  # include both accepted proofs and conservative shared fallbacks
