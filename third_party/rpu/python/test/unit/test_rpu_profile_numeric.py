"""CPU checks that the board numerical gates reject semantically wrong outputs."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def board_modules(monkeypatch):
    directory = Path(__file__).parents[1] / "board"
    monkeypatch.syspath_prepend(str(directory))
    modules = {}
    for family, filename in (("fa", "test_rpu_flashattention.py"), ("pl", "test_rpu_parallel_linear.py")):
        spec = importlib.util.spec_from_file_location("numeric_test_" + family, directory / filename)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules[family] = module
    import _profile_board
    modules["helper"] = _profile_board
    return modules


def _write_output(directory, per_core, helper):
    for core, values in enumerate(per_core):
        bits = np.asarray(values, dtype="<f2").ravel().view("<u2")
        guard = np.full(helper.GUARD_ELEMENTS, helper.GUARD, dtype="<u2")
        np.concatenate([bits, guard]).tofile(directory / f"output_{core}.bin")


def _attention_reference(c, q, k, v, mask):
    rows = c.per_image_ctx if c.layout == "packed_a" else c.seq_q
    ratio = c.q_heads // k.shape[1]
    query = q[:, :, :rows].astype(np.float64)
    keys = np.repeat(k[:, :, :c.seq_k].astype(np.float64), ratio, axis=1)
    values = np.repeat(v[:, :, :c.seq_k].astype(np.float64), ratio, axis=1)
    scores = query @ keys.swapaxes(-1, -2)
    if c.scale:
        scores /= np.sqrt(c.logical_head_dim)
    scores += mask[:, :, :rows, :c.seq_k].astype(np.float64)
    probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    return probabilities @ values


def _pack_fa_output(actual, contract):
    c = contract.fa
    heads = c.q_heads // contract.cores
    if c.layout == "packed_a":
        padded = np.pad(actual, ((0, 0), (0, 0), (0, 0), (0, c.storage_head_dim - c.logical_head_dim)))
        return padded.reshape(c.batch, contract.cores, heads, c.per_image_ctx,
                              c.storage_head_dim).transpose(1, 0, 3, 2, 4)
    padded = np.pad(actual, ((0, 0), (0, 0), (0, c.physical_q - c.seq_q), (0, c.storage_head_dim - c.logical_head_dim)))
    return padded.reshape(contract.cores, heads, c.physical_q, c.storage_head_dim).transpose(0, 2, 1, 3)


@pytest.mark.parametrize("name", ["packed_a", "packed_b", "packed_c", "causal-gqa-tail", "additive-gqa"])
@pytest.mark.parametrize("nonuniform", [False, True], ids=["control", "nonuniform"])
def test_fa_board_gate_rejects_scaled_and_uniform_attention(board_modules, tmp_path, name, nonuniform):
    fa, helper = board_modules["fa"], board_modules["helper"]
    case = name + "-nonuniform" if nonuniform else name
    contract = fa.CASES[case]
    c = contract.fa
    q, k, v, mask, _ = fa.make_inputs(c, nonuniform=nonuniform)
    golden = _attention_reference(c, q, k, v, mask)
    rows = c.per_image_ctx if c.layout == "packed_a" else c.seq_q
    ratio = c.q_heads // k.shape[1]
    board_reference = fa.attention(q[:, :, :rows], np.repeat(k[:, :, :c.seq_k], ratio, axis=1),
                                   np.repeat(v[:, :, :c.seq_k], ratio, axis=1), mask[:, :, :rows, :c.seq_k],
                                   c.logical_head_dim**-0.5 if c.scale else 1)
    # Audit the board's FP32 golden against an independent FP64 calculation.
    np.testing.assert_allclose(board_reference, golden, atol=2e-6, rtol=1e-5)
    np.save(tmp_path / "expected.npy", board_reference)

    _write_output(tmp_path, _pack_fa_output(golden, contract), helper)
    assert fa.check(contract, tmp_path)["passed"]

    _write_output(tmp_path, _pack_fa_output(golden * 0.5, contract), helper)
    scaled = fa.check(contract, tmp_path)
    assert not scaled["passed"] and scaled["violations"] > 0
    assert scaled["cosine_min"] > 0.9999  # Cosine alone cannot detect a scale error.

    uniform = _attention_reference(c, np.zeros_like(q), np.zeros_like(k), v, mask)
    _write_output(tmp_path, _pack_fa_output(uniform, contract), helper)
    assert not fa.check(contract, tmp_path)["passed"]


def test_pl_board_gate_rejects_scale_bias_and_core_errors(board_modules, tmp_path, monkeypatch):
    pl, helper = board_modules["pl"], board_modules["helper"]
    contract = pl.CASES["panel-row"]
    p = contract.pl
    # Exercise real packing/reference preparation without compiling or dispatching.
    monkeypatch.setattr(pl, "compile_contract", lambda *_: "cpu_numeric_gate_test")
    monkeypatch.setattr(pl, "manifest", lambda *_: None)
    pl.prepare("panel-row", contract, tmp_path)
    inputs = np.stack(
        [np.fromfile(tmp_path / f"input_{i}.bin", dtype="<f2").reshape(p.m, p.local_k) for i in range(p.cores)])
    packed = np.fromfile(tmp_path / "weights.bin", dtype="<f2")
    weights = packed.reshape(p.local_n // 16, p.local_k // 16, p.cores, 16, 16).transpose(2, 0, 3, 1, 4)
    weights = weights.reshape(p.cores, p.local_n, p.local_k)
    biases = np.stack([np.fromfile(tmp_path / f"bias_{i}.bin", dtype="<f2") for i in range(p.cores)])
    golden = inputs.astype(np.float64) @ weights.astype(np.float64).swapaxes(-1, -2)
    golden += biases[:, None].astype(np.float64)
    np.testing.assert_allclose(np.load(tmp_path / "expected.npy"), golden, atol=2e-6, rtol=1e-5)
    _write_output(tmp_path, golden, helper)
    assert pl.check(contract, tmp_path)["passed"]
    for wrong in (golden * 0.5, golden - biases[:, None], golden[::-1]):
        _write_output(tmp_path, wrong, helper)
        assert not pl.check(contract, tmp_path)["passed"]


def test_joint_absolute_relative_and_cosine_gates(board_modules):
    metrics = board_modules["helper"].numeric_metrics
    expected = np.array([[0.0, 1.0, 100.0]])
    good = expected + np.array([[0.004, 0.014, 1.004]])
    result = metrics(good, expected, 1, atol=0.005, rtol=0.01, min_cosine=0.9999)
    assert result["passed"]
    assert result["max_tolerance_ratio"] <= 1
    assert result["zero_reference_max_abs"] == 0.004
    assert result["max_rel"] == pytest.approx(0.014)
    for index, error in ((0, 0.006), (2, 1.006)):
        wrong = expected.copy()
        wrong[0, index] += error
        result = metrics(wrong, expected, 1, atol=0.005, rtol=0.01, min_cosine=0.9999)
        assert not result["passed"] and result["violations"] == 1
        assert result["max_tolerance_ratio"] > 1
    result = metrics(np.array([[0.0, 1.0]]), np.array([[1.0, 0.0]]), 1, atol=2, rtol=0, min_cosine=0.9999)
    assert result["violations"] == 0 and not result["passed"]


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_output_fails(board_modules, value):
    result = board_modules["helper"].numeric_metrics(np.array([[value]]), np.array([[1.0]]), 1, atol=0.005, rtol=0.01,
                                                     min_cosine=0.9999)
    assert not result["passed"] and not result["finite"]


@pytest.mark.parametrize("field,value", [("atol", np.nan), ("rtol", -1), ("min_cosine", np.inf)])
def test_invalid_tolerance_fails(board_modules, field, value):
    options = dict(atol=0.005, rtol=0.01, min_cosine=0.9999)
    options[field] = value
    with pytest.raises(ValueError, match="tolerances"):
        board_modules["helper"].numeric_metrics(np.ones((1, 2)), np.ones((1, 2)), 1, **options)
