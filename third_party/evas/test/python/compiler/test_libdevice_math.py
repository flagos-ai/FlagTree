# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""CPU interpreter checks for JIT math algorithms; NumPy is test-only/optional.

This exercises actual Triton tensor arithmetic, without an SDK, torch or device.
Native TTIR/lowering contracts are checked separately in test_language.py.
"""

import importlib.util
from fractions import Fraction

import pytest
import triton.language as tl
from evas_test_support import EVAS_ROOT
from triton import knobs


@pytest.fixture(scope="module")
def math_module():
    pytest.importorskip("numpy")
    source = EVAS_ROOT / "language/evas/libdevice.py"
    spec = importlib.util.spec_from_file_location("evas_math_interpreted", source)
    module = importlib.util.module_from_spec(spec)
    with knobs.runtime.scope():
        knobs.runtime.interpret = True
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def evaluate(math_module):
    import numpy as np
    from triton.runtime.interpreter import TensorHandle, _patch_lang

    def run(name, *values):
        tensors = []
        types = {
            "float32": tl.float32,
            "float64": tl.float64,
            "int32": tl.int32,
            "uint32": tl.uint32,
            "int64": tl.int64,
            "uint64": tl.uint64,
        }
        for value in values:
            data = value if isinstance(value, np.ndarray) else np.asarray(value, dtype=np.float32)
            dtype = types[data.dtype.name]
            tensor_type = tl.block_type(dtype, list(data.shape)) if data.ndim else dtype
            tensors.append(tl.tensor(TensorHandle(data, dtype), tensor_type))
        function = getattr(math_module, name)
        # The device-function interpreter patches core APIs; restore them so
        # subsequent tests still use the native compiler in this process.
        scope = _patch_lang(function.fn)
        try:
            with np.errstate(all="ignore"):
                return function(*tensors).handle.data.copy()
        finally:
            scope.restore()

    return run


def assert_same_fp32(actual, expected):
    import numpy as np
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    finite = ~np.isnan(expected)
    np.testing.assert_array_equal(actual.view(np.uint32)[finite], expected.view(np.uint32)[finite])


def test_division_rounding_is_floating_point_and_toward_zero(evaluate):
    import numpy as np
    rng = np.random.default_rng(173)
    x = rng.integers(0, 2**32, 256, dtype=np.uint32).view(np.float32)
    y = rng.integers(0, 2**32, 256, dtype=np.uint32).view(np.float32)
    x[:8] = [1, -1, 0, -0., 1e-40, 1e38, float("inf"), float("nan")]
    y[:8] = [4, 3, 4, 4, 3, 1e-38, 1, 1]
    with np.errstate(all="ignore"):
        nearest = np.divide(x, y)
    expected = nearest.copy()
    for i, (a, b, q) in enumerate(zip(x, y, nearest)):
        if np.isfinite(a) and np.isfinite(b) and b != 0:
            exact = Fraction(float(a)) / Fraction(float(b))
            if np.isinf(q) or abs(Fraction(float(q))) > abs(exact):
                expected[i] = np.nextafter(q, np.float32(0))
    assert_same_fp32(evaluate("div_rn", x, y), nearest)
    assert_same_fp32(evaluate("div_rz", x, y), expected)
    assert expected[0] == np.float32(0.25)


def test_fmod_matches_fp32_bits_across_exponents_and_special_values(evaluate):
    import numpy as np
    rng = np.random.default_rng(264)
    x = rng.integers(0, 2**32, 1024, dtype=np.uint32).view(np.float32)
    y = rng.integers(0, 2**32, 1024, dtype=np.uint32).view(np.float32)
    x[:8] = [5.5, -5.5, 0, -0., 1e-40, 1e30, float("inf"), 1]
    y[:8] = [2, 2, 1, 1, 3e-41, 3, 2, 0]
    with np.errstate(all="ignore"):
        expected = np.fmod(x, y)
    assert_same_fp32(evaluate("fmod", x, y), expected)


@pytest.mark.parametrize("name", ["trunc", "rint"])
def test_integer_rounding_preserves_ties_and_signed_zero(evaluate, name):
    import numpy as np
    values = np.asarray([
        -0., -0.2, -0.5, -1.5, -2.5, -3.5, 0., 0.2, 0.5, 1.5, 2.5, 3.5, 2**24,
        float("inf"), -float("inf"),
        float("nan")
    ], dtype=np.float32)
    assert_same_fp32(evaluate(name, values), getattr(np, name)(values))


@pytest.mark.parametrize("name", ["sin", "cos", "tan"])
def test_trigonometry_covers_full_fp32_exponent_range(evaluate, name):
    import numpy as np
    rng = np.random.default_rng(685)
    bits = rng.integers(0, 2**32, 1024, dtype=np.uint32)
    values = bits.view(np.float32)
    values[:8] = [0., -0., 1e-40, -1e-40, np.pi / 2, 1e20, np.finfo(np.float32).max, float("inf")]
    with np.errstate(all="ignore"):
        expected = getattr(np, name)(values.astype(np.float64)).astype(np.float32)
    actual = evaluate(name, values)
    np.testing.assert_allclose(actual, expected, rtol=4e-6, atol=1e-7, equal_nan=True)
    if name != "cos":
        np.testing.assert_array_equal(actual[:4].view(np.uint32), values[:4].view(np.uint32))


@pytest.mark.parametrize("name,reference", [("atan", "arctan"), ("acos", "arccos")])
def test_inverse_trigonometry_and_domains(evaluate, name, reference):
    import numpy as np
    values = np.linspace(-1.25, 1.25, 256, dtype=np.float32)
    values[:8] = [0., -0., 1., -1., float("inf"), -float("inf"), float("nan"), 1e-40]
    with np.errstate(all="ignore"):
        expected = getattr(np, reference)(values.astype(np.float64)).astype(np.float32)
    actual = evaluate(name, values)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-7, equal_nan=True)
    if name == "atan":
        assert_same_fp32(actual[:2], values[:2])


def test_atan2_quadrants_infinities_and_zero_signs(evaluate):
    import numpy as np
    axis = np.asarray([0., -0., 1., -1., float("inf"), -float("inf"), float("nan"), 1e-40], dtype=np.float32)
    x, y = np.meshgrid(axis, axis)
    with np.errstate(all="ignore"):
        expected = np.arctan2(y, x)
    actual = evaluate("atan2", y, x)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-7, equal_nan=True)
    zero = expected == 0
    np.testing.assert_array_equal(np.signbit(actual[zero]), np.signbit(expected[zero]))


@pytest.mark.parametrize("dtype", ["int32", "int64", "uint32", "uint64"])
def test_integer_pow_keeps_large_exponent_parity(evaluate, dtype):
    import numpy as np
    signed = dtype.startswith("int")
    powers = [0, 1, 2**24 + 1, -(2**31)] if signed else [0, 1, 2**24 + 1, 2**31]
    exponents = np.asarray(powers, dtype=dtype)
    values = np.asarray([-1., -1., -1., -1.], dtype=np.float32)
    expected = np.asarray([1., -1., -1., 1.], dtype=np.float32)
    assert_same_fp32(evaluate("pow", values, exponents), expected)


@pytest.mark.parametrize("name,reference", [("finitef", "isfinite"), ("isfinited", "isfinite"), ("isinf", "isinf"),
                                            ("isnan", "isnan")])
def test_special_value_predicates(evaluate, name, reference):
    import numpy as np
    values = np.asarray([0., -0., float("inf"), -float("inf"), float("nan"), 1e-40, 1e38, -1e38], dtype=np.float32)
    np.testing.assert_array_equal(evaluate(name, values), getattr(np, reference)(values))
    for scalar in values:
        np.testing.assert_array_equal(evaluate(name, np.asarray(scalar, dtype=np.float32)),
                                      getattr(np, reference)(scalar))
    if name == "isfinited":
        f64 = np.asarray([0., -0., float("inf"), -float("inf"), float("nan"), 1e-300, 1e300, -1e300], dtype=np.float64)
        np.testing.assert_array_equal(evaluate(name, f64), np.isfinite(f64))
