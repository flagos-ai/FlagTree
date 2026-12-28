# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""EVAS device math for JIT compilation; no runtime library is loaded here.

Extern functions emit symbols consumed by EVAS lowering. JIT implementations
use FP32 arithmetic and exact integer bit operations where rounding matters.
Unknown functions may reuse implemented Triton math builtins, never the generic
libdevice interface stubs. These definitions do not initialize the SDK/device.
"""

import triton
import triton.language as tl
from triton.language import core
from triton.language import standard

# Tags a tt.reduce as an arg-index reduction; the backend matches on this
# instead of the reducer body structure.
REDUCE_KIND_ATTR = "evas.reduce_kind"


def libdevice_path():
    return ""


def _extern_unary(symbol, value, semantic):
    return core.extern_elementwise(
        "evas",
        libdevice_path(),
        [value],
        {(tl.float32, ): (symbol, tl.float32)},
        is_pure=True,
        _semantic=semantic,
    )


def _arg_index(arg0, axis, keep_dims, combine, kind, _semantic, _generator):
    keep_dims = core._unwrap_if_constexpr(keep_dims)
    if not isinstance(keep_dims, bool):
        raise TypeError("EVAS arg-index keep_dims must be a compile-time bool")
    arg0 = _semantic.to_tensor(arg0)
    if not arg0.type.is_block():
        raise ValueError("EVAS arg-index reduction expects a block tensor")
    arg0 = core._promote_bfloat16_to_float32(arg0, _semantic=_semantic)
    rank = len(arg0.shape)
    axis = core._unwrap_if_constexpr(axis)
    flattened = axis is None
    if flattened:
        arg0 = core.reshape(arg0, [arg0.numel], _semantic=_semantic)
        axis = 0
    axis = core._wrap_axis(axis, len(arg0.shape))
    _, result = core._reduce_with_indices(arg0, axis, combine, keep_dims=False, _semantic=_semantic,
                                          _generator=_generator)
    # Tag the reduce itself before restoring any singleton dimensions.
    result.handle.set_attr(REDUCE_KIND_ATTR, _semantic.builder.get_string_attr(kind))
    if keep_dims:
        for dimension in ((0, ) * rank if flattened else (axis, )):
            result = core.expand_dims(result, dimension, _semantic=_semantic)
    return result


@core.extern
def argmax(arg0, axis=None, keep_dims=False, _semantic=None, _generator=None):
    """Return the lowest maximum index; axis=None flattens a block in row-major order."""
    return _arg_index(arg0, axis, keep_dims, standard._argmax_combine_tie_break_left, "argmax", _semantic, _generator)


@core.extern
def argmin(arg0, axis=None, keep_dims=False, _semantic=None, _generator=None):
    """Return the lowest minimum index; axis=None flattens a block in row-major order."""
    return _arg_index(arg0, axis, keep_dims, standard._argmin_combine_tie_break_left, "argmin", _semantic, _generator)


@core.extern
def tanh(arg0, _semantic=None):
    return _extern_unary("__evas_tanh_f32", arg0, _semantic)


@triton.jit
def div_rn(x, y):
    return tl.div_rn(x, y)


@triton.jit
def _highest_bit(value):
    """Index of the highest set bit of a nonnegative u32; return zero for zero."""
    leading = value
    shift = tl.full(value.shape, 0, tl.int32)
    for bit in tl.static_range(4, -1, -1):
        step = tl.where((leading >> (1 << bit)) != 0, 1 << bit, 0)
        shift += step
        leading >>= step
    return shift


@triton.jit
def _normalized_float_bits(bits):
    exponent = ((bits >> 23) & 255).to(tl.int32)
    mantissa = (bits & 0x7FFFFF) | tl.where(exponent != 0, 0x800000, 0)
    shift = _highest_bit(mantissa)
    normalized = mantissa << (23 - shift)
    exponent = tl.where(exponent != 0, exponent - 127, shift - 149)
    return normalized, exponent


@triton.jit
def div_rz(x, y):
    x, y = tl.broadcast(tl.cast(x, tl.float32), tl.cast(y, tl.float32))
    result = tl.div_rn(x, y)
    xb = x.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
    yb = y.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
    bits = result.to(tl.uint32, bitcast=True)
    qb = bits & 0x7FFFFFFF
    mx, ex = _normalized_float_bits(xb)
    my, ey = _normalized_float_bits(yb)
    mq, eq = _normalized_float_bits(qb)
    # Compare the exact 48-bit product of normalized significands. This also
    # works for subnormals and avoids requiring an SDK fused multiply-add.
    product_low, product_high = mq * my, tl.umulhi(mq, my)
    shift = tl.minimum(tl.maximum(23 - (eq + ey - ex), 1), 31)
    reference_low, reference_high = mx << shift, mx >> (32 - shift)
    above = (product_low & 65535) > (reference_low & 65535)
    ph, rh = product_low >> 16, reference_low >> 16
    above = (ph > rh) | ((ph == rh) & above)
    above = (product_high > reference_high) | ((product_high == reference_high) & above)
    finite_operands = ((xb >> 23) != 255) & ((yb >> 23) != 255) & (yb != 0)
    adjust = finite_operands & (qb != 0) & (above | (qb == 0x7F800000))
    return (bits - adjust.to(tl.uint32)).to(tl.float32, bitcast=True)


@triton.jit
def _finite_fmod_bits(xb, yb):
    """Unsigned FP32 remainder bits; the caller handles signs and exceptions."""
    ex, ey = ((xb >> 23) & 255).to(tl.int32), ((yb >> 23) & 255).to(tl.int32)
    mx = (xb & 0x7FFFFF) | tl.where(ex != 0, 0x800000, 0)
    my = (yb & 0x7FFFFF) | tl.where(ey != 0, 0x800000, 0)
    denominator = tl.where(my != 0, my, 1).to(tl.uint32)
    remainder = mx.to(tl.uint32) % denominator
    difference = tl.maximum(ex, 1) - tl.maximum(ey, 1)
    remaining = tl.maximum(difference, 0)
    # Each significand has at most 24 bits. Shift at most eight bits before
    # an exact u32 remainder, covering the full finite exponent gap (253).
    for _ in range(32):
        shift = tl.minimum(remaining, 8)
        remainder = (remainder << shift) % denominator
        remaining -= shift
    exponent = _highest_bit(remainder)
    result_exponent = tl.maximum(ey, 1) - 150 + exponent
    normalized = ((result_exponent + 127).to(tl.uint32) << 23) | ((remainder << (23 - exponent)) & 0x7FFFFF)
    subnormal = remainder << tl.minimum(tl.maximum(ey, 1) - 1, 31)
    result_bits = tl.where(result_exponent >= -126, normalized, subnormal)
    return tl.where(remainder != 0, result_bits, 0)


@triton.jit
def fmod(x, y):
    """FP32 remainder with x's sign, including signed zero and subnormals."""
    x, y = tl.broadcast(tl.cast(x, tl.float32), tl.cast(y, tl.float32))
    xb, yb = x.to(tl.uint32, bitcast=True), y.to(tl.uint32, bitcast=True)
    result_bits = _finite_fmod_bits(xb, yb) | (xb & 0x80000000)
    result = result_bits.to(tl.float32, bitcast=True)
    x_high, y_high = (xb >> 16) & 32767, (yb >> 16) & 32767
    smaller = (x_high < y_high) | ((x_high == y_high) & ((xb & 65535) < (yb & 65535)))
    result = tl.where(smaller, x, result)
    ex, ey = ((xb >> 23) & 255).to(tl.int32), ((yb >> 23) & 255).to(tl.int32)
    invalid = ((yb & 0x7FFFFFFF) == 0) | (ex == 255) | ((ey == 255) & ((yb & 0x7FFFFF) != 0))
    return tl.where(invalid, float("nan"), result)


@triton.jit
def trunc(x):
    return tl.where(x >= 0, tl.floor(x), tl.ceil(x))


@triton.jit
def rint(x):
    x = tl.cast(x, tl.float32)
    magnitude = tl.abs(x)
    lower = tl.floor(magnitude)
    fraction = magnitude - lower
    odd = lower - 2.0 * tl.floor(lower * 0.5) != 0
    increment = (fraction > 0.5) | ((fraction == 0.5) & odd)
    result = tl.where(increment, lower + 1.0, lower)
    sign = x.to(tl.int32, bitcast=True) & -2147483648
    return (result.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)


@core.extern
def _pow_float(arg0, arg1, _semantic=None):
    return core.extern_elementwise(
        "evas",
        libdevice_path(),
        [arg0, arg1],
        {(core.dtype("fp32"), core.dtype("fp32")): ("__evas_pow_f32", core.dtype("fp32"))},
        is_pure=True,
        _semantic=_semantic,
    )


@triton.jit
def pow(arg0, arg1):
    base = tl.cast(arg0, tl.float32)
    exponent = core.to_tensor(arg1)
    if exponent.dtype.is_int():
        width: tl.constexpr = exponent.dtype.primitive_bitwidth
        negative = exponent < 0
        # Negating INT_MIN wraps to its unsigned magnitude. Keep the original
        # integer exponent so odd powers remain exact above the fp32 range.
        magnitude_type: tl.constexpr = tl.uint64 if width > 32 else tl.uint32
        magnitude = tl.where(negative, -exponent, exponent).to(magnitude_type)
        base = tl.where(negative, tl.div_rn(1.0, base), base)
        result = tl.full(base.shape, 1.0, tl.float32)
        for _ in tl.static_range(width):
            result = tl.where((magnitude & 1) != 0, result * base, result)
            base *= base
            magnitude = magnitude >> 1
        return result
    else:
        return _pow_float(base, exponent.to(tl.float32))


@triton.jit
def _multiply_u24_u32(a, b: core.constexpr):
    # Exact low/high words without requiring vector i64 arithmetic.
    a0, a1 = a & 65535, a >> 16
    b0, b1 = b & 65535, b >> 16
    p00, p01, p10, p11 = a0 * b0, a0 * b1, a1 * b0, a1 * b1
    middle = (p00 >> 16) + (p01 & 65535) + (p10 & 65535)
    low = (p00 & 65535) | (middle << 16)
    high = p11 + (p01 >> 16) + (p10 >> 16) + (middle >> 16)
    return low, high


@triton.jit
def _word_window(words, shift):
    index = shift >> 5
    offset = shift & 31
    low = tl.full(shift.shape, 0, tl.uint32)
    high = tl.full(shift.shape, 0, tl.uint32)
    for i in tl.static_range(len(words)):
        low = tl.where(index == i, words[i], low)
        high = tl.where(index + 1 == i, words[i], high)
    # Avoid even an unselected shift by 32: it is undefined in integer IR.
    upper = high << ((32 - offset) & 31)
    return (low >> offset) | tl.where(offset == 0, 0, upper)


@triton.jit
def _multiply_two_over_pi(significand):
    """Multiply a 24-bit significand by fixed-point 2/pi, as nine u32 words."""
    constants: tl.constexpr = (
        0xDEBBC561,
        0xFE5163AB,
        0x3C439041,
        0xDB629599,
        0xF534DDC0,
        0xFC2757D1,
        0x4E441529,
        0xA2F9836E,
    )
    words = ()
    carry = tl.full(significand.shape, 0, tl.uint32)
    for i in tl.static_range(8):
        low, high = _multiply_u24_u32(significand, constants[i])
        total = low + carry
        carry_bit = ((low & carry) | ((low | carry) & (total ^ 0xFFFFFFFF))) >> 31
        carry = high + carry_bit
        words += (total, )
    words += (carry, )
    return words


@triton.jit
def _reduce_pi_over_two(magnitude):
    # Payne-Hanek reduction for the entire finite fp32 range. Multiplying the
    # 24-bit significand by a 256-bit fixed-point 2/pi retains the fractional
    # part even when the integer quotient has more bits than fp32 can hold.
    bits = magnitude.to(tl.uint32, bitcast=True)
    exponent = ((bits >> 23) & 255).to(tl.int32)
    significand = (bits & 8388607) | 8388608
    words = _multiply_two_over_pi(significand)
    shift = 406 - exponent
    integer = _word_window(words, shift)
    fraction_hi = _word_window(words, shift - 32)
    fraction_lo = _word_window(words, shift - 64)
    round_up = fraction_hi >> 31
    quotient = (integer + round_up) & 3
    # Complement before conversion for values near the next integer. Forming
    # float(fraction)-1 instead would erase the distance to a tangent pole.
    complement_lo = (fraction_lo ^ 0xFFFFFFFF) + 1
    complement_hi = (fraction_hi ^ 0xFFFFFFFF) + (fraction_lo == 0).to(tl.uint32)
    high = tl.where(round_up != 0, complement_hi, fraction_hi)
    low = tl.where(round_up != 0, complement_lo, fraction_lo)
    fraction = high.to(tl.float32) * 2.3283064365386963e-10
    fraction += low.to(tl.float32) * 5.421010862427522e-20
    fraction = tl.where(round_up != 0, -fraction, fraction)
    reduced = fraction * 1.5707963267948966
    small = magnitude <= 0.7853981633974483
    return tl.where(small, magnitude, reduced), tl.where(small, 0, quotient)


@triton.jit
def _sincos_polynomial(reduced):
    # The ISA sine itself quantizes tiny angles to zero. Evaluate on the
    # reduced [-pi/4, pi/4] interval instead of calling it at a pole distance.
    square = reduced * reduced
    sine_poly = 1.0 / 6227020800.0
    sine_poly = -1.0 / 39916800.0 + square * sine_poly
    sine_poly = 1.0 / 362880.0 + square * sine_poly
    sine_poly = -1.0 / 5040.0 + square * sine_poly
    sine_poly = 1.0 / 120.0 + square * sine_poly
    sine_poly = -1.0 / 6.0 + square * sine_poly
    sine = reduced + reduced * square * sine_poly
    cosine_poly = 1.0 / 479001600.0
    cosine_poly = -1.0 / 3628800.0 + square * cosine_poly
    cosine_poly = 1.0 / 40320.0 + square * cosine_poly
    cosine_poly = -1.0 / 720.0 + square * cosine_poly
    cosine_poly = 1.0 / 24.0 + square * cosine_poly
    cosine_poly = -0.5 + square * cosine_poly
    cosine = 1.0 + square * cosine_poly
    return sine, cosine


@triton.jit
def sin(x):
    x = tl.cast(x, tl.float32)
    magnitude = tl.abs(x)
    reduced, quadrant = _reduce_pi_over_two(magnitude)
    sine, cosine = _sincos_polynomial(reduced)
    result = tl.where((quadrant & 1) != 0, cosine, sine)
    result = tl.where(magnitude < 0.000244140625, magnitude, result)
    sign = (x.to(tl.int32, bitcast=True) & -2147483648) ^ ((quadrant & 2).to(tl.int32) << 30)
    result = (result.to(tl.int32, bitcast=True) ^ sign).to(tl.float32, bitcast=True)
    return tl.where(magnitude < float("inf"), result, float("nan"))


@triton.jit
def cos(x):
    x = tl.cast(x, tl.float32)
    magnitude = tl.abs(x)
    reduced, quadrant = _reduce_pi_over_two(magnitude)
    sine, cosine = _sincos_polynomial(reduced)
    result = tl.where((quadrant & 1) != 0, sine, cosine)
    negative = (quadrant == 1) | (quadrant == 2)
    sign = negative.to(tl.int32) << 31
    result = (result.to(tl.int32, bitcast=True) ^ sign).to(tl.float32, bitcast=True)
    return tl.where(magnitude < float("inf"), result, float("nan"))


@triton.jit
def tan(x):
    x = tl.cast(x, tl.float32)
    magnitude = tl.abs(x)
    reduced, quadrant = _reduce_pi_over_two(magnitude)
    sine, cosine = _sincos_polynomial(reduced)
    base = tl.div_rn(sine, cosine)
    result = tl.where((quadrant & 1) != 0, -1.0 / base, base)
    # Preserve tiny arguments, including subnormals and signed zero.
    result = tl.where(magnitude < 0.000244140625, magnitude, result)
    sign = x.to(tl.int32, bitcast=True) & -2147483648
    result = (result.to(tl.int32, bitcast=True) ^ sign).to(tl.float32, bitcast=True)
    return tl.where(magnitude < float("inf"), result, float("nan"))


@core.extern
def asin(arg0, _semantic=None):
    return _extern_unary("__evas_asin_f32", arg0, _semantic)


@core.extern
def log10(arg0, _semantic=None):
    return _extern_unary("__evas_log10_f32", arg0, _semantic)


@triton.jit
def atan(x):
    x = tl.cast(x, tl.float32)
    magnitude = tl.abs(x)
    reciprocal = magnitude > 1.0
    reduced = tl.where(reciprocal, 1.0 / magnitude, magnitude)
    shift = reduced > 0.414213562373095
    reduced = tl.where(shift, (reduced - 1.0) / (reduced + 1.0), reduced)
    square = reduced * reduced
    # The reduced argument is bounded by tan(pi/8). The alternating series
    # through degree 19 has error below 4e-10 on this interval.
    poly = -1.0 / 19.0
    poly = 1.0 / 17.0 + square * poly
    poly = -1.0 / 15.0 + square * poly
    poly = 1.0 / 13.0 + square * poly
    poly = -1.0 / 11.0 + square * poly
    poly = 1.0 / 9.0 + square * poly
    poly = -1.0 / 7.0 + square * poly
    poly = 1.0 / 5.0 + square * poly
    poly = -1.0 / 3.0 + square * poly
    result = reduced + reduced * square * poly
    result = tl.where(shift, 0.7853981633974483 + result, result)
    result = tl.where(reciprocal, 1.5707963267948966 - result, result)
    sign = x.to(tl.int32, bitcast=True) & -2147483648
    return (result.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)


@triton.jit
def acos(x):
    x = tl.cast(x, tl.float32)
    magnitude = tl.abs(x)
    # Use |x| to keep the ratio bounded, including near both endpoints.
    angle = 2.0 * atan(tl.sqrt((1.0 - magnitude) / (1.0 + magnitude)))
    return tl.where(x < 0, 3.141592653589793 - angle, angle)


@triton.jit
def atan2(y, x):
    x = tl.cast(x, tl.float32)
    y = tl.cast(y, tl.float32)
    ratio = tl.abs(y / x)
    ratio = tl.where((tl.abs(x) == float("inf")) & (tl.abs(y) == float("inf")), 1.0, ratio)
    ratio = tl.where(y == 0, 0.0, ratio)
    angle = atan(ratio)
    angle = tl.where(x.to(tl.int32, bitcast=True) < 0, 3.141592653589793 - angle, angle)
    angle = tl.where((x != x) | (y != y), x + y, angle)
    sign = y.to(tl.int32, bitcast=True) & -2147483648
    return (angle.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)


# Classify IEEE-754 special values via unsigned bitcasts rather than float
# self-comparisons (`x != x`, `abs(x) == inf`): EVAS device C++ compiles with
# `-ffast-math` (which implies `-ffinite-math-only`) and would otherwise fold
# scalar or tensor NaN/Inf checks away. Masking off the sign bit leaves:
#   abs_bits <  inf_bits  <=> finite (including +-0 and subnormals)
#   abs_bits == inf_bits  <=> +-inf
#   abs_bits >  inf_bits  <=> NaN (quiet or signaling)
@triton.jit
def _abs_float_bits(x):
    if x.dtype == tl.float64:
        return x.to(tl.uint64, bitcast=True) & 0x7FFFFFFFFFFFFFFF
    return tl.cast(x, tl.float32).to(tl.uint32, bitcast=True) & 0x7FFFFFFF


@triton.jit
def _inf_bits(x):
    return 0x7FF0000000000000 if x.dtype == tl.float64 else 0x7F800000


@triton.jit
def finitef(x):
    """Return True for finite float32 values (immune to -ffast-math)."""
    return _abs_float_bits(x) < _inf_bits(x)


@triton.jit
def isfinited(x):
    """Return True for finite float64 (or promoted float32) values."""
    return _abs_float_bits(x) < _inf_bits(x)


@triton.jit
def isinf(x):
    """Return True for +-infinity (immune to -ffast-math)."""
    return _abs_float_bits(x) == _inf_bits(x)


@triton.jit
def isnan(x):
    """Return True for NaN payloads (immune to -ffast-math)."""
    return _abs_float_bits(x) > _inf_bits(x)


def __getattr__(name):
    try:
        return getattr(tl.math, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


@core.extern
def sigmoid(arg0, _semantic=None):
    return _extern_unary("__evas_sigmoid_f32", arg0, _semantic)


@core.extern
def gelu_none(arg0, _semantic=None):
    return _extern_unary("__evas_gelu_none_f32", arg0, _semantic)


@core.extern
def gelu_tanh(arg0, _semantic=None):
    return _extern_unary("__evas_gelu_tanh_f32", arg0, _semantic)


@core.extern
def relu(arg0, _semantic=None):
    return _extern_unary("__evas_relu_f32", arg0, _semantic)
