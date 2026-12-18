from __future__ import annotations  # remove after python 3.11
import math
import warnings

from typing import List, Optional, Sequence, Tuple, TypeVar, Generic, Type
import numbers

from triton.backends.ascend.utils import is_ascend_910b_arch
from triton.runtime import driver

from .._C.libtriton import ir
from . import core as tl

from . import is_compile_on_910_95

T = TypeVar('T')
TensorTy = TypeVar('TensorTy')


class IncompatibleTypeErrorImpl(Exception):

    def __init__(self, type_a, type_b):
        self.type_a = type_a
        self.type_b = type_b
        self.message = "invalid operands of type " + self.type_a.__repr__() + " and " + self.type_b.__repr__()
        super(IncompatibleTypeErrorImpl, self).__init__(self.message)


class TritonSemantic(Generic[TensorTy]):
    tensor: Type[TensorTy] = tl.tensor
    lang = tl

    builder: ir.builder

    def __init__(self, builder):
        self.builder = builder

    def _reject_fp8_compute_910b(self, scalar_ty: tl.dtype, op_name: str) -> None:
        if scalar_ty.is_fp8() and is_ascend_910b_arch(self.builder.options.arch):
            raise ValueError(f"FP8 elementwise {op_name} is not supported on Ascend 910B/910C; "
                             "cast to float16/bfloat16/float32 first")

# ===----------------------------------------------------------------------===##
# Programming Model
# ===----------------------------------------------------------------------===##

    def program_id(self, axis: int) -> TensorTy:
        if axis not in (0, 1, 2):
            raise ValueError(f"program_id axis must be 0, 1, or 2 but got {axis}")
        return self.tensor(self.builder.create_get_program_id(axis), tl.int32)

    def num_programs(self, axis: int) -> TensorTy:
        if axis not in (0, 1, 2):
            raise ValueError(f"num_programs axis must be 0, 1, or 2 but got {axis}")
        return self.tensor(self.builder.create_get_num_programs(axis), tl.int32)

# ===----------------------------------------------------------------------===//
#                               Implicit Casting Utilities
# ===----------------------------------------------------------------------===//

    def integer_promote_impl(self, a_ty: tl.dtype, b_ty: tl.dtype) -> tl.dtype:
        a_rank = a_ty.int_bitwidth
        b_rank = b_ty.int_bitwidth
        a_sn = a_ty.int_signedness
        b_sn = b_ty.int_signedness
        # Rules for signedness taken from "Usual arithmetic conversions" on
        # https://en.cppreference.com/w/c/language/conversion.
        if a_sn == b_sn:
            return a_ty if a_rank > b_rank else b_ty
        elif a_sn == tl.dtype.SIGNEDNESS.UNSIGNED:
            return a_ty if a_rank >= b_rank else b_ty
        elif b_sn == tl.dtype.SIGNEDNESS.UNSIGNED:
            return b_ty if b_rank >= a_rank else a_ty
        raise TypeError(f"unexpected signedness {a_sn} and {b_sn}")

    def computation_type_impl(self, a_ty: tl.dtype, a_is_scalar: bool, b_ty: tl.dtype, b_is_scalar: bool,
                              div_or_mod: bool) -> tl.dtype:
        # 0) For scalars we follow semantics similar to PyTorch, namely:
        # - If the scalar is of a lower or equal kind (bool < uint < int < fp),
        #   it doesn't participate in the promotion
        if a_is_scalar != b_is_scalar:
            scalar_ty, tensor_ty = (a_ty, b_ty) if a_is_scalar else (b_ty, a_ty)
            if scalar_ty.kind().value <= tensor_ty.kind().value:
                # Upcast because of 3) and 4) below!
                if div_or_mod and (tensor_ty in (tl.float16, tl.bfloat16)):
                    return tl.float32
                return tensor_ty

        # 1) if one operand is double, the other is implicitly
        #    converted to double
        if a_ty.is_fp64() or b_ty.is_fp64():
            return tl.float64
        # 2) if one operand is float, the other is implicitly
        #    converted to float
        if a_ty.is_fp32() or b_ty.is_fp32():
            return tl.float32
        # 3 ) if one operand is half, the other is implicitly converted to half
        #     unless we're doing / or %, which do not exist natively in PTX for fp16.
        #     Supported PTX op: add, sub, mul, fma, neg, abs, min, max, tanh, ex2, setp
        if a_ty.is_fp16() or b_ty.is_fp16():
            if div_or_mod:
                return tl.float32
            else:
                return tl.float16
        # 4) return bf16 only if both operands are of bf16
        if a_ty.is_bf16() and b_ty.is_bf16():
            if div_or_mod:
                return tl.float32
            else:
                return tl.bfloat16
        if a_ty.is_bf16() or b_ty.is_bf16():
            return tl.float32
        # 5) return fp16 if operands are different fp8
        if a_ty.is_fp8() and b_ty.is_fp8():
            return a_ty if a_ty == b_ty else tl.float16
        if not a_ty.is_int() or not b_ty.is_int():
            raise TypeError(f"unexpected type {a_ty} and {b_ty}")
        # 6 ) both operands are integer and undergo
        #    integer promotion
        if div_or_mod and a_ty.int_signedness != b_ty.int_signedness:
            raise TypeError("Cannot use /, #, or % with " + a_ty.__repr__() + " and " + b_ty.__repr__() +
                            " because they have different signedness;"
                            "this is unlikely to result in a useful answer. Cast them to the same signedness.")
        return self.integer_promote_impl(a_ty, b_ty)

    def to_tensor(self, x, check_type: bool = True):
        if isinstance(x, bool):
            return self.tensor(self.builder.get_int1(x), tl.int1)
        # Note: compile-time const integers are represented by unsigned values
        elif isinstance(x, int):
            if -2**31 <= x < 2**31:
                dtype = tl.int32
            elif 2**31 <= x < 2**32:
                dtype = tl.uint32
            elif -2**63 <= x < 2**63:
                dtype = tl.int64
            elif 2**63 <= x < 2**64:
                dtype = tl.uint64
            else:
                raise ValueError(f'Nonrepresentable integer {x}.')
            return self.scalar_constant(x, dtype=dtype)
        elif isinstance(x, float):
            min_float32 = 2**-126
            max_float32 = (2 - 2**-23) * 2**127
            abs_x = __builtins__['abs'](x)
            if abs_x == float("inf") or\
               abs_x == 0.0 or \
               x != x or \
               min_float32 <= abs_x <= max_float32:
                dtype = tl.float32
            else:
                dtype = tl.float64
            return self.scalar_constant(x, dtype=dtype)

        elif isinstance(x, tl.constexpr):
            return self.to_tensor(x.value)
        elif isinstance(x, self.tensor):
            return x
        if check_type:
            raise TypeError(f"cannot convert {x} of type {type(x)} to tensor")
        return x

# ===----------------------------------------------------------------------===//
#                               Binary Operators
# ===----------------------------------------------------------------------===//

    def check_ptr_type_impl(self, type_a: tl.dtype, type_b: tl.dtype, allow_ptr_a: bool) -> None:
        if type_a.is_ptr():
            if not allow_ptr_a:
                raise IncompatibleTypeErrorImpl(type_a, type_b)
            # T* + U* with T != U
            if type_b.is_ptr() and (type_a != type_b):
                raise IncompatibleTypeErrorImpl(type_a, type_b)
            # T* + float
            if type_b.is_floating():
                raise IncompatibleTypeErrorImpl(type_a, type_b)

    def binary_op_type_checking_impl(self, lhs: TensorTy | numbers.Number, rhs: TensorTy | numbers.Number,
                                     allow_lhs_ptr=False, allow_rhs_ptr=False, arithmetic_check=True,
                                     div_or_mod=False) -> Tuple[TensorTy, TensorTy]:
        lhs_is_scalar = isinstance(lhs, numbers.Number)
        rhs_is_scalar = isinstance(rhs, numbers.Number)
        if lhs_is_scalar:
            lhs_scalar = lhs
            lhs = self.to_tensor(lhs)
        if rhs_is_scalar:
            rhs_scalar = rhs
            rhs = self.to_tensor(rhs)

        # implicit typecasting
        lhs_sca_ty = lhs.type.scalar
        rhs_sca_ty = rhs.type.scalar
        self.check_ptr_type_impl(lhs_sca_ty, rhs_sca_ty, allow_lhs_ptr)
        self.check_ptr_type_impl(rhs_sca_ty, lhs_sca_ty, allow_rhs_ptr)
        if arithmetic_check and not lhs_sca_ty.is_ptr() and not rhs_sca_ty.is_ptr():
            ret_sca_ty = self.computation_type_impl(lhs_sca_ty, lhs_is_scalar, rhs_sca_ty, rhs_is_scalar, div_or_mod)
            if (lhs_is_scalar and lhs_scalar < 0 and ret_sca_ty.is_int_unsigned()
                    or rhs_is_scalar and rhs_scalar < 0 and ret_sca_ty.is_int_unsigned()):
                raise ValueError("Cannot perform a binary operation between an unsigned tensor and a negative scalar. "
                                 "Perform a explicit cast on one of them.")
            if ret_sca_ty.is_int():
                if lhs_is_scalar and not (ret_sca_ty.get_int_min_value() <= lhs_scalar <=
                                          ret_sca_ty.get_int_max_value()):
                    raise ValueError(f"Scalar {lhs_scalar} is out of range for type {ret_sca_ty}")
                if rhs_is_scalar and not (ret_sca_ty.get_int_min_value() <= rhs_scalar <=
                                          ret_sca_ty.get_int_max_value()):
                    raise ValueError(f"Scalar {rhs_scalar} is out of range for type {ret_sca_ty}")
            lhs = self.scalar_constant(lhs_scalar, dtype=ret_sca_ty) if lhs_is_scalar else self.cast(lhs, ret_sca_ty)
            rhs = self.scalar_constant(rhs_scalar, dtype=ret_sca_ty) if rhs_is_scalar else self.cast(rhs, ret_sca_ty)

        # implicit broadcasting
        lhs, rhs = self.broadcast_impl_value(lhs, rhs)
        return lhs, rhs

    def binary_op_sanitize_overflow_impl(self, lhs: TensorTy, rhs: TensorTy, binary_op: callable):
        if lhs.type.scalar.int_bitwidth >= 64 or not self.builder.options.sanitize_overflow:
            return
        lhs_sca_ty = lhs.type.scalar
        rhs_sca_ty = rhs.type.scalar
        assert lhs_sca_ty == rhs_sca_ty
        assert lhs_sca_ty.is_int()
        lhs = self.cast(lhs, tl.int64)
        rhs = self.cast(rhs, tl.int64)
        ret = binary_op(lhs, rhs, False)
        max_value = lhs_sca_ty.get_int_max_value()
        max_value = self.scalar_constant(max_value, tl.int64)
        min_value = lhs_sca_ty.get_int_min_value()
        min_value = self.scalar_constant(min_value, tl.int64)
        cond = self.and_(self.less_equal(ret, max_value), self.greater_equal(ret, min_value))
        msg = f"int{lhs_sca_ty.int_bitwidth} overflow detected for operation {binary_op.__name__}"
        self.device_assert(cond, msg, None)

    def add(self, input: TensorTy | numbers.Number, other: TensorTy | numbers.Number,
            sanitize_overflow: bool) -> TensorTy:
        input, other = self.binary_op_type_checking_impl(input, other, True, True)
        input_scalar_ty = input.type.scalar
        other_scalar_ty = other.type.scalar
        if input_scalar_ty.is_ptr() and other_scalar_ty.is_ptr():
            raise TypeError("cannot add pointers together")

        # offset + ptr
        # ptr + offset
        if other_scalar_ty.is_ptr() and not input_scalar_ty.is_ptr():
            input, other = other, input
            input_scalar_ty = input.type.scalar
            other_scalar_ty = other.type.scalar
        if input_scalar_ty.is_ptr():
            other_handle = other.handle
            if other.dtype.is_int_unsigned() and other.dtype.int_bitwidth < 64:
                # addptr treats offset as signed. Zero-extend unsigned offsets to ensure they're positive
                other_handle = self.cast(other, tl.int64).handle
            return self.tensor(self.builder.create_addptr(input.handle, other_handle), input.type)
        # float + float
        elif input_scalar_ty.is_floating():
            self._reject_fp8_compute_910b(input_scalar_ty, "add")
            return self.tensor(self.builder.create_fadd(input.handle, other.handle), input.type)
        # int + int
        elif input_scalar_ty.is_int():
            if sanitize_overflow:
                self.binary_op_sanitize_overflow_impl(input, other, self.add)
            return self.tensor(self.builder.create_add(input.handle, other.handle), input.type)
        raise TypeError(f"unexpected type {input_scalar_ty}")

    def sub(self, input: TensorTy | numbers.Number, other: TensorTy | numbers.Number,
            sanitize_overflow: bool) -> TensorTy:
        input, other = self.binary_op_type_checking_impl(input, other, True, False)
        scalar_ty = input.type.scalar
        # ptr - offset
        if scalar_ty.is_ptr():
            return self.add(input, self.minus(other), sanitize_overflow=False)
        # float - float
        if scalar_ty.is_floating():
            self._reject_fp8_compute_910b(scalar_ty, "sub")
            return self.tensor(self.builder.create_fsub(input.handle, other.handle), input.type)
        # int - int
        elif scalar_ty.is_int():
            if sanitize_overflow:
                self.binary_op_sanitize_overflow_impl(input, other, self.sub)
            return self.tensor(self.builder.create_sub(input.handle, other.handle), input.type)
        raise TypeError(f"unexpected type {scalar_ty}")

    def mul(self, input: TensorTy | numbers.Number, other: TensorTy | numbers.Number,
            sanitize_overflow: bool) -> TensorTy:
        input, other = self.binary_op_type_checking_impl(input, other)
        scalar_ty = input.type.scalar
        # float * float
        if scalar_ty.is_floating():
            self._reject_fp8_compute_910b(scalar_ty, "mul")
            return self.tensor(self.builder.create_fmul(input.handle, other.handle), input.type)
        # int * int
        elif scalar_ty.is_int():
            if sanitize_overflow:
                self.binary_op_sanitize_overflow_impl(input, other, self.mul)
            return self.tensor(self.builder.create_mul(input.handle, other.handle), input.type)
        raise TypeError(f"unexpected type {scalar_ty}")

    def truediv(self, input: TensorTy | numbers.Number, other: TensorTy | numbers.Number) -> TensorTy:
        input, other = self.binary_op_type_checking_impl(input, other, False, False, True, True)
        input_scalar_ty = input.type.scalar
        other_scalar_ty = other.type.scalar
        # float / int
        if input_scalar_ty.is_floating() and other_scalar_ty.is_int():
            other = self.cast(other, input_scalar_ty)
        # int / float
        elif input_scalar_ty.is_int() and other_scalar_ty.is_floating():
            input = self.cast(input, other_scalar_ty)
        # int / int (cast to tl.float32)
        elif input_scalar_ty.is_int() and other_scalar_ty.is_int():
            input = self.cast(input, tl.float32)
            other = self.cast(other, tl.float32)
        # float / float (cast to the highest exponent type)
        elif input_scalar_ty.is_floating() and other_scalar_ty.is_floating():
            if input_scalar_ty.fp_mantissa_width > other_scalar_ty.fp_mantissa_width:
                other = self.cast(other, input_scalar_ty)
            else:
                input = self.cast(input, other_scalar_ty)
        # unreachable
        else:
            raise TypeError(f"unexpected type {input_scalar_ty}")
        self._reject_fp8_compute_910b(input.type.scalar, "truediv")
        return self.tensor(self.builder.create_fdiv(input.handle, other.handle), input.type)

    def floordiv(self, input: TensorTy | numbers.Number, other: TensorTy | numbers.Number) -> TensorTy:
        input, other = self.binary_op_type_checking_impl(input, other, False, False, True, True)
        input_scalar_ty = input.type.scalar
        other_scalar_ty = other.type.scalar
        if input_scalar_ty.is_int() and other_scalar_ty.is_int():
            ret_ty = self.integer_promote_impl(input_scalar_ty, other_scalar_ty)
            input = self.cast(input, ret_ty)
            other = self.cast(other, ret_ty)
            if ret_ty.is_int_signed():
                return self.tensor(self.builder.create_sdiv(input.handle, other.handle), input.type)
            else:
                return self.tensor(self.builder.create_udiv(input.handle, other.handle), input.type)
        raise TypeError(f"unexpected type {input_scalar_ty}")

    def fdiv(self, input: TensorTy | numbers.Number, other: TensorTy | numbers.Number, ieee_rounding: bool) -> TensorTy:
        input_scalar_ty = input.type.scalar
        other_scalar_ty = other.type.scalar
        if not input_scalar_ty.is_floating() or not other_scalar_ty.is_floating():
            raise TypeError("both operands of fdiv must have floating scalar type")
        input, other = self.binary_op_type_checking_impl(input, other, False, False, False, True)
        self._reject_fp8_compute_910b(input.type.scalar, "fdiv")
        ret = self.builder.create_fdiv(input.handle, other.handle)
        return self.tensor(ret, input.type)

    def mod(self, input: TensorTy | numbers.Number, other: TensorTy | numbers.Number) -> TensorTy:
        input, other = self.binary_op_type_checking_impl(input, other, False, False, True, True)
        scalar_ty = input.type.scalar
        other_scalar_ty = other.type.scalar
        # float % float
        if scalar_ty.is_floating():
            self._reject_fp8_compute_910b(scalar_ty, "mod")
            # input - input.div(other, rounding_mode="floor") * other
            return self.tensor(self.builder.create_frem(input.handle, other.handle), input.type)
        # % int
        elif scalar_ty.is_int():
            if scalar_ty.int_signedness != other_scalar_ty.int_signedness:
                raise TypeError("Cannot mod " + scalar_ty.__repr__() + " by " + other_scalar_ty.__repr__() + " "
                                "because they have different signedness;"
                                "this is unlikely to result in a useful answer. Cast them to the same signedness.")
            if hasattr(input, 'was_bool_to_int8'):
                false_val = self.builder.get_int1(False)
                return self.tensor(false_val, tl.int1)
            if scalar_ty.is_int_signed():
                return self.tensor(self.builder.create_srem(input.handle, other.handle), input.type)
            else:
                return self.tensor(self.builder.create_urem(input.handle, other.handle), input.type)
        raise TypeError(f"unexpected type {scalar_ty}")

##############
# other arithmetic ops
##############

    def minimum(self, x: TensorTy, y: TensorTy, propagate_nan: tl.PropagateNan):
        x, y = self.binary_op_type_checking_impl(x, y)
        dtype = x.dtype
        if dtype.is_floating():
            self._reject_fp8_compute_910b(dtype, "minimum")
            if propagate_nan == tl.PropagateNan.ALL:
                return self.tensor(self.builder.create_minimumf(x.handle, y.handle), x.type)
            elif propagate_nan == tl.PropagateNan.NONE:
                return self.tensor(self.builder.create_minnumf(x.handle, y.handle), x.type)
            else:
                raise ValueError(f"Unexpected propagate_nan {propagate_nan}")
        elif dtype.is_int_signed():
            return self.tensor(self.builder.create_minsi(x.handle, y.handle), x.type)
        elif dtype.is_int_unsigned():
            return self.tensor(self.builder.create_minui(x.handle, y.handle), x.type)
        else:
            raise TypeError(f"Unexpected dtype {dtype}")

    def maximum(self, x: TensorTy, y: TensorTy, propagate_nan: tl.PropagateNan):
        x, y = self.binary_op_type_checking_impl(x, y)
        dtype = x.dtype
        if dtype.is_floating():
            self._reject_fp8_compute_910b(dtype, "maximum")
            if propagate_nan == tl.PropagateNan.ALL:
                return self.tensor(self.builder.create_maximumf(x.handle, y.handle), x.type)
            elif propagate_nan == tl.PropagateNan.NONE:
                return self.tensor(self.builder.create_maxnumf(x.handle, y.handle), x.type)
            else:
                raise ValueError(f"Unexpected propagate_nan {propagate_nan}")
        elif dtype.is_int_signed():
            return self.tensor(self.builder.create_maxsi(x.handle, y.handle), x.type)
        elif dtype.is_int_unsigned():
            return self.tensor(self.builder.create_maxui(x.handle, y.handle), x.type)
        else:
            raise TypeError(f"Unexpected dtype {dtype}")

    def clamp(self, x: TensorTy, min: TensorTy, max: TensorTy, propagate_nan: tl.PropagateNan):
        min, max = self.binary_op_type_checking_impl(min, max)
        x, min = self.binary_op_type_checking_impl(x, min)
        x, max = self.binary_op_type_checking_impl(x, max)

        dtype = x.dtype
        if dtype.is_floating():
            self._reject_fp8_compute_910b(dtype, "clamp")
            return self.tensor(self.builder.create_clampf(x.handle, min.handle, max.handle, propagate_nan), x.type)
        else:
            raise TypeError(f"Unexpected dtype {dtype}. Only floating point clamp is supported")

##############
# bitwise ops
##############

    def bitwise_op_type_checking_impl(self, input: TensorTy, other: TensorTy) -> Tuple[TensorTy, TensorTy]:
        input, other = self.binary_op_type_checking_impl(input, other)
        input_sca_ty = input.type.scalar
        other_sca_ty = other.type.scalar
        if not input_sca_ty.is_int() or not other_sca_ty.is_int():
            raise IncompatibleTypeErrorImpl(input_sca_ty, other_sca_ty)
        ret_sca_ty = self.integer_promote_impl(input_sca_ty, other_sca_ty)
        if ret_sca_ty != input_sca_ty:
            input = self.cast(input, ret_sca_ty)
        if ret_sca_ty != other_sca_ty:
            other = self.cast(other, ret_sca_ty)
        return input, other

    def and_(self, input: TensorTy, other: TensorTy) -> TensorTy:
        input, other = self.bitwise_op_type_checking_impl(input, other)
        return self.tensor(self.builder.create_and(input.handle, other.handle), input.type)

    def or_(self, input: TensorTy, other: TensorTy) -> TensorTy:
        input, other = self.bitwise_op_type_checking_impl(input, other)
        return self.tensor(self.builder.create_or(input.handle, other.handle), input.type)

    def xor_(self, input: TensorTy, other: TensorTy) -> TensorTy:
        input, other = self.bitwise_op_type_checking_impl(input, other)
        return self.tensor(self.builder.create_xor(input.handle, other.handle), input.type)

    def logical_and(self, input: TensorTy, other: TensorTy) -> TensorTy:
        dst_sca_ty = tl.dtype("int1")
        dst_bits = dst_sca_ty.primitive_bitwidth
        if hasattr(input, 'was_bool_to_int8'):
            assert input.type.scalar.is_int8(), "input wat bool to int8. However, input.type is not int8."
            input = self.cast(input, tl.int1)
        if not input.type.is_int1():
            src_sca_ty = input.type.scalar
            src_bits = src_sca_ty.primitive_bitwidth
            if src_bits == dst_bits or src_sca_ty.is_ptr() or dst_sca_ty.is_ptr():
                input = self.bitcast(input, tl.int1)
            else:
                input = self.not_equal(input, 0)
        if hasattr(other, 'was_bool_to_int8'):
            assert other.type.scalar.is_int8(), "Other input wat bool to int8. However, other input.type is not int8."
            other = self.cast(other, tl.int1)
        if not other.type.is_int1():
            src_sca_ty = other.type.scalar
            src_bits = src_sca_ty.primitive_bitwidth
            if src_bits == dst_bits or src_sca_ty.is_ptr() or dst_sca_ty.is_ptr():
                other = self.bitcast(other, tl.int1)
            else:
                other = self.not_equal(other, 0)
        return self.and_(input, other)

    def logical_or(self, input: TensorTy, other: TensorTy) -> TensorTy:
        dst_sca_ty = tl.dtype("int1")
        dst_bits = dst_sca_ty.primitive_bitwidth
        if hasattr(input, 'was_bool_to_int8'):
            assert input.type.scalar.is_int8(), "input wat bool to int8. However, input.type is not int8."
            input = self.cast(input, tl.int1)
        if not input.type.is_int1():
            src_sca_ty = input.type.scalar
            src_bits = src_sca_ty.primitive_bitwidth
            if src_bits == dst_bits or src_sca_ty.is_ptr() or dst_sca_ty.is_ptr():
                input = self.bitcast(input, tl.int1)
            else:
                input = self.not_equal(input, 0)
        if hasattr(other, 'was_bool_to_int8'):
            assert other.type.scalar.is_int8(), "Other wat bool to int8. However, other.type is not int8."
            other = self.cast(other, tl.int1)
        if not other.type.is_int1():
            src_sca_ty = other.type.scalar
            src_bits = src_sca_ty.primitive_bitwidth
            if src_bits == dst_bits or src_sca_ty.is_ptr() or dst_sca_ty.is_ptr():
                other = self.bitcast(other, tl.int1)
            else:
                other = self.not_equal(other, 0)
        return self.or_(input, other)

    def not_(self, input: TensorTy):
        if hasattr(input, 'was_bool_to_int8'):
            assert input.type.scalar.is_int8(), "input wat bool to int8. However, input.type is not int8."
            input = self.cast(input, tl.int1)
        if input.type.scalar.is_floating():
            raise TypeError(f"unexpected type {input.type.scalar}")
        return self.invert(input)

    def lshr(self, input: TensorTy, other: TensorTy) -> TensorTy:
        input, other = self.bitwise_op_type_checking_impl(input, other)
        return self.tensor(self.builder.create_lshr(input.handle, other.handle), input.type)

    def ashr(self, input: TensorTy, other: TensorTy) -> TensorTy:
        input, other = self.bitwise_op_type_checking_impl(input, other)
        return self.tensor(self.builder.create_ashr(input.handle, other.handle), input.type)

    def shl(self, input: TensorTy, other: TensorTy) -> TensorTy:
        input, other = self.bitwise_op_type_checking_impl(input, other)
        return self.tensor(self.builder.create_shl(input.handle, other.handle), input.type)

# ===----------------------------------------------------------------------===//
#                               Unary Operators
# ===----------------------------------------------------------------------===//

    def plus(self, input: TensorTy) -> TensorTy:
        return input

    def minus(self, input: TensorTy) -> TensorTy:
        input_sca_ty = input.type.scalar
        if hasattr(input, 'was_bool_to_int8'):
            if input.type.scalar.is_int8():
                raise TypeError("unexpected type bool")
        if input_sca_ty.is_ptr():
            raise ValueError("wrong type argument to unary minus (" + input_sca_ty.__repr__() + ")")
        if input_sca_ty.is_fp8():
            from triton.runtime.interpreter import InterpreterBuilder
            if is_ascend_910b_arch(self.builder.options.arch) or isinstance(self.builder, InterpreterBuilder):
                bits = self.bitcast(input, tl.uint8)
                neg_bits = self.xor_(bits, 0x80)
                if input_sca_ty.is_fp8e4b8() or input_sca_ty.is_fp8e5b16():
                    # In FNUZ formats, 0x00 (+0.0) and 0x80 (NaN) have no negated encoding.
                    keep = self.equal(self.and_(bits, 0x7F), 0)
                    neg_bits = self.where(keep, bits, neg_bits)
                return self.bitcast(neg_bits, input_sca_ty)
        _0 = self.tensor(self.builder.get_null_value(input_sca_ty.to_ir(self.builder)), input_sca_ty)
        return self.sub(_0, input, True)

    def invert(self, input: TensorTy) -> TensorTy:
        if hasattr(input, 'was_bool_to_int8'):
            assert input.type.scalar.is_int8(), "input wat bool to int8. However, input.type is not int8."
            input = self.cast(input, tl.int1)
        input_sca_ty = input.type.scalar
        if input_sca_ty.is_floating():
            raise TypeError(f"unexpected type {input_sca_ty}")
        if input_sca_ty.is_ptr():
            raise ValueError("wrong type argument to unary invert (" + input_sca_ty.__repr__() + ")")
        _1 = self.tensor(self.builder.get_all_ones_value(input_sca_ty.to_ir(self.builder)), input_sca_ty)
        return self.xor_(input, _1)

# ===----------------------------------------------------------------------===//
#                               Comparison Operators
# ===----------------------------------------------------------------------===//

    def _bool_like(self, v: TensorTy) -> tl.block_type:
        return v.type.with_element_ty(tl.int1)

    def greater_than(self, input: TensorTy, other: TensorTy) -> TensorTy:
        input, other = self.binary_op_type_checking_impl(input, other)
        scalar_ty = input.type.scalar
        # float > float
        if scalar_ty.is_floating():
            self._reject_fp8_compute_910b(scalar_ty, "comparison")
            return self.tensor(self.builder.create_fcmpOGT(input.handle, other.handle), self._bool_like(input))
        # > int
        elif scalar_ty.is_int():
            if scalar_ty.is_int_signed():
                return self.tensor(self.builder.create_icmpSGT(input.handle, other.handle), self._bool_like(input))
            else:
                return self.tensor(self.builder.create_icmpUGT(input.handle, other.handle), self._bool_like(input))
        raise TypeError(f"unexpected type {scalar_ty}")

    def greater_equal(self, input: TensorTy, other: TensorTy) -> TensorTy:
        input, other = self.binary_op_type_checking_impl(input, other)
        scalar_ty = input.type.scalar
        # float >= float
        if scalar_ty.is_floating():
            self._reject_fp8_compute_910b(scalar_ty, "comparison")
            return self.tensor(self.builder.create_fcmpOGE(input.handle, other.handle), self._bool_like(input))
        # >= int
        elif scalar_ty.is_int():
            if scalar_ty.is_int_signed():
                return self.tensor(self.builder.create_icmpSGE(input.handle, other.handle), self._bool_like(input))
            else:
                return self.tensor(self.builder.create_icmpUGE(input.handle, other.handle), self._bool_like(input))
        raise TypeError(f"unexpected type {scalar_ty}")

    def less_than(self, input: TensorTy, other: TensorTy) -> TensorTy:
        input, other = self.binary_op_type_checking_impl(input, other)
        scalar_ty = input.type.scalar
        # float < float
        if scalar_ty.is_floating():
            self._reject_fp8_compute_910b(scalar_ty, "comparison")
            return self.tensor(self.builder.create_fcmpOLT(input.handle, other.handle), self._bool_like(input))
        # < int
        elif scalar_ty.is_int():
            if scalar_ty.is_int_signed():
                return self.tensor(self.builder.create_icmpSLT(input.handle, other.handle), self._bool_like(input))
            else:
                return self.tensor(self.builder.create_icmpULT(input.handle, other.handle), self._bool_like(input))
        raise TypeError(f"unexpected type {scalar_ty}")

    def less_equal(self, input: TensorTy, other: TensorTy) -> TensorTy:
        input, other = self.binary_op_type_checking_impl(input, other)
        scalar_ty = input.type.scalar
        # float <= float
        if scalar_ty.is_floating():
            self._reject_fp8_compute_910b(scalar_ty, "comparison")
            return self.tensor(self.builder.create_fcmpOLE(input.handle, other.handle), self._bool_like(input))
        # < int
        elif scalar_ty.is_int():
            if scalar_ty.is_int_signed():
                return self.tensor(self.builder.create_icmpSLE(input.handle, other.handle), self._bool_like(input))
            else:
                return self.tensor(self.builder.create_icmpULE(input.handle, other.handle), self._bool_like(input))
        raise TypeError(f"unexpected type {scalar_ty}")

    def equal(self, input: TensorTy, other: TensorTy) -> TensorTy:
        input, other = self.binary_op_type_checking_impl(input, other)
        scalar_ty = input.type.scalar
        # float == float
        if scalar_ty.is_floating():
            self._reject_fp8_compute_910b(scalar_ty, "comparison")
            return self.tensor(self.builder.create_fcmpOEQ(input.handle, other.handle), self._bool_like(input))
        # == int
        elif scalar_ty.is_int():
            return self.tensor(self.builder.create_icmpEQ(input.handle, other.handle), self._bool_like(input))
        raise TypeError(f"unexpected type {scalar_ty}")

    def not_equal(self, input: TensorTy, other: TensorTy) -> TensorTy:
        input, other = self.binary_op_type_checking_impl(input, other)
        scalar_ty = input.type.scalar
        # float != float
        if scalar_ty.is_floating():
            self._reject_fp8_compute_910b(scalar_ty, "comparison")
            return self.tensor(self.builder.create_fcmpUNE(input.handle, other.handle), self._bool_like(input))
        # == int
        elif scalar_ty.is_int():
            return self.tensor(self.builder.create_icmpNE(input.handle, other.handle), self._bool_like(input))
        raise TypeError(f"unexpected type {scalar_ty}")

# ===----------------------------------------------------------------------===//
#                               Block Creation
# ===----------------------------------------------------------------------===//

    def arange(self, start: int, end: int, *, ret_ty: tl.block_type = None) -> TensorTy:
        if not isinstance(start, int) or not isinstance(end, int):
            raise ValueError("arange's arguments must be of type tl.constexpr")
        is_start_int64 = bool(start >> 32)
        is_end_int64 = bool(end >> 32)
        if is_start_int64 or is_end_int64:
            raise ValueError("arange must fit in int32")
        if end <= start:
            raise ValueError("arange's end argument must be greater than the start argument")
        range = end - start
        # Check if compile_mode is simt, then range must be a power of 2
        if self.builder.is_simt_mode():
            # Check if range is a power of 2
            if (range & (range - 1)) != 0:
                raise ValueError("arange's range must be a power of 2")
        shape = [range]
        if ret_ty is None:
            ret_ty = tl.block_type(tl.int32, shape)
        ret_ty_ir = ret_ty.to_ir(self.builder)
        return self.tensor(self.builder.create_make_range(ret_ty_ir, start, end), ret_ty)

    def scalar_constant(self, value, dtype: tl.dtype) -> TensorTy:
        # scalar
        if dtype is None:
            raise ValueError("dtype must be specified when value is not a tensor")
        if self._software_storage_type(dtype) == tl.uint8:
            code = self._encode_fp8_scalar_bits(value, dtype)
            return self.bitcast(self.scalar_constant(code, tl.uint8), dtype)
        if value == 0:
            value = self.builder.get_null_value(dtype.to_ir(self.builder))
        else:
            get_value_fn = getattr(self.builder, f"get_{dtype.name}")
            value = get_value_fn(value)
        return self.tensor(value, dtype)

    def make_scalar(self, value, dtype: tl.dtype) -> TensorTy:
        if isinstance(value, tl.tensor):
            assert value.numel.value == 1, "only accepts size-1 tensor"
            return self.cast(value, dtype)
        # scalar
        return self.scalar_constant(value, dtype)

    def full(self, shape: List[int], value, dtype: tl.dtype) -> TensorTy:
        return self.splat(self.make_scalar(value, dtype), shape)

# ===----------------------------------------------------------------------===//
#                               Shape Manipulation
# ===----------------------------------------------------------------------===//

    def splat(self, value: TensorTy, shape: List[int]) -> TensorTy:
        assert not value.type.is_block(), "Cannot splat a block tensor"
        if len(shape) == 0:
            return value
        ret_ty = tl.block_type(value.dtype, shape)
        return self.tensor(self.builder.create_splat(ret_ty.to_ir(self.builder), value.handle), ret_ty)

    def unsplat(self, value: TensorTy) -> TensorTy:
        return self.tensor(self.builder.create_unsplat(value.handle), value.dtype)

    def reshape(self, input: TensorTy, dst_shape: List[int], can_reorder: bool) -> TensorTy:
        numel = 1
        for s in dst_shape:
            numel *= s
        if input.type.numel != numel:
            raise ValueError("reshape() cannot change total number of elements in tensor")
        ret_ty = tl.block_type(input.type.scalar, dst_shape)
        return self.tensor(self.builder.create_reshape(input.handle, dst_shape, can_reorder), ret_ty)

    def expand_dims(self, input: TensorTy, axis: int) -> TensorTy:
        dst_shape = [tl._unwrap_if_constexpr(x) for x in input.shape]
        dst_shape.insert(axis, 1)

        if not input.type.is_block():
            return self.splat(input, shape=dst_shape)

        ret_ty = tl.block_type(input.type.scalar, dst_shape)
        return self.tensor(self.builder.create_expand_dims(input.handle, axis), ret_ty)

    def cat(self, lhs: TensorTy, rhs: TensorTy, can_reorder: bool) -> TensorTy:
        assert can_reorder, "current implementation of `cat` always may reorder elements"
        assert len(lhs.shape) == 1
        ret_type = tl.block_type(lhs.type.scalar, [lhs.shape[0] + rhs.shape[0]])
        return self.tensor(self.builder.create_cat(lhs.handle, rhs.handle), ret_type)

    def join(self, a: TensorTy, b: TensorTy) -> TensorTy:
        a, b = self.broadcast_impl_value(a, b)

        # The IR can't handle joining two scalars, so upcast them to 1D tensors,
        # then downcast the result.
        was_rank_1 = a.shape == []
        if was_rank_1:
            a = self.expand_dims(a, 0)
            b = self.expand_dims(b, 0)

        if isinstance(a.shape[-1], tl.constexpr):
            two = tl.constexpr(2)
        else:
            two = 2
        new_shape = a.shape + [two]

        ret_type = tl.block_type(a.type.scalar, new_shape)
        ret = self.tensor(self.builder.create_join(a.handle, b.handle), ret_type)

        if was_rank_1:
            ret = self.reshape(ret, [2], can_reorder=False)

        return ret

    def split(self, a: TensorTy) -> Tuple[TensorTy, TensorTy]:
        assert (len(a.shape) > 0)
        assert (tl._unwrap_if_constexpr(a.shape[-1]) == 2)

        new_shape = a.shape[:-1]
        ret_type = tl.block_type(a.type.scalar, new_shape)
        outLHS, outRHS = self.builder.create_split(a.handle)
        return (
            self.tensor(outLHS, ret_type),
            self.tensor(outRHS, ret_type),
        )

    def permute(self, input: TensorTy, dims: Tuple[int]) -> TensorTy:
        if len(input.shape) != len(dims):
            raise ValueError("permute dims must have the same length as input shape")
        if sorted(tl._unwrap_if_constexpr(d) for d in dims) != list(range(len(dims))):
            raise ValueError(f"permute dims must be a permutation of 0, 1, ..., n-1, but were {dims}")

        ret_type = tl.block_type(input.type.scalar, [input.shape[d] for d in dims])
        return self.tensor(self.builder.create_trans(input.handle, dims), ret_type)

    def broadcast_impl_shape(self, input: TensorTy, shape: Tuple[int]) -> TensorTy:
        if not input.type.is_block():
            return self.splat(input, shape)
        src_shape = input.type.get_block_shapes()
        if len(src_shape) != len(shape):
            raise ValueError(f"Cannot broadcast, rank mismatch: {src_shape}, {shape}")
        if shape == src_shape:
            return input
        for i, item in enumerate(src_shape):
            if shape[i] != item and item != 1:
                raise ValueError(f"Cannot broadcast, the expanded size of the tensor ({shape[i]})"
                                 f" must match the existing size ({item}) at non-singleton dimension"
                                 f" {i}: {src_shape}, {shape}")
        ret_ty = tl.block_type(input.type.scalar, shape)
        return self.tensor(self.builder.create_broadcast(input.handle, shape), ret_ty)

    def broadcast_impl_value(self, lhs: TensorTy, rhs: TensorTy) -> TensorTy:
        lhs_ty = lhs.type
        rhs_ty = rhs.type

        # make_shape_compatible(block, scalar)
        if lhs_ty.is_block() and not rhs_ty.is_block():
            rhs_ty = lhs_ty.with_element_ty(rhs_ty.scalar)
            rhs = self.tensor(self.builder.create_splat(rhs_ty.to_ir(self.builder), rhs.handle), rhs_ty)
        # make_shape_compatible(scalar, block)
        elif not lhs_ty.is_block() and rhs_ty.is_block():
            lhs_ty = rhs_ty.with_element_ty(lhs_ty.scalar)
            lhs = self.tensor(self.builder.create_splat(lhs_ty.to_ir(self.builder), lhs.handle), lhs_ty)
        # make_shape_compatible(block, block)
        elif lhs_ty.is_block() and rhs_ty.is_block():
            lhs_shape = lhs_ty.get_block_shapes()
            rhs_shape = rhs_ty.get_block_shapes()

            if len(lhs_shape) < len(rhs_shape):
                # Add new axes to lhs
                for _ in range(len(lhs_shape), len(rhs_shape)):
                    lhs = self.tensor(self.builder.create_expand_dims(lhs.handle, 0),
                                      tl.block_type(lhs_ty.scalar, [1] + lhs_shape.values))
                    lhs_ty = lhs.type
                    lhs_shape = lhs_ty.get_block_shapes()
            elif len(rhs_shape) < len(lhs_shape):
                # Add new axes to rhs
                for _ in range(len(rhs_shape), len(lhs_shape)):
                    rhs = self.tensor(self.builder.create_expand_dims(rhs.handle, 0),
                                      tl.block_type(rhs_ty.scalar, [1] + rhs_shape.values))
                    rhs_ty = rhs.type
                    rhs_shape = rhs_ty.get_block_shapes()
            assert len(rhs_shape) == len(lhs_shape)

            ret_shape = []
            for i, left in enumerate(lhs_shape):
                right = rhs_shape[i]
                if left == 1:
                    ret_shape.append(right)
                elif (right == 1) or (right == left):
                    ret_shape.append(left)
                else:
                    raise ValueError("Cannot make_shape_compatible: incompatible dimensions "
                                     "at index " + str(i) + ": " + str(left) + " and " + str(right))
            if lhs_shape != ret_shape:
                ret_ty = tl.block_type(lhs_ty.scalar, ret_shape)
                lhs = self.tensor(self.builder.create_broadcast(lhs.handle, ret_shape), ret_ty)
            if rhs_shape != ret_shape:
                ret_ty = tl.block_type(rhs_ty.scalar, ret_shape)
                rhs = self.tensor(self.builder.create_broadcast(rhs.handle, ret_shape), ret_ty)
        # (scalar, scalar) => returns original blocks
        return lhs, rhs

#######
# cast
#######

    def _str_to_rounding_mode(self, rounding_mode: Optional[str]):
        if rounding_mode is None:
            return None
        if rounding_mode == 'rtne':
            return ir.ROUNDING_MODE.RTNE
        if rounding_mode == 'rtz':
            return ir.ROUNDING_MODE.RTZ
        raise ValueError(f"Invalid rounding mode: {rounding_mode}. Supported rounding modes are 'rtne' and 'rtz'.")

    def bitcast(self, input: TensorTy, dst_ty: tl.dtype) -> TensorTy:
        src_ty = input.type
        if src_ty.is_block():
            dst_ty = src_ty.with_element_ty(dst_ty.scalar)
        if src_ty == dst_ty:
            return input
        src_sca_ty = src_ty.scalar
        dst_sca_ty = dst_ty.scalar
        if src_sca_ty.is_ptr() or dst_sca_ty.is_ptr():
            return self.cast(input, dst_ty)
        # Bitcast
        src_bits = src_sca_ty.primitive_bitwidth
        dst_bits = dst_sca_ty.primitive_bitwidth
        if src_bits != dst_bits:
            raise ValueError("Cannot bitcast data-type of size " + str(src_bits) + " to "
                             "data-type of size " + str(dst_bits))
        return self.tensor(self.builder.create_bitcast(input.handle, dst_ty.to_ir(self.builder)), dst_ty)

    def _int8_to_fp8(self, x: TensorTy, dst: tl.dtype) -> TensorTy:
        # All nonzero INT8 inputs are normal in these formats. FP16 represents
        # them exactly; round its significand once, ties to even, then rebias.
        bits = self.cast(self.bitcast(self.cast(x, tl.float16), tl.int16), tl.int32)
        magnitude = self.and_(bits, 0x7fff)
        shift = 10 - dst.fp_mantissa_width
        retained = self.lshr(magnitude, shift)
        bias = self.add((1 << (shift - 1)) - 1, self.and_(retained, 1), False)
        code = self.lshr(self.add(magnitude, bias, False), shift)
        code = self.add(code, (dst.exponent_bias - 15) << dst.fp_mantissa_width, False)
        if dst.is_fp8e4b15():
            # B15 uses 0x7e for the largest finite magnitude (1.75).
            code = self.minimum(code, 0x7e, tl.PropagateNan.NONE)
        sign = self.and_(self.lshr(bits, 8), 0x80)
        code = self.where(self.equal(magnitude, 0), 0, self.or_(sign, code))
        return self.bitcast(self.cast(code, tl.uint8), dst)

    def _fp8_to_int8(self, x: TensorTy, saturate: bool) -> TensorTy:
        fmt = x.dtype
        bits = self.cast(self.bitcast(x, tl.uint8), tl.int32)
        magnitude = self.and_(bits, 127)
        # Re-bias the normal significand into FP16 bits. Values below one
        # truncate to zero, including subnormals that FP16 cannot represent.
        half_bits = self.add(self.shl(magnitude, 10 - fmt.fp_mantissa_width), (15 - fmt.exponent_bias) << 10, False)
        if fmt.exponent_bias > 15:
            half_bits = self.maximum(half_bits, 0, tl.PropagateNan.NONE)
        if fmt.is_fp8e4nv():
            half_bits = self.where(self.equal(magnitude, 127), 0, half_bits)
        elif fmt.is_fp8e5() and not saturate:
            half_bits = self.where(self.greater_equal(magnitude, 124), 0, half_bits)
        half_bits = self.or_(half_bits, self.shl(self.and_(bits, 128), 8))
        half = self.bitcast(self.cast(half_bits, tl.uint16), tl.float16)
        return self.cast(half, tl.int8, overflow_mode="saturate" if saturate else None)

    def _int8_to_fp64(self, x: TensorTy) -> TensorTy:
        from triton.runtime.interpreter import InterpreterBuilder

        # For INT8 all significant bits of the exact FP64 result fit in its
        # high word. The low word is zero.
        bits = self.bitcast(self.cast(x, tl.float32), tl.uint32)
        magnitude = self.and_(bits, 0x7fffffff)
        high = self.add(self.lshr(magnitude, 3), (1023 - 127) << 20, False)
        high = self.where(self.equal(magnitude, 0), 0, self.or_(high, self.and_(bits, 0x80000000)))
        # Emit extui directly so PackExactHighWord matches the vector shift;
        # the left shift by 32 discards the upper bits on scalar fallback too.
        u64_ty = high.type.with_element_ty(tl.uint64) if high.type.is_block() else tl.uint64
        wide_high = self.tensor(self.builder.create_int_cast(high.handle, u64_ty.to_ir(self.builder), False), u64_ty)
        bits = self.shl(wide_high, 32)
        if x.type.is_block() and not isinstance(self.builder, InterpreterBuilder):
            # This high word has at least 13 trailing zeros. The vector pass can
            # pack it through FP32 exactly; scalarized code keeps its integer shift.
            bits.handle.set_attr("ascend.exact_fp32_high_word", self.builder.get_unit_attr())
        return self.bitcast(bits, tl.float64)

    def _fp64_to_int8(self, x: TensorTy, saturate: bool) -> TensorTy:
        bits = self.bitcast(x, tl.uint64)
        # 910B scalarizes 64-bit shifts. Extract the upper word as two exact
        # 16-bit fields using vector AND, S64 -> FP32 and power-of-two scaling.
        if x.type.is_block():
            upper = self.bitcast(self.and_(bits, 0xffff000000000000), tl.int64)
            middle = self.bitcast(self.and_(bits, 0x0000ffff00000000), tl.int64)
            hi = self.cast(self.mul(self.cast(upper, tl.float32), 2.**-32, False), tl.int32)
            mid = self.cast(self.mul(self.cast(middle, tl.float32), 2.**-32, False), tl.int32)
            high = self.or_(hi, mid)
        else:
            high = self.cast(self.lshr(bits, 32), tl.int32)
        low = self.cast(bits, tl.uint32)
        negative = self.less_than(high, 0)
        fraction = self.and_(high, 0xfffff)
        exponent = self.sub(self.and_(self.lshr(high, 20), 0x7ff), 1023, False)
        window = self.or_(fraction, 1 << 20)
        origin = 20
        if not saturate:
            # Only the eight bits immediately above the binary point contribute
            # to a wrapping result. Pick a significand window with eight bits
            # of overlap. Every window is at most 24 bits and exact in FP32.
            low_high16 = self.and_(self.ashr(self.bitcast(low, tl.int32), 16), 0xffff)
            middle = self.or_(self.shl(self.and_(window, 255), 16), low_high16)
            bottom = self.cast(self.and_(low, 0xffffff), tl.int32)
            use_high = self.less_equal(exponent, 20)
            use_middle = self.less_equal(exponent, 36)
            window = self.where(use_high, window, self.where(use_middle, middle, bottom))
            origin = self.where(use_high, 20, self.where(use_middle, 36, 52))
        bounded_exp = self.minimum(self.maximum(exponent, 0, tl.PropagateNan.NONE), 7 if saturate else 59,
                                   tl.PropagateNan.NONE)
        scale_exp = self.add(self.sub(bounded_exp, origin, False), 127, False)
        scale = self.bitcast(self.shl(scale_exp, 23), tl.float32)
        integer = self.cast(self.mul(self.cast(window, tl.float32), scale, False), tl.int32)
        signed = self.where(negative, self.minus(integer), integer)
        if saturate:
            signed = self.where(self.greater_equal(exponent, 7), self.where(negative, -128, 127), signed)
            nan = self.and_(self.equal(exponent, 1024), self.not_equal(self.or_(fraction, low), 0))
            signed = self.where(nan, 0, signed)
        else:
            signed = self.where(self.greater_equal(exponent, 60), 0, signed)
        return self.cast(self.where(self.less_than(exponent, 0), 0, signed), tl.int8)

    def _int32_to_bf16(self, x: TensorTy) -> TensorTy:
        # Above 2**24, converting to FP32 can round a neighbor onto a BF16
        # midpoint. All such midpoints are multiples of 256. Map each open
        # interval between multiples of 256 to its exactly representable
        # center, preserving the side of every tie, also for negative x.
        exact_limit = 1 << 24
        large = self.or_(self.less_than(x, -exact_limit), self.greater_than(x, exact_limit))
        lower = self.and_(x, -256)
        adjust = self.and_(large, self.not_equal(x, lower))
        exact = self.where(adjust, self.or_(lower, 128), x)
        bits = self.bitcast(self.cast(exact, tl.float32), tl.int32)
        # All results are finite. Bias the discarded 16 bits for ties-to-even.
        odd = self.and_(self.lshr(bits, 16), 1)
        biased = self.add(bits, self.add(0x7fff, odd, False), False)
        return self.bitcast(self.cast(self.lshr(biased, 16), tl.uint16), tl.bfloat16)

    def _uint32_to_fp32(self, x: TensorTy) -> TensorTy:
        # Split into two exact 16-bit signed halves; their FP32 sum performs one
        # exact IEEE-754 RTNE rounding without hardware uitofp.
        i32 = self.bitcast(x, tl.int32)
        hi = self.and_(self.lshr(i32, 16), 0xffff)
        lo = self.and_(i32, 0xffff)
        return self.add(self.mul(self.cast(hi, tl.float32), 65536.0, False), self.cast(lo, tl.float32), False)

    def _uint32_to_bf16(self, x: TensorTy) -> TensorTy:
        # Above 2**24, every BF16 midpoint is a multiple of 65536 (hence 512),
        # and every multiple of 256 up to 2**32 - 256 is exact in FP32.
        i32 = self.bitcast(x, tl.int32)
        large = self.not_equal(self.and_(i32, -0x01000000), 0)
        lower = self.and_(i32, -512)
        adjust = self.and_(large, self.not_equal(i32, lower))
        exact = self.bitcast(self.where(adjust, self.or_(lower, 256), i32), tl.uint32)
        bits = self.bitcast(self._uint32_to_fp32(exact), tl.int32)
        odd = self.and_(self.lshr(bits, 16), 1)
        biased = self.add(bits, self.add(0x7fff, odd, False), False)
        return self.bitcast(self.cast(self.lshr(biased, 16), tl.uint16), tl.bfloat16)

    def _uint64_to_fp32(self, x: TensorTy) -> TensorTy:
        # Zero 64-bit shifts, zero i64 add/sub, and zero i64 vector compares
        # (910B/910C AIV lacks 64-bit vadd/vcmp; sitofp(k, f32) preserves sign
        # and zero-ness for all i64).
        s = self.bitcast(x, tl.int64)
        zero_f32 = self.scalar_constant(0.0, tl.float32)
        low_res = self.cast(s, tl.float32)
        is_neg = self.less_than(low_res, zero_f32)
        r_hi = self.and_(s, self.scalar_constant(0x7fffff0000000000, tl.int64))
        base_f32 = self.add(self.cast(r_hi, tl.float32), self.scalar_constant(2.**63, tl.float32), False)
        bit39 = self.not_equal(self.cast(self.and_(s, self.scalar_constant(1 << 39, tl.int64)), tl.float32), zero_f32)
        low39 = self.not_equal(self.cast(self.and_(s, self.scalar_constant((1 << 39) - 1, tl.int64)), tl.float32),
                               zero_f32)
        odd = self.not_equal(self.cast(self.and_(r_hi, self.scalar_constant(1 << 40, tl.int64)), tl.float32), zero_f32)
        round_up = self.and_(bit39, self.or_(low39, odd))
        high_res = self.where(round_up, self.add(base_f32, self.scalar_constant(2.**40, tl.float32), False), base_f32)
        return self.where(is_neg, high_res, low_res)

    def _uint64_to_bf16(self, x: TensorTy) -> TensorTy:
        # Cascade three sticky-bit bands so every value is exact in FP32 before
        # single-rounding RTNE to BF16, with zero 64-bit shifts or i64 compares.
        s = self.bitcast(x, tl.int64)
        zero_f32 = self.scalar_constant(0.0, tl.float32)
        for thresh, low_bits in ((24, 16), (39, 31), (54, 46)):
            hi = self.not_equal(self.cast(self.and_(s, self.scalar_constant(-(1 << thresh), tl.int64)), tl.float32),
                                zero_f32)
            lo = self.not_equal(
                self.cast(self.and_(s, self.scalar_constant((1 << low_bits) - 1, tl.int64)), tl.float32), zero_f32)
            adjusted = self.or_(self.and_(s, self.scalar_constant(-(1 << low_bits), tl.int64)),
                                self.scalar_constant(1 << (low_bits - 1), tl.int64))
            s = self.where(self.and_(hi, lo), adjusted, s)
        bits = self.bitcast(self._uint64_to_fp32(self.bitcast(s, tl.uint64)), tl.int32)
        odd = self.and_(self.lshr(bits, 16), 1)
        biased = self.add(bits, self.add(0x7fff, odd, False), False)
        return self.bitcast(self.cast(self.lshr(biased, 16), tl.uint16), tl.bfloat16)

    def _fp32_to_uint_910b(self, x: TensorTy, dst_sca_ty: tl.dtype) -> TensorTy:
        if dst_sca_ty == tl.uint16:
            return self.cast(self.cast(x, tl.int32), tl.uint16)
        if dst_sca_ty == tl.uint64 and not x.type.is_block():
            # Scalar fptosi f32 -> i64 saturates at INT32_MAX on 910B PIPE_S.
            # Split into two exact < 2**32 unsigned halves via scalar f32 -> u32.
            hi = self._fp32_to_uint_910b(self.mul(x, self.scalar_constant(2.**-32, tl.float32), False), tl.uint32)
            hi_f32 = self.mul(self._uint32_to_fp32(hi), self.scalar_constant(2.**32, tl.float32), False)
            lo = self._fp32_to_uint_910b(self.sub(x, hi_f32, False), tl.uint32)
            return self.or_(self.shl(self.cast(hi, tl.uint64), self.scalar_constant(32, tl.uint64)),
                            self.cast(lo, tl.uint64))
        signed_ty = tl.int32 if dst_sca_ty == tl.uint32 else tl.int64
        half_range = self.scalar_constant(2.**(signed_ty.int_bitwidth - 1), tl.float32)
        high = self.greater_equal(x, half_range)
        adjusted = self.where(high, self.sub(x, half_range, False), x)
        signed = self.cast(adjusted, signed_ty)
        bias = self.scalar_constant(signed_ty.get_int_min_value(), signed_ty)
        result = self.where(high, self.xor_(signed, bias), signed)
        return self.bitcast(result, dst_sca_ty)

    def _saturate_to_byte_910b(self, x: TensorTy, dst: tl.dtype) -> TensorTy:
        # BiSheng lowers saturating F16/F32 -> S8 to vector conversions. F32
        # represents every INT8 exactly, including both saturation boundaries.
        if x.dtype == tl.uint64:
            signed = self.cast(self.bitcast(x, tl.int64), tl.float32)
            x = self.where(self.less_than(signed, 0.), self.to_tensor(127.), signed)
        if x.dtype in (tl.int32, tl.int64, tl.bfloat16):
            x = self.cast(x, tl.float32)
        elif x.dtype in (tl.int8, tl.int16):
            x = self.cast(x, tl.float16)
        ty = x.type.with_element_ty(dst)
        convert = self.builder.create_fp_to_si if dst.is_int_signed() else self.builder.create_fp_to_ui
        handle = convert(x.handle, ty.to_ir(self.builder))
        self.builder.create_annotation_mark(handle, "overflow_mode", self.builder.get_string_attr("saturate"))
        return self.tensor(handle, ty)

    def _fp8_to_fp32_bits(self, x: TensorTy) -> TensorTy:
        # Constant-shift vectorized FP8 -> FP32 bit synthesis for all 5 formats.
        # Subnormals are synthesized via normal-only FP32 subtraction to avoid
        # variable shifts (which scalarize on 910B/910C).
        fmt = x.dtype
        u = self.cast(self.bitcast(x, tl.uint8), tl.int32)
        sign = self.shl(self.and_(u, 0x80), 24)
        mag = self.and_(u, 0x7F)
        if fmt.is_fp8e4b15():
            mag = self.minimum(mag, 0x7E, tl.PropagateNan.NONE)
        m_bits = fmt.fp_mantissa_width
        bias = fmt.exponent_bias
        shift = 23 - m_bits
        min_norm = 1 << m_bits
        base_bits = (128 - bias) << 23
        mag_shifted = self.shl(mag, shift)
        norm_bits = self.add(mag_shifted, (127 - bias) << 23, False)
        base_f32 = self.bitcast(self.scalar_constant(base_bits, tl.int32), tl.float32)
        sub_f32 = self.sub(self.bitcast(self.or_(mag_shifted, base_bits), tl.float32), base_f32, False)
        sub_bits = self.bitcast(sub_f32, tl.int32)
        res = self.or_(sign, self.where(self.less_than(mag, min_norm), sub_bits, norm_bits))
        if fmt.is_fp8e4nv():
            res = self.where(self.equal(mag, 0x7F), self.or_(sign, 0x7FC00000), res)
        elif fmt.is_fp8e5():
            res = self.where(
                self.equal(mag, 0x7C),
                self.or_(sign, 0x7F800000),
                self.where(self.greater_than(mag, 0x7C), self.or_(sign, 0x7FC00000), res),
            )
        elif fmt.is_fp8e4b8() or fmt.is_fp8e5b16():
            res = self.where(self.equal(u, 0x80), 0x7FC00000, res)
        return res

    def _fp8_to_fp32(self, x: TensorTy) -> TensorTy:
        return self.bitcast(self._fp8_to_fp32_bits(x), tl.float32)

    def _fp8_to_bf16(self, x: TensorTy) -> TensorTy:
        # Every value across all 5 FP8 formats has 16 trailing zero bits in FP32.
        bits = self._fp8_to_fp32_bits(x)
        return self.bitcast(self.cast(self.lshr(bits, 16), tl.uint16), tl.bfloat16)

    def _fp8_to_fp16(self, x: TensorTy) -> TensorTy:
        # Fast 16-bit vector paths for OCP FP8 formats (2x AIV lane throughput).
        # Avoid i16 cmpi (which scalarizes on 910B/910C) using branchless ashr
        # masks and exact FP16 comparisons on 0..127.
        if x.dtype.is_fp8e5():
            u16 = self.cast(self.bitcast(x, tl.uint8), tl.int16)
            res = self.shl(u16, 8)
            mag = self.and_(u16, 0x7F)
            nan_mask = self.ashr(self.sub(0x7C, mag, False), 15)
            res = self.or_(res, self.and_(nan_mask, 0x0200))
            return self.bitcast(res, tl.float16)
        if x.dtype.is_fp8e4nv():
            u16 = self.cast(self.bitcast(x, tl.uint8), tl.int16)
            sign = self.shl(self.and_(u16, 0x80), 8)
            mag = self.and_(u16, 0x7F)
            mag_sh = self.shl(mag, 7)
            norm = self.add(mag_sh, 8 << 10, False)
            base_f16 = self.bitcast(self.scalar_constant(0x2400, tl.int16), tl.float16)
            sub = self.bitcast(
                self.sub(self.bitcast(self.or_(mag_sh, 0x2400), tl.float16), base_f16, False),
                tl.int16,
            )
            mag_f16 = self.cast(mag, tl.float16)
            res = self.or_(sign, self.where(self.less_than(mag_f16, 8.0), sub, norm))
            res = self.where(self.equal(mag_f16, 127.0), self.or_(sign, 0x7E00), res)
            return self.bitcast(res, tl.float16)
        # 910B/910C FP16 preserves all subnormals down to 2^-24 with zero DAZ.
        return self.cast(self._fp8_to_fp32(x), tl.float16)

    def _fp8_to_fp64(self, x: TensorTy) -> TensorTy:
        from triton.runtime.interpreter import InterpreterBuilder

        bits = self._fp8_to_fp32_bits(x)
        sign = self.and_(bits, -0x80000000)
        mag = self.and_(bits, 0x7FFFFFFF)
        high = self.add(self.lshr(mag, 3), (1023 - 127) << 20, False)
        high = self.where(self.equal(mag, 0), 0, high)
        high = self.where(self.equal(mag, 0x7F800000), 0x7FF00000, high)
        high = self.where(self.greater_than(mag, 0x7F800000), 0x7FF80000, high)
        high = self.or_(high, sign)
        high_u64_ty = high.type.with_element_ty(tl.uint64)
        high_u64 = self.tensor(
            self.builder.create_int_cast(high.handle, high_u64_ty.to_ir(self.builder), False),
            high_u64_ty,
        )
        bits64 = self.shl(high_u64, 32)
        if x.type.is_block() and not isinstance(self.builder, InterpreterBuilder):
            # Every FP8 -> FP64 high word has >= 17 trailing zeros and packs
            # bit-exact through PackExactHighWord (including -0.0, +-Inf, +-qNaN).
            bits64.handle.set_attr("ascend.exact_fp32_high_word", self.builder.get_unit_attr())
        return self.bitcast(bits64, tl.float64)

    def _fp64_to_fp32_rto(self, x: TensorTy) -> TensorTy:
        # Round-to-odd narrowing from FP64 to FP32 without 64-bit vector shifts.
        # Folding discarded low bits into the FP32 LSB eliminates double rounding
        # for subsequent FP32 -> FP8 RTNE and RTZ conversions.
        bits = self.bitcast(x, tl.uint64)
        if x.type.is_block():
            upper = self.bitcast(self.and_(bits, 0xFFFF000000000000), tl.int64)
            middle = self.bitcast(self.and_(bits, 0x0000FFFF00000000), tl.int64)
            hi = self.cast(self.mul(self.cast(upper, tl.float32), 2.**-32, False), tl.int32)
            mid = self.cast(self.mul(self.cast(middle, tl.float32), 2.**-32, False), tl.int32)
            high = self.or_(hi, mid)
        else:
            high = self.cast(self.lshr(bits, 32), tl.int32)
        low = self.cast(bits, tl.int32)
        sign = self.and_(high, -0x80000000)
        exp64 = self.and_(self.lshr(high, 20), 0x7FF)
        frac_hi = self.and_(high, 0xFFFFF)
        exp32 = self.sub(exp64, 896, False)
        low_hi3 = self.and_(self.lshr(low, 29), 7)
        sticky = self.where(self.not_equal(self.and_(low, 0x1FFFFFFF), 0), 1, 0)
        m32 = self.or_(self.or_(self.shl(frac_hi, 3), low_hi3), sticky)
        norm = self.or_(self.shl(exp32, 23), m32)
        is_zero = self.and_(self.equal(self.and_(high, 0x7FFFFFFF), 0), self.equal(low, 0))
        under = self.where(is_zero, 0, 27 << 23)
        res = self.where(self.less_equal(exp32, 0), under, norm)
        res = self.where(self.greater_equal(exp32, 255), 0x7F000000, res)
        is_nan = self.and_(self.equal(exp64, 0x7FF), self.not_equal(self.or_(frac_hi, low), 0))
        is_inf = self.and_(self.equal(exp64, 0x7FF), self.equal(self.or_(frac_hi, low), 0))
        res = self.where(is_inf, 0x7F800000, res)
        res = self.where(is_nan, 0x7FC00000, res)
        return self.bitcast(self.or_(sign, res), tl.float32)

    def _fp32_to_fp8(self, x: TensorTy, dst: tl.dtype, rounding, sign8: Optional[TensorTy] = None) -> TensorTy:
        # Constant-shift satfinite FP32 -> FP8 encoder (RTNE and RTZ) for all 5
        # FP8 formats. Uses magic-exponent addition (RTNE) and scaled int32 cast
        # (RTZ) for subnormals so zero variable shifts are emitted.
        b = self.bitcast(x, tl.int32)
        if sign8 is None:
            sign8 = self.and_(self.lshr(b, 24), 0x80)
        ab = self.and_(b, 0x7FFFFFFF)
        m_bits = dst.fp_mantissa_width
        bias = dst.exponent_bias
        s = 23 - m_bits
        max_code, max_mag_bits = {
            tl.float8e4nv: (0x7E, 0x43E00000),
            tl.float8e5: (0x7B, 0x47600000),
            tl.float8e4b8: (0x7F, 0x43700000),
            tl.float8e5b16: (0x7F, 0x47600000),
            tl.float8e4b15: (0x7E, 0x3FE00000),
        }[dst]
        min_norm_bits = (128 - bias) << 23
        clamped = self.minimum(ab, max_mag_bits, tl.PropagateNan.NONE)
        if rounding == ir.ROUNDING_MODE.RTZ:
            norm_code = self.sub(self.lshr(clamped, s), (127 - bias) << m_bits, False)
        else:
            round_bias = self.add((1 << (s - 1)) - 1, self.and_(self.lshr(clamped, s), 1), False)
            norm_code = self.sub(self.lshr(self.add(clamped, round_bias, False), s), (127 - bias) << m_bits, False)
        is_sub = self.less_than(ab, min_norm_bits)
        sub_in = self.bitcast(self.where(is_sub, ab, 0), tl.float32)
        if rounding == ir.ROUNDING_MODE.RTZ:
            sub_code = self.cast(self.mul(sub_in, float(2.0**(bias + m_bits - 1)), False), tl.int32)
        else:
            magic_bits = (151 - bias - m_bits) << 23
            magic_f32 = self.bitcast(self.scalar_constant(magic_bits, tl.int32), tl.float32)
            sub_code = self.sub(self.bitcast(self.add(sub_in, magic_f32, False), tl.int32), magic_bits, False)
        code = self.where(is_sub, sub_code, norm_code)
        code = self.where(self.greater_equal(ab, max_mag_bits), max_code, code)
        out = self.or_(sign8, self.and_(code, 0x7F))
        is_nan = self.greater_than(ab, 0x7F800000)
        if dst.is_fp8e4nv():
            out = self.where(is_nan, self.or_(sign8, 0x7F), out)
        elif dst.is_fp8e5():
            out = self.where(is_nan, self.or_(sign8, 0x7E), out)
        elif dst.is_fp8e4b8() or dst.is_fp8e5b16():
            out = self.where(self.equal(self.and_(code, 0x7F), 0), 0, out)
            out = self.where(is_nan, 0x80, out)
        else:
            out = self.where(is_nan, 0x7E, out)
        return self.bitcast(self.cast(out, tl.uint8), dst)

    def _int_to_fp8(self, x: TensorTy, dst: tl.dtype) -> TensorTy:
        # Avoid uint16 -> int32 extui and uint16/32/64 -> float BiShengIR bugs.
        src = x.dtype
        if src.is_bool():
            one_code = self._encode_fp8_scalar_bits(1.0, dst)
            return self.bitcast(
                self.where(x, self.scalar_constant(one_code, tl.uint8), self.scalar_constant(0, tl.uint8)),
                dst,
            )
        if src == tl.uint8:
            f32 = self.cast(self.cast(x, tl.int32), tl.float32)
        elif src == tl.uint16:
            wide = self.and_(self.cast(self.bitcast(x, tl.int16), tl.int32), 0xFFFF)
            f32 = self.cast(wide, tl.float32)
        elif src == tl.uint32:
            signed = self.bitcast(x, tl.int32)
            clamped = self.where(self.or_(self.less_than(signed, 0), self.greater_equal(signed, 65536)), 65536, signed)
            f32 = self.cast(clamped, tl.float32)
        elif src == tl.uint64:
            # Avoid 64-bit integer vector compares (which scalarize on 910B/910C).
            # sitofp(i64 -> f32) is exact for all |x| <= 2^24 (>> max FP8 57344)
            # and negative iff x >= 2^63.
            signed_f32 = self.cast(self.bitcast(x, tl.int64), tl.float32)
            f32 = self.where(self.less_than(signed_f32, 0.0), 65536.0, signed_f32)
        elif src == tl.int64:
            f32 = self.cast(x, tl.float32)
        elif src == tl.int32:
            clamped = self.minimum(self.maximum(x, -65536, tl.PropagateNan.NONE), 65536, tl.PropagateNan.NONE)
            f32 = self.cast(clamped, tl.float32)
        else:
            f32 = self.cast(x, tl.float32)
        return self._fp32_to_fp8(f32, dst, ir.ROUNDING_MODE.RTNE)

    def _fp8_to_int(self, x: TensorTy, dst: tl.dtype, saturate: bool) -> TensorTy:
        # Route through signed int32 to avoid BiShengIR float -> uint16/32/64 gaps.
        if dst.is_bool():
            bits = self.bitcast(x, tl.uint8)
            if x.dtype.is_fp8e4b8() or x.dtype.is_fp8e5b16():
                return self.not_equal(bits, 0)
            return self.not_equal(self.and_(bits, 0x7F), 0)
        f32 = self._fp8_to_fp32(x)
        f32_bits = self.bitcast(f32, tl.int32)
        ab = self.and_(f32_bits, 0x7FFFFFFF)
        safe_f32 = self.where(self.less_than(ab, 0x7F800000), f32, 0.0)
        i32 = self.cast(safe_f32, tl.int32)

        def i32_to_dst(val):
            if dst == tl.int32:
                return val
            if dst == tl.uint32:
                return self.bitcast(val, tl.uint32)
            dst_ty = val.type.with_element_ty(dst)
            return self.tensor(self.builder.create_int_cast(val.handle, dst_ty.to_ir(self.builder), True), dst_ty)

        if not saturate:
            return i32_to_dst(i32)
        has_inf = x.dtype.is_fp8e5()
        if dst in (tl.uint8, tl.int16, tl.uint16):
            lo, hi = dst.get_int_min_value(), dst.get_int_max_value()
            clamped = self.minimum(self.maximum(i32, lo, tl.PropagateNan.NONE), hi, tl.PropagateNan.NONE)
            if has_inf:
                is_pos_inf = self.equal(f32_bits, 0x7F800000)
                is_neg_inf = self.equal(f32_bits, -0x00800000)
                clamped = self.where(is_pos_inf, hi, self.where(is_neg_inf, lo, clamped))
            return i32_to_dst(clamped)
        if dst.is_int_unsigned():
            i32 = self.maximum(i32, 0, tl.PropagateNan.NONE)
        out = i32_to_dst(i32)
        if not has_inf:
            return out
        is_pos_inf = self.equal(f32_bits, 0x7F800000)
        is_neg_inf = self.equal(f32_bits, -0x00800000)
        lo = self.scalar_constant(dst.get_int_min_value(), dst)
        hi = self.scalar_constant(dst.get_int_max_value(), dst)
        return self.where(is_pos_inf, hi, self.where(is_neg_inf, lo, out))

    def cast(self, input: TensorTy, dst_ty: tl.dtype, fp_downcast_rounding: Optional[str] = None,
             overflow_mode: Optional[str] = None) -> TensorTy:
        src_ty = input.type
        src_sca_ty = src_ty.scalar
        dst_sca_ty = dst_ty.scalar
        if src_sca_ty == dst_sca_ty:
            return input
        if src_ty.is_block():
            dst_ty = src_ty.with_element_ty(dst_sca_ty)

        # For fp downcasting default rounding mode should be RTNE, for all other conversions it should
        # not be set
        fp_downcast_rounding = self._str_to_rounding_mode(fp_downcast_rounding)
        use_custom_rounding = False
        if dst_sca_ty.is_floating() and src_sca_ty.is_floating(
        ) and dst_sca_ty.primitive_bitwidth < src_sca_ty.primitive_bitwidth:
            if fp_downcast_rounding is None: fp_downcast_rounding = ir.ROUNDING_MODE.RTNE
            elif fp_downcast_rounding != ir.ROUNDING_MODE.RTNE: use_custom_rounding = True
        else:
            if fp_downcast_rounding is not None:
                raise ValueError("fp_downcast_rounding should be set only for truncating fp conversions. "
                                 "Source scalar type is " + str(src_sca_ty) + " and destination type is " +
                                 str(dst_sca_ty))

        if src_sca_ty == tl.int32 and dst_sca_ty == tl.bfloat16:
            from triton.runtime.interpreter import InterpreterBuilder
            if is_ascend_910b_arch(self.builder.options.arch) or isinstance(self.builder, InterpreterBuilder):
                return self._int32_to_bf16(input)

        if src_sca_ty == tl.uint32 and dst_sca_ty == tl.bfloat16:
            from triton.runtime.interpreter import InterpreterBuilder
            if is_ascend_910b_arch(self.builder.options.arch) or isinstance(self.builder, InterpreterBuilder):
                return self._uint32_to_bf16(input)

        if src_sca_ty == tl.uint64 and dst_sca_ty == tl.bfloat16:
            from triton.runtime.interpreter import InterpreterBuilder
            if is_ascend_910b_arch(self.builder.options.arch) or isinstance(self.builder, InterpreterBuilder):
                return self._uint64_to_bf16(input)

        int8_on_910b = tl.int8 in (src_sca_ty, dst_sca_ty) and is_ascend_910b_arch(self.builder.options.arch)
        if tl.int8 in (src_sca_ty, dst_sca_ty):
            other = dst_sca_ty if src_sca_ty.is_int8() else src_sca_ty
            storage_ty = self._software_storage_type(other)
            if storage_ty == tl.uint8:
                if src_sca_ty.is_int8():
                    return self._int8_to_fp8(input, dst_sca_ty)
                return self._fp8_to_int8(input, overflow_mode == "saturate")
            if storage_ty == tl.uint64:
                if src_sca_ty.is_int8():
                    return self._int8_to_fp64(input)
                return self._fp64_to_int8(input, overflow_mode == "saturate")

        from triton.runtime.interpreter import InterpreterBuilder
        is_interp = isinstance(self.builder, InterpreterBuilder)
        if (src_sca_ty.is_fp8() or dst_sca_ty.is_fp8()) and (is_ascend_910b_arch(self.builder.options.arch) or
                                                             (is_interp and
                                                              (src_sca_ty.is_int() or dst_sca_ty.is_int()))):
            if src_sca_ty.is_fp8() and dst_sca_ty.is_fp8():
                return self._fp32_to_fp8(self._fp8_to_fp32(input), dst_sca_ty, ir.ROUNDING_MODE.RTNE)
            if src_sca_ty.is_fp8() and dst_sca_ty.is_floating():
                if dst_sca_ty.is_fp32():
                    return self._fp8_to_fp32(input)
                if dst_sca_ty.is_bf16():
                    return self._fp8_to_bf16(input)
                if dst_sca_ty.is_fp16():
                    return self._fp8_to_fp16(input)
                if dst_sca_ty.is_fp64():
                    return self._fp8_to_fp64(input)
            if src_sca_ty.is_floating() and dst_sca_ty.is_fp8():
                sign8 = None
                if src_sca_ty.is_fp64():
                    f32 = self._fp64_to_fp32_rto(input)
                elif src_sca_ty.is_fp32():
                    f32 = input
                else:
                    # 910B/910C hardware vcast f16/bf16 -> f32 canonicalizes
                    # -NaN to +qNaN; extract the source sign bit first.
                    raw16 = self.cast(self.bitcast(input, tl.int16), tl.int32)
                    sign8 = self.and_(self.lshr(raw16, 8), 0x80)
                    f32 = self.cast(input, tl.float32)
                return self._fp32_to_fp8(f32, dst_sca_ty, fp_downcast_rounding, sign8=sign8)
            if src_sca_ty.is_int() and dst_sca_ty.is_fp8():
                return self._int_to_fp8(input, dst_sca_ty)
            if src_sca_ty.is_fp8() and dst_sca_ty.is_int():
                return self._fp8_to_int(input, dst_sca_ty, overflow_mode == "saturate")

        if (overflow_mode == "saturate" and src_sca_ty.is_floating() and dst_sca_ty.is_int()
                and not dst_sca_ty.is_bool()
                and not (dst_sca_ty.is_int8() and src_sca_ty in (tl.float16, tl.bfloat16, tl.float32))):
            raise ValueError(f"Saturating {src_sca_ty} to {dst_sca_ty} is unsupported")

        if (src_sca_ty.is_fp8e4b15() or dst_sca_ty.is_fp8e4b15()) and not is_interp:
            assert self.builder.codegen_fns.get(
                "convert_custom_types") is not None, "target doesn't provide conversion for this type."
            return self.builder.codegen_fns["convert_custom_types"](input, dst_ty, fp_downcast_rounding, _semantic=self)
        # Casting with customized floating types involved: fp8 <=> bf16, fp16, fp32, fp64
        # and non-default rounding modes for downcasting
        if (src_sca_ty.is_fp8() and dst_sca_ty.is_floating()) or \
           (src_sca_ty.is_floating() and dst_sca_ty.is_fp8()) or \
           use_custom_rounding:
            return self.tensor(
                self.builder.create_fp_to_fp(input.handle, dst_ty.to_ir(self.builder), fp_downcast_rounding), dst_ty)

        if dst_sca_ty.is_int8():
            if overflow_mode == "saturate":
                if int8_on_910b and src_ty.is_block() and src_sca_ty in (tl.int16, tl.int32, tl.int64, tl.uint64,
                                                                         tl.float16, tl.bfloat16, tl.float32):
                    return self._saturate_to_byte_910b(input, dst_sca_ty)
                if src_sca_ty in (tl.float16, tl.bfloat16, tl.float32):
                    fp32_val = self.cast(input, tl.float32)
                    fp32_val = self.where(self.equal(fp32_val, fp32_val), fp32_val, 0.)
                    fp32_val = self.clamp(fp32_val, self.to_tensor(-128.), self.to_tensor(127.), tl.PropagateNan.NONE)
                    return self.cast(self.cast(fp32_val, tl.int32), dst_sca_ty)
            elif src_sca_ty in (tl.float16, tl.bfloat16, tl.float32):
                fp32_val = self.cast(input, tl.float32)
                # At and beyond 2**31 each finite FP32 value has a zero low byte.
                magnitude = self.and_(self.bitcast(fp32_val, tl.int32), 0x7fffffff)
                safe = self.where(self.less_than(magnitude, 0x4f000000), fp32_val, 0.)
                return self.cast(self.cast(safe, tl.int32), dst_sca_ty)

        # bf16 <=> (not fp32)
        if (src_sca_ty.is_fp16() and not dst_sca_ty.is_fp32()) or \
           (src_sca_ty.is_bf16() and not dst_sca_ty.is_fp32()):
            return self.cast(self.cast(input, tl.float32), dst_sca_ty)

        # Standard floating types' casting: truncation
        #   fp64 => fp32, fp16, bf16
        #   fp32 => fp16, bf16
        truncate_fp = src_sca_ty.is_floating() and \
            dst_sca_ty.is_floating() and \
            src_sca_ty.primitive_bitwidth > dst_sca_ty.primitive_bitwidth
        if truncate_fp:
            return self.tensor(self.builder.create_fp_trunc(input.handle, dst_ty.to_ir(self.builder)), dst_ty)

        # Standard floating types' casting: extension
        #   fp32 => fp64
        #   fp16 => fp32, fp64
        #   bf16 => fp32, fp64
        ext_fp = src_sca_ty.is_floating() and \
            dst_sca_ty.is_floating() and \
            src_sca_ty.primitive_bitwidth < dst_sca_ty.primitive_bitwidth
        if ext_fp:
            return self.tensor(self.builder.create_fp_ext(input.handle, dst_ty.to_ir(self.builder)), dst_ty)

        # Casting between integer types
        if src_sca_ty.is_int() and dst_sca_ty.is_int() and \
           (src_sca_ty.int_bitwidth != dst_sca_ty.int_bitwidth or src_sca_ty.int_signedness != dst_sca_ty.int_signedness):
            sign_extend = src_sca_ty.is_int_signed() and not src_sca_ty.is_bool()
            if dst_sca_ty.is_bool():
                ty = input.dtype.to_ir(self.builder)
                _0 = self.tensor(self.builder.get_null_value(ty), input.dtype)
                return self.not_equal(input, _0)
            if overflow_mode == "saturate":
                lo, hi = dst_sca_ty.get_int_min_value(), dst_sca_ty.get_int_max_value()
                if src_sca_ty.is_int8() and dst_sca_ty.is_int_unsigned():
                    if int8_on_910b and src_ty.is_block() and dst_sca_ty.is_uint8():
                        return self._saturate_to_byte_910b(input, dst_sca_ty)
                    # Perform the max in I16; a byte max is legalized through floating-point arithmetic on 910B.
                    wide = self.cast(input, tl.int16)
                    clipped = self.maximum(wide, self.scalar_constant(0, tl.int16), tl.PropagateNan.NONE)
                    return self.cast(clipped, dst_sca_ty)
                if src_sca_ty in (tl.uint16, tl.uint32, tl.uint64) and src_sca_ty.get_int_max_value() > hi:
                    # Bias the unsigned order into signed lanes for the hardware signed minimum.
                    signed_ty = tl.get_int_dtype(src_sca_ty.int_bitwidth, signed=True)
                    bias = signed_ty.get_int_min_value()
                    signed = self.bitcast(input, signed_ty)
                    biased = self.xor_(signed, self.scalar_constant(bias, signed_ty))
                    bounded = self.minimum(biased, self.scalar_constant(hi + bias, signed_ty), tl.PropagateNan.NONE)
                    if src_sca_ty.int_bitwidth == dst_sca_ty.int_bitwidth:
                        bounded = self.xor_(bounded, self.scalar_constant(bias, signed_ty))
                    return self.cast(bounded, dst_sca_ty)
                if src_sca_ty.get_int_min_value() < lo:
                    input = self.maximum(input, self.scalar_constant(lo, src_sca_ty), tl.PropagateNan.NONE)
                if src_sca_ty.get_int_max_value() > hi:
                    input = self.minimum(input, self.scalar_constant(hi, src_sca_ty), tl.PropagateNan.NONE)
            if (is_ascend_910b_arch(self.builder.options.arch) and not sign_extend
                    and src_sca_ty in (tl.uint16, tl.uint32) and dst_sca_ty.int_bitwidth > src_sca_ty.int_bitwidth):
                # BiShengIR on 910B/910C lowers arith.extui for u16/u32 widening
                # as sign-extension. Sign-extend explicitly and mask off upper bits.
                if src_sca_ty == tl.uint16:
                    i32_ty = src_ty.with_element_ty(tl.int32) if src_ty.is_block() else tl.int32
                    signed = self.bitcast(input, tl.int16)
                    wide32 = self.tensor(self.builder.create_int_cast(signed.handle, i32_ty.to_ir(self.builder), True),
                                         i32_ty)
                    zext32 = self.and_(wide32, self.scalar_constant(0xffff, tl.int32))
                    if dst_sca_ty == tl.int32:
                        return zext32
                    if dst_sca_ty == tl.uint32:
                        return self.bitcast(zext32, tl.uint32)
                    return self.tensor(self.builder.create_int_cast(zext32.handle, dst_ty.to_ir(self.builder), True),
                                       dst_ty)
                signed = self.bitcast(input, tl.int32)
                wide64 = self.tensor(self.builder.create_int_cast(signed.handle, dst_ty.to_ir(self.builder), True),
                                     dst_ty)
                return self.and_(wide64, self.scalar_constant(0xffffffff, dst_sca_ty))
            return self.tensor(self.builder.create_int_cast(input.handle, dst_ty.to_ir(self.builder), sign_extend),
                               dst_ty)

        # Casting standard floating types to integer types
        if src_sca_ty.is_standard_floating() and dst_sca_ty.is_int():
            if dst_sca_ty.is_bool():
                ty = input.dtype.to_ir(self.builder)
                _0 = self.tensor(self.builder.get_null_value(ty), input.dtype)
                return self.not_equal(input, _0)
            if (is_ascend_910b_arch(self.builder.options.arch) and src_sca_ty == tl.float32
                    and dst_sca_ty in (tl.uint16, tl.uint32, tl.uint64)):
                return self._fp32_to_uint_910b(input, dst_sca_ty)
            if dst_sca_ty.is_int_signed():
                return self.tensor(self.builder.create_fp_to_si(input.handle, dst_ty.to_ir(self.builder)), dst_ty)
            else:
                return self.tensor(self.builder.create_fp_to_ui(input.handle, dst_ty.to_ir(self.builder)), dst_ty)

        # Casting integer types to standard floating types
        if src_sca_ty.is_int() and dst_sca_ty.is_standard_floating():
            if is_ascend_910b_arch(self.builder.options.arch) and dst_sca_ty in (tl.float16, tl.bfloat16, tl.float32):
                if src_sca_ty == tl.uint16:
                    f32 = self.cast(self.cast(input, tl.int32), tl.float32)
                    return f32 if dst_sca_ty == tl.float32 else self.cast(f32, dst_sca_ty)
                if src_sca_ty == tl.uint32:
                    f32 = self._uint32_to_fp32(input)
                    return f32 if dst_sca_ty == tl.float32 else self.cast(f32, dst_sca_ty)
                if src_sca_ty == tl.uint64:
                    f32 = self._uint64_to_fp32(input)
                    return f32 if dst_sca_ty == tl.float32 else self.cast(f32, dst_sca_ty)
            if src_sca_ty.is_bool() or not src_sca_ty.is_int_signed():
                return self.tensor(self.builder.create_ui_to_fp(input.handle, dst_ty.to_ir(self.builder)), dst_ty)
            else:
                return self.tensor(self.builder.create_si_to_fp(input.handle, dst_ty.to_ir(self.builder)), dst_ty)

        # Casting pointer types to integer types
        if src_sca_ty.is_ptr() and dst_sca_ty.is_int():
            bitwidth = dst_sca_ty.int_bitwidth
            if bitwidth == 64:
                return self.tensor(self.builder.create_ptr_to_int(input.handle, dst_ty.to_ir(self.builder)), dst_ty)
            if bitwidth == 1:
                return self.not_equal(self.cast(input, tl.int64), self.tensor(self.builder.get_int64(0), tl.int64))

        # Casting integer types to pointer types
        if src_sca_ty.is_int() and dst_sca_ty.is_ptr():
            return self.tensor(self.builder.create_int_to_ptr(input.handle, dst_ty.to_ir(self.builder)), dst_ty)

        # Casting pointer types to pointer types
        if src_sca_ty.is_ptr() and dst_sca_ty.is_ptr():
            return self.tensor(self.builder.create_bitcast(input.handle, dst_ty.to_ir(self.builder)), dst_ty)

        assert False, f'cannot cast {input} to {dst_ty}'

# ===----------------------------------------------------------------------===//
#                               Memory Operators
# ===----------------------------------------------------------------------===//

    def _str_to_load_cache_modifier(self, cache_modifier):
        cache = ir.CACHE_MODIFIER.NONE  # default
        if cache_modifier:
            if cache_modifier == ".ca":
                cache = ir.CACHE_MODIFIER.CA
            elif cache_modifier == ".cg":
                cache = ir.CACHE_MODIFIER.CG
            elif cache_modifier == ".cv":
                cache = ir.CACHE_MODIFIER.CV
            else:
                raise ValueError(f"Cache modifier {cache_modifier} not supported")
        return cache

    def _str_to_store_cache_modifier(self, cache_modifier):
        cache = ir.CACHE_MODIFIER.NONE  # default
        if cache_modifier:
            if cache_modifier == ".wb":
                cache = ir.CACHE_MODIFIER.WB
            elif cache_modifier == ".cg":
                cache = ir.CACHE_MODIFIER.CG
            elif cache_modifier == ".cs":
                cache = ir.CACHE_MODIFIER.CS
            elif cache_modifier == ".wt":
                cache = ir.CACHE_MODIFIER.WT
            else:
                raise ValueError(f"Cache modifier {cache_modifier} not supported")
        return cache

    def _str_to_eviction_policy(self, eviction_policy):
        eviction = ir.EVICTION_POLICY.NORMAL  # default
        if eviction_policy:
            if eviction_policy == "evict_last":
                eviction = ir.EVICTION_POLICY.EVICT_LAST
            elif eviction_policy == "evict_first":
                eviction = ir.EVICTION_POLICY.EVICT_FIRST
            else:
                raise ValueError(f"Eviction policy {eviction_policy} not supported")
        return eviction

    def _str_to_padding_option(self, padding_option):
        padding = None  # default
        if padding_option:
            if padding_option == "zero":
                padding = ir.PADDING_OPTION.PAD_ZERO
            elif padding_option == "nan":
                padding = ir.PADDING_OPTION.PAD_NAN
            else:
                raise ValueError(f"Padding option {padding_option} not supported")
        return padding

    def _str_to_sem(self, sem_option):
        sem = ir.MEM_SEMANTIC.ACQUIRE_RELEASE
        if sem_option:
            if sem_option == "acquire":
                sem = ir.MEM_SEMANTIC.ACQUIRE
            elif sem_option == "release":
                sem = ir.MEM_SEMANTIC.RELEASE
            elif sem_option == "acq_rel":
                sem = ir.MEM_SEMANTIC.ACQUIRE_RELEASE
            elif sem_option == "relaxed":
                sem = ir.MEM_SEMANTIC.RELAXED
            else:
                raise ValueError(f"Memory semantic {sem_option} not supported")
        return sem

    def _str_to_scope(self, scope_option):
        scope = ir.MEM_SYNC_SCOPE.GPU
        if scope_option:
            if scope_option == "gpu":
                scope = ir.MEM_SYNC_SCOPE.GPU
            elif scope_option == "cta":
                scope = ir.MEM_SYNC_SCOPE.CTA
            elif scope_option == "sys":
                scope = ir.MEM_SYNC_SCOPE.SYSTEM
            else:
                raise ValueError(f"Memory semantic {scope_option} not supported")
        return scope

    def _canonicalize_boundary_check(self, boundary_check, block_shape):
        if boundary_check:
            if not hasattr(boundary_check, "__iter__"):
                boundary_check = [boundary_check]
            boundary_check = [elem.value if isinstance(elem, tl.constexpr) else elem for elem in boundary_check]
            for dim in boundary_check:
                assert isinstance(dim, int) and 0 <= dim < len(block_shape)
            assert len(boundary_check) > 0
            assert len(boundary_check) == len(set(boundary_check)), "Duplicate dimension in `boundary_check`"
            return sorted(boundary_check)
        return ()

    def _software_storage_type(self, dtype: tl.dtype) -> Optional[tl.dtype]:
        from triton.runtime.interpreter import InterpreterBuilder

        if (dtype.is_fp8() or dtype.is_fp64()) and (is_ascend_910b_arch(self.builder.options.arch)
                                                    or isinstance(self.builder, InterpreterBuilder)):
            return tl.uint8 if dtype.is_fp8() else tl.uint64
        return None

    def _encode_fp8_scalar_bits(self, value, elem: tl.dtype) -> int:
        unsigned_zero = elem.is_fp8e4b8() or elem.is_fp8e5b16()
        if value == 0:
            sign = int(not unsigned_zero and math.copysign(1., value) < 0)
            return sign << 7
        if isinstance(value, float) and math.isnan(value):
            if elem.is_fp8e4b15():
                raise ValueError("fp8e4b15 has no NaN encoding")
            return 0x80 if unsigned_zero else (0x7e if elem.is_fp8e5() else 0x7f)
        # 2**16 overflows every supported FP8 format, including at ties-to-even.
        magnitude = min(abs(value), 2**16)
        width = elem.fp_mantissa_width
        exponent = max(math.frexp(magnitude)[1] - 1, 1 - elem.exponent_bias)
        code = ((exponent + elem.exponent_bias - 1) << width) + round(math.ldexp(magnitude, width - exponent))
        if elem.is_fp8e4b15():
            code = min(code, 0x7e)
        elif unsigned_zero and code > 127:
            code = 0x80
        else:
            code = min(code, 0x7c if elem.is_fp8e5() else 0x7f)
        if value < 0 and (code or not unsigned_zero):
            code |= 0x80
        return code

    def memory_value_to_tensor(self, value: TensorTy | tl.constexpr | int | float, ptr: TensorTy) -> TensorTy:
        value = tl._unwrap_if_constexpr(value)
        if not isinstance(value, (int, float)) or not ptr.dtype.is_ptr():
            return self.to_tensor(value)
        elem = ptr.dtype.element_ty.scalar
        storage = self._software_storage_type(elem)
        if storage is None:
            return self.to_tensor(value)
        if elem.is_fp64():
            if value == 0:
                sign = int(math.copysign(1., value) < 0)
                return self.bitcast(self.scalar_constant(sign << 63, storage), elem)
            return self.scalar_constant(float(value), elem)
        code = self._encode_fp8_scalar_bits(value, elem)
        return self.bitcast(self.scalar_constant(code, storage), elem)

    def _load_block_pointer(self, ptr, mask, other, boundary_check, padding, cache, eviction, is_volatile):
        # Load by a block pointer: `pointer_type<block_type<>>`
        # Block pointer can not have `mask` and `other` arguments
        if mask is not None or other is not None:
            raise ValueError("`mask` and `other` arguments cannot be specified for loading block pointers")

        elt_ty = ptr.type.element_ty.element_ty
        assert elt_ty != tl.int1, "`tl.int1` should be rewritten in `tl.make_block_ptr`"
        if padding == ir.PADDING_OPTION.PAD_NAN:
            if elt_ty.is_int():
                raise ValueError("Padding option `nan` is not supported for integer block pointers")
            if elt_ty.is_fp8e4b15():
                raise ValueError("fp8e4b15 has no NaN encoding for block-pointer padding")

        # `dst_ty` is de-referenced type of the pointer type
        dst_ty = ptr.type.element_ty

        # Check `boundary_check` argument
        boundary_check = self._canonicalize_boundary_check(boundary_check, dst_ty.get_block_shapes())

        if boundary_check and padding is None:
            padding = ir.PADDING_OPTION.PAD_ZERO

    # Build IR
        return self.tensor(
            self.builder.create_tensor_pointer_load(ptr.handle, boundary_check, padding, cache, eviction, is_volatile),
            dst_ty)

    def _load_legacy(self, ptr, mask, other, boundary_check, padding, cache, eviction, is_volatile, care_padding):
        # Load by a tensor of pointers or a pointer of scalar: `block_type<pointer_type<>>` or `pointer_type<>`
        if not ptr.type.scalar.is_ptr():
            raise ValueError(f"Unsupported ptr type {ptr.type.__repr__()} in `tl.load`")

        # Check `mask`, `other`, `boundary_check`, and `padding` arguments
        if mask is None and other is not None:
            raise ValueError("`other` cannot be provided without `mask`")
        if padding or boundary_check:
            raise ValueError("`padding_option` or `boundary_check` argument is not supported for loading a tensor of"
                             "pointers or loading a scalar. Because the compiler does not know the boundary; please "
                             "use block pointers (defined by `make_block_ptr`) instead")

        if mask is not None and other is None and care_padding == True:  # noqa: E712
            # Get element type to determine default padding value
            elt_ty = ptr.type.scalar.element_ty
            # Use 0.0 for floating point types, 0 for integer types
            default_value = 0.0 if elt_ty.is_floating() else 0
            other = self.memory_value_to_tensor(default_value, ptr)
        # For a pointer of scalar, check the type of `mask` and `other`
        if not ptr.type.is_block():
            if mask and mask.type.is_block():
                raise ValueError("Mask argument cannot be block type if pointer argument is not a block")
            if other and other.type.is_block():
                raise ValueError("Other argument cannot be block type if pointer argument is not a block")

        # Make `mask` and `other` into the same shape as `ptr`
        if ptr.type.is_block():
            if mask is not None:
                ptr, mask = self.broadcast_impl_value(ptr, mask)
            if other is not None:
                ptr, other = self.broadcast_impl_value(ptr, other)

        # Get `pointer_type<elt_ty>` and `elt_ty`
        ptr_ty = ptr.type.scalar
        elt_ty = ptr_ty.element_ty

        # Treat `pointer_type<tl.int1>` as `pointer_type<tl.int8>`
        is_bool = elt_ty == tl.int1
        if is_bool:
            elt_ty = tl.int8
            ptr_ty = tl.pointer_type(elt_ty, ptr_ty.address_space)
            ptr = self.cast(ptr, ptr_ty)

        # Cast `other` into `elt_ty` type
        if other is not None:
            other = self.cast(other, elt_ty)

        # Create loaded result type `dst_ty`
        if ptr.type.is_block():
            dst_ty = ptr.type.with_element_ty(elt_ty)
        else:
            # Load by de-referencing the pointer of scalar
            dst_ty = elt_ty

        # Build IR
        if mask is None:
            load_handle = self.builder.create_load(ptr.handle, cache, eviction, is_volatile)
        else:
            load_handle = self.builder.create_masked_load(ptr.handle, mask.handle, other.handle if other else None,
                                                          cache, eviction, is_volatile)

        if is_bool:
            load_handle.set_attr("was_bool_to_int8", self.builder.get_bool_attr(True))

        ret = self.tensor(load_handle, dst_ty)
        # Do not cast back to int1 when is_bool=true. We directly use the int8 tensor given by tl.load
        if is_bool:
            ret.was_bool_to_int8 = True

        return ret

    def load(self, ptr: TensorTy, mask: Optional[TensorTy], other: Optional[TensorTy], boundary_check: Tuple,
             padding_option: str, cache_modifier: str, eviction_policy: str, is_volatile: bool,
             care_padding: bool) -> TensorTy:
        # Cache, eviction and padding options
        cache = self._str_to_load_cache_modifier(cache_modifier)
        eviction = self._str_to_eviction_policy(eviction_policy)
        padding = self._str_to_padding_option(padding_option)

        if ptr.type.is_ptr() and ptr.type.element_ty.is_block():
            # Load by a block pointer: `pointer_type<block_type<>>`
            return self._load_block_pointer(ptr, mask, other, boundary_check, padding, cache, eviction, is_volatile)
        else:
            # Load by a tensor of pointers or a pointer of scalar: `block_type<pointer_type<>>` or `pointer_type<>`
            return self._load_legacy(ptr, mask, other, boundary_check, padding, cache, eviction, is_volatile,
                                     care_padding)

    def descriptor_load(self, desc: tl.tensor_descriptor_base, offsets, cache_modifier: str,
                        eviction_policy: str) -> TensorTy:
        assert isinstance(desc, tl.tensor_descriptor_base)
        ndim = len(desc.block_shape)
        assert len(offsets) == ndim, f"expected {ndim} offsets, but got {len(offsets)}"

        offsets = self._convert_to_ir_values(offsets, require_i64=False)
        x = self.builder.create_descriptor_load(desc.handle, offsets, self._str_to_load_cache_modifier(cache_modifier),
                                                self._str_to_eviction_policy(eviction_policy))
        return self.tensor(x, desc.block_type)

    def validate_store_like(self, desc: tl.tensor_descriptor_base, value: TensorTy, offsets) -> None:
        assert isinstance(desc, tl.tensor_descriptor_base)
        ndim = len(desc.block_shape)
        assert len(offsets) == ndim, f"expected {ndim} offsets, but got {len(offsets)}"
        assert value.shape == desc.block_shape

    def descriptor_store(self, desc: tl.tensor_descriptor_base, value: TensorTy, offsets) -> TensorTy:
        self.validate_store_like(desc, value, offsets)
        # implicitly cast to the descriptor's type
        value = self.cast(value, desc.dtype)
        offsets = self._convert_to_ir_values(offsets, require_i64=False)
        return self.tensor(self.builder.create_descriptor_store(desc.handle, value.handle, offsets), tl.void)

    def descriptor_atomic_add(self, desc: tl.tensor_descriptor_base, value: TensorTy, offsets) -> TensorTy:
        self.validate_store_like(desc, value, offsets)
        assert desc.dtype in {tl.uint32, tl.int32, tl.uint64, tl.float32, tl.float16, tl.bfloat16}, "Unsupported dtype"
        offsets = self._convert_to_ir_values(offsets, require_i64=False)
        kind = ir.DESCRIPTOR_REDUCE_KIND.ADD
        return self.tensor(self.builder.create_descriptor_reduce(kind, desc.handle, value.handle, offsets), tl.void)

    def _has_native_tma(self, ):
        target = driver.active.get_current_target()
        return (target.backend == "cuda" and target.arch >= 90)

    def _descriptor_atomic_min_max_supported(self, dtype):
        assert dtype in {tl.uint32, tl.int32, tl.uint64, tl.int64, tl.float16, tl.bfloat16}, "Unsupported dtype"
        if dtype in {tl.float16, tl.bfloat16}:
            assert self._has_native_tma(), "16-bit float types require native tma support"

    def descriptor_atomic_min(self, desc: tl.tensor_descriptor_base, value: TensorTy, offsets) -> TensorTy:
        self.validate_store_like(desc, value, offsets)
        self._descriptor_atomic_min_max_supported(desc.dtype)
        offsets = self._convert_to_ir_values(offsets, require_i64=False)
        kind = ir.DESCRIPTOR_REDUCE_KIND.MIN
        return self.tensor(self.builder.create_descriptor_reduce(kind, desc.handle, value.handle, offsets), tl.void)

    def descriptor_atomic_max(self, desc: tl.tensor_descriptor_base, value: TensorTy, offsets) -> TensorTy:
        self.validate_store_like(desc, value, offsets)
        self._descriptor_atomic_min_max_supported(desc.dtype)
        offsets = self._convert_to_ir_values(offsets, require_i64=False)
        kind = ir.DESCRIPTOR_REDUCE_KIND.MAX
        return self.tensor(self.builder.create_descriptor_reduce(kind, desc.handle, value.handle, offsets), tl.void)

    def descriptor_atomic_and(self, desc: tl.tensor_descriptor_base, value: TensorTy, offsets) -> TensorTy:
        self.validate_store_like(desc, value, offsets)
        assert desc.dtype in {tl.uint32, tl.int32, tl.uint64, tl.int64}, "Unsupported dtype"
        offsets = self._convert_to_ir_values(offsets, require_i64=False)
        kind = ir.DESCRIPTOR_REDUCE_KIND.AND
        return self.tensor(self.builder.create_descriptor_reduce(kind, desc.handle, value.handle, offsets), tl.void)

    def descriptor_atomic_or(self, desc: tl.tensor_descriptor_base, value: TensorTy, offsets) -> TensorTy:
        self.validate_store_like(desc, value, offsets)
        assert desc.dtype in {tl.uint32, tl.int32, tl.uint64, tl.int64}, "Unsupported dtype"
        offsets = self._convert_to_ir_values(offsets, require_i64=False)
        kind = ir.DESCRIPTOR_REDUCE_KIND.OR
        return self.tensor(self.builder.create_descriptor_reduce(kind, desc.handle, value.handle, offsets), tl.void)

    def descriptor_atomic_xor(self, desc: tl.tensor_descriptor_base, value: TensorTy, offsets) -> TensorTy:
        self.validate_store_like(desc, value, offsets)
        assert desc.dtype in {tl.uint32, tl.int32, tl.uint64, tl.int64}, "Unsupported dtype"
        offsets = self._convert_to_ir_values(offsets, require_i64=False)
        kind = ir.DESCRIPTOR_REDUCE_KIND.XOR
        return self.tensor(self.builder.create_descriptor_reduce(kind, desc.handle, value.handle, offsets), tl.void)

    def descriptor_gather(self, desc, x_offsets, y_offset, cache_modifier: str, eviction_policy: str) -> TensorTy:
        assert isinstance(desc, tl.tensor_descriptor_base)
        assert cache_modifier == "", "cache modifier is not supported yet"
        assert eviction_policy == "", "eviction policy is not supported yet"

        # Validate descriptor.
        assert len(desc.block_shape) == 2, f"descriptor must be 2D, but got {desc.block_shape}"
        assert desc.block_shape[0] == 1, f"descriptor block must have 1 row, but got {desc.block_shape}"

        # Validate offsets.
        assert len(x_offsets.shape) == 1, f"x offsets must be 1D, but got {x_offsets.shape}"

        # Validate minimum block size.
        assert x_offsets.shape[0] >= 8, f"descriptor gather must have at least 8 rows, but got {x_offsets.shape}"
        dtype = desc.dtype
        min_cols = 32 // dtype.primitive_bitwidth * 8
        assert desc.block_shape[
            1] >= min_cols, f"descriptor gather of {dtype} must have at least {min_cols} columns, but got {desc.block_shape[1]}"

        type = tl.block_type(desc.dtype, [x_offsets.shape[0], desc.block_shape[1]])
        y_offset = self._convert_to_ir_values((y_offset, ), require_i64=False)[0]
        x = self.builder.create_descriptor_gather(desc.handle, x_offsets.handle, y_offset, type.to_ir(self.builder))
        return self.tensor(x, type)

    def descriptor_scatter(self, desc, value: TensorTy, x_offsets, y_offset) -> TensorTy:
        assert isinstance(desc, tl.tensor_descriptor_base)

        # Validate descriptor.
        assert len(desc.block_shape) == 2, f"descriptor must be 2D, but got {desc.block_shape}"
        assert desc.block_shape[0] == 1, f"descriptor block must have 1 row, but got {desc.block_shape}"

        # Validate offsets.
        assert len(x_offsets.shape) == 1, f"x offsets must be 1D, but got {x_offsets.shapae}"

        # Validate minimum block size.
        assert x_offsets.shape[0] >= 8, f"descriptor scatter must have at least 8 rows, but got {x_offsets.shape}"
        dtype = desc.dtype
        min_cols = 32 // dtype.primitive_bitwidth * 8
        assert desc.block_shape[
            1] >= min_cols, f"descriptor scatter of {dtype} must have at least {min_cols} columns, but got {desc.block_shape[1]}"

        y_offset = self._convert_to_ir_values((y_offset, ), require_i64=False)[0]
        self.builder.create_descriptor_scatter(desc.handle, value.handle, x_offsets.handle, y_offset)
        return self.tensor(None, tl.void)

    def _store_block_pointer(self, ptr, val, mask, boundary_check, cache, eviction):
        # Store by a block pointer: `pointer_type<block_type<>>`
        # Block pointers can not have the `mask` argument
        if mask is not None:
            raise ValueError("`mask` and `other` arguments cannot be specified for loading block pointers")

        # Check same shape and element type
        block_shape = ptr.type.element_ty.get_block_shapes()
        if not val.type.is_block():
            val = self.broadcast_impl_shape(val, block_shape)
        assert val.type.is_block(), "Value argument must be block type or a scalar"
        assert block_shape == val.type.get_block_shapes(
        ), f"Block shape({block_shape}) and value shape({val.type.get_block_shapes()}) mismatch"
        assert ptr.type.element_ty.element_ty == val.type.element_ty, f"Block element type({ptr.type.element_ty.element_ty}) and value element type({val.type.element_ty}) mismatch"

        elt_ty = ptr.type.element_ty.element_ty
        assert elt_ty != tl.int1, "`tl.int1` should be rewritten in `tl.make_block_ptr`"

        # Check `boundary_check` argument
        boundary_check = self._canonicalize_boundary_check(boundary_check, block_shape)

        # Cast to target data type
        val = self.cast(val, elt_ty)

        # Build IR
        return self.tensor(
            self.builder.create_tensor_pointer_store(ptr.handle, val.handle, boundary_check, cache, eviction), tl.void)

    def _store_legacy(self, ptr, val, mask, boundary_check, cache, eviction):
        # Store by a tensor of pointers or a pointer of scalar: `block_type<pointer_type<>>` or `pointer_type<>`
        if not ptr.type.scalar.is_ptr():
            raise ValueError(f"Unsupported ptr type {ptr.type.__repr__()} in `tl.store`")

        # Check `boundary_check` argument
        if boundary_check:
            raise ValueError("`boundary_check` argument is not supported for storing a tensor of pointers or storing a "
                             "scalar. Because the compiler does not know the boundary; please use block pointers "
                             "(defined by `make_block_ptr`) instead")

        # For a pointer of scalar, check the type of `val` and `mask`
        if not ptr.type.is_block():
            if val.type.is_block():
                raise ValueError("Value argument cannot be block type if pointer argument is not a block")
            if mask and mask.type.is_block():
                raise ValueError("Mask argument cannot be block type if pointer argument is not a block")

        # Make `mask` and `val` into the same shape as `ptr`
        if ptr.type.is_block():
            val = self.broadcast_impl_shape(val, ptr.type.get_block_shapes())
            if mask is not None:
                mask = self.broadcast_impl_shape(mask, ptr.type.get_block_shapes())

        ptr_ty = ptr.type.scalar
        elt_ty = ptr_ty.element_ty

        # Treat `pointer_type<tl.int1>` as `pointer_type<tl.int8>`
        if elt_ty == tl.int1:
            elt_ty = tl.int8
            ptr_ty = tl.pointer_type(elt_ty, ptr_ty.address_space)
            ptr = self.cast(ptr, ptr_ty)

        # Cast to target data type
        val = self.cast(val, elt_ty)

        # Build IR
        if mask is None:
            return self.tensor(self.builder.create_store(ptr.handle, val.handle, cache, eviction), tl.void)
        if not mask.type.scalar.is_bool():
            raise ValueError("Mask must have boolean scalar type")
        return self.tensor(self.builder.create_masked_store(ptr.handle, val.handle, mask.handle, cache, eviction),
                           tl.void)

    def store(self, ptr: TensorTy, val: TensorTy, mask: Optional[TensorTy], boundary_check, cache_modifier: str,
              eviction_policy: str) -> TensorTy:
        # Cache and eviction options
        cache = self._str_to_store_cache_modifier(cache_modifier)
        eviction = self._str_to_eviction_policy(eviction_policy)

        if ptr.type.is_const() or ptr.type.scalar.is_const():
            raise ValueError("Cannot store to a constant pointer")

        if ptr.type.is_ptr() and ptr.type.element_ty.is_block():
            # Store by a block pointer: `pointer_type<block_type<>>`
            return self._store_block_pointer(ptr, val, mask, boundary_check, cache, eviction)
        else:
            # Store by a tensor of pointers or a pointer of scalar: `block_type<pointer_type<>>` or `pointer_type<>`
            return self._store_legacy(ptr, val, mask, boundary_check, cache, eviction)

#########
# atomic
#########

    def atomic_cas(self, ptr: TensorTy, cmp: TensorTy, val: TensorTy, sem: str, scope: str) -> TensorTy:
        sem = self._str_to_sem(sem)
        scope = self._str_to_scope(scope)
        element_ty = ptr.type.scalar.element_ty
        if not is_compile_on_910_95:
            supported_types = [tl.int8, tl.uint8, tl.int16, tl.int32, tl.int64, tl.float16, tl.bfloat16, tl.float32]
            if element_ty not in supported_types:
                raise ValueError(f"atomic_cas does not support {str(element_ty)}. "
                                 "All support dtypes are int8, uint8, int16, int32, int64, float16, bfloat16, float32.")
        else:
            unsupported_types = [tl.int1]
            if element_ty in unsupported_types:
                raise ValueError(
                    f"atomic_cas does not support {str(element_ty)}. "
                    "All support dtypes are int8, uint8, int16, uint16, int32, uint32, int64, uint64, fp8e4m3, fp8e5m2, float16, bfloat16, float32."
                )
        return self.tensor(self.builder.create_atomic_cas(ptr.handle, cmp.handle, val.handle, sem, scope), val.type)

    def atom_red_typechecking_impl(self, ptr: TensorTy, val: TensorTy, mask: TensorTy,
                                   op: str) -> Tuple[TensorTy, TensorTy, TensorTy]:
        if not ptr.type.scalar.is_ptr():
            raise ValueError("Pointer argument of store instruction is " + ptr.type.__repr__())
        if ptr.type.is_const() or ptr.type.element_ty.is_const():
            raise ValueError("Cannot store to a constant pointer")
        if ptr.type.is_block():
            if mask is not None:
                mask = self.broadcast_impl_shape(mask, ptr.type.get_block_shapes())
            if val is not None:
                val = self.broadcast_impl_shape(val, ptr.type.get_block_shapes())
        val = self.cast(val, ptr.type.scalar.element_ty)
        if mask is None:
            mask_ir = self.builder.get_int1(True)
            mask_ty = tl.int1
            if ptr.type.is_block():
                mask_ty = ptr.type.with_element_ty(tl.int1)
                mask_ir = self.builder.create_splat(mask_ty.to_ir(self.builder), mask_ir)
            mask = self.tensor(mask_ir, mask_ty)
        return ptr, val, mask

    def _signbit(self, x: TensorTy) -> TensorTy:
        bitwidth = x.dtype.primitive_bitwidth
        idtype = tl.get_int_dtype(bitwidth=bitwidth, signed=False)
        ix = self.bitcast(x, idtype)
        signbit = self.lshr(ix, bitwidth - 1)
        return self.cast(signbit, tl.int1)

    def atomic_max(self, ptr: TensorTy, val: TensorTy, mask: TensorTy, sem: str, scope: str) -> TensorTy:
        ptr, val, mask = self.atom_red_typechecking_impl(ptr, val, mask, 'max')
        sem = self._str_to_sem(sem)
        scope = self._str_to_scope(scope)
        sca_ty = val.type.scalar
        # direct call to atomic_max for integers
        if sca_ty.is_int():
            if sca_ty.is_int_signed():
                return self.tensor(
                    self.builder.create_atomic_rmw(ir.ATOMIC_OP.MAX, ptr.handle, val.handle, mask.handle, sem, scope),
                    val.type)
            else:
                return self.tensor(
                    self.builder.create_atomic_rmw(ir.ATOMIC_OP.UMAX, ptr.handle, val.handle, mask.handle, sem, scope),
                    val.type)
        # Design for NPU
        return self.tensor(
            self.builder.create_atomic_rmw(ir.ATOMIC_OP.MAX, ptr.handle, val.handle, mask.handle, sem, scope), val.type)

    def atomic_min(self, ptr: TensorTy, val: TensorTy, mask: TensorTy, sem: str, scope: str) -> TensorTy:
        ptr, val, mask = self.atom_red_typechecking_impl(ptr, val, mask, 'min')
        sem = self._str_to_sem(sem)
        scope = self._str_to_scope(scope)
        sca_ty = val.type.scalar
        # direct call to atomic_min for integers
        if sca_ty.is_int():
            if sca_ty.is_int_signed():
                return self.tensor(
                    self.builder.create_atomic_rmw(ir.ATOMIC_OP.MIN, ptr.handle, val.handle, mask.handle, sem, scope),
                    val.type)
            else:
                return self.tensor(
                    self.builder.create_atomic_rmw(ir.ATOMIC_OP.UMIN, ptr.handle, val.handle, mask.handle, sem, scope),
                    val.type)
        # Design for NPU
        return self.tensor(
            self.builder.create_atomic_rmw(ir.ATOMIC_OP.MIN, ptr.handle, val.handle, mask.handle, sem, scope), val.type)

    def atomic_add(self, ptr: TensorTy, val: TensorTy, mask: TensorTy, sem: str, scope: str) -> TensorTy:
        ptr, val, mask = self.atom_red_typechecking_impl(ptr, val, mask, 'add')
        sem = self._str_to_sem(sem)
        scope = self._str_to_scope(scope)
        sca_ty = val.type.scalar
        op = ir.ATOMIC_OP.FADD if sca_ty.is_floating() else ir.ATOMIC_OP.ADD
        return self.tensor(self.builder.create_atomic_rmw(op, ptr.handle, val.handle, mask.handle, sem, scope),
                           val.type)

    def atomic_and(self, ptr: TensorTy, val: TensorTy, mask: TensorTy, sem: str, scope: str) -> TensorTy:
        ptr, val, mask = self.atom_red_typechecking_impl(ptr, val, mask, 'and')
        sem = self._str_to_sem(sem)
        scope = self._str_to_scope(scope)
        return self.tensor(
            self.builder.create_atomic_rmw(ir.ATOMIC_OP.AND, ptr.handle, val.handle, mask.handle, sem, scope), val.type)

    def atomic_or(self, ptr: TensorTy, val: TensorTy, mask: TensorTy, sem: str, scope: str) -> TensorTy:
        ptr, val, mask = self.atom_red_typechecking_impl(ptr, val, mask, 'or')
        sem = self._str_to_sem(sem)
        scope = self._str_to_scope(scope)
        return self.tensor(
            self.builder.create_atomic_rmw(ir.ATOMIC_OP.OR, ptr.handle, val.handle, mask.handle, sem, scope), val.type)

    def atomic_xor(self, ptr: TensorTy, val: TensorTy, mask: TensorTy, sem: str, scope: str) -> TensorTy:
        ptr, val, mask = self.atom_red_typechecking_impl(ptr, val, mask, 'xor')
        sem = self._str_to_sem(sem)
        scope = self._str_to_scope(scope)
        return self.tensor(
            self.builder.create_atomic_rmw(ir.ATOMIC_OP.XOR, ptr.handle, val.handle, mask.handle, sem, scope), val.type)

    def atomic_xchg(self, ptr: TensorTy, val: TensorTy, mask: TensorTy, sem: str, scope: str) -> TensorTy:
        ptr, val, mask = self.atom_red_typechecking_impl(ptr, val, mask, 'xchg')
        sem = self._str_to_sem(sem)
        scope = self._str_to_scope(scope)
        return self.tensor(
            self.builder.create_atomic_rmw(ir.ATOMIC_OP.XCHG, ptr.handle, val.handle, mask.handle, sem, scope),
            val.type)

# ===----------------------------------------------------------------------===//
#                               Linear Algebra
# ===----------------------------------------------------------------------===//

    def _str_to_dot_input_precision(self, input_precision):
        assert input_precision.lower() in self.builder.options.allowed_dot_input_precisions, \
            f"input_precision must be one of {self.builder.options.allowed_dot_input_precisions}. Got {input_precision}"
        input_precision = input_precision.upper()
        if input_precision == "TF32X3":
            input_precision = "TF32x3"
        return getattr(ir.INPUT_PRECISION, input_precision)

    def dot(self, lhs: TensorTy, rhs: TensorTy, acc: TensorTy, input_precision: Optional[str],
            max_num_imprecise_acc: int, out_dtype: tl.dtype) -> TensorTy:
        assert lhs.type.is_block() and rhs.type.is_block()
        on_910b = is_ascend_910b_arch(self.builder.options.arch)
        arch = self.builder.options.arch or "Ascend"

        if lhs.dtype.is_fp8() and rhs.dtype.is_fp8():
            # All combinations of supported fp8 x fp8 are permitted
            pass
        elif lhs.dtype.is_int() or rhs.dtype.is_int():
            if lhs.dtype != tl.int8 or rhs.dtype != tl.int8:
                raise ValueError(f"tl.dot: {lhs.dtype} x {rhs.dtype} is not supported on {arch}; "
                                 "integer dot requires signed int8 x int8 -> int32")
        else:
            assert lhs.dtype in (tl.float16, tl.bfloat16, tl.float32, tl.float64), f"Unsupported lhs dtype {lhs.dtype}"
            assert rhs.dtype in (tl.float16, tl.bfloat16, tl.float32, tl.float64), f"Unsupported rhs dtype {rhs.dtype}"
            assert lhs.dtype == rhs.dtype, f"Both operands must be same dtype. Got {lhs.dtype} and {rhs.dtype}"
            if lhs.dtype.is_fp64() and is_ascend_910b_arch(self.builder.options.arch):
                arch = self.builder.options.arch or "Ascend"
                raise ValueError(f"tl.dot: {lhs.dtype} x {rhs.dtype} is not supported on {arch}; "
                                 "floating-point dot supports fp16, bf16, and fp32")

        lhs_rank = len(lhs.shape)
        rhs_rank = len(rhs.shape)
        assert lhs_rank == rhs_rank == 2 or lhs_rank == rhs_rank == 3, f"Both inputs must be either 2D or 3D; (lhs: {lhs.shape} vs rhs: {rhs.shape})"
        assert lhs.shape[-1].value == rhs.shape[
            -2].value, f"First input shape ({lhs.shape}) and second input shape {rhs.shape} are not compatible for matmul (second index of first shape ({lhs.shape[-1].value}) must be equal to first index of second shape ({rhs.shape[-2].value})"
        assert self.builder.codegen_fns.get(
            "min_dot_size") is not None, "target doesn't provide lower shape bounds for dot."
        min_dot_size = self.builder.codegen_fns["min_dot_size"](lhs.type, rhs.type)
        assert lhs.shape[-2].value >= min_dot_size[0] and lhs.shape[-1].value >= min_dot_size[2] \
            and rhs.shape[-1].value >= min_dot_size[1], \
                f"Input shapes should have M >= {min_dot_size[0]}, N >= {min_dot_size[1]} and K >= {min_dot_size[2]}"

        M = lhs.type.shape[-2]
        N = rhs.type.shape[-1]
        K = lhs.type.shape[-1]  # noqa: F841

        # Query backend capability contract before any FP8 -> FP16 upcast so
        # non-native FP8 lowering emits a single accurate diagnostic/warning.
        resolve_dot = self.builder.codegen_fns.get("resolve_dot")
        if resolve_dot is not None:
            acc_dtype_name = "int32" if lhs.dtype.is_int() else out_dtype.name
            dot_cap = resolve_dot(lhs.dtype.name, rhs.dtype.name, acc_dtype_name, M, N, K)
            if not dot_cap.supported:
                raise ValueError(dot_cap.diag or f"tl.dot: {lhs.dtype} x {rhs.dtype} is not supported on {arch}")
            if not dot_cap.native:
                warnings.warn(
                    dot_cap.diag
                    or f"tl.dot: {lhs.dtype} x {rhs.dtype} on {arch} uses non-native lowering (native=false)",
                    UserWarning,
                )
        elif on_910b and lhs.dtype.is_fp8() and rhs.dtype.is_fp8():
            if out_dtype not in (tl.float32, tl.float16):
                raise ValueError(f"tl.dot: FP8 out_dtype={out_dtype} is unsupported on {arch}; "
                                 "use out_dtype=float32 or float16")
            warnings.warn(
                f"tl.dot: {lhs.dtype} x {rhs.dtype} on {arch} uses software decode to float16 (native=false)",
                UserWarning,
            )

        if lhs.dtype.is_fp8e4b15() or rhs.dtype.is_fp8e4b15():
            if "fp8e4b15" in self.builder.options.deprecated_fp8_dot_operand_dtypes:
                warnings.warn(
                    "the use of fp8e4b15 is deprecated on Hopper and later architectures and can cause significant slow down. It will be removed in a future triton release"
                )
            # We upcast because there's no fp8e4b15 type in MLIR
            lhs = self.cast(lhs, tl.float16)
            rhs = self.cast(rhs, tl.float16)

        uses_fp8e4b8 = lhs.dtype.is_fp8e4b8() or rhs.dtype.is_fp8e4b8()
        uses_fp8e5b16 = lhs.dtype.is_fp8e5b16() or rhs.dtype.is_fp8e5b16()
        if uses_fp8e4b8 or uses_fp8e5b16:
            type_name = "fp8e4b8" if uses_fp8e4b8 else "fp8e5b16"
            if type_name in self.builder.options.deprecated_fp8_dot_operand_dtypes:
                warnings.warn(
                    f"{type_name} is AMD gfx942 specific and not supported on {arch} so it's upcasted to fp16 and can cause significant slow down. "
                    f"Please use OCP fp8 variants on {arch} for performance")
                lhs = self.cast(lhs, tl.float16)
                rhs = self.cast(rhs, tl.float16)

        if on_910b and lhs.dtype.is_fp8() and rhs.dtype.is_fp8():
            if out_dtype not in (tl.float32, tl.float16):
                raise ValueError(f"tl.dot: FP8 out_dtype={out_dtype} is unsupported on {arch}; "
                                 "use out_dtype=float32 or float16")
            lhs = self.cast(lhs, tl.float16)
            rhs = self.cast(rhs, tl.float16)

        if input_precision is None:
            input_precision = self.builder.options.default_dot_input_precision

        input_precision = self._str_to_dot_input_precision(input_precision)

        if lhs.type.scalar.is_int():
            assert lhs.type.scalar == tl.int8, "only int8 supported!"
            _0 = self.builder.get_int32(0)
            ret_scalar_ty = tl.int32
        elif out_dtype.is_bf16():
            raise ValueError(
                "out_dtype=bfloat16 is unsupported. Please use out_dtype=float32/float16 and cast with `.to(tl.bfloat16)`"
            )
        elif out_dtype not in (tl.float16, tl.float32) and not (lhs.type.scalar.is_fp64() and out_dtype.is_fp64()):
            raise ValueError(f"tl.dot: out_dtype={out_dtype} is unsupported for {lhs.type.scalar} inputs; "
                             "supported out_dtype values are float32 and float16")
        elif lhs.type.scalar.is_fp32() or lhs.type.scalar.is_bf16():
            _0 = self.builder.get_fp32(0)
            ret_scalar_ty = tl.float32
        elif lhs.type.scalar.is_fp64():
            _0 = self.builder.get_fp64(0)
            ret_scalar_ty = tl.float64
        else:
            _0 = self.builder.get_fp16(0) if out_dtype.is_fp16() else self.builder.get_fp32(0)
            ret_scalar_ty = out_dtype

        B = lhs.type.shape[0] if lhs_rank == 3 else None
        ret_ty = tl.block_type(ret_scalar_ty, [B, M, N] if B else [M, N])
        if acc is None:
            acc_handle = self.builder.create_splat(ret_ty.to_ir(self.builder), _0)
        else:
            acc = self.to_tensor(acc)
            if not acc.type.is_block() or acc.type.shape != ret_ty.shape:
                raise ValueError(f"expected accumulator shape {ret_ty.shape}, got {acc.shape}")
            if acc.type.element_ty != ret_scalar_ty:
                raise ValueError(f"expected accumulator dtype {ret_scalar_ty}, got {acc.type.element_ty}")
            acc_handle = acc.handle

        if (input_precision == getattr(ir.INPUT_PRECISION, "HF32")):
            if (not lhs.dtype.is_fp32() or not rhs.dtype.is_fp32() or not ret_scalar_ty.is_fp32()):
                # when input and result is not fp32, ignore input_precision (default is ieee)
                input_precision = self._str_to_dot_input_precision(self.builder.options.default_dot_input_precision)

        if max_num_imprecise_acc is not None:
            print("max_num_imprecise_acc in tl.dot is not supported on Ascend yet. Thus it is ignored.")
        max_num_imprecise_acc = 0
        return self.tensor(
            self.builder.create_dot(lhs.handle, rhs.handle, acc_handle, input_precision, max_num_imprecise_acc), ret_ty)

    def _str_to_fp_type(self, float_format: str):
        ty_enum = getattr(ir.ScaleDotElemTypeTY, float_format.upper(), None)
        if ty_enum is None:
            raise ValueError(f"Invalid float format: {float_format}.")
        return ty_enum

    def _decode_e2m1_nibbles(self, nib: TensorTy, dst_dtype: tl.dtype) -> TensorTy:
        # Branchless, zero-mul, zero-cmpi bit synthesis in signed int16 (avoids
        # BiShengIR i16 cmpi scalarization; exact for all 16 codes incl. -0.0).
        # FP32 decodes via FP16 -> FP32 to halve intermediate UB.
        target_16 = tl.bfloat16 if dst_dtype == tl.bfloat16 else tl.float16
        half_bits = 0x3F00 if target_16 == tl.bfloat16 else 0x3800
        mag_shift = 6 if target_16 == tl.bfloat16 else 9

        mag = self.and_(nib, 7)
        sign = self.shl(self.and_(nib, 8), 12)
        sub_or_zero = self.and_(self.sub(0, mag, False), half_bits)
        normal = self.add(self.shl(mag, mag_shift), half_bits, False)
        is_small = self.ashr(self.sub(mag, 2, False), 15)
        is_norm = self.ashr(self.sub(1, mag, False), 15)
        val_bits = self.or_(self.and_(sub_or_zero, is_small), self.and_(normal, is_norm))
        bits = self.or_(sign, val_bits)
        val16 = self.bitcast(bits, target_16)
        return self.cast(val16, tl.float32) if dst_dtype == tl.float32 else val16

    def _decode_e2m1(self, packed: TensorTy, dst_dtype: tl.dtype, axis: int) -> TensorTy:
        # Widen uint8 -> int16 first: zero-extends into [0, 255], avoids uint8
        # non-last-axis transpose UB overflow, and is +7.5% faster on 910B/910C.
        wide = self.cast(packed, tl.int16)
        lo = self.and_(wide, 15)
        hi = self.lshr(wide, 4)

        shape = list(packed.type.shape)
        rank = len(shape)
        axis = axis % rank
        if axis == rank - 1:
            out_shape = list(shape)
            out_shape[-1] *= 2
            nib = self.reshape(self.join(lo, hi), out_shape, False)
        else:
            perm = list(range(rank))
            perm[axis], perm[rank - 1] = perm[rank - 1], perm[axis]
            perm = tuple(perm)
            lo_t = self.permute(lo, perm)
            hi_t = self.permute(hi, perm)
            inter_shape = list(lo_t.type.shape)
            inter_shape[-1] *= 2
            inter = self.reshape(self.join(lo_t, hi_t), inter_shape, False)
            nib = self.permute(inter, perm)

        return self._decode_e2m1_nibbles(nib, dst_dtype)

    def _encode_e2m1(self, src: TensorTy, axis: int, rounding: str) -> TensorTy:
        if src.dtype == tl.float16:
            int_ty, sign_shift = tl.int16, 15
            abs_mask, qtr, half, three_qtr, one, six, step_shift, half_step_m1 = (0x7FFF, 0x3400, 0x3800, 0x3A00,
                                                                                  0x3C00, 0x4600, 9, 0x00FF)
        elif src.dtype == tl.bfloat16:
            int_ty, sign_shift = tl.int16, 15
            abs_mask, qtr, half, three_qtr, one, six, step_shift, half_step_m1 = (0x7FFF, 0x3E80, 0x3F00, 0x3F40,
                                                                                  0x3F80, 0x40C0, 6, 0x001F)
        else:
            int_ty, sign_shift = tl.int32, 31
            abs_mask, qtr, half, three_qtr, one, six, step_shift, half_step_m1 = (0x7FFFFFFF, 0x3E800000, 0x3F000000,
                                                                                  0x3F400000, 0x3F800000, 0x40C00000,
                                                                                  22, 0x001FFFFF)

        def const(val):
            return self.scalar_constant(val, int_ty)

        bits = self.bitcast(src, int_ty)
        abs_bits = self.and_(bits, const(abs_mask))
        # Clamping >= six maps >6.0, +-Inf, and all NaN bit patterns to code 7 (6.0).
        # Because 0 <= clamped, thresholds <= six < 2^(W-2), signed differences
        # never overflow and shift sign masks replace all i16 cmpi ops cleanly.
        # Use (ashr(diff, sign_shift) & 1) rather than lshr on negative signless
        # integers, which BiShengIR lowers as a signed arithmetic shift (-1).
        clamped = self.minimum(abs_bits, const(six), tl.PropagateNan.NONE)
        u = self.maximum(self.sub(clamped, const(one), False), const(0), tl.PropagateNan.NONE)
        if rounding == "rtne":
            retained = self.ashr(u, const(step_shift))
            rbias = self.add(const(half_step_m1), self.and_(retained, const(1)), False)
            norm_code = self.add(self.ashr(self.add(u, rbias, False), const(step_shift)), const(2), False)
            gt_qtr = self.and_(self.ashr(self.sub(const(qtr), clamped, False), const(sign_shift)), const(1))
            ge_three_qtr = self.and_(self.ashr(self.sub(const(three_qtr - 1), clamped, False), const(sign_shift)),
                                     const(1))
            small_code = self.add(gt_qtr, ge_three_qtr, False)
        else:
            norm_code = self.add(self.ashr(u, const(step_shift)), const(2), False)
            small_code = self.and_(self.ashr(self.sub(const(half - 1), clamped, False), const(sign_shift)), const(1))
        is_small = self.ashr(self.sub(clamped, const(one), False), const(sign_shift))
        is_norm = self.ashr(self.sub(const(one - 1), clamped, False), const(sign_shift))
        mag_code = self.or_(self.and_(small_code, is_small), self.and_(norm_code, is_norm))
        sign_bit = self.and_(self.ashr(bits, const(sign_shift)), const(8))
        codes = self.cast(self.or_(mag_code, sign_bit), tl.uint8)

        shape = list(src.type.shape)
        rank = len(shape)
        axis = axis % rank
        paired_shape = shape[:axis] + [shape[axis] // 2, 2] + shape[axis + 1:]
        paired = self.reshape(codes, paired_shape, False)
        if axis != rank - 1:
            order = tuple(d for d in range(rank + 1) if d != axis + 1) + (axis + 1, )
            paired = self.permute(paired, order)
        low, high = self.split(paired)
        return self.or_(low, self.shl(high, self.scalar_constant(4, tl.uint8)))

    def fp_to_fp4(self, src: TensorTy, axis: int, rounding: Optional[str]) -> TensorTy:
        if not isinstance(src, tl.tensor) or not src.type.is_block():
            raise ValueError("fp_to_fp4 requires a block tensor")
        if src.dtype not in (tl.float16, tl.bfloat16, tl.float32):
            raise ValueError(f"fp_to_fp4 requires float16, bfloat16, or float32 input, got {src.dtype}")
        shape = list(src.type.shape)
        rank = len(shape)
        if isinstance(axis, bool) or not isinstance(axis, int) or not (-rank <= axis < rank):
            raise ValueError(f"fp_to_fp4 axis {axis} must be in [-{rank}, {rank})")
        axis %= rank
        if shape[axis] % 2 != 0:
            raise ValueError(f"fp_to_fp4 packing dimension must be even, got {shape[axis]}")
        rounding = "rtne" if rounding is None else rounding
        if rounding not in ("rtne", "rtz"):
            raise ValueError(f"fp_to_fp4 rounding must be 'rtne' or 'rtz', got {rounding!r}")
        arch = self.builder.options.arch or "Ascend"
        warnings.warn(f"tl.fp_to_fp4 on {arch} uses software E2M1 encoding (native=false)", UserWarning)
        return self._encode_e2m1(src, axis, rounding)

    def fp4_to_fp_scaled(self, src: TensorTy, scale: Optional[TensorTy], elem_type: tl.dtype, axis: int) -> TensorTy:
        if not isinstance(src, tl.tensor) or not src.type.is_block():
            raise ValueError("fp4_to_fp_scaled requires a block tensor")
        if src.dtype != tl.uint8:
            raise ValueError(f"fp4_to_fp_scaled requires uint8 packed input, got {src.dtype}")
        if elem_type not in (tl.float16, tl.bfloat16, tl.float32):
            raise ValueError(f"fp4_to_fp_scaled elem_type must be float16, bfloat16, or float32, got {elem_type}")
        shape = list(src.type.shape)
        rank = len(shape)
        if isinstance(axis, bool) or not isinstance(axis, int) or not (-rank <= axis < rank):
            raise ValueError(f"fp4_to_fp_scaled axis {axis} must be in [-{rank}, {rank})")
        axis %= rank
        if scale is None:
            arch = self.builder.options.arch or "Ascend"
            warnings.warn(f"tl.fp4_to_fp_scaled on {arch} uses software E2M1 decoding (native=false)", UserWarning)
            return self._decode_e2m1(src, elem_type, axis)
        if not isinstance(scale, tl.tensor) or not scale.type.is_block():
            raise ValueError("fp4_to_fp_scaled scale must be a block tensor or None")
        if scale.dtype != tl.uint8:
            raise ValueError(f"fp4_to_fp_scaled scale must be uint8 (E8M0), got {scale.dtype}")
        scale_shape = list(scale.type.shape)
        if len(scale_shape) != rank:
            raise ValueError(f"fp4_to_fp_scaled scale rank {len(scale_shape)} must match src rank {rank}")
        for dim in range(rank):
            if dim != axis and scale_shape[dim] != shape[dim]:
                raise ValueError(f"fp4_to_fp_scaled scale.shape[{dim}] must match src.shape[{dim}] ({shape[dim]}), "
                                 f"got {scale_shape[dim]}")
        if scale_shape[axis] == shape[axis]:
            repeat = 2
        elif scale_shape[axis] * 16 == shape[axis]:
            repeat = 32
        else:
            raise ValueError(f"fp4_to_fp_scaled scale.shape[{axis}] must be {shape[axis]} (per pair) or "
                             f"{shape[axis] // 16} (per 32 values), got {scale_shape[axis]}")
        arch = self.builder.options.arch or "Ascend"
        warnings.warn(f"tl.fp4_to_fp_scaled on {arch} uses software E2M1 decoding (native=false)", UserWarning)

        val_f32 = self._decode_e2m1(src, tl.float32, axis)
        out_shape = list(val_f32.type.shape)
        group_shape = scale_shape[:axis] + [scale_shape[axis], 1] + scale_shape[axis + 1:]
        expanded_shape = scale_shape[:axis] + [scale_shape[axis], repeat] + scale_shape[axis + 1:]
        scale_16 = self.cast(scale, tl.int16)
        scale_16 = self.reshape(scale_16, group_shape, False)
        scale_16 = self.broadcast_impl_shape(scale_16, expanded_shape)
        scale_16 = self.reshape(scale_16, out_shape, False)
        codes = self.cast(scale_16, tl.int32)

        def c32(val):
            return self.scalar_constant(val, tl.int32)

        is_zero = self.equal(codes, c32(0))
        is_nan = self.equal(codes, c32(255))
        # Factor code 0 (2^-127) into two normal FP32 powers (0.5 * 2^-126) so
        # no subnormal multiplier input can be flushed to zero on AIV.
        scale_hi = self.bitcast(self.shl(self.maximum(codes, c32(1), tl.PropagateNan.NONE), c32(23)), tl.float32)
        scale_lo = self.where(is_zero, self.scalar_constant(0.5, tl.float32), self.scalar_constant(1.0, tl.float32))
        scaled = self.mul(self.mul(val_f32, scale_lo, False), scale_hi, False)
        scaled = self.where(is_nan, self.scalar_constant(float("nan"), tl.float32), scaled)
        return scaled if elem_type == tl.float32 else self.cast(scaled, elem_type)

    def _bitcast_to_fp_type(self, val: TensorTy, float_format: str):
        """
        If float_format is subbyte, make sure it's packed as uint8 and return it.
        Otherwise, return a tensor (perhaps bitcasting) of the specified float format.
        """
        triton_ty = {"e5m2": tl.float8e5, "e4m3": tl.float8e4nv, "bf16": tl.bfloat16, "fp16":
                     tl.float16}.get(float_format)
        if triton_ty is None:
            if float_format != "e2m1":
                raise ValueError(f"Internal Error: Unexpected float format: {float_format}")
            if val.dtype != tl.uint8:
                raise ValueError(f"e2m1 format must be packed as uint8 dtype. Got {val.dtype}")
            return val
        if val.dtype == triton_ty:
            return val
        unsigned_ty = {"e5m2": tl.uint8, "e4m3": tl.uint8, "bf16": tl.uint16, "fp16": tl.uint16}[float_format]
        if val.dtype != unsigned_ty:
            raise ValueError(f"Unexpected dtype for {float_format}. Got {val.dtype}")
        return self.bitcast(val, triton_ty)

    def _scaled_dot_910b(self, lhs: TensorTy, lhs_scale: Optional[TensorTy], rhs: TensorTy,
                         rhs_scale: Optional[TensorTy], acc: Optional[TensorTy], fast_math: bool, out_dtype: tl.dtype,
                         group_size: Optional[int], lhs_format: Optional[str] = None, rhs_format: Optional[str] = None,
                         lhs_k_pack: bool = True, rhs_k_pack: bool = True) -> TensorTy:
        from triton.runtime.interpreter import InterpreterBuilder

        interpreter = isinstance(self.builder, InterpreterBuilder)
        lhs_is_fp4 = lhs_format == "e2m1"
        rhs_is_fp4 = rhs_format == "e2m1"
        has_fp4 = lhs_is_fp4 or rhs_is_fp4
        m = lhs.type.shape[-2] * (2 if lhs_is_fp4 and not lhs_k_pack else 1)
        k = lhs.type.shape[-1] * (2 if lhs_is_fp4 and lhs_k_pack else 1)
        n = rhs.type.shape[-1] * (2 if rhs_is_fp4 and not rhs_k_pack else 1)

        def group_width(value, scale, rows):
            if scale is None:
                return group_size or k
            shape = scale.type.shape if scale.type.is_block() else []
            allow_broadcast = value.dtype.is_int8() or has_fp4
            if (len(shape) != len(value.type.shape) or shape[:-2] != value.type.shape[:-2]
                    or not (shape[-2] == rows or (allow_broadcast and shape[-2] == 1)) or k % shape[-1]):
                raise ValueError(f"Invalid dot_scaled scale shape {shape} for operand {value.type.shape}")
            width = k // shape[-1]
            if group_size is not None and width != group_size:
                raise ValueError(
                    f"dot_scaled group_size={group_size} requires {k // group_size} scales along K, got {shape[-1]}")
            if group_size is None and scale.dtype == tl.uint8 and width != 32:
                raise ValueError("E8M0 dot_scaled requires one scale per 32 K elements")
            return width

        left_width = group_width(lhs, lhs_scale, m)
        right_width = group_width(rhs, rhs_scale, n)
        width = min(left_width, right_width)
        if max(left_width, right_width) % width:
            raise ValueError("dot_scaled scale group widths must divide one another")
        if ((lhs_is_fp4 and lhs_k_pack) or (rhs_is_fp4 and rhs_k_pack)) and width % 2 != 0:
            raise ValueError(f"K-packed e2m1 dot_scaled requires even scale group width, got {width}")

        def section(x, axis, start, size):
            shape = list(x.type.shape)
            if shape[axis] == size:
                return x
            offsets = [0] * len(shape)
            offsets[axis], shape[axis] = start, size
            offsets = [self.builder.get_int32(i) if isinstance(i, int) else i for i in offsets]
            handle = self.builder.create_extract_slice(x.handle, offsets, shape, [1] * len(shape))
            return self.tensor(handle, tl.block_type(x.dtype, shape))

        def scale_exponent(code, is_rhs, batched, unsigned=None, pre_transposed=False):
            if code is None:
                return self.to_tensor(0), self.to_tensor(False)
            if unsigned is None:
                unsigned = code.dtype == tl.uint8
            code = self.cast(code, tl.int32)
            rank = len(code.type.shape)
            if (batched or is_rhs) and not pre_transposed:
                code = self.permute(code, (*range(rank - 2), rank - 1, rank - 2))
            if batched:
                code = self.expand_dims(code, 1 if is_rhs else 2)
            if unsigned:
                return self.sub(code, 127, False), self.equal(code, 255)
            return code, self.to_tensor(False) if fast_math else self.equal(code, -1)

        def clamp_exp(x, low, high):
            return self.minimum(self.maximum(x, low, tl.PropagateNan.NONE), high, tl.PropagateNan.NONE)

        def power_of_two(exponent):
            return self.bitcast(self.shl(self.add(exponent, 127, False), 23), tl.float32)

        def scale_result(value, exponent):
            # Apply the residual first and the largest allowed factor last.
            # All factors are normal; a subnormal output is rounded only once.
            last = clamp_exp(exponent, -126, 127)
            rest = self.sub(exponent, last, False)
            middle = clamp_exp(rest, -126, 127)
            first = self.sub(rest, middle, False)
            value = self.mul(value, power_of_two(first), False)
            value = self.mul(value, power_of_two(middle), False)
            return self.mul(value, power_of_two(last), False)

        def scale_multiplier(column, is_rhs, batched, unsigned=None, pre_transposed=False):
            if column is None:
                return self.to_tensor(1.)
            if column.dtype.is_floating():
                value = self.cast(column, tl.float32)
                rank = len(value.type.shape)
                if (batched or is_rhs) and not pre_transposed:
                    value = self.permute(value, (*range(rank - 2), rank - 1, rank - 2))
                if batched:
                    value = self.expand_dims(value, 1 if is_rhs else 2)
                return value
            exponent, nan = scale_exponent(column, is_rhs, batched, unsigned=unsigned, pre_transposed=pre_transposed)
            return self.where(nan, self.to_tensor(float("nan")), scale_result(self.to_tensor(1.), exponent))

        def apply_scales(partial, s, t, batched, s_unsigned=None, t_unsigned=None, t_pre_transposed=False):
            if s is None and t is None:
                return partial
            if (s is None or s.dtype.is_int()) and (t is None or t.dtype.is_int()):
                left, nan_l = scale_exponent(s, False, batched, unsigned=s_unsigned)
                right, nan_r = scale_exponent(t, True, batched, unsigned=t_unsigned, pre_transposed=t_pre_transposed)
                scaled = scale_result(partial, clamp_exp(self.add(left, right, False), -278, 278))
                return self.where(self.or_(nan_l, nan_r), self.to_tensor(float("nan")), scaled)
            if s is not None and s.dtype.is_int():
                exp, nan = scale_exponent(s, False, batched, unsigned=s_unsigned)
                flt = scale_multiplier(t, True, batched, pre_transposed=t_pre_transposed)
                scaled = scale_result(self.mul(partial, flt, False), clamp_exp(exp, -278, 278))
                return self.where(nan, self.to_tensor(float("nan")), scaled)
            if t is not None and t.dtype.is_int():
                exp, nan = scale_exponent(t, True, batched, unsigned=t_unsigned, pre_transposed=t_pre_transposed)
                flt = scale_multiplier(s, False, batched)
                scaled = scale_result(self.mul(partial, flt, False), clamp_exp(exp, -278, 278))
                return self.where(nan, self.to_tensor(float("nan")), scaled)
            factor = self.mul(scale_multiplier(s, False, batched),
                              scale_multiplier(t, True, batched, pre_transposed=t_pre_transposed), False)
            return self.mul(partial, factor, False)

        def warn_scaled(fallback_msg):
            resolve_dot_scaled = self.builder.codegen_fns.get("resolve_dot_scaled")
            if resolve_dot_scaled is not None and lhs_format is not None and rhs_format is not None:
                cap = resolve_dot_scaled(lhs_format, rhs_format)
                if not cap.supported:
                    raise ValueError(cap.diag or f"tl.dot_scaled: {lhs_format} x {rhs_format} is not supported")
                if not cap.native:
                    warnings.warn(cap.diag or fallback_msg, UserWarning)
            else:
                warnings.warn(fallback_msg, UserWarning)

        def reduce_fp32(lanes, axis, op):

            def combine(reduction):
                with tl._insertion_guard(self.builder):
                    ty = tl.float32.to_ir(self.builder)
                    block = self.builder.create_block_with_parent(reduction.get_region(0), [ty, ty])
                    self.builder.create_reduce_ret(op(block.arg(0), block.arg(1)))

            bound, = self.reduction([lanes], axis, combine)
            return bound

        def extreme(lanes, axis, op):
            bound = reduce_fp32(lanes, axis, op)
            return self.expand_dims(self.sub(self.cast(bound, tl.int32), 127, False), axis)

        def prepare_operand(value, axis, batched):
            if interpreter:
                return (self.cast(value, tl.float32) if value.dtype.is_bf16() else value), self.to_tensor(0), None
            if value.dtype.is_fp16():
                # The 910B FP16 dot can misread a K slice in a multi-group tile.
                return self.cast(value, tl.float32) if width < k and not batched else value, self.to_tensor(0), None
            dtype = value.dtype
            value = self.cast(value, tl.float32)
            # Rebalance each group before the Cube dot. A group too wide to keep
            # its smallest products normal uses the extended-exponent reduction.
            bits = self.and_(self.bitcast(value, tl.int32), 0x7fffffff)
            # The Vector core can reduce FP32 bounds directly. All 256
            # exponent codes are exact in FP32, including subnormal/NaN codes.
            fields = self.cast(self.lshr(bits, 23), tl.float32)
            axis %= len(value.type.shape)

            peak = extreme(fields, axis, self.builder.create_maxnumf)
            floor = extreme(self.where(self.equal(bits, 0), 255., fields), axis, self.builder.create_minnumf)
            shift = self.sub(peak, clamp_exp(peak, -48, 48), False)
            # Biased exponent zero includes BF16 subnormals down to 2**-133.
            floor = self.where(self.equal(floor, -127), -133, floor)
            # With 7 fraction bits per operand, two exponents >= -54
            # keep even the least product bit (2**-122) normal in FP32.
            unsafe = self.less_than(self.sub(floor, shift, False), -54)
            normalized = self.mul(value, power_of_two(self.sub(0, shift, False)), False)
            return self.cast(normalized, dtype), shift, unsafe

        arch = self.builder.options.arch or "Ascend"
        if lhs.dtype.is_int8():
            warn_scaled(
                f"tl.dot_scaled: int8 x int8 on {arch} uses grouped integer dot with FP32 scaling (native=false)")

            shape = lhs.type.shape[:-1] + [rhs.type.shape[-1]]
            result_ty = tl.block_type(tl.float32, shape)
            if acc is not None and getattr(acc, "type", None) != result_ty:
                raise ValueError(f"expected accumulator type {result_ty}, got {getattr(acc, 'type', type(acc))}")
            result = acc if acc is not None else self.full(shape, 0., tl.float32)
            groups, m, n = k // width, lhs.type.shape[-2], rhs.type.shape[-1]
            if groups > 1:
                # A column slice of row-major LHS is strided. Materialize
                # group-major planes so each Cube dot reads the intended group.
                lhs = self.permute(self.reshape(lhs, [m, groups, width], False), (1, 0, 2))
                rhs = self.reshape(rhs, [groups, width, n], False)
            for start in range(0, k, width):
                a, b = lhs, rhs
                if groups > 1:
                    a = self.reshape(section(lhs, 0, start // width, 1), [m, width], False)
                    b = self.reshape(section(rhs, 0, start // width, 1), [width, n], False)
                partial = self.cast(self.dot(a, b, None, None, None, tl.int32), tl.float32)
                s = None if lhs_scale is None else section(lhs_scale, -1, start // left_width, 1)
                t = None if rhs_scale is None else section(rhs_scale, -1, start // right_width, 1)
                scaled = apply_scales(partial, s, t, False)
                result = self.add(result, scaled, False)
            return result

        has_fp8 = (not has_fp4) and (lhs.dtype.is_fp8() or rhs.dtype.is_fp8())
        if has_fp4:
            if out_dtype != tl.float32:
                raise ValueError(f"dot_scaled: e2m1 out_dtype={out_dtype} is unsupported on {arch}; "
                                 "use out_dtype=float32")
            fp4_out_shape = lhs.type.shape[:-2] + [m, n]
            if acc is not None:
                if not isinstance(acc, tl.tensor) or not acc.type.is_block() or acc.type.shape != fp4_out_shape:
                    raise ValueError(
                        f"expected accumulator shape {fp4_out_shape}, got {getattr(acc, 'shape', type(acc))}")
                if acc.type.element_ty != tl.float32:
                    raise ValueError(f"expected accumulator dtype {tl.float32}, got {acc.type.element_ty}")
            warn_scaled(f"tl.dot_scaled: {lhs_format} x {rhs_format} on {arch} uses "
                        "software E2M1 decode + grouped Cube dot (native=false)")
        elif has_fp8:
            if out_dtype not in (tl.float32, tl.float16):
                raise ValueError(f"dot_scaled: FP8 out_dtype={out_dtype} is unsupported on {arch}; "
                                 "use out_dtype=float32 or float16")
            warn_scaled(f"tl.dot_scaled: {lhs_format or lhs.dtype} x {rhs_format or rhs.dtype} on {arch} uses "
                        "software FP8 decode + grouped Cube dot (native=false)")
        else:
            warn_scaled(
                f"tl.dot_scaled: {lhs.dtype} x {rhs.dtype} on {arch} uses software-decomposed scaling (native=false)")

        def finalize_scaled_output(result):
            if out_dtype == tl.float16:
                if acc is not None:
                    expected_ty = result.type.with_element_ty(tl.float16)
                    if acc.type != expected_ty:
                        raise ValueError(f"expected accumulator type {expected_ty}, got {acc.type}")
                    result = self.add(self.cast(acc, tl.float32), result, False)
                return self.cast(result, tl.float16)
            if acc is None:
                return result
            if acc.type != result.type:
                raise ValueError(f"expected accumulator type {result.type}, got {acc.type}")
            return self.add(acc, result, False)

        # FP8-fast path: when neither operand is bf16, all FP8 x FP8 and FP8 x FP16
        # products stay well within FP32 normal range and 910B/910C FP16 Cube has
        # zero DAZ, so we skip BF16 exponent rebalancing and wide_dot completely.
        if has_fp8 and not (lhs.dtype.is_bf16() or rhs.dtype.is_bf16()):
            m, n = lhs.type.shape[-2], rhs.type.shape[-1]
            groups = k // width
            rank = len(lhs.type.shape)
            out_shape = lhs.type.shape[:-1] + [n]
            acc_ty = tl.block_type(tl.float32, out_shape)
            batch_lanes = max(m * k, k * n, groups * m * n)
            batched = (rank == 2 and groups > 1 and batch_lanes <= 8192 and (lhs_scale is None or left_width == width)
                       and (rhs_scale is None or right_width == width))
            if groups == 1:
                a = self.cast(lhs, tl.float16) if lhs.dtype.is_fp8() else lhs
                b = self.cast(rhs, tl.float16) if rhs.dtype.is_fp8() else rhs
                partial = self.dot(a, b, None, "ieee", None, tl.float32)
                result = apply_scales(partial, lhs_scale, rhs_scale, False)
            elif batched:
                a_raw = self.permute(self.reshape(lhs, [m, groups, width], False), (1, 0, 2))
                b_raw = self.reshape(rhs, [groups, width, n], False)
                a = self.cast(a_raw, tl.float16) if a_raw.dtype.is_fp8() else a_raw
                b = self.cast(b_raw, tl.float16) if b_raw.dtype.is_fp8() else b_raw
                partials = self.dot(a, b, None, "ieee", None, tl.float32)
                partials = apply_scales(partials, lhs_scale, rhs_scale, True)
                result = None
                for group in range(groups):
                    part = self.reshape(section(partials, 0, group, 1), [m, n], False)
                    result = part if result is None else self.add(result, part, False)
            else:
                # Slice compact 1-byte uint8 planes before decoding to FP16.
                # Use runtime scf.for on NPU to avoid Python-unroll UB overflow.
                lhs_fp8 = lhs.dtype if lhs.dtype.is_fp8() else None
                rhs_fp8 = rhs.dtype if rhs.dtype.is_fp8() else None
                a_src = self.bitcast(lhs, tl.uint8) if lhs_fp8 is not None else lhs
                b_src = self.bitcast(rhs, tl.uint8) if rhs_fp8 is not None else rhs
                if rank == 2:
                    a_planes = self.permute(self.reshape(a_src, [m, groups, width], False), (1, 0, 2))
                    b_planes = self.reshape(b_src, [groups, width, n], False)
                    a_slice_shape, b_slice_shape = [m, width], [width, n]
                else:
                    bs = lhs.type.shape[0]
                    a_planes = self.permute(self.reshape(a_src, [bs, m, groups, width], False), (2, 0, 1, 3))
                    b_planes = self.permute(self.reshape(b_src, [bs, groups, width, n], False), (1, 0, 2, 3))
                    a_slice_shape, b_slice_shape = [bs, m, width], [bs, width, n]
                left_ratio = left_width // width
                right_ratio = right_width // width

                def fp8_group_step(g_idx):
                    a_g = self.reshape(section(a_planes, 0, g_idx, 1), a_slice_shape, False)
                    b_g = self.reshape(section(b_planes, 0, g_idx, 1), b_slice_shape, False)
                    if lhs_fp8 is not None:
                        a_g = self.cast(self.bitcast(a_g, lhs_fp8), tl.float16)
                    if rhs_fp8 is not None:
                        b_g = self.cast(self.bitcast(b_g, rhs_fp8), tl.float16)
                    partial = self.dot(a_g, b_g, None, "ieee", None, tl.float32)
                    if lhs_scale is None or lhs_scale.type.shape[-1] == 1:
                        s = lhs_scale
                    elif isinstance(g_idx, int):
                        s = section(lhs_scale, -1, g_idx // left_ratio, 1)
                    else:
                        g_s = g_idx if left_ratio == 1 else self.builder.create_sdiv(
                            g_idx, self.builder.get_int32(left_ratio))
                        s = section(lhs_scale, -1, g_s, 1)
                    if rhs_scale is None or rhs_scale.type.shape[-1] == 1:
                        t = rhs_scale
                    elif isinstance(g_idx, int):
                        t = section(rhs_scale, -1, g_idx // right_ratio, 1)
                    else:
                        g_t = g_idx if right_ratio == 1 else self.builder.create_sdiv(
                            g_idx, self.builder.get_int32(right_ratio))
                        t = section(rhs_scale, -1, g_t, 1)
                    return apply_scales(partial, s, t, False)

                if interpreter:
                    result = None
                    for group in range(groups):
                        part = fp8_group_step(group)
                        result = part if result is None else self.add(result, part, False)
                else:
                    builder = self.builder
                    init = self.full(out_shape, 0., tl.float32)
                    loop = builder.create_for_op(builder.get_int32(0), builder.get_int32(groups), builder.get_int32(1),
                                                 [init.handle])
                    body = loop.get_body(0)
                    with tl._insertion_guard(builder):
                        builder.set_insertion_point_to_start(body)
                        part = fp8_group_step(loop.get_induction_var())
                        cur = self.tensor(body.arg(1), acc_ty)
                        builder.create_yield_op([self.add(cur, part, False).handle])
                    result = self.tensor(loop.get_result(0), acc_ty)
            return finalize_scaled_output(result)

        def parts(x):
            # BF16 mantissas and their products are exactly representable in FP32.
            raw = self.and_(self.cast(self.bitcast(x, tl.int16), tl.int32), 0xFFFF)
            field = self.and_(self.lshr(raw, 7), 255)
            fraction = self.cast(self.and_(raw, 127), tl.float32)
            subnormal = self.equal(field, 0)
            significand = self.add(self.mul(fraction, 2.**-7, False), self.where(subnormal, 0., 1.), False)
            significand = self.where(self.greater_equal(raw, 0x8000), self.minus(significand), significand)
            significand = self.where(self.equal(field, 255), self.cast(x, tl.float32), significand)
            exponent = self.sub(self.maximum(field, 1, tl.PropagateNan.NONE), 127, False)
            return significand, exponent

        def wide_rows(a, b, scale, result_ty):
            # A single row/column shift cannot protect both ends of this group.
            # Accumulate BF16 products with a separate binary exponent per
            # output; apply the combined scale before converting back to FP32.
            builder = self.builder
            zero = self.full(result_ty.shape, 0., tl.float32)
            exp0 = self.full(result_ty.shape, 0, tl.int32)
            loop = builder.create_for_op(builder.get_int32(0), builder.get_int32(width), builder.get_int32(1),
                                         [zero.handle, exp0.handle])
            body = loop.get_body(0)
            with tl._insertion_guard(builder):
                builder.set_insertion_point_to_start(body)
                index = loop.get_induction_var()
                lhs_m, lhs_e = parts(section(a, -1, index, 1))
                rhs_m, rhs_e = parts(section(b, -2, index, 1))
                term = self.mul(lhs_m, rhs_m, False)
                term_e = self.add(lhs_e, rhs_e, False)
                total = self.tensor(body.arg(1), result_ty)
                exp = self.tensor(body.arg(2), exp0.type)
                common = self.maximum(exp, term_e, tl.PropagateNan.NONE)
                common = self.where(self.equal(term, 0.), exp, common)
                common = self.where(self.equal(total, 0.), term_e, common)
                total = self.add(scale_result(total, clamp_exp(self.sub(exp, common, False), -278, 278)),
                                 scale_result(term, clamp_exp(self.sub(term_e, common, False), -278, 278)), False)
                builder.create_yield_op([total.handle, common.handle])
            total = self.tensor(loop.get_result(0), result_ty)
            exp = self.tensor(loop.get_result(1), exp0.type)
            return scale_result(total, clamp_exp(self.add(exp, scale, False), -278, 278))

        def wide_dot(a, b, scale, result_ty):
            # Stream rows through the Vector core: the per-product mantissas,
            # exponents and running sums must fit in UB even for batched tiles.
            builder = self.builder
            tile_shape = list(result_ty.shape)
            rows = tile_shape[-2]
            tile_shape[-2] = 1
            row_ty = tl.block_type(tl.float32, tile_shape)
            init = self.full(result_ty.shape, 0., tl.float32)
            loop = builder.create_for_op(builder.get_int32(0), builder.get_int32(rows), builder.get_int32(1),
                                         [init.handle])
            body = loop.get_body(0)
            with tl._insertion_guard(builder):
                builder.set_insertion_point_to_start(body)
                row = loop.get_induction_var()
                offset = [builder.get_int32(0)] * len(tile_shape)
                offset[-2] = row
                factor = scale
                if scale.type.is_block() and scale.type.shape[-2] != 1:
                    factor = section(scale, -2, row, 1)
                values = wide_rows(section(a, -2, row, 1), b, factor, row_ty)
                updated = builder.create_insert_slice(body.arg(1), values.handle, offset, tile_shape,
                                                      [1] * len(tile_shape))
                builder.create_yield_op([updated])
            return self.tensor(loop.get_result(0), result_ty)

        if has_fp4:
            out_shape = fp4_out_shape
            acc_ty = tl.block_type(tl.float32, out_shape)

            has_raw_bf16 = lhs_format == "bf16" or rhs_format == "bf16"
            compute_ty = tl.bfloat16 if has_raw_bf16 else tl.float16
            # Restrict the K-split dot(lo, lo) + dot(hi, hi) path to 2D tiles:
            # 3D batched K=16 tl.dot miscompiles on 910B, while 3D tiles stay
            # small enough to decode directly to K=32 without UB overflow.
            both_k_packed_fp4 = (len(lhs.type.shape) == 2 and lhs_is_fp4 and lhs_k_pack and rhs_is_fp4 and rhs_k_pack)

            def decode_fp4_operand(val, fmt, is_lhs, k_pack, dst_ty):
                if fmt == "e2m1":
                    pack_axis = (-1 if k_pack else -2) if is_lhs else (-2 if k_pack else -1)
                    return self._decode_e2m1(val, dst_ty, pack_axis)
                if fmt in ("e4m3", "e5m2"):
                    fp8_ty = tl.float8e4nv if fmt == "e4m3" else tl.float8e5
                    if val.dtype == tl.uint8:
                        val = self.bitcast(val, fp8_ty)
                    return self.cast(val, dst_ty)
                return self.cast(val, dst_ty) if val.dtype != dst_ty else val

            def fp4_k_packed_dot(a_pack, b_pack, s, t, dst_ty, s_unsigned=None, t_unsigned=None,
                                 t_pre_transposed=False):
                # Matmul is invariant to K-permutation: summing the even-nibble
                # and odd-nibble Cube dots avoids hivm.hir.vinterleave's 36 KiB
                # temp buffer per operand and its sub-block binding mismatch.
                a_wide = self.cast(a_pack, tl.int16)
                b_wide = self.cast(b_pack, tl.int16)
                a_lo = self._decode_e2m1_nibbles(self.and_(a_wide, 15), dst_ty)
                b_lo = self._decode_e2m1_nibbles(self.and_(b_wide, 15), dst_ty)
                partial = self.dot(a_lo, b_lo, None, "ieee", None, tl.float32)
                a_hi = self._decode_e2m1_nibbles(self.lshr(a_wide, 4), dst_ty)
                b_hi = self._decode_e2m1_nibbles(self.lshr(b_wide, 4), dst_ty)
                partial = self.dot(a_hi, b_hi, partial, "ieee", None, tl.float32)
                return partial if (s is None and t is None) else apply_scales(
                    partial, s, t, False, s_unsigned=s_unsigned, t_unsigned=t_unsigned,
                    t_pre_transposed=t_pre_transposed)

            if lhs_scale is None and rhs_scale is None and group_size is None:
                if both_k_packed_fp4:
                    partial = fp4_k_packed_dot(lhs, rhs, None, None, compute_ty)
                else:
                    a_dec = decode_fp4_operand(lhs, lhs_format, True, lhs_k_pack, compute_ty)
                    b_dec = decode_fp4_operand(rhs, rhs_format, False, rhs_k_pack, compute_ty)
                    partial = self.dot(a_dec, b_dec, None, "ieee", None, tl.float32)
                return partial if acc is None else self.add(acc, partial, False)

            groups = k // width

            def fp4_group_dot(a_tile, b_tile, s, t, s_unsigned=None, t_unsigned=None, t_pre_transposed=False):
                if not has_raw_bf16:
                    partial = self.dot(a_tile, b_tile, None, "ieee", None, tl.float32)
                    return apply_scales(partial, s, t, False, s_unsigned=s_unsigned, t_unsigned=t_unsigned,
                                        t_pre_transposed=t_pre_transposed)
                if interpreter:
                    a_f32 = self.cast(a_tile, tl.float32)
                    b_f32 = self.cast(b_tile, tl.float32)
                    partial = self.dot(a_f32, b_f32, None, "ieee", None, tl.float32)
                    return apply_scales(partial, s, t, False, s_unsigned=s_unsigned, t_unsigned=t_unsigned,
                                        t_pre_transposed=t_pre_transposed)
                # Only the raw BF16 operand can have extreme exponents requiring
                # rebalancing; decoded E2M1 is bounded in [-6, 6].
                if lhs_format == "bf16":
                    x, a_shift, only_unsafe = prepare_operand(a_tile, -1, False)
                    y, b_shift = b_tile, self.to_tensor(0)
                else:
                    x, a_shift = a_tile, self.to_tensor(0)
                    y, b_shift, only_unsafe = prepare_operand(b_tile, -2, False)
                use_float_scale = (s is not None and s.dtype.is_floating()) or (t is not None and t.dtype.is_floating())
                partial = self.dot(x, y, None, "ieee", None, tl.float32)
                op_shift = self.add(a_shift, b_shift, False)
                if use_float_scale:
                    partial = scale_result(partial, clamp_exp(op_shift, -278, 278))
                    if only_unsafe is not None:
                        bad = reduce_fp32(self.cast(only_unsafe, tl.float32), None, self.builder.create_maxnumf)
                        need_wide = self.not_equal(bad, 0.)
                        branch = self.builder.create_if_op([partial.type.to_ir(self.builder)], need_wide.handle, True)
                        with tl._insertion_guard(self.builder):
                            self.builder.set_insertion_point_to_end(branch.get_then_block())
                            self.builder.create_yield_op(
                                [wide_dot(a_tile, b_tile, self.to_tensor(0), partial.type).handle])
                            self.builder.set_insertion_point_to_end(branch.get_else_block())
                            self.builder.create_yield_op([partial.handle])
                        partial = self.tensor(branch.get_result(0), partial.type)
                    return apply_scales(partial, s, t, False, s_unsigned=s_unsigned, t_unsigned=t_unsigned,
                                        t_pre_transposed=t_pre_transposed)
                left, nan_left = scale_exponent(s, False, False, unsigned=s_unsigned)
                right, nan_right = scale_exponent(t, True, False, unsigned=t_unsigned, pre_transposed=t_pre_transposed)
                scale_exp = self.add(left, right, False)
                exponent = self.add(scale_exp, op_shift, False)
                partial = scale_result(partial, clamp_exp(exponent, -278, 278))
                if only_unsafe is not None:
                    bad = reduce_fp32(self.cast(only_unsafe, tl.float32), None, self.builder.create_maxnumf)
                    need_wide = self.not_equal(bad, 0.)
                    branch = self.builder.create_if_op([partial.type.to_ir(self.builder)], need_wide.handle, True)
                    with tl._insertion_guard(self.builder):
                        self.builder.set_insertion_point_to_end(branch.get_then_block())
                        self.builder.create_yield_op([wide_dot(a_tile, b_tile, scale_exp, partial.type).handle])
                        self.builder.set_insertion_point_to_end(branch.get_else_block())
                        self.builder.create_yield_op([partial.handle])
                    partial = self.tensor(branch.get_result(0), partial.type)
                return self.where(self.or_(nan_left, nan_right), self.to_tensor(float("nan")), partial)

            if groups == 1:
                if both_k_packed_fp4:
                    result = fp4_k_packed_dot(lhs, rhs, lhs_scale, rhs_scale, compute_ty)
                else:
                    a_dec = decode_fp4_operand(lhs, lhs_format, True, lhs_k_pack, compute_ty)
                    b_dec = decode_fp4_operand(rhs, rhs_format, False, rhs_k_pack, compute_ty)
                    result = fp4_group_dot(a_dec, b_dec, lhs_scale, rhs_scale)
            else:
                # Keep the 910B strided-K-slice fp16 -> fp32 guard ONLY when an
                # operand is raw sliced FP16 (width < K); freshly decoded E2M1/FP8
                # tiles are contiguous in UB and run directly in FP16 Cube MMA.
                has_raw_fp16 = lhs_format == "fp16" or rhs_format == "fp16"
                group_ty = tl.float32 if (has_raw_fp16 and not interpreter) else compute_ty
                a_src = self.bitcast(lhs, tl.uint8) if lhs_format in ("e4m3", "e5m2") else lhs
                b_src = self.bitcast(rhs, tl.uint8) if rhs_format in ("e4m3", "e5m2") else rhs
                k_step_a = width // 2 if (lhs_is_fp4 and lhs_k_pack) else width
                k_step_b = width // 2 if (rhs_is_fp4 and rhs_k_pack) else width
                left_ratio = left_width // width
                right_ratio = right_width // width

                # Arrange scales (and zero-cost 2D RHS) into group-major axis-0
                # planes before scf.for so dynamic scale slices are contiguous on
                # axis 0 (BiShengIR miscompiles dynamic non-32B-aligned inner-dim
                # scale slices inside scf.for), while slicing LHS directly to avoid
                # an 80 KiB i8 transpose scratch buffer on 64x64x128/256 tiles.
                rank = len(a_src.type.shape)
                nb = b_src.type.shape[-1]
                b_planes = self.reshape(b_src, [groups, k_step_b, nb], False) if rank == 2 else None
                b_slice_shape = [k_step_b, nb]

                def prepare_scale_planes(scale, is_rhs):
                    if scale is None or scale.type.shape[-1] == 1:
                        return scale, None, None, False
                    orig_dtype = scale.dtype
                    scale_shape = list(scale.type.shape)
                    unsigned = (orig_dtype == tl.uint8) if orig_dtype.is_int() else None
                    # Keep widened int16 scales as int16 (cast directly to int32 in
                    # scale_exponent) and keep RHS slices in [B?, 1, R] layout to avoid
                    # redundant trunci/extui/transpose UB scratch buffers inside scf.for.
                    if orig_dtype.is_floating():
                        work = self.cast(scale, tl.float32) if orig_dtype != tl.float32 else scale
                    else:
                        work = self.cast(scale, tl.int16)
                    if len(scale_shape) == 2:
                        r_dim, g_dim = scale_shape
                        planes = self.reshape(work, [g_dim, 1], False) if r_dim == 1 else self.permute(work, (1, 0))
                        slice_shape = [1, r_dim] if is_rhs else [r_dim, 1]
                        return planes, slice_shape, unsigned, is_rhs
                    b_dim, r_dim, g_dim = scale_shape
                    planes = (self.reshape(work, [g_dim, 1, 1], False) if
                              (b_dim == 1 and r_dim == 1) else self.permute(work, (2, 0, 1)))
                    slice_shape = [b_dim, 1, r_dim] if is_rhs else [b_dim, r_dim, 1]
                    return planes, slice_shape, unsigned, is_rhs

                def slice_scale(plan, g_idx, ratio):
                    planes, slice_shape, unsigned, pre_transposed = plan
                    if slice_shape is None:
                        return planes, unsigned, pre_transposed
                    if isinstance(g_idx, int):
                        g_s = g_idx // ratio
                    else:
                        g_s = g_idx if ratio == 1 else self.builder.create_sdiv(g_idx, self.builder.get_int32(ratio))
                    col = section(planes, 0, g_s, 1)
                    if list(col.type.shape) != slice_shape:
                        col = self.reshape(col, slice_shape, False)
                    return col, unsigned, pre_transposed

                sa_plan = prepare_scale_planes(lhs_scale, False)
                sb_plan = prepare_scale_planes(rhs_scale, True)

                def fp4_group_step(g_idx):
                    if isinstance(g_idx, int):
                        off_a = g_idx * k_step_a
                    else:
                        off_a = g_idx if k_step_a == 1 else self.builder.create_mul(g_idx,
                                                                                    self.builder.get_int32(k_step_a))
                    a_slice = section(a_src, -1, off_a, k_step_a)
                    if b_planes is not None:
                        b_slice = self.reshape(section(b_planes, 0, g_idx, 1), b_slice_shape, False)
                    else:
                        if isinstance(g_idx, int):
                            off_b = g_idx * k_step_b
                        else:
                            off_b = g_idx if k_step_b == 1 else self.builder.create_mul(
                                g_idx, self.builder.get_int32(k_step_b))
                        b_slice = section(b_src, -2, off_b, k_step_b)
                    s, s_unsigned, _ = slice_scale(sa_plan, g_idx, left_ratio)
                    t, t_unsigned, t_pre_transposed = slice_scale(sb_plan, g_idx, right_ratio)
                    if both_k_packed_fp4:
                        return fp4_k_packed_dot(a_slice, b_slice, s, t, group_ty, s_unsigned=s_unsigned,
                                                t_unsigned=t_unsigned, t_pre_transposed=t_pre_transposed)
                    a_dec = decode_fp4_operand(a_slice, lhs_format, True, lhs_k_pack, group_ty)
                    b_dec = decode_fp4_operand(b_slice, rhs_format, False, rhs_k_pack, group_ty)
                    return fp4_group_dot(a_dec, b_dec, s, t, s_unsigned=s_unsigned, t_unsigned=t_unsigned,
                                         t_pre_transposed=t_pre_transposed)

                if interpreter:
                    result = None
                    for group in range(groups):
                        part = fp4_group_step(group)
                        result = part if result is None else self.add(result, part, False)
                else:
                    builder = self.builder
                    init = self.full(out_shape, 0., tl.float32)
                    loop = builder.create_for_op(builder.get_int32(0), builder.get_int32(groups), builder.get_int32(1),
                                                 [init.handle])
                    body = loop.get_body(0)
                    with tl._insertion_guard(builder):
                        builder.set_insertion_point_to_start(body)
                        part = fp4_group_step(loop.get_induction_var())
                        cur = self.tensor(body.arg(1), acc_ty)
                        builder.create_yield_op([self.add(cur, part, False).handle])
                    result = self.tensor(loop.get_result(0), acc_ty)
            return result if acc is None else self.add(acc, result, False)

        def partial_dot(a, b, s, t, batched):
            use_float_scale = (s is not None and s.dtype.is_floating()) or (t is not None and t.dtype.is_floating())
            if use_float_scale:
                x, a_shift, a_unsafe = prepare_operand(a, -1, batched)
                y, b_shift, b_unsafe = prepare_operand(b, -2, batched)
                partial = self.dot(x, y, None, "ieee", None, tl.float32)
                exponent = self.add(a_shift, b_shift, False)
                partial = scale_result(partial, clamp_exp(exponent, -278, 278))
                if a_unsafe is not None and not interpreter:
                    left_bad = reduce_fp32(self.cast(a_unsafe, tl.float32), None, self.builder.create_maxnumf)
                    right_bad = reduce_fp32(self.cast(b_unsafe, tl.float32), None, self.builder.create_maxnumf)
                    need_wide = self.or_(self.not_equal(left_bad, 0.), self.not_equal(right_bad, 0.))
                    branch = self.builder.create_if_op([partial.type.to_ir(self.builder)], need_wide.handle, True)
                    with tl._insertion_guard(self.builder):
                        self.builder.set_insertion_point_to_end(branch.get_then_block())
                        self.builder.create_yield_op([wide_dot(a, b, self.to_tensor(0), partial.type).handle])
                        self.builder.set_insertion_point_to_end(branch.get_else_block())
                        self.builder.create_yield_op([partial.handle])
                    partial = self.tensor(branch.get_result(0), partial.type)
                return apply_scales(partial, s, t, batched)

            left, nan_left = scale_exponent(s, False, batched)
            right, nan_right = scale_exponent(t, True, batched)
            x, a_shift, a_unsafe = prepare_operand(a, -1, batched)
            y, b_shift, b_unsafe = prepare_operand(b, -2, batched)
            partial = self.dot(x, y, None, "ieee", None, tl.float32 if has_fp8 else out_dtype)
            scale = self.add(left, right, False)
            exponent = self.add(scale, self.add(a_shift, b_shift, False), False)
            partial = scale_result(partial, clamp_exp(exponent, -278, 278))
            if a_unsafe is not None and not interpreter:
                left_bad = reduce_fp32(self.cast(a_unsafe, tl.float32), None, self.builder.create_maxnumf)
                right_bad = reduce_fp32(self.cast(b_unsafe, tl.float32), None, self.builder.create_maxnumf)
                need_wide = self.or_(self.not_equal(left_bad, 0.), self.not_equal(right_bad, 0.))
                branch = self.builder.create_if_op([partial.type.to_ir(self.builder)], need_wide.handle, True)
                with tl._insertion_guard(self.builder):
                    self.builder.set_insertion_point_to_end(branch.get_then_block())
                    self.builder.create_yield_op([wide_dot(a, b, scale, partial.type).handle])
                    self.builder.set_insertion_point_to_end(branch.get_else_block())
                    self.builder.create_yield_op([partial.handle])
                partial = self.tensor(branch.get_result(0), partial.type)
            return self.where(self.or_(nan_left, nan_right), self.to_tensor(float("nan")), partial)

        result = None
        m, n = lhs.type.shape[-2], rhs.type.shape[-1]
        groups = k // width
        # Materializing the group dimension requires space for all partial
        # results. Limit batching to tested 32 KiB FP32 tiles on 910B.
        batch_lanes = max(m * k, k * n, groups * m * n)
        batched = (len(lhs.type.shape) == 2 and width == 32 and groups > 1 and batch_lanes <= 8192
                   and (lhs_scale is None or left_width == width) and (rhs_scale is None or right_width == width))
        if batched:
            # [G, M, 32] x [G, 32, N] produces one FP32 tile per K group.
            a = self.permute(self.reshape(lhs, [m, groups, width], False), (1, 0, 2))
            b = self.reshape(rhs, [groups, width, n], False)
            if a.dtype.is_fp8():
                a = self.cast(a, tl.bfloat16)
            if b.dtype.is_fp8():
                b = self.cast(b, tl.bfloat16)
            partials = partial_dot(a, b, lhs_scale, rhs_scale, True)
            # Preserve the ascending-K order, including cancellation between groups.
            for group in range(groups):
                part = self.reshape(section(partials, 0, group, 1), [m, n], False)
                result = part if result is None else self.add(result, part, False)
        elif has_fp8 and groups > 1 and not interpreter:
            # Mixed FP8 x BF16 multi-group loop: slice compact 1-byte FP8 before
            # decoding to BF16 inside runtime scf.for to stay within UB budget.
            rank = len(lhs.type.shape)
            out_shape = lhs.type.shape[:-1] + [n]
            acc_ty = tl.block_type(tl.float32, out_shape)
            lhs_fp8 = lhs.dtype if lhs.dtype.is_fp8() else None
            rhs_fp8 = rhs.dtype if rhs.dtype.is_fp8() else None
            a_src = self.bitcast(lhs, tl.uint8) if lhs_fp8 is not None else lhs
            b_src = self.bitcast(rhs, tl.uint8) if rhs_fp8 is not None else rhs
            if rank == 2:
                a_planes = self.permute(self.reshape(a_src, [m, groups, width], False), (1, 0, 2))
                b_planes = self.reshape(b_src, [groups, width, n], False)
                a_slice_shape, b_slice_shape = [m, width], [width, n]
            else:
                bs = lhs.type.shape[0]
                a_planes = self.permute(self.reshape(a_src, [bs, m, groups, width], False), (2, 0, 1, 3))
                b_planes = self.permute(self.reshape(b_src, [bs, groups, width, n], False), (1, 0, 2, 3))
                a_slice_shape, b_slice_shape = [bs, m, width], [bs, width, n]
            left_ratio = left_width // width
            right_ratio = right_width // width
            builder = self.builder
            init = self.full(out_shape, 0., tl.float32)
            loop = builder.create_for_op(builder.get_int32(0), builder.get_int32(groups), builder.get_int32(1),
                                         [init.handle])
            body = loop.get_body(0)
            with tl._insertion_guard(builder):
                builder.set_insertion_point_to_start(body)
                g_idx = loop.get_induction_var()
                a_g = self.reshape(section(a_planes, 0, g_idx, 1), a_slice_shape, False)
                b_g = self.reshape(section(b_planes, 0, g_idx, 1), b_slice_shape, False)
                if lhs_fp8 is not None:
                    a_g = self.cast(self.bitcast(a_g, lhs_fp8), tl.bfloat16)
                if rhs_fp8 is not None:
                    b_g = self.cast(self.bitcast(b_g, rhs_fp8), tl.bfloat16)
                if lhs_scale is None or lhs_scale.type.shape[-1] == 1:
                    s = lhs_scale
                else:
                    g_s = g_idx if left_ratio == 1 else builder.create_sdiv(g_idx, builder.get_int32(left_ratio))
                    s = section(lhs_scale, -1, g_s, 1)
                if rhs_scale is None or rhs_scale.type.shape[-1] == 1:
                    t = rhs_scale
                else:
                    g_t = g_idx if right_ratio == 1 else builder.create_sdiv(g_idx, builder.get_int32(right_ratio))
                    t = section(rhs_scale, -1, g_t, 1)
                part = partial_dot(a_g, b_g, s, t, False)
                cur = self.tensor(body.arg(1), acc_ty)
                builder.create_yield_op([self.add(cur, part, False).handle])
            result = self.tensor(loop.get_result(0), acc_ty)
        else:
            for start in range(0, k, width):
                s = None if lhs_scale is None else section(lhs_scale, -1, start // left_width, 1)
                t = None if rhs_scale is None else section(rhs_scale, -1, start // right_width, 1)
                a_slice = section(lhs, -1, start, width)
                b_slice = section(rhs, -2, start, width)
                if a_slice.dtype.is_fp8():
                    a_slice = self.cast(a_slice, tl.bfloat16)
                if b_slice.dtype.is_fp8():
                    b_slice = self.cast(b_slice, tl.bfloat16)
                part = partial_dot(a_slice, b_slice, s, t, False)
                result = part if result is None else self.add(result, part, False)

        if has_fp8:
            return finalize_scaled_output(result)
        if acc is None:
            return result
        if acc.type != result.type:
            raise ValueError(f"expected accumulator type {result.type}, got {acc.type}")
        return self.add(acc, result, False)

    def dot_scaled(self, lhs: TensorTy, lhs_scale: Optional[TensorTy], lhs_format: str, rhs: TensorTy,
                   rhs_scale: Optional[TensorTy], rhs_format: str, acc: TensorTy | None, fast_math: bool,
                   lhs_k_pack: bool, rhs_k_pack: bool, out_dtype: tl.dtype,
                   group_size: Optional[int] = None) -> TensorTy:
        assert lhs.type.is_block() and rhs.type.is_block()
        on_910b = is_ascend_910b_arch(self.builder.options.arch)
        lhs_format, rhs_format = tl._unwrap_if_constexpr(lhs_format), tl._unwrap_if_constexpr(rhs_format)
        lhs_k_pack, rhs_k_pack = tl._unwrap_if_constexpr(lhs_k_pack), tl._unwrap_if_constexpr(rhs_k_pack)
        if not isinstance(lhs_k_pack, bool) or not isinstance(rhs_k_pack, bool):
            raise ValueError("lhs_k_pack and rhs_k_pack must be boolean values")
        if "int32" in (lhs_format, rhs_format):
            raise ValueError('dot_scaled does not support "int32" operands; INT32 is for accumulation/output only')
        if "int4" in (lhs_format, rhs_format):
            raise ValueError(
                'dot_scaled does not support "int4" operands directly; unpack packed INT4 weights to signed int8 '
                '(or fp16/bf16 for W4A16) and use tl.dot / tl.dot_scaled(..., "int8", ...)')
        int8_format = "int8" in (lhs_format, rhs_format)
        fp8_format = lhs_format in ("e4m3", "e5m2") or rhs_format in ("e4m3", "e5m2")
        fp4_format = "e2m1" in (lhs_format, rhs_format)
        from triton.runtime.interpreter import InterpreterBuilder
        interpreter = isinstance(self.builder, InterpreterBuilder)
        logical_k_lhs = lhs.type.shape[-1] * (2 if lhs_format == "e2m1" and lhs_k_pack else 1)
        if group_size is not None:
            if not (on_910b or (interpreter and (int8_format or fp8_format or fp4_format))):
                raise ValueError("explicit dot_scaled group_size requires Ascend 910B")
            if type(group_size) is not int or group_size <= 0 or logical_k_lhs % group_size:
                raise ValueError(f"group_size must be a positive compile-time divisor of K={logical_k_lhs}")
        if int8_format or (on_910b and not fp4_format and not fp8_format and tl.int8 in (lhs.dtype, rhs.dtype)):
            if not (on_910b or interpreter):
                raise ValueError("W8A8 dot_scaled requires Ascend 910B")
            if (lhs_format, rhs_format) != ("int8", "int8") or (lhs.dtype, rhs.dtype) != (tl.int8, tl.int8):
                raise ValueError('W8A8 dot_scaled requires signed INT8 operands and format "int8" on both sides')
            if not lhs_k_pack or not rhs_k_pack:
                raise ValueError("W8A8 dot_scaled requires unpacked signed bytes with the default K layout")
            lshape, rshape = lhs.type.shape, rhs.type.shape
            if len(lshape) != 2 or len(rshape) != 2:
                raise ValueError("910B W8A8 dot_scaled requires 2D tiles; select batch or head with program_id")
            if lshape[-1] != rshape[-2]:
                raise ValueError(f"incompatible W8A8 dot_scaled operand shapes {lshape} and {rshape}")

            def w8a8_scale(scale):
                scale = tl._unwrap_if_constexpr(scale)
                if scale is None:
                    return None
                if not isinstance(scale, tl.tensor) or scale.dtype not in (tl.int8, tl.uint8, tl.float16, tl.bfloat16,
                                                                           tl.float32):
                    raise ValueError("W8A8 scales must be FP16, BF16, FP32, int8 or uint8 tensors")
                if not scale.type.is_block():
                    width = group_size or (32 if scale.dtype == tl.uint8 else lshape[-1])
                    if lshape[-1] % width:
                        raise ValueError("E8M0 dot_scaled requires one scale per 32 K elements")
                    return self.splat(scale, [1, lshape[-1] // width])
                if len(scale.type.shape) == 1:
                    return self.expand_dims(scale, 0)
                return scale

            lhs_scale_val = w8a8_scale(lhs_scale)
            rhs_scale_val = w8a8_scale(rhs_scale)
            if out_dtype == tl.int32:
                if lhs_scale_val is not None or rhs_scale_val is not None:
                    raise ValueError("INT32 output requires both integer scales to be None")
                if group_size is not None and group_size != lshape[-1]:
                    raise ValueError("INT32 output in dot_scaled does not support multi-group scaling")
                return self.dot(lhs, rhs, acc, None, None, tl.int32)
            return self._scaled_dot_910b(lhs, lhs_scale_val, rhs, rhs_scale_val, acc, fast_math, out_dtype, group_size,
                                         lhs_format="int8", rhs_format="int8")

        arch_str = self.builder.options.arch or ""
        is_950_target = (not on_910b) and (is_compile_on_910_95 or arch_str.startswith("Ascend910_95"))
        use_910b_scaled = on_910b or interpreter
        allow_fp8_fp4 = is_950_target and not interpreter
        if allow_fp8_fp4:
            assert lhs.dtype in [tl.float16, tl.bfloat16, tl.uint8, tl.float8e5,
                                 tl.float8e4nv], "lhs matrix dtype must be in [bf16, fp16, uint8, e5m2, e4m3]"
            assert rhs.dtype in [tl.float16, tl.bfloat16, tl.uint8, tl.float8e5,
                                 tl.float8e4nv], "rhs matrix dtype must be in [bf16, fp16, uint8, e5m2, e4m3]"
            assert lhs.dtype == rhs.dtype, "lhs rhs matrix must get same dtype"
        elif use_910b_scaled:
            allowed_910b_dtypes = (tl.float16, tl.bfloat16, tl.uint8, tl.uint16, tl.float8e5, tl.float8e4nv)
            if lhs.dtype not in allowed_910b_dtypes:
                raise ValueError(f"Unsupported lhs matrix dtype {lhs.dtype} for dot_scaled")
            if rhs.dtype not in allowed_910b_dtypes:
                raise ValueError(f"Unsupported rhs matrix dtype {rhs.dtype} for dot_scaled")
            if not (fp8_format or fp4_format) and lhs.dtype != rhs.dtype:
                raise ValueError(f"lhs and rhs matrix must have same dtype, got {lhs.dtype} and {rhs.dtype}")
        else:
            assert lhs.dtype in (tl.bfloat16, tl.float16), "lhs matrix dtype must be bf16 or fp16"
            assert rhs.dtype in (tl.bfloat16, tl.float16), "rhs matrix dtype must be bf16 or fp16"
            assert lhs.dtype == rhs.dtype, "lhs rhs matrix must get same dtype"
        #TODO: validate types.
        lhs_rank = len(lhs.shape)
        rhs_rank = len(rhs.shape)
        if not (lhs_rank == rhs_rank == 2 or lhs_rank == rhs_rank == 3):
            raise ValueError(f"Both inputs must be either 2D or 3D; (lhs: {lhs.shape} vs rhs: {rhs.shape})")
        if lhs_rank == 3 and lhs.type.shape[0] != rhs.type.shape[0]:
            raise ValueError(f"Batch dimensions must match for 3D dot_scaled; (lhs: {lhs.shape} vs rhs: {rhs.shape})")
        lhs_format_enum = self._str_to_fp_type(lhs_format)
        rhs_format_enum = self._str_to_fp_type(rhs_format)
        if allow_fp8_fp4:
            allowed_formats = {"bf16", "fp16", "e4m3", "e5m2", "e2m1"}
        elif use_910b_scaled:
            allowed_formats = {"bf16", "fp16", "e4m3", "e5m2", "e2m1"}
        else:
            allowed_formats = {"bf16", "fp16"}  # unsupported fp8/4 dtype: "e2m1", "e4m3", "e5m2"
        if lhs_format not in allowed_formats:
            raise ValueError(f"Unsupported lhs_format: {lhs_format}")
        if rhs_format not in allowed_formats:
            raise ValueError(f"Unsupported rhs_format: {rhs_format}")
        lhs_scale = tl._unwrap_if_constexpr(lhs_scale)
        rhs_scale = tl._unwrap_if_constexpr(rhs_scale)
        allowed_scale_dtypes = ((tl.int8, tl.uint8, tl.float16, tl.bfloat16, tl.float32) if
                                (use_910b_scaled and (fp8_format or fp4_format)) else (tl.int8, tl.uint8))
        if lhs_scale is not None or not use_910b_scaled:
            if not isinstance(lhs_scale, tl.tensor) or lhs_scale.dtype not in allowed_scale_dtypes:
                raise ValueError(f"Invalid lhs_scale dtype; must be a tensor of one of {allowed_scale_dtypes}")
        if rhs_scale is not None:
            if not isinstance(rhs_scale, tl.tensor) or rhs_scale.dtype not in allowed_scale_dtypes:
                raise ValueError(f"Invalid rhs_scale dtype; must be a tensor of one of {allowed_scale_dtypes}")
        lhs = self._bitcast_to_fp_type(lhs, lhs_format)
        rhs = self._bitcast_to_fp_type(rhs, rhs_format)
        if not lhs_k_pack and lhs_format != "e2m1":
            raise ValueError("only mxfp4 inputs can be packed along a dimension different than K")
        if not rhs_k_pack and rhs_format != "e2m1":
            raise ValueError("only mxfp4 inputs can be packed along a dimension different than K")

        if not use_910b_scaled:
            if lhs_k_pack is False:
                dims = (1, 0)
                tmp_lhs = self.permute(lhs, dims)
                lhs = self.reshape(tmp_lhs, (lhs.shape[0], lhs.shape[1]), True)

            if rhs_k_pack is False:
                dims = (1, 0)
                tmp_rhs = self.permute(rhs, dims)
                rhs = self.reshape(tmp_rhs, (rhs.shape[0], rhs.shape[1]), True)

            assert lhs.type.shape[-1] == rhs.type.shape[-2], (
                f"lhs last dimension (columns) {lhs.shape[-1]} "
                f"must equal rhs penultimate dimension (rows) {rhs.shape[-2]}")

        M, K_LHS = lhs.type.shape[-2:]
        K_RHS, N = rhs.type.shape[-2:]
        PACKED_A = 2 if lhs_format == "e2m1" else 1
        PACKED_B = 2 if rhs_format == "e2m1" else 1
        PACKED_A_DIM = PACKED_A * K_LHS if lhs_k_pack else K_LHS
        PACKED_B_DIM = PACKED_B * K_RHS if rhs_k_pack else K_RHS
        if not fp4_format:
            if lhs.type.shape[-1] != rhs.type.shape[-2]:
                raise ValueError(f"lhs last dimension (columns) {lhs.shape[-1]} "
                                 f"must equal rhs penultimate dimension (rows) {rhs.shape[-2]}")
        elif PACKED_B_DIM != PACKED_A_DIM:
            raise ValueError(
                f"Reduction dimension should pack the same number of elements: logical K_lhs={PACKED_A_DIM} "
                f"(lhs: {lhs.shape}, format={lhs_format}, k_pack={lhs_k_pack}) vs "
                f"logical K_rhs={PACKED_B_DIM} (rhs: {rhs.shape}, format={rhs_format}, k_pack={rhs_k_pack})")
        #assert K * PACKED_B >= 64, f"scaled_dot NYI for K < 64. Got {K=}"
        B = lhs.type.shape[0] if lhs_rank == 3 else None
        if not lhs_k_pack:
            M = M * PACKED_A
        if not rhs_k_pack:
            N = N * PACKED_B
        if use_910b_scaled:
            if not fp8_format and not fp4_format and lhs_scale is None and rhs_scale is None and group_size is None:
                return self.dot(lhs, rhs, acc, None, None, out_dtype)
            return self._scaled_dot_910b(lhs, lhs_scale, rhs, rhs_scale, acc, fast_math, out_dtype, group_size,
                                         lhs_format=lhs_format, rhs_format=rhs_format, lhs_k_pack=lhs_k_pack,
                                         rhs_k_pack=rhs_k_pack)
        ret_ty = tl.block_type(out_dtype, [B, M, N] if B else [M, N])
        _0 = self.builder.get_fp32(0)
        if acc is None:
            acc_handle = self.builder.create_splat(ret_ty.to_ir(self.builder), _0)
        else:
            acc_handle = acc.handle
            assert acc.type.shape == ret_ty.shape and acc.type.element_ty == out_dtype
        rhs_scale_handle = None if rhs_scale is None else rhs_scale.handle
        lhs_scale_handle = None if lhs_scale is None else lhs_scale.handle
        return self.tensor(
            self.builder.create_dot_scaled(lhs.handle, lhs_scale_handle, lhs_format_enum, rhs.handle, rhs_scale_handle,
                                           rhs_format_enum, fast_math, lhs_k_pack, rhs_k_pack, acc_handle), ret_ty)

# ===----------------------------------------------------------------------===//
#                               Indexing
# ===----------------------------------------------------------------------===//

    def where(self, condition: TensorTy, x: TensorTy, y: TensorTy) -> TensorTy:
        if condition.dtype != tl.int1:
            warnings.warn(
                f"tl.where with a non-boolean condition is deprecated and will error out in a future triton release. Got {condition.dtype}"
            )
        condition = self.cast(condition, tl.int1)
        x, y = self.binary_op_type_checking_impl(x, y, True, True)
        # x, y are broadcasted
        if condition.type.is_block():
            condition, x = self.broadcast_impl_value(condition, x)
            x, y = self.broadcast_impl_value(x, y)
        else:
            condition, _ = self.broadcast_impl_value(condition, x)
        ret_ty = x.type
        return self.tensor(self.builder.create_select(condition.handle, x.handle, y.handle), ret_ty)

# ===----------------------------------------------------------------------===//
#                               Reduction
# ===----------------------------------------------------------------------===

    def wrap_tensor(self, x, scalar_ty, ret_shape):
        if ret_shape:
            res_ty = tl.block_type(scalar_ty, ret_shape)
        else:
            # 0d-tensor -> scalar
            res_ty = scalar_ty
        return self.tensor(x, res_ty)

    def reduction(self, inputs: Sequence[TensorTy], axis: int, region_builder_fn) -> Tuple[TensorTy, ...]:
        if axis is None:
            inputs = tuple(self.reshape(t, [t.numel.value], can_reorder=True) for t in inputs)
            axis = 0
        # get result shape
        shape = inputs[0].type.shape
        rank = len(shape)
        assert axis < rank, f"reduction axis must be < inputs rank ({rank})"
        ret_shape = [s for i, s in enumerate(shape) if i != axis]
        assert all(t.type.shape == shape for t in inputs), "all reduction inputs must have the same shape"

        reduce_op = self.builder.create_reduce([t.handle for t in inputs], axis)
        region_builder_fn(reduce_op)
        assert reduce_op.verify()

        return tuple(
            self.wrap_tensor(reduce_op.get_result(i), inputs[i].type.scalar, ret_shape) for i in range(len(inputs)))

# ===----------------------------------------------------------------------===
#                               Associative Scan
# ===----------------------------------------------------------------------===

    def associative_scan(self, inputs: Sequence[TensorTy], axis: int, region_builder_fn,
                         reverse: bool) -> Tuple[TensorTy, ...]:
        shape = inputs[0].type.shape
        rank = len(shape)

        assert -rank <= axis < rank, f"scan axis {axis} must be < inputs rank ({rank})"

        if axis < 0:
            axis += rank

        for t in inputs:
            assert t.type.shape == shape, "all scan inputs must have the same shape"

        scan_op = self.builder.create_scan([t.handle for t in inputs], axis, reverse)
        region_builder_fn(scan_op)
        assert scan_op.verify()

        return tuple(self.wrap_tensor(scan_op.get_result(i), inputs[i].type.scalar, shape) for i in range(len(inputs)))

# ===----------------------------------------------------------------------===
#                               Gather
# ===----------------------------------------------------------------------===

    def gather(self, src: TensorTy, index: TensorTy, axis: int) -> TensorTy:
        assert index.dtype.is_int(), "index must be an integer tensor"
        if not (src.dtype.is_floating() or src.dtype.is_int8()):
            raise ValueError(f"Expected dtype fp16/fp32/bf16/f8E5M2/f8E4M3FN/int8, but got {src.dtype}")

        rank = len(src.type.shape)
        assert len(index.type.shape) == rank, "source and index tensors must have the same rank"

        assert -rank <= axis < rank, f"gather axis {axis} must be < source rank ({rank})"
        if axis < 0:
            axis += rank

        for d in range(rank):
            if d == axis:
                continue
            assert index.type.shape[d] == src.type.shape[d], f"index dim {axis} must match the corresponding source dim"

        gather = self.builder.create_gather(src.handle, index.handle, axis)
        return self.wrap_tensor(gather, src.type.scalar, index.type.shape)

# ===----------------------------------------------------------------------===
#                               Map Elementwise
# ===----------------------------------------------------------------------===

    def broadcast_tensors(self, *inputs):
        if not inputs:
            return ()
        head, *tail = inputs
        for i in range(len(tail)):
            head, tail[i] = self.broadcast_impl_value(head, tail[i])
        for i in range(len(tail)):
            head, tail[i] = self.broadcast_impl_value(head, tail[i])
        return (head, *tail)

    def map_elementwise(self, inputs: Sequence[tl.tensor], result_types: Sequence[tl.dtype], pack: int,
                        region_builder_fn) -> Tuple[tl.tensor, ...]:
        inputs = self.broadcast_tensors(*inputs)

        assert len(inputs) > 0, "map_elementwise must have at least 1 input tensor"
        result_types = [inputs[0].type.with_element_ty(ty.scalar) for ty in result_types]
        elementwise_op = self.builder.create_map_elementwise(
            [t.handle for t in inputs],
            [ty.to_ir(self.builder) for ty in result_types],
            pack,
        )
        region_builder_fn(elementwise_op)
        # assert elementwise_op.verify()

        return tuple(self.tensor(elementwise_op.get_result(i), ty) for i, ty in enumerate(result_types))


# ===----------------------------------------------------------------------===
#                               Histogram
# ===----------------------------------------------------------------------===

    def histogram(self, input: TensorTy, num_bins: int, mask: Optional[TensorTy]) -> TensorTy:
        assert len(input.shape) == 1, "histogram only supports 1D input"
        assert input.dtype.is_int(), "histogram only supports integer input"
        if mask is not None:
            mask = self.broadcast_impl_shape(mask, input.shape)
            if not mask.type.scalar.is_bool():
                raise ValueError("Mask must have boolean scalar type")
            mask = mask.handle
        return self.tensor(self.builder.create_histogram(input.handle, num_bins, mask),
                           tl.block_type(tl.int32, [num_bins]))

    def multiple_of(self, x: TensorTy, values: List[int]) -> TensorTy:
        if max(1, len(x.shape)) != len(values):
            raise ValueError("Shape of input to multiple_of does not match the length of values")
        x.handle.set_attr("tt.divisibility", ir.make_attr(values, x.handle.get_context()))
        return x

    def max_contiguous(self, x: TensorTy, values: List[int]) -> TensorTy:
        if len(x.shape) != len(values):
            raise ValueError("Shape of input to max_contiguous does not match the length of values")
        x.handle.set_attr("tt.contiguity", ir.make_attr(values, x.handle.get_context()))
        return x

    def max_constancy(self, x: TensorTy, values: List[int]) -> TensorTy:
        if len(x.shape) != len(values):
            raise ValueError("Shape of input to max_constancy does not match the length of values")
        x.handle.set_attr("tt.constancy", ir.make_attr(values, x.handle.get_context()))
        return x

    def debug_barrier(self) -> TensorTy:
        return self.tensor(self.builder.create_barrier(), tl.void)

    def device_print(self, prefix: str, args: List[TensorTy], hex: bool) -> TensorTy:
        # It makes sense visually for prefix to end in ": "; make it so.  Also,
        # non-empty prefixes should start with " ".
        if not prefix.endswith(" ") and args:
            prefix += " "
        if not prefix.endswith(": ") and args:
            prefix = prefix[:-1] + ": "
        if len(prefix) > 2 and not prefix.startswith(" "):
            prefix = " " + prefix

        new_args = [arg.handle for arg in args]
        is_signed = [arg.dtype.is_int_signed() for arg in args]
        return self.tensor(self.builder.create_print(prefix, hex, new_args, is_signed), tl.void)

    def device_assert(self, cond: TensorTy, msg: str, mask: Optional[TensorTy]) -> TensorTy:
        if not self.builder.options.debug:
            return
        if mask is not None:
            cond = self.or_(cond, self.not_(mask))
        return self.tensor(self.builder.create_assert(cond.handle, msg), tl.void)

    def assume(self, cond) -> TensorTy:
        return self.tensor(self.builder.create_assume(cond.handle), tl.void)

    def _convert_elem_to_ir_value(self, elem, require_i64):
        if isinstance(elem, int):
            elem = tl.constexpr(elem)
        if isinstance(elem, tl.constexpr):
            if isinstance(elem.value, bool):
                return self.builder.get_int1(elem.value)
            if require_i64:
                assert -2**63 <= elem.value < 2**63, f"Block pointers only support 64 bit `shape/strides`, " \
                    f"got a value {elem.value} which is out of the range"
                return self.builder.get_int64(elem.value)
            else:
                assert -2**31 <= elem.value < 2**31, f"Block pointers only support 32 bit `offsets/block_shape`, " \
                    f"got a value {elem.value} which is out of the range"
                return self.builder.get_int32(elem.value)
        elif isinstance(elem, tl.tensor):
            assert elem.numel.value == 1, "Expected a scalar in shape/strides/offsets"
            assert elem.dtype.is_int(), "Expected an integer scalar type in shape/strides/offsets"
            if elem.dtype != tl.int64 and require_i64:
                return self.cast(elem, tl.int64).handle
            elif elem.dtype == tl.int64 and not require_i64:
                assert False, "Block pointers only support 32 bit `offsets/block_shape`, " \
                    "add a `.to(tl.int32)` or use regular indexing for 64 bit support"
            return elem.handle
        assert False, f"Unsupported element type in shape/strides/offsets: {type(elem)}"

    def _convert_to_ir_values(self, list_like, require_i64=True):
        if hasattr(list_like, "__iter__"):
            return [self._convert_elem_to_ir_value(elem, require_i64) for elem in list_like]
        return [self._convert_elem_to_ir_value(list_like, require_i64)]

    def make_block_ptr(self, base: TensorTy, shape, strides, offsets, block_shape, order) -> TensorTy:
        # Convert dynamic arguments to IR values
        # NOTES(Chenggang): current `shape/strides` are `int64_t`, while `offsets/block_shape` are `int32_t`
        shape = self._convert_to_ir_values(shape)
        strides = self._convert_to_ir_values(strides)
        offsets = self._convert_to_ir_values(offsets, require_i64=False)

        # Check `base` type
        if not base.type.is_ptr() or base.type.element_ty.is_block():
            raise ValueError("Expected `base` to be a pointer type (but not a block pointer type or others)")

        # Treat `pointer_type<tl.int1>` as `pointer_type<tl.int8>`
        if base.type.element_ty == tl.int1:
            base = self.cast(base, tl.pointer_type(tl.int8, base.type.address_space))

        # Check whether `block_shape` is static
        if not hasattr(block_shape, "__iter__"):
            block_shape = [block_shape]
        block_shape = [elem.value if isinstance(elem, tl.constexpr) else elem for elem in block_shape]
        assert all(isinstance(elem, int) and -2**31 <= elem < 2**31 for elem in block_shape), \
            "Expected a list of constant integers (`int32_t` range) in `block_shape`"

        # Check `order`
        if not hasattr(order, "__iter__"):
            order = [order]
        order = [elem.value if isinstance(elem, tl.constexpr) else elem for elem in order]
        assert sorted(order) == list(range(len(order))), "Expected a permutation of (0, 1, ..., len(order)-1) in order"

        # Must have same length
        assert all(len(block_shape) == len(list_like) for list_like in [shape, strides, offsets, order]), \
            "Expected shape/strides/offsets/block_shape to have the same length"

        # Build value, the type is:
        #   `pointer_type<blocked<shape, element_type>>` in Python
        #   `tt.ptr<tensor<shape, element_type>>` in MLIR
        handle = self.builder.create_make_block_ptr(base.handle, shape, strides, offsets, block_shape, order)
        return self.tensor(handle, tl.pointer_type(tl.block_type(base.type.element_ty, block_shape)))

    def advance(self, base: TensorTy, offsets) -> TensorTy:
        # Convert dynamic offsets to IR values
        offsets = self._convert_to_ir_values(offsets, require_i64=False)

        # Advanced block pointer type is the same as before
        return self.tensor(self.builder.create_advance(base.handle, offsets), base.type)

    def make_tensor_descriptor(self, base: TensorTy, shape: List[TensorTy], strides: List[TensorTy],
                               block_shape: List[tl.constexpr], padding_option: str = "zero") -> tl.tensor_descriptor:
        ndim = len(shape)
        if not (1 <= ndim <= 5):
            raise ValueError(f"Expected 1 <= ndim <= 5 but got {ndim} dimensions")
        if len(strides) != ndim:
            raise ValueError(f"Expected {ndim} strides but got {len(strides)}")
        if len(block_shape) != ndim:
            raise ValueError(f"Expected block_shape to have {ndim} dimensions but got {len(strides)}")
        assert isinstance(base.dtype, tl.pointer_type)
        elem_size = base.dtype.element_ty.primitive_bitwidth // 8
        contig_dim_size = tl._unwrap_if_constexpr(block_shape[-1])
        # 910B lowers INT8, UINT8, and FP8 descriptors to strided memory operations.
        # An eight-column tile is valid even though it holds only eight bytes.
        min_bytes = 16
        if base.dtype.element_ty in (tl.int8, tl.uint8) or base.dtype.element_ty.is_fp8():
            from triton.runtime.interpreter import InterpreterBuilder
            if is_ascend_910b_arch(self.builder.options.arch) or isinstance(self.builder, InterpreterBuilder):
                min_bytes = 8
        if contig_dim_size * elem_size < min_bytes:
            raise ValueError(
                f"Descriptor block shape must have at least {min_bytes} bytes in the last dimension, but got {contig_dim_size} * {elem_size} = {contig_dim_size * elem_size} bytes"
            )

        last_stride = tl._unwrap_if_constexpr(strides[-1])
        if last_stride != 1:
            raise ValueError(f"Tensor descriptor last dim must be 1 but got {last_stride}")

        shape = [self.make_scalar(x, tl.int32) for x in shape]
        strides = [self.make_scalar(tl._unwrap_if_constexpr(x), tl.int64) for x in strides]

        # Check whether `block_shape` is static
        block_shape = tl._unwrap_shape(block_shape)

        assert isinstance(base.type, tl.pointer_type)
        type = tl.block_type(base.type.element_ty, block_shape)
        base_handle = base.handle
        is_signed_int = base.type.element_ty.is_int_signed()

        padding = self._str_to_padding_option(padding_option)

        if base.type.element_ty.is_int() and padding == ir.PADDING_OPTION.PAD_NAN:
            raise ValueError("Padding option `nan` is not supported for integer blocks")
        if base.type.element_ty.is_fp8e4b15() and padding == ir.PADDING_OPTION.PAD_NAN:
            raise ValueError("fp8e4b15 has no NaN encoding for tensor-descriptor padding")

        handle = self.builder.create_make_tensor_descriptor(base_handle, [s.handle for s in shape],
                                                            [s.handle for s in strides], block_shape, is_signed_int,
                                                            padding)
        return tl.tensor_descriptor(handle, shape, strides, type)
