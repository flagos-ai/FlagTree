from . import core
from functools import wraps
from typing import List
import numbers

T = core.TypeVar('T')


def _is_fp8_math_unsupported(builder) -> bool:
    if builder is None:
        return False
    from triton.backends.ascend.utils import is_ascend_910b_arch
    from triton.runtime.interpreter import InterpreterBuilder
    return is_ascend_910b_arch(builder.options.arch) or isinstance(builder, InterpreterBuilder)


def _check_dtype(dtypes: List[str]) -> T:
    """
    We're following libdevice's convention to check accepted data types for math functions.
    It is not a good practice to support all data types as accelerators/GPUs don't support
    many float16 and bfloat16 math operations.
    We should let the users know that they are using and invoke explicit cast to convert
    the data type to the supported one.
    """

    def wrapper(fn):

        @wraps(fn)
        def check(*args, **kwargs):
            semantic = kwargs.get("_semantic")
            try:
                builder = semantic.builder
            except AttributeError:
                builder = None
            reject_fp8 = _is_fp8_math_unsupported(builder)
            # concatenate args and kwargs
            all_args = list(args) + list(kwargs.values())
            for arg in [a for a in all_args if isinstance(a, core.tensor)]:
                arg_type = arg.type.scalar.name
                if hasattr(arg, 'was_bool_to_int8') and arg.was_bool_to_int8:
                    # In Triton, int1 maps to the boolean type
                    arg_type = 'int1'
                if reject_fp8 and arg.type.scalar.is_fp8():
                    raise ValueError(f"FP8 math.{fn.__name__} is not supported on Ascend 910B/910C or the "
                                     "interpreter; cast to float16/bfloat16/float32 first")
                if arg_type not in dtypes:
                    raise ValueError(f"Expected dtype {dtypes} but got {arg_type}")
            return fn(*args, **kwargs)

        return check

    return wrapper


def _add_math_1arg_docstr(name: str) -> core.Callable[[T], T]:

    def _decorator(func: T) -> T:
        docstr = """
    Computes the element-wise {name} of :code:`x`.

    :param x: the input values
    :type x: Block
    """
        func.__doc__ = docstr.format(name=name)
        return func

    return _decorator


def _add_math_2arg_docstr(name: str) -> core.Callable[[T], T]:

    def _decorator(func: T) -> T:
        docstr = """
    Computes the element-wise {name} of :code:`x` and :code:`y`.

    :param x: the input values
    :type x: Block
    :param y: the input values
    :type y: Block
    """
        func.__doc__ = docstr.format(name=name)
        return func

    return _decorator


def _add_math_3arg_docstr(name: str) -> core.Callable[[T], T]:

    def _decorator(func: T) -> T:
        docstr = """
    Computes the element-wise {name} of :code:`x`, :code:`y`, and :code:`z`.

    :param x: the input values
    :type x: Block
    :param y: the input values
    :type y: Block
    :param z: the input values
    :type z: Block
    """
        func.__doc__ = docstr.format(name=name)
        return func

    return _decorator


@core.builtin
@_check_dtype(dtypes=["int32", "int64", "uint32", "uint64"])
@_add_math_2arg_docstr("most significant N bits of the 2N-bit product")
def umulhi(x, y, _semantic=None):
    x = _semantic.to_tensor(x)
    y = _semantic.to_tensor(y)
    x, y = core.binary_op_type_legalization(x, y, _semantic)
    return core.tensor(_semantic.builder.create_umulhi(x.handle, y.handle), x.type)


@core.builtin
@_check_dtype(dtypes=["bf16", "fp16", "fp32", "fp8e4nv", "fp8e5", "fp64"])
@_add_math_1arg_docstr("exponential")
@core._tensor_member_fn
def exp(x, _semantic=None):
    x = _semantic.to_tensor(x)
    return core.tensor(_semantic.builder.create_exp(x.handle), x.type)


@core.builtin
@_check_dtype(dtypes=["bf16", "fp16", "fp32", "fp8e4nv", "fp8e5", "fp64"])
@_add_math_1arg_docstr("exponential (base 2)")
@core._tensor_member_fn
def exp2(x, _semantic=None):
    x = _semantic.to_tensor(x)
    return core.tensor(_semantic.builder.create_exp2(x.handle), x.type)


@core.builtin
@_check_dtype(dtypes=["bf16", "fp16", "fp32", "fp8e4nv", "fp8e5", "fp64"])
@_add_math_1arg_docstr("natural logarithm")
@core._tensor_member_fn
def log(x, _semantic=None):
    x = _semantic.to_tensor(x)
    return core.tensor(_semantic.builder.create_log(x.handle), x.type)


@core.builtin
@_check_dtype(dtypes=["bf16", "fp16", "fp32", "fp8e4nv", "fp8e5", "fp64"])
@_add_math_1arg_docstr("logarithm (base 2)")
@core._tensor_member_fn
def log2(x, _semantic=None):
    x = _semantic.to_tensor(x)
    return core.tensor(_semantic.builder.create_log2(x.handle), x.type)


@core.builtin
@_check_dtype(dtypes=["bf16", "fp16", "fp32", "fp8e4nv", "fp8e5", "fp64"])
@_add_math_1arg_docstr("cosine")
@core._tensor_member_fn
def cos(x, _semantic=None):
    x = _semantic.to_tensor(x)
    return core.tensor(_semantic.builder.create_cos(x.handle), x.type)


@core.builtin
@_check_dtype(dtypes=["bf16", "fp16", "fp32", "fp8e4nv", "fp8e5", "fp64"])
@_add_math_1arg_docstr("sine")
@core._tensor_member_fn
def sin(x, _semantic=None):
    x = _semantic.to_tensor(x)
    return core.tensor(_semantic.builder.create_sin(x.handle), x.type)


@core.builtin
@_check_dtype(dtypes=["bf16", "fp16", "fp32", "fp8e4nv", "fp8e5", "fp64"])
@_add_math_1arg_docstr("fast square root")
@core._tensor_member_fn
def sqrt(x, _semantic=None):
    x = _semantic.to_tensor(x)
    return core.tensor(_semantic.builder.create_sqrt(x.handle), x.type)


@core.builtin
@_check_dtype(dtypes=["bf16", "fp16", "fp32", "fp8e4nv", "fp8e5", "fp64"])
@_add_math_1arg_docstr("precise square root (rounding to nearest wrt the IEEE standard)")
@core._tensor_member_fn
def sqrt_rn(x, _semantic=None):
    x = _semantic.to_tensor(x)
    return core.tensor(_semantic.builder.create_precise_sqrt(x.handle), x.type)


@core.builtin
@_check_dtype(dtypes=["bf16", "fp16", "fp32", "fp8e4nv", "fp8e5", "fp64"])
@_add_math_1arg_docstr("inverse square root")
@core._tensor_member_fn
def rsqrt(x, _semantic=None):
    x = _semantic.to_tensor(x)
    return core.tensor(_semantic.builder.create_rsqrt(x.handle), x.type)


@core._tensor_member_fn
@core.builtin
@_add_math_1arg_docstr("absolute value")
def abs(x, _semantic=None):
    x = _semantic.to_tensor(x)
    dtype = x.dtype
    if dtype.is_fp8():
        from triton.backends.ascend.utils import is_ascend_910b_arch
        from triton.runtime.interpreter import InterpreterBuilder
        if is_ascend_910b_arch(_semantic.builder.options.arch) or isinstance(_semantic.builder, InterpreterBuilder):
            bits = _semantic.bitcast(x, core.uint8)
            cleared = _semantic.and_(bits, 0x7F)
            if dtype.is_fp8e4b8() or dtype.is_fp8e5b16():
                # In FNUZ formats, 0x80 is NaN rather than -0.0 and must stay NaN.
                cleared = _semantic.where(_semantic.equal(bits, 0x80), bits, cleared)
            return _semantic.bitcast(cleared, dtype)
    if dtype.is_fp8e4b15():
        mask = core.full(x.shape, 0x7F, core.int8, _semantic=_semantic)
        return core.tensor(_semantic.builder.create_and(x.handle, mask.handle), x.type)
    elif dtype.is_floating():
        return core.tensor(_semantic.builder.create_fabs(x.handle), x.type)
    elif dtype.is_int_signed():
        return core.tensor(_semantic.builder.create_iabs(x.handle), x.type)
    elif dtype.is_int_unsigned():
        return x  # no-op
    else:
        assert False, f"Unexpected dtype {dtype}"


@core.builtin
@_add_math_2arg_docstr("fast division")
def fdiv(x, y, ieee_rounding=False, _semantic=None):
    ieee_rounding = core._unwrap_if_constexpr(ieee_rounding)
    x = _semantic.to_tensor(x)
    y = _semantic.to_tensor(y)
    return _semantic.fdiv(x, y, ieee_rounding)


@core.builtin
@_check_dtype(dtypes=["bf16", "fp16", "fp32", "fp8e4nv", "fp8e5", "fp64"])
@_add_math_2arg_docstr("precise division (rounding to nearest wrt the IEEE standard)")
def div_rn(x, y, _semantic=None):
    x = _semantic.to_tensor(x)
    y = _semantic.to_tensor(y)
    x, y = core.binary_op_type_legalization(x, y, _semantic)
    return core.tensor(_semantic.builder.create_precise_divf(x.handle, y.handle), x.type)


@core.builtin
@_check_dtype(dtypes=["bf16", "fp16", "fp32", "fp8e4nv", "fp8e5", "fp64"])
@_add_math_1arg_docstr("error function")
@core._tensor_member_fn
def erf(x, _semantic=None):
    x = _semantic.to_tensor(x)
    return core.tensor(_semantic.builder.create_erf(x.handle), x.type)


@core.builtin
@_check_dtype(dtypes=["bf16", "fp16", "fp32", "fp8e4nv", "fp8e5", "fp64"])
@_add_math_1arg_docstr("floor")
@core._tensor_member_fn
def floor(x, _semantic=None):
    x = _semantic.to_tensor(x)
    return core.tensor(_semantic.builder.create_floor(x.handle), x.type)


@core.builtin
@_add_math_1arg_docstr("ceil")
@core._tensor_member_fn
def ceil(x, _semantic=None):
    x = _semantic.to_tensor(x)
    if x.type.scalar.is_int():
        return x
    elif x.type.scalar.is_floating():
        if x.type.scalar.is_fp8() and _is_fp8_math_unsupported(_semantic.builder):
            raise ValueError("FP8 math.ceil is not supported on Ascend 910B/910C or the interpreter; "
                             "cast to float16/bfloat16/float32 first")
        return core.tensor(_semantic.builder.create_ceil(x.handle), x.type)
    raise ValueError("ceil does not support boolean type")


@core.builtin
@_add_math_3arg_docstr("fused multiply-add")
def fma(x, y, z, _semantic=None):
    x = _semantic.to_tensor(x)
    y = _semantic.to_tensor(y)
    z = _semantic.to_tensor(z)
    x, y = core.binary_op_type_legalization(x, y, _semantic)
    z, x = core.binary_op_type_legalization(z, x, _semantic)
    z, y = core.binary_op_type_legalization(z, y, _semantic)
    if x.type.scalar.is_fp8() and _is_fp8_math_unsupported(_semantic.builder):
        raise ValueError("FP8 math.fma is not supported on Ascend 910B/910C or the interpreter; "
                         "cast to float16/bfloat16/float32 first")
    return core.tensor(_semantic.builder.create_fma(x.handle, y.handle, z.handle), x.type)


@core.builtin
@_add_math_2arg_docstr("cdiv")
@core._tensor_member_fn
def cdiv(x, div, _semantic=None):
    if isinstance(x, core.constexpr):
        x = x.value
    if isinstance(div, core.constexpr):
        div = div.value
    from math import ceil as py_ceil
    if isinstance(x, numbers.Number) and isinstance(div, numbers.Number):
        if isinstance(x, bool) or isinstance(div, bool):
            raise ValueError("cdiv does not support boolean type")
        elif isinstance(x, int) and isinstance(div, int):
            res = x // div
            rem = x % div
            return res + (1 if rem != 0 else 0)
        else:
            return py_ceil(x / div)

    x = _semantic.to_tensor(x)
    div = _semantic.to_tensor(div)
    x_scalar_type = x.type.scalar
    div_scalar_type = div.type.scalar
    if x_scalar_type.is_bool() or div_scalar_type.is_bool():
        raise ValueError("cdiv does not support boolean type")
    elif x_scalar_type.is_int() and div_scalar_type.is_int():
        # integer cdiv: (x + div - 1) // div as before
        return _semantic.floordiv(_semantic.add(x, _semantic.sub(div, 1, True), True), div)
    else:
        div_res = _semantic.truediv(x, div)
        cdiv_res = core.tensor(_semantic.builder.create_ceil(div_res.handle), div_res.type)
        return _semantic.cast(cdiv_res, x_scalar_type)
