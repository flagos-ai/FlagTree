"""Markers for the shared C-like extensions. The AST parser lowers them."""
from __future__ import annotations

from typing import Any

from ..ir.types import OpaqueType, ScalarType, Type

_TRITON_DTYPES = {
    "int1": "i1", "int8": "i8", "int16": "i16", "int32": "i32", "int64": "i64",
    "uint8": "u8", "uint16": "u16", "uint32": "u32", "uint64": "u64",
    "fp16": "f16", "bf16": "bf16", "fp32": "f32", "fp64": "f64",
}


def to_ir_type(dtype: Any) -> Type:
    """Map a ``tl`` dtype or a clike type onto an IR type."""
    if isinstance(dtype, Type):
        return dtype
    name = getattr(dtype, "name", None)
    if name in _TRITON_DTYPES:
        return ScalarType(_TRITON_DTYPES[name])
    raise TypeError(f"unsupported dtype {dtype!r}")


def native(name: str) -> OpaqueType:
    """A backend type named as in C++."""
    return OpaqueType(name)


def _marker(name: str):
    def marker(*args, **kwargs):
        raise RuntimeError(f"tlec.{name} can only be used inside a clike kernel")

    marker.__name__ = name
    marker.__clike__ = name
    return marker


call = _marker("call")
array = _marker("array")
bitcast = _marker("bitcast")
ptrcast = _marker("ptrcast")
cast = _marker("cast")
parallel_range = _marker("parallel_range")
to_vector = _marker("to_vector")
from_vector = _marker("from_vector")
scope = _marker("scope")
