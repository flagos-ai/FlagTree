"""Markers for the shared C-like extensions. The AST parser lowers them."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from .ir.types import OpaqueType, ScalarType, Type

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


@dataclass(frozen=True)
class Primitive:
    """A registered ``tlec.call`` target. ``result`` is ``None`` for a void call."""

    result: Optional[Type]
    args: tuple[Type, ...] = ()


def primitive(result: Optional[Type], *args: Type) -> Primitive:
    return Primitive(result, args)


@dataclass(frozen=True)
class Threads:
    """A compile-time handle to ``count`` consecutive threads starting at ``start``."""

    start: int
    count: int

    def __getitem__(self, key) -> "Threads":
        if isinstance(key, slice):
            if key.step not in (None, 1):
                raise ValueError("thread slices must be contiguous")
            begin = 0 if key.start is None else key.start
            end = self.count if key.stop is None else key.stop
        else:
            begin, end = key, key + 1
        if not 0 <= begin < end <= self.count:
            raise IndexError(f"thread range [{begin}:{end}] is outside {self.count} threads")
        return Threads(self.start + begin, end - begin)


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
threads = _marker("threads")
join = _marker("join")
to_vector = _marker("to_vector")
from_vector = _marker("from_vector")
scope = _marker("scope")
num_elements = _marker("num_elements")

__all__ = [
    "array", "bitcast", "call", "cast", "from_vector", "native", "num_elements", "primitive", "Primitive",
    "Threads", "threads", "join", "ptrcast", "scope", "to_ir_type", "to_vector",
]
