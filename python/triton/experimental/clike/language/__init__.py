"""Shared C-like language extensions."""
from .core import (
    array,
    bitcast,
    call,
    cast,
    from_vector,
    native,
    parallel_range,
    ptrcast,
    scope,
    to_ir_type,
    to_vector,
)

__all__ = [
    "array", "bitcast", "call", "cast", "from_vector", "native",
    "parallel_range", "ptrcast", "scope", "to_ir_type", "to_vector",
]
