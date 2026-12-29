"""Shared C-like language extensions."""
from .core import (
    Threads,
    join,
    threads,
    array,
    bitcast,
    call,
    cast,
    from_vector,
    native,
    ptrcast,
    scope,
    to_ir_type,
    to_vector,
)

__all__ = [
    "array", "bitcast", "call", "cast", "from_vector", "native",
    "Threads", "threads", "join", "ptrcast", "scope", "to_ir_type", "to_vector",
]
