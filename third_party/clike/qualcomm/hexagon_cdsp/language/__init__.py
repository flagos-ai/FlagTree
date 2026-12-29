"""Hexagon-specific C-like language types and constants."""
from triton.experimental.clike.language import *  # noqa: F401,F403
from triton.experimental.clike.language import __all__ as _shared
from triton.experimental.clike.language import native

vector = native("HVX_Vector")
vector_pair = native("HVX_VectorPair")
vector_pred = native("HVX_VectorPred")

__all__ = [*_shared, "vector", "vector_pair", "vector_pred"]
