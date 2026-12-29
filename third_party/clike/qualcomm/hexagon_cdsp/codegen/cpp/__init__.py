"""Emit C++ from the shared IR for Hexagon cDSP."""
from .emitter import CodegenError, emit

__all__ = ["CodegenError", "emit"]
