"""Hexagon cDSP C-like backend."""
from triton.experimental.clike.runtime import Backend, register_backend

from . import language, runtime
from .ast import HexagonASTParser
from .codegen import cpp


@register_backend
class HexagonCDSPBackend(Backend):
    vendor = "qualcomm"
    target = "hexagon_cdsp"
    num_threads = 6
    vector_bytes = 128
    ast_parser = HexagonASTParser
    language = language
    calls = language.calls
    codegen = cpp
    runtime = runtime
