"""Hexagon cDSP C-like backend."""
from triton.experimental.clike.runtime import Backend, register_backend

from . import language, runtime
from .ast import HexagonASTParser
from .codegen import cpp


@register_backend
class HexagonCDSPBackend(Backend):
    vendor = "qualcomm"
    target = "hexagon_cdsp"
    ast_parser = HexagonASTParser
    language = language
    codegens = {"cpp": cpp}
    runtime = runtime
