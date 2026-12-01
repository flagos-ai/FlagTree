# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: MIT
"""FlagMega: an editable, staged model compiler for FlagTree."""

from flagtree.flagmega._version import __version__
from flagtree.flagmega.artifacts import load_artifact, write_artifact
from flagtree.flagmega.compiler import CompileResult, Compiler
from flagtree.flagmega.diagnostics import DumpFlags
from flagtree.flagmega.ir import IRBuilder, IRModule, emit_module, load_module, verify_module
from flagtree.flagmega.options import CompileOptions, RunOptions
from flagtree.flagmega.runtime import load

__all__ = [
    "CompileOptions",
    "CompileResult",
    "Compiler",
    "DumpFlags",
    "IRBuilder",
    "IRModule",
    "RunOptions",
    "__version__",
    "emit_module",
    "load",
    "load_artifact",
    "load_module",
    "verify_module",
    "write_artifact",
]
