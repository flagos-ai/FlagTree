"""Pre-run dependency checks for the official REF-only Hxcc package."""
import os
from pathlib import Path
import pytest


def require_rpu_toolchain():
    root = os.getenv("HXCC_ROOT") or os.getenv("RPU_LLVM_ROOT")
    if not root:
        pytest.fail("Set HXCC_ROOT to the official Hxcc installation containing bin/hxcc.", pytrace=False)
    compiler = Path(os.getenv("RPU_HXCC") or str(Path(root) / "bin/hxcc"))
    if not compiler.is_file():
        pytest.fail(f"RPU Hxcc not found: {compiler}", pytrace=False)
    return Path(root)


def make_ast_source(fn, signature, constants=None, attrs=None):
    """Build an ``ASTSource`` from positional (integer-indexed) dicts.

    These RPU compile tests describe a kernel's signature and constexpr
    specializations positionally (``{0: "*fp16", ...}`` / ``{3: n}``). The
    modern ``ASTSource`` API takes a string-keyed ``signature`` and a
    ``constexprs`` dict keyed by argument name or single-element index tuple,
    so this helper performs that conversion in one place for the test suite.
    """
    from triton.compiler import ASTSource

    sig = {(fn.arg_names[k] if isinstance(k, int) else k): v for k, v in signature.items()}
    constexprs = None
    if constants is not None:
        constexprs = {((k, ) if isinstance(k, int) else k): v for k, v in constants.items()}
    return ASTSource(fn=fn, signature=sig, constexprs=constexprs, attrs=attrs)
