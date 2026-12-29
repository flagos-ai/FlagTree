"""Load clike from a source checkout without a built libtriton.

Usage: python3 third_party/clike/standalone.py SCRIPT.py [ARGS...]
"""
from __future__ import annotations

import os
import runpy
import sys
import types
from pathlib import Path

BACKENDS = Path(__file__).resolve().parent
ROOT = BACKENDS.parents[1]
TRITON = ROOT / "python" / "triton"


def _package(name: str, path: Path) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    module.__package__ = name
    sys.modules[name] = module
    parent, _, child = name.rpartition(".")
    if parent:
        setattr(sys.modules[parent], child, module)
    return module


class _DType:
    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"triton.language.{self.name}"


class constexpr:
    pass


def _marker(name: str):
    def marker(*args, **kwargs):
        raise RuntimeError(f"tl.{name} can only be used inside a clike kernel")

    marker.__name__ = name
    return marker


def _language() -> types.ModuleType:
    tl = types.ModuleType("triton.language")
    tl.constexpr = constexpr
    for triton_name, short in (
        ("int1", "int1"), ("int8", "int8"), ("int16", "int16"), ("int32", "int32"), ("int64", "int64"),
        ("uint8", "uint8"), ("uint16", "uint16"), ("uint32", "uint32"), ("uint64", "uint64"),
        ("float16", "fp16"), ("bfloat16", "bf16"), ("float32", "fp32"), ("float64", "fp64"),
    ):
        dtype = _DType(short)
        setattr(tl, triton_name, dtype)
        setattr(tl, short, dtype)
    for name in ("load", "store", "arange", "range", "static_range", "where", "minimum", "maximum"):
        setattr(tl, name, _marker(name))
    return tl


def install() -> None:
    if "triton" in sys.modules:
        return
    triton = _package("triton", TRITON)
    _package("triton.experimental", TRITON / "experimental")
    _package("triton.clike_backends", BACKENDS)
    triton.language = sys.modules["triton.language"] = _language()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    script = os.path.abspath(sys.argv[1])
    sys.argv = sys.argv[1:]
    sys.path[0] = os.path.dirname(script)
    install()
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
