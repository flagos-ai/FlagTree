"""FlagEvo Custom IR descent: CommonIR -> Custom IR -> L1/L2 -> Ascend C.

One entry point, `descent()`, which never returns a half-verified artifact:

    text  --parse-->      Program      (or Inconclusive, with a reason code)
    Program --build-->    Lowered      (allocation + licensed sync synthesis)
    Lowered --gate-->     evidence     (L1 static + L2 event/boundary sim)
    Lowered --emit-->     Emission     (stamped source, reconciled vs the edges)

Zero-HIVM guarantee, checkable by grep and by `assert_zero_hivm()`:
nothing in this package imports, invokes, or links `commonir_to_hivm`,
`triton_to_hivm`, `bishengir-compile`, or `AscendNPU-IR`.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

from . import contract, lower
from .errors import EjectionBlocked, Inconclusive, LoweringError, Verdict
from .eject import (Build, Emission, compile_cce, compile_device_object,
                    compile_flagtree64, emit)
from .ir import Program, parse

__all__ = [
    "Outcome", "descent", "parse", "Program", "Lowered", "Emission", "Build",
    "Inconclusive", "EjectionBlocked", "LoweringError", "Verdict",
    "assert_zero_hivm", "LoweredT",
]

LoweredT = lower.Lowered

# Substrings that must never appear in an *executable* position in this
# package: not as an imported module, not as a called name, not as an argv
# literal handed to a subprocess. Docstrings are free to name them, which is how
# the audit packet cites what was replaced.
FORBIDDEN = (
    "commonir_to_hivm", "triton_to_hivm", "bishengir-compile", "bishengir_compile",
    "AscendNPU-IR", "CommonIRToHIVM", "HIVMToLLVM", "commonir-to-hivm",
)


def assert_zero_hivm() -> None:
    """Fail if this package imports, calls, or shells out to the HIVM descent.

    Checks the executable surface (imports, call targets, string literals used
    in call arguments) via AST rather than grepping text, so prose that
    documents the removed path does not mask a real reintroduction of it.
    """
    import ast

    here = Path(__file__).parent
    hits = []
    for path in sorted(here.glob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [a.name for a in node.names]
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name):
                    names = [fn.id]
                elif isinstance(fn, ast.Attribute):
                    names = [fn.attr]
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        names.append(arg.value)
            for name in names:
                for bad in FORBIDDEN:
                    if bad in name:
                        hits.append(f"{path.name}:{getattr(node, 'lineno', '?')} {name!r}")
    if hits:
        raise LoweringError("zero-HIVM violation: " + "; ".join(sorted(set(hits))[:8]))


@dataclasses.dataclass(frozen=True)
class Outcome:
    ok: bool
    verdict: Verdict | None
    program: Program | None = None
    lowered: object | None = None
    evidence: dict | None = None
    emission: Emission | None = None
    build: Build | None = None

    def reason(self) -> str:
        if self.ok:
            return "ok"
        return str(self.verdict)


def descent(text: str, *, grid: int, out_dir: Path | None = None,
            target_name: str = "dav-2201", compile: bool = False,
            cake=None) -> Outcome:
    """Run the whole descent. Collects a Verdict instead of raising, so a
    caller (a compiler stage, a test) can record *why* it refused."""
    try:
        program = parse(text, grid=grid)
    except Inconclusive as inc:
        return Outcome(False, inc.verdict())
    except LoweringError as err:
        return Outcome(False, Verdict("rejected", "malformed", "L?", str(err)))

    try:
        lowered = lower.build(program, target_name=target_name, cake=cake)
        evidence = lower.gate(lowered, cake=cake)
        emission = emit(lowered, evidence, out_dir=out_dir, cake=cake)
    except Inconclusive as inc:
        return Outcome(False, inc.verdict(), program=program)
    except EjectionBlocked as blk:
        return Outcome(False, blk.record(), program=program)
    except LoweringError as err:
        rec = err.verdict() if hasattr(err, "verdict") else Verdict(
            "rejected", "lowering", "L?", str(err))
        return Outcome(False, rec, program=program)

    build = None
    if compile:
        if out_dir is None:
            raise LoweringError("compile=True requires out_dir")
        host = compile_cce(emission, out_dir=out_dir)
        # The device object is built too: it is the only artifact that states the
        # launch ABI (`__CCE_KernelArgSize` — the host `.so` has no such section),
        # so an ABI check against the caller's launcher uses evidence from the
        # same compilation as the code it would launch.
        obj = compile_device_object(emission, out_dir=out_dir)
        # The flagtree64 object is the same verified body re-signed to the launch
        # ABI FlagTree's native `NPUDriver` packs (Goal A / closes U1). It is built
        # from bytes the gate already accepted, never from disk.
        ft = compile_flagtree64(emission, out_dir=out_dir)
        build = dataclasses.replace(host, object=obj.so,
                                    object_sha256=obj.sha256,
                                    flagtree_object=ft.so,
                                    flagtree_sha256=ft.sha256)
    return Outcome(True, None, program=program, lowered=lowered, evidence=evidence,
                   emission=emission, build=build)
