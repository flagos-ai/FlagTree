"""FlagEvo Custom IR lowering — errors and fail-closed result types.

Every rejection carries a structured reason code so Stage O4 can audit the
rejection surface as mechanically as it audits the acceptance surface.
"""
from __future__ import annotations

import dataclasses

# Reason codes for inconclusive (cannot decide). Mirrors
# references/flagtree-ir-and-verifier.md §5.
UNBOUNDED_SCALAR = "unbounded_scalar"
NON_AFFINE_INDEX = "non_affine_index"
UNSUPPORTED_OP = "unsupported_op"
UNSUPPORTED_ALIASING = "unsupported_aliasing"
UNMASKED_SCALAR_STORE = "unmasked_scalar_store"
STEP_BUDGET_EXCEEDED = "step_budget_exceeded"

REASON_CODES = frozenset({
    UNBOUNDED_SCALAR, NON_AFFINE_INDEX, UNSUPPORTED_OP, UNSUPPORTED_ALIASING,
    UNMASKED_SCALAR_STORE, STEP_BUDGET_EXCEEDED,
})


@dataclasses.dataclass(frozen=True)
class Verdict:
    """A recorded decision, so rejections are auditable after the fact."""

    status: str                 # "inconclusive" | "rejected"
    code: str
    site: str
    detail: str

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


class Inconclusive(Exception):
    """The lowering could not prove a property it needs.

    This is an *exception*, never a licence to emit. A caller that catches it
    must record a `Verdict` and stop; `eject_source` refuses to run on a
    program that was never fully admitted.
    """

    def __init__(self, code: str, site: str, detail: str):
        if code not in REASON_CODES:
            raise ValueError(f"unknown reason code {code!r}")
        self.code, self.site, self.detail = code, site, detail
        super().__init__(str(self))

    def __str__(self) -> str:
        return f"inconclusive[{self.code}] at {self.site}: {self.detail}"

    def verdict(self) -> Verdict:
        return Verdict("inconclusive", self.code, self.site, self.detail)


class LoweringError(Exception):
    """Hard failure: malformed IR, unsupported construct, or I/O problem."""


class CapacityError(LoweringError):
    """L1 refused the program: an on-chip arena does not fit its capacity.

    This is a *rejection* (the program is well-formed but does not fit), not an
    inconclusive. It is never repaired by silently dropping a buffer or by
    letting an offset run past the end of the arena.
    """

    def __init__(self, space: str, needed: int, capacity: int, buffer: str):
        self.space, self.needed, self.capacity, self.buffer = space, needed, capacity, buffer
        super().__init__(
            f"L1 capacity: {space} needs {needed} B for {buffer} but the arena holds "
            f"{capacity} B (overflow {needed - capacity} B)")

    def verdict(self) -> Verdict:
        return Verdict("rejected", "l1_capacity", self.buffer,
                       f"{self.space} {self.needed} B > {self.capacity} B")


class EjectionBlocked(Exception):
    """eject refused to emit source. Carries the verifier verdict."""

    def __init__(self, verdict: str, detail):
        self.verdict = verdict
        self.detail = detail
        super().__init__(f"ejection blocked: {verdict}: {detail}")

    def record(self) -> Verdict:
        diag = self.detail[0] if isinstance(self.detail, (list, tuple)) and self.detail else self.detail
        site, code = "", "verifier"
        if isinstance(diag, dict):
            site = str(diag.get("locator", {}).get("site", diag.get("site", "")))
            code = str(diag.get("rule", "verifier"))
            detail = f"{diag.get('rule', '')}: {diag.get('message', '')} at {diag.get('site', '')}"
        else:
            detail = str(diag)
        return Verdict("rejected", code or "verifier", site, detail)
