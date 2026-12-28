"""The one-way read-only contract on CAKE-Ascend (`cake_ir`).

`custom_ir` does not vendor `cake_ir`; it imports it from `CAKE_IR_PATH`. The
dependency is one-way and read-only by construction:

  * nothing here writes to `CAKE_IR_PATH`;
  * `digest()` records a SHA-256 over every `cake_ir/*.py` plus the target JSON,
    so Stage O3 can assert "0 diff" against the recorded manifest without
    trusting the working tree;
  * `assert_intact()` re-hashes and names the first file that drifted.

If the contract is violated the lowering refuses to run. Silently proceeding
against a mutated verifier would make every downstream proof meaningless.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ENV = "CAKE_IR_PATH"


class ContractError(RuntimeError):
    pass


def root() -> Path:
    value = os.environ.get(ENV)
    if not value:
        raise ContractError(f"{ENV} is not set; export {ENV} to the CAKE IR root containing cake_ir/ir.py")
    p = Path(value).resolve()
    if not (p / "cake_ir" / "ir.py").is_file():
        raise ContractError(f"{ENV}={p} does not contain cake_ir/ir.py")
    return p


def manifest(path: Path | None = None) -> dict:
    """Path -> SHA-256 for every file the contract covers."""
    base = Path(path or root())
    files = sorted((base / "cake_ir").glob("*.py"))
    files += sorted((base / "targets").glob("dav2201*.py"))
    files += [base / "targets" / "ascend910c_9382.json"]
    files += [base / "targets" / "ascendc.py"]
    out = {}
    for f in files:
        if f.is_file():
            out[str(f.relative_to(base))] = hashlib.sha256(f.read_bytes()).hexdigest()
    if not out:
        raise ContractError(f"no cake_ir sources under {base}")
    return out


def digest(path: Path | None = None) -> str:
    payload = json.dumps(manifest(path), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def assert_intact(expected: dict, path: Path | None = None) -> None:
    """Raise ContractError naming the first drifted file."""
    now = manifest(path)
    for name in sorted(set(now) | set(expected)):
        if now.get(name) != expected.get(name):
            raise ContractError(
                f"cake_ir drifted: {name} "
                f"(expected {str(expected.get(name))[:12]}, got {str(now.get(name))[:12]}). "
                f"The one-way read-only contract forbids modifying {root()}.")


def import_cake(base: Path | None = None):
    """Import `cake_ir` from the contract root and return the module."""
    base = Path(base or root())
    s = str(base)
    if s not in sys.path:
        sys.path.insert(0, s)
    import cake_ir  # noqa: WPS433 - deliberate late import behind the contract

    got = Path(cake_ir.__file__).resolve().parent.parent
    if got != base:
        raise ContractError(f"cake_ir resolved to {got}, not the contract root {base}")
    return cake_ir
