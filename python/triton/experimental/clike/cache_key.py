"""Cache key computation for C-like kernels."""
from __future__ import annotations

import hashlib
import inspect
import os
from pathlib import Path
from typing import Any, Callable


def cache_key(vendor: str, target: str, fn: Callable[..., Any], signature: dict, constexprs: dict,
              profile: bool = False) -> str:
    digest = hashlib.sha256()
    for part in (vendor, target, fn.__name__, inspect.getsource(fn),
                 repr([(k, str(v)) for k, v in signature.items()]), repr(sorted(constexprs.items())),
                 repr(bool(profile))):
        digest.update(part.encode())
        digest.update(b"\0")
    return digest.hexdigest()


def cache_dir(key: str) -> Path:
    root = Path(os.environ.get("CLIKE_CACHE_DIR", Path.home() / ".cache" / "clike"))
    path = root / key[:16]
    path.mkdir(parents=True, exist_ok=True)
    return path
