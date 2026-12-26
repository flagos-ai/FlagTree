# Copyright 2025-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Fail fast on a mixed Triton installation.

Only one distribution can provide ``site-packages/triton``, but pip performs no
cross-distribution file conflict detection: installing upstream ``triton`` over
FlagTree (or the reverse) overwrites files while leaving both ``.dist-info``
directories in place, and uninstalling either one then deletes files the other
still needs. The resulting failures surface far from their cause -- a missing
submodule, a stale ``libtriton.so``, "0 active drivers" -- so report the real
problem here instead.

A release install of FlagTree pins a metadata-only ``triton`` shim (see
``python/setup_tools/shim_wheel.py``), which makes pip remove an upstream
Triton before FlagTree writes its files. This check covers what that cannot:
a Triton installed *after* FlagTree, a source build of FlagTree (which pins no
shim), and distributions no shim stands in for, such as ``pytorch-triton-rocm``.

Shims are recognised by what they install -- nothing outside their own
``.dist-info`` -- and are never counted as owners.

Set ``FLAGTREE_ALLOW_MIXED_TRITON=1`` to downgrade the error to a warning.
"""

import importlib.metadata
import os
import warnings
from pathlib import Path

# Every distribution known to install the ``triton`` top-level package.
_OWNER_DISTRIBUTIONS = (
    "flagtree",
    "triton",
    "pytorch-triton",
    "pytorch-triton-rocm",
    "pytorch-triton-xpu",
    "triton_gcu",
)

_FLAGTREE = "flagtree"
_ALLOW_ENV = "FLAGTREE_ALLOW_MIXED_TRITON"
_TRUTHY = ("1", "on", "yes", "true", "y")


def _bypass_requested() -> bool:
    return os.environ.get(_ALLOW_ENV, "").strip().lower() in _TRUTHY


def is_shim(files) -> bool:
    """Whether a RECORD describes a metadata-only shim.

    A shim installs nothing but its ``.dist-info``. Anything with a file under
    ``triton/`` owns the package directly; anything with a ``.pth`` (an
    editable install) owns it through ``sys.path``. A missing RECORD tells us
    nothing, so it is treated as an owner.
    """
    if files is None:
        return False
    for entry in files:
        path = Path(str(entry))
        if path.parts[:1] == ("triton", ) or path.suffix == ".pth":
            return False
        if not path.parts or not path.parts[0].endswith(".dist-info"):
            return False
    return True


def collect_owners():
    """Installed distributions that provide the ``triton`` package.

    Returns a list of ``(name, version, owns_this_file)`` tuples, shims
    excluded. Looking each candidate up by name keeps this to a handful of
    metadata reads rather than a walk over every installed distribution.
    """
    this_file = Path(__file__).resolve()
    owners = []
    for name in _OWNER_DISTRIBUTIONS:
        try:
            dist = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:  # noqa: BLE001 - never let the check break the import
            continue
        try:
            files = dist.files
        except Exception:  # noqa: BLE001
            files = None
        if is_shim(files):
            continue
        try:
            version = dist.version
        except Exception:  # noqa: BLE001
            version = "unknown"
        owners.append((name, version, _owns_file(dist, files, this_file)))
    return owners


def _owns_file(dist, files, target: Path) -> bool:
    """Whether ``dist`` records ``target`` among its installed files."""
    wanted = target.name
    for entry in files or ():
        if Path(str(entry)).name != wanted:
            continue
        try:
            if Path(dist.locate_file(entry)).resolve() == target:
                return True
        except Exception:  # noqa: BLE001
            continue
    return False


def _format_message(owners) -> str:
    lines = ["FlagTree found more than one installed distribution providing the 'triton' package:"]
    for name, version, owns in owners:
        suffix = "  <- records the triton package imported here" if owns else ""
        lines.append(f"  - {name} {version}{suffix}")
    lines += [
        "",
        "Only one distribution can own site-packages/triton; the others overwrite its",
        "files and uninstalling any of them breaks the rest.",
        "",
    ]
    flagtree = next((version for name, version, _owns in owners if name == _FLAGTREE), None)
    if flagtree is not None:
        strangers = [name for name, _version, _owns in owners if name != _FLAGTREE]
        lines += [
            "To keep FlagTree, remove the others and reinstall it -- the uninstall deletes",
            "files FlagTree shares with them:",
            "",
            "    python -m pip uninstall -y " + " ".join(strangers),
            f"    python -m pip install --force-reinstall {_FLAGTREE}=={flagtree}",
            "",
            "For a source build of FlagTree, rerun `pip install .` instead of the second line.",
        ]
    else:
        lines += [
            "Uninstall the ones you do not want, then reinstall the one you keep:",
            "",
            "    python -m pip uninstall -y " + " ".join(name for name, _version, _owns in owners),
        ]
    lines += ["", f"Set {_ALLOW_ENV}=1 to downgrade this error to a warning."]
    return "\n".join(lines)


def check_install(owners=None) -> None:
    """Raise ``RuntimeError`` when several distributions provide ``triton``."""
    if owners is None:
        try:
            owners = collect_owners()
        except Exception:  # noqa: BLE001 - a broken check must not break triton
            return
    if len(owners) < 2:
        return
    message = _format_message(owners)
    if _bypass_requested():
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        return
    raise RuntimeError(message)
