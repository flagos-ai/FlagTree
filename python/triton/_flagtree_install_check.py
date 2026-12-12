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

FlagTree publishes under the ``triton`` distribution name (see
``python/setup_tools/version.py``), which makes pip replace an upstream install
rather than overwrite it. This check covers what that does not: a legacy
``flagtree``-named install left over from before the rename, and the
``pytorch-triton*`` nightlies, all of which own the same files.

Set ``FLAGTREE_ALLOW_MIXED_TRITON=1`` to downgrade the error to a warning.
"""

import importlib.metadata
import os
import sys
import warnings
from pathlib import Path

# Every distribution known to install the ``triton`` top-level package.
_OWNER_DISTRIBUTIONS = (
    "triton",
    "flagtree",
    "pytorch-triton",
    "pytorch-triton-rocm",
    "pytorch-triton-xpu",
)

_ALLOW_ENV = "FLAGTREE_ALLOW_MIXED_TRITON"
_TRUTHY = ("1", "on", "yes", "true", "y")


def _bypass_requested() -> bool:
    return os.environ.get(_ALLOW_ENV, "").strip().lower() in _TRUTHY


def collect_owners():
    """Installed distributions that provide the ``triton`` package.

    Returns a list of ``(name, version, owns_this_file)`` tuples. Looking each
    candidate up by name keeps this to a handful of metadata reads rather than a
    walk over every installed distribution.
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
            version = dist.version
        except Exception:  # noqa: BLE001
            version = "unknown"
        owners.append((name, version, _owns_file(dist, this_file)))
    return owners


def _owns_file(dist, target: Path) -> bool:
    """Whether ``dist`` records ``target`` among its installed files."""
    try:
        files = dist.files or ()
    except Exception:  # noqa: BLE001
        return False
    wanted = target.name
    for entry in files:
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
        suffix = "  <- provides the triton package imported here" if owns else ""
        lines.append(f"  - {name} {version}{suffix}")
    strangers = [name for name, _version, owns in owners if not owns]
    if not strangers:
        # Nobody claims this file (a source-tree or editable layout), or everybody
        # does: we cannot single one out, so name them all.
        strangers = [name for name, _version, _owns in owners]
    lines += [
        "",
        "Only one distribution can own site-packages/triton; the others overwrite its",
        "files and uninstalling any of them breaks the rest. Remove the ones you do not",
        "want and reinstall:",
        "",
        "    python -m pip uninstall -y " + " ".join(strangers),
        "",
        f"Set {_ALLOW_ENV}=1 to downgrade this error to a warning.",
    ]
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
    print(message, file=sys.stderr, flush=True)
    raise RuntimeError(message)
