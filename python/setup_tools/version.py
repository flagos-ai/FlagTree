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
"""Version and dependency strings for FlagTree's shared Triton shims.

FlagTree provides the ``triton`` import package but is distributed as
``flagtree``. torch and vLLM resolve ``Requires-Dist: triton==x.y.z`` by
*distribution* name, not import name. A metadata-only shim published under that
name satisfies the requirement without installing upstream Triton.

One shim per Triton version is shared by every backend and every FlagTree
release. Its version is therefore independent of the FlagTree release, backend,
chip and commit hash::

    triton-3.6.0+flagtree

The public version comes from ``triton.__version__`` by default, matching the
Triton version torch requires (including the patch). PEP 440 ignores the local
label when the specifier is a plain ``==``, so that shim satisfies ``==3.6.0``.
The exact pin, ``triton==3.6.0+flagtree``, ensures pip selects the shim instead
of a bare upstream Triton.

``python/setup_tools/shim_wheel.py`` and ``triton-shim-delivery.yml`` build and
publish this wheel. The FlagTree integration can call this module directly; it
has no package-level imports (which would trigger setup_helper's downloads).

Supported environment overrides:

``FLAGTREE_SHIM_VERSION``
    Overrides the complete shim version, e.g. ``3.6.0+flagtree1``.
``FLAGTREE_SHIM_LOCAL``
    Overrides only the local label. Its default here must match ``LOCAL_LABEL``
    in ``.github/workflows/triton-shim-delivery.yml``.
``FLAGTREE_PUBLIC_VERSION``
    Overrides the Triton version read from the checkout.

Examples::

    python3 python/setup_tools/version.py --shim-version
    python3 python/setup_tools/version.py --shim-requirements
    python3 python/setup_tools/version.py --validate-shim-version 3.6.0+flagtree
"""

import os
import re
import sys
from pathlib import Path

DEFAULT_WHEEL_NAME = "flagtree"

# Distribution names to stand in for. Supporting another name (for example a
# vendor-provided triton distribution) is a table update, not a new scheme.
SHIMS_BY_BACKEND = {
    "*": ("triton", ),
}
SHIM_PUBLIC_VERSION = {
    "triton": None,  # None: triton.__version__ from this checkout
}

# Keep the pin and CD-Triton-Shim's default LOCAL_LABEL aligned. Bump to
# flagtree1 only when intentionally republishing a shim with changed metadata:
# an index does not accept the same artifact twice.
SHIM_LOCAL_LABEL = "flagtree"

# Digits and dots before '+', lowercase alphanumerics and dots after it. This
# is the subset PEP 440 normalizes to itself, checked without a dependency on
# packaging (and checked again with packaging in the unit tests).
_SHIM_VERSION_RE = re.compile(r"^\d+(?:\.\d+)*\+[a-z0-9]+(?:\.[a-z0-9]+)*$")


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def _read_string_assignment(relative_path: str, name: str) -> str:
    path = get_repo_root() / relative_path
    match = re.search(rf"^{name}\s*=\s*['\"]([^'\"]+)['\"]", path.read_text(encoding="utf-8"), re.MULTILINE)
    if not match:
        raise RuntimeError(f"cannot read {name} from {path}")
    return match.group(1)


def get_triton_version() -> str:
    """The Triton line this branch tracks, or FLAGTREE_PUBLIC_VERSION."""
    return _env("FLAGTREE_PUBLIC_VERSION") or _read_string_assignment("python/triton/__init__.py", "__version__")


def get_backend() -> str:
    return _env("FLAGTREE_BACKEND")


def get_shim_names(backend=None) -> tuple:
    backend = get_backend() if backend is None else backend
    return tuple(SHIMS_BY_BACKEND.get(backend, SHIMS_BY_BACKEND["*"]))


def get_shim_local_label() -> str:
    return _env("FLAGTREE_SHIM_LOCAL") or SHIM_LOCAL_LABEL


def validate_shim_version(version: str) -> str:
    """Reject a version an index might serve under a normalized name."""
    if "+" not in version:
        raise ValueError(f"{version!r} has no local label; the shim must not shadow upstream Triton")
    if not _SHIM_VERSION_RE.fullmatch(version):
        raise ValueError(f"{version!r} is not a normalized PEP 440 version; expected e.g. '3.6.0+flagtree'")
    return version


def compose_shim_version(name: str = "triton") -> str:
    public = SHIM_PUBLIC_VERSION.get(name) or get_triton_version()
    return validate_shim_version(f"{public}+{get_shim_local_label()}")


def get_shim_version(name: str = "triton") -> str:
    override = _env("FLAGTREE_SHIM_VERSION")
    return validate_shim_version(override) if override else compose_shim_version(name)


def get_shim_requirements() -> list:
    """Exact shim pins to add to FlagTree's install_requires.

    This is intentionally unconditional: callers choose when the feature
    applies, while all backends receive the same pin for a Triton version.
    """
    return [f"{name}=={get_shim_version(name)}" for name in get_shim_names()]


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Print or validate the shared Triton shim version and pins.")
    parser.add_argument("--triton-shims", action=argparse.BooleanOptionalAction, default=None,
                        help="accepted for CLI compatibility with the integration; pins are unconditional")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--shim-version", action="store_true", help="print the shim version")
    group.add_argument("--shim-requirements", action="store_true",
                       help="print one exact shim pin per line (all backends shared)")
    group.add_argument("--validate-shim-version", metavar="VERSION", help="validate an explicit version string")
    args = parser.parse_args(argv)
    try:
        if args.validate_shim_version:
            print(f"✅ {validate_shim_version(args.validate_shim_version)}")
        elif args.shim_version:
            print(get_shim_version(get_shim_names()[0]))
        else:
            print("\n".join(get_shim_requirements()))
    except (RuntimeError, ValueError) as error:
        print(f"❌ {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
