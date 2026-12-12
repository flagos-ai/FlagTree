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
"""Distribution name and version composition for FlagTree wheels.

FlagTree owns the ``triton`` import namespace, so its wheel is published under
the ``triton`` distribution name. Two consequences, both intended:

* pip treats an upstream Triton install as the same project and *replaces* it
  instead of silently overwriting its files, so a pre-existing Triton can no
  longer leave a half-and-half tree behind (see
  ``python/triton/_flagtree_install_check.py`` for the guard that catches the
  cases pip cannot);
* ``Requires-Dist: triton==<x.y.z>`` -- which torch and vLLM carry -- is
  satisfied by an installed FlagTree, so installing them no longer drags
  upstream Triton back in on top of FlagTree.

The composed version is::

    <triton-release>[<pre/post>]+flagtree<release>[.<backend>][.<chip>][.git<sha>]

The public part is the Triton line this branch tracks, read from
``python/triton/__init__.py``. PEP 440 ignores a candidate's local label when
the specifier is a plain ``==``, so ``triton==3.6.0`` matches
``3.6.0+flagtree0.8.0.iluvatar`` -- the same rule that lets ``torch==2.1.0``
match ``2.1.0+cu121``. A pre/post-release marker on the FlagTree release
(``0.8.0.dev1``, ``0.8.0rc1``, ``0.8.0.post1``) is mirrored onto the public part
so release ordering keeps working; local labels alone do not order the way the
ladder in the CD inputs implies.

The local label records the FlagTree release, the backend, the chip and the
commit, so ``pip list`` still names the exact artifact.

Environment variables, highest precedence first:

``FLAGTREE_WHEEL_NAME``
    Overrides the distribution name (default ``triton``).
``FLAGTREE_WHEEL_VERSION``
    Overrides the whole version string. Still subject to the release gate.
``FLAGTREE_RELEASE_VERSION``
    The FlagTree release to compose with, e.g. ``0.8.0``. Defaults to
    ``flagtree._version.__flagtree_version__``.
``FLAGTREE_CHIP``
    Optional chip discriminator for a backend with several deliverables.
``FLAGTREE_PYPI_KEY``
    Release gate: without the expected key the commit hash is appended, so a
    clean release version can only be produced deliberately.

This module is dependency-free and standalone-runnable on purpose: CI must be
able to ask for the authoritative strings without importing ``setup_helper``,
which downloads third-party dependencies at import time::

    python3 python/setup_tools/version.py --name
    python3 python/setup_tools/version.py --version
"""

import hashlib
import os
import re
import subprocess
from pathlib import Path

DEFAULT_WHEEL_NAME = "triton"

_PYPI_KEY_MD5 = "ed98ae2a2ba0429b189537c0d3dbef43"

# A PEP 440 release ("0.8.0") followed by whatever pre/post/dev marker remains
# ("", "a1", "rc1", ".dev1", ".post1").
_RELEASE_RE = re.compile(r"^(?P<release>\d+(?:\.\d+)*)(?P<marker>.*)$")


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _read_string_assignment(path: Path, name: str) -> str:
    text = Path(path).read_text(encoding="utf-8")
    match = re.search(rf"^{name}\s*=\s*['\"]([^'\"]+)['\"]", text, re.MULTILINE)
    if not match:
        raise RuntimeError(f"cannot read {name} from {path}")
    return match.group(1)


def get_triton_version() -> str:
    """The Triton line this branch tracks (``triton.__version__``)."""
    return _read_string_assignment(get_repo_root() / "python" / "triton" / "__init__.py", "__version__")


def get_flagtree_release() -> str:
    """The FlagTree release, from the environment or the declared default."""
    override = os.environ.get("FLAGTREE_RELEASE_VERSION", "").strip()
    if override:
        return override
    return _read_string_assignment(get_repo_root() / "python" / "flagtree" / "_version.py", "__flagtree_version__")


def git_commit_hash(length: int = 8) -> str:
    """``+git<sha>`` for the current checkout, or ``""`` outside a repository."""
    root = get_repo_root()
    if not (root / ".git").exists():
        return ""
    try:
        output = subprocess.check_output(["git", "rev-parse", f"--short={length}", "HEAD"], cwd=str(root),
                                         stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return ""
    return "+git{}".format(output.strip().decode("utf-8"))


def pypi_key_accepted() -> bool:
    key = os.environ.get("FLAGTREE_PYPI_KEY", "")
    return hashlib.md5(key.encode()).hexdigest() == _PYPI_KEY_MD5


def _split_release(version: str):
    """``"0.8.0.dev1"`` -> ``("0.8.0", ".dev1")``."""
    match = _RELEASE_RE.match(version.strip())
    if not match:
        return version.strip(), ""
    return match.group("release"), match.group("marker")


def _local_segments(*parts) -> list:
    """Normalise parts into PEP 440 local version segments."""
    segments = []
    for part in parts:
        if not part:
            continue
        cleaned = re.sub(r"[^A-Za-z0-9]+", ".", str(part).strip().lower()).strip(".")
        if cleaned:
            segments.extend(cleaned.split("."))
    return segments


def apply_release_gate(version: str, git_commit_hash_fn=None) -> str:
    """Stamp the commit hash unless the release key was supplied.

    Idempotent: a version that already carries the marker is returned
    unchanged, so composing in CI and re-deriving inside ``setup.py`` cannot
    stamp it twice.
    """
    if pypi_key_accepted():
        return version
    marker = (git_commit_hash_fn or git_commit_hash)().lstrip("+")
    if not marker:
        return version
    public, separator, local = version.partition("+")
    if separator and marker in local.split("."):
        return version
    return version + ("." if separator else "+") + marker


def compose_version(git_commit_hash_fn=None) -> str:
    triton_release, _ = _split_release(get_triton_version())
    flagtree_release, marker = _split_release(get_flagtree_release())
    local = _local_segments(
        "flagtree" + flagtree_release + marker,
        os.environ.get("FLAGTREE_BACKEND", ""),
        os.environ.get("FLAGTREE_CHIP", ""),
    )
    version = triton_release + marker
    if local:
        version += "+" + ".".join(local)
    return apply_release_gate(version, git_commit_hash_fn)


def get_flagtree_version(git_commit_hash_fn=None) -> str:
    override = os.environ.get("FLAGTREE_WHEEL_VERSION", "").strip()
    if override:
        return apply_release_gate(override, git_commit_hash_fn)
    return compose_version(git_commit_hash_fn)


def get_wheel_name() -> str:
    return os.environ.get("FLAGTREE_WHEEL_NAME", "").strip() or DEFAULT_WHEEL_NAME


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Print the FlagTree distribution name and/or wheel version.")
    parser.add_argument("--name", action="store_true", help="print the distribution name only")
    parser.add_argument("--version", action="store_true", help="print the wheel version only")
    args = parser.parse_args(argv)
    if args.name and not args.version:
        print(get_wheel_name())
    elif args.version and not args.name:
        print(get_flagtree_version())
    else:
        print(f"{get_wheel_name()} {get_flagtree_version()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
