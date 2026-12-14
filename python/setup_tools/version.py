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
"""Distribution names and versions for the FlagTree wheel and its shims.

FlagTree is published as the ``flagtree`` distribution but provides the
``triton`` import package. torch and vLLM resolve ``Requires-Dist: triton==x.y.z``
by distribution name, so a metadata-only *shim* wheel stands in for that name
(see ``python/setup_tools/shim_wheel.py``) and a release build of ``flagtree``
pins it exactly::

    flagtree-0.8.0+iluvatar3.6   Requires-Dist: triton==3.6.0+flagtree
    triton-3.6.0+flagtree        no files, only .dist-info

pip installs a dependency before its dependents, so installing ``flagtree``
first replaces any upstream ``triton`` by the shim -- uninstalling it removes
its files from ``site-packages/triton`` -- and only then writes FlagTree's
files into a clean directory. Afterwards the shim satisfies ``triton==3.6.0``,
because PEP 440 ignores a candidate's local label when the specifier has none.

Versions:

``flagtree``
    ``<release>[+<backend><chip><triton major.minor>]``, e.g. ``0.8.0+iluvatar3.6``.
    This is the format the delivery workflows have always published, so the
    package index history, tags and ``packaging/build-helpers/fetch-wheel.sh``
    keep working. The default NVIDIA build has no local label. Without the
    release key the commit hash is appended, so a clean version can only be
    produced deliberately.
``<shim>``
    ``<triton version>+flagtree``, e.g. ``3.6.0+flagtree``. **One shim per
    Triton version, shared by every backend and every FlagTree release**: its
    only job is to occupy the ``triton`` distribution name, and nothing about
    it varies with the build. It therefore carries no release, backend, chip or
    commit hash, and no release gate -- the string has to stay stable, because
    it must match what ``triton-shim-delivery.yml`` published on the index.
    The shim is published by that workflow, not by the backend deliveries.

Environment variables, highest precedence first:

``FLAGTREE_WHEEL_NAME``      distribution name of the real wheel (default ``flagtree``)
``FLAGTREE_WHEEL_VERSION``   whole ``flagtree`` version; still gated
``FLAGTREE_SHIM_VERSION``    whole shim version, e.g. to republish as ``3.6.0+flagtree1``
``FLAGTREE_SHIM_LOCAL``      shim local label only (default ``flagtree``)
``FLAGTREE_RELEASE_VERSION`` FlagTree release (default ``python/flagtree/_version.py``)
``FLAGTREE_BACKEND``         backend label
``FLAGTREE_CHIP``            chip discriminator for a backend with several deliverables
``FLAGTREE_TRITON_SHIMS``    The one switch for the shim feature (off by default). On,
                             ``flagtree`` pins the shim and the backend deliveries require
                             it to be published; off, neither happens. The CLIs accept
                             ``--triton-shims`` / ``--no-triton-shims`` to override it, and
                             the delivery workflows set it from their ``TRITON_SHIM`` input.
                             It is off by default so that a source build resolves without
                             reaching the index that serves the shim; turning it on for one
                             does work, since the shim version is stable.
``FLAGTREE_PYPI_KEY``        release gate key

The module is dependency-free and runnable on its own, because CI must be able
to ask for these strings without importing ``setup_helper`` (which downloads
third-party dependencies at import time)::

    python3 python/setup_tools/version.py --name
    python3 python/setup_tools/version.py --version
    python3 python/setup_tools/version.py --shim-requirements
    python3 python/setup_tools/version.py --triton-shims --shims-enabled
"""

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_WHEEL_NAME = "flagtree"

# Distribution names FlagTree stands in for, per backend. Keyed by backend
# label; "*" is the default. Every name listed gets a shim wheel, and a release
# build of flagtree pins all of them. Add `pytorch-triton-rocm` (official ROCm
# torch) or a vendor's `triton_gcu` here when they need covering; a value of
# None for the public version means "the Triton line of this branch".
SHIMS_BY_BACKEND = {
    "*": ("triton", ),
}
SHIM_PUBLIC_VERSION = {
    "triton": None,
}

# Local label of every shim. Shared with triton-shim-delivery.yml, whose
# LOCAL_LABEL input defaults to it: the published shim and the pin the backends
# write must be the same string, so both sides read it from here. Bump it
# (`flagtree1`) only to republish a shim whose metadata changed -- an index
# does not let the same file be uploaded twice.
SHIM_LOCAL_LABEL = "flagtree"

_PYPI_KEY_MD5 = "ed98ae2a2ba0429b189537c0d3dbef43"
_TRUTHY = ("1", "on", "yes", "true", "y")

# A PEP 440 release ("0.8.0") followed by whatever marker remains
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


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def get_triton_version() -> str:
    """The Triton line this branch tracks (``triton.__version__``)."""
    return _read_string_assignment(get_repo_root() / "python" / "triton" / "__init__.py", "__version__")


def get_triton_major_minor() -> str:
    release, _ = _split_release(get_triton_version())
    return ".".join(release.split(".")[:2])


def get_flagtree_release() -> str:
    """The FlagTree release, from the environment or the declared default."""
    return _env("FLAGTREE_RELEASE_VERSION") or _read_string_assignment(
        get_repo_root() / "python" / "flagtree" / "_version.py", "__flagtree_version__")


def get_backend() -> str:
    return _env("FLAGTREE_BACKEND")


def get_chip() -> str:
    return _env("FLAGTREE_CHIP")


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
    return hashlib.md5(_env("FLAGTREE_PYPI_KEY").encode()).hexdigest() == _PYPI_KEY_MD5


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
        cleaned = re.sub(r"[^A-Za-z0-9]+", ".", str(part or "").strip().lower()).strip(".")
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
    _public, separator, local = version.partition("+")
    if separator and marker in local.split("."):
        return version
    return version + ("." if separator else "+") + marker


def get_wheel_name() -> str:
    return _env("FLAGTREE_WHEEL_NAME") or DEFAULT_WHEEL_NAME


def compose_flagtree_version(git_commit_hash_fn=None) -> str:
    version = get_flagtree_release()
    backend = get_backend()
    if backend:
        version += "+" + backend + get_chip() + get_triton_major_minor()
    return apply_release_gate(version, git_commit_hash_fn)


def get_flagtree_version(git_commit_hash_fn=None) -> str:
    override = _env("FLAGTREE_WHEEL_VERSION")
    if override:
        return apply_release_gate(override, git_commit_hash_fn)
    return compose_flagtree_version(git_commit_hash_fn)


def get_shim_names(backend=None) -> tuple:
    backend = get_backend() if backend is None else backend
    return tuple(SHIMS_BY_BACKEND.get(backend, SHIMS_BY_BACKEND["*"]))


def get_shim_local_label() -> str:
    return _env("FLAGTREE_SHIM_LOCAL") or SHIM_LOCAL_LABEL


# `<release>+<local>`, already in the form PEP 440 normalises to: digits and
# dots before the `+`, lowercase alphanumerics and dots after it.
_SHIM_VERSION_RE = re.compile(r"^\d+(?:\.\d+)*\+[a-z0-9]+(?:\.[a-z0-9]+)*$")


def validate_shim_version(version: str) -> str:
    """Raise unless ``version`` is a shim version an index will serve verbatim.

    Every ``flagtree`` pins this string exactly, so a version PEP 440 would
    normalise to something else (``3.6`` padded, upper case, an underscore or a
    hyphen folded to a dot) would be published under one name and pinned under
    another, breaking every install. Checked with a regex rather than
    ``packaging`` so this module keeps needing nothing but the standard library.
    """
    if "+" not in version:
        raise ValueError(f"{version!r} has no local label; the shim must not shadow upstream Triton")
    if not _SHIM_VERSION_RE.match(version):
        raise ValueError(f"{version!r} is not a normalised PEP 440 version: expected digits and dots, '+', "
                         "then lowercase alphanumerics and dots, e.g. '3.6.0+flagtree'")
    return version


def compose_shim_version(name: str = "triton") -> str:
    """``<triton version>+flagtree``.

    Deliberately independent of the release, the backend, the chip and the
    commit: one shim per Triton version serves every FlagTree build, and the
    string must equal what was published on the index, so no release gate.
    """
    public = SHIM_PUBLIC_VERSION.get(name) or get_triton_version()
    return f"{public}+{get_shim_local_label()}"


def get_shim_version(name: str = "triton") -> str:
    return _env("FLAGTREE_SHIM_VERSION") or compose_shim_version(name)


SHIMS_ENV = "FLAGTREE_TRITON_SHIMS"


def shims_enabled() -> bool:
    """The one switch for the whole shim feature.

    It decides both whether ``flagtree`` pins the shims and whether
    ``shim_wheel.py`` builds them, so the two can never disagree. Off unless
    ``FLAGTREE_TRITON_SHIMS`` is truthy; the CLIs' ``--triton-shims`` /
    ``--no-triton-shims`` set it for their own process.
    """
    return _env(SHIMS_ENV).lower() in _TRUTHY


def add_shims_argument(parser) -> None:
    """``--triton-shims`` / ``--no-triton-shims``, shared by the CLIs here."""
    import argparse
    parser.add_argument("--triton-shims", action=argparse.BooleanOptionalAction, default=None,
                        help=f"turn the triton shim feature on or off (default: ${SHIMS_ENV})")


def apply_shims_argument(args) -> None:
    if args.triton_shims is not None:
        os.environ[SHIMS_ENV] = "1" if args.triton_shims else "0"


def get_shim_requirements() -> list:
    """``["triton==<shim version>", ...]`` when the switch is on, else ``[]``."""
    if not shims_enabled():
        return []
    return [f"{name}=={get_shim_version(name)}" for name in get_shim_names()]


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Print FlagTree distribution names and versions.")
    add_shims_argument(parser)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--name", action="store_true", help="distribution name of the real wheel")
    group.add_argument("--version", action="store_true", help="version of the real wheel")
    group.add_argument("--shim-version", action="store_true",
                       help="version of the shim, whether or not the switch is on")
    group.add_argument("--shim-requirements", action="store_true",
                       help="one `<name>==<version>` per shim; nothing when the switch is off")
    group.add_argument("--shims-enabled", action="store_true", help="print `true` or `false`")
    group.add_argument("--validate-shim-version", metavar="VERSION",
                       help="exit non-zero unless VERSION is a shim version an index serves verbatim")
    args = parser.parse_args(argv)
    apply_shims_argument(args)
    if args.validate_shim_version:
        try:
            validate_shim_version(args.validate_shim_version)
        except ValueError as error:
            print(f"❌ {error}", file=sys.stderr)
            return 1
        print(f"✅ {args.validate_shim_version}")
        return 0
    if args.name:
        print(get_wheel_name())
    elif args.version:
        print(get_flagtree_version())
    elif args.shim_version:
        print(get_shim_version(get_shim_names()[0]))
    elif args.shim_requirements:
        for requirement in get_shim_requirements():
            print(requirement)
    elif args.shims_enabled:
        print("true" if shims_enabled() else "false")
    else:
        print(f"{get_wheel_name()} {get_flagtree_version()}")
        if shims_enabled():
            for requirement in get_shim_requirements():
                print(f"  shim: {requirement}")
        else:
            print(f"  shims: off (set {SHIMS_ENV}=1 or pass --triton-shims)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
