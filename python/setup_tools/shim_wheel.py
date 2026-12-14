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
"""Build the metadata-only shim wheels that stand in for upstream Triton.

A shim wheel contains nothing but its ``.dist-info`` (``METADATA``, ``WHEEL``,
``RECORD``). It exists so that ``Requires-Dist: triton==x.y.z`` -- carried by
torch and vLLM -- is satisfied by an installed FlagTree; see
``python/setup_tools/version.py`` for how it is versioned and pinned.

One shim (``triton-3.6.0+flagtree``) serves every backend and every FlagTree
release of a Triton version, and ``.github/workflows/triton-shim-delivery.yml``
publishes it. The backend deliveries only check that it is on the index.

Two properties matter and are kept on purpose:

* It installs no files, so installing, upgrading or uninstalling a shim never
  touches ``site-packages/triton``, and the mixed-install guard
  (``python/triton/_flagtree_install_check.py``) can tell it apart from a real
  owner of that directory.
* It does **not** depend on ``flagtree``. ``flagtree`` depends on it, so pip
  installs the shim first; the reverse order would uninstall upstream Triton
  *after* FlagTree had written its files, deleting them.

The archive is written directly with ``zipfile``: no build backend, no network,
and a fixed timestamp so the same inputs always give the same bytes.

Without an explicit ``--version`` it follows the same switch as the pin
(``FLAGTREE_TRITON_SHIMS``, or ``--triton-shims`` / ``--no-triton-shims``) and
builds nothing while the switch is off.

Usage::

    python3 python/setup_tools/shim_wheel.py -d DIR --name triton --version 3.6.0+flagtree
    FLAGTREE_TRITON_SHIMS=1 python3 python/setup_tools/shim_wheel.py -d ~/dist-flagtree
"""

import base64
import hashlib
import importlib.util
import re
import sys
import zipfile
from pathlib import Path

_ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)


def _load_version_module():
    # Loaded by path: `python.setup_tools` cannot be imported without running
    # setup_helper's module-level downloads.
    path = Path(__file__).resolve().with_name("version.py")
    spec = importlib.util.spec_from_file_location("flagtree_setup_version", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _normalize_name(name: str) -> str:
    """Escape a project name for a wheel filename (PEP 427 / PEP 503)."""
    return re.sub(r"[-_.]+", "_", name).lower()


def _record_hash(data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return "sha256=" + digest.decode("ascii")


def shim_files(name: str, version: str, flagtree_requirement: str = "") -> dict:
    """The ``.dist-info`` members of a shim wheel, keyed by archive path."""
    dist_info = f"{_normalize_name(name)}-{version}.dist-info"
    provided_by = f" by {flagtree_requirement}" if flagtree_requirement else " by FlagTree"
    metadata = "\n".join([
        "Metadata-Version: 2.1",
        f"Name: {name}",
        f"Version: {version}",
        f"Summary: Placeholder: the '{name}' import package is provided{provided_by}.",
        "Home-page: https://github.com/flagos-ai/FlagTree/",
        "Author: FlagOS",
        "License: MIT",
        "Keywords: flagtree-shim",
        "Description-Content-Type: text/plain",
        "",
        f"This wheel installs no files. It records that the `{name}` distribution is",
        "satisfied by FlagTree, which installs the `triton` package itself, so that",
        f"`Requires-Dist: {name}==...` in torch or vLLM does not pull upstream Triton in",
        "on top of it. Do not install it on its own.",
        "",
    ])
    wheel = "\n".join([
        "Wheel-Version: 1.0",
        "Generator: flagtree-shim-wheel",
        "Root-Is-Purelib: true",
        "Tag: py3-none-any",
        "",
    ])
    files = {
        f"{dist_info}/METADATA": metadata.encode("utf-8"),
        f"{dist_info}/WHEEL": wheel.encode("utf-8"),
    }
    record_lines = [f"{path},{_record_hash(data)},{len(data)}" for path, data in files.items()]
    record_lines.append(f"{dist_info}/RECORD,,")
    files[f"{dist_info}/RECORD"] = ("\n".join(record_lines) + "\n").encode("utf-8")
    return files


def shim_filename(name: str, version: str) -> str:
    return f"{_normalize_name(name)}-{version}-py3-none-any.whl"


def read_metadata(wheel) -> str:
    """The ``METADATA`` of any wheel, to compare a rebuild with what is published."""
    with zipfile.ZipFile(wheel) as archive:
        entry = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        return archive.read(entry).decode("utf-8")


def build_shim(name: str, version: str, out_dir, flagtree_requirement: str = "") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / shim_filename(name, version)
    tmp = target.with_name(target.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, data in shim_files(name, version, flagtree_requirement).items():
            info = zipfile.ZipInfo(path, date_time=_ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)
    tmp.replace(target)
    return target


def main(argv=None) -> int:
    import argparse

    version_mod = _load_version_module()
    parser = argparse.ArgumentParser(description="Build FlagTree's metadata-only shim wheels.")
    parser.add_argument("-d", "--dist-dir", help="directory to write the wheels to")
    parser.add_argument("--name", help="build only this shim (default: every shim for FLAGTREE_BACKEND)")
    parser.add_argument("--version", help="shim version; implies --triton-shims (default: composed by version.py)")
    parser.add_argument("--print-metadata", metavar="WHEEL",
                        help="print the METADATA of WHEEL and exit, to compare a rebuild with what is published")
    version_mod.add_shims_argument(parser)
    args = parser.parse_args(argv)
    version_mod.apply_shims_argument(args)

    if args.print_metadata:
        print(read_metadata(args.print_metadata), end="")
        return 0
    if not args.dist_dir:
        parser.error("-d/--dist-dir is required when building")

    # Same switch as the pin in setup.py, so a build next to a wheel happens
    # exactly when that wheel depends on a shim. Naming a version is an
    # unambiguous request for one, so it turns the switch on by itself -- that
    # is how triton-shim-delivery.yml publishes the shared shim.
    if not (args.version or version_mod.shims_enabled()):
        print(f"triton shims are off ({version_mod.SHIMS_ENV}); nothing to build", file=sys.stderr)
        return 0
    if args.version:
        try:
            version_mod.validate_shim_version(args.version)
        except ValueError as error:
            print(f"❌ {error}", file=sys.stderr)
            return 1
    names = [args.name] if args.name else list(version_mod.get_shim_names())
    # One shim serves every release and backend, so only a shim built next to a
    # specific wheel can name the distribution that provides the package.
    flagtree_requirement = ("" if args.version else
                            f"{version_mod.get_wheel_name()}=={version_mod.get_flagtree_version()}")
    for name in names:
        version = args.version or version_mod.get_shim_version(name)
        print(build_shim(name, version, args.dist_dir, flagtree_requirement))
    return 0


if __name__ == "__main__":
    sys.exit(main())
