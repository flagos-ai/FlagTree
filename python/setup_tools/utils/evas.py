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
"""EVAS setup hooks for FlagTree builds (Python 3.10-3.14).

Select with FLAGTREE_BACKEND=evas. The backend reuses FlagTree's in-tree Triton,
the common LLVM resolver (LLVM_SYSPATH, a compatible mlir wheel, or the cached
build selected by cmake/llvm-hash.txt), and pinned FLIR sources in third_party/flir.
JIT frontend passes run in libtriton.evas.

These hooks set build defaults, ensure triton/FLAGTREE_BACKEND and FLIR's
license are staged into wheels, and exclude LLVM diagnostic plugins and
unrelated vendor ``triton/spec/`` packages from wheels.
The EVAS release script separately selects Release and strips wheel debug info.

Device compilation and execution require the separately installed SDK. Set
EVAS_SDK_ROOT explicitly; fc-opt and fc-translate must come from the same
installation, found on PATH or in jax_plugins.epu. The SDK's evcc toolchain is
separate from the host LLVM/MLIR used to build FlagTree.
"""

import os
import shutil
import sys
from pathlib import Path


def register_cache(cache, flagtree_backend, check_env, set_llvm_env):
    """Validate supported Python versions and default Proton profiling to OFF.

    Builds support Python 3.10-3.14; release wheels must match the bundled EVAS
    SDK Python runtime ABI. An explicit TRITON_BUILD_PROTON setting takes
    precedence. LLVM and FLIR dependency resolution stays in the common setup
    code.
    """
    if flagtree_backend != "evas":
        return
    if not ((3, 10) <= sys.version_info[:2] <= (3, 14)):
        raise RuntimeError(f"EVAS builds require Python 3.10-3.14; found {sys.version.split()[0]} ({sys.executable}).")
    # setup.py also checks this before resolving Proton's Python dependencies;
    # a CMake option alone would still trigger those downloads and packaging.
    os.environ.setdefault("TRITON_BUILD_PROTON", "OFF")


def _is_spec_package(package: str) -> bool:
    return package == "triton.spec" or package.startswith("triton.spec.")


def overlay_runtime_so(cache, build_py_command=None, **kwargs):
    """Stage FLAGTREE_BACKEND and FLIR's license, and exclude diagnostic plugins and vendor specs.

    Write triton/FLAGTREE_BACKEND directly into build_lib so clean-tree wheel
    builds never lose the marker after egg_info snapshots SOURCES.txt. Read the
    license directly from FLIR to avoid maintaining a separate copy. Remove
    CMake-staged plugins and prevent copying source-tree plugins or other
    backends' triton.spec.* packages into the wheel, including from cached
    package-data lists.
    """
    if build_py_command is None:
        return
    triton_dir = Path(build_py_command.build_lib) / "triton"
    triton_dir.mkdir(parents=True, exist_ok=True)
    (triton_dir / "FLAGTREE_BACKEND").write_text("evas")
    backend_dir = triton_dir / "backends/evas"
    backend_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__).resolve().parents[3] / "third_party/flir/LICENSE", backend_dir / "LICENSE.FLIR")
    # CMake writes plugins directly into build_lib; package-data exclusions
    # also prevent copies from the Python source tree from being staged again.
    for subdir in ("instrumentation", "spec"):
        staged_dir = triton_dir / subdir
        if staged_dir.is_symlink():
            staged_dir.unlink()
        elif staged_dir.is_dir():
            shutil.rmtree(staged_dir)
    # Filter triton.spec.* from both distribution and build_py command so
    # refresh_generated_backend_packages() and build_packages() never stage
    # unrelated vendor specialization modules into EVAS wheels.
    if build_py_command.distribution.packages:
        build_py_command.distribution.packages = [
            pkg for pkg in build_py_command.distribution.packages if not _is_spec_package(pkg)
        ]
    if build_py_command.packages:
        build_py_command.packages = [pkg for pkg in build_py_command.packages if not _is_spec_package(pkg)]
    for mapping in (build_py_command.distribution.package_dir, build_py_command.package_dir):
        if isinstance(mapping, dict):
            for pkg in [k for k in mapping if _is_spec_package(k)]:
                del mapping[pkg]
    exclusions = build_py_command.exclude_package_data.setdefault("triton", [])
    for pattern in ("instrumentation/*", "spec/*", "spec/**/*"):
        if pattern not in exclusions:
            exclusions.append(pattern)
    build_py_command.distribution.exclude_package_data = build_py_command.exclude_package_data
    build_py_command.__dict__.pop("data_files", None)
