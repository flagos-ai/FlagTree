# Copyright 2025-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person, to obtain a copy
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

# Trident: optional third-party frontend, packaged as ``flagtree.trident``.

import os
import runpy
import shutil
from pathlib import Path

# Names of the native build result directories inside the Trident package.
# This mirrors BUILD_ARTIFACT_DIRS of Trident's python/trident_build.py, which
# is authoritative: an enabled build checks the two against each other. The
# copy exists because a disabled build has to clean up the results of an
# earlier enabled one without a Trident checkout being available.
BUILD_ARTIFACT_DIRS = ("core", "ffi", "lib")
# The Trident package inside the FlagTree source tree (the tracked link).
HOST_PACKAGE = Path("python") / "flagtree" / "trident"


def _cmake_build_dir(project_root: Path) -> Path:
    """FlagTree's CMake build directory, as used by setup.py (python/build_helpers.py)."""
    from python.build_helpers import get_base_dir, get_cmake_dir

    # get_cmake_dir() derives the directory from build_helpers.py's own location
    # and honours TRITON_BUILD_DIR; it also creates it.
    del project_root
    return Path(get_cmake_dir())


def _check_host_layout(policy: dict) -> None:
    """Make sure FlagTree and Trident agree on where the build results go.

    Both sides state the layout: Trident's build script is authoritative for
    the build, FlagTree needs it to clean up after a disabled build. A
    mismatch would silently leave results behind, so it is an error.
    """
    trident_dirs = tuple(policy.get("BUILD_ARTIFACT_DIRS", ()))
    if trident_dirs != BUILD_ARTIFACT_DIRS:
        raise RuntimeError(
            f"Trident's build script names the build results {trident_dirs}, FlagTree expects "
            f"{BUILD_ARTIFACT_DIRS}. Update BUILD_ARTIFACT_DIRS in python/setup_tools/trident_setup.py.")
    package_dir = Path(policy["HOST_PYTHON_ROOT"]).joinpath(*policy["HOST_PACKAGE_PREFIX"].split("."))
    if package_dir != HOST_PACKAGE:
        raise RuntimeError(
            f"Trident's build script places the package at '{package_dir}', FlagTree expects "
            f"'{HOST_PACKAGE}'. Update HOST_PACKAGE in python/setup_tools/trident_setup.py.")


class TridentSetup:
    """Trident: manage the optional component build and its packaging.

    Trident's Python sources are not copied into FlagTree. They are reachable
    through the ``python/flagtree/trident`` link, and the native part
    (``core``, ``ffi``, ``lib``) is built by Trident's own CMake project as a
    separate build, driven from FlagTree's CMake. The build policy itself lives
    in the Trident checkout (``python/trident_build.py``).
    """

    # Backends Trident can be built for. It reads FlagTree's backend marker to
    # select its runtime; any other backend is rejected instead of producing a
    # package whose runtime does not match.
    SUPPORTED_BACKENDS = frozenset({"", "nvidia", "hcu"})
    ENV_FLAG = "TRITON_BUILD_TRIDENT"
    ENV_SOURCE_DIR = "TRIDENT_SOURCE_DIR"
    DEFAULT_SOURCE_DIR = Path("third_party") / "Trident"
    BUILD_SCRIPT = Path("python") / "trident_build.py"

    def __init__(self, project_root, *, enabled=None, download=None):
        """``download`` and ``enabled`` are injectable for tests.

        Args:
            project_root: Root of the FlagTree checkout.
            enabled: Force the switch instead of reading ``TRITON_BUILD_TRIDENT``.
            download: Callable used to fetch the registered Trident checkout.
        """
        self.project_root = Path(project_root).resolve()
        self.build_config = None
        self._download = download

        self.enabled = self._env_flag(self.ENV_FLAG, default=False) if enabled is None else enabled
        if not self.enabled:
            return

        if self.backend not in self.SUPPORTED_BACKENDS:
            raise RuntimeError(f"{self.ENV_FLAG} is only supported when FLAGTREE_BACKEND is nvidia or hcu "
                               f"(or unset); got FLAGTREE_BACKEND={self.backend!r}.")

        source_root = self._resolve_source_root()
        self.source_root = source_root
        # A local checkout is authoritative; fetch the registered one only if
        # it is absent.
        if not source_root.exists():
            self._download_trident()
        if not source_root.is_dir():
            raise RuntimeError(
                f"Trident sources are missing at {source_root}. Run the Python package build to download "
                "third-party dependencies, or point TRIDENT_SOURCE_DIR at a Trident checkout.")

        build_script = source_root / self.BUILD_SCRIPT
        if not build_script.is_file():
            # A checkout without the build script predates the FlagTree integration.
            raise RuntimeError(
                f"Trident checkout at {source_root} does not contain {self.BUILD_SCRIPT}. It is too old to be "
                "built as part of FlagTree; update the checkout (or set TRIDENT_SOURCE_DIR to a current one).")

        # The build policy is code from the checkout. A failure in it is a
        # problem of that checkout, so it is reported as such, with the
        # original error attached for diagnosis.
        try:
            policy = runpy.run_path(str(build_script), run_name="_trident_build")
            build_config = policy["create_build_config"](self.project_root, source_root)
            _check_host_layout(policy)
        except Exception as error:
            raise RuntimeError(
                f"Failed to load the Trident build policy {build_script}: {error}. The Trident checkout at "
                f"{source_root} cannot be built as part of FlagTree; update it (or set "
                f"{self.ENV_SOURCE_DIR} to a working checkout).") from error
        self.build_config = build_config
        # The host's CMake build of Trident records where it installed the
        # results in its build directory (TRIDENT_INSTALL_DIR_FILE in
        # cmake/FlagTreeOptions.cmake); the packaging reads it from there.
        self.build_config.set_cmake_build_dir(_cmake_build_dir(self.project_root))

    # ---------------------------------------------------------------- helpers
    @property
    def backend(self) -> str:
        from . import setup_helper

        return setup_helper.configs.flagtree_backend or ""

    @staticmethod
    def _env_flag(name: str, default: bool) -> bool:
        return os.getenv(name, "ON" if default else "OFF").upper() in ("ON", "1", "YES", "TRUE", "Y")

    def _download_trident(self) -> None:
        from . import setup_helper

        if self._download is not None:
            self._download()
            return
        setup_helper.download_flagtree_third_party("Trident", condition=True, required=True)

    def _resolve_source_root(self) -> Path:
        override = os.environ.get(self.ENV_SOURCE_DIR, "").strip()
        if not override:
            source_root = self.project_root / self.DEFAULT_SOURCE_DIR
        else:
            source_root = Path(override)
            if not source_root.is_absolute():
                # Resolve relative to the project, not to the caller's working directory.
                source_root = self.project_root / source_root
            if not source_root.is_dir():
                # Never download a different checkout in place of a bad override.
                raise RuntimeError(f"{self.ENV_SOURCE_DIR} must point to an existing directory: {source_root}")
        return source_root.resolve()

    @staticmethod
    def _remove_path(path: Path) -> None:
        if path.is_symlink() or path.is_file():
            path.unlink(missing_ok=True)
        elif path.is_dir():
            shutil.rmtree(path)

    # ------------------------------------------------------------------ hooks
    def cmake_args(self, build_lib: str) -> list[str]:
        if self.build_config is None:
            return [f"-D{self.ENV_FLAG}=OFF"]
        return self.build_config.cmake_args(build_lib)

    def prepare_build_tree(self, build_lib: str) -> None:
        """Drop everything an earlier build put into the package for Trident.

        A build tree is reused between builds. What an enabled build left in
        it, the sources and the native results, must not end up in a package
        of a later disabled one: the wheel is assembled from the build tree's
        package directory as a whole, not only from what the current build
        added to it.
        """
        if self.build_config is not None:
            self.build_config.prepare_build_tree(build_lib)
            return
        self._remove_path(Path(build_lib) / HOST_PACKAGE.relative_to("python"))
        # An earlier enabled editable build left links to the native results in
        # the source package. They are removed for every kind of build: a wheel
        # build copies the sources and would copy the linked results as sources.
        # Only links are removed: a real directory there is not ours to delete.
        for path in self._source_artifact_links():
            if path.is_symlink():
                path.unlink()

    def _source_artifact_links(self):
        """Locations of links to native results in the source package."""
        return [self.project_root / HOST_PACKAGE / name for name in BUILD_ARTIFACT_DIRS]

    def finalize_build_tree(self, build_lib: str) -> None:
        if self.build_config is not None:
            self.build_config.finalize_build_tree(build_lib)
            return
        self.prepare_build_tree(build_lib)

    def packages(self) -> tuple[str, ...]:
        if self.build_config is None:
            return ()
        return self.build_config.packages()

    def package_dirs(self) -> tuple[tuple[str, str], ...]:
        if self.build_config is None:
            return ()
        return self.build_config.package_dirs()

    def excluded_package_data(self) -> dict[str, list[str]]:
        """Package data of the ``flagtree`` package that must not be shipped.

        The Trident sources sit below ``flagtree`` as a tracked link, and the
        package data mechanism picks up tracked files regardless of which
        packages are listed. Left to itself, a build would therefore ship the
        sources of a checkout whose native part it did not build.

        With Trident disabled the whole directory is left out. With Trident
        enabled the sources are shipped as the ``flagtree.trident`` packages,
        while the build results (``core``, ``ffi``, ``lib``) are added by the
        packaging step, which drops build leftovers; they are excluded here so
        that no second, unfiltered copy gets in.

        The patterns are matched against paths relative to the ``flagtree``
        package directory, like the existing ``"triton": ["spec/*"]`` rule.
        ``dir/*`` covers files at any depth below ``dir``; a bare ``dir`` or
        ``dir/**/*`` does not keep them out.
        """
        if self.build_config is None:
            return {"flagtree": [f"{HOST_PACKAGE.name}/*"]}
        return {"flagtree": [f"{HOST_PACKAGE.name}/{artifact}/*" for artifact in BUILD_ARTIFACT_DIRS]}

    def console_scripts(self) -> list[str]:
        if self.build_config is None:
            return []
        return self.build_config.console_scripts()
