import os
import sys
from dataclasses import dataclass
from importlib.machinery import PathFinder
from pathlib import Path

from triton.backends.enflame.gcu_communication import GcuCommunicationRuntime
'''
FlagCX distributed runtime configuration module (Enflame GCU backend).

This module is responsible for:
1. Locating the local FlagCX runtime installation directory;
2. Configuring the FlagCX bitcode and shared library paths required
   by Triton/TLE distributed execution;
3. Providing extern library mappings for compilation/runtime stages.

Expected directory layout:
  ~/.flagtree/flagcx/
      |-- libflagcx_device.bc
      |-- libflagcx.so
      |-- include/
'''

# Keep the module importable even when no FlagCX artifacts are present: the
# runtime config constructor raises, and the caller (TLE communication.py)
# treats that as "distributed disabled".


def flagcx_packages_detector() -> bool:
    from triton.backends.enflame.flagcx_wrapper import (FLAGCXLibrary,  # noqa: F401
                                                        flagcxDevCommRequirements,  # noqa: F401
                                                        flagcxUniqueId,  # noqa: F401
                                                        FLAGCX_WIN_COLL_SYMMETRIC,  # noqa: F401
                                                        )
    return True


@dataclass
class FlagcxRuntimeConfig:
    bt_name: str = 'libflagcx_device.bc'
    shared_name: str = 'libflagcx.so'
    include_name: str = 'include'
    flagcx_cache_dir = Path.home() / ".flagtree" / "flagcx"
    triton_path = Path(__file__).parent.parent.parent
    # Only used to tell an include prefix from a header directory in
    # FLAGCX_INCLUDE_PATH; no system-wide install is consulted at runtime.
    header_name = "flagcx.h"

    # Optional backend runtime used by tle.language.communication. nvidia and
    # iluvatar leave it unset and keep the CUDA/NCCL path there.
    communication_runtime = GcuCommunicationRuntime()

    def _get_flagcx_wheel_path(self):
        spec = PathFinder.find_spec("flagcx", sys.path)
        # A namespace package has no origin; treat it like "not installed".
        return Path(spec.origin).parent if spec is not None and spec.origin else None

    def _is_available(self):
        env_keys = ("USE_FLAGCX", "USE_DIST", "USE_DISTRIBUTED", "USE_TLE_DIST", "USE_TLE_DISTRIBUTED")
        user_action = True
        for key in env_keys:
            user_action = os.environ.get(key) not in ('OFF', '0', 'false')
            if not user_action:
                return False
        try:
            return flagcx_packages_detector()
        except ImportError:
            return False

    def get_needed_package(self):
        return (self.bt_name, self.shared_name, self.include_name)

    def __init__(self, path_order=0):
        self.is_available = self._is_available()
        self.flagcx_whl_path = self._get_flagcx_wheel_path()
        # Keep the module importable when the artifacts are missing; the TLE
        # runtime calls raise_if_unavailable() on first use instead.
        self.load_error = None

        if self.is_available:
            try:
                self._find_flagcx_module_path()
                # The enflame device bitcode is required: TLE distributed
                # kernels call flagcxDev* symbols that only exist in
                # libflagcx_device.bc.
                self.bitcode_path = self._get_bitcode_paths()[path_order]
                self.shared_lib_path = self._get_shared_lib_paths()[path_order]
                self.include_path = self._get_include_paths()[path_order]
            except RuntimeError as exc:
                self.load_error = exc
                self.is_available = False

    def raise_if_unavailable(self):
        """Turn the silently-disabled state into an explicit runtime error.

        Called by tle.language.communication when the distributed API is used
        but FlagCX could not be loaded. Other backends do not publish this
        hook and keep their original silent behaviour.
        """
        if self.is_available:
            return
        if self.load_error is not None:
            raise RuntimeError("TLE distributed API is unavailable because the FlagCX "
                               f"runtime could not be loaded:\n{self.load_error}") from self.load_error
        raise RuntimeError("TLE distributed API is disabled: FlagCX was not detected for the enflame "
                           "backend. Reinstall the flagtree wheel (it ships libflagcx.so, "
                           "libflagcx_device.bc and the headers), or set FLAGCX_INCLUDE_PATH / "
                           "FLAGCX_LIB_PATH / FLAGCX_BITCODE_PATH.")

    def _check_path_available(self, paths, name):
        available_paths = [Path(p) for p in paths if p and Path(p).exists()]
        if len(available_paths) == 0:
            raise RuntimeError(f"\nCannot find available '{name}' file or lib\n"
                               f"If you already have the required '{name}'\n"
                               "please set the corresponding environment variables\n"
                               "(e.g. FLAGCX_BITCODE_PATH, FLAGCX_LIB_PATH, FLAGCX_INCLUDE_PATH)\n"
                               f"or set FLAGCX_MODULE_PATH to the directory containing them\n"
                               f"Searched paths: {paths}\n ")
        return available_paths

    def _find_flagcx_module_path(self):
        module_path = os.environ.get("FLAGCX_MODULE_PATH", None)
        if module_path:
            module_path = Path(module_path)
            os.environ.update({
                "FLAGCX_BITCODE_PATH": str(module_path / self.bt_name), "FLAGCX_LIB_PATH":
                str(module_path / self.shared_name), "FLAGCX_INCLUDE_PATH": str(module_path / self.include_name)
            })

    def _get_flagcx_package_paths(self, pkg_name):
        if self.flagcx_whl_path is None:
            return None
        pkg_path = self.flagcx_whl_path / "lib" / pkg_name
        return pkg_path if pkg_path.exists() else None

    def _get_flagcx_package_top_path(self, name):
        """Path at the flagcx package root (headers are installed there)."""
        if self.flagcx_whl_path is None:
            return None
        pkg_path = self.flagcx_whl_path / name
        return pkg_path if pkg_path.exists() else None

    @staticmethod
    def _env_file_candidate(env_name, file_name):
        """Resolve a FLAGCX_* env value that may name the file or its directory.

        FLAGCX_LIB_PATH=<dir> and FLAGCX_LIB_PATH=<dir>/libflagcx.so are both
        accepted.
        """
        value = os.environ.get(env_name)
        if not value:
            return None
        path = Path(value)
        return path / file_name if path.is_dir() else path

    def _env_include_candidate(self):
        """FLAGCX_INCLUDE_PATH may name the header dir or an install prefix."""
        value = os.environ.get("FLAGCX_INCLUDE_PATH")
        if not value:
            return None
        path = Path(value)
        nested = path / "include"
        if not (path / self.header_name).is_file() \
                and (nested / self.header_name).is_file():
            return nested
        return path

    def _get_bundled_lib_path(self, name):
        """The copy the flagtree wheel ships (same tier as nvidia's triton/_C)."""
        candidate = self.triton_path / "_C" / name
        return candidate if candidate.is_file() else None

    def _get_bundled_bitcode_path(self, name):
        """The copy the flagtree wheel ships under the backend directory."""
        candidate = Path(__file__).parent / "lib" / name
        return candidate if candidate.is_file() else None

    def _get_bitcode_paths(self):
        # Same tiers as nvidia except the order: the flagtree wheel's own copy
        # comes before the cache, and an installed flagcx wheel is only the
        # last resort so a mismatched wheel cannot shadow the bundled bitcode.
        # There is no system-wide /usr fallback.
        paths = (
            self._env_file_candidate("FLAGCX_BITCODE_PATH", self.bt_name),
            self._get_bundled_bitcode_path(self.bt_name),
            self.flagcx_cache_dir / self.bt_name,
            self._get_flagcx_package_paths(self.bt_name),
        )
        return self._check_path_available(paths, self.bt_name)

    def _get_shared_lib_paths(self):
        paths = (
            self._env_file_candidate("FLAGCX_LIB_PATH", self.shared_name),
            self._get_bundled_lib_path(self.shared_name),
            self.flagcx_cache_dir / self.shared_name,
            self._get_flagcx_package_paths(self.shared_name),
        )
        return self._check_path_available(paths, self.shared_name)

    def _get_include_paths(self):
        # The flagtree wheel payload is the normal source; the flagcx wheel
        # layout (<flagcx>/include or <flagcx>/lib/include) is only a fallback.
        paths = (
            self._env_include_candidate(),
            self.triton_path / "experimental" / "tle" / "language" / "include",
            Path(__file__).parent / self.include_name,
            self.flagcx_cache_dir / self.include_name,
            self._get_flagcx_package_top_path(self.include_name),
            self._get_flagcx_package_paths(self.include_name),
        )
        return self._check_path_available(paths, self.include_name)


flagcx_rt_conf = FlagcxRuntimeConfig()


class Distributed:

    def __init__(self):
        self.extern_libs = ({"libflagcx": str(flagcx_rt_conf.bitcode_path)} if flagcx_rt_conf.is_available else {})

    def get_extern_libs(self):
        return self.extern_libs

    @property
    def is_available(self):
        return flagcx_rt_conf.is_available
