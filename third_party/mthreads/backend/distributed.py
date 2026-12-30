"""MThreads FlagCX runtime discovery and device-library linking.

Self-contained for main (does not require the shared `_flagcx_config` from
HCU FlagCX PR #1441).
"""

from contextlib import contextmanager
from dataclasses import dataclass
from importlib.machinery import PathFinder
from pathlib import Path
import functools
import hashlib
import json
import os
import sys


@dataclass
class FlagcxRuntimeConfig:
    bt_name: str = "libflagcx_device.bc"
    shared_name: str = "libflagcx.so"
    include_name: str = "include"
    flagcx_cache_dir = Path.home() / ".flagtree" / "flagcx"
    # Arch-specific bitcode must not be shared across MUSA builds via cache.
    use_cache: bool = False
    triton_path = Path(__file__).parent.parent.parent

    def _get_flagcx_wheel_path(self):
        spec = PathFinder.find_spec("flagcx", sys.path)
        return Path(spec.origin).parent if spec is not None and spec.origin else None

    def _host_bindings_available(self):
        # Device code can use handles owned by the caller without the Python
        # communication runtime. Importing the wrappers here would also pull
        # torch into backend discovery while Triton is only partly initialized.
        return ((Path(__file__).parent / "flagcx_wrapper.py").is_file()
                and (self.triton_path / "experimental/tle/language/flagcx_wrapper.py").is_file())

    def get_needed_package(self):
        return (self.bt_name, self.shared_name, self.include_name)

    def __init__(self, path_order=0):
        # Disabling distributed support suppresses host bindings and implicit
        # discovery, but still allows a caller-selected device-only library.
        keys = ("USE_FLAGCX", "USE_DIST", "USE_DISTRIBUTED", "USE_TLE_DIST", "USE_TLE_DISTRIBUTED")
        self.enabled = not any(os.environ.get(key, "ON").strip().lower() in ("off", "0", "false") for key in keys)
        module_path = os.environ.get("FLAGCX_MODULE_PATH") or os.environ.get("FLAGCX_PATH")
        self.module_path = Path(module_path) if module_path else None
        self.flagcx_whl_path = self._get_flagcx_wheel_path() if self.enabled else None

        self.bitcode_path = self._select_path(self._get_bitcode_paths(), path_order)
        self.shared_lib_path = None
        self.include_path = None
        if self.enabled:
            self.shared_lib_path = self._select_path(self._get_shared_lib_paths(), path_order)
            self.include_path = self._select_path(self._get_include_paths(), path_order)
        # Host communication needs both wrappers, the shared library and headers.
        self.is_available = bool(self.shared_lib_path and self.include_path and self._host_bindings_available())

    @staticmethod
    def _select_path(paths, path_order):
        return paths[path_order] if paths else None

    def _get_flagcx_package_paths(self, pkg_name):
        return self.flagcx_whl_path / "lib" / pkg_name if self.flagcx_whl_path is not None else None

    def _get_paths(self, key, name, module_relative, installed, *, directory=False):
        # An individual override takes precedence over a build-tree root.
        # Resolving the paths here, rather than exporting them, keeps discovery
        # local to each configuration instance.
        configured = os.environ.get(key)
        if configured is None and self.module_path is not None:
            configured = self.module_path / module_relative
        paths = [configured]
        if self.enabled:
            paths.extend((self._get_flagcx_package_paths(name), installed))
            if self.use_cache:
                paths.append(self.flagcx_cache_dir / name)
        candidates = [Path(p) for p in paths if p]
        return [p for p in candidates if (p.is_dir() if directory else p.is_file())]

    def _get_bitcode_paths(self):
        return self._get_paths("FLAGCX_BITCODE_PATH", self.bt_name,
                               Path("lib") / self.bt_name,
                               Path(__file__).parent / "lib" / self.bt_name)

    def _get_shared_lib_paths(self):
        return self._get_paths("FLAGCX_LIB_PATH", self.shared_name,
                               Path("lib") / self.shared_name, self.triton_path / "_C" / self.shared_name)

    def _get_include_paths(self):
        return self._get_paths("FLAGCX_INCLUDE_PATH", self.include_name, Path(self.include_name),
                               self.triton_path / "experimental" / "tle" / "language" / self.include_name,
                               directory=True)


flagcx_rt_conf = FlagcxRuntimeConfig()


class MusaFlagCXBackendAdapter:
    """MUSA/torch_musa APIs used by FlagCX TLE communication."""

    device_type = "musa"
    distributed_backend_name = "mccl"

    @property
    def window_registration_flags(self):
        # Same-node MUSA peer pointers use asymmetric IPC windows.
        from .flagcx_wrapper import FLAGCX_WIN_ASYMMETRIC

        return FLAGCX_WIN_ASYMMETRIC

    @property
    def allocator_class(self):
        try:
            from torch_musa.core.memory import MUSAPluggableAllocator
            return MUSAPluggableAllocator
        except ImportError:
            from torch_musa.core.memory import CUDAPluggableAllocator
            return CUDAPluggableAllocator

    @property
    def device_module(self):
        import torch
        import torch_musa  # noqa: F401 — registers torch.musa
        if hasattr(torch, "musa"):
            return torch.musa
        return torch.get_device_module(self.device_type)

    @contextmanager
    def compile_allocator_guard(self):
        yield


backend_adapter = MusaFlagCXBackendAdapter()


class Distributed:

    def __init__(self):
        # Key "flagcx" matches flagcxDev* declarations in the device bitcode.
        path = flagcx_rt_conf.bitcode_path
        self.extern_libs = {"flagcx": str(path)} if path else {}

    def get_extern_libs(self):
        return self.extern_libs

    @property
    def is_available(self):
        return flagcx_rt_conf.is_available


def _normalize_musa_arch(arch):
    text = str(arch).split(":")[0].strip().lower()
    if text.startswith("mp_"):
        text = text[3:]
    return text


def link_flagcx(llvm_mod, extern_libs, llvm, arch):
    """Resolve the module's FlagCX device calls and report whether we linked it."""
    references = {
        fn.name
        for fn in llvm_mod.get_functions()
        if fn.is_declaration() and fn.name.startswith("flagcx") and fn.has_uses()
    }
    if not references:
        return False

    path = dict(extern_libs or ()).get("flagcx")
    if not path:
        raise RuntimeError("MUSA kernel requires FlagCX device bitcode. Set FLAGCX_BITCODE_PATH to the MUSA library.")
    manifest = Path(path).resolve().parent / "metadata.json"
    if manifest.is_file():
        metadata = json.loads(manifest.read_text())
        if metadata.get("backend") != "mthreads":
            raise RuntimeError(f"FlagCX bundle is not built for mthreads: {manifest}")
        expected = metadata.get("arch")
        if expected and _normalize_musa_arch(arch) != _normalize_musa_arch(expected):
            raise RuntimeError(f"FlagCX bitcode targets {expected}, but this kernel targets {arch}. "
                               "Rebuild FlagTree with DEVICE_BITCODE_ARCH set to the kernel GPU architecture.")
    llvm.link_extern_libs(llvm_mod, [path])
    unresolved = sorted(fn.name for fn in llvm_mod.get_functions() if fn.is_declaration() and fn.name in references)
    if unresolved:
        raise RuntimeError(f"FlagCX bitcode {path} is missing device definitions for {', '.join(unresolved)}")
    return True


@functools.lru_cache(maxsize=128)
def _file_hash(filename, identity):
    digest = hashlib.sha256()
    with open(filename, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extern_libs_hash(extern_libs):
    result = []
    for name, filename in sorted(extern_libs):
        path = Path(filename).resolve()
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        result.append((name, filename, _file_hash(str(path), identity)))
    return tuple(result)
