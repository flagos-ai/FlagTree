"""MThreads FlagCX runtime discovery and device-library linking."""

from contextlib import contextmanager
from pathlib import Path
import json
from triton.experimental._flagcx_config import (
    FlagcxRuntimeConfig as _FlagcxRuntimeConfig,
    extern_libs_hash as extern_libs_hash,
    validate_link,
)


class FlagcxRuntimeConfig(_FlagcxRuntimeConfig):
    module_path_keys = ("FLAGCX_MODULE_PATH", "FLAGCX_PATH")
    use_cache = False
    require_bitcode = False
    allow_compile_only = True

    def __init__(self, path_order=0):
        super().__init__(Path(__file__).parent, path_order)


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
        return bool(flagcx_rt_conf.shared_lib_path and flagcx_rt_conf.include_path)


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
    validate_link("mthreads", flagcx_rt_conf, path, llvm)
    llvm.link_extern_libs(llvm_mod, [path])
    unresolved = sorted(fn.name for fn in llvm_mod.get_functions() if fn.is_declaration() and fn.name in references)
    if unresolved:
        raise RuntimeError(f"FlagCX bitcode {path} is missing device definitions for {', '.join(unresolved)}")
    return True
