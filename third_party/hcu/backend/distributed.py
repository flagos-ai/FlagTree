"""HCU FlagCX runtime discovery and device-library linking."""

import json
from pathlib import Path
from triton.experimental._flagcx_config import (
    CudaFlagCXBackendAdapter,
    extern_libs_hash as extern_libs_hash,
    validate_link,
    Distributed as _Distributed,
    FlagcxRuntimeConfig as _FlagcxRuntimeConfig,
)


class FlagcxRuntimeConfig(_FlagcxRuntimeConfig):
    # Discover preinstalled FlagCX packages through the shared NVIDIA policy.
    # The shared artifact cache does not identify the HCU build configuration.
    use_cache = False

    def __init__(self):
        super().__init__(Path(__file__).parent)


flagcx_rt_conf = FlagcxRuntimeConfig()
backend_adapter = CudaFlagCXBackendAdapter()


class Distributed(_Distributed):

    def __init__(self):
        # HCU matches 'flagcxDev*' declarations using this key, and compile-only
        # linking does not require a host runtime installation.
        super().__init__(flagcx_rt_conf, "flagcx", require_runtime=False)


def link_flagcx(llvm_mod, extern_libs, llvm, hcu, arch):
    """Import FlagCX before scanning its newly introduced DTK dependencies."""
    path = dict(extern_libs or ()).get("flagcx")
    if path and hcu.need_extern_lib(llvm_mod, "flagcx"):
        # Validate the selected library (including explicit extern_libs), only
        # when the kernel actually references FlagCX. Ordinary kernels may use
        # a different GPU from the installed FlagCX build.
        manifest = Path(path).resolve().parent / "metadata.json"
        if manifest.is_file():
            metadata = json.loads(manifest.read_text())
            if metadata.get("backend") != "hcu":
                raise RuntimeError(f"FlagCX bundle is not built for HCU: {manifest}")
            if arch.split(":")[0] != metadata["arch"]:
                raise RuntimeError(f"FlagCX bitcode targets {metadata['arch']}, but this kernel targets {arch}. "
                                   "Rebuild FlagTree with DEVICE_BITCODE_ARCH set to the kernel GPU architecture.")
        validate_link("hcu", flagcx_rt_conf, path, llvm)
        llvm.link_extern_libs(llvm_mod, [path])
