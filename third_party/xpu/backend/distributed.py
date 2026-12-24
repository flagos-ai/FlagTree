"""Locate host FlagCX files and optional XPU device bitcode."""

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from triton.experimental._flagcx_config import CudaFlagCXBackendAdapter, FlagcxRuntimeConfig as _FlagcxRuntimeConfig


class XpuFlagCXBackendAdapter(CudaFlagCXBackendAdapter):
    distributed_backend_name = "kccl"


backend_adapter = XpuFlagCXBackendAdapter()


def _xpu_cache_dir():
    cache_dir = os.environ.get("FLAGTREE_CACHE_DIR")
    return (Path(cache_dir).expanduser() if cache_dir else Path.home() / ".flagtree") / "xpu"


def find_xshmem_device_lib():
    archive_name = "libxshmem_device.a"
    explicit = os.environ.get("FLAGCX_XSHMEM_DEVICE_LIB")
    if explicit:
        archive = Path(explicit).expanduser()
        if not archive.is_file():
            raise FileNotFoundError(f"FLAGCX_XSHMEM_DEVICE_LIB does not point to an archive: {archive}")
        return archive

    ccl_home = next((Path(os.environ[name]).expanduser()
                     for name in ("FLAGCX_XPU_CCL_HOME", "XCCL_HOME", "BKCL_HOME", "CCL_HOME")
                     if os.environ.get(name)), None)
    cache_dir = _xpu_cache_dir()
    default_sdk = cache_dir / "sdk" / "xccl"
    if ccl_home is None:
        ccl_home = next((sdk for sdk in (default_sdk, Path("/usr/local/xccl")) if sdk.is_dir()), None)
    archive = ccl_home / "lib" / archive_name if ccl_home else cache_dir / "lib" / archive_name
    if not archive.is_file():
        raise FileNotFoundError(f"XPU FlagCX distributed kernels need {archive}. "
                                f"Install the XCCL SDK under {default_sdk} or set FLAGCX_XSHMEM_DEVICE_LIB.")
    return archive


class FlagcxRuntimeConfig(_FlagcxRuntimeConfig):

    def __init__(self, path_order=0):
        self.bitcode_path = None
        self.shared_lib_path = None
        self.include_path = None
        self.host_files_available = False
        self.is_available = False

        if os.environ.get("USE_FLAGCX", "ON").strip().upper() not in ("ON", "1", "TRUE"):
            return

        module_dir = os.environ.get("FLAGCX_MODULE_PATH")
        self.module_path = Path(module_dir).expanduser() if module_dir else None
        wheel_dir = None if os.getenv("FLAGCX_SRC_DIR") else self._get_flagcx_wheel_path()
        cache_dir = _xpu_cache_dir()
        lib_dir = cache_dir / "lib"
        legacy_cache_dir = cache_dir.parent / "flagcx" / "xpu"
        backend_dir = Path(__file__).parent
        source_triton_dir = backend_dir.parent / "python" / "triton"
        triton_dir = source_triton_dir if source_triton_dir.is_dir() else backend_dir.parent.parent
        language_dir = triton_dir / "experimental" / "tle" / "language"

        bundles = [(backend_dir / "lib" / self.bt_name, backend_dir / "lib" / self.shared_name,
                    language_dir / self.include_name)]
        if not os.getenv("FLAGCX_SRC_DIR"):
            bundles.append(self._bundle_at(lib_dir))
            if wheel_dir:
                bundles.append(self._bundle_at(wheel_dir))
            bundles.append(self._bundle_at(legacy_cache_dir))
        self._select_bundle(bundles, path_order, language_dir / "flagcx_wrapper.py")


flagcx_rt_conf = FlagcxRuntimeConfig()

_implicit_context = None


def register_implicit_context(ctx):
    global _implicit_context
    _implicit_context = ctx


def clear_implicit_context():
    global _implicit_context
    if _implicit_context is not None:
        cls = type(_implicit_context)
        cls._init_count = max(0, cls._init_count - 1)
    _implicit_context = None


def get_implicit_context():
    if _implicit_context is None or not _implicit_context.is_lite_mode:
        raise RuntimeError("FLAGTREE_LITE_DIST requires one registered FlagCX distributed context")
    return _implicit_context


class Distributed:
    """Compatibility interface for backends that can link FlagCX device IR."""

    def get_extern_libs(self):
        return ({"libflagcx": str(flagcx_rt_conf.bitcode_path)}
                if flagcx_rt_conf.is_available and flagcx_rt_conf.bitcode_path else {})

    @property
    def is_available(self):
        return flagcx_rt_conf.is_available


def has_flagcx_extern_deps(kernel_ir: str) -> bool:
    return re.search(r"(?m)^\s*declare\b[^\n]*@flagcx[A-Za-z0-9_.$]+\s*\(", kernel_ir) is not None


def link_flagcx_device_ir(kernel_ir: str, bitcode_path: str) -> str:
    """Link XPU FlagCX device bitcode after the LLVM 22 -> 19 downgrade."""
    from triton.backends import llvm19_toolchain

    staged_tool = Path(llvm19_toolchain.get_llvm19_bin_dir("xpu")) / "llvm-link"
    configured_tool = os.environ.get("FLAGCX_XPU_LLVM_LINK")
    xtdk_home = os.environ.get("XTDK_HOME")
    clang_path = os.environ.get("FLAGCX_XPU_CLANG")
    candidates = (staged_tool, Path(xtdk_home) / "bin" / "llvm-link" if xtdk_home else None,
                  Path(clang_path).expanduser().parent / "llvm-link" if clang_path else None,
                  shutil.which("llvm-link-19"))
    tool = configured_tool or next((str(path) for path in candidates if path and Path(path).is_file()), None)
    if not tool or not Path(tool).is_file():
        raise RuntimeError("XPU FlagCX device calls require LLVM 19 llvm-link; "
                           "set FLAGCX_XPU_LLVM_LINK to an LLVM 19 llvm-link executable")
    version = subprocess.run([str(tool), "--version"], capture_output=True, text=True,
                             env=llvm19_toolchain.llvm19_env("xpu"), check=True).stdout
    if not re.search(r"\bversion 19(?:\.|\b)", version):
        raise RuntimeError(f"XPU FlagCX requires llvm-link version 19, got: {version.splitlines()[0]}")
    from triton.experimental._flagcx_config import expected_signatures, validate_link
    validate_link("xpu", flagcx_rt_conf, bitcode_path)
    with tempfile.TemporaryDirectory(prefix="xpu_flagcx_") as directory:
        source = Path(directory) / "kernel.ll"
        linked = Path(directory) / "linked.ll"
        source.write_text(kernel_ir)
        result = subprocess.run([str(tool), "-S", str(source), bitcode_path, "-o",
                                 str(linked)], capture_output=True, text=True, env=llvm19_toolchain.llvm19_env("xpu"))
        if result.returncode:
            raise RuntimeError(f"Failed to link XPU FlagCX device bitcode {bitcode_path}: {result.stderr.strip()}")
        linked_ir = linked.read_text()
        signatures = {
            "flagcxDevCommGetIntraRank": ("i32", ("ptr addrspace(1)", )),
            "flagcxDevCommGetIntraSize": ("i32", ("ptr addrspace(1)", )),
            "flagcxGetIntraPointerC": ("ptr addrspace(1)", ("ptr addrspace(1)", "i64", "i32")),
            "flagcxDevInit": ("void", ("ptr addrspace(1)", "ptr")),
            "flagcxDevSignalAdd": ("void", ("ptr addrspace(1)", "i32", "i32", "i32", "i64", "i32", "i32", "i32")),
            "flagcxDevWaitSignalMeetShadow": ("void", ("ptr addrspace(1)", "i32", "i32", "i32", "i32", "i32")),
        }
        signatures.update((name, (result, args)) for name, result, args in expected_signatures("xpu"))
        symbols = set(re.findall(r"@(flagcx[A-Za-z0-9_.$]+)\s*\(", kernel_ir))
        for symbol in sorted(signatures.keys() & symbols):
            expected_return, expected_params = signatures[symbol]
            definition = re.search(rf"(?m)^define\b([^\n]*)@{re.escape(symbol)}\(", linked_ir)
            if not definition:
                raise RuntimeError(f"XPU FlagCX device bitcode {bitcode_path} does not define {symbol}")
            params = []
            depth = 0
            for char in linked_ir[definition.end():].split("\n", 1)[0]:
                if char == ")" and depth == 0:
                    break
                params.append(char)
                depth += (char == "(") - (char == ")")
            actual = "".join(params).split(",")
            if len(actual) != len(expected_params) or any(
                    not re.match(r"^\s*" + re.escape(ty) + r"(?!\s+addrspace\()(?:\s|$)", param)
                    for param, ty in zip(actual, expected_params)):
                raise RuntimeError(f"XPU FlagCX device bitcode {bitcode_path} has an incompatible {symbol} ABI")
            if not re.search(r"\s" + re.escape(expected_return) + r"\s*$", definition.group(1)):
                raise RuntimeError(f"XPU FlagCX device bitcode {bitcode_path} has an incompatible {symbol} return type")
        return linked_ir
