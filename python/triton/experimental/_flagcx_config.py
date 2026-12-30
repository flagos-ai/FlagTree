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
"""Shared FlagCX discovery and backend interfaces.

Configuration discovery only inspects files. It does not import PyTorch, load
the host library, or initialize a device. Device-library linking stays in each
compiler backend.
"""

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import re
import shutil
import subprocess
from importlib.machinery import PathFinder
import os
from pathlib import Path
import sys


class FlagcxRuntimeConfig:
    bt_name = "libflagcx_device.bc"
    shared_name = "libflagcx.so"
    include_name = "include"
    require_bitcode = True
    allow_compile_only = False
    use_wheel = True
    module_path_keys = ("FLAGCX_MODULE_PATH", )
    override_keys = ("FLAGCX_BITCODE_PATH", "FLAGCX_LIB_PATH", "FLAGCX_INCLUDE_PATH")

    def __init__(self, backend_dir, path_order=0, *, require_wheel=False):
        self.backend_dir = Path(backend_dir)
        # Keep the installed package path even when backend_dir is a symlink.
        self.triton_path = self.backend_dir.parent.parent
        self.bitcode_path = None
        self.shared_lib_path = None
        self.include_path = None
        self.flagcx_whl_path = None
        self.is_available = False
        self.host_files_available = False
        keys = ("USE_FLAGCX", "USE_DIST", "USE_DISTRIBUTED", "USE_TLE_DIST", "USE_TLE_DISTRIBUTED")
        self.enabled = not any(os.environ.get(key, "ON").strip().lower() in ("off", "0", "false") for key in keys)
        if not self.enabled:
            return

        module = next((os.environ[key] for key in self.module_path_keys if os.environ.get(key)), None)
        self.module_path = Path(module).expanduser() if module else None
        local = bool(os.environ.get("FLAGCX_SRC_DIR"))
        explicit = any(os.environ.get(key) for key in self.override_keys)
        if self.use_wheel and not (self.module_path or local or explicit):
            self.flagcx_whl_path = self._get_flagcx_wheel_path()
        if require_wheel and not (self.flagcx_whl_path or self.module_path or local or explicit):
            return

        language = self.triton_path / "experimental" / "tle" / "language"
        installed = (self.backend_dir / "lib" / self.bt_name, self.triton_path / "_C" / self.shared_name,
                     language / self.include_name)
        # Build caches are backend/revision-specific. The old flat ~/.flagtree/flagcx
        # may belong to another build. Only use external bundles by explicit path.
        bundles = [installed]
        if self.flagcx_whl_path:
            bundles = [self._bundle_at(self.flagcx_whl_path)]
        self._select_bundle(bundles, path_order, self.backend_dir / "flagcx_wrapper.py")

    def _bundle_at(self, root):
        lib = root / "lib" if (root / "lib").is_dir() else root
        inc = root / self.include_name
        return lib / self.bt_name, lib / self.shared_name, inc if inc.is_dir() else lib / self.include_name

    def _select_bundle(self, bundles, path_order, wrapper):
        # Resolve a whole installation. A single override may still use its
        # siblings, but never borrow missing components from another install.
        overrides = {}
        for i, key in enumerate(self.override_keys):
            if value := os.environ.get(key):
                path = Path(value).expanduser()
                if i == 1 and path.is_dir():
                    path /= self.shared_name
                if not (path.is_dir() if i == 2 else path.is_file()):
                    raise FileNotFoundError(f"{key} points to a missing FlagCX artifact: {path}")
                overrides[i] = path
        if self.module_path or overrides:
            root = self.module_path or next(iter(overrides.values())).parent
            if not self.module_path and root.name == "lib":
                root = root.parent
            paths = list(self._bundle_at(root))
            for idx, path in overrides.items():
                paths[idx] = path
            bundles = [paths]

        candidates = [
            tuple(p.resolve() if (p.is_dir() if i == 2 else p.is_file()) else None
                  for i, p in enumerate(paths))
            for paths in bundles
        ]
        complete = [paths for paths in candidates if paths[1] and paths[2] and (paths[0] or not self.require_bitcode)]
        if self.module_path and not complete:
            # A device-only prefix can provide bitcode and matching headers
            # without enabling the host runtime or falling back to a wheel.
            bitcode, _, headers = candidates[0]
            if not (self.allow_compile_only and bitcode and headers):
                missing = [str(p) for p, found in zip(bundles[0], candidates[0]) if not found]
                raise RuntimeError(f"Incomplete FlagCX bundle at {self.module_path}, missing {', '.join(missing)}")
        selected = complete or [paths for paths in candidates if any(paths)]
        if not 0 <= path_order < len(selected):
            return
        self.bitcode_path, self.shared_lib_path, self.include_path = selected[path_order]
        self.wrapper_path = wrapper
        self.host_files_available = bool(self.shared_lib_path and self.include_path and wrapper.is_file())
        self.is_available = bool(complete) and self.host_files_available

    def _get_flagcx_wheel_path(self):
        spec = PathFinder.find_spec("flagcx", sys.path)
        return Path(spec.origin).parent if spec is not None and spec.origin else None

    def get_needed_package(self):
        return (self.bt_name, self.shared_name, self.include_name)


def expected_signatures(backend, *, referenced=()):
    ptr = "ptr addrspace(1)" if backend in ("iluvatar", "xpu") else "ptr"
    yield "flagcxGetIntraPointerWithAccessC", ptr, (ptr, "i64", "i32", "i32")
    for kind in ("IntraRank", "IntraSize"):
        yield f"flagcxDevCommGet{kind}", "i32", (ptr, )
    for kind in ("Arrive", "Wait", "Sync"):
        if backend in ("iluvatar", "xpu"):
            yield f"flagcxIntraBarrier{kind}S", "void", (ptr, "i32", "i32", "i1", "i32")
        else:
            yield f"flagcxDevBarrier{kind}", "void", (ptr, ) + ("i32", ) * 6
    if backend in ("nvidia", "mthreads", "hcu"):
        yield "flagcxDevCommGetRank", "i32", (ptr, )
        for kind in ("Put", "Get"):
            yield f"flagcxDev{kind}", "void", (ptr, ptr, "i64", ptr, "i64", "i64") + ("i32", ) * 6
    if backend == "xpu":
        # New kernels use WithAccessC. Only legacy callers require the old entry point.
        if "flagcxGetIntraPointerC" in referenced:
            yield "flagcxGetIntraPointerC", ptr, (ptr, "i64", "i32")
        yield "flagcxDevInit", "void", (ptr, "ptr")
    if backend != "iluvatar":
        yield "flagcxDevSignalInc", "void", (ptr, ) + ("i32", ) * 6
        yield "flagcxDevSignalAdd", "void", (ptr, "i32", "i32", "i32", "i64", "i32", "i32", "i32")
        yield "flagcxDevWaitSignalMeetShadow", "void", (ptr, ) + ("i32", ) * 5
        for kind in ("Signal", "Counter"):
            yield f"flagcxDevWait{kind}", "void", (ptr, "i32", "i64", "i32", "i32", "i32", "i32")


def _signature(result, args, pointer="ptr"):
    # MUSA LLVM 14 prints the generic void* ABI as i8*. Only substitute
    # complete generic pointer types, never address spaces or pointer layers.
    def spelling(ty):
        return pointer if ty == "ptr" else ty

    return f"{spelling(result)} ({', '.join(map(spelling, args))})"


def _check_signatures(backend, types, symbols=None):
    for symbol, result, args in expected_signatures(backend, referenced=symbols or ()):
        if symbols is not None and symbol not in symbols:
            continue
        actual = types.get(symbol)
        if actual is None:
            raise ValueError(f"missing FlagCX definition for {symbol}")
        expected = _signature(result, args)
        if actual == expected or (backend == "mthreads" and actual == _signature(result, args, "i8*")):
            continue
        raise ValueError(f"incompatible definition for {symbol}, expected {expected}, got {actual}")


def check_definitions(ir, backend, symbols=None):
    """Read external FlagCX definitions once, using the linker's function type spelling."""
    scalar = r"(?:ptr|void|i\d+)(?: addrspace\(\d+\)|\*)*"
    params = r"((?:[^()\n]|\([^()\n]*\))*)"
    pattern = rf"^define\b([^@\n]*?) ({scalar}) @(flagcx[\w.$]+)\({params}\) [^\n]*\{{"
    types = {}
    for prefix, result, symbol, arguments in re.findall(pattern, ir, re.M):
        if re.search(r"\b(?:internal|private|available_externally)\b", prefix):
            continue
        args = []
        # Ignore commas inside LLVM parameter attributes such as range(i32 0, 3).
        for param in re.split(r",(?![^()]*\))", arguments):
            match = re.match(rf"{scalar}(?=\s|$)", param.strip())
            args.append(match[0] if match else "?")
        types[symbol] = _signature(result, args)
    _check_signatures(backend, types, symbols)


def check_enums(header):
    # Different releases used the same IR ABI number with different values.
    expected = {
        f"FLAGCX_MEMORY_ORDER_{name}": i
        for i, name in enumerate(("WEAK", "RELAXED", "ACQUIRE", "RELEASE", "ACQ_REL"))
    }
    expected.update({f"flagcxDevPeerAccess{name}": i for i, name in enumerate(("ReadWrite", "WriteOnly", "ReadOnly"))})
    values = dict(re.findall(r"^\s*(\w+)\s*=\s*(\d+)\s*,", header, re.M))
    for name, number in expected.items():
        if values.get(name) != str(number):
            raise ValueError(f"expected {name}={number}, got {values.get(name, 'missing')}")


def _identity(path):
    stat = path.stat()
    return path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=128)
def _file_hash(identity):
    digest = hashlib.sha256()
    with identity[0].open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_hash(path):
    """Invalidate the digest when bitcode is rebuilt at the same path."""
    return _file_hash(_identity(Path(path).resolve()))


def extern_libs_hash(extern_libs):
    return tuple((name, filename, file_hash(filename)) for name, filename in sorted(extern_libs))


@lru_cache(maxsize=16)
def _validate_bundle(backend, bitcode, header, tool, check_device, read_types):
    check_enums(header[0].read_text())
    if backend == "xpu" and not check_device:
        # The XPU LLVM 19 linker validates the definitions in its linked IR.
        return
    if read_types:
        _check_signatures(backend, read_types(str(bitcode[0])))
        return
    if not tool:
        raise ValueError("set FLAGCX_LLVM_DIS to the backend's llvm-dis")
    try:
        ir = subprocess.check_output([tool, str(bitcode[0]), "-o", "-"], text=True, stderr=subprocess.PIPE)
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        raise RuntimeError(f"{tool} failed to read {backend} bitcode {bitcode[0]}: {detail.strip()}. "
                           "Set FLAGCX_LLVM_DIS to the llvm-dis supplied by the matching SDK.") from exc
    check_definitions(ir, backend)


def validate_bundle(backend, bitcode, include, *, check_device=False, read_types=None):
    """Validate only on a FlagCX link. Do not load torch or a device at import time."""
    path = Path(bitcode).resolve()
    include = Path(include) if include else path.parent.parent / "include"
    header = include / "flagcx_device_enums.h"
    tool = os.getenv("FLAGCX_LLVM_DIS")
    if not tool and os.getenv("LLVM_SYSPATH"):
        tool = shutil.which(str(Path(os.environ["LLVM_SYSPATH"]) / "bin/llvm-dis"))
    try:
        _validate_bundle(backend, _identity(path), _identity(header), tool or shutil.which("llvm-dis"), check_device,
                         read_types)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Incompatible FlagCX bundle for {backend} ({path}, {header}): {exc}. "
                           "Rebuild from compatible FLAGCX_SRC_DIR or select a matching FLAGCX_MODULE_PATH.") from exc


def validate_link(backend, config, path, llvm=None):
    selected = config.bitcode_path and Path(path).resolve() == config.bitcode_path
    include = config.include_path if selected else None
    if selected and config.is_available:
        root = config.module_path or getattr(config, "flagcx_whl_path", None)
        if root:
            api = root / "api.py"
            if not api.is_file():
                api = root / "flagcx_wrapper.py"
            if api.is_file() and file_hash(api) != file_hash(config.wrapper_path):
                raise RuntimeError(f"FlagCX Python wrapper {config.wrapper_path} does not match {api}. "
                                   "Rebuild FlagTree with the selected FlagCX installation.")
    validate_bundle(backend, path, include, read_types=getattr(llvm, "get_defined_function_types", None))


class FlagCXBackendAdapter:
    """Runtime operations supplied by a backend, imported only when needed."""

    @property
    def device_type(self):
        raise NotImplementedError

    @property
    def distributed_backend_name(self):
        raise NotImplementedError

    @property
    def allocator_class(self):
        raise NotImplementedError

    @property
    def device_module(self):
        import torch
        return torch.get_device_module(self.device_type)

    @contextmanager
    def compile_allocator_guard(self):
        """Override for temporary backend build setup, restoring it on exit."""
        yield


class CudaFlagCXBackendAdapter(FlagCXBackendAdapter):
    """CUDA-compatible PyTorch APIs used by NVIDIA, HIP and CoreX."""

    device_type = "cuda"
    distributed_backend_name = "nccl"

    @property
    def allocator_class(self):
        from torch.cuda.memory import CUDAPluggableAllocator
        return CUDAPluggableAllocator


class Distributed:
    """Map discovered device bitcode to a backend's external-library key."""

    def __init__(self, config, library_key="libflagcx", *, require_runtime=True):
        self.config = config
        self.library_key = library_key
        self.require_runtime = require_runtime

    @property
    def extern_libs(self):
        config = self.config
        if config.enabled and config.bitcode_path and (config.is_available or not self.require_runtime):
            return {self.library_key: str(config.bitcode_path)}
        return {}

    def get_extern_libs(self):
        return self.extern_libs

    @property
    def is_available(self):
        return self.config.is_available
