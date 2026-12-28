# Copyright 2026-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Ascend NPU runtime adapter for FlagCX-backed TLE distributed primitives."""

import functools
import hashlib
import importlib.util
import os
from pathlib import Path

from triton.experimental._flagcx_config import (
    Distributed as _Distributed,
    FlagCXBackendAdapter,
    FlagcxRuntimeConfig as _FlagcxRuntimeConfig,
)

FLAGCX_MEM_CCL = 0
FLAGCX_MEM_SHMEM = 1

_ASCEND_ALLOCATOR_SOURCE = """
#include <flagcx.h>
#include <cstddef>

extern "C" {

void* flagcx_alloc_plug(size_t size, int device, void* stream) {
  (void)device;
  (void)stream;
  void* ptr = nullptr;
  flagcxResult_t err = flagcxMemAlloc(&ptr, size, flagcxMemSHMEM);
  if (err != flagcxSuccess) {
    return nullptr;
  }
  return ptr;
}

void flagcx_free_plug(void* ptr, size_t size, int device, void* stream) {
  (void)size;
  (void)device;
  (void)stream;
  if (ptr != nullptr) {
    flagcxMemFree(ptr, flagcxMemSHMEM);
  }
}

}
"""


class FlagcxRuntimeConfig(_FlagcxRuntimeConfig):
    # The shared artifact cache can hold another backend's device bitcode.
    use_cache = False

    def __init__(self, path_order=0):
        super().__init__(Path(__file__).parent, path_order)


flagcx_rt_conf = FlagcxRuntimeConfig()


def _find_shmem_lib_dirs():
    """Return candidate directories containing libshmem.so for rpath wiring."""
    bases = []
    for env_key in ("SHMEM_HOME", "FLAGTREE_CANNSHMEM_HOME", "SHMEM_HOME_PATH", "ACLSHMEM_HOME"):
        value = os.environ.get(env_key)
        if value:
            bases.append(Path(value).expanduser())
    try:
        spec = importlib.util.find_spec("shmem")
    except (ImportError, ValueError):
        spec = None
    if spec is not None:
        if spec.origin:
            bases.append(Path(spec.origin).resolve().parent)
        elif spec.submodule_search_locations:
            bases.extend(Path(loc) for loc in spec.submodule_search_locations)

    dirs = []
    for base in bases:
        for candidate in (base / "lib", base):
            if (candidate / "libshmem.so").exists():
                dirs.append(str(candidate.resolve()))
    return list(dict.fromkeys(dirs))


class AscendFlagCXBackendAdapter(FlagCXBackendAdapter):
    """PyTorch NPU + HCCL + FlagCX(aclshmem) runtime operations."""

    device_type = "npu"
    distributed_backend_name = "hccl"
    mem_allocator_type = FLAGCX_MEM_SHMEM
    # FlagCX's aclshmem backend initializes the symmetric heap inside
    # flagcxDevCommCreate; ensure DevComm exists before flagcxMemAlloc.
    eager_dev_comm_create = True
    allocator_lib_suffix = "ascend"

    @property
    def device_module(self):
        import torch
        import torch_npu  # noqa: F401
        return torch.npu

    @property
    def allocator_class(self):
        import torch_npu
        return torch_npu.npu.memory.NPUPluggableAllocator

    def prepare_init_env(self):
        # Populate aclshmem bootstrap endpoint from torchrun/ASH defaults when
        # the user did not explicitly set FLAGCX_ASCEND_SHMEM_IP_PORT.
        if not os.environ.get("FLAGCX_ASCEND_SHMEM_IP_PORT"):
            host = os.environ.get("ASH_MASTER_ADDR") or os.environ.get("MASTER_ADDR") or "127.0.0.1"
            port = os.environ.get("ASH_MASTER_PORT") or "8765"
            os.environ["FLAGCX_ASCEND_SHMEM_IP_PORT"] = f"tcp://{host}:{port}"

    def compile_allocator(self, lib_path, include_path, lib_dir):
        from torch.utils.cpp_extension import load_inline

        lib_path = Path(lib_path)
        lib_path.parent.mkdir(parents=True, exist_ok=True)
        extra_ldflags = [
            f"-L{lib_dir}",
            "-lflagcx",
            # Emit DT_RPATH (not DT_RUNPATH) so transitive dependencies such as
            # libflagcx.so -> libshmem.so -> libshmem_utils.so resolve at runtime.
            "-Wl,--disable-new-dtags",
            f"-Wl,-rpath,{lib_dir}",
        ]
        for shmem_dir in _find_shmem_lib_dirs():
            extra_ldflags.extend([
                f"-Wl,-rpath-link,{shmem_dir}",
                f"-Wl,-rpath,{shmem_dir}",
            ])

        with self.compile_allocator_guard():
            load_inline(
                name=lib_path.stem,
                cpp_sources=_ASCEND_ALLOCATOR_SOURCE,
                # This shim only calls the host FlagCX API. No device
                # sources or CUDA/NPU runtime headers are needed.
                with_cuda=False,
                extra_ldflags=extra_ldflags,
                verbose=True,
                is_python_module=False,
                build_directory=str(lib_path.parent),
                extra_include_paths=[str(include_path)],
            )
        return True

    def allocate_dist_tensor(self, shape, *, dtype, device, get_mem_pool_fn):
        import torch
        import torch_npu  # noqa: F401

        pool = get_mem_pool_fn()
        if pool is None:
            raise RuntimeError("Ascend FlagCX symmetric tensor allocation requires a FlagCX SHMEM MemPool; "
                               "ensure libflagcx.so (built with USE_ASCEND=1 USE_SHMEM=1) and g++ are available.")
        with torch.npu.device(device):
            with torch.npu.use_mem_pool(pool):
                tensor = torch.empty(shape, dtype=dtype, device=device)
        tensor._tle_window_pool = pool
        return tensor


def _ascend_arch_family(target_arch: str = "") -> str:
    arch = str(target_arch or "")
    if arch.startswith(("Ascend910_95", "Ascend950")):
        return "c310"
    return "c220"


def get_flagcx_bitcode_path(target_arch: str = ""):
    """Return the discovered FlagCX device bitcode path when FlagCX is enabled."""
    if not flagcx_rt_conf.is_available or not flagcx_rt_conf.bitcode_path:
        return None
    return str(flagcx_rt_conf.bitcode_path)


def get_tle_flagcx_wrapper_path(target_arch: str = ""):
    """Return the MLIR C-interface wrapper bitcode for the active target."""
    if not flagcx_rt_conf.is_available:
        return None
    override = os.environ.get("FLAGTREE_TLE_FLAGCX_WRAPPER")
    if override:
        path = Path(override).expanduser()
        return str(path) if path.is_file() else None
    family = _ascend_arch_family(target_arch)
    path = Path(__file__).resolve().parent / "lib" / f"tle_flagcx_wrapper.{family}.bc"
    return str(path) if path.is_file() else None


@functools.lru_cache(maxsize=64)
def _file_hash(filename: str, identity):
    digest = hashlib.sha256()
    with open(filename, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def bitcode_content_hash(filename) -> str:
    if not filename:
        return ""
    path = Path(filename)
    try:
        stat = path.stat()
    except OSError:
        return ""
    identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    try:
        return _file_hash(str(path), identity)
    except OSError:
        return ""


backend_adapter = AscendFlagCXBackendAdapter()


class Distributed(_Distributed):

    def __init__(self):
        super().__init__(flagcx_rt_conf)
