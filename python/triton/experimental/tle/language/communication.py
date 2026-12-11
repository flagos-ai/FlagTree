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

import importlib
import os
from contextlib import contextmanager

from triton._flagtree_backend import FLAGTREE_BACKEND

device_type = "cuda"
_is_xpu = FLAGTREE_BACKEND == "xpu"
_allocator = None
_allocator_wrapper = None
_mem_pool = None
_flagcx_allocator_failed_to_compile = False
_init_communicator_ = False
# The first buffer registered through a communicator fixes the
# synchronization-slot layout; later buffers share the same dev_comm.
_dev_comm_config = None
_runtime = None
FLAGCX_LIB_PATH = ""
FLAGCX_INCLUDE_PATH = ""


# Optional per-backend adapter (MUSA). NVIDIA/Iluvatar on main only export
# flagcx_rt_conf; fall back to CUDA/NCCL defaults for those backends.
class _CudaFlagCXBackendAdapter:
    device_type = "cuda"
    distributed_backend_name = "nccl"

    @property
    def allocator_class(self):
        from torch.cuda.memory import CUDAPluggableAllocator
        return CUDAPluggableAllocator

    @property
    def device_module(self):
        import torch
        return torch.cuda

    @property
    def window_registration_flags(self):
        # PPU exports window_flags to select its asymmetric IPC window.
        # Other backends keep the symmetric default.
        from .flagcx_wrapper import FLAGCX_WIN_COLL_SYMMETRIC
        return getattr(flagcx_rt_conf, "window_flags", FLAGCX_WIN_COLL_SYMMETRIC)

    @contextmanager
    def compile_allocator_guard(self):
        yield


try:
    _backend = importlib.import_module(f"triton.backends.{FLAGTREE_BACKEND or 'nvidia'}.distributed")
    flagcx_rt_conf = _backend.flagcx_rt_conf
    _runtime = getattr(flagcx_rt_conf, "communication_runtime", None)
    if _runtime is not None:
        device_type = _runtime.name
    else:
        backend_adapter = getattr(_backend, "backend_adapter", None) or _CudaFlagCXBackendAdapter()
        device_type = backend_adapter.device_type
    enabled = flagcx_rt_conf.is_available
except Exception:
    enabled = False
    backend_adapter = _CudaFlagCXBackendAdapter()

if enabled:
    from .flagcx_wrapper import (
        FLAGCXLibrary,
        flagcxDevCommRequirements,
        flagcxUniqueId,  # noqa: F401
        FLAGCX_WIN_COLL_SYMMETRIC,
    )
    import tempfile
    import torch
    import torch.distributed as dist

    FLAGCX_LIB_PATH = str(flagcx_rt_conf.shared_lib_path.parent)
    FLAGCX_INCLUDE_PATH = str(flagcx_rt_conf.include_path)

    def _default_torch_dist_backend():
        """ProcessGroup backend for the bootstrap (unique-id broadcast only)."""
        if _runtime is not None:
            return _runtime.dist_backend()
        return backend_adapter.distributed_backend_name

    def _set_device(local_rank):
        if _runtime is not None:
            return _runtime.set_device(local_rank)
        backend_adapter.device_module.set_device(local_rank)
        return local_rank

    def _libflagcx_path():
        return flagcx_rt_conf.shared_lib_path

    def _cleanup_flagcx_mem_pool():
        global _mem_pool
        _mem_pool = None

    def _cleanup_flagcx_allocator_wrapper():
        global _allocator_wrapper
        _allocator_wrapper = None

    import atexit
    atexit.register(_cleanup_flagcx_mem_pool)
    atexit.register(_cleanup_flagcx_allocator_wrapper)
    flagcx = FLAGCXLibrary(so_file=_libflagcx_path())
    comm = None
    rank = None
    dev_comm = None
    dev_comm_dptr = None
    _dist_resources = []

    flagcx_allocator_source = """
    #include <flagcx.h>
    extern "C" {

    void* flagcx_alloc_plug(size_t size, int device, void* stream) {
    void* ptr = nullptr;
    flagcxResult_t err = flagcxMemAlloc(&ptr, size%(allocator_arg)s);
    if (err != flagcxSuccess) {
        return nullptr;
    }
    return ptr;
    }

    void flagcx_free_plug(void* ptr, size_t size, int device, void* stream) {
    if (ptr != nullptr) {
        flagcxMemFree(ptr%(allocator_arg)s);
    }
    }

    }
    """ % {"allocator_arg": ", flagcxMemSHMEM" if _is_xpu else ""}


def compile_flagcx_allocator():
    # pylint: disable=possibly-used-before-assignment
    global _allocator, _allocator_wrapper, _flagcx_allocator_failed_to_compile

    try:
        out_dir = tempfile.gettempdir()
        if _is_xpu:
            out_dir = os.path.join(out_dir, "flagcx_xpu")
            os.makedirs(out_dir, exist_ok=True)
        # The GCU shim calls a different FlagCX allocation API and links TOPS.
        lib_name = f"flagcx_allocator_{_runtime.name}" if _runtime is not None else "flagcx_allocator"
        lib_path = os.path.join(out_dir, f"{lib_name}.so")

        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if local_rank == 0 and not os.path.isfile(lib_path):
            print(
                f"[INFO] FlagCX allocator not found, compiling: {lib_path}",
                flush=True,
            )

            if _runtime is not None:
                _runtime.compile_allocator(lib_path, FLAGCX_INCLUDE_PATH, FLAGCX_LIB_PATH)
            else:
                from torch.utils.cpp_extension import load_inline

                with backend_adapter.compile_allocator_guard():
                    load_inline(
                        name=lib_name,
                        cpp_sources=flagcx_allocator_source,
                        # This shim only calls the host FlagCX API. No device
                        # sources or CUDA/HIP runtime headers are needed.
                        with_cuda=False,
                        extra_ldflags=[
                            f"-L{FLAGCX_LIB_PATH}",
                            "-lflagcx",
                            f"-Wl,-rpath,{FLAGCX_LIB_PATH}",
                        ],
                        verbose=True,
                        is_python_module=False,
                        build_directory=out_dir,
                        extra_include_paths=[FLAGCX_INCLUDE_PATH],
                    )
        else:
            print(
                f"[INFO] Using cached FlagCX allocator: {lib_path}",
                flush=True,
            )

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

        if not os.path.isfile(lib_path):
            raise FileNotFoundError(f"FlagCX allocator library not found after compilation: {lib_path}")

        pluggable_allocator = _runtime.pluggable_allocator if _runtime is not None else backend_adapter.allocator_class
        _allocator_wrapper = pluggable_allocator(lib_path, "flagcx_alloc_plug", "flagcx_free_plug")

        _allocator = _allocator_wrapper.allocator()

    except Exception as e:
        _flagcx_allocator_failed_to_compile = True
        print(
            f"[WARNING] Failed to load FlagCX memory allocator: {e}",
            flush=True,
        )


def get_mem_pool(*, backend=None):
    """Return a cached PyTorch MemPool backed by flagcxMemAlloc."""
    global _mem_pool, _flagcx_allocator_failed_to_compile
    init_communicator(backend=backend)
    if enabled and _mem_pool is None and not _flagcx_allocator_failed_to_compile:
        compile_flagcx_allocator()
        if _allocator is not None:
            if _runtime is not None:
                _mem_pool = _runtime.make_mem_pool(_allocator)
            else:
                _mem_pool = backend_adapter.device_module.MemPool(_allocator)
    return _mem_pool


def allocate_dist_tensor(shape, *, dtype, device):
    """Allocate a tensor at the base of a CUDA allocation for FlagCX IPC."""
    if not enabled:
        raise RuntimeError("FlagCX/TLE is unavailable")
    shape = (shape, ) if isinstance(shape, int) else tuple(shape)
    if not shape or any(size <= 0 for size in shape):
        raise ValueError(f"symmetric tensor shape must be positive, got {shape}")

    import torch

    init_communicator()
    # CUDA IPC maps the allocation base. An exclusive pool keeps the tensor
    # at offset zero, even when the default allocator has partially used blocks.
    with torch.cuda.device(device):
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool):
            tensor = torch.empty(shape, dtype=dtype, device=device)
    tensor._tle_window_pool = pool
    return tensor


def cleanup_communicator():
    global comm, dev_comm, dev_comm_dptr, _init_communicator_, _dev_comm_config
    if not enabled or not _init_communicator_:
        return

    device_module = _runtime.device_module() if _runtime is not None else backend_adapter.device_module
    device_module.synchronize()
    dist.barrier()
    for win, dev_mem, buf_tensor in _dist_resources:
        flagcx.flagcxDevMemFreeDevicePtr(dev_mem)
    if dev_comm_dptr is not None:
        flagcx.flagcxDevCommFreeDevicePtr(dev_comm)
    for win, dev_mem, buf_tensor in _dist_resources:
        flagcx.flagcxDevMemDestroy(comm, dev_mem)
    if dev_comm is not None:
        flagcx.flagcxDevCommDestroy(comm, dev_comm)
    if not _is_xpu:
        for win, dev_mem, buf_tensor in _dist_resources:
            flagcx.flagcxCommWindowDeregister(comm, win)
    flagcx.flagcxCommDestroy(comm)
    _dist_resources.clear()
    comm = None
    dev_comm = None
    dev_comm_dptr = None
    _dev_comm_config = None
    _init_communicator_ = False

    dist.destroy_process_group()
    print(f"[Rank {rank}] Done")


def init_communicator(*, backend=None):
    global comm, rank, dev_comm, _init_communicator_, _dev_comm_config
    if not enabled or _init_communicator_:
        return
    # Backends may defer environment setup until the communicator is created
    # (PPU does), keeping compile-only imports free of runtime side effects.
    apply_env = getattr(flagcx_rt_conf, "apply_runtime_env", None)
    if apply_env is not None:
        apply_env()
    dist.init_process_group(backend=backend if backend is not None else _default_torch_dist_backend())
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device_index = _set_device(local_rank)

    print(f"[Rank {rank}] Starting (world_size={world_size}, device={device_index})")

    # Create unique ID on rank 0 and broadcast. GCU keeps this on the host:
    # the composite cpu:gloo backend carries the 256-byte payload.
    if rank == 0:
        unique_id = flagcx.flagcxGetUniqueId()
        id_bytes = bytes(unique_id.internal)
    else:
        id_bytes = b"\x00" * 256

    # Broadcast unique_id bytes via torch distributed
    if _runtime is not None:
        id_tensor = _runtime.prepare_uid_tensor(id_bytes)
    else:
        id_tensor = torch.frombuffer(bytearray(id_bytes), dtype=torch.uint8).to(device=f"{device_type}:{device_index}")
    dist.broadcast(id_tensor, src=0)
    id_bytes = id_tensor.cpu().numpy().tobytes()

    if rank != 0:
        unique_id = flagcx.unique_id_from_bytes(id_bytes)

    # Init FlagCX communicator
    comm = flagcx.flagcxCommInitRank(world_size, unique_id, rank)
    print(f"[Rank {rank}] FlagCX comm initialized")
    if _is_xpu:
        # Initialize XSHMEM before the first allocation from the FlagCX pool.
        reqs = flagcxDevCommRequirements()
        reqs.intraMulticast = False
        reqs.barrierCount = 8
        reqs.intraBarrierCount = 8
        reqs.interBarrierCount = 8
        reqs.intraLLA2ABlockCount = 0
        reqs.intraLLA2ASlotCount = 0
        reqs.interForceEnable = False
        reqs.interContextCount = 4
        reqs.interSignalCount = 8
        reqs.interCounterCount = 8

        dev_comm = flagcx.flagcxDevCommCreate(comm, reqs)
        _dev_comm_config = {
            "barrier_count": reqs.barrierCount,
            "intra_barrier_count": reqs.intraBarrierCount,
            "inter_barrier_count": reqs.interBarrierCount,
            "inter_signal_count": reqs.interSignalCount,
            "inter_counter_count": reqs.interCounterCount,
        }
        print(f"[Rank {rank}] DevComm created")
    _init_communicator_ = True


_DEV_COMM_CONFIG_DEFAULTS = {
    "barrier_count": 8,
    "intra_barrier_count": 8,
    "inter_barrier_count": 8,
    "inter_signal_count": 16,
    "inter_counter_count": 8,
}


def _resolve_dev_comm_config(**requested):
    """Resolve which synchronization-slot layout the shared dev_comm must use.

    ``None`` means the caller omitted the option: the first registration
    resolves it to its default, later registrations reuse whatever the
    communicator was created with.  Explicit values are validated against that
    effective configuration before any window or resource-table change.
    """
    effective = _dev_comm_config
    resolved = {}
    for name, value in requested.items():
        if value is None:
            value = _DEV_COMM_CONFIG_DEFAULTS[name] if effective is None else effective[name]
        elif effective is not None and value != effective[name]:
            raise ValueError(f"create_dist_tensor: {name}={value!r} conflicts with the effective "
                             f"value {effective[name]!r} of the shared FlagCX dev_comm. All buffers "
                             f"registered through one communicator share a single slot layout; call "
                             f"cleanup_communicator() before choosing a different configuration.")
        resolved[name] = value
    return resolved


def create_dist_tensor(buf_tensor, *, barrier_count=None, intra_barrier_count=None, inter_barrier_count=None,
                       inter_signal_count=None, inter_counter_count=None):
    global dev_comm, dev_comm_dptr, _dev_comm_config
    # Validate before registering a window or touching _dist_resources so a
    # conflicting request cannot leak resources or corrupt the layout table.
    config = _resolve_dev_comm_config(barrier_count=barrier_count, intra_barrier_count=intra_barrier_count,
                                      inter_barrier_count=inter_barrier_count, inter_signal_count=inter_signal_count,
                                      inter_counter_count=inter_counter_count)
    buf_ptr = buf_tensor.data_ptr()
    buf_size = buf_tensor.numel() * buf_tensor.element_size()

    if not _is_xpu:
        backend = _runtime if _runtime is not None else backend_adapter
        win_flags = getattr(backend, "window_registration_flags", FLAGCX_WIN_COLL_SYMMETRIC)
        win = flagcx.flagcxCommWindowRegister(comm, buf_ptr, buf_size, flags=win_flags)
        print(f"[Rank {rank}] Window registered (flags=0x{win_flags:x})")

    if dev_comm is None:
        # All registered buffers share the communicator and its synchronization slots.
        reqs = flagcxDevCommRequirements()
        reqs.intraMulticast = False
        reqs.barrierCount = config["barrier_count"]
        reqs.intraBarrierCount = config["intra_barrier_count"]
        reqs.interBarrierCount = config["inter_barrier_count"]
        reqs.intraLLA2ABlockCount = 0
        reqs.intraLLA2ASlotCount = 0
        reqs.interForceEnable = False
        reqs.interContextCount = 4
        # PPU node-transfer-only contexts pass inter_signal_count=0 and
        # inter_counter_count=1: BAREX has no remote atomic, but FlagCX still
        # needs the PutValue staging registration triggered by one counter.
        reqs.interSignalCount = config["inter_signal_count"]
        reqs.interCounterCount = config["inter_counter_count"]

        dev_comm = flagcx.flagcxDevCommCreate(comm, reqs)
        # Record only after the communicator exists so a failed creation does
        # not leave a configuration that no resource backs.
        _dev_comm_config = dict(config)
        print(f"[Rank {rank}] DevComm created")
    else:
        print(f"[Rank {rank}] DevComm reused")

    if dev_comm_dptr is None:
        dev_comm_dptr = flagcx.flagcxDevCommGetDevicePtr(dev_comm)

    dev_mem = flagcx.flagcxDevMemCreate(comm, buf_ptr, buf_size, win)
    print(f"[Rank {rank}] DevMem created")

    # Get the per-buffer device pointer for Triton.
    dev_mem_dptr = flagcx.flagcxDevMemGetDevicePtr(dev_mem)
    # Keep each allocation alive until its device memory view and window are released.
    _dist_resources.append((win, dev_mem, buf_tensor))
    print(f"[Rank {rank}] Device pointers: comm={dev_comm_dptr.value:#x}, "
          f"mem={dev_mem_dptr.value:#x}")

    # Synchronize all ranks before kernel launch
    dist.barrier()

    from triton.runtime import DistributedRtContext
    # Construct as (mem, comm). DistributedRtContext parameter names are
    # (_comm_ptr, _mem_ptr), so the values land swapped: .comm_ptr is mem and
    # .mem_ptr is comm. Lite launch therefore injects [comm_ptr, mem_ptr] ==
    # [mem, comm]; bake paths that index the context see the same order.
    # Callers pass this whole context as device_dptr under FLAGTREE_LITE_DIST.
    ctx = DistributedRtContext(dev_mem_dptr.value, dev_comm_dptr.value)
    return ctx
