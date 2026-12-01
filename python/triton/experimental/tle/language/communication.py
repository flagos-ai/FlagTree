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

try:
    from triton._flagtree_backend import FLAGTREE_BACKEND
except ImportError:
    FLAGTREE_BACKEND = "nvidia"
try:
    import importlib
    flagcx_rt_conf = importlib.import_module(
        f"triton.backends.{FLAGTREE_BACKEND or 'nvidia'}.distributed").flagcx_rt_conf
    enabled = flagcx_rt_conf.is_available
except Exception:
    enabled = False

# Defaults overridden below when the backend publishes its FlagCX config.
# Kept at module scope so the module-level helpers below can always resolve
# these names, even when FlagCX is disabled at import time.
FLAGCX_LIB_PATH = ""
FLAGCX_INCLUDE_PATH = ""
_runtime = None

if enabled:
    from .flagcx_wrapper import (
        FLAGCXLibrary,
        flagcxDevCommRequirements,
        flagcxUniqueId,  # noqa: F401
        FLAGCX_WIN_COLL_SYMMETRIC,
    )
    import os
    import tempfile
    import torch
    import torch.distributed as dist
    from pathlib import Path

    FLAGCX_LIB_PATH = str(flagcx_rt_conf.shared_lib_path.parent)
    FLAGCX_INCLUDE_PATH = str(flagcx_rt_conf.include_path)

    # Optional backend runtime: device module, ProcessGroup backend, allocator
    # and memory pool. nvidia/iluvatar leave it unset and keep the CUDA/NCCL
    # path below; the enflame backend publishes a GCU runtime from its
    # distributed.py.
    _runtime = getattr(flagcx_rt_conf, "communication_runtime", None)

    def _default_torch_dist_backend():
        """ProcessGroup backend for the bootstrap (unique-id broadcast only)."""
        if _runtime is not None:
            return _runtime.dist_backend()
        return "nccl"

    def _set_device(local_rank):
        if _runtime is not None:
            return _runtime.set_device(local_rank)
        torch.cuda.set_device(local_rank)
        return local_rank

    def _libflagcx_path():
        return Path(FLAGCX_LIB_PATH) / "libflagcx.so"

    _allocator = None
    _allocator_wrapper = None
    _mem_pool = None
    _flagcx_allocator_failed_to_compile = False
    _init_communicator_ = False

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
    global comm, rank, dev_mem, dev_comm, win

    flagcx_allocator_source = """
    #include <flagcx.h>
    extern "C" {

    void* flagcx_alloc_plug(size_t size, int device, void* stream) {
    void* ptr = nullptr;
    flagcxResult_t err = flagcxMemAlloc(&ptr, size);
    if (err != flagcxSuccess) {
        return nullptr;
    }
    return ptr;
    }

    void flagcx_free_plug(void* ptr, size_t size, int device, void* stream) {
    if (ptr != nullptr) {
        flagcxMemFree(ptr);
    }
    }

    }
    """


def compile_flagcx_allocator():
    # pylint: disable=possibly-used-before-assignment
    global _allocator, _allocator_wrapper, _flagcx_allocator_failed_to_compile

    try:
        out_dir = tempfile.gettempdir()
        lib_name = "flagcx_allocator"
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
                load_inline(
                    name=lib_name,
                    cpp_sources=flagcx_allocator_source,
                    with_cuda=True,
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

        if _runtime is not None:
            _allocator_wrapper = _runtime.pluggable_allocator(
                lib_path,
                "flagcx_alloc_plug",
                "flagcx_free_plug",
            )
        else:
            from torch.cuda.memory import CUDAPluggableAllocator
            _allocator_wrapper = CUDAPluggableAllocator(
                lib_path,
                "flagcx_alloc_plug",
                "flagcx_free_plug",
            )

        _allocator = _allocator_wrapper.allocator()

    except Exception as e:
        _flagcx_allocator_failed_to_compile = True
        print(
            f"[WARNING] Failed to load FlagCX memory allocator: {e}",
            flush=True,
        )


def get_mem_pool():
    init_communicator()
    """Return a cached PyTorch MemPool backed by flagcxMemAlloc."""
    global _mem_pool, _flagcx_allocator_failed_to_compile
    if _mem_pool is None and not _flagcx_allocator_failed_to_compile:
        compile_flagcx_allocator()
        if _allocator is not None:
            if _runtime is not None:
                _mem_pool = _runtime.make_mem_pool(_allocator)
            else:
                _mem_pool = torch.cuda.MemPool(_allocator)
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


def _cleanup_flagcx_mem_pool():
    global _mem_pool
    _mem_pool = None


def _cleanup_flagcx_allocator_wrapper():
    global _allocator_wrapper
    _allocator_wrapper = None


def cleanup_communicator():
    global comm, rank, dev_mem, dev_comm, win
    dist.barrier()
    flagcx.flagcxDevMemFreeDevicePtr(dev_mem)
    flagcx.flagcxDevCommFreeDevicePtr(dev_comm)
    flagcx.flagcxDevMemDestroy(comm, dev_mem)
    flagcx.flagcxDevCommDestroy(comm, dev_comm)
    flagcx.flagcxCommWindowDeregister(comm, win)
    # buf_tensor memory is managed by torch, no explicit free needed
    flagcx.flagcxCommDestroy(comm)

    dist.destroy_process_group()
    print(f"[Rank {rank}] Done")


def init_communicator():
    global comm, rank, _init_communicator_
    if enabled and _init_communicator_:
        return
    dist.init_process_group(backend=_default_torch_dist_backend())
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
        id_tensor = torch.frombuffer(bytearray(id_bytes), dtype=torch.uint8).cuda()
    dist.broadcast(id_tensor, src=0)
    id_bytes = id_tensor.cpu().numpy().tobytes()

    if rank != 0:
        unique_id = flagcx.unique_id_from_bytes(id_bytes)

    # Init FlagCX communicator
    comm = flagcx.flagcxCommInitRank(world_size, unique_id, rank)
    print(f"[Rank {rank}] FlagCX comm initialized")
    _init_communicator_ = True


def create_dist_tensor(buf_tensor):
    global comm, rank, dev_mem, dev_comm, win
    buf_ptr = buf_tensor.data_ptr()
    buf_size = buf_tensor.numel() * buf_tensor.element_size()

    # Register buffer with symmetric window for LSA
    win = flagcx.flagcxCommWindowRegister(comm, buf_ptr, buf_size, flags=FLAGCX_WIN_COLL_SYMMETRIC)
    print(f"[Rank {rank}] Window registered (symmetric)")

    # Create device communication resources.
    reqs = flagcxDevCommRequirements()
    reqs.intraMulticast = False
    reqs.barrierCount = 8
    reqs.intraBarrierCount = 8
    reqs.interBarrierCount = 8
    reqs.intraLLA2ABlockCount = 0
    reqs.intraLLA2ASlotCount = 0
    reqs.interForceEnable = False
    reqs.interContextCount = 4
    reqs.interSignalCount = 16
    reqs.interCounterCount = 8

    dev_comm = flagcx.flagcxDevCommCreate(comm, reqs)
    print(f"[Rank {rank}] DevComm created")

    # Create DevMem (with window)
    dev_mem = flagcx.flagcxDevMemCreate(comm, buf_ptr, buf_size, win)
    print(f"[Rank {rank}] DevMem created")

    # Get device pointers for Triton
    dev_comm_dptr = flagcx.flagcxDevCommGetDevicePtr(dev_comm)
    dev_mem_dptr = flagcx.flagcxDevMemGetDevicePtr(dev_mem)
    print(f"[Rank {rank}] Device pointers: comm={dev_comm_dptr.value:#x}, "
          f"mem={dev_mem_dptr.value:#x}")

    # Synchronize all ranks before kernel launch
    dist.barrier()

    from triton.runtime import DistributedRtContext
    ctx = DistributedRtContext(dev_mem_dptr.value, dev_comm_dptr.value)
    return ctx
