"""
TLE-Raw TOPS Backend: efshmem Simple Shift
==========================================

The TOPS/GCU counterpart of tutorials/tle/raw/nvshmem/01-simple-shift. Every PE
pushes its own `mype` into its right-hand neighbour's symmetric buffer with
efshmem (`efshmem_int_p`), which is the smallest end-to-end check that the
device-side `efshmem_*` symbols resolved and that the module was initialised.

Three pieces have to line up:

  * the EDSL is declared with `library="efshmem"`, so the TOPS backend attaches
    efshmem's `libefshmem_device.bc` to the kernel (`--gcu-attach-target ... l=`)
    and marks the kernel for `efshmemx_cumodule_init` after it is loaded;
  * the host shim (`01-efshmem-simple-shift-host.cc`) is compiled against
    `$EFSHMEM_HOME` and loaded through ctypes;
  * efshmem itself is brought up from a unique id, either directly (one PE, the
    default here) or broadcast over a torch process group (multi-PE, see the
    launch examples below).

Single PE — one process, one GCU (what the one-click runner does):

    EFSHMEM_HOME=/path/to/efshmem python 01-efshmem-simple-shift.py

    `peer == mype` here, so the shift is a self-send: it proves compile + init +
    launch + read-back, but not cross-PE traffic.

Two PEs on one GCU — efshmem packs more than one PE per device, so this still
exercises a real cross-PE `efshmem_int_p`:

    EFSHMEM_HOME=/path/to/efshmem torchrun --nproc_per_node=2 \
        01-efshmem-simple-shift.py

    (EFSHMEM_TORCH_DIST_BACKEND overrides the process-group backend if the
    installation names ECCL differently.)

Two or more GCUs: the same torchrun line with --nproc_per_node set to the
device count.
"""

import ctypes
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.experimental.tle.raw import dialect
import triton.experimental.tle.language.raw as tle_raw

from triton.experimental.tle.raw.tops.efshmem.utils import (
    finalize_efshmem,
    get_efshmem_home,
    init_efshmem_by_torch_pg,
    init_efshmem_local,
    init_torch_distributed,
    load_common_host,
    load_host,
    resolve_gcu_device,
    tensor_from_pointer,
)

_HERE = Path(__file__).parent


@dialect(
    name="tops",
    library="efshmem",
    file=_HERE / "01-efshmem-simple-shift.tops",
    extern_func_name="simple_shift",
    deferred=True,
)
def simple_shift(*args, **kwargs):
    ...


@triton.jit
def simple_shift_kernel(destination_ptr):
    tle_raw.call(simple_shift, [destination_ptr], output_indices=[0])


def _launch_environment():
    """torchrun sets these; a bare `python <script>` run is a single PE."""
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    os.environ.setdefault("RANK", str(rank))
    os.environ.setdefault("WORLD_SIZE", str(world_size))
    os.environ.setdefault("LOCAL_RANK", str(local_rank))
    return rank, world_size, local_rank


def main():
    rank, world_size, local_rank = _launch_environment()
    # More PEs than GCUs is allowed (efshmem packs several PEs per device), so
    # the device index wraps; with one PE per device this is just local_rank.
    device_index = resolve_gcu_device(local_rank)
    device = torch.device("gcu", device_index)
    if hasattr(torch, "gcu") and hasattr(torch.gcu, "set_device"):
        torch.gcu.set_device(device_index)

    # efshmem needs to be up before the host shim allocates symmetric memory.
    group = None
    common = load_common_host()
    if world_size > 1:
        group = init_torch_distributed()
        init_efshmem_by_torch_pg(common, group, device=device_index)
    else:
        init_efshmem_local(common, rank=rank, nranks=world_size, device=device_index)

    host = load_host(_HERE / "01-efshmem-simple-shift-host.cc")
    host.simple_shift_before_launch.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    host.simple_shift_after_launch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]

    mype = ctypes.c_int()
    npes = ctypes.c_int()
    destination_ptr = ctypes.c_void_p()
    host_data_ptr = ctypes.c_void_p()
    host.simple_shift_before_launch(
        ctypes.byref(mype),
        ctypes.byref(npes),
        ctypes.byref(destination_ptr),
        ctypes.byref(host_data_ptr),
    )

    destination = tensor_from_pointer(destination_ptr, (1, ), torch.int32, device)

    simple_shift_kernel[(1, )](destination, num_warps=1)

    # The current GCU stream is what the kernel ran on, so the barrier and the
    # copy-back below are ordered behind it.
    stream = ctypes.c_void_p(torch.gcu.current_stream(device_index).gcu_stream)
    host.simple_shift_after_launch(
        stream,
        destination_ptr,
        host_data_ptr,
        mype.value,
        npes.value,
    )

    assert npes.value == world_size, (npes.value, world_size)
    finalize_efshmem(common)
    if group is not None:
        torch.distributed.destroy_process_group()

    if rank == 0:
        print(f"TOPS efshmem Simple Shift: PASSED (EFSHMEM_HOME={get_efshmem_home()})")


if __name__ == "__main__":
    main()
