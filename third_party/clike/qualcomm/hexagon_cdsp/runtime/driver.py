"""Launch Hexagon libraries through the FastRPC host library."""
from __future__ import annotations

import atexit
import ctypes as C
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from triton.experimental.clike.ir import Module, ops
from triton.experimental.clike.ir.types import PtrType

from ..codegen.cpp.emitter import SCALAR_SLOT

_FORMATS = {
    "i1": "?", "i8": "b", "i16": "h", "i32": "i", "i64": "q",
    "u8": "B", "u16": "H", "u32": "I", "u64": "Q",
    "f16": "e", "f32": "f", "f64": "d", "isize": "i", "usize": "I",
}


@dataclass
class LaunchResult:
    dsp_us: int
    host_us: float


_host = None
_loaded = None


def _library():
    global _host
    if _host is None:
        root = Path(os.environ.get("CLIKE_HEXAGON_ROOT") or Path.home() / "armfm")
        os.environ.setdefault("ADSP_LIBRARY_PATH",
                              f"{root / 'rfsa'};/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/vendor/dsp")
        path = os.environ.get("FLAGMEGA_HEXAGON_HOST_LIBRARY") or str(root / "run/libflagmega_hexagon_host.so")
        host = C.CDLL(path)
        host.fmh_open.argtypes = (C.c_int, C.c_char_p, C.c_uint, C.POINTER(C.c_int))
        host.fmh_loader_error.argtypes = (C.c_int, C.c_char_p, C.c_int)
        host.fmh_alloc.argtypes = (C.c_int, C.c_size_t, C.POINTER(C.c_int), C.POINTER(C.c_void_p))
        host.fmh_free.argtypes = (C.c_int, C.c_void_p)
        host.fmh_launch.argtypes = (C.c_int, C.c_int, C.POINTER(C.c_int), C.POINTER(C.c_ulonglong),
                                    C.POINTER(C.c_int), C.POINTER(C.c_ulonglong), C.POINTER(C.c_double))
        host.fmh_close.argtypes = (C.c_int,)
        _host = host
    return _host


def close() -> None:
    global _loaded
    if _loaded is not None:
        _host.fmh_close(0)
        _loaded = None


atexit.register(close)


def _open(binary: Path):
    global _loaded
    host = _library()
    path = str(Path(binary).resolve())
    if _loaded == path:
        return host
    close()
    loader = C.c_int(-1)
    rc = host.fmh_open(0, path.encode(), 1 << 20, C.byref(loader))
    if rc:
        message = C.create_string_buffer(512)
        host.fmh_loader_error(0, message, 512)
        raise RuntimeError(f"cannot load {path}: rc={rc:#x} loader={loader.value} {message.value!r}")
    _loaded = path
    return host


def _alloc(host, size: int) -> tuple[int, int]:
    fd, address = C.c_int(), C.c_void_p()
    rc = host.fmh_alloc(0, max(size, 4096), C.byref(fd), C.byref(address))
    if rc:
        raise RuntimeError(f"cannot allocate {size} bytes of shared memory: rc={rc:#x}")
    return fd.value, address.value


def _pack(scalars) -> bytes:
    out = bytearray(SCALAR_SLOT * max(len(scalars), 1))
    for i, (ty, value) in enumerate(scalars):
        if ty.kind not in _FORMATS:
            raise TypeError(f"unsupported scalar argument {ty}")
        struct.pack_into("<" + _FORMATS[ty.kind], out, i * SCALAR_SLOT, value)
    return bytes(out)


def launch(binary: Path, module: Module, args: list) -> LaunchResult:
    """Copy arrays into shared memory, run the kernel and copy writable arrays back."""
    params = ops.func_arguments(module.functions[0])
    if len(params) != len(args):
        raise TypeError(f"expected {len(params)} arguments, got {len(args)}")
    host = _open(binary)
    fds, owned, arrays, scalars, seen = [], [], [], [], {}
    try:
        for param, arg in zip(params, args):
            if not isinstance(param.type, PtrType):
                scalars.append((param.type, arg))
                continue
            if not isinstance(arg, np.ndarray) or not arg.flags.c_contiguous:
                raise TypeError(f"{param.name_hint} must be a C-contiguous NumPy array")
            if id(arg) not in seen:
                fd, address = _alloc(host, arg.nbytes)
                owned.append(address)
                C.memmove(address, arg.ctypes.data, arg.nbytes)
                seen[id(arg)] = fd
                arrays.append((arg, address))
            fds.append(seen[id(arg)])
        packed = _pack(scalars)
        fd, address = _alloc(host, len(packed))
        owned.append(address)
        C.memmove(address, packed, len(packed))
        fds.append(fd)

        n = len(fds)
        status, dsp, wall = C.c_int(-1), C.c_ulonglong(), C.c_double()
        rc = host.fmh_launch(0, n, (C.c_int * n)(*fds), (C.c_ulonglong * n)(),
                             C.byref(status), C.byref(dsp), C.byref(wall))
        if rc or status.value:
            raise RuntimeError(f"Hexagon launch failed: rc={rc:#x} status={status.value}")
        for arg, address in arrays:
            if arg.flags.writeable:
                C.memmove(arg.ctypes.data, address, arg.nbytes)
        return LaunchResult(dsp.value, wall.value)
    finally:
        for address in owned:
            host.fmh_free(0, address)
