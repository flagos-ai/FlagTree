"""Launch reference_cpp/op.cpp on the NPU through FastRPC and check the result against NumPy."""
import ctypes as C
import os
import sys

import numpy as np

ROWS, COLS, EPSILON = 16, 1024, 1e-6
HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "build", "librms_norm_apply.so")


def main():
    host = C.CDLL(os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"])
    host.fmh_alloc.argtypes = (C.c_int, C.c_size_t, C.POINTER(C.c_int), C.POINTER(C.c_void_p))

    err = C.c_int(-1)
    rc = host.fmh_open(0, LIB.encode(), 1 << 20, C.byref(err))
    if rc:
        msg = C.create_string_buffer(512)
        host.fmh_loader_error(0, msg, 512)
        raise SystemExit(f"open rc={rc:#x} loader={err.value} {msg.value}")

    def alloc(size):
        fd, ptr = C.c_int(), C.c_void_p()
        rc = host.fmh_alloc(0, max(size * 4, 4096), C.byref(fd), C.byref(ptr))
        if rc:
            raise SystemExit(f"alloc rc={rc:#x}")
        return fd.value, np.ctypeslib.as_array(C.cast(ptr, C.POINTER(C.c_float)), (size,))

    rng = np.random.default_rng(0)
    x = rng.standard_normal((ROWS, COLS), dtype=np.float32)
    w = rng.standard_normal(COLS, dtype=np.float32)
    b = rng.standard_normal(COLS, dtype=np.float32)
    stats = (x * x).sum(axis=1)

    fds, bufs = [], []
    for value in (x, stats, w, b, np.zeros_like(x)):
        fd, buf = alloc(value.size)
        buf[:] = value.ravel()
        fds.append(fd)
        bufs.append(buf)

    n = len(fds)
    status, dsp, wall = C.c_int(-1), C.c_ulonglong(), C.c_double()
    rc = host.fmh_launch(0, n, (C.c_int * n)(*fds), (C.c_ulonglong * n)(*([0] * n)),
                         C.byref(status), C.byref(dsp), C.byref(wall))

    out = bufs[4].reshape(ROWS, COLS).copy()
    del bufs, buf
    host.fmh_close(0)

    ref = x / np.sqrt(stats[:, None] / COLS + EPSILON) * w + b
    max_err = float(np.abs(out - ref).max())
    ok = rc == 0 and status.value == 0 and np.allclose(out, ref, rtol=1e-4, atol=1e-4)
    print(f"{'PASS' if ok else 'FAIL'} rc={rc} status={status.value} max_err={max_err:.3e} dsp={dsp.value} us")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
