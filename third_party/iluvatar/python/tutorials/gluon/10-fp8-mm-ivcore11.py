"""
FP8 Matrix Multiplication in Gluon (Iluvatar ivcore11)
======================================================

Benchmarks ``triton.ops.matmul`` on ``float8_e4m3fn`` (ivcore11 Gluon int16-SME
fast path, both TN and NN layouts) across:
  - Generic Triton FP8 baseline (``TRITON_DISABLE_GLUON_FP8_MM=1``)
  - Gluon FP8 NaN-preserving default (``TRITON_FP8_MM_PRESERVE_NAN=1``)
  - Gluon FP8 fast finite-only mode (``TRITON_FP8_MM_PRESERVE_NAN=0``)
against FP16 matmul (``torch.matmul`` / ``triton.ops.matmul``) to show the
hardware FP16 TCU ceiling on ivcore11.

Usage::

    # Default: run M=N=K=4096 only
    python3 python/tutorials/gluon/10-fp8-mm-ivcore11.py

    # Full shape sweep: [64, 128, 256, 512, 1024, 2048, 4096]
    TRITON_FP8_MM_FULL_BENCH=1 python3 python/tutorials/gluon/10-fp8-mm-ivcore11.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from contextlib import contextmanager

import torch
import triton
import triton.ops
from triton._internal_testing import is_ivcore11

ALL_SHAPES = [64, 128, 256, 512, 1024, 2048, 4096]
DEFAULT_SHAPES = [4096]
ENV_FULL_BENCH = "TRITON_FP8_MM_FULL_BENCH"


def _tflops(ms: float, m: int, n: int, k: int) -> float:
    return 2.0 * m * n * k / ms * 1e-9


@contextmanager
def _env_override(**updates: str | None):
    prev = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _cool_down(temp_limit_c: int = 75, max_wait_s: float = 20.0) -> None:
    """Wait briefly until the GPU cools below thermal-throttle range (if ixsmi is available)."""
    gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        try:
            out = subprocess.check_output(
                ["ixsmi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits", "-i", gpu_id],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if int(out.splitlines()[0]) <= temp_limit_c:
                return
        except Exception:
            return
        time.sleep(0.5)


def _bench(fn, cool: bool) -> float:
    if cool:
        _cool_down()
    return triton.testing.do_bench(fn, return_mode="median")


def _run_shape(size: int) -> dict[str, float]:
    M = N = K = size
    torch.manual_seed(0)

    a_fp16 = 0.3 * torch.randn((M, K), device="cuda", dtype=torch.float16)
    b_kn_fp16 = 0.3 * torch.randn((K, N), device="cuda", dtype=torch.float16)

    a_fp8 = a_fp16.to(torch.float8_e4m3fn)
    b_kn_fp8 = b_kn_fp16.to(torch.float8_e4m3fn)
    b_nk_fp8 = b_kn_fp8.T.contiguous()

    # Accuracy check + autotune warmup before timing.
    ref = torch.matmul(a_fp8.float(), b_kn_fp8.float()).half()
    _ = triton.ops.matmul(a_fp16, b_kn_fp16)

    with _env_override(TRITON_DISABLE_GLUON_FP8_MM="0", TRITON_FP8_MM_PRESERVE_NAN="1"):
        out_tn_nan = triton.ops.matmul(a_fp8, b_nk_fp8.T)
        out_nn_nan = triton.ops.matmul(a_fp8, b_kn_fp8)
    with _env_override(TRITON_DISABLE_GLUON_FP8_MM="0", TRITON_FP8_MM_PRESERVE_NAN="0"):
        out_tn_fast = triton.ops.matmul(a_fp8, b_nk_fp8.T)
        out_nn_fast = triton.ops.matmul(a_fp8, b_kn_fp8)
    with _env_override(TRITON_DISABLE_GLUON_FP8_MM="1"):
        _ = triton.ops.matmul(a_fp8, b_nk_fp8.T)
        _ = triton.ops.matmul(a_fp8, b_kn_fp8)

    torch.cuda.synchronize()
    for out in (out_tn_nan, out_nn_nan, out_tn_fast, out_nn_fast):
        torch.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)

    cool = size >= 2048
    ms_fp16_torch = _bench(lambda: torch.matmul(a_fp16, b_kn_fp16), cool)
    ms_fp16_triton = _bench(lambda: triton.ops.matmul(a_fp16, b_kn_fp16), cool)
    with _env_override(TRITON_DISABLE_GLUON_FP8_MM="1"):
        ms_tri_tn = _bench(lambda: triton.ops.matmul(a_fp8, b_nk_fp8.T), cool)
        ms_tri_nn = _bench(lambda: triton.ops.matmul(a_fp8, b_kn_fp8), cool)
    with _env_override(TRITON_DISABLE_GLUON_FP8_MM="0", TRITON_FP8_MM_PRESERVE_NAN="1"):
        ms_gluon_check_nan_tn = _bench(lambda: triton.ops.matmul(a_fp8, b_nk_fp8.T), cool)
        ms_gluon_check_nan_nn = _bench(lambda: triton.ops.matmul(a_fp8, b_kn_fp8), cool)
    with _env_override(TRITON_DISABLE_GLUON_FP8_MM="0", TRITON_FP8_MM_PRESERVE_NAN="0"):
        ms_gluon_fast_tn = _bench(lambda: triton.ops.matmul(a_fp8, b_nk_fp8.T), cool)
        ms_gluon_fast_nn = _bench(lambda: triton.ops.matmul(a_fp8, b_kn_fp8), cool)

    return {
        "size": size,
        "fp16_torch": _tflops(ms_fp16_torch, M, N, K),
        "fp16_triton": _tflops(ms_fp16_triton, M, N, K),
        "triton_tn": _tflops(ms_tri_tn, M, N, K),
        "triton_nn": _tflops(ms_tri_nn, M, N, K),
        "gluon_check_nan_tn": _tflops(ms_gluon_check_nan_tn, M, N, K),
        "gluon_check_nan_nn": _tflops(ms_gluon_check_nan_nn, M, N, K),
        "gluon_fast_tn": _tflops(ms_gluon_fast_tn, M, N, K),
        "gluon_fast_nn": _tflops(ms_gluon_fast_nn, M, N, K),
    }


def main() -> int:
    if not is_ivcore11():
        raise RuntimeError("This tutorial requires Iluvatar ivcore11")

    full_bench = os.environ.get(ENV_FULL_BENCH, "0").strip().lower() in ("1", "true", "yes", "on")
    shapes = ALL_SHAPES if full_bench else DEFAULT_SHAPES
    if not full_bench:
        print(f"Running default shape {shapes}. Set {ENV_FULL_BENCH}=1 to sweep {ALL_SHAPES}.")

    header = (f"{'M=N=K':>6} | {'FP16 torch':>10} | {'FP16 triton':>11} | "
              f"{'FP8 triton TN':>13} | {'FP8 triton NN':>13} | "
              f"{'Gluon Check NaN TN (%FP16)':>20} | {'Gluon Check NaN NN (%FP16)':>20} | "
              f"{'Gluon Fast TN (%FP16)':>21} | {'Gluon Fast NN (%FP16)':>21}")
    print("\n" + header)
    print("-" * len(header))

    for size in shapes:
        r = _run_shape(size)
        peak = r["fp16_torch"]
        pct = lambda v: 100.0 * v / peak
        print(f"{size:6d} | {r['fp16_torch']:10.2f} | {r['fp16_triton']:11.2f} | "
              f"{r['triton_tn']:13.2f} | {r['triton_nn']:13.2f} | "
              f"{r['gluon_check_nan_tn']:10.2f} ({pct(r['gluon_check_nan_tn']):5.1f}%) | "
              f"{r['gluon_check_nan_nn']:10.2f} ({pct(r['gluon_check_nan_nn']):5.1f}%) | "
              f"{r['gluon_fast_tn']:11.2f} ({pct(r['gluon_fast_tn']):5.1f}%) | "
              f"{r['gluon_fast_nn']:11.2f} ({pct(r['gluon_fast_nn']):5.1f}%)")
    print("\nUnits: TFLOPS (median via triton.testing.do_bench; %FP16 is relative to FP16 torch ceiling)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
