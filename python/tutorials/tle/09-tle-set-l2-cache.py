"""
Ascend L2 Cache Bypass
======================

This tutorial compares an elementwise add with normal L2 cache behavior and
with L2 bypass requested for both input GM loads through the
``cache_modifier=".l2_disable"`` argument of ``tl.load``. The default FP16
8192 x 8192 workload uses 48 programs and 16384-element loop blocks. Its
inputs are one-pass streams with no reuse, which makes avoiding L2 allocation
beneficial on the measured Ascend target. The tutorial generates inputs on
the NPU, checks both outputs against ``x + y``, and benchmarks preallocated
launches.

Example::

    python 09-tle-set-l2-cache.py --m 1024 --n 1024
    python 09-tle-set-l2-cache.py --mode compare --clear-l2-cache

L2 bypass is a cache-policy request, not a performance guarantee. Evaluate the
intended workload on the target device.
"""

import argparse

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.backends.ascend.testing import do_bench_npu

DEFAULT_M = 8192
DEFAULT_N = 8192
DEFAULT_SPLIT_M = 48
DEFAULT_BLOCK_SIZE = 16384


@triton.jit
def add_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    total_m: tl.constexpr,
    total_n: tl.constexpr,
    split_m: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DISABLE_L2: tl.constexpr,
):
    pid_m = tl.program_id(0)

    base_rows: tl.constexpr = total_m // split_m
    remainder_rows: tl.constexpr = total_m % split_m
    max_rows: tl.constexpr = triton.cdiv(total_m, split_m)
    max_elements: tl.constexpr = max_rows * total_n

    has_extra_row = pid_m < remainder_rows
    rows = tl.where(has_extra_row, base_rows + 1, base_rows)
    start_row = tl.where(
        has_extra_row,
        pid_m * (base_rows + 1),
        remainder_rows * (base_rows + 1) + (pid_m - remainder_rows) * base_rows,
    )

    num_elements = rows * total_n
    element_offset = start_row * total_n

    for block_start in tl.range(0, max_elements, BLOCK_SIZE):
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < num_elements
        gm_offsets = element_offset + offsets

        x_gm = x_ptr + gm_offsets
        y_gm = y_ptr + gm_offsets
        if DISABLE_L2:
            x = tl.load(x_gm, mask=mask, other=0.0, cache_modifier=".l2_disable")
            y = tl.load(y_gm, mask=mask, other=0.0, cache_modifier=".l2_disable")
        else:
            x = tl.load(x_gm, mask=mask, other=0.0)
            y = tl.load(y_gm, mask=mask, other=0.0)
        tl.store(output_ptr + gm_offsets, x + y, mask=mask)


def launch_add(x, y, output, split_m, block_size, disable_l2):
    total_m, total_n = x.shape
    add_kernel[(split_m, )](
        x,
        y,
        output,
        total_m,
        total_n,
        split_m,
        BLOCK_SIZE=block_size,
        DISABLE_L2=disable_l2,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Compare normal and L2-bypass GM loads for a Triton Ascend add")
    parser.add_argument("--m", type=int, default=DEFAULT_M, help="Number of rows")
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="Number of columns")
    parser.add_argument("--split-m", type=int, default=DEFAULT_SPLIT_M, help="Number of Triton programs")
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE, help="Elements processed per loop step")
    parser.add_argument("--device", type=int, default=0, help="NPU device index")
    parser.add_argument("--warmup", type=int, default=5, help="Profiler warmup launches")
    parser.add_argument("--active", type=int, default=30, help="Measured launches")
    parser.add_argument("--mode", choices=("normal", "bypass", "compare"), default="compare")
    parser.add_argument(
        "--profile-only",
        action="store_true",
        help="Run correctness launches only, without the internal do_bench_npu profiler; use with external msprof",
    )
    parser.add_argument(
        "--clear-l2-cache",
        action="store_true",
        help="Clear L2 before every measured launch for a controlled cold-cache comparison",
    )
    return parser.parse_args()


def validate_args(args):
    if args.m <= 0 or args.n <= 0:
        raise ValueError(f"m and n must be positive, got ({args.m}, {args.n})")
    if args.split_m <= 0 or args.split_m > args.m:
        raise ValueError(f"split-m must be in [1, m], got {args.split_m} for m={args.m}")
    if args.block_size <= 0 or args.block_size & (args.block_size - 1):
        raise ValueError(f"block-size must be a positive power of two, got {args.block_size}")
    if args.block_size > tl.TRITON_MAX_TENSOR_NUMEL:
        raise ValueError(f"block-size must not exceed {tl.TRITON_MAX_TENSOR_NUMEL}, got {args.block_size}")
    if args.warmup < 0 or args.active <= 0:
        raise ValueError(f"warmup must be non-negative and active must be positive, got {args.warmup}, {args.active}")


def main():
    args = parse_args()
    validate_args(args)

    torch.npu.set_device(args.device)
    torch.manual_seed(0)
    torch.npu.manual_seed_all(0)

    x = torch.randn((args.m, args.n), device="npu", dtype=torch.float16)
    y = torch.randn((args.m, args.n), device="npu", dtype=torch.float16)
    expected = x + y

    output = torch.empty_like(x)
    launchers = {}
    disable_l2 = {"normal": False, "bypass": True}
    selected_modes = ("normal", "bypass") if args.mode == "compare" else (args.mode, )

    for mode in selected_modes:
        launchers[mode] = lambda mode=mode: launch_add(
            x,
            y,
            output,
            args.split_m,
            args.block_size,
            disable_l2[mode],
        )
        launchers[mode]()
        torch.testing.assert_close(output, expected, rtol=0.0, atol=0.0)
        print(f"{mode}: correctness check passed")

    del expected
    if args.profile_only:
        print("External profiling mode: skipped the internal do_bench_npu profiler.")
        return

    measured = do_bench_npu(
        [launchers[mode] for mode in selected_modes],
        warmup=args.warmup,
        active=args.active,
        clear_l2_cache=args.clear_l2_cache,
        keep_res=False,
    )
    if not isinstance(measured, list):
        measured = [measured]
    timings_ms = dict(zip(selected_modes, measured))
    for mode in selected_modes:
        print(f"{mode}: {timings_ms[mode]:.6f} ms")

    if args.mode == "compare":
        normal_ms = timings_ms["normal"]
        bypass_ms = timings_ms["bypass"]
        ratio = bypass_ms / normal_ms
        change = (ratio - 1.0) * 100.0
        print(f"bypass / normal: {ratio:.4f} ({change:+.2f}%)")

    cache_state = "cold-cache (cleared before each launch)" if args.clear_l2_cache else "warm-cache"
    print(f"Benchmark policy: {cache_state}; do_bench_npu reports the mean device time of a launch in milliseconds.")
    print("L2 bypass is workload-dependent and is not expected to be universally faster.")


if __name__ == "__main__":
    main()
