"""Function-level autotuned TLE AllGather versus torch.distributed AllGather.

Based on 05-intra-node-allgather.py, with the kernels, context and @autotune
definition included below. The tuner searches block, num_warps and CTAs per peer
for the complete operation, including both device barriers. Every rank tunes
with autotune_pg=dist.group.WORLD, then benchmarks the selected configuration
through all_gather.fn alongside torch.distributed.all_gather_into_tensor.

Run on a single node with a FlagTree/FlagCX build:

    bash python/benchmarks/tle/benchmark_intra_node_allgather.sh
    CUDA_VISIBLE_DEVICES=0,1 NPROC_PER_NODE=2 bash \
        python/benchmarks/tle/benchmark_intra_node_allgather.sh --m 12 --n 1003 --retune

M is the gathered row count; each rank contributes (M / world_size, N).
The default M/N are 8192/12288, overridable through M/N or --m/--n.
Use --retune to search again without reading/writing the autotune disk cache;
this leaves the compiler cache intact. Otherwise persistent autotune results
from previous benchmark runs are reused.

Tuning and correctness checks precede independent measurements of the winner.
Both providers use preallocated output and fixed, identical iteration counts.
Each round measures an eager batch with GPU events, takes the maximum per-call
mean across ranks, and summarizes those round values by their median.
This includes launch gaps and the TLE operation's two device barriers, but excludes
the autotuner's host collectives, setup, validation and measurement coordination.
It is not a distribution of individual-call latencies or a CUDA graph benchmark.
Rank 0 prints the TLE/Torch latencies and speedup; no benchmark report is written.
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
from dataclasses import dataclass
from typing import Callable

import torch
import torch.distributed as dist
import triton
import triton.language as tl
import triton.experimental.tle.language as tle

from flagtree.tune import autotune, to_hashable

BLOCK_VALUES = (512, 1024, 2048, 4096, 8192, 16384, 32768)
NUM_WARPS_VALUES = (2, 4, 8, 16, 32)
CTAS_PER_PEER_VALUES = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)

CONFIG_SPACE = [{"block": block, "num_warps": num_warps, "ctas_per_peer": ctas_per_peer}
                for block in BLOCK_VALUES
                for num_warps in NUM_WARPS_VALUES
                for ctas_per_peer in CTAS_PER_PEER_VALUES]


@triton.jit
def _all_gather_push_2d_kernel(
    local_ptr,
    ag_ptr,
    dist_ctx: tl.constexpr,
    mesh: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    ELEM_PER_RANK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    local_rank = tle.shard_id(mesh, "device", device_dptr=dist_ctx)
    # Rotate destinations so ranks do not all start by writing to GPU 0.
    peer = (tl.program_id(0) + local_rank + 1) % WORLD_SIZE
    dst_base = local_rank * ELEM_PER_RANK
    if peer != local_rank:
        dst_ptr = tle.remote(
            dist_ctx,
            shard_id=peer,
            space="device",
            dtype=ag_ptr.dtype.element_ty,
            offset=dst_base,
        )
    else:
        dst_ptr = ag_ptr + dst_base

    for block_id in range(tl.program_id(1), tl.cdiv(ELEM_PER_RANK, BLOCK), tl.num_programs(1)):
        offsets = block_id * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < ELEM_PER_RANK
        vals = tl.load(local_ptr + offsets, mask=mask, other=0.0)
        tl.store(dst_ptr + offsets, vals, mask=mask)


@triton.jit
def _all_gather_barrier_kernel(
    dist_ctx: tl.constexpr,
    mesh: tl.constexpr,
):
    # Launch exactly one CTA on each rank. A separate kernel orders this
    # barrier after ALL preceding copy/consumer CTAs on the current stream.
    tle.distributed_barrier(
        mesh=mesh,
        device_dptr=dist_ctx,
        space="device",
        group_kind="block",
        barrier_kind="sync",
        order="acqrel",
        memory_scope="system",
        index=0,
        context_id=0,
    )


@dataclass
class AllGatherContext:
    output: torch.Tensor
    dist_ctx: object
    mesh: object
    world_size: int
    calls: int = 0
    last_config: dict[str, int] | None = None


def _all_gather_key(local_input, ctx):
    # Buffer addresses, values, call counts and the selected config are not
    # workload features: changing them must still reuse the tuned result.
    return to_hashable(local_input), to_hashable(ctx.output), ctx.world_size


def _prune_all_gather_config(config, local_input, ctx):
    block, num_warps, ctas_per_peer = config["block"], config["num_warps"], config["ctas_per_peer"]
    warp_size = getattr(triton.runtime.driver.active.get_current_target(), "warp_size", 32)
    threads = num_warps * warp_size
    if threads > 1024 or not 4 <= block // threads <= 128:
        return False
    if block * local_input.element_size() > 64 * 1024:
        return False
    elements_per_rank = local_input.numel()
    max_block = max(BLOCK_VALUES[0], 4 * NUM_WARPS_VALUES[0] * warp_size, triton.next_power_of_2(elements_per_rank))
    if block > max_block:
        return False
    num_blocks = triton.cdiv(elements_per_rank, block)
    idx = CTAS_PER_PEER_VALUES.index(ctas_per_peer)
    return idx == 0 or CTAS_PER_PEER_VALUES[idx - 1] < num_blocks


@autotune(
    config_space=CONFIG_SPACE,
    key_fn=_all_gather_key,
    prune_fn=_prune_all_gather_config,
    cache_version="tle-intra-push2d-barriers-v1",
)
def all_gather(
    local_input: torch.Tensor,
    ctx: AllGatherContext,
    *,
    block: int,
    num_warps: int,
    ctas_per_peer: int,
) -> torch.Tensor:
    """Gather contiguous, equally sized inputs into the registered output.

    Inputs must be separate from the output, with matching dtype/device.
    Every rank must invoke this in the same order on its context's stream.
    """
    elements_per_rank = local_input.numel()
    copy_grid = (ctx.world_size, min(ctas_per_peer, triton.cdiv(elements_per_rank, block)))
    if ctx.world_size > 1:
        # Fast ranks must not overwrite a slow rank's previous output while
        # it is still being consumed (or cleared before this invocation).
        _all_gather_barrier_kernel[(1, )](ctx.dist_ctx, ctx.mesh, num_warps=4)
    _all_gather_push_2d_kernel[copy_grid](
        local_input,
        ctx.output,
        ctx.dist_ctx,
        ctx.mesh,
        WORLD_SIZE=ctx.world_size,
        ELEM_PER_RANK=elements_per_rank,
        BLOCK=block,
        num_warps=num_warps,
    )
    if ctx.world_size > 1:
        _all_gather_barrier_kernel[(1, )](ctx.dist_ctx, ctx.mesh, num_warps=4)
    ctx.calls += 1
    ctx.last_config = {"block": block, "num_warps": num_warps, "ctas_per_peer": ctas_per_peer}
    return ctx.output


PROVIDER_ORDERS = (("tle", "torch"), ("torch", "tle"))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m", type=int, default=int(os.environ.get("M", "8192")), help="Gathered output rows")
    parser.add_argument("--n", type=int, default=int(os.environ.get("N", "12288")), help="Input/output columns")
    parser.add_argument("--dtype", choices=("float16", "float32", "bfloat16"), default="float16")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup calls per provider per round")
    parser.add_argument("--repeat", type=int, default=50, help="Timed calls per provider per round")
    parser.add_argument("--rounds", type=int, default=6, help="Measured rounds; even counts balance provider order")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--retune", action="store_true",
                        help="Search again, without reading/writing the autotune cache")
    args = parser.parse_args()
    for name in ("m", "n", "warmup", "repeat", "rounds"):
        if getattr(args, name) < 1:
            parser.error(f"--{name} must be at least 1")
    return args


def _align_ranks(args: argparse.Namespace, group) -> None:
    settings = vars(args)
    reports = [None] * dist.get_world_size(group)
    dist.all_gather_object(
        reports, {
            "settings":
            settings,
            "single_node":
            dist.get_rank() == int(os.environ["LOCAL_RANK"])
            and dist.get_world_size() == int(os.environ["LOCAL_WORLD_SIZE"]),
        }, group=group)
    if not all(report["single_node"] for report in reports):
        raise ValueError("This benchmark requires a single node with rank == LOCAL_RANK")
    if any(report["settings"] != reports[0]["settings"] for report in reports):
        raise ValueError("All ranks must use identical shape, dtype, tuning and measurement settings")
    if args.m % dist.get_world_size(group):
        raise ValueError("M must be divisible by world_size")


def _synchronize_ranks(group) -> None:
    torch.cuda.synchronize()
    dist.barrier(group=group)


def _check_equal(actual: torch.Tensor, expected: torch.Tensor, group, label: str) -> None:
    valid = torch.tensor([int(torch.equal(actual, expected))], device=actual.device, dtype=torch.int32)
    dist.all_reduce(valid, op=dist.ReduceOp.MIN, group=group)
    if valid.item() != 1:
        raise AssertionError(f"{label}: TLE AllGather differs from Torch on at least one rank")


def _validate_back_to_back(local_input, tle_output, torch_output, launch, group) -> None:
    # No host collectives between launches: the entry barrier must protect a
    # slower peer's output consumer before a fast peer starts its next write.
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)
    snapshots = [torch.empty_like(tle_output) for _ in range(2)]
    for iteration, snapshot in enumerate(snapshots):
        local_input.fill_(rank + iteration * world_size)
        launch()
        snapshot.copy_(tle_output)
    for iteration, snapshot in enumerate(snapshots):
        local_input.fill_(rank + iteration * world_size)
        dist.all_gather_into_tensor(torch_output, local_input, group=group)
        _check_equal(snapshot, torch_output, group, f"Back-to-back pass {iteration + 1}")


def _measure_batch(launch: Callable[[], object], warmup: int, repeat: int, group) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    score = torch.empty(1, device="cuda", dtype=torch.float64)
    # Events initialize lazily. Initialize both outside the timed batch.
    start.record()
    end.record()
    _synchronize_ranks(group)
    for _ in range(warmup):
        launch()
    _synchronize_ranks(group)
    start.record()
    for _ in range(repeat):
        launch()
    end.record()
    end.synchronize()
    local_ms = start.elapsed_time(end) / repeat
    score.fill_(local_ms if math.isfinite(local_ms) and local_ms > 0 else float("inf"))
    dist.all_reduce(score, op=dist.ReduceOp.MAX, group=group)
    slowest_ms = score.item()
    if not math.isfinite(slowest_ms):
        raise RuntimeError("At least one rank produced an invalid benchmark latency")
    return slowest_ms


def _measure_providers(launches: dict[str, Callable[[], object]], args: argparse.Namespace, group) -> dict[str, float]:
    samples = {provider: [] for provider in launches}
    for index in range(args.rounds):
        order = PROVIDER_ORDERS[index % len(PROVIDER_ORDERS)]
        for provider in order:
            elapsed_ms = _measure_batch(launches[provider], args.warmup, args.repeat, group)
            samples[provider].append(elapsed_ms)

    median_ms = {provider: statistics.median(rounds) for provider, rounds in samples.items()}
    return {
        "tle_us": median_ms["tle"] * 1000,
        "torch_us": median_ms["torch"] * 1000,
        "speedup": median_ms["torch"] / median_ms["tle"],
    }


def main() -> None:
    args = _parse_args()
    if "LOCAL_RANK" not in os.environ or "LOCAL_WORLD_SIZE" not in os.environ:
        raise RuntimeError("Launch with torchrun or benchmark_intra_node_allgather.sh")
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA-compatible GPUs and a FlagTree/FlagCX build")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if args.retune:
        # Force this invocation to search without deleting user cache files.
        all_gather.cache_dir = None
        all_gather.best_distributed_configs.clear()
    mem_pool = tle.get_mem_pool()
    if mem_pool is None:
        raise RuntimeError("FlagCX memory pool is unavailable; check the FlagCX build and environment")
    group = dist.group.WORLD
    rank = dist.get_rank(group)
    world_size = dist.get_world_size(group)
    _align_ranks(args, group)
    torch.manual_seed(args.seed + rank)
    dtype = getattr(torch, args.dtype)
    device = torch.device("cuda", local_rank)
    local_input = torch.randn((args.m // world_size, args.n), device=device, dtype=dtype)
    # Only the TLE output needs the registered FlagCX allocator.
    with torch.cuda.use_mem_pool(mem_pool):
        tle_output = torch.empty((args.m, args.n), device=device, dtype=dtype)
    torch_output = torch.empty_like(tle_output)
    ctx = AllGatherContext(
        output=tle_output,
        dist_ctx=tle.create_dist_tensor(tle_output),
        mesh=tle.device_mesh(tle.MeshConfig(device=world_size)),
        world_size=world_size,
    )
    dist.all_gather_into_tensor(torch_output, local_input, group=group)
    tle_output.fill_(float("nan"))
    _synchronize_ranks(group)
    if rank == 0:
        print(f"Selecting TLE configuration: shape=({args.m}, {args.n}), dtype={args.dtype}, ranks={world_size}",
              flush=True)
    all_gather(local_input, ctx, autotune_pg=group)
    _check_equal(tle_output, torch_output, group, "Selected configuration")
    selected = dict(ctx.last_config)
    cache_hit = ctx.calls == 1
    launches = {
        "tle": lambda: all_gather.fn(local_input, ctx, **selected),
        "torch": lambda: dist.all_gather_into_tensor(torch_output, local_input, group=group),
    }
    _validate_back_to_back(local_input, tle_output, torch_output, launches["tle"], group)
    local_input.normal_().add_(rank)
    launches["torch"]()
    launches["tle"]()
    _check_equal(tle_output, torch_output, group, "Changed random inputs")
    if rank == 0:
        print(f"Correctness passed; selected={selected}; cache_hit={cache_hit}. Measuring...", flush=True)
    measurements = _measure_providers(launches, args, group)
    _check_equal(tle_output, torch_output, group, "After benchmark")
    torch_backend = dist.get_backend(group)
    # Cleanup is collective. Do not put it in a rank-local exception handler;
    # failures must propagate to torchrun.
    tle.cleanup_communicator()
    if rank == 0:
        print(
            f"TLE: {measurements['tle_us']:.3f} us | "
            f"Torch ({torch_backend}): {measurements['torch_us']:.3f} us | "
            f"speedup: {measurements['speedup']:.3f}x", flush=True)


if __name__ == "__main__":
    main()
