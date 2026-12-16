"""Single-node multi-GPU performance benchmark for PPU TLE-Lite primitives.

This measures the primitives that are actually runnable on the PPU backend
(tutorial 09's persistent TMA GEMM+RS requires SM90 and is skipped on PPU):

  * device-space ``tle.remote`` read bandwidth (ring)
  * device-space ``tle.remote`` write bandwidth (ring)
  * ``tle.signal`` / ``tle.signal_wait`` ring ping-pong latency + payload BW
  * device-space and single-node world-space ``tle.distributed_barrier``
    latency

Run with torchrun on one node (the shared launcher applies the validated PPU
FlagCX defaults)::

    NPROC_PER_NODE=4 bash bench_tle_distributed.sh

Sizes are per rank.  "aggregate" bandwidth counts every rank's traffic
concurrently and divides by the slowest rank's time (conservative).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import torch
import torch.distributed as dist
import triton
import triton.language as tl

import triton.experimental.tle.language as tle

BLOCK = 4096
CTAS = 64
WRITE_BARRIER_INDEX = 5
DEVICE_BARRIER_INDEX = 6
WORLD_BARRIER_INDEX = 7


@triton.jit
def _local_copy(dst, src, src_off: tl.constexpr, dst_off: tl.constexpr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    chunk = (n + nprog - 1) // nprog
    start = pid * chunk
    end = tl.minimum(start + chunk, n)
    for off in range(start, end, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < end
        vals = tl.load(src + src_off + offs, mask=mask)
        tl.store(dst + dst_off + offs, vals, mask=mask)


@triton.jit
def _remote_read(dst, ctx: tl.constexpr, peer: tl.constexpr, src_off: tl.constexpr, dst_off: tl.constexpr, n,
                 BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    chunk = (n + nprog - 1) // nprog
    start = pid * chunk
    end = tl.minimum(start + chunk, n)
    remote = tle.remote(ctx, space="device", dtype=tl.float32, shard_id=peer, offset=src_off)
    for off in range(start, end, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < end
        vals = tl.load(remote + offs, mask=mask, volatile=True)
        tl.store(dst + dst_off + offs, vals, mask=mask)


@triton.jit
def _remote_write(ctx: tl.constexpr, peer: tl.constexpr, dst_off: tl.constexpr, n, BLOCK: tl.constexpr,
                  RANK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    chunk = (n + nprog - 1) // nprog
    start = pid * chunk
    end = tl.minimum(start + chunk, n)
    remote = tle.remote(ctx, space="device", dtype=tl.float32, shard_id=peer, offset=dst_off)
    for off in range(start, end, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < end
        vals = (offs % 1024).to(tl.float32) + RANK * 100000.0
        tl.store(remote + offs, vals, mask=mask)


@triton.jit
def _barrier_loop(ctx: tl.constexpr, mesh: tl.constexpr, rounds, SPACE: tl.constexpr, INDEX: tl.constexpr,
                  CONTEXT: tl.constexpr):
    for _ in range(rounds):
        tle.distributed_barrier(mesh, device_dptr=ctx, space=SPACE, barrier_kind="sync", group_kind="block",
                                index=INDEX, context_id=CONTEXT, order="acqrel", memory_scope="system")


@triton.jit
def _signal_latency(ctx: tl.constexpr, peer: tl.constexpr, base, rounds, SLOT: tl.constexpr):
    for r in range(rounds):
        tle.signal(ctx, peer, slot_id=SLOT, op="inc", space="intra_node", group_kind="block")
        tle.signal_wait(ctx, slot_id=SLOT, wait_kind="signal", target=base + r + 1, group_kind="block", order="acquire")


@triton.jit
def _signal_payload(buf, ctx: tl.constexpr, peer: tl.constexpr, sender: tl.constexpr, base, rounds, n,
                    BLOCK: tl.constexpr, PAY_OFF: tl.constexpr, ACC_OFF: tl.constexpr, RANK: tl.constexpr,
                    SLOT: tl.constexpr, CHECK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((), tl.float32)
    for r in range(rounds):
        round_f = r.to(tl.float32)
        for start in range(0, n, BLOCK):
            req = start + offs
            mask = req < n
            vals = req.to(tl.float32) + RANK * 100000.0 + round_f * 1000.0
            tl.store(buf + PAY_OFF + req, vals, mask=mask)

        tle.signal(ctx, peer, slot_id=SLOT, op="inc", space="intra_node", group_kind="block")
        tle.signal_wait(ctx, slot_id=SLOT, wait_kind="signal", target=base + r + 1, group_kind="block", order="acquire")

        remote = tle.remote(ctx, space="device", dtype=tl.float32, shard_id=sender, offset=PAY_OFF)
        for start in range(0, n, BLOCK):
            req = start + offs
            mask = req < n
            loaded = tl.load(remote + req, mask=mask, other=0.0, volatile=True)
            if CHECK:
                expected = req.to(tl.float32) + sender * 100000.0 + round_f * 1000.0
                acc += tl.sum(tl.where(mask, (loaded != expected).to(tl.float32), 0.0))
            else:
                acc += tl.sum(loaded, axis=0)
    tl.store(buf + ACC_OFF, acc)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes-mb", type=str, default="1,4,16,64",
                        help="per-rank payload sizes in MiB for bandwidth tests (default: 1,4,16,64)")
    parser.add_argument("--payload-mb", type=str, default="0.001,1,4",
                        help="per-rank payload sizes in MiB for signal ping-pong (default: 0.001,1,4)")
    parser.add_argument("--warmup", type=int, default=5, help="warmup launches per sample set")
    parser.add_argument("--iters", type=int, default=20, help="timed launches per bandwidth sample")
    parser.add_argument("--signal-rounds", type=int, default=2000, help="rounds per signal latency sample")
    parser.add_argument("--payload-rounds", type=int, default=100, help="rounds per signal payload sample")
    parser.add_argument("--barrier-rounds", type=int, default=1000, help="rounds per barrier sample")
    parser.add_argument("--output", type=str, default="", help="optional JSON output path (rank 0)")
    return parser.parse_args(argv)


def _event_times(fn, warmup: int, iters: int):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return times


def _gather_times(times, world_size):
    gathered = [None] * world_size
    dist.all_gather_object(gathered, times)
    return gathered


def _median(values):
    return statistics.median(values)


def _fmt_bytes(num_bytes):
    if num_bytes < (1 << 20):
        return f"{num_bytes / 1024:.1f} KiB"
    return f"{num_bytes / (1 << 20):.1f} MiB"


def main():
    args = _parse_args()
    sizes_mb = [float(x) for x in args.sizes_mb.split(",") if x]
    payload_mb = [float(x) for x in args.payload_mb.split(",") if x]
    if not sizes_mb or not payload_mb:
        raise SystemExit("--sizes-mb and --payload-mb must not be empty")
    if min(sizes_mb + payload_mb) <= 0:
        raise SystemExit("payload sizes must be positive")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    tle.init_communicator()
    if not dist.is_initialized():
        raise SystemExit("run this script through torchrun")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
    if world_size != local_world_size:
        raise SystemExit("this benchmark is single-node only")
    if world_size < 2:
        raise SystemExit("need at least two ranks")

    peer = (rank + 1) % world_size
    sender = (rank - 1) % world_size
    max_mb = max(sizes_mb + payload_mb)
    max_n = int(max_mb * (1 << 20) / 4)
    src_off = 0
    dst_off = max_n
    write_off = 2 * max_n
    pay_off = 3 * max_n
    acc_off = 4 * max_n
    total_n = 4 * max_n + 64

    with torch.cuda.use_mem_pool(tle.get_mem_pool()):
        buf = torch.empty(total_n, dtype=torch.float32, device="cuda")
    index = torch.arange(max_n, dtype=torch.float32, device="cuda")
    buf[src_off:src_off + max_n] = index % 1024 + rank * 100000.0
    buf[dst_off:dst_off + max_n] = -1.0
    buf[write_off:write_off + max_n] = -1.0
    buf[pay_off:pay_off + max_n] = 0.0
    del index

    ctx = tle.create_dist_tensor(buf)
    device_mesh = tle.device_mesh(tle.MeshConfig(device=world_size))
    world_mesh = tle.device_mesh(tle.MeshConfig(node=1, device=world_size))

    results = {
        "world_size": world_size,
        "sizes_mb": sizes_mb,
        "payload_mb": payload_mb,
        "local_copy_gbps": {},
        "remote_read_gbps": {},
        "remote_read_aggregate_gbps": {},
        "remote_write_gbps": {},
        "remote_write_aggregate_gbps": {},
        "torch_all_reduce_gbps": {},
        "torch_reduce_scatter_gbps": {},
        "signal_latency_us": {},
        "signal_payload_gbps": {},
        "signal_payload_aggregate_gbps": {},
        "barrier_us": {},
    }

    def bandwidth_result(name, n_elems, medians_by_rank, aggregate=False, rounds=1):
        bytes_per_rank = n_elems * 4
        per_rank = [bytes_per_rank * rounds / (t / 1e3) / 1e9 for t in medians_by_rank]
        wire_gbps = sum(per_rank)
        aggregate_gbps = world_size * bytes_per_rank * rounds / (max(medians_by_rank) / 1e3) / 1e9
        if rank == 0:
            print(
                f"  {name} {_fmt_bytes(bytes_per_rank):>10}  "
                f"per-rank min/med/max={min(per_rank):7.2f}/{_median(per_rank):7.2f}/{max(per_rank):7.2f} GB/s"
                f"  ranks=[{', '.join(f'{v:.1f}' for v in per_rank)}]"
                f"  sum={wire_gbps:7.2f} GB/s" + (f"  wall-aggregate={aggregate_gbps:7.2f} GB/s" if aggregate else ""),
                flush=True)
        aggregate_key = f"{name}_aggregate_gbps"
        if aggregate and aggregate_key in results:
            results[aggregate_key][n_elems] = aggregate_gbps
        results.setdefault(f"{name}_per_rank_gbps", {})[n_elems] = per_rank
        results.setdefault(f"{name}_wire_gbps", {})[n_elems] = wire_gbps
        return per_rank

    # ---------------------------------------------------------------- correctness
    small_n = 4096
    _remote_read[(1, )](buf, ctx, peer, src_off, dst_off, small_n, BLOCK, num_warps=8)
    torch.cuda.synchronize()
    expected_read = torch.arange(small_n, dtype=torch.float32, device="cuda") % 1024 + peer * 100000.0
    if not torch.equal(buf[dst_off:dst_off + small_n], expected_read):
        raise AssertionError(f"[rank {rank}] remote read correctness failed")

    dist.barrier()
    _remote_write[(1, )](ctx, peer, write_off, small_n, BLOCK, rank, num_warps=8)
    _barrier_loop[(1, )](ctx, device_mesh, 1, "device", WRITE_BARRIER_INDEX, 0, num_warps=4)
    torch.cuda.synchronize()
    dist.barrier()
    expected_write = torch.arange(small_n, dtype=torch.float32, device="cuda") % 1024 + sender * 100000.0
    if not torch.equal(buf[write_off:write_off + small_n], expected_write):
        raise AssertionError(f"[rank {rank}] remote write correctness failed")
    if rank == 0:
        print("correctness: remote read/write PASS", flush=True)

    signal_base = {}

    def run_payload_signal(n_elems, slot, rounds, check):
        base = signal_base.get(slot, 0)
        k = _signal_payload[(1, )](buf, ctx, peer, sender, base, rounds, n_elems, BLOCK, pay_off, acc_off, rank, slot,
                                   check, num_warps=4)
        return k, base

    # Validate the signal payload path once with one round (no overwrite race).
    for slot, mb in enumerate(payload_mb):
        n_elems = int(mb * (1 << 20) / 4)
        if n_elems <= 0:
            n_elems = 1
        kernel, base = run_payload_signal(n_elems, slot, 1, True)
        torch.cuda.synchronize()
        if buf[acc_off].item() != 0:
            raise AssertionError(f"[rank {rank}] signal payload correctness failed at {mb} MiB")
        signal_base[slot] = base + 1
    if rank == 0:
        print("correctness: signal payload PASS", flush=True)

    # ---------------------------------------------------------------- local copy
    if rank == 0:
        print("\nlocal copy (reference):", flush=True)
    for mb in sizes_mb:
        n = int(mb * (1 << 20) / 4)
        grid = (min(CTAS, triton.cdiv(n, BLOCK)), )
        times = _event_times(lambda: _local_copy[grid](buf, buf, src_off, dst_off, n, BLOCK, num_warps=8), args.warmup,
                             args.iters)
        gathered = _gather_times(times, world_size)
        medians = [_median(t) for t in gathered]
        per_rank = bandwidth_result("local_copy", n, medians)
        results["local_copy_gbps"][n] = _median(per_rank)
        dist.barrier()

    # ---------------------------------------------------------------- remote read
    if rank == 0:
        print("\nremote read (device space, ring, volatile):", flush=True)
    for mb in sizes_mb:
        n = int(mb * (1 << 20) / 4)
        grid = (min(CTAS, triton.cdiv(n, BLOCK)), )
        times = _event_times(lambda: _remote_read[grid](buf, ctx, peer, src_off, dst_off, n, BLOCK, num_warps=8),
                             args.warmup, args.iters)
        gathered = _gather_times(times, world_size)
        medians = [_median(t) for t in gathered]
        per_rank = bandwidth_result("remote_read", n, medians, aggregate=True)
        results["remote_read_gbps"][n] = _median(per_rank)
        dist.barrier()

    # ---------------------------------------------------------------- remote write
    if rank == 0:
        print("\nremote write (device space, ring, + completion barrier):", flush=True)
    for mb in sizes_mb:
        n = int(mb * (1 << 20) / 4)
        grid = (min(CTAS, triton.cdiv(n, BLOCK)), )

        def run_write():
            _remote_write[grid](ctx, peer, write_off, n, BLOCK, rank, num_warps=8)
            _barrier_loop[(1, )](ctx, device_mesh, 1, "device", WRITE_BARRIER_INDEX, 0, num_warps=4)

        times = _event_times(run_write, args.warmup, args.iters)
        gathered = _gather_times(times, world_size)
        medians = [_median(t) for t in gathered]
        per_rank = bandwidth_result("remote_write", n, medians, aggregate=True)
        results["remote_write_gbps"][n] = _median(per_rank)
        dist.barrier()

    # ---------------------------------------------------------------- torch baselines
    if rank == 0:
        print("\ntorch collectives (reference):", flush=True)
    for mb in sizes_mb:
        n = int(mb * (1 << 20) / 4)
        x = torch.ones(n, dtype=torch.float32, device="cuda")
        times = _event_times(lambda: dist.all_reduce(x), args.warmup, args.iters)
        gathered = _gather_times(times, world_size)
        medians = [_median(t) for t in gathered]
        per_rank = bandwidth_result("torch_all_reduce", n, medians, aggregate=True)
        results["torch_all_reduce_gbps"][n] = _median(per_rank)
        dist.barrier()

        inp = torch.ones(world_size * n, dtype=torch.float32, device="cuda")
        out = torch.empty(n, dtype=torch.float32, device="cuda")
        times = _event_times(lambda: dist.reduce_scatter_tensor(out, inp), args.warmup, args.iters)
        gathered = _gather_times(times, world_size)
        medians = [_median(t) for t in gathered]
        per_rank = bandwidth_result("torch_reduce_scatter", world_size * n, medians, aggregate=True)
        results["torch_reduce_scatter_gbps"][n] = _median(per_rank)
        del x, inp, out
        dist.barrier()

    # ---------------------------------------------------------------- signal latency
    if rank == 0:
        print("\nsignal / signal_wait ring ping-pong (intra_node, block):", flush=True)
    latency_slot = 0
    base = signal_base.get(latency_slot, 0)
    times = _event_times(lambda: _signal_latency[(1, )](ctx, peer, base, args.signal_rounds, latency_slot, num_warps=4),
                         args.warmup, args.iters)
    signal_base[latency_slot] = base + args.signal_rounds * (args.warmup + args.iters)
    gathered = _gather_times(times, world_size)
    us_per_round = [t / args.signal_rounds * 1000.0 for t in (_median(g) for g in gathered)]
    if rank == 0:
        print(
            f"  payload 0 B  min/med/max={min(us_per_round):8.3f}/{_median(us_per_round):8.3f}/"
            f"{max(us_per_round):8.3f} us/round", flush=True)
    results["signal_latency_us"][0] = _median(us_per_round)
    dist.barrier()

    for slot, mb in enumerate(payload_mb):
        n = max(1, int(mb * (1 << 20) / 4))
        nbytes = n * 4
        base = signal_base.get(slot, 0)
        total_rounds = args.payload_rounds

        def run_payload():
            _signal_payload[(1, )](buf, ctx, peer, sender, base, total_rounds, n, BLOCK, pay_off, acc_off, rank, slot,
                                   False, num_warps=4)

        times = _event_times(run_payload, args.warmup, args.iters)
        signal_base[slot] = base + total_rounds * (args.warmup + args.iters)
        gathered = _gather_times(times, world_size)
        medians = [_median(g) for g in gathered]
        per_rank = bandwidth_result("signal_payload", n, medians, aggregate=True, rounds=total_rounds)
        results["signal_payload_gbps"][n] = _median(per_rank)
        dist.barrier()

    # ---------------------------------------------------------------- barriers
    if rank == 0:
        print("\nbarrier (sync, block group):", flush=True)
    for name, mesh, space, index in (("device", device_mesh, "device", DEVICE_BARRIER_INDEX),
                                     ("world", world_mesh, "world", WORLD_BARRIER_INDEX)):
        times = _event_times(lambda: _barrier_loop[(1, )](ctx, mesh, args.barrier_rounds, space, index, 0, num_warps=4),
                             args.warmup, args.iters)
        gathered = _gather_times(times, world_size)
        us_per_round = [t / args.barrier_rounds * 1000.0 for t in (_median(g) for g in gathered)]
        if rank == 0:
            print(
                f"  {name:6s} min/med/max={min(us_per_round):8.3f}/{_median(us_per_round):8.3f}/"
                f"{max(us_per_round):8.3f} us", flush=True)
        results["barrier_us"][space] = _median(us_per_round)
        dist.barrier()

    if rank == 0:
        print("\n=== summary ===", flush=True)
        for key in ("local_copy_gbps", "remote_read_gbps", "remote_read_aggregate_gbps", "remote_write_gbps",
                    "remote_write_aggregate_gbps", "torch_all_reduce_gbps", "torch_reduce_scatter_gbps",
                    "signal_payload_gbps", "signal_payload_aggregate_gbps"):
            values = results[key]
            print(f"{key}: " + ", ".join(f"{n * 4 / (1 << 20):.0f}MiB={v:.2f}" for n, v in values.items()), flush=True)
        print("signal_latency_us: " + ", ".join(f"{k}={v:.3f}" for k, v in results["signal_latency_us"].items()),
              flush=True)
        print("barrier_us: " + ", ".join(f"{k}={v:.3f}" for k, v in results["barrier_us"].items()), flush=True)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as fh:
                json.dump(results, fh, indent=2)
            print(f"wrote {args.output}", flush=True)

    tle.cleanup_communicator()


if __name__ == "__main__":
    main()
