"""Two-node, one-MUSA-device-per-node FlagCX regression. Run with torchrun on both nodes."""

import os

import triton
import triton.language as tl
import triton.experimental.tle.language as tle


@triton.jit
def exchange(a, b, c, peer, ctx_c: tl.constexpr, ctx_b: tl.constexpr, ctx_a: tl.constexpr, A_PUT: tl.constexpr,
             B_PUT: tl.constexpr, USE_C: tl.constexpr, BLOCK: tl.constexpr):
    # Register and pass C first, but use A first. Each copy must use its own window.
    ra = tle.remote(ctx_a, shard_id=peer, space="node", dtype=tl.float32)
    rb = tle.remote(ctx_b, shard_id=peer, space="node", dtype=tl.float32)
    offsets = tl.arange(0, BLOCK)
    if A_PUT:
        tl.store(ra + BLOCK + offsets, tl.load(a + offsets))
    else:
        tl.store(a + BLOCK + offsets, tl.load(ra + offsets))
    if B_PUT:
        tl.store(rb + BLOCK + offsets, tl.load(b + offsets))
    else:
        tl.store(b + BLOCK + offsets, tl.load(rb + offsets))
    if USE_C:
        rc = tle.remote(ctx_c, shard_id=peer, space="node", dtype=tl.float32)
        tl.store(c + BLOCK + offsets, tl.load(rc + offsets))


@triton.jit
def plain(x, BLOCK: tl.constexpr):
    tl.store(x + tl.arange(0, BLOCK), 7.0)


def main():
    import torch
    import torch.distributed as dist
    import torch_musa  # noqa: F401

    if int(os.environ["WORLD_SIZE"]) != 2 or int(os.environ["LOCAL_WORLD_SIZE"]) != 1:
        raise RuntimeError("Use torchrun with two nodes and one process per node")
    rounds = int(os.environ.get("ROUNDS", "10"))
    if rounds < 1:
        raise ValueError("ROUNDS must be positive")
    pool = tle.get_mem_pool()
    device = torch.get_device_module(tle.device_type)
    rank = dist.get_rank()
    peer = 1 - rank
    block = 64
    try:
        local = torch.empty(block, device=tle.device_type, dtype=torch.float32)
        plain[(1, )](local, block)
        device.synchronize()
        with device.use_mem_pool(pool):
            buffers = [torch.empty(2 * block, device=tle.device_type, dtype=torch.float32) for _ in range(3)]
        contexts = [tle.create_dist_tensor(buf) for buf in reversed(buffers)]
        inputs = torch.arange(block, device=tle.device_type, dtype=torch.float32)

        def pattern(owner, index, step):
            return inputs * (index + 1) + 10000 * owner + 1000 * (index + 1) + step

        cases = [(True, False, False), (True, True, False), (False, False, False), (True, False, True)]
        for iteration in range(rounds):
            for case, flags in enumerate(cases):
                step = iteration * len(cases) + case
                for i, buf in enumerate(buffers):
                    buf[:block].copy_(pattern(rank, i, step))
                    buf[block:].fill_(-1)
                local.zero_()
                device.synchronize()
                dist.barrier()
                compiled = exchange[(1, )](*buffers, peer, *contexts, *flags, block, num_warps=4, num_ctas=1)
                plain[(1, )](local, block)
                device.synchronize()
                dist.barrier()
                device.synchronize()
                used = 3 if flags[2] else 2
                ok = bool((local == 7).all().item())
                for i, buf in enumerate(buffers):
                    expected = pattern(peer, i, step) if i < used else torch.full_like(inputs, -1)
                    if not torch.equal(buf[block:], expected) or not torch.equal(buf[:block], pattern(rank, i, step)):
                        print(
                            f"rank={rank} step={step} buffer={i} got={buf[block:block + 4].tolist()} "
                            f"expected={expected[:4].tolist()}", flush=True)
                        ok = False
                if not iteration:
                    print(
                        f"rank={rank} flags={flags} handles={compiled.metadata.flagcx_handles} "
                        f"bindings={compiled.metadata.tle_remote_buffer_bindings}", flush=True)
                result = torch.tensor([int(ok)], device=tle.device_type, dtype=torch.int32)
                dist.all_reduce(result, op=dist.ReduceOp.MIN)
                if not result.item():
                    raise AssertionError(f"multi-ctx failed at step {step}, flags={flags}")
            print(f"rank={rank} multi-ctx round {iteration + 1}/{rounds} PASSED", flush=True)
    finally:
        tle.cleanup_communicator()


if __name__ == "__main__":
    main()
