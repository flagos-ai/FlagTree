"""Single-GPU MUSA smoke for TLE grid distributed_barrier."""
import sys

import torch
import torch_musa  # noqa: F401 — registers torch.musa
import triton
import triton.language as tl
import triton.experimental.tle.language as tle

DEVICE = "musa"
GRID = 4
MESH = tle.device_mesh({"block": [("block_x", GRID)]})


@triton.jit
def _grid_barrier_counter(counter_ptr, out_ptr, mesh: tl.constexpr):
    pid = tl.program_id(0)
    tl.atomic_add(counter_ptr, 1)
    tle.distributed_barrier(mesh)
    seen = tl.load(counter_ptr)
    tl.store(out_ptr + pid, seen)


def main():
    print(f"DEVICE={DEVICE} GRID={GRID}", flush=True)

    def alloc_fn(size, alignment, stream):
        return torch.zeros(size, device=DEVICE, dtype=torch.int8)

    triton.set_allocator(alloc_fn)
    counter = torch.zeros((1,), device=DEVICE, dtype=torch.int32)
    out = torch.empty((GRID,), device=DEVICE, dtype=torch.int32)

    compiled = _grid_barrier_counter.warmup(
        counter,
        out,
        mesh=MESH,
        grid=(GRID,),
        num_ctas=1,
        num_warps=4,
    )
    meta = compiled.metadata
    print(
        f"launch_cooperative_grid={getattr(meta, 'launch_cooperative_grid', None)} "
        f"cluster_dims={getattr(meta, 'cluster_dims', None)} "
        f"global_scratch_size={getattr(meta, 'global_scratch_size', None)}",
        flush=True,
    )
    asm = compiled.asm
    ttgir = asm.get("ttgir", "")
    llir = asm.get("llir", asm.get("ptx", ""))
    has_grid = 'group_kind = "grid"' in ttgir
    has_atomic = "atomicrmw" in llir.lower()
    print(f"ttgir has group_kind grid: {has_grid}", flush=True)
    print(f"llir has atomicrmw: {has_atomic}", flush=True)

    print("launching...", flush=True)
    _grid_barrier_counter[(GRID,)](
        counter,
        out,
        mesh=MESH,
        num_ctas=1,
        num_warps=4,
    )
    torch.get_device_module(DEVICE).synchronize()
    print(f"counter={int(counter.item())} out={out.tolist()}", flush=True)
    if int(counter.item()) != GRID or not bool(torch.all(out == GRID)):
        print("FAILED", flush=True)
        sys.exit(1)
    print("PASSED", flush=True)


if __name__ == "__main__":
    main()
