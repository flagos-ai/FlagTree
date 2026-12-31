"""Compile the get-local-pe kernel up to TTIR and print it.

Enflame's pipeline sends TTIR text to `gcu-compiler-opt` for the TTGIR stage.
When that binary does not register the `tle` dialect, compilation stops with
"operation being parsed with an unregistered dialect"; the TTIR stage itself
already completed and can be inspected here.

Run under torchrun --nproc_per_node=2 with the FlagCX environment set (the
companion .sh does both).
"""

import os

import torch

if hasattr(torch, "gcu"):
    torch.cuda.use_mem_pool = torch.gcu.use_mem_pool
    torch.cuda.set_device = torch.gcu.set_device

import triton
import triton.language as tl

import triton.experimental.tle.language as tle

DEVICE = "gcu" if hasattr(torch, "gcu") else "cuda"
DEVICE_MODULE = torch.gcu if hasattr(torch, "gcu") else torch.cuda
DEVICE_MESH = tle.device_mesh(tle.MeshConfig(device=2))


@triton.jit
def _tle_local_pe_kernel(out_ptr, device_dptr: tl.constexpr, mesh: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)  # noqa: F841
    local_rank = tle.shard_id(mesh, "device", device_dptr=device_dptr)  # type: ignore[arg-type]
    n_rank = mesh.shape[0]  # type: ignore[attr-defined]
    peer = (local_rank + 1) % n_rank  # noqa: F841


def find_dumped_ttir():
    roots = [
        os.environ.get("TRITON_DUMP_DIR"),
        os.path.join(os.path.expanduser("~"), ".triton", "dump"),
    ]
    found = []
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                if name.endswith(".ttir"):
                    path = os.path.join(dirpath, name)
                    found.append((os.path.getmtime(path), path))
    found.sort()
    return found[-1][1] if found else None


def main():
    rank = int(os.environ.get("RANK", "0"))
    block = 64
    grid = 2
    N = 64

    with DEVICE_MODULE.use_mem_pool(tle.get_mem_pool()):
        x = torch.randn((N, N), dtype=torch.float32, device=DEVICE)
    y = torch.empty_like(x)
    device_dptr = tle.create_dist_tensor(x)
    print(f"[rank {rank}] tensors ready, ctx={device_dptr.get_packed_data()}", flush=True)

    try:
        compiled = _tle_local_pe_kernel.warmup(
            out_ptr=y,
            device_dptr=device_dptr,
            mesh=DEVICE_MESH,
            BLOCK=block,
            grid=(grid, ),
            num_ctas=1,
            num_warps=4,
        )
        print(f"[rank {rank}] COMPILED", flush=True)
        if rank == 0:
            print("---- ttir ----", flush=True)
            print(compiled.asm.get("ttir", ""), flush=True)
    except Exception as exc:
        print(f"[rank {rank}] COMPILE STOPPED: {type(exc).__name__}: {str(exc)[:1200]}", flush=True)
        if rank == 0:
            path = find_dumped_ttir()
            print(f"[rank 0] dumped ttir: {path}", flush=True)
            if path:
                with open(path, encoding="utf-8") as stream:
                    print(stream.read(), flush=True)
    finally:
        tle.cleanup_communicator()


if __name__ == "__main__":
    main()
