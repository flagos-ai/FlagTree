"""MetaX expectation: barrier spaces this backend cannot lower are rejected.

The communicator spaces (space="device"/"inter"/"world") are the supported path
and are covered by python/test/tle/unit/test_tle_d2d_barrier.py. The other
spaces need NVIDIA machinery and MetaX has no lowering for them, so a kernel
that requests one has to be rejected while lowering instead of emitting wrong
code or leaving the op to die later inside the external mlir-opt/mlir-translate
step.

The grid space is currently the only one reachable from user code without exotic
meshes: a mesh with a finest-grained "block" axis and no "cluster" axis makes the
language layer pick it. Cluster and submesh spaces need sliced meshes and can be
added here as further cases.
"""

import os

import pytest

import torch
import torch.distributed as dist

import triton
import triton.language as tl
import triton.experimental.tle.language as tle

DEVICE = tle.device_type
N = 8

# "block" axis and no "cluster" axis => _mesh_uses_grid_barrier() picks the grid
# barrier, which needs NVVM block/grid ids on the lowering side.
GRID_MESH = tle.device_mesh({"block": [("block_0", 2)]})

# Triton surfaces "the pass pipeline failed" for a rejected op, while a leaked op
# fails later inside the external MLIR text tools. These are the substrings that
# tell the two apart; the op-level diagnostic itself is printed to stderr.
REJECTED_SUBSTRINGS = ("PassManager::run failed", "failed to legalize")
LEAK_SUBSTRINGS = ("unregistered dialect", "Internal Triton translate", "Internal Triton mlir opt error")


@triton.jit()
def _grid_barrier_kernel(out_ptr, device_dptr: tl.constexpr, mesh: tl.constexpr):
    pid = tl.program_id(0)
    tl.store(out_ptr + pid, tl.full((), 1.0, tl.float32))
    tle.distributed_barrier(mesh, device_dptr=device_dptr)


def _compile_grid_barrier(out_ptr, device_dptr):
    return _grid_barrier_kernel.warmup(
        out_ptr=out_ptr,
        device_dptr=device_dptr,
        mesh=GRID_MESH,
        grid=(N, ),
        num_ctas=1,
        num_warps=4,
    )


class TestDistributedBarrierUnsupportedSpace:

    def test_grid_space_is_rejected_without_nv_support(self):
        # The barriers need a FlagCX communicator, which is created lazily by
        # get_mem_pool(), so there is no process group to inspect yet. Key off the
        # launcher environment instead: the single-process suites collect this
        # file and must skip cleanly.
        if int(os.environ.get("WORLD_SIZE", "1")) < 2:
            pytest.skip("requires a 2-rank launcher (torch.distributed.run --nproc-per-node=2)")
        mem_pool = tle.get_mem_pool()
        rank = dist.get_rank()
        with torch.get_device_module(DEVICE).use_mem_pool(mem_pool):
            seed = torch.ones(N, dtype=torch.float32, device=DEVICE)

        device_dptr = tle.create_dist_tensor(seed)
        # Allocated outside use_mem_pool: only the registered buffer has to come
        # from the pool, and the result never is registered.
        out = torch.zeros(N, dtype=torch.float32, device=DEVICE)

        try:
            try:
                compiled = _compile_grid_barrier(out, device_dptr)
            except Exception as exc:  # noqa: BLE001 - the failing stage is the assertion
                message = str(exc)
                # The grid barrier needs hardware block/grid ids and TLE-allocated
                # global scratch, neither of which this backend provides, so the
                # conversion has to reject it. What must not happen is the op being
                # left in place and dying in the external MLIR text tools.
                leaked = [leak for leak in LEAK_SUBSTRINGS if leak in message]
                rejected = [pat for pat in REJECTED_SUBSTRINGS if pat in message]
                assert not leaked, ("the op leaked past the TritonGPU->LLVM conversion instead "
                                    f"of being rejected during lowering: {message}")
                assert rejected, (f"compilation failed for an unexpected reason: {message}")
                print(f"[Rank {rank}] [PASSED] grid space rejected at lowering: "
                      f"{message.strip().splitlines()[0][:160]}")
            else:
                # A backend that implements this space must lower it away.
                ttgir = compiled.asm.get("ttgir", "")
                assert "distributed_barrier" not in ttgir, (
                    "grid barrier compilation succeeded but the op was not lowered")
                print(f"[Rank {rank}] grid space is supported on this backend, skip")
                pytest.skip("grid distributed_barrier is supported on this backend")
        finally:
            tle.cleanup_communicator()


if __name__ == "__main__":
    TestDistributedBarrierUnsupportedSpace().test_grid_space_is_rejected_without_nv_support()
