import triton.experimental.tle.language as tle
import pytest
import torch
import triton
import triton.language as tl
import torch.distributed as dist

DEVICE = tle.device_type
# MUSA rejects constexpr-folded absolute device addresses inside kernels.
_USE_RUNTIME_DEVICE_DPTR = DEVICE in ("musa", "mtgpu")

DEVICE_MESH = tle.device_mesh(tle.MeshConfig(device=2))
N = 8


@triton.jit()
def _barrier_d2d_kernel(out_ptr, device_dptr: tl.constexpr, mesh: tl.constexpr):
    pid = tl.program_id(0)
    local_rank = tle.shard_id(mesh, 'device', device_dptr=device_dptr)
    n_rank = mesh.shape[0]
    peer = (local_rank + 1) % n_rank  # noqa: F841

    remote_mem = tle.remote(
        device_dptr,
        space="device",
        dtype=tl.float32,
        shard_id=peer,
        offset=pid,
    )
    val = tl.load(remote_mem)
    tl.store(out_ptr + pid, val)
    tle.distributed_barrier(mesh, device_dptr=device_dptr, space="device")


@triton.jit(do_not_specialize=["mem_ptr", "comm_ptr"])
def _barrier_d2d_kernel_runtime(out_ptr, mem_ptr, comm_ptr, mesh: tl.constexpr):
    device_dptr = (mem_ptr, comm_ptr)
    pid = tl.program_id(0)
    local_rank = tle.shard_id(mesh, 'device', device_dptr=device_dptr)
    n_rank = mesh.shape[0]
    peer = (local_rank + 1) % n_rank  # noqa: F841

    remote_mem = tle.remote(
        device_dptr,
        space="device",
        dtype=tl.float32,
        shard_id=peer,
        offset=pid,
    )
    val = tl.load(remote_mem)
    tl.store(out_ptr + pid, val)
    tle.distributed_barrier(mesh, device_dptr=device_dptr, space="device")


def _ir_verify(output, device_dptr, grid, mem_ptr=None, comm_ptr=None):
    if _USE_RUNTIME_DEVICE_DPTR:
        compiled = _barrier_d2d_kernel_runtime.warmup(
            mem_ptr=mem_ptr,
            comm_ptr=comm_ptr,
            out_ptr=output,
            mesh=DEVICE_MESH,
            grid=(grid, ),
            num_ctas=1,
            num_warps=4,
        )
    else:
        compiled = _barrier_d2d_kernel.warmup(
            device_dptr=device_dptr,
            out_ptr=output,
            mesh=DEVICE_MESH,
            grid=(grid, ),
            num_ctas=1,
            num_warps=4,
        )
    assert "distributed_barrier" in compiled.asm["ttgir"]
    assert "remote_pointer" in compiled.asm["ttgir"]
    llir = compiled.asm.get("ptx", compiled.asm["llir"])
    assert "flagcxDevBarrierSync" in llir
    assert "flagcxGetIntraPointerC" in llir
    if _USE_RUNTIME_DEVICE_DPTR:
        # MUSA always-inlines FlagCX helpers, so GetIntraRank may only survive as
        # folded arithmetic; accept either the call symbol or barrier inline body.
        assert ("flagcxDevCommGetIntraRank" in llir) or ("flagcxTeamTagIntra" in llir)
    else:
        assert "flagcxDevCommGetIntraRank" in llir


def _runtime_verify(output, device_dptr, grid, rank, world_size, mem_ptr=None, comm_ptr=None):
    dist.barrier()
    if _USE_RUNTIME_DEVICE_DPTR:
        _barrier_d2d_kernel_runtime[grid](mem_ptr=mem_ptr, comm_ptr=comm_ptr, out_ptr=output, mesh=DEVICE_MESH)
    else:
        _barrier_d2d_kernel[grid](device_dptr=device_dptr, out_ptr=output, mesh=DEVICE_MESH)

    torch.get_device_module(DEVICE).synchronize()

    import sys
    peer_rank = (rank + 1) % world_size
    expected = torch.arange(N, dtype=torch.float32, device=DEVICE) + peer_rank * 1000
    if torch.allclose(output, expected):
        print(f"[Rank {rank}] [PASSED] read peer rank {peer_rank}")
        print(f"[Rank {rank}] sample output[:4] = {output[:4].tolist()}")
    else:
        print(f"[Rank {rank}] [FAILED] read peer rank {peer_rank}")
        print(f"[Rank {rank}] expected[:4] = {expected[:4].tolist()}")
        print(f"[Rank {rank}] output[:4] = {output[:4].tolist()}")
        sys.exit(1)

    tle.cleanup_communicator()


class TestD2DBarrier:

    @pytest.mark.skip_if_tle_unsupported("shard_id", "remote", "distributed_barrier")
    def test_tle_d2d_barrier(self):
        grid = (N, )

        mem_pool = tle.get_mem_pool()
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        with torch.get_device_module(DEVICE).use_mem_pool(mem_pool):
            x = (torch.arange(N, dtype=torch.float32, device=DEVICE) + rank * 1000).clone()

        device_dptr = tle.create_dist_tensor(x)
        mem_ptr = comm_ptr = None
        if _USE_RUNTIME_DEVICE_DPTR:
            mem_ptr, comm_ptr = tle.runtime_device_dptr(device_dptr)
        output = torch.zeros(N, dtype=torch.float32, device=DEVICE)

        _ir_verify(output, device_dptr, grid, mem_ptr=mem_ptr, comm_ptr=comm_ptr)

        _runtime_verify(output, device_dptr, grid, rank, world_size, mem_ptr=mem_ptr, comm_ptr=comm_ptr)


if __name__ == "__main__":
    TestD2DBarrier().test_tle_d2d_barrier()
