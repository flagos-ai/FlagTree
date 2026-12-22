"""Minimal intra signal: one remote inc from each rank, no wait, no world."""

import os

import torch
import torch.distributed as dist
import triton
import triton.language as tl

import triton.experimental.tle.language as tle

from _common import DEVICE, DEVICE_MODULE, synchronize

MESH = tle.device_mesh(tle.MeshConfig(device=2))


@triton.jit
def signal_kernel(result_ptr, device_dptr: tl.constexpr, peer: tl.constexpr, context_id: tl.constexpr,
                  space: tl.constexpr):
    tle.signal(device_dptr, peer, slot_id=0, op="inc", space=space,
               group_kind="block", context_id=context_id)  # type: ignore[arg-type]
    tl.store(result_ptr, 7)


def main():
    pool = tle.get_mem_pool()
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world_size = dist.get_world_size()
    DEVICE_MODULE.set_device(local_rank)
    with DEVICE_MODULE.use_mem_pool(pool):
        backing = torch.tensor([rank], dtype=torch.int32, device=DEVICE)
    device_dptr = tle.create_dist_tensor(backing)
    result = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    peer = (local_rank + 1) % world_size
    context_id = int(os.environ.get("SIGNAL_CTX", "0"))
    dist.barrier()
    space = os.environ.get("SIGNAL_SPACE", "intra_node")
    signal_kernel[(1,)](result, device_dptr=device_dptr, peer=peer, context_id=context_id, space=space,
                        num_ctas=1, num_warps=4)
    synchronize()
    print(f"[Rank {rank}] signal space={space} ctx={context_id} peer={peer} result={result.item()}",
          flush=True)
    tle.cleanup_communicator()


if __name__ == "__main__":
    main()
