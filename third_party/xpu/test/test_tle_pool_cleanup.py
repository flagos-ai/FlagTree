"""Run under torchrun with two local XPU ranks and XSHMEM enabled."""

import os
import weakref
from unittest.mock import patch

import torch
import triton.experimental.tle.language as tle
from triton.experimental.tle.language import communication


def exercise_pool():
    pool = tle.get_mem_pool(backend="kccl")
    assert pool is not None and tle.get_mem_pool(backend="kccl") is pool
    refs = [weakref.ref(pool)]
    for size in (4096, 1024 * 1024):
        with torch.cuda.use_mem_pool(pool):
            tensor = torch.ones(size, dtype=torch.float16, device="cuda")
        tle.create_dist_tensor(tensor)
        refs.append(weakref.ref(tensor))
    return refs


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    refs = exercise_pool()
    assert all(ref() is not None for ref in refs)
    destroy = communication.flagcx.flagcxDevCommDestroy
    observed = []

    def checked_destroy(*args):
        observed.append(all(ref() is None for ref in refs))
        return destroy(*args)

    with patch.object(communication.flagcx, "flagcxDevCommDestroy", checked_destroy):
        tle.cleanup_communicator()
        tle.cleanup_communicator()
    assert observed == [True], "pool and tensors must be released before XSHMEM teardown"
    print("PASS XPU pool lifetime and idempotent cleanup", flush=True)


if __name__ == "__main__":
    main()
