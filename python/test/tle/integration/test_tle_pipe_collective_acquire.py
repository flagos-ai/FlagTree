# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""A reusable pipe cannot recycle a slot while part of a role is acquiring it."""

from itertools import pairwise

import pytest
import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit(noinline=True)
def _write_slot(writer, step):
    # Only the first warp stores data, but all four warps acquire the slot.
    lanes = tl.arange(0, 32)
    slot = writer.acquire(step)
    tl.store(tle.gpu.local_ptr(slot.data), step * 32 + lanes)
    writer.commit(step)


@triton.jit
def _produce(writer):
    for step in range(4):
        _write_slot(writer, step)


@triton.jit
def _consume(reader, output):
    lanes = tl.arange(0, 32)
    for step in range(4):
        ready = reader.wait(step)
        tl.store(output + step * 32 + lanes, tl.load(tle.gpu.local_ptr(ready.slot.data)))
        reader.release(step)


@triton.jit
def _ring(output):
    storage = tle.gpu.alloc([1, 32], dtype=tl.int32, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    pipe = tle.pipe(capacity=1, data=storage)
    tle.gpu.warp_specialize([(_produce, (pipe.writer(), )), (_consume, (pipe.reader(), output))], [1], [24])


@pytest.mark.skip_if_tle_unsupported("pipe", "gpu.warp_specialize")
def test_reusable_pipe_acquire_is_collective():
    if not torch.cuda.is_available() or torch.version.cuda is None or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("requires NVIDIA Hopper")
    output = torch.full((128, ), -1, dtype=torch.int32, device="cuda")
    kernel = _ring[(1, )](output, num_warps=4)
    assert "_write_slot" in kernel.asm["llir"]
    ttgir = kernel.asm["ttgir"].splitlines()
    assert any("ttng.wait_barrier" in wait and "async_task_id = array<i32: 0>" in wait
               and barrier.lstrip().startswith("ttg.local_barrier") for wait, barrier in pairwise(ttgir))
    torch.testing.assert_close(output, torch.arange(128, dtype=torch.int32, device="cuda"), atol=0, rtol=0)
