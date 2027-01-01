# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Check actual NVIDIA shared memory addresses, including across calls."""

import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle


@triton.jit(noinline=True)
def _aligned_arena(output, addresses, ALIGNMENT: tl.constexpr):
    # The larger live buffer goes first and ends at an unaligned offset.
    guard = tle.gpu.alloc([4112], tl.uint8, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    guard_view = tle.gpu.alloc([1], tl.uint8, scope=tle.gpu.smem, alias=guard, nv_mma_shared_layout=False)
    guard_ptr = tle.gpu.local_ptr(guard_view, (0, ))
    tl.store(guard_ptr, 7)
    arena = tle.gpu.alloc([4096], tl.uint8, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=False,
                          alignment_bytes=ALIGNMENT)
    view = tle.gpu.alloc([128], tl.int32, layout=None, scope=tle.gpu.smem, alias=arena, alias_offset_bytes=1024,
                         nv_mma_shared_layout=False)
    i = tl.arange(0, 128)
    pointers = tle.gpu.local_ptr(view, (i, ), (128, ))
    tl.store(pointers, i * 3)
    tl.debug_barrier()
    tl.store(output + i, tl.load(pointers))
    tl.store(addresses, tle.gpu.local_ptr(arena, (0, )).to(tl.int64))
    tl.store(addresses + 1, tle.gpu.local_ptr(view, (0, )).to(tl.int64))
    tl.store(addresses + 2, tl.load(guard_ptr).to(tl.int64))


@triton.jit
def _call_aligned_arena(output, addresses, ALIGNMENT: tl.constexpr):
    # Keep a larger buffer live across the call so the frame cannot start at zero.
    guard = tle.gpu.alloc([16400], tl.uint8, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    view = tle.gpu.alloc([1], tl.uint8, scope=tle.gpu.smem, alias=guard, nv_mma_shared_layout=False)
    ptr = tle.gpu.local_ptr(view, (0, ))
    tl.store(ptr, 31)
    _aligned_arena(output, addresses, ALIGNMENT)
    tl.store(addresses + 3, tl.load(ptr).to(tl.int64))


@pytest.mark.parametrize("alignment", (1024, 2048, 4096))
@pytest.mark.parametrize("via_call", [False, True], ids=["direct", "noinline"])
def test_shared_arena_addresses(alignment, via_call):
    if not torch.cuda.is_available() or triton.runtime.driver.active.get_current_target().backend != "cuda":
        pytest.skip("requires the NVIDIA CUDA backend")
    out = torch.empty((128, ), device="cuda", dtype=torch.int32)
    addresses = torch.zeros((4, ), device="cuda", dtype=torch.int64)
    kernel = _call_aligned_arena if via_call else _aligned_arena
    compiled = kernel[(1, )](out, addresses, alignment, num_warps=4)
    torch.testing.assert_close(out, torch.arange(128, device="cuda", dtype=torch.int32) * 3, rtol=0, atol=0)
    base, alias, guard, caller_guard = addresses.tolist()
    assert base >= 4112 and base % alignment == 0
    assert alias == base + 1024
    assert guard == 7
    if via_call:
        assert caller_guard == 31

    # Both guards precede smaller live allocations. Include worst-case padding
    # for the 16-byte-aligned dynamic shared memory symbol only once.
    arena_offset = triton.cdiv(4112, alignment) * alignment
    frame_offset = triton.cdiv(16400, alignment) * alignment if via_call else 0
    assert compiled.metadata.shared == frame_offset + arena_offset + 4096 + alignment - 16
