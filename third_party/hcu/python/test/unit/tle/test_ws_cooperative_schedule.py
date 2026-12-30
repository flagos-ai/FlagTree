"""Explicit CTA rendezvous in dynamic and unrolled gfx938 loops."""

import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton._flagtree_backend import FLAGTREE_BACKEND

pytestmark = pytest.mark.skipif(
    FLAGTREE_BACKEND != "hcu" or not torch.cuda.is_available()
    or triton.runtime.driver.active.get_current_target().arch != "gfx938", reason="requires HCU gfx938")


@triton.jit
def _stream_write(x, ring, count, shift, S: tl.constexpr):
    r = tl.arange(0, 64)[:, None] * 64 + tl.arange(0, 64)[None, :]
    for i in range(count):
        tle.gpu.copy(x + i * 4096 + r, ring.slot((i + shift) % S), [64, 64], is_async=True)
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(0)
        tl.debug_barrier()
        tl.debug_barrier()


@triton.jit
def _stream_read(out, ring, count, S: tl.constexpr, STORE: tl.constexpr):
    # Strided column-major output preserves the LDS reader wave layout.
    r = 2 * (tl.arange(0, 64)[:, None] + 64 * tl.arange(0, 64)[None, :])
    acc = tl.full((64, 64), 0., tl.float32)
    for i in range(count):
        tl.debug_barrier()
        acc += tl.load(tle.gpu.local_ptr(ring.slot(i % S)))
        if STORE:
            tl.store(out + r, acc)
        tl.debug_barrier()
    tl.store(out + r, acc)


@triton.jit
def _stream_sum(x, out, count, shift, S: tl.constexpr, STORE: tl.constexpr):
    ring = tle.gpu.alloc([S, 64, 64], tl.float32, nv_mma_shared_layout=False)
    tle.gpu.warp_specialize([
        (_stream_read, (out, ring, count, S, STORE)),
        (_stream_write, (x, ring, count, shift, S)),
    ], [4], [64])


@pytest.mark.parametrize("slots,count,shift,store", [
    (2, 0, 0, False), (2, 1, 0, False), (2, 2, 0, False), (2, 9, 0, False),
    (3, 11, 0, False), (2, 7, 2, False), (1, 5, 0, False), (2, 9, 0, True),
])
def test_ws_ring_without_dot(slots, count, shift, store):
    x = torch.randint(-5, 6, (max(1, count), 64, 64), device="cuda", dtype=torch.float32)
    out = torch.full((64, 128), float("nan"), device="cuda")[:, ::2].T
    kernel = _stream_sum[(1,)](x, out, count, shift, slots, store, num_warps=4, num_stages=1)
    torch.testing.assert_close(out, x[:count].sum(0), rtol=0, atol=0)
    ir = kernel.asm["ttgir"]
    assert "tt.dot " not in ir
    # Two explicit barriers per partition, even when the slots alternate.
    assert ir.count("ttg.local_barrier") == 4
    assert "ttg.hcu.ring-drain" not in ir


@triton.jit
def _sum_unrolled(out, ring, POLICY: tl.constexpr):
    r = 2 * (tl.arange(0, 64)[:, None] + 64 * tl.arange(0, 64)[None, :])
    acc = tl.full((64, 64), 1., tl.float32)
    tl.debug_barrier()
    for i in tl.static_range(3):
        acc = acc + tl.load(tle.gpu.local_ptr(ring.slot(i % 2)))
        if i < 2:
            tl.debug_barrier()
    tl.store(out + r, acc, cache_modifier=POLICY)


@triton.jit
def _copy_unrolled(x, ring):
    r = tl.arange(0, 64)[:, None] * 64 + tl.arange(0, 64)[None, :]
    for i in tl.static_range(3):
        tle.gpu.copy(x + i * 4096 + r, ring.slot(i % 2), [64, 64], is_async=True)
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(0)
        tl.debug_barrier()


@triton.jit
def _late_release_kernel(x, out, POLICY: tl.constexpr):
    ring = tle.gpu.alloc([2, 64, 64], tl.float32, nv_mma_shared_layout=False)
    tle.gpu.warp_specialize([(_sum_unrolled, (out, ring, POLICY)), (_copy_unrolled, (x, ring))], [4], [64])


@pytest.mark.parametrize("policy", ["", ".wt"])
def test_ws_keeps_explicit_release_without_dot(policy):
    x = torch.randint(-7, 8, (3, 64, 64), device="cuda", dtype=torch.float32)
    out = torch.full((64, 128), float("nan"), device="cuda")[:, ::2].T
    kernel = _late_release_kernel[(1,)](x, out, policy, num_warps=4, num_stages=1)
    torch.testing.assert_close(out, x.sum(0) + 1, rtol=0, atol=0)
    ir = kernel.asm["ttgir"].split("partition0(")[0]
    assert "tt.dot " not in ir
    assert ir.count("ttg.hcu.release-slot") == 2
    assert ir.count("ttg.local_barrier") == 3
    assert kernel.asm["amdgcn"].count("s_barrier") == 6
    assert 'ttg.hcu.ready-slots" = array<i32: 0, 1, 0>' in ir
    assert ir.index("ttg.local_load") < ir.index("arith.addf") < ir.index("ttg.hcu.release-slot")
    if policy:
        assert "ttg.hcu.streaming-output" not in ir
    else:
        assert "glc slc" not in kernel.asm["amdgcn"]
