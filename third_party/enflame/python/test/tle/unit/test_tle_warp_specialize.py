"""Explicit TLE warp_specialize + pipe tests for the GCU backend.

Covers three warp-specialization-focused scenarios:
  1. Basic producer/consumer correctness (SPSC, single pipe).
  2. 2D elementwise add — SPSC and 3-partition (load->compute->store).
  3. Multiple WarpSpecializeOp regions in one kernel.
"""
import importlib.util

import pytest
import torch
import triton
import triton.language as tl

if importlib.util.find_spec("triton.backends.enflame") is None:
    import triton_gcu.triton
from torch_gcu import transfer_to_gcu  # noqa: F401  (enables .gcu() on tensors)
import triton.experimental.tle.language as tle

BLOCK_SIZE = 64
NUM_STAGES = 1
DEVICE = triton.runtime.driver.active.get_active_torch_device()

# ---------------------------------------------------------------------------
# Partition functions — each recomputes offsets/mask from scalar pid+numel.
# The pipe_writer / pipe_reader objects are passed in to synchronize access
# to the shared-memory buffer across producer and consumer partitions.
# ---------------------------------------------------------------------------


@triton.jit
def _consumer(out_ptr, reader, pid, numel, BLOCK: tl.constexpr):
    """Default partition (consumer): pipe wait -> load smem -> add 1 -> store global -> pipe release."""
    result = reader.wait(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    smem_ptrs = tle.gpu.local_ptr(result.slot.a, (tl.arange(0, BLOCK), ))
    vals = tl.load(smem_ptrs, mask=mask, other=0.0)
    out_vals = vals + 1.0
    tl.store(out_ptr + offsets, out_vals, mask=mask)
    reader.release(0)


@triton.jit
def _producer(x_ptr, writer, pid, numel, BLOCK: tl.constexpr):
    """Worker partition (producer): load global -> pipe acquire -> store smem -> pipe commit."""
    slot = writer.acquire(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    smem_ptrs = tle.gpu.local_ptr(slot.a, (tl.arange(0, BLOCK), ))
    x_vals = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    tl.store(smem_ptrs, x_vals, mask=mask)
    writer.commit(0)


@triton.jit
def _ws_pipe_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr, NUM_STAGES: tl.constexpr):
    pid = tl.program_id(0)

    smem = tle.gpu.alloc(
        (NUM_STAGES, BLOCK),
        dtype=tl.float32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )

    p = tle.pipe(capacity=NUM_STAGES, a=smem)
    writer = p.writer()
    reader = p.reader()

    tle.gpu.warp_specialize([
        (_consumer, (out_ptr, reader, pid, numel, tl.constexpr(BLOCK))),
        (_producer, (x_ptr, writer, pid, numel, tl.constexpr(BLOCK))),
    ], [1],  # consumer_num_warps
                            [8],  # consumer_num_regs
                            )


# ===========================================================================
# Basic Tests
# ===========================================================================


class TestTLEExplicitWarpSpecialize:
    """Explicit warp_specialize + pipe end-to-end tests."""

    def test_ws_producer_consumer_correctness(self):
        """Verify that producer+consumer partitions produce x + 1."""
        numel = BLOCK_SIZE
        x = torch.randn(numel, device=DEVICE, dtype=torch.float32)
        out = torch.empty_like(x)

        grid = (1, )
        _ws_pipe_kernel[grid](x, out, numel, BLOCK_SIZE, NUM_STAGES, num_warps=4)

        torch.testing.assert_close(out, x + 1.0, atol=1e-6, rtol=1e-6)


# ===========================================================================
# 2D Elementwise Add - SPSC (Single-Producer Single-Consumer)
# Migrated from: python/tutorials/gluon/08-warp-specialization.py
# ===========================================================================

BLOCK_X = 32
BLOCK_Y = 64


@triton.jit
def _add_load_producer_spsc(
    a_ptr,
    b_ptr,
    writer,
    pid,
    xnumel,
    ynumel,
    stride_x,
    stride_y,
    XBLOCK: tl.constexpr,
    YBLOCK: tl.constexpr,
):
    """Producer: loads A and B tiles into shared memory via pipe."""
    xoff = pid * XBLOCK
    num_y_tiles = tl.cdiv(ynumel, YBLOCK)

    for i in range(num_y_tiles):
        slot = writer.acquire(i)
        yoff = i * YBLOCK
        offs_x = xoff + tl.arange(0, XBLOCK)
        offs_y = yoff + tl.arange(0, YBLOCK)
        mask = (offs_x[:, None] < xnumel) & (offs_y[None, :] < ynumel)
        flat_idx = tl.arange(0, XBLOCK)[:, None] * YBLOCK + tl.arange(0, YBLOCK)[None, :]

        a_vals = tl.load(a_ptr + offs_x[:, None] * stride_x + offs_y[None, :] * stride_y, mask=mask, other=0.0)
        b_vals = tl.load(b_ptr + offs_x[:, None] * stride_x + offs_y[None, :] * stride_y, mask=mask, other=0.0)

        a_ptrs = tle.gpu.local_ptr(slot.a_buf, (flat_idx, ))
        b_ptrs = tle.gpu.local_ptr(slot.b_buf, (flat_idx, ))
        tl.store(a_ptrs, a_vals)
        tl.store(b_ptrs, b_vals)
        writer.commit(i)


@triton.jit
def _add_compute_consumer_spsc(
    c_ptr,
    reader,
    pid,
    xnumel,
    ynumel,
    stride_x,
    stride_y,
    XBLOCK: tl.constexpr,
    YBLOCK: tl.constexpr,
):
    """Consumer: reads A and B from pipe, computes C = A + B, stores to global."""
    xoff = pid * XBLOCK
    num_y_tiles = tl.cdiv(ynumel, YBLOCK)

    for i in range(num_y_tiles):
        result = reader.wait(i)
        flat_idx = tl.arange(0, XBLOCK)[:, None] * YBLOCK + tl.arange(0, YBLOCK)[None, :]

        a_ptrs = tle.gpu.local_ptr(result.slot.a_buf, (flat_idx, ))
        b_ptrs = tle.gpu.local_ptr(result.slot.b_buf, (flat_idx, ))
        a_vals = tl.load(a_ptrs)
        b_vals = tl.load(b_ptrs)
        reader.release(i)

        c_vals = a_vals + b_vals

        yoff = i * YBLOCK
        offs_x = xoff + tl.arange(0, XBLOCK)
        offs_y = yoff + tl.arange(0, YBLOCK)
        mask = (offs_x[:, None] < xnumel) & (offs_y[None, :] < ynumel)
        tl.store(c_ptr + offs_x[:, None] * stride_x + offs_y[None, :] * stride_y, c_vals, mask=mask)


@triton.jit
def elementwise_add_ws_spsc_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    xnumel,
    ynumel,
    stride_x,
    stride_y,
    XBLOCK: tl.constexpr,
    YBLOCK: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """SPSC warp-specialized elementwise add kernel.
    Producer (1 warp) loads, consumer (4 warps) computes and stores.
    """
    pid = tl.program_id(0)
    BUF_SIZE: tl.constexpr = XBLOCK * YBLOCK

    a_buf = tle.gpu.alloc(
        (NUM_STAGES, BUF_SIZE),
        dtype=tl.float32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    b_buf = tle.gpu.alloc(
        (NUM_STAGES, BUF_SIZE),
        dtype=tl.float32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )

    p = tle.pipe(capacity=NUM_STAGES, a_buf=a_buf, b_buf=b_buf)
    writer = p.writer()
    reader = p.reader()

    tle.gpu.warp_specialize([
        (_add_compute_consumer_spsc, (
            c_ptr,
            reader,
            pid,
            xnumel,
            ynumel,
            stride_x,
            stride_y,
            tl.constexpr(XBLOCK),
            tl.constexpr(YBLOCK),
        )),
        (_add_load_producer_spsc, (
            a_ptr,
            b_ptr,
            writer,
            pid,
            xnumel,
            ynumel,
            stride_x,
            stride_y,
            tl.constexpr(XBLOCK),
            tl.constexpr(YBLOCK),
        )),
    ], [1],  # consumer_num_warps
                            [8],  # consumer_num_regs
                            )


def _elementwise_add_ws_spsc(a, b, XBLOCK=BLOCK_X, YBLOCK=BLOCK_Y, num_stages=2):
    """SPSC: 1 producer warp + 4 consumer warps."""
    assert a.shape == b.shape
    xnumel, ynumel = a.shape
    c = torch.empty_like(a)
    grid = (triton.cdiv(xnumel, XBLOCK), )
    elementwise_add_ws_spsc_kernel[grid](
        a,
        b,
        c,
        xnumel,
        ynumel,
        a.stride(0),
        a.stride(1),
        XBLOCK=XBLOCK,
        YBLOCK=YBLOCK,
        NUM_STAGES=num_stages,
        num_warps=4,
    )
    return c


# ===========================================================================
# 3-Partition Implementation
# ===========================================================================
# Aligned with python/tutorials/gluon/08-warp-specialization.py:
#   default partition = compute
#   worker 0          = load A/B into input pipe
#   worker 1          = store C from output pipe
# Uses two pipes: one for A/B operands and one for C result.
# ===========================================================================


@triton.jit
def _add_load_producer_spmc(
    a_ptr,
    b_ptr,
    writer,
    pid,
    xnumel,
    ynumel,
    stride_x,
    stride_y,
    XBLOCK: tl.constexpr,
    YBLOCK: tl.constexpr,
):
    """Load partition: loads A and B tiles into the input pipe."""
    xoff = pid * XBLOCK
    num_y_tiles = tl.cdiv(ynumel, YBLOCK)

    for i in range(num_y_tiles):
        slot = writer.acquire(0)
        yoff = i * YBLOCK
        offs_x = xoff + tl.arange(0, XBLOCK)
        offs_y = yoff + tl.arange(0, YBLOCK)
        mask = (offs_x[:, None] < xnumel) & (offs_y[None, :] < ynumel)
        flat_idx = tl.arange(0, XBLOCK)[:, None] * YBLOCK + tl.arange(0, YBLOCK)[None, :]

        a_vals = tl.load(a_ptr + offs_x[:, None] * stride_x + offs_y[None, :] * stride_y, mask=mask, other=0.0)
        b_vals = tl.load(b_ptr + offs_x[:, None] * stride_x + offs_y[None, :] * stride_y, mask=mask, other=0.0)

        a_ptrs = tle.gpu.local_ptr(slot.a_buf, (flat_idx, ))
        b_ptrs = tle.gpu.local_ptr(slot.b_buf, (flat_idx, ))
        tl.store(a_ptrs, a_vals)
        tl.store(b_ptrs, b_vals)
        writer.commit(0)


@triton.jit
def _add_compute_partition_spmc(
    input_reader,
    output_writer,
    pid,
    xnumel,
    ynumel,
    stride_x,
    stride_y,
    XBLOCK: tl.constexpr,
    YBLOCK: tl.constexpr,
):
    """Compute partition (default): consume A/B, produce C into output pipe."""
    xoff = pid * XBLOCK
    num_y_tiles = tl.cdiv(ynumel, YBLOCK)
    flat_idx = tl.arange(0, XBLOCK)[:, None] * YBLOCK + tl.arange(0, YBLOCK)[None, :]

    for i in range(num_y_tiles):
        result = input_reader.wait(0)

        a_ptrs = tle.gpu.local_ptr(result.slot.a_buf, (flat_idx, ))
        b_ptrs = tle.gpu.local_ptr(result.slot.b_buf, (flat_idx, ))
        a_vals = tl.load(a_ptrs)
        b_vals = tl.load(b_ptrs)
        input_reader.release(0)

        c_vals = a_vals + b_vals

        out_slot = output_writer.acquire(0)
        c_ptrs = tle.gpu.local_ptr(out_slot.c_buf, (flat_idx, ))
        tl.store(c_ptrs, c_vals)
        output_writer.commit(0)


@triton.jit
def _add_store_partition_spmc(
    c_ptr,
    output_reader,
    pid,
    xnumel,
    ynumel,
    stride_x,
    stride_y,
    XBLOCK: tl.constexpr,
    YBLOCK: tl.constexpr,
):
    """Store partition: consume C from output pipe and write to global memory."""
    xoff = pid * XBLOCK
    num_y_tiles = tl.cdiv(ynumel, YBLOCK)
    flat_idx = tl.arange(0, XBLOCK)[:, None] * YBLOCK + tl.arange(0, YBLOCK)[None, :]

    for i in range(num_y_tiles):
        result = output_reader.wait(0)

        c_ptrs = tle.gpu.local_ptr(result.slot.c_buf, (flat_idx, ))
        c_vals = tl.load(c_ptrs)
        output_reader.release(0)

        yoff = i * YBLOCK
        offs_x = xoff + tl.arange(0, XBLOCK)
        offs_y = yoff + tl.arange(0, YBLOCK)
        mask = (offs_x[:, None] < xnumel) & (offs_y[None, :] < ynumel)
        tl.store(c_ptr + offs_x[:, None] * stride_x + offs_y[None, :] * stride_y, c_vals, mask=mask)


@triton.jit
def elementwise_add_ws_spmc_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    xnumel,
    ynumel,
    stride_x,
    stride_y,
    XBLOCK: tl.constexpr,
    YBLOCK: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """3-partition warp-specialized elementwise add kernel.
    load worker (1 warp) -> compute default -> store worker (1 warp).
    NOTE: Disabled because enflame backend does not support 3 partitions yet.
    """
    pid = tl.program_id(0)
    BUF_SIZE: tl.constexpr = XBLOCK * YBLOCK

    a_buf = tle.gpu.alloc(
        (NUM_STAGES, BUF_SIZE),
        dtype=tl.float32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    b_buf = tle.gpu.alloc(
        (NUM_STAGES, BUF_SIZE),
        dtype=tl.float32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )
    c_buf = tle.gpu.alloc(
        (NUM_STAGES, BUF_SIZE),
        dtype=tl.float32,
        layout=None,
        scope=tle.gpu.smem,
        nv_mma_shared_layout=False,
    )

    input_pipe = tle.pipe(capacity=NUM_STAGES, a_buf=a_buf, b_buf=b_buf)
    input_writer = input_pipe.writer()
    input_reader = input_pipe.reader()

    output_pipe = tle.pipe(capacity=NUM_STAGES, c_buf=c_buf)
    output_writer = output_pipe.writer()
    output_reader = output_pipe.reader()

    tle.gpu.warp_specialize([
        (_add_compute_partition_spmc, (
            input_reader,
            output_writer,
            pid,
            xnumel,
            ynumel,
            stride_x,
            stride_y,
            tl.constexpr(XBLOCK),
            tl.constexpr(YBLOCK),
        )),
        (_add_load_producer_spmc, (
            a_ptr,
            b_ptr,
            input_writer,
            pid,
            xnumel,
            ynumel,
            stride_x,
            stride_y,
            tl.constexpr(XBLOCK),
            tl.constexpr(YBLOCK),
        )),
        (_add_store_partition_spmc, (
            c_ptr,
            output_reader,
            pid,
            xnumel,
            ynumel,
            stride_x,
            stride_y,
            tl.constexpr(XBLOCK),
            tl.constexpr(YBLOCK),
        )),
    ], [1, 1],  # consumer_num_warps
                            [8, 8],  # consumer_num_regs
                            )


def _elementwise_add_ws_spmc(a, b, XBLOCK=BLOCK_X, YBLOCK=BLOCK_Y, num_stages=2):
    """3-partition warp-specialized elementwise add."""
    assert a.shape == b.shape
    xnumel, ynumel = a.shape
    c = torch.empty_like(a)
    grid = (triton.cdiv(xnumel, XBLOCK), )
    elementwise_add_ws_spmc_kernel[grid](
        a,
        b,
        c,
        xnumel,
        ynumel,
        a.stride(0),
        a.stride(1),
        XBLOCK=XBLOCK,
        YBLOCK=YBLOCK,
        NUM_STAGES=num_stages,
        num_warps=4,
    )
    return c


class TestTLEElementwiseAddWarpSpecialize:
    """2D elementwise add with TLE explicit warp specialization."""

    @pytest.mark.parametrize("xnumel,ynumel", [(1000, 2000), (4000, 120)])
    @pytest.mark.parametrize("num_stages", [1, 2])
    def test_spsc(self, xnumel, ynumel, num_stages):
        """Test SPSC warp-specialized elementwise add."""
        a = torch.randn(xnumel, ynumel, device=DEVICE)
        b = torch.randn(xnumel, ynumel, device=DEVICE)
        c = _elementwise_add_ws_spsc(a, b, BLOCK_X, BLOCK_Y, num_stages)
        torch.testing.assert_close(a + b, c, atol=1e-5, rtol=1e-5)

    @pytest.mark.skip(reason="3-partition two-pipeline SPSC (load->compute->store) hangs on "
                      "GCU400 until two pipeline instances in one warp-specialize region "
                      "are fenced correctly")
    @pytest.mark.parametrize("xnumel,ynumel", [(1000, 2000), (4000, 120)])
    @pytest.mark.parametrize("num_stages", [1, 2])
    def test_two_pipeline_spsc(self, xnumel, ynumel, num_stages):
        """Test 3-partition two-pipeline SPSC: load->compute->store.
        Compute partition is consumer of input pipe and producer of
        output pipe — two different pipeline instances, which is allowed."""
        a = torch.randn(xnumel, ynumel, device=DEVICE)
        b = torch.randn(xnumel, ynumel, device=DEVICE)
        c = _elementwise_add_ws_spmc(a, b, BLOCK_X, BLOCK_Y, num_stages)
        torch.testing.assert_close(a + b, c, atol=1e-5, rtol=1e-5)


# ===========================================================================
# 3. Multiple WarpSpecializeOp in one kernel
# ===========================================================================


@triton.jit
def _ws1_producer(x_ptr, writer, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    slot = writer.acquire(0)
    smem_ptrs = tle.gpu.local_ptr(slot.data, (tl.arange(0, BLOCK), ))
    tl.store(smem_ptrs, x, mask=mask)
    writer.commit(0)


@triton.jit
def _ws1_consumer(out_ptr, reader, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    result = reader.wait(0)
    smem_ptrs = tle.gpu.local_ptr(result.slot.data, (tl.arange(0, BLOCK), ))
    x = tl.load(smem_ptrs)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    tl.store(out_ptr + offs, x, mask=mask)
    reader.release(0)


@triton.jit
def _ws2_producer(x_ptr, writer, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    slot = writer.acquire(0)
    smem_ptrs = tle.gpu.local_ptr(slot.data, (tl.arange(0, BLOCK), ))
    tl.store(smem_ptrs, x * 2.0, mask=mask)
    writer.commit(0)


@triton.jit
def _ws2_consumer(out_ptr, reader, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    result = reader.wait(0)
    smem_ptrs = tle.gpu.local_ptr(result.slot.data, (tl.arange(0, BLOCK), ))
    x = tl.load(smem_ptrs)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    tl.store(out_ptr + offs, x, mask=mask)
    reader.release(0)


@triton.jit
def _multi_ws_kernel(a_ptr, b_ptr, c_ptr, d_ptr, numel, BLOCK: tl.constexpr, NUM_STAGES: tl.constexpr):
    pid = tl.program_id(0)

    # First WS: copy a -> c
    smem1 = tle.gpu.alloc((NUM_STAGES, BLOCK), dtype=tl.float32, layout=None, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    p1 = tle.pipe(capacity=NUM_STAGES, data=smem1)
    w1 = p1.writer()
    r1 = p1.reader()
    tle.gpu.warp_specialize(
        [
            (_ws1_consumer, (c_ptr, r1, numel, tl.constexpr(BLOCK))),
            (_ws1_producer, (a_ptr, w1, numel, tl.constexpr(BLOCK))),
        ],
        [1],
        [8],
    )

    # Second WS: compute d = b * 2
    smem2 = tle.gpu.alloc((NUM_STAGES, BLOCK), dtype=tl.float32, layout=None, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    p2 = tle.pipe(capacity=NUM_STAGES, data=smem2)
    w2 = p2.writer()
    r2 = p2.reader()
    tle.gpu.warp_specialize(
        [
            (_ws2_consumer, (d_ptr, r2, numel, tl.constexpr(BLOCK))),
            (_ws2_producer, (b_ptr, w2, numel, tl.constexpr(BLOCK))),
        ],
        [1],
        [8],
    )


class TestTLEMultiWarpSpecialize:
    """Multiple WarpSpecializeOp regions in one kernel."""

    def test_multi_ws(self):
        """Two sequential TLE WS regions in the same kernel both execute correctly."""
        numel = BLOCK_SIZE
        a = torch.randn(numel, device=DEVICE, dtype=torch.float32)
        b = torch.randn(numel, device=DEVICE, dtype=torch.float32)
        c = torch.zeros_like(a)
        d = torch.zeros_like(b)

        _multi_ws_kernel[(1, )](a, b, c, d, numel, BLOCK=BLOCK_SIZE, NUM_STAGES=2, num_warps=4)

        torch.testing.assert_close(c, a, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(d, b * 2.0, atol=1e-5, rtol=1e-5)


# ===========================================================================
# 4. Block smem store inside a 1-warp worker partition (barrier elision)
# ===========================================================================
# Regression for `createSubThreadBarrier` in
# triton_gcu/triton_gcu400/lib/Conversion/TritonToGCU/Utility.cpp, used by
# `storeToSharedMem` / `storeToSharedMemVector`.
#
# A block store into shared memory ends with a sub-thread barrier, which on
# GCU400 is `tops_syncsubthreads`: a counted SIP-wide barrier whose counter
# must reach threadDim.x. The cross-warp elision pass
# (`elideSingleWarpBarriers`, TleToTritonGCU.cpp) runs before those barriers
# are synthesized, so it cannot remove them. Emitted inside a 1-warp worker
# they are only ever arrived at by that one sub-thread, nothing releases
# them, and the kernel spins on device until the launch times out. The store
# lowering therefore resolves the number of warps executing the region
# (`getNumWarpsForRegion`) and drops the barrier when it would be a
# self-synchronization.

WS_STORE_BINS = 32


@triton.jit
def _ws_store_idle():
    pass


@triton.jit
def _ws_store_worker(x_ptr, out_ptr, buf, OFF: tl.constexpr, BINS: tl.constexpr):
    """Worker: read global -> block store into smem at a compile-time offset ->
    block load back -> store global. Both accesses are full-block stores, so
    each one emits the store lowering's trailing barrier."""
    b = tl.arange(0, BINS)
    x = tl.load(x_ptr + b)
    tl.store(tle.gpu.local_ptr(buf, (OFF + b, )), x)
    y = tl.load(tle.gpu.local_ptr(buf, (OFF + b, )))
    tl.store(out_ptr + b, y)


@triton.jit
def _ws_store_kernel(x_ptr, out_ptr, OFF: tl.constexpr, BINS: tl.constexpr, WORKER_WARPS: tl.constexpr):
    buf = tle.gpu.alloc((2 * BINS, ), dtype=tl.int32, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    tle.gpu.warp_specialize(
        [
            (_ws_store_idle, ()),
            (_ws_store_worker, (x_ptr, out_ptr, buf, OFF, BINS)),
        ],
        [WORKER_WARPS],
        [8],
    )


class TestTLEWorkerSharedStore:
    """Block smem store inside a warp-specialize worker partition."""

    def test_worker_store_1warp_runs(self):
        """1-warp worker: the kernel must compile, launch and terminate.

        Before the barrier fix this case hung on device (nothing releases the
        SIP-wide barrier) even though it compiled in about a second.
        """
        x = torch.arange(WS_STORE_BINS, device=DEVICE, dtype=torch.int32) + 7
        for off in (0, WS_STORE_BINS):
            out = torch.zeros(WS_STORE_BINS, device=DEVICE, dtype=torch.int32)
            _ws_store_kernel[(1, )](x, out, off, WS_STORE_BINS, 1, num_warps=4)
            torch.testing.assert_close(out, x)

    def test_worker_store_1warp_no_barrier_in_ir(self):
        """No sub-thread barrier may survive in the 1-warp worker."""
        x = torch.arange(WS_STORE_BINS, device=DEVICE, dtype=torch.int32)
        out = torch.zeros(WS_STORE_BINS, device=DEVICE, dtype=torch.int32)
        compiled = _ws_store_kernel.warmup(x, out, WS_STORE_BINS, WS_STORE_BINS, 1, grid=(1, ), num_warps=4)
        gcuir = compiled.asm["gcuir"]
        assert "gpu.barrier" not in gcuir, ("a 1-warp worker must not keep a sub-thread barrier: nothing can "
                                            "release it on device")
        llir = compiled.asm["llir"]
        assert "tops_syncsubthreads" not in llir, ("gpu.barrier lowered to tops_syncsubthreads inside a 1-warp worker")

    def test_worker_store_const_offset_uses_view_offset(self):
        """A compile-time smem offset takes the strided base-pointer path.

        `gcu.memref2ptr` only accepts an identity layout, so the offset view is
        opened with `memref.extract_strided_metadata` and the element offset is
        folded into the root pointer in 64-bit arithmetic. Offset 0 has an
        identity layout and needs no such handling.
        """
        x = torch.arange(WS_STORE_BINS, device=DEVICE, dtype=torch.int32)
        out = torch.zeros(WS_STORE_BINS, device=DEVICE, dtype=torch.int32)
        c0 = _ws_store_kernel.warmup(x, out, 0, WS_STORE_BINS, 1, grid=(1, ), num_warps=4)
        c1 = _ws_store_kernel.warmup(x, out, WS_STORE_BINS, WS_STORE_BINS, 1, grid=(1, ), num_warps=4)
        assert "extract_strided_metadata" not in c0.asm["gcuir"]
        assert "extract_strided_metadata" in c1.asm["gcuir"], ("a const-offset smem view must fold its offset through "
                                                               "extract_strided_metadata")


if __name__ == "__main__":
    TestTLEExplicitWarpSpecialize().test_ws_producer_consumer_correctness()

# ===========================================================================
# 5. In-place warp reuse (empty default region)
# ===========================================================================
# `tle.gpu.warp_specialize` normally combines a default partition with work
# partitions.  A no-op default function makes the default region empty (only
# `ttg.warp_yield`), which marks in-place reuse: worker partitions run on the
# kernel's own warps in declaration order from warp 0.  Work partitions do not
# need to cover all `num_warps` warps: a single 1-warp partition is enough
# when only warp 0 does work, and multiple partitions generalize to multiple
# warp-id branches (e.g. warp 0 / warp 1 / warps 2-3).


@triton.jit
def _reuse_store_worker(out_ptr, BASE: tl.constexpr):
    offs = tl.arange(0, 32)
    tl.store(out_ptr + offs, offs + BASE)


@triton.jit
def _reuse_store_worker2(out_ptr, BASE: tl.constexpr):
    offs = tl.arange(0, 32)
    tl.store(out_ptr + offs, offs * 2 + BASE)


@triton.jit
def _reuse_store_worker3(out_ptr, BASE: tl.constexpr):
    offs = tl.arange(0, 64)
    tl.store(out_ptr + offs, offs * 3 + BASE)


@triton.jit
def _reuse_noop():
    pass


@triton.jit
def _reuse_kernel(out_ptr, BASE: tl.constexpr):
    tle.gpu.warp_specialize(
        [
            (_reuse_noop, ()),
            (_reuse_store_worker, (out_ptr, BASE)),
        ],
        [1],
        [8],
    )


@triton.jit
def _reuse_multi_kernel(out1_ptr, out2_ptr, out3_ptr, BASE: tl.constexpr):
    tle.gpu.warp_specialize(
        [
            (_reuse_noop, ()),
            (_reuse_store_worker, (out1_ptr, BASE)),
            (_reuse_store_worker2, (out2_ptr, BASE)),
            (_reuse_store_worker3, (out3_ptr, BASE)),
        ],
        [1, 1, 2],
        [8, 8, 8],
    )


class TestTLEWarpReuse:
    """In-place reuse partitions of a 4-warp kernel."""

    def test_reuse_worker_runs_without_extra_warps(self):
        out = torch.zeros(32, device=DEVICE, dtype=torch.int32)
        compiled = _reuse_kernel.warmup(out, 5, grid=(1, ), num_warps=4)
        assert compiled.metadata.num_warps == 4
        gcuir = compiled.asm["gcuir"]
        assert "partitionStartIds = array<i32: 0>" in gcuir
        assert "defaultStartId = 1" in gcuir
        assert "defaultNumWarps = 3" in gcuir

        _reuse_kernel[(1, )](out, 5, num_warps=4)
        expected = torch.arange(32, device=DEVICE, dtype=torch.int32) + 5
        torch.testing.assert_close(out, expected)

    def test_reuse_multiple_work_partitions_run_in_order(self):
        out1 = torch.zeros(32, device=DEVICE, dtype=torch.int32)
        out2 = torch.zeros(32, device=DEVICE, dtype=torch.int32)
        out3 = torch.zeros(64, device=DEVICE, dtype=torch.int32)
        compiled = _reuse_multi_kernel.warmup(out1, out2, out3, 5, grid=(1, ), num_warps=4)
        assert compiled.metadata.num_warps == 4
        gcuir = compiled.asm["gcuir"]
        assert "partitionStartIds = array<i32: 0, 1, 2>" in gcuir
        assert "defaultStartId = 4" in gcuir
        assert "defaultNumWarps = 1" in gcuir

        _reuse_multi_kernel[(1, )](out1, out2, out3, 5, num_warps=4)
        offs = torch.arange(32, device=DEVICE, dtype=torch.int32)
        offs3 = torch.arange(64, device=DEVICE, dtype=torch.int32)
        torch.testing.assert_close(out1, offs + 5)
        torch.testing.assert_close(out2, offs * 2 + 5)
        torch.testing.assert_close(out3, offs3 * 3 + 5)
