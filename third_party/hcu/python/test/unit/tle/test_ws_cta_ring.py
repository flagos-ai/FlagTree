"""Double-buffered gfx938 handoff using only TLE WS and tl.debug_barrier."""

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
def _ring_producer(ring, x, n_tiles, BLOCK: tl.constexpr):
    base = tl.program_id(0) * n_tiles * BLOCK
    for t in range(n_tiles):
        v = tl.load(x + base + t * BLOCK + tl.arange(0, BLOCK))
        tl.store(tle.gpu.local_ptr(ring.slot(t % 2)), v)
        # Publish t. Do not overwrite t-1 until all consumers finish reading.
        tl.debug_barrier()


@triton.jit
def _ring_consumer(ring, y, n_tiles, BLOCK: tl.constexpr):
    base = tl.program_id(0) * n_tiles * BLOCK
    for t in range(n_tiles):
        # Acquire t and release t-1 at the same CTA rendezvous.
        tl.debug_barrier()
        v = tl.load(tle.gpu.local_ptr(ring.slot(t % 2)))
        tl.store(y + base + t * BLOCK + tl.arange(0, BLOCK), v * 3.0)


@triton.jit
def _ring_kernel(x, y, n_tiles, BLOCK: tl.constexpr):
    ring = tle.gpu.alloc([2, BLOCK], dtype=tl.float32, layout=None, scope=tle.gpu.smem)
    tle.gpu.warp_specialize(
        [(_ring_consumer, (ring, y, n_tiles, BLOCK)),
         (_ring_producer, (ring, x, n_tiles, BLOCK))],
        [4], [128],
    )


@pytest.mark.parametrize("n_tiles", [0, 1, 2, 3, 64, 257])
def test_cta_ring(n_tiles):
    block, ctas = 128, 4
    x = torch.randn((ctas, max(1, n_tiles), block), device="cuda")
    y = torch.full_like(x, float("nan"))
    k = _ring_kernel[(ctas,)](x, y, n_tiles, BLOCK=block, num_warps=4)
    if n_tiles:
        torch.testing.assert_close(y, 3 * x, atol=0, rtol=0)
    else:
        assert torch.isnan(y).all()
    assert k.metadata.num_warps == 8
    assert k.metadata.shared == 2 * block * 4
    ir = k.asm["ttgir"]
    consumer, producer = ir.split("partition0(", 1)
    assert consumer.index("ttg.local_barrier") < consumer.index("ttg.local_load")
    assert producer.index("ttg.local_store") < producer.index("ttg.local_barrier")
    assert ir.count("ttg.local_barrier") == 2
    asm = k.asm["amdgcn"]
    assert "s_barrier" in asm and "lgkmcnt(0)" in asm
    assert ".Lws_poll" not in asm


@triton.jit
def _copy_pair(ring, x, slot):
    idx = tl.arange(0, 64)[:, None] * 64 + tl.arange(0, 64)[None, :]
    tle.gpu.copy(x + idx, ring.slot(0), [64, 64], is_async=True)
    tle.gpu.copy(x + idx + 4096, ring.slot(slot), [64, 64], is_async=True)
    tle.gpu.async_commit_group()
    tl.debug_barrier()


@triton.jit
def _read_pair(ring, out):
    idx = 2 * (tl.arange(0, 64)[:, None] + 64 * tl.arange(0, 64)[None, :])
    tl.debug_barrier()
    a = tl.load(tle.gpu.local_ptr(ring.slot(0)))
    b = tl.load(tle.gpu.local_ptr(ring.slot(1)))
    tl.store(out + idx, a + b)


@triton.jit
def _pair_kernel(x, out, shift, DYNAMIC: tl.constexpr):
    ring = tle.gpu.alloc([2, 64, 64], tl.float32, nv_mma_shared_layout=False)
    slot = shift % 2 if DYNAMIC else 1
    tle.gpu.warp_specialize([(_read_pair, (ring, out)), (_copy_pair, (ring, x, slot))], [4], [64])


def test_ws_copy_pair(capfd):
    x = torch.randint(-4, 5, (2, 64, 64), device="cuda", dtype=torch.float32)
    out = torch.full((64, 128), float("nan"), device="cuda")[:, ::2].T
    k = _pair_kernel[(1,)](x, out, 4, False, num_warps=4, num_stages=1)
    torch.testing.assert_close(out, x.sum(0), atol=0, rtol=0)
    assert k.asm["ttgir"].count("hcug.async_wait") == 1
    assert k.asm["amdgcn"].count("s_barrier") == 2
    # A runtime slot may alias slot zero. Keep the conservative WAW barrier
    # and reject its unmatched CTA count instead of launching this kernel.
    with pytest.raises(RuntimeError, match="PassManager"):
        _pair_kernel.warmup(x, out, 4, True, grid=(1,), num_warps=4, num_stages=1)
    assert "unexpected CTA barrier" in capfd.readouterr().err


@triton.jit
def _publish_two(ring, src, OVERWRITE: tl.constexpr, WAIT: tl.constexpr):
    offsets = tl.arange(0, 64)[:, None] * 64 + tl.arange(0, 64)[None, :]
    for i in tl.static_range(2):
        tle.gpu.copy(src + i * 4096 + offsets, ring.slot(0 if OVERWRITE else i), [64, 64], is_async=True)
        tle.gpu.async_commit_group()
        if WAIT:
            tle.gpu.async_wait_group(0)
        tl.debug_barrier()


@triton.jit
def _read_two(ring, dst, EARLY: tl.constexpr):
    offsets = 2 * (tl.arange(0, 64)[:, None] + 64 * tl.arange(0, 64)[None, :])
    if not EARLY:
        tl.debug_barrier()
    a = tl.load(tle.gpu.local_ptr(ring.slot(0)))
    if EARLY:
        tl.debug_barrier()
    tl.debug_barrier()
    b = tl.load(tle.gpu.local_ptr(ring.slot(1)))
    tl.store(dst + offsets, a * 2 + b)


@triton.jit
def _two_handoffs(src, dst, EARLY: tl.constexpr, OVERWRITE: tl.constexpr, WAIT: tl.constexpr):
    ring = tle.gpu.alloc([2, 64, 64], tl.float32, nv_mma_shared_layout=False)
    # The producer can also be the default partition. No dot or role hints.
    tle.gpu.warp_specialize([
        (_publish_two, (ring, src, OVERWRITE, WAIT)),
        (_read_two, (ring, dst, EARLY)),
    ], [4], [128])


@pytest.mark.parametrize("explicit", [False, True])
def test_ws_producer_first(explicit):
    src = torch.randint(-8, 9, (2, 64, 64), device="cuda", dtype=torch.float32)
    dst = torch.full((64, 128), float("nan"), device="cuda")[:, ::2].T
    k = _two_handoffs[(1,)](src, dst, False, False, explicit, num_warps=4, num_stages=1)
    torch.testing.assert_close(dst, src[0] * 2 + src[1], rtol=0, atol=0)
    ir = k.asm["ttgir"]
    assert ir.count("hcug.async_wait") == 2
    assert ir.count("ttg.local_barrier") == 4
    assert "tt.dot " not in ir
    assert k.asm["amdgcn"].count("s_barrier") == 4
    lines = k.asm["llir"].splitlines()
    barriers = [i for i, line in enumerate(lines) if "call void @llvm.amdgcn.s.barrier(" in line]
    assert len(barriers) == 4
    for i in barriers:
        for neighbor in (i - 1, i + 1):
            assert "@llvm.amdgcn.sched.barrier(i32 0)" in lines[neighbor]


@pytest.mark.parametrize("early,overwrite,epoch", [(True, False, 0), (False, True, 1)])
def test_reject_ws_same_slot_in_one_interval(early, overwrite, epoch, capfd):
    # Each role reaches exactly two barriers. The data still races.
    src = torch.empty((2, 64, 64), device="cuda", dtype=torch.float32)
    dst = torch.empty((64, 128), device="cuda")[:, ::2].T
    with pytest.raises(RuntimeError, match="PassManager"):
        _two_handoffs.warmup(src, dst, early, overwrite, False, grid=(1,), num_warps=4, num_stages=1)
    assert f"LDS slot 0 in CTA interval {epoch}" in capfd.readouterr().err


@triton.jit
def _stream_writer(x, ring, WIDTH: tl.constexpr, STEPS: tl.constexpr):
    offset = tl.arange(0, 64)[:, None] * WIDTH + tl.arange(0, WIDTH)[None, :]
    for i in tl.static_range(STEPS):
        start = (tl.program_id(0) * STEPS + i) * 64 * WIDTH
        tle.gpu.copy(x + start + offset, ring.slot(i % 2), [64, WIDTH], is_async=True)
        tle.gpu.async_commit_group()
        tl.debug_barrier()


@triton.jit
def _stream_reader(out, ring, WIDTH: tl.constexpr, STEPS: tl.constexpr):
    acc = tl.full((64, WIDTH), 0., tl.float32)
    for i in tl.static_range(STEPS):
        tl.debug_barrier()
        acc += tl.load(tle.gpu.local_ptr(ring.slot(i % 2)))
    offset = tl.arange(0, 64)[:, None] * WIDTH + tl.arange(0, WIDTH)[None, :]
    tl.store(out + tl.program_id(0) * (64 * WIDTH) + offset, acc)


@triton.jit
def _stream_ring(x, out, WIDTH: tl.constexpr, STEPS: tl.constexpr):
    ring = tle.gpu.alloc([2, 64, WIDTH], tl.float32, nv_mma_shared_layout=False)
    tle.gpu.warp_specialize([(_stream_reader, (out, ring, WIDTH, STEPS)),
                             (_stream_writer, (x, ring, WIDTH, STEPS))], [4], [64])


@pytest.mark.parametrize("width,steps", [(64, 3), (128, 1), (128, 3)])
def test_ws_streaming_input(width, steps):
    x = torch.randint(-4, 5, (4, steps, 64, width), device="cuda", dtype=torch.float32)
    out = torch.full_like(x[:, 0].contiguous(), float("nan"))
    k = _stream_ring[(4,)](x, out, width, steps, num_warps=4, num_stages=1)
    torch.testing.assert_close(out, x.sum(1), atol=0, rtol=0)
    ir, asm = k.asm["ttgir"], k.asm["amdgcn"]
    assert "tt.dot " not in ir
    assert ir.count("hcug.async_wait") == steps
    assert asm.count("s_barrier") == 2 * steps
    copies = [line for line in asm.splitlines() if "buffer_load_dwordx4" in line and "lds" in line]
    assert len(copies) == steps * width // 16
    assert all(("slc" in line) == (width == 128 and steps > 1) for line in copies)


@triton.jit
def _paired_writer(x, ring, rounds, EXPLICIT: tl.constexpr):
    r = tl.arange(0, 64)[:, None] * 64 + tl.arange(0, 64)[None, :]
    tle.gpu.copy(x + r, ring.slot(0), [64, 64], is_async=True)
    tle.gpu.async_commit_group()
    tl.debug_barrier()
    for t in range(rounds):
        tle.gpu.copy(x + (t + 1) * 4096 + r, ring.slot((t + 1) % 2), [64, 64], is_async=True)
        tle.gpu.async_commit_group()
        if EXPLICIT:
            tle.gpu.async_wait_group(0)
        tl.debug_barrier()
        tl.debug_barrier()
    tl.debug_barrier()


@triton.jit
def _paired_reader(out, ring, rounds, NEXT: tl.constexpr):
    acc = tl.full((64, 64), 0., tl.float32)
    tl.debug_barrier()
    for t in range(rounds):
        tl.debug_barrier()
        if NEXT:
            acc += tl.load(tle.gpu.local_ptr(ring.slot((t + 1) % 2)))
        else:
            acc += tl.load(tle.gpu.local_ptr(ring.slot(t % 2)))
        tl.debug_barrier()
    tl.debug_barrier()
    r = 2 * (tl.arange(0, 64)[:, None] + 64 * tl.arange(0, 64)[None, :])
    tl.store(out + r, acc)


@triton.jit
def _paired_kernel(x, out, rounds, EXPLICIT: tl.constexpr, NEXT: tl.constexpr):
    ring = tle.gpu.alloc([2, 64, 64], tl.float32, nv_mma_shared_layout=False)
    tle.gpu.warp_specialize([(_paired_reader, (out, ring, rounds, NEXT)),
                             (_paired_writer, (x, ring, rounds, EXPLICIT))], [4], [64])


@pytest.mark.parametrize("rounds,explicit,read_next", [
    (0, False, False), (1, False, False), (9, False, False), (17, True, False), (17, False, True),
])
def test_ws_paired_publication(rounds, explicit, read_next):
    x = torch.randint(-4, 5, (rounds + 1, 64, 64), device="cuda", dtype=torch.float32)
    out = torch.full((64, 128), float("nan"), device="cuda")[:, ::2].T
    k = _paired_kernel[(1,)](x, out, rounds, explicit, read_next, num_warps=4, num_stages=1)
    torch.testing.assert_close(out, (x[1:] if read_next else x[:-1]).sum(0), atol=0, rtol=0)
    writer = k.asm["ttgir"].split("partition0(")[1]
    assert k.asm["amdgcn"].count("s_barrier") == 8
    if rounds == 1:
        # A specialized unit trip count is unrolled before the loop proof.
        assert "scf.for" not in writer and "ttg.hcu.inflight-lds" not in writer
        assert writer.count("hcug.async_wait") == 2
        return
    writer = writer.split("scf.for")[1]
    assert writer.count("hcug.async_wait") == 1
    # A ring reduction has no dot consumer. Preserve the original wait
    # even when the next slot would otherwise permit deferred publication.
    assert "ttg.hcu.inflight-lds" not in writer
    assert writer.index("hcug.async_wait") < writer.index("ttg.local_barrier")


@pytest.mark.parametrize("stages", [1, 2])
def test_explicit_ring_owns_slots(stages, monkeypatch, tmp_path):
    # Compile a dedicated specialization in an isolated cache. Elide the
    # optional traffic passes, but keep the mandatory WS verification.
    from triton.backends.hcu.compiler_hcu import passes

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "1")
    for name in ("add_plan_wave_cache", "add_plan_wave_streaming", "add_plan_wave_compute"):
        monkeypatch.setattr(passes.ttgpuir, name, lambda pm: None)
    x = torch.randint(-4, 5, (2, 4, 64, 128), device="cuda", dtype=torch.float32)
    out = torch.full_like(x[:, 0].contiguous(), float("nan"))
    k = _stream_ring[(2,)](x, out, 128, 4, num_warps=4, num_stages=stages)
    torch.testing.assert_close(out, x.sum(1), atol=0, rtol=0)
    ir = k.asm["ttgir"]
    assert "hcug.wave_cache" not in ir and "ttg.hcu.streaming-input" not in ir
    assert '"ttg.hcu.ready-slots" = array<i32: 0, 1, 0, 1>' in ir
    assert ir.count("ttg.hcu.acquire-slot") == 8 and ir.count("ttg.hcu.release-slot") == 6
    assert ir.count("hcug.async_wait") == 4
    assert k.metadata.shared == 65536 and k.asm["amdgcn"].count("s_barrier") == 8
