"""gfx938 TLE warp specialization: partitions, CTA handoffs and dot layouts."""

import pytest
import torch
import triton
import triton.language as tl
from triton._flagtree_backend import FLAGTREE_BACKEND

pytest.importorskip("triton._C.libtriton.tle", reason="requires FLAGTREE_TLE")
tle = pytest.importorskip("triton.experimental.tle.language")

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
def _barriers(n, EXTRA: tl.constexpr):
    for _ in range(n):
        tl.debug_barrier()
        if EXTRA:
            tl.debug_barrier()


@triton.jit
def _bad_ws(n, count: tl.constexpr, extra: tl.constexpr, mismatch: tl.constexpr):
    other = n + 1 if mismatch else n
    tle.gpu.warp_specialize([(_barriers, (n, False)), (_barriers, (other, extra))], [count], [64])


@pytest.mark.parametrize("count,extra,mismatch,diagnostic", [
    (4, True, False, "different CTA barrier counts"),
    (4, False, True, "identical loop bounds"),
    (16, False, False, "at most 16 waves"),
])
def test_reject_unsafe_ws(count, extra, mismatch, diagnostic, capfd):
    with pytest.raises(RuntimeError, match="PassManager"):
        _bad_ws.warmup(5, count, extra, mismatch, grid=(1,), num_warps=4, num_stages=1)
    assert diagnostic in capfd.readouterr().err


def test_reject_unsplittable_consumer(capfd):
    with pytest.raises(RuntimeError, match="PassManager"):
        _bad_ws.warmup(5, 4, False, False, grid=(1,), num_warps=6, num_stages=1)
    assert "six-wave consumer requires a dot" in capfd.readouterr().err


def test_reject_six_waves_without_ws(capfd):
    with pytest.raises(RuntimeError, match="PassManager"):
        _barriers.warmup(5, False, grid=(1,), num_warps=6, num_stages=1)
    assert "num_warps=6 requires a single gfx938 warp_specialize" in capfd.readouterr().err


def test_reject_non_power_of_two_layout():
    with pytest.raises(AssertionError, match="num_warps must be a power of 2"):
        _bad_ws.warmup(5, 4, False, False, grid=(1,), num_warps=3, num_stages=1)


@triton.jit
def _dot_producer(src, ring):
    i = tl.arange(0, 128)
    k = tl.arange(0, 64)
    for t in tl.static_range(2):
        # A is [M, K]. B is stored as [N, K] and read transposed.
        ptrs = src + i[:, None] * 128 + t * 64 + k[None, :]
        tle.gpu.copy(ptrs, ring.slot(t), [128, 64], is_async=True)
        tle.gpu.async_commit_group()
        tl.debug_barrier()


@triton.jit
def _dot_consumer(src, out, ring, SIZE: tl.constexpr, PAD: tl.constexpr, SHARED_A: tl.constexpr,
                  EFFECT: tl.constexpr):
    i = tl.arange(0, PAD)
    j = tl.arange(0, 128)
    k = tl.arange(0, 64)
    rows = tl.where(i < SIZE, i, 0) if SIZE != PAD else i
    if SHARED_A:
        acc = tl.zeros((128, PAD), tl.float32)
    else:
        acc = tl.zeros((PAD, 128), tl.float32)
    for t in tl.static_range(2):
        if SHARED_A:
            x = tl.load(src + rows[None, :] * 128 + t * 64 + k[:, None])
        else:
            x = tl.load(src + rows[:, None] * 128 + t * 64 + k[None, :])
        tl.debug_barrier()
        shared = tl.load(tle.gpu.local_ptr(ring.slot(t)))
        if SHARED_A:
            acc = tl.dot(shared, x, acc)
        else:
            acc = tl.dot(x, tl.trans(shared), acc)
    if SHARED_A:
        tl.store(out + j[:, None] * SIZE + i[None, :], acc, i[None, :] < SIZE)
    else:
        tl.store(out + i[:, None] * 128 + j[None, :], acc, i[:, None] < SIZE)
    if EFFECT:
        tl.atomic_add(out, 1.0)


@triton.jit
def _dot_kernel(private, shared, out, SIZE: tl.constexpr, PAD: tl.constexpr, SHARED_A: tl.constexpr,
                EFFECT: tl.constexpr):
    ring = tle.gpu.alloc([2, 128, 64], tl.float8e4nv, nv_mma_shared_layout=False)
    tle.gpu.warp_specialize([
        (_dot_consumer, (private, out, ring, SIZE, PAD, SHARED_A, EFFECT)),
        (_dot_producer, (shared, ring)),
    ], [4], [64])


@pytest.mark.parametrize("waves,shared_a", [(4, False), (6, False), (6, True), (8, False)])
def test_dot_partition_layout(waves, shared_a):
    # Specify a single logical consumer, including the non-power-of-two case.
    size = waves * 32
    private = torch.randint(-3, 4, (size, 128), device="cuda").to(torch.float8_e4m3fn)
    shared = torch.randint(-3, 4, (128, 128), device="cuda").to(torch.float8_e4m3fn)
    a, b = (shared, private) if shared_a else (private, shared)
    out = torch.full((a.shape[0], b.shape[0]), float("nan"), device="cuda")
    kernel = _dot_kernel[(1,)](private, shared, out, size, triton.next_power_of_2(size), shared_a, False,
                               num_warps=waves, num_stages=1, kpack=2)
    torch.testing.assert_close(out, a.float() @ b.float().T, atol=0, rtol=0)
    assert kernel.metadata.num_warps == waves + 4
    assert "partition1(" not in kernel.asm["ttir"]
    ir = kernel.asm["ttgir"]
    starts = "4, 6" if waves == 6 else str(waves)
    assert f"warpGroupStartIds = array<i32: {starts}>" in ir
    consumers, producer = ir.rsplit("partition", 1)
    assert "tt.dot " not in producer and "hcug.buffer_load_to_local" in producer
    if waves == 6:
        assert "num_warps(2)" in consumers
        assert "start = 128 : i32" in consumers.split("partition0(", 1)[1]
    widths = [4, 2] if waves == 6 else [waves]
    for width in widths:
        grid = [1, width] if shared_a else [width, 1]
        assert any("#ttg.amd_mfma" in line and f"warpsPerCTA = {grid}" in line for line in ir.splitlines())
    assert "s_barrier" in kernel.asm["amdgcn"]


def test_reject_duplicate_consumer_effect(capfd):
    fp8 = torch.float8_e4m3fn
    with pytest.raises(RuntimeError, match="PassManager"):
        _dot_kernel.warmup(fp8, fp8, torch.float32, 192, 256, False, True, grid=(1,), num_warps=6, num_stages=1)
    assert "without other side effects" in capfd.readouterr().err
