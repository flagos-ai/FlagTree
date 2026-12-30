"""Explicit gfx938 WS GEMM. Exercise caller-selected tile, wave and LDS configurations."""

import re

import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton._flagtree_backend import FLAGTREE_BACKEND

if FLAGTREE_BACKEND == "hcu":
    from _ws_gemm_kernels import _WIDE_LAYOUT, _panel, _stage, ws_gemm

pytestmark = pytest.mark.skipif(
    FLAGTREE_BACKEND != "hcu" or not torch.cuda.is_available()
    or triton.runtime.driver.active.get_current_target().arch != "gfx938", reason="requires HCU gfx938")


def _check(m, n, k, bm, bn, bk, slots, default, workers, **options):
    a = torch.randint(-3, 4, (m, k), device="cuda").to(torch.float8_e4m3fn)
    b = torch.randint(-3, 4, (n, k), device="cuda").to(torch.float8_e4m3fn)
    c = torch.full((m, n), float("nan"), device="cuda")
    kernel = ws_gemm(a, b, c, M=m, N=n, K=k, BM=bm, BN=bn, BK=bk, lds_slots=slots,
                     default_warps=default, worker_warps=workers, **options)
    torch.testing.assert_close(c, a.float() @ b.float().T, atol=0, rtol=0)
    waves = default + (workers if isinstance(workers, int) else sum(workers))
    assert kernel.metadata.num_warps == waves
    asm = kernel.asm["amdgcn"]
    assert re.search(rf"\.max_flat_workgroup_size:\s+{waves * 64}\b", asm)
    assert "v_mmac_f32_16x16x32_fp8_fp8" in asm
    assert re.search(r"buffer_load_\w+ .*\blds\b", asm)
    assert "s_barrier" in asm and "ds_read" in asm and "vmcnt(0)" in asm
    assert "lgkmcnt(0)" in asm
    assert "hcug.buffer_load_to_local" in kernel.asm["ttgir"]
    return kernel


def _run(consumers, steps, bn=64, bk=64, fused=False, grid=(1, 1), tail_regs=224):
    # Preserve the original regression cases as one particular caller policy.
    bm = consumers * 32
    default, workers = consumers, 4
    kernel = _check(bm * grid[0], bn * grid[1], steps * bk, bm, bn, bk, 2, default, workers,
                    fused=fused, tail_regs=tail_regs)
    assert kernel.metadata.shared == 2 * bk * bn
    ttgir = kernel.asm["ttgir"]
    if consumers == 6:
        _check_six_partitions(kernel, "m", 128, 64, bn)
    else:
        assert f"warpGroupStartIds = array<i32: {default}>" in ttgir
        assert f"warpsPerCTA = [{default}, 1]" in ttgir
        assert "partition1(" not in ttgir
    return kernel


@pytest.mark.parametrize("consumers", [4, 6, 8])
@pytest.mark.parametrize("steps", [1, 2, 3, 6])
def test_ws_fp8(consumers, steps):
    kernel = _run(consumers, steps)
    ttgir = kernel.asm["ttgir"]
    for region in ttgir.split("ttg.warp_specialize(")[1].split("partition")[:-1]:
        assert region.index("ttg.local_barrier") < region.index("ttg.local_load") < region.index("ttg.hcu.early-release")
        assert region.index("ttg.hcu.early-release") < region.index("tt.dot ")


@pytest.mark.parametrize("steps", [1, 2, 3, 6, 17])
def test_fused_handoff(steps):
    _run(6, steps, fused=True, grid=(2, 2))


@pytest.mark.parametrize("consumers", [4, 6, 8])
def test_wide(consumers):
    kernel = _run(consumers, 5, bn=256, bk=128)
    assert "ttg.memdesc_trans" in kernel.asm["ttgir"]
    assert kernel.asm["ttgir"].count("ttg.hcu.early-release") == (2 if consumers == 6 else 1)
    assert re.search(r"\.private_segment_fixed_size:\s+0\b", kernel.asm["amdgcn"])


def test_wide_fused():
    # Explicitly requested heterogeneous consumers still have separate schedules.
    kernel = _check(384, 512, 1280, 192, 256, 128, 2, 4, (2, 4))
    main, tail = kernel.asm["ttgir"].split("partition0(", 1)
    assert "rocdl.sched.barrier" not in main
    assert tail.index("ttg.local_load") < tail.index("rocdl.sched.barrier") < tail.index("hcug.buffer_load ")
    # Inspect the steady-state instruction streams between CTA barriers.
    # Both consumers must leave work after release, with distinct load orders.
    asm = kernel.asm["amdgcn"]
    assert re.search(r"\.private_segment_fixed_size:\s+0\b", asm)
    first_loads = set()
    chunks = asm.split("s_barrier")
    for chunk, after in zip(chunks, chunks[1:]):
        if "ds_read" in chunk and "v_mmac_" in chunk and "v_mmac_" in after:
            first_loads.add(re.search(r"ds_read|buffer_load", chunk)[0])
    assert first_loads == {"buffer_load", "ds_read"}


def test_register_hint():
    assert _check(192, 64, 192, 192, 64, 64, 2, 4, (2, 4), tail_regs=32).asm["ttgir"].count(
        "ttg.hcu.early-release") == 1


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


@pytest.mark.parametrize("bm,bn,bk,slots,default,workers,axis,layout,shared", [
    (64, 128, 64, 2, 4, 2, "auto", [1, 4], 64),
    (128, 64, 64, 3, 4, 2, "auto", [4, 1], 64),
    (64, 64, 64, 4, 8, 2, "auto", [4, 2], 64),
    (128, 128, 64, 1, 4, 2, "m", [4, 1], 128),
    (128, 128, 64, 2, 4, [1], "n", [1, 4], 128),
    (64, 64, 32, 2, 1, 1, "auto", [1, 1], 64),
    (128, 128, 256, 2, 8, 4, "auto", [8, 1], 128),
    (192, 256, 128, 2, 8, 4, "auto", [1, 8], 256),
    (128, 192, 64, 3, 4, (2, 2), "n", [1, 4], 128),
    (64, 64, 64, 2, 8, 2, "n", [2, 4], 64),
    (128, 256, 128, 3, 4, 4, "auto", [1, 4], 128),
    (128, 128, 64, 2, 4, (2, 2), "m", [4, 1], 128),
    (128, 128, 64, 2, 4, 8, "m", [4, 1], 128),
])
def test_caller_tiles(bm, bn, bk, slots, default, workers, axis, layout, shared):
    kernel = _check(2 * bm - 3, 2 * bn - 5, 5 * bk - 7, bm, bn, bk, slots, default, workers, axis=axis)
    assert kernel.metadata.shared == slots * shared * bk
    assert f"warpsPerCTA = {layout}" in kernel.asm["ttgir"].split("#mma = ")[1].splitlines()[0]


def test_short_ring():
    _check(64, 64, 64, 64, 64, 64, 3, 2, 1)


@pytest.mark.parametrize("slots,default,workers,error", [
    (0, 4, 2, "positive integers"),
    (5, 4, 2, "64 KiB"),
    (2, 0, 4, "default_warps"),
    (2, 4, 3, "power of two"),
    (2, 8, (4, 8), "at most 16"),
])
def test_invalid_config(slots, default, workers, error):
    with pytest.raises(ValueError, match=error):
        _check(128, 128, 128, 128, 128, 128, slots, default, workers)


def _check_six_partitions(kernel, axis, main, tail, shared):
    # One logical consumer in TTIR, two physical consumer layouts in TTGIR.
    ttir = kernel.asm["ttir"]
    ir = kernel.asm["ttgir"]
    assert "partition1(" not in ttir and "partition0(" in ttir
    assert '"ttg.hcu.logical-default-waves" = 6' in ttir
    assert "warpGroupStartIds = array<i32: 4, 6>" in ir
    assert "partition2(" not in ir and "replica" not in ir
    assert kernel.metadata.num_warps == 10
    first, workers = ir.split("partition0(", 1)
    second, producer = workers.split("partition1(", 1)
    assert "num_warps(2)" in second and "num_warps(4)" in producer
    assert "tt.dot " not in producer
    assert f"end = {main + tail} : i32, start = {main} : i32" in second
    for part, width, waves in [(first, main, 4), (second, tail, 2)]:
        shape = f"{width}x{shared}" if axis == "m" else f"{shared}x{width}"
        grid = [waves, 1] if axis == "m" else [1, waves]
        dots = [line for line in part.splitlines() if "tt.dot " in line]
        assert dots
        for line in dots:
            layout = re.search(rf"-> tensor<{shape}xf32, (#\w+)>", line)
            assert layout and any(defn.startswith(layout[1] + " = #ttg.amd_mfma") and
                                  f"warpsPerCTA = {grid}" in defn for defn in ir.splitlines())
        assert "tt.store " in part or "hcug.buffer_store " in part
        assert part.count("ttg.local_barrier") == producer.count("ttg.local_barrier")


@pytest.mark.parametrize("bm,bn,axis,main,tail", [
    (192, 256, "m", 128, 64),
    (128, 192, "n", 128, 64),
    (128, 128, "m", 64, 64),
    (192, 192, "m", 128, 64),
    (192, 192, "n", 128, 64),
])
def test_exact_six_gemm(bm, bn, axis, main, tail):
    kernel = _check(2 * bm - 7, 2 * bn - 3, 311, bm, bn, 64, 3, 6, 4, axis=axis)
    _check_six_partitions(kernel, axis, main, tail, triton.next_power_of_2(bn if axis == "m" else bm))


def test_six_double_buffer():
    kernel = _check(384, 512, 1280, 192, 256, 128, 2, 6, 4)
    _check_six_partitions(kernel, "m", 128, 64, 256)
    assert kernel.metadata.shared == 65536
    assert kernel.n_spills == 0


def test_six_unmasked_output():
    kernel = _check(128, 128, 256, 128, 128, 64, 2, 6, 4, axis="m")
    _check_six_partitions(kernel, "m", 64, 64, 128)


@triton.jit
def _unsplittable(n):
    tle.gpu.warp_specialize([(_barriers, (n, False)), (_barriers, (n, False))],
                            [4], [64], default_num_warps=6)


def test_reject_unsplittable_consumer(capfd):
    with pytest.raises(RuntimeError, match="PassManager"):
        _unsplittable.warmup(5, grid=(1,), num_stages=1)
    assert "six-wave consumer requires a dot" in capfd.readouterr().err


def test_reject_non_power_of_two_layout():
    with pytest.raises(AssertionError, match="num_warps must be a power of 2"):
        _bad_ws.warmup(5, 4, False, False, grid=(1,), num_warps=6, num_stages=1)


def _check_lds_overlap(asm, panels):
    # A single consumer group. Each steady-state release follows two
    # K64 reads. DTK must keep part of the second read inside the first
    # MMAC burst and complete both reads before the CTA can reuse LDS.
    assert asm.count("s_barrier") == 2 * panels
    assert asm.count("ds_read_b128") == 32 * panels
    assert asm.count("v_mmac_f32_16x16x32_fp8_fp8") == 128 * panels
    blocks = [block for block in asm.split("s_barrier") if "ds_read_b128" in block]
    assert len(blocks) == panels
    for block in blocks[:-1]:
        burst = block.rsplit("s_setprio 1", 1)[1]
        inner, tail = burst.split("s_setprio 0", 1)
        assert inner.count("ds_read_b128") == tail.count("ds_read_b128") == 8
        assert "v_mmac_" in inner.split("ds_read_b128", 1)[0]
        assert "v_mmac_" in inner.rsplit("ds_read_b128", 1)[1]
        assert "lgkmcnt(0)" in tail.rsplit("ds_read_b128", 1)[1]
    _check_drain(asm, panels)


def _check_drain(asm, panels):
    # Only the older fragment, read before the last acquire, can still
    # need priority on the far side. All final-slot reads are in drain.
    assert asm.count("s_setprio 1") == asm.count("s_setprio 0") == 2 * (panels - 1)
    final = [block for block in asm.split("s_barrier") if "ds_read_b128" in block][-1]
    last = final.split("ds_read_b128", 1)
    assert last[0].count("s_setprio 1") == int(panels > 1)
    assert "s_setprio" not in last[1]
    assert last[1].count("v_mmac_") == 128


@pytest.mark.parametrize("steps", [1, 2, 3, 10, 11])
def test_wide_fp8_pipeline(steps):
    # Non-square grid catches a swap of the M and N program IDs. The one
    # panel case goes directly from prologue to drain without a handoff.
    kernel = _check(512, 768, steps * 128, 256, 256, 128, 2, 8, 4)
    ttgir = kernel.asm["ttgir"]
    assert "vec = 16, perPhase = 1, maxPhase = 8" in ttgir
    assert "kWidth = 16" in ttgir and "warpsPerCTA = [8, 1]" in ttgir
    assert "warpGroupStartIds = array<i32: 8>" in ttgir
    assert "ds_read_b128" in kernel.asm["amdgcn"]
    assert kernel.metadata.shared == 65536
    if steps <= 10:
        _check_lds_overlap(kernel.asm["amdgcn"], steps)


@triton.jit
def _fp8_writer(b, ring, BN: tl.constexpr):
    for t in tl.static_range(2):
        _stage(b, ring, t, 256, tl.arange(0, BN), BN, 128, 2, True)


@triton.jit
def _fp8_reader(a, c, ring, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.arange(0, BM)
    acc = tl.zeros((BM, BN), tl.float32)
    tl.debug_barrier()
    for t in tl.static_range(2):
        acc = _panel(a, ring, t, 256, rows, acc, 128, 2, False, False, False, t == 0)
    tl.store(c + rows[:, None] * BN + tl.arange(0, BN)[None, :], acc)


@triton.jit
def _fp8_wait_probe(a, b, c, BM: tl.constexpr, BN: tl.constexpr):
    ring = tle.gpu.alloc([2, BN, 128], tl.float8e4nv, layout=_WIDE_LAYOUT, nv_mma_shared_layout=False)
    tle.gpu.warp_specialize([(_fp8_reader, (a, c, ring, BM, BN)), (_fp8_writer, (b, ring, BN))], [4], [64])


@triton.jit
def _reader_with_effect(a, c, ring):
    _fp8_reader(a, c, ring, 128, 128)
    tl.atomic_add(c, 1.0)


@triton.jit
def _unsafe_split(a, b, c):
    ring = tle.gpu.alloc([2, 128, 128], tl.float8e4nv, layout=_WIDE_LAYOUT, nv_mma_shared_layout=False)
    tle.gpu.warp_specialize([(_reader_with_effect, (a, c, ring)), (_fp8_writer, (b, ring, 128))],
                            [4], [64], default_num_warps=6)


def test_reject_duplicate_consumer_effect(capfd):
    with pytest.raises(RuntimeError, match="PassManager"):
        _unsafe_split.warmup(torch.float8_e4m3fn, torch.float8_e4m3fn, torch.float32, grid=(1,), num_stages=1)
    assert "without other side effects" in capfd.readouterr().err


@pytest.mark.parametrize("waves,bn,window", [(2, 128, 4), (4, 128, 4), (4, 256, 8), (8, 256, 0)])
def test_fp8_reader_wait(waves, bn, window):
    bm = 32 * waves
    a = torch.randint(-4, 5, (bm, 256), device="cuda").to(torch.float8_e4m3fn)
    b = torch.randint(-4, 5, (bn, 256), device="cuda").to(torch.float8_e4m3fn)
    c = torch.full((bm, bn), float("nan"), device="cuda")
    kernel = _fp8_wait_probe[(1,)](a, b, c, bm, bn, num_warps=waves, num_stages=1, kpack=2, mmac_layout_force=3)
    torch.testing.assert_close(c, a.float() @ b.float().T, rtol=0, atol=0)
    ir, asm = kernel.asm["ttgir"], kernel.asm["amdgcn"]
    assert ir.count("tt.dot ") == 4 and ir.count("ttg.hcu.early-release") == 1
    assert ir.count(f"hcug.memory_counter_wait ds({window})") == 3
    assert asm.count("s_barrier") == 4 and asm.count("ds_read_b128") == 4 * (bn // 16)
    assert f"lgkmcnt({window})" in asm
    assert "lgkmcnt(0)" in asm and kernel.n_spills == 0
    if bn == 256:
        _check_drain(asm, 2)
        # A partial LDS wait retains a scheduler fence on the terminal
        # accumulator. It must not introduce another hardware rendezvous.
        after = ir.rsplit("tt.dot ", 1)[1].splitlines()[1]
        assert ("rocdl.sched.barrier" in after) == bool(window)


def test_wide_scaled_store():
    m, n, k = 512, 768, 1280
    a = torch.randint(-3, 4, (m, k), device="cuda").to(torch.float8_e4m3fn)
    b = torch.randint(-3, 4, (n, k), device="cuda").to(torch.float8_e4m3fn)
    sa = (torch.arange(m, device="cuda") + 1).float() / 512
    sb = (torch.arange(n, device="cuda") + 1).float() / 1024
    c = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    args = dict(M=m, N=n, K=k, BM=256, BN=256, BK=128, lds_slots=2, default_warps=8, worker_warps=4)
    kernel = ws_gemm(a, b, c, scale_a=sa, scale_b=sb, **args)
    ref = ((a.float() @ b.float().T) * (sa[:, None] * sb[None, :])).bfloat16()
    torch.testing.assert_close(c, ref, atol=0, rtol=0)
    asm = kernel.asm["amdgcn"]
    assert kernel.asm["ttgir"].count("ttg.hcu.acquire-slot") == 20
    assert kernel.asm["ttgir"].count("ttg.hcu.release-slot") == 18
    assert "ttg.hcu.streaming-output" in kernel.asm["ttgir"]
    assert kernel.asm["ttgir"].count("ttg.hcu.streaming-input") == 10
    loads = [line for line in asm.splitlines() if "buffer_load_dwordx4" in line]
    assert sum("lds" in line for line in loads) == 80
    assert "i16 17408," in kernel.asm["llir"]
    _check_lds_overlap(asm, 10)
    # DTK can now issue independent global loads and write completed
    # accumulators before the final MMAC, without crossing a handoff.
    drain = asm.rsplit("ds_read_b128", 1)[1]
    assert drain.index("global_load_") < drain.rindex("v_mmac_")
    assert drain.index("buffer_store_") < drain.rindex("v_mmac_")
    assert kernel.n_spills == 0
    assert all(("slc" in line) == ("lds" in line) for line in loads)
    assert len(re.findall(r"buffer_store_dwordx4 .*glc slc", asm)) == 16
    assert "ds_bpermute" not in asm
    with pytest.raises(ValueError, match="scale_a"):
        ws_gemm(a, b, c, scale_a=sa, **args)
    with pytest.raises(ValueError, match="scaled BF16"):
        ws_gemm(a, b, c, scale_a=sa, scale_b=sb, axis="n", **args)


@pytest.mark.parametrize("steps", [1, 2, 3, 10])
def test_staggered_wide_scaled(steps):
    m, n, k = 512, 1024, steps * 128
    a = torch.randint(-3, 4, (m, k), device="cuda").to(torch.float8_e4m3fn)
    b = torch.randint(-3, 4, (n, k), device="cuda").to(torch.float8_e4m3fn)
    sa = (torch.arange(m, device="cuda") + 1).float() / 512
    sb = (torch.arange(n, device="cuda") + 1).float() / 1024
    c = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    kernel = ws_gemm(a, b, c, M=m, N=n, K=k, BM=256, BN=256, BK=128, lds_slots=2,
                     default_warps=4, worker_warps=(4, 4), scale_a=sa, scale_b=sb)
    ref = ((a.float() @ b.float().T) * (sa[:, None] * sb[None, :])).bfloat16()
    torch.testing.assert_close(c, ref, atol=0, rtol=0)
    assert kernel.metadata.num_warps == 12 and kernel.metadata.shared == 65536
    ir = kernel.asm["ttgir"]
    assert "warpGroupStartIds = array<i32: 4, 8>" in ir
    assert "warpsPerCTA = [4, 1]" in ir
    asm = kernel.asm["amdgcn"]
    assert re.search(r"buffer_load_dwordx4 .*lds", asm)
    assert "ds_read_b128" in asm
    if steps == 10:
        # Check the ISA as well as TTGIR. The scheduler used to sink almost
        # the entire first dot across the early group's first rendezvous.
        assert kernel.n_spills == 0
        bursts = [part.count("v_mmac_f32_16x16x32_fp8_fp8") for part in asm.split("s_barrier")]
        assert ir.count("ttg.hcu.inflight-lds") == 1
        assert ir.count("ttg.hcu.private-vm") == 4
        assert "phi <4 x i8>" not in kernel.asm["llir"]
        assert "convergent noduplicate" in kernel.asm["llir"]
        assert "s_setprio" not in asm
        assert asm.count("s_barrier") == 12
        # Between the last LDS DMA and the second arrival the first
        # barrier must allow the copy to remain outstanding.
        writer = asm.rsplit("offen slc lds", 1)[1].split("s_barrier", 2)
        assert "vmcnt" not in writer[0] and "vmcnt(0)" in writer[1]
        assert bursts.count(64) >= 6
        assert all(count % 64 == 0 for count in bursts)


@pytest.mark.parametrize("slots,batches,loaders", [
    (2, 1, 2), (2, 5, 2), (4, 2, 2), (8, 1, 1), (8, 3, 2), (8, 20, 4),
])
def test_batched_scaled_gemm(slots, batches, loaders):
    batch = slots // 2
    m, n, k = 256, 384, 64 * batch * batches
    a = torch.randint(-3, 4, (m, k), device="cuda").to(torch.float8_e4m3fn)
    b = torch.randint(-3, 4, (n, k), device="cuda").to(torch.float8_e4m3fn)
    sa = (torch.arange(m, device="cuda") + 1).float() / 256
    sb = (torch.arange(n, device="cuda") + 1).float() / 512
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    kernel = ws_gemm(a, b, out, M=m, N=n, K=k, BM=128, BN=128, BK=64, lds_slots=slots,
                     default_warps=4, worker_warps=loaders, scale_a=sa, scale_b=sb)
    ref = ((a.float() @ b.float().T) * (sa[:, None] * sb[None, :])).bfloat16()
    torch.testing.assert_close(out, ref, atol=0, rtol=0)
    assert kernel.metadata.num_warps == 4 + loaders
    assert kernel.metadata.shared == slots * 128 * 64
    reader, writer = kernel.asm["ttgir"].split("partition0(", 1)
    assert "warpsPerCTA = [4, 1]" in reader
    assert "ttg.hcu.early-release" in reader
    assert writer.count("hcug.buffer_load_to_local") == batch * 2
    assert "ttg.hcu.streaming-input" not in writer
    assert writer.count("hcug.async_wait") == writer.count("ttg.local_barrier") == 2
    assert "buffer_load_dwordx4" in kernel.asm["amdgcn"]
    assert kernel.n_spills == 0
