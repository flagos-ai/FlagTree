"""Caller-configured gfx938 FP8 GEMM using explicit TLE wave partitions."""

import triton
import triton.language as tl
from triton.backends.hcu.warp_specialize import replica_count, replica_id
import triton.experimental.tle.language as tle
from triton.experimental.tle.language.gpu.types import swizzled_shared_layout


@triton.jit
def _stage(src, ring, t, stride, rows, TILE: tl.constexpr, BK: tl.constexpr, SLOTS: tl.constexpr,
           EXPLICIT_WAIT: tl.constexpr):
    k = t * BK + tl.arange(0, BK)
    ptrs = src + rows[:, None] * stride + k[None, :]
    tle.gpu.copy(ptrs, ring.slot(t % SLOTS), [TILE, BK], is_async=True)
    tle.gpu.async_commit_group()
    if EXPLICIT_WAIT:
        tle.gpu.async_wait_group(0)
    tl.debug_barrier()


@triton.jit
def _producer(src, ring, stride, rounds, depth, SIZE: tl.constexpr, STEP: tl.constexpr, TILE: tl.constexpr,
              BK: tl.constexpr, SLOTS: tl.constexpr, SPLIT_N: tl.constexpr, FUSED: tl.constexpr):
    rows = tl.program_id(0 if SPLIT_N else 1) * STEP + tl.arange(0, TILE)
    if SIZE % STEP != 0 or STEP != TILE:
        rows = tl.where(rows < SIZE, rows, 0)
    if FUSED:
        for p in range(depth):
            _stage(src, ring, p, stride, rows, TILE, BK, SLOTS, True)
    for t in range(rounds):
        _stage(src, ring, t + depth, stride, rows, TILE, BK, SLOTS, FUSED)
        if not FUSED:
            tl.debug_barrier()


@triton.jit
def _panel(private, ring, t, stride, rows, acc, BK: tl.constexpr, SLOTS: tl.constexpr, SPLIT_N: tl.constexpr,
           LATE: tl.constexpr, READY: tl.constexpr, RELEASE: tl.constexpr):
    FK: tl.constexpr = 64 if BK >= 64 else BK
    for part in tl.static_range(BK // FK):
        k = t * BK + part * FK + tl.arange(0, FK)
        if SPLIT_N:
            ptrs = private + k[:, None] + rows[None, :] * stride
        else:
            ptrs = private + rows[:, None] * stride + k[None, :]
        if not LATE:
            x = tl.load(ptrs)
        if READY and part == 0:
            tl.debug_barrier()
        slot = ring.slot(t % SLOTS)
        if BK > FK:
            shared = tl.load(tle.gpu.local_ptr(slot.subslice(part * FK, FK, 1)))
        else:
            shared = tl.load(tle.gpu.local_ptr(slot))
        if LATE:
            x = tl.load(ptrs)
        if RELEASE and part == BK // FK - 1:
            tl.debug_barrier()
        if SPLIT_N:
            acc = tl.dot(shared, x, acc)
        else:
            acc = tl.dot(x, tl.trans(shared), acc)
    return acc


@triton.jit
def _consumer(private, c, ring, stride, rounds, depth, M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr,
              BN: tl.constexpr, BK: tl.constexpr, SLOTS: tl.constexpr, SPLIT_N: tl.constexpr, FUSED: tl.constexpr,
              OFFSET: tl.constexpr, HEIGHT: tl.constexpr, WIDTH: tl.constexpr, LATE: tl.constexpr,
              STRIPE: tl.constexpr):
    if STRIPE:
        offset = replica_id() * STRIPE
    else:
        offset = OFFSET
    mi = (0 if SPLIT_N else offset) + tl.arange(0, HEIGHT)
    ni = (offset if SPLIT_N else 0) + tl.arange(0, WIDTH)
    m = tl.program_id(0) * BM + mi
    n = tl.program_id(1) * BN + ni
    rows = n if SPLIT_N else m
    if SPLIT_N and (STRIPE or N % BN != 0 or OFFSET + WIDTH > BN):
        rows = tl.where(n < N, n, 0)
    if not SPLIT_N and (STRIPE or M % BM != 0 or OFFSET + HEIGHT > BM):
        rows = tl.where(m < M, m, 0)
    acc = tl.zeros((HEIGHT, WIDTH), tl.float32)
    if FUSED:
        for p in range(depth):
            tl.debug_barrier()
    for t in range(rounds):
        acc = _panel(private, ring, t, stride, rows, acc, BK, SLOTS, SPLIT_N, LATE, not FUSED, True)
    if FUSED:
        for p in range(depth):
            acc = _panel(private, ring, rounds + p, stride, rows, acc, BK, SLOTS, SPLIT_N, LATE, False, False)
    out = c + m[:, None] * N + n[None, :]
    if STRIPE:
        valid_m = (mi < BM) & (m < M)
        valid_n = (ni < BN) & (n < N)
        if SPLIT_N:
            valid_n = valid_n & (ni < offset + STRIPE)
        else:
            valid_m = valid_m & (mi < offset + STRIPE)
        tl.store(out, acc, valid_m[:, None] & valid_n[None, :])
    elif M % BM == 0 and N % BN == 0 and HEIGHT <= BM and WIDTH <= BN and OFFSET == 0:
        tl.store(out, acc)
    else:
        tl.store(out, acc, ((mi < BM) & (m < M))[:, None] & ((ni < BN) & (n < N))[None, :])


@triton.jit
def _ws_gemm(a, b, c, stride, rounds, depth, M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
             BK: tl.constexpr, SLOTS: tl.constexpr, SPLIT_N: tl.constexpr, FUSED: tl.constexpr,
             MAIN: tl.constexpr, TAIL: tl.constexpr, SHARED: tl.constexpr, TAIL_WAVES: tl.constexpr,
             LOAD_WAVES: tl.constexpr, TAIL_REGS: tl.constexpr, STRIPE: tl.constexpr):
    ring = tle.gpu.alloc([SLOTS, SHARED, BK], tl.float8e4nv, nv_mma_shared_layout=False)
    if SPLIT_N:
        private, src = b, a
    else:
        private, src = a, b
    H: tl.constexpr = SHARED if SPLIT_N else MAIN
    W: tl.constexpr = MAIN if SPLIT_N else SHARED
    SIZE: tl.constexpr = M if SPLIT_N else N
    STEP: tl.constexpr = BM if SPLIT_N else BN
    if TAIL_WAVES:
        TH: tl.constexpr = SHARED if SPLIT_N else TAIL
        TW: tl.constexpr = TAIL if SPLIT_N else SHARED
        tle.gpu.warp_specialize([
            (_consumer, (private, c, ring, stride, rounds, depth, M, N, BM, BN, BK, SLOTS, SPLIT_N, FUSED,
                         0, H, W, False, STRIPE)),
            (_consumer, (private, c, ring, stride, rounds, depth, M, N, BM, BN, BK, SLOTS, SPLIT_N, FUSED,
                         MAIN, TH, TW, True, 0)),
            (_producer, (src, ring, stride, rounds, depth, SIZE, STEP, SHARED, BK, SLOTS, SPLIT_N, FUSED)),
        ], [TAIL_WAVES, LOAD_WAVES], [TAIL_REGS, 64])
    else:
        tle.gpu.warp_specialize([
            (_consumer, (private, c, ring, stride, rounds, depth, M, N, BM, BN, BK, SLOTS, SPLIT_N, FUSED,
                         0, H, W, False, STRIPE)),
            (_producer, (src, ring, stride, rounds, depth, SIZE, STEP, SHARED, BK, SLOTS, SPLIT_N, FUSED)),
        ], [LOAD_WAVES], [64])


# A 128-byte FP8 row has eight 16-byte vectors. Swizzle the K vector
# index by the low three row bits (XOR). Each slot starts on a 32 KiB
# boundary, so selection of the slot does not change the swizzle.
_WIDE_LAYOUT: tl.constexpr = tl.constexpr(swizzled_shared_layout(
    16, 1, 8, [2, 1, 0], [1, 1, 1], [1, 1, 1], [1, 1, 1], [2, 1, 0]))


@triton.jit
def _wide_n(N: tl.constexpr):
    # Distribute consecutive workgroups across two halves of the N grid.
    # Toggling its high bit on odd IDs is a bijection for powers of two >= 4.
    TILES: tl.constexpr = N // 256
    pid = tl.program_id(0)
    if TILES >= 4 and (TILES & (TILES - 1)) == 0:
        pid = pid ^ ((pid & 1) * (TILES // 2))
    return pid * 256


@triton.jit
def _wide_producer(b, ring, stride, rounds, N: tl.constexpr, PANELS: tl.constexpr):
    r = tl.arange(0, 256)
    # Arrange N as [half, vector element, lane] so one lane owns eight
    # consecutive columns after the register-only transpose in the epilogue.
    n = _wide_n(N) + (r // 128) * 128 + (r % 16) * 8 + (r // 16) % 8
    _stage(b, ring, 0, stride, n, 256, 128, 2, True)
    if PANELS:
        for t in tl.static_range(PANELS - 1):
            _stage(b, ring, t + 1, stride, n, 256, 128, 2, True)
    else:
        for t in range(rounds):
            _stage(b, ring, t + 1, stride, n, 256, 128, 2, True)


@triton.jit
def _wide_consumer(a, c, sa, sb, ring, stride, rounds, N: tl.constexpr, PANELS: tl.constexpr):
    m = tl.program_id(1) * 256 + tl.arange(0, 256)
    n = _wide_n(N) + tl.arange(0, 256)
    acc = tl.zeros((256, 256), tl.float32)
    if PANELS:
        pa = a + m[:, None] * stride + tl.arange(0, 64)[None, :]
        # The first private panel overlaps the initial publication of B.
        a0 = tl.load(pa)
        a1 = tl.load(pa + 64)
        tl.debug_barrier()
        for t in tl.static_range(PANELS - 1):
            slot = ring.slot(t % 2)
            b0 = tl.load(tle.gpu.local_ptr(slot.subslice(0, 64, 1)))
            acc = tl.dot(a0, tl.trans(b0), acc)
            b1 = tl.load(tle.gpu.local_ptr(slot.subslice(64, 64, 1)))
            # Once b1 is in registers the producer can reuse this slot.
            # Issue the next private reads before the final K64 dot.
            tl.debug_barrier()
            a0 = tl.load(pa + (t + 1) * 128)
            next1 = tl.load(pa + (t + 1) * 128 + 64)
            acc = tl.dot(a1, tl.trans(b1), acc)
            a1 = next1
        # Drain the last panel without another load from global or a handoff.
        slot = ring.slot((PANELS - 1) % 2)
        b0 = tl.load(tle.gpu.local_ptr(slot.subslice(0, 64, 1)))
        acc = tl.dot(a0, tl.trans(b0), acc)
        b1 = tl.load(tle.gpu.local_ptr(slot.subslice(64, 64, 1)))
        acc = tl.dot(a1, tl.trans(b1), acc)
    else:
        # Bound code size for longer K reductions.
        tl.debug_barrier()
        for t in range(rounds):
            acc = _panel(a, ring, t, stride, m, acc, 128, 2, False, False, False, True)
        acc = _panel(a, ring, rounds, stride, m, acc, 128, 2, False, False, False, False)
    acc = tl.reshape(tl.permute(tl.reshape(acc, (256, 2, 8, 16)), (0, 1, 3, 2)), (256, 256))
    if sa is not None:
        row = tl.load(sa + m)
        col = tl.load(sb + n)
        acc = (acc * (row[:, None] * col[None, :])).to(tl.bfloat16)
    tl.store(c + m[:, None] * N + n[None, :], acc)


@triton.jit
def _wide_gemm(a, b, c, sa, sb, stride, rounds, N: tl.constexpr, PANELS: tl.constexpr):
    ring = tle.gpu.alloc([2, 256, 128], tl.float8e4nv, layout=_WIDE_LAYOUT, nv_mma_shared_layout=False)
    tle.gpu.warp_specialize([
        (_wide_consumer, (a, c, sa, sb, ring, stride, rounds, N, PANELS)),
        (_wide_producer, (b, ring, stride, rounds, N, PANELS)),
    ], [4], [64])


@triton.jit
def _staggered_producer(b, ring, stride, rounds, N: tl.constexpr):
    r = tl.arange(0, 256)
    n = _wide_n(N) + (r // 128) * 128 + (r % 16) * 8 + (r // 16) % 8
    # _stage ends with a CTA barrier. The HCU backend drains outstanding
    # direct-to-LDS copies before that barrier. Publish B[0] to both groups.
    _stage(b, ring, 0, stride, n, 256, 128, 2, False)
    for t in range(rounds):
        # The first barrier publishes B[t+1] in the other slot. The second
        # releases B[t] once both groups have read its last K64 fragment.
        _stage(b, ring, t + 1, stride, n, 256, 128, 2, False)
        tl.debug_barrier()
    # Match the stagger in the drain. Nobody will overwrite the last slot.
    tl.debug_barrier()


@triton.jit
def _staggered_consumer(a, c, sa, sb, ring, stride, rounds, N: tl.constexpr,
                        OFFSET: tl.constexpr, LATE: tl.constexpr):
    m = tl.program_id(1) * 256 + OFFSET + tl.arange(0, 128)
    n = _wide_n(N) + tl.arange(0, 128)
    acc = tl.zeros((128, 256), tl.float32)
    pa = a + m[:, None] * stride + tl.arange(0, 64)[None, :]
    # Carry one private K64 fragment across iterations. In each half,
    # waves 0..3 dot before the rendezvous and waves 4..7 dot after it.
    a0 = tl.load(pa)
    tl.debug_barrier()
    for t in range(rounds):
        slot = ring.slot(t % 2)
        b0 = tl.load(tle.gpu.local_ptr(slot.subslice(0, 64, 1)))
        if LATE:
            tl.debug_barrier()
        a1 = tl.load(pa + t * 128 + 64)
        acc = tl.dot(a0, tl.trans(b0), acc)
        if not LATE:
            tl.debug_barrier()
        b1 = tl.load(tle.gpu.local_ptr(slot.subslice(64, 64, 1)))
        if LATE:
            tl.debug_barrier()
        a0 = tl.load(pa + (t + 1) * 128)
        acc = tl.dot(a1, tl.trans(b1), acc)
        if not LATE:
            tl.debug_barrier()
    # No speculative A or B read past the last panel, including K == 128.
    a1 = tl.load(pa + rounds * 128 + 64)
    slot = ring.slot(rounds % 2)
    b0 = tl.load(tle.gpu.local_ptr(slot.subslice(0, 64, 1)))
    if LATE:
        tl.debug_barrier()
    acc = tl.dot(a0, tl.trans(b0), acc)
    if not LATE:
        tl.debug_barrier()
    b1 = tl.load(tle.gpu.local_ptr(slot.subslice(64, 64, 1)))
    acc = tl.dot(a1, tl.trans(b1), acc)
    # Undo the producer's column permutation in registers. Two N128 scale
    # loads avoid a cross-wave layout conversion in the four-wave groups.
    lo, hi = tl.split(tl.permute(tl.reshape(acc, (128, 2, 8, 16)), (0, 3, 2, 1)))
    row = tl.load(sa + m)
    for i in tl.static_range(2):
        cols = n + i * 128
        col = tl.load(sb + cols)
        part = tl.reshape(lo if i == 0 else hi, (128, 128))
        tl.store(c + m[:, None] * N + cols[None, :], (part * (row[:, None] * col[None, :])).to(tl.bfloat16))


@triton.jit
def _staggered_gemm(a, b, c, sa, sb, stride, rounds, N: tl.constexpr, TAIL_REGS: tl.constexpr):
    ring = tle.gpu.alloc([2, 256, 128], tl.float8e4nv, layout=_WIDE_LAYOUT, nv_mma_shared_layout=False)
    tle.gpu.warp_specialize([
        (_staggered_consumer, (a, c, sa, sb, ring, stride, rounds, N, 0, False)),
        (_staggered_consumer, (a, c, sa, sb, ring, stride, rounds, N, 128, True)),
        (_staggered_producer, (b, ring, stride, rounds, N)),
    ], [4, 4], [TAIL_REGS, 64])


# Each half of the ring holds a batch of consecutive B panels. Issue
# the entire batch before the CTA handoff. The HCU backend supplies a
# single VM drain for all direct-to-LDS copies in this commit group.
@triton.jit
def _publish_batch(base, ring, t, BATCH: tl.constexpr):
    for j in tl.static_range(BATCH):
        offset = (t * BATCH + j) * 64
        slot = (t % 2) * BATCH + j
        tle.gpu.copy(base + offset, ring.slot(slot), [128, 64], is_async=True)
    tle.gpu.async_commit_group()
    tl.debug_barrier()


@triton.jit
def _batch_producer(b, ring, stride, rounds, BATCH: tl.constexpr):
    n = tl.program_id(0) * 128 + tl.arange(0, 128)
    base = b + n[:, None] * stride + tl.arange(0, 64)[None, :]
    _publish_batch(base, ring, 0, BATCH)
    for t in range(rounds):
        _publish_batch(base, ring, t + 1, BATCH)


@triton.jit
def _read_batch(pa, ring, t, acc, BATCH: tl.constexpr, RELEASE: tl.constexpr):
    x = tl.load(pa + t * BATCH * 64)
    for j in tl.static_range(BATCH):
        y = tl.load(tle.gpu.local_ptr(ring.slot((t % 2) * BATCH + j)))
        if j + 1 < BATCH:
            nx = tl.load(pa + (t * BATCH + j + 1) * 64)
        # The final LDS fragment is now private. Release this half of the
        # ring and acquire the next batch before executing the last dot.
        if RELEASE and j == BATCH - 1:
            tl.debug_barrier()
        acc = tl.dot(x, tl.trans(y), acc)
        if j + 1 < BATCH:
            x = nx
    return acc


@triton.jit
def _batch_consumer(a, out, sa, sb, ring, stride, rounds, N: tl.constexpr, BATCH: tl.constexpr):
    m = tl.program_id(1) * 128 + tl.arange(0, 128)
    n = tl.program_id(0) * 128 + tl.arange(0, 128)
    pa = a + m[:, None] * stride + tl.arange(0, 64)[None, :]
    acc = tl.zeros((128, 128), tl.float32)
    tl.debug_barrier()
    for t in range(rounds):
        acc = _read_batch(pa, ring, t, acc, BATCH, True)
    # Drain without reading past the input or waiting for another batch.
    acc = _read_batch(pa, ring, rounds, acc, BATCH, False)
    row = tl.load(sa + m)
    col = tl.load(sb + n)
    tl.store(out + m[:, None] * N + n[None, :], (acc * (row[:, None] * col[None, :])).to(tl.bfloat16))


@triton.jit
def _batch_gemm(a, b, out, sa, sb, stride, rounds, N: tl.constexpr, BATCH: tl.constexpr, LOADERS: tl.constexpr):
    ring = tle.gpu.alloc([2 * BATCH, 128, 64], tl.float8e4nv, layout=_WIDE_LAYOUT, nv_mma_shared_layout=False)
    tle.gpu.warp_specialize([
        (_batch_consumer, (a, out, sa, sb, ring, stride, rounds, N, BATCH)),
        (_batch_producer, (b, ring, stride, rounds, BATCH)),
    ], [LOADERS], [64])


def ws_gemm(a, b, c, *, M, N, K, BM, BN, BK, lds_slots, default_warps, worker_warps,
            axis="auto", fused=True, tail_regs=224, scale_a=None, scale_b=None):
    """Launch C[M,N] = A[M,K] @ B[N,K].T and return the compiled kernel.

    Inputs are contiguous E4M3FN matrices, output defaults to contiguous FP32.
    Full 256x256x128 M-split 8+4 tiles with fused double buffering also
    accept FP32 scale_a[M] and scale_b[N] for BF16 output with A/B/C aligned to 16 bytes.
    worker_warps is a producer count or (extra consumer count, producer count).
    For scaled wide tiles, default_warps=4 and worker_warps=(4, 4) stagger
    two M stripes around CTA barriers. Use (8, 4) as separate default and
    worker counts for the original single consumer group.
    Scaled 128x128x64 tiles with four consumers and 1, 2 or 4 producers
    use two alternating batches of lds_slots // 2 panels without staggering.
    Each batch must be full. Matrix pointers must be 16-byte aligned.
    axis selects the preferred output dimension to distribute across consumers:
    "m" shares B, "n" shares A and "auto" checks tile shape and LDS capacity.
    With fused=True, up to lds_slots - 1 panels are prefetched. A single
    slot uses separate publication and release barriers.
    """
    import torch

    if isinstance(worker_warps, int):
        worker_warps = (worker_warps,)
    if not isinstance(worker_warps, (tuple, list)) or len(worker_warps) not in (1, 2):
        raise ValueError("worker_warps must be a producer count or a (consumer, producer) pair")
    if any(type(x) is not int or x < 1 for x in (M, N, K, BM, BN, BK, lds_slots)):
        raise ValueError("matrix, tile and LDS slot dimensions must be positive integers")
    replicas = replica_count(default_warps)
    if any(type(w) is not int or w not in (1, 2, 4, 8) for w in worker_warps):
        raise ValueError("worker wave counts must be a power of two")
    loaders = worker_warps[-1]
    tail = worker_warps[0] if len(worker_warps) == 2 else 0
    consumers = default_warps + tail
    if consumers + loaders > 16:
        raise ValueError("gfx938 supports at most 16 waves per CTA")
    if BM % 16 or BN % 16 or BK not in (32, 64, 128, 256):
        raise ValueError("BM and BN must be multiples of 16 and BK must be 32, 64, 128 or 256")
    if axis not in ("auto", "m", "n"):
        raise ValueError("axis must be auto, m or n")
    # tile.copy uses a power-of-two tensor even when the logical panel
    # is narrower. Count that entire physical tile in the LDS budget.
    lds_limit = 65536
    min_panel = loaders * 64 * 4
    bm_pad = triton.next_power_of_2(BM)
    bn_pad = triton.next_power_of_2(BN)
    if axis == "auto":
        # Prefer M stripes for wide/rectangular and deep-K tiles. Transpose
        # the roles for a short M tile with room for 32 columns per wave.
        stripe = 16 if BK == 256 else 32
        prefer_n = BM < consumers * stripe <= BN
        fits_m = min_panel <= bn_pad * BK <= lds_limit // lds_slots and (not tail or BM >= 32)
        fits_n = min_panel <= bm_pad * BK <= lds_limit // lds_slots and (not tail or BN >= 32)
        axis = "n" if fits_n and (prefer_n or not fits_m) else "m"
    split_n = axis == "n"
    private = BN if split_n else BM
    shared = bm_pad if split_n else bn_pad
    main = bn_pad if split_n else bm_pad
    extra = 0
    stripe = 0
    if replicas > 1:
        if tail:
            raise ValueError("replicated default groups require a single producer worker")
        stripe = triton.cdiv(private, replicas)
        main = triton.next_power_of_2(stripe)
        if main < 16:
            raise ValueError("each layout replica needs at least one MMAC stripe")
    if tail:
        if private < 32:
            raise ValueError("two consumer groups require at least two stripes")
        # Choose a power-of-two first stripe close to the proportional
        # split. Only the last stripe needs output masking for padded rows.
        target = private * default_warps / consumers
        main = min((1 << i for i in range(4, (private - 1).bit_length())), key=lambda x: abs(x - target))
        extra = triton.next_power_of_2(private - main)
    if (main // 16) * (shared // 16) < default_warps // replicas or (extra // 16) * (shared // 16) < tail:
        raise ValueError("too few MMAC tiles for the requested consumer waves")
    if lds_slots * shared * BK > lds_limit:
        raise ValueError("shared ring exceeds 64 KiB LDS")
    if shared * BK < min_panel:
        raise ValueError("tile too small for direct-to-LDS producer group")
    scaled = scale_a is not None or scale_b is not None
    staggered = scaled and default_warps == 4 and tail == 4
    wide = (((default_warps == 8 and not tail) or staggered) and loaders == 4 and not split_n and
            (BM, BN, BK, lds_slots) == (256, 256, 128, 2) and fused and
            M % BM == 0 and N % BN == 0 and K % BK == 0 and
            all(t.data_ptr() % 16 == 0 for t in (a, b, c)))
    batched = (scaled and default_warps == 4 and not tail and loaders in (1, 2, 4)
               and not split_n and fused and (BM, BN, BK) == (128, 128, 64)
               and lds_slots in (2, 4, 8) and M % BM == 0 and N % BN == 0
               and K % (BK * (lds_slots // 2)) == 0
               and all(t.data_ptr() % 16 == 0 for t in (a, b, c)))
    if scaled:
        if not (wide or batched):
            raise ValueError("scaled BF16 output requires aligned full fused M tiles: 256x256x128 with 8+4 and "
                             "two slots, or 128x128x64 with 4 consumers, 1/2/4 producers and full batches "
                             "of 1/2/4 panels (2/4/8 slots)")
        if any(not isinstance(t, torch.Tensor) or tuple(t.shape) != (size,) or t.dtype != torch.float32
               or t.device != a.device or not t.is_contiguous() for t, size in ((scale_a, M), (scale_b, N))):
            raise ValueError("expected contiguous FP32 scale_a[M] and scale_b[N] on the input device")
    dtype_c = torch.bfloat16 if scaled else torch.float32
    if not a.is_cuda or any(tuple(t.shape) != shape or not t.is_contiguous() or t.device != a.device or t.dtype != dtype
           for t, shape, dtype in ((a, (M, K), torch.float8_e4m3fn), (b, (N, K), torch.float8_e4m3fn),
                                   (c, (M, N), dtype_c))):
        raise ValueError(f"expected contiguous FP8 A[M,K], B[N,K] and {dtype_c} C[M,N] on one device")
    steps = triton.cdiv(K, BK)
    stride = steps * BK
    if max(M * stride, N * stride, M * N) >= 2**31:
        raise ValueError("matrix offsets must fit in signed i32")
    if stride != K:
        # Direct-to-LDS requires a full unmasked K tile.
        a = torch.nn.functional.pad(a, (0, stride - K))
        b = torch.nn.functional.pad(b, (0, stride - K))
    fused = fused and lds_slots > 1
    depth = min(steps, lds_slots - 1) if fused else 0
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    with torch.cuda.device(a.device):
        if batched:
            batch = lds_slots // 2
            return _batch_gemm[(grid[1], grid[0])](
                a, b, c, scale_a, scale_b, stride, steps // batch - 1, N, batch, loaders,
                num_warps=default_warps, num_stages=1, kpack=2, mmac_layout_force=3)
        if staggered:
            return _staggered_gemm[(grid[1], grid[0])](
                a, b, c, scale_a, scale_b, stride, steps - 1, N, tail_regs,
                num_warps=default_warps, num_stages=1, kpack=2, mmac_layout_force=3)
        if wide:
            static_panels = steps if steps <= 10 else 0
            return _wide_gemm[(grid[1], grid[0])](
                a, b, c, scale_a, scale_b, stride, steps - 1, N, static_panels,
                num_warps=default_warps, num_stages=1, kpack=2, mmac_layout_force=3)
        return _ws_gemm[grid](a, b, c, stride, steps - depth, depth, M, N, BM, BN, BK, lds_slots, split_n,
                              fused, main, extra, shared, tail, loaders, tail_regs, stripe, num_warps=default_warps, num_stages=1)
