"""Family-agnostic Triton kernel sources for the RPU backend.

Every kernel is assembled from the same contract data and specialised by
constexpr values; there is no per-family wrapper module and no code path that
is selected by a model or test name. Arithmetic contracts select the real graph and its ABI; the same public
dispatcher serves each family without importing model-specific scripts.
"""
from typing import Any


def flash_attention_kernel(triton: Any, tl: Any):
    """Build the single FlashAttention AST used by every registered profile."""

    @triton.jit
    def flash_attention_family(
        out,
        q,
        k,
        v,
        mask,
        scalar,
        kspm,
        vspm,
        PROFILE: tl.constexpr,
        SEQ_Q: tl.constexpr,
        SEQ_K: tl.constexpr,
        PHYSICAL_SEQ_Q: tl.constexpr,
        PHYSICAL_MASK_K: tl.constexpr,
        D_PHYS: tl.constexpr,
        D_BLOCK: tl.constexpr,
        BQ: tl.constexpr,
        BKV: tl.constexpr,
        KV_TILE: tl.constexpr,
        Q_HEADS_PER_CORE: tl.constexpr,
        PER_IMAGE_CTX: tl.constexpr,
        CACHE_LEN: tl.constexpr,
        SCALE: tl.constexpr,
        MASK_KIND: tl.constexpr,
    ):
        pid_q = tl.program_id(0)
        pid_h = tl.program_id(1)
        q_rows = pid_q * BQ + tl.arange(0, BQ)
        dims = tl.arange(0, D_BLOCK)
        physical_lane = dims[None, :] < D_PHYS

        # packed-A stores two heads per core with physical D80; PACKED_B/packed use one
        # effective head per core.  The branch is constexpr-specialised.
        q_stride = D_PHYS * Q_HEADS_PER_CORE
        q_head = pid_h
        if PROFILE != 2 and PROFILE < 101:
            q_stride = D_PHYS
        if PROFILE == 2 or PROFILE >= 101:
            q_offs = (q_rows[:, None] * q_stride + q_head * D_PHYS + dims[None, :])
        else:
            q_offs = q_rows[:, None] * q_stride + dims[None, :]
        q_limit = SEQ_Q
        if PROFILE == 2 or PROFILE == 3:
            q_limit = scalar
        q_valid = (q_rows < q_limit)[:, None]
        if PROFILE == 2:
            q_valid = q_valid & physical_lane
        q_load_mask = physical_lane if PROFILE == 2 else q_valid
        if PROFILE >= 101:
            q_load_mask = q_valid & physical_lane
        q_tile = tl.load(q + q_offs, mask=q_load_mask, other=0.0)

        row_max = tl.full((BQ, ), float("-inf"), tl.float32)
        row_sum = tl.zeros((BQ, ), tl.float32)
        acc = tl.zeros((BQ, D_BLOCK), tl.float32)

        if PROFILE == 2 or PROFILE == 103:
            image = pid_q // (PER_IMAGE_CTX // BQ)
            kv_image_base = image * PER_IMAGE_CTX
            kv_head_base = pid_h * SEQ_Q
        else:
            kv_image_base = 0
            # packed physical KV rows are padded to 864 for the 8-way packed
            # descriptor; the logical loop still stops at K=850.
            kv_head_base = pid_h * (PHYSICAL_MASK_K if PROFILE == 4 else SEQ_K)
            if PROFILE >= 101:
                kv_head_base = 0

        loop_end = SEQ_K
        if PROFILE == 2:
            loop_end = scalar
        for kv_start in tl.range(0, loop_end, BKV):
            kv_lanes = tl.arange(0, KV_TILE)
            # Keep the image base and loop induction scalar until after their
            # addition.  This is the exact TTIR shape consumed by the strict
            # PackedA pointer recognizer (splat(image_base + kv_start) + range).
            if PROFILE == 2 or PROFILE == 103:
                kv_base = kv_image_base + kv_start
                kv_rows = kv_base + kv_lanes
            else:
                kv_rows = kv_start + kv_lanes
            kv_valid = kv_lanes < BKV
            if PROFILE != 2 and PROFILE != 3:
                if PROFILE == 103:
                    kv_valid = kv_valid & ((kv_start + kv_lanes) < PER_IMAGE_CTX)
                else:
                    kv_valid = kv_valid & (kv_rows < SEQ_K)
            effective_rows = kv_head_base + kv_rows
            kv_offs = effective_rows[:, None] * D_PHYS + dims[None, :]
            kv_load_mask = physical_lane if PROFILE == 2 else kv_valid[:, None]
            if PROFILE >= 101:
                kv_load_mask = kv_valid[:, None] & physical_lane
            k_tile = tl.load(k + kv_offs, mask=kv_load_mask, other=0.0)
            v_tile = tl.load(v + kv_offs, mask=kv_load_mask, other=0.0)
            score = tl.dot(q_tile, tl.trans(k_tile)) * SCALE

            if MASK_KIND == 3:
                query_offset = scalar
                if PROFILE == 102:
                    # Runtime launcher passes total context here, not sQryAcc.
                    query_offset = scalar - SEQ_Q
                score = tl.where((query_offset + q_rows)[:, None] >= kv_rows[None, :], score, float("-inf"))
            elif MASK_KIND != 0:
                mask_offs = (q_rows[:, None] * PHYSICAL_MASK_K + kv_rows[None, :])
                if PROFILE == 101 or PROFILE == 102:
                    if MASK_KIND == 4:
                        mask_offs = kv_rows[None, :]
                    elif MASK_KIND == 5 or MASK_KIND == 6:
                        mask_offs += pid_h * SEQ_Q * PHYSICAL_MASK_K
                mask_valid = (q_rows < q_limit)[:, None] & (kv_lanes < BKV)[None, :]
                if PROFILE == 4 or PROFILE == 101 or PROFILE == 102:
                    mask_valid = mask_valid & (kv_rows < PHYSICAL_MASK_K)[None, :]
                additive = tl.load(mask + mask_offs, mask=mask_valid, other=float("-inf"))
                score = score + additive

            if (PROFILE == 101 or PROFILE == 102) and SEQ_K % BKV != 0:
                # Zero-loaded K still contributes exp(0) unless the score is
                # explicitly excluded from both reductions and PV.
                score = tl.where(kv_rows[None, :] < SEQ_K, score, float("-inf"))

            new_max = tl.maximum(row_max, tl.max(score, axis=1))
            exp_max = new_max
            if (PROFILE == 101 or PROFILE == 102) and MASK_KIND != 0 and MASK_KIND != 3:
                # A masked prefix may have no valid key yet. Keep zero mass
                # until a later block supplies a finite maximum.
                exp_max = tl.where(new_max == float("-inf"), 0.0, new_max)
            alpha = tl.exp(row_max - exp_max)
            prob = tl.exp(score - exp_max[:, None])
            row_sum = row_sum * alpha + tl.sum(prob, axis=1)
            acc = acc * alpha[:, None] + tl.dot(prob.to(tl.float16), v_tile)
            row_max = new_max

        result = (acc / row_sum[:, None]).to(tl.float16)
        # the Packed-A store is lane-only: its logical row extent is
        # carried by the per-image runtime loop/launch contract, while the
        # physical D80 writer predicate must stay exactly `dims < 80`.
        # PACKED_B/packed retain their logical-Q tail predicate on the output store.
        store_mask = physical_lane if PROFILE == 2 else q_valid
        if PROFILE >= 101:
            store_mask = q_valid & physical_lane
        tl.store(out + q_offs, result, mask=store_mask)

    return flash_attention_family


def parallel_linear_kernel(triton: Any, tl: Any):
    """Build the FP16 packed-weight ParallelLinear AST.

    The logical result is per-core partial Y for row TP, per-core columns for
    col TP. Collective reduction/gather is deliberately not hidden here.
    """
    globals()['tl'] = tl

    @triton.jit
    def parallel_linear(X, W, Scale, Bias, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, CORES: tl.constexpr,
                        ROW: tl.constexpr, HAS_BIAS: tl.constexpr, TILE_M: tl.constexpr, TILE_N: tl.constexpr,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, ACCUM: tl.constexpr, K_PANEL: tl.constexpr):
        c = tl.program_id(2)
        rm = tl.arange(0, BLOCK_M)
        rn = tl.arange(0, BLOCK_N)
        rows = tl.program_id(1) * TILE_M + rm
        cols = tl.program_id(0) * TILE_N + rn
        rk = tl.arange(0, K_PANEL)
        # ACCUM selects the arithmetic contract of the same family: 0 rounds
        # every K panel back to FP16 (accepted K128-panel contract), 1 keeps one
        # FP32 accumulator across the whole K and rounds once before the store.
        if ACCUM == 0:
            acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float16)
        else:
            acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for kb in range(tl.cdiv(K, K_PANEL)):
            ks = kb * K_PANEL + rk
            a = tl.load(X + c * M * K + rows[:, None] * K + ks[None, :],
                        (rm[:, None] < TILE_M) & (rows[:, None] < M) & (ks[None, :] < K), 0)
            # Packed DDR weights have physical order [N/16, K/16, core, 16, 16].
            wi = (((cols[None, :] // 16 *
                    (K // 16) + ks[:, None] // 16) * CORES + c) * 16 + cols[None, :] % 16) * 16 + ks[:, None] % 16
            b = tl.load(W + wi, (ks[:, None] < K) & (rn[None, :] < TILE_N) & (cols[None, :] < N), 0)
            if ACCUM == 0:
                acc = tl.dot(a, b, acc.to(tl.float32)).to(tl.float16)
            else:
                acc = tl.dot(a, b, acc)
        if HAS_BIAS:
            bi = cols if ROW else c * N + cols
            bias = tl.load(Bias + bi, (rn < TILE_N) & (cols < N), 0)
            if ROW:
                bias = tl.where(c == 0, bias, 0)
            acc = acc + bias[None, :]
        tl.store(Y + c * M * N + rows[:, None] * N + cols[None, :], acc,
                 (rm[:, None] < TILE_M) & (rows[:, None] < M) & (rn[None, :] < TILE_N) & (cols[None, :] < N))

    return parallel_linear


def parallel_linear_full_k_kernel(triton: Any, tl: Any):
    """Build the accepted FP16 PL graph with a full-K FP32 accumulator.

    Logical row-major weights carry explicit attributes for the board adapter's
    packed layout. Row partition returns partials; bias belongs to core zero.
    """
    globals()['tl'] = tl

    @triton.jit
    def _pl_subtile(y, x, w, bias, pm, pn, pc, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, FK: tl.constexpr,
                    TM: tl.constexpr, TN: tl.constexpr, RB: tl.constexpr, RM: tl.constexpr, CB: tl.constexpr,
                    CN: tl.constexpr, ROW: tl.constexpr, HAS_BIAS: tl.constexpr):
        rows = pm * TM + RB + tl.arange(0, RM)
        cols = pn * TN + CB + tl.arange(0, CN)
        ks = tl.arange(0, 128)
        mr, mc = rows < M, cols < N
        if HAS_BIAS:
            if ROW:
                delta = tl.load(bias + cols, mc & (pc == 0), other=0).to(tl.float32)
            else:
                delta = tl.load(bias + (pc * N + cols), mc, other=0).to(tl.float32)
        acc = tl.zeros((RM, CN), tl.float32)
        for kb in tl.static_range(0, K, 128):
            amask, bmask = mr[:, None], mc[:, None]
            if kb + 128 > K:
                kmask = ks < (K - kb)
                amask = amask & kmask[None, :]
                bmask = bmask & kmask[None, :]
            if ROW:
                a = tl.load(x + rows[:, None] * K + pc * (M * K) + kb + ks[None, :], amask, other=0)
                b = tl.load(w + cols[:, None] * FK + pc * K + kb + ks[None, :], bmask, other=0)
            else:
                a = tl.load(x + rows[:, None] * K + kb + ks[None, :], amask, other=0)
                b = tl.load(w + cols[:, None] * FK + pc * (N * K) + kb + ks[None, :], bmask, other=0)
            acc = tl.dot(a, tl.trans(b), acc)
        if HAS_BIAS:
            acc = acc + delta[None, :]
        tl.store(y + rows[:, None] * N + pc * (M * N) + cols[None, :], acc.to(tl.float16), mr[:, None] & mc[None, :])

    @triton.jit
    def parallel_linear(y, x, w, bias, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, FK: tl.constexpr,
                        TM: tl.constexpr, TN: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr, ROW: tl.constexpr,
                        HAS_BIAS: tl.constexpr):
        pm, pn, pc = tl.program_id(1), tl.program_id(0), tl.program_id(2)
        for ri in tl.static_range(len(ROWS)):
            for ci in tl.static_range(len(COLS)):
                _pl_subtile(y, x, w, bias, pm, pn, pc, M, N, K, FK, TM, TN, ROWS[ri][0], ROWS[ri][1], COLS[ci][0],
                            COLS[ci][1], ROW, HAS_BIAS)

    return parallel_linear


# One construction entry per family. Compilation code asks for the kernel of a
# contract family and never imports a family module directly.
_KERNEL_BUILDERS = {
    "flash_attention": flash_attention_kernel,
    "parallel_linear": parallel_linear_kernel,
}


def build_kernel(family: str, triton: Any, tl: Any, *, accumulation=None):
    """Build the Triton kernel source for a contract family."""
    if family == "parallel_linear" and accumulation == "full_f32":
        return parallel_linear_full_k_kernel(triton, tl)
    try:
        builder = _KERNEL_BUILDERS[family]
    except KeyError:
        raise NotImplementedError(f"no Triton kernel for RPU family {family!r}") from None
    return builder(triton, tl)
