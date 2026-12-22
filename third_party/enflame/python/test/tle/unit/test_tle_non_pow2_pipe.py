"""非 2 幂次 TLE pipe capacity / stage 测试（GCU400）。

覆盖 kurama 侧非 2 幂流水线支持：
  * ``tle.gpu.alloc`` 使用非 2 幂 stage 维并配合 ``slot()`` 访问；
  * ``tle.pipe(capacity=3)`` 搭配 rank-2（显式 swizzled layout）与 rank-3
    （layout=None、payload 为 2 幂）buffer，覆盖扁平与嵌套循环，并断言精确的
    ring buffer 形状、pipeline stage 数以及非 2 幂 capacity 生成的
    ``arith.remsi`` slot 选择；
  * ``warp_specialize`` 下非 2 幂 pipe capacity 喂给 ``tl.dot`` consumer；
  * 负向用例：capacity <= 0、字段/capacity 不匹配、rank-2 非 2 幂 layout=None
    （需要显式 layout）。
"""

import importlib.util
import os

import pytest
import torch
import triton
import triton.language as tl

if importlib.util.find_spec("triton.backends.enflame") is None:
    import triton_gcu.triton  # noqa: F401  (register GCU backend)
from torch_gcu import transfer_to_gcu  # noqa: F401  (enables .gcu() on tensors)
import triton.experimental.tle.language as tle

# Recompile on every launch: IR assertions must inspect freshly lowered IR.
os.environ.setdefault("TRITON_ALWAYS_COMPILE", "1")

from _non_pow2_helpers import (  # noqa: E402
    L2,
    L3,
    _device_guard,
    assert_exact as _assert_exact,
    shared_dsm_bytes as _shared_dsm_bytes,
    stage_ir as _stage_ir,
)


# ---------------------------------------------------------------------------
# Flat SPMC pipe with explicit rank-2 layout (capacity 3).
# ---------------------------------------------------------------------------

@triton.jit
def _flat_producer(x_ptr, writer, ITERS: tl.constexpr, BLOCK: tl.constexpr):
    on = tl.arange(0, BLOCK)
    for i in tl.range(0, ITERS):
        slot = writer.acquire(i)
        x = tl.load(x_ptr + i * BLOCK + on)
        tl.store(tle.gpu.local_ptr(slot.data, (on,)), x + i)
        writer.commit(i)


@triton.jit
def _flat_consumer_a(out_ptr, reader, ITERS: tl.constexpr, BLOCK: tl.constexpr):
    on = tl.arange(0, BLOCK)
    for i in tl.range(0, ITERS):
        r = reader.wait(i)
        x = tl.load(tle.gpu.local_ptr(r.slot.data, (on,)))
        tl.store(out_ptr + i * BLOCK + on, x * 2.0)
        reader.release(i)


@triton.jit
def _flat_consumer_b(out_ptr, reader, ITERS: tl.constexpr, BLOCK: tl.constexpr):
    on = tl.arange(0, BLOCK)
    for i in tl.range(0, ITERS):
        r = reader.wait(i)
        x = tl.load(tle.gpu.local_ptr(r.slot.data, (on,)))
        tl.store(out_ptr + i * BLOCK + on, x + 1.0)
        reader.release(i)


@triton.jit
def _flat_pipe_kernel(x_ptr, oa_ptr, ob_ptr,
                      ITERS: tl.constexpr, BLOCK: tl.constexpr,
                      CAP: tl.constexpr):
    smem = tle.gpu.alloc((CAP, BLOCK), dtype=tl.float32, layout=L2,
                         scope=tle.gpu.smem, nv_mma_shared_layout=False)
    p = tle.pipe(capacity=CAP, readers=("ca", "cb"), data=smem)
    writer = p.writer()
    ra = p.reader("ca")
    rb = p.reader("cb")
    tle.gpu.warp_specialize(
        [
            (_flat_producer, (x_ptr, writer, tl.constexpr(ITERS),
                              tl.constexpr(BLOCK))),
            (_flat_consumer_a, (oa_ptr, ra, tl.constexpr(ITERS),
                                tl.constexpr(BLOCK))),
            (_flat_consumer_b, (ob_ptr, rb, tl.constexpr(ITERS),
                                tl.constexpr(BLOCK))),
        ],
        [2, 2], [8, 8],
    )


# ---------------------------------------------------------------------------
# Nested loops with explicit rank-2 / layout=None rank-3 pipes (capacity 3).
# ---------------------------------------------------------------------------

@triton.jit
def _nested2_producer(x_ptr, writer, T, K, BLOCK: tl.constexpr):
    on = tl.arange(0, BLOCK)
    for t in tl.range(0, T):
        for k in tl.range(0, K):
            tile = t * K + k
            slot = writer.acquire(k)
            x = tl.load(x_ptr + tile * BLOCK + on)
            tl.store(tle.gpu.local_ptr(slot.data, (on,)), x + tile)
            writer.commit(k)


@triton.jit
def _nested2_consumer_a(out_ptr, reader, T, K, BLOCK: tl.constexpr):
    on = tl.arange(0, BLOCK)
    for t in tl.range(0, T):
        for k in tl.range(0, K):
            tile = t * K + k
            r = reader.wait(k)
            x = tl.load(tle.gpu.local_ptr(r.slot.data, (on,)))
            tl.store(out_ptr + tile * BLOCK + on, x * 2.0)
            reader.release(k)


@triton.jit
def _nested2_consumer_b(out_ptr, reader, T, K, BLOCK: tl.constexpr):
    on = tl.arange(0, BLOCK)
    for t in tl.range(0, T):
        for k in tl.range(0, K):
            tile = t * K + k
            r = reader.wait(k)
            x = tl.load(tle.gpu.local_ptr(r.slot.data, (on,)))
            tl.store(out_ptr + tile * BLOCK + on, x + 1.0)
            reader.release(k)


@triton.jit
def _nested2_kernel(x_ptr, oa_ptr, ob_ptr, T, K,
                    BLOCK: tl.constexpr, CAP: tl.constexpr):
    smem = tle.gpu.alloc((CAP, BLOCK), dtype=tl.float32, layout=L2,
                         scope=tle.gpu.smem, nv_mma_shared_layout=False)
    p = tle.pipe(capacity=CAP, readers=("ca", "cb"), data=smem)
    writer = p.writer()
    ra = p.reader("ca")
    rb = p.reader("cb")
    tle.gpu.warp_specialize(
        [
            (_nested2_producer, (x_ptr, writer, T, K,
                                 tl.constexpr(BLOCK))),
            (_nested2_consumer_a, (oa_ptr, ra, T, K,
                                   tl.constexpr(BLOCK))),
            (_nested2_consumer_b, (ob_ptr, rb, T, K,
                                   tl.constexpr(BLOCK))),
        ],
        [2, 2], [8, 8],
    )


@triton.jit
def _nested3_producer(x_ptr, writer, T, K, M: tl.constexpr, N: tl.constexpr):
    rows = tl.arange(0, M)[:, None] + tl.arange(0, N)[None, :] * 0
    cols = tl.arange(0, N)[None, :] + tl.arange(0, M)[:, None] * 0
    for t in tl.range(0, T):
        for k in tl.range(0, K):
            tile = t * K + k
            slot = writer.acquire(k)
            x = tl.load(x_ptr + tile * (M * N) + rows * N + cols)
            tl.store(tle.gpu.local_ptr(slot.data, (rows, cols)), x + tile)
            writer.commit(k)


@triton.jit
def _nested3_consumer_a(out_ptr, reader, T, K,
                        M: tl.constexpr, N: tl.constexpr):
    rows = tl.arange(0, M)[:, None] + tl.arange(0, N)[None, :] * 0
    cols = tl.arange(0, N)[None, :] + tl.arange(0, M)[:, None] * 0
    for t in tl.range(0, T):
        for k in tl.range(0, K):
            tile = t * K + k
            r = reader.wait(k)
            x = tl.load(tle.gpu.local_ptr(r.slot.data, (rows, cols)))
            tl.store(out_ptr + tile * (M * N) + rows * N + cols, x * 2.0)
            reader.release(k)


@triton.jit
def _nested3_consumer_b(out_ptr, reader, T, K,
                        M: tl.constexpr, N: tl.constexpr):
    rows = tl.arange(0, M)[:, None] + tl.arange(0, N)[None, :] * 0
    cols = tl.arange(0, N)[None, :] + tl.arange(0, M)[:, None] * 0
    for t in tl.range(0, T):
        for k in tl.range(0, K):
            tile = t * K + k
            r = reader.wait(k)
            x = tl.load(tle.gpu.local_ptr(r.slot.data, (rows, cols)))
            tl.store(out_ptr + tile * (M * N) + rows * N + cols, x + 1.0)
            reader.release(k)


@triton.jit
def _nested3_kernel(x_ptr, oa_ptr, ob_ptr, T, K,
                    M: tl.constexpr, N: tl.constexpr, CAP: tl.constexpr):
    smem = tle.gpu.alloc((CAP, M, N), dtype=tl.float32, layout=None,
                         scope=tle.gpu.smem, nv_mma_shared_layout=False)
    p = tle.pipe(capacity=CAP, readers=("ca", "cb"), data=smem)
    writer = p.writer()
    ra = p.reader("ca")
    rb = p.reader("cb")
    tle.gpu.warp_specialize(
        [
            (_nested3_producer, (x_ptr, writer, T, K,
                                 tl.constexpr(M), tl.constexpr(N))),
            (_nested3_consumer_a, (oa_ptr, ra, T, K,
                                   tl.constexpr(M), tl.constexpr(N))),
            (_nested3_consumer_b, (ob_ptr, rb, T, K,
                                   tl.constexpr(M), tl.constexpr(N))),
        ],
        [2, 2], [8, 8],
    )


# ---------------------------------------------------------------------------
# Non-power-of-two stage dimension with explicit slot() access.
# ---------------------------------------------------------------------------

@triton.jit
def _stage_slot_kernel(inp, out,
                       STAGES: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
    buf = tle.gpu.alloc([STAGES, R, C], dtype=tl.float32, layout=L3,
                        scope=tle.gpu.smem, nv_mma_shared_layout=False)
    ri = tl.arange(0, R)[:, None] + tl.arange(0, C)[None, :] * 0
    ci = tl.arange(0, C)[None, :] + tl.arange(0, R)[:, None] * 0
    for s in tl.range(0, STAGES):
        src = s * (R * C) + ri * C + ci
        tl.store(tle.gpu.local_ptr(buf.slot(s), (ri, ci)), tl.load(inp + src))
    tl.debug_barrier()
    for s in tl.range(0, STAGES):
        dst = s * (R * C) + ri * C + ci
        vals = tl.load(tle.gpu.local_ptr(buf.slot(s), (ri, ci)))
        tl.store(out + dst, vals + 5.0)


# ---------------------------------------------------------------------------
# Non-power-of-two capacity pipe feeding tl.dot.
# ---------------------------------------------------------------------------

@triton.jit
def _dot_pipe_producer(a_ptr, b_ptr, writer,
                       K_TILES: tl.constexpr, K: tl.constexpr,
                       BM: tl.constexpr, BK: tl.constexpr,
                       BN: tl.constexpr, N: tl.constexpr):
    ar = tl.arange(0, BM)[:, None] + tl.arange(0, BK)[None, :] * 0
    ac = tl.arange(0, BK)[None, :] + tl.arange(0, BM)[:, None] * 0
    br = tl.arange(0, BK)[:, None] + tl.arange(0, BN)[None, :] * 0
    bc = tl.arange(0, BN)[None, :] + tl.arange(0, BK)[:, None] * 0
    for kt in tl.range(0, K_TILES):
        slot = writer.acquire(kt)
        av = tl.load(a_ptr + ar * K + kt * BK + ac)
        bv = tl.load(b_ptr + (kt * BK + br) * N + bc)
        # Keep a compute op before storing so the producer lowers to
        # local_store + gcu.mfence instead of an unfenced DTE copy.
        tl.store(tle.gpu.local_ptr(slot.a_buf, (ar, ac)), av + 1.0)
        tl.store(tle.gpu.local_ptr(slot.b_buf, (br, bc)), bv + 1.0)
        writer.commit(kt)


@triton.jit
def _dot_pipe_consumer(c_ptr, reader,
                       K_TILES: tl.constexpr,
                       BM: tl.constexpr, BK: tl.constexpr,
                       BN: tl.constexpr, N: tl.constexpr):
    ar = tl.arange(0, BM)[:, None] + tl.arange(0, BK)[None, :] * 0
    ac = tl.arange(0, BK)[None, :] + tl.arange(0, BM)[:, None] * 0
    br = tl.arange(0, BK)[:, None] + tl.arange(0, BN)[None, :] * 0
    bc = tl.arange(0, BN)[None, :] + tl.arange(0, BK)[:, None] * 0
    acc = tl.zeros((BM, BN), tl.float32)
    for kt in tl.range(0, K_TILES):
        r = reader.wait(kt)
        a = tl.load(tle.gpu.local_ptr(r.slot.a_buf, (ar, ac)))
        b = tl.load(tle.gpu.local_ptr(r.slot.b_buf, (br, bc)))
        acc = tl.dot(a, b, acc=acc)
        reader.release(kt)
    mi = tl.arange(0, BM)[:, None]
    ni = tl.arange(0, BN)[None, :]
    tl.store(c_ptr + mi * N + ni, acc)


@triton.jit
def _dot_pipe_kernel(a_ptr, b_ptr, c_ptr,
                     K_TILES: tl.constexpr, K: tl.constexpr,
                     BM: tl.constexpr, BK: tl.constexpr,
                     BN: tl.constexpr, N: tl.constexpr,
                     CAP: tl.constexpr):
    a_buf = tle.gpu.alloc((CAP, BM, BK), dtype=tl.float32, layout=None,
                          scope=tle.gpu.smem, nv_mma_shared_layout=False)
    b_buf = tle.gpu.alloc((CAP, BK, BN), dtype=tl.float32, layout=None,
                          scope=tle.gpu.smem, nv_mma_shared_layout=False)
    p = tle.pipe(capacity=CAP, a_buf=a_buf, b_buf=b_buf)
    writer = p.writer()
    reader = p.reader()
    tle.gpu.warp_specialize(
        [
            (_dot_pipe_producer, (a_ptr, b_ptr, writer,
                                  tl.constexpr(K_TILES), tl.constexpr(K),
                                  tl.constexpr(BM), tl.constexpr(BK),
                                  tl.constexpr(BN), tl.constexpr(N))),
            (_dot_pipe_consumer, (c_ptr, reader,
                                  tl.constexpr(K_TILES),
                                  tl.constexpr(BM), tl.constexpr(BK),
                                  tl.constexpr(BN), tl.constexpr(N))),
        ],
        [4], [8],
    )


# ---------------------------------------------------------------------------
# Negative-case kernels.
# ---------------------------------------------------------------------------

@triton.jit
def _neg_pipe_exchange(x_ptr, writer, reader):
    tle.gpu.warp_specialize(
        [
            (_flat_consumer_a, (x_ptr, reader, tl.constexpr(1),
                                tl.constexpr(64))),
            (_flat_producer, (x_ptr, writer, tl.constexpr(1),
                              tl.constexpr(64))),
        ],
        [1], [8],
    )


@triton.jit
def _neg_pipe_capacity_kernel(x_ptr, CAP: tl.constexpr):
    smem = tle.gpu.alloc((2, 64), dtype=tl.float32, layout=L2,
                         scope=tle.gpu.smem, nv_mma_shared_layout=False)
    p = tle.pipe(capacity=CAP, data=smem)
    _neg_pipe_exchange(x_ptr, p.writer(), p.reader())


@triton.jit
def _neg_mismatch_kernel(x_ptr):
    smem = tle.gpu.alloc((2, 64), dtype=tl.float32, layout=L2,
                         scope=tle.gpu.smem, nv_mma_shared_layout=False)
    p = tle.pipe(capacity=3, data=smem)
    _neg_pipe_exchange(x_ptr, p.writer(), p.reader())


@triton.jit
def _neg_rank2_layout_none_kernel(x_ptr):
    smem = tle.gpu.alloc((3, 64), dtype=tl.float32, layout=None,
                         scope=tle.gpu.smem, nv_mma_shared_layout=False)
    p = tle.pipe(capacity=3, data=smem)
    _neg_pipe_exchange(x_ptr, p.writer(), p.reader())


# ---------------------------------------------------------------------------
# Tests.
# ---------------------------------------------------------------------------

def test_pipe_nonpow2_capacity_flat():
    cap, iters, block = 3, 7, 64
    total = iters * block
    x = torch.arange(total, device="cuda", dtype=torch.float32) + 1
    oa = torch.zeros_like(x)
    ob = torch.zeros_like(x)
    compiled = _flat_pipe_kernel[(1,)](
        x, oa, ob, ITERS=iters, BLOCK=block, CAP=cap, num_warps=1,
    )
    base = x + torch.arange(iters, device="cuda",
                            dtype=torch.float32).repeat_interleave(block)
    _assert_exact(oa, base * 2.0)
    _assert_exact(ob, base + 1.0)
    ttgir = _stage_ir(compiled, "ttgir")
    assert f"memdesc<{cap}x{block}xf32" in ttgir
    assert f"capacity = {cap} : i32" in ttgir
    gcuir = _stage_ir(compiled, "gcuir")
    assert f"memref<{cap}x{block}xf32, 2>" in gcuir
    assert f"gcu.pipeline<{cap}, 1, 4, <local>, true>" in gcuir
    # Non-power-of-two capacity takes the modulo path, never the AND mask.
    assert "arith.remsi" in gcuir
    assert _shared_dsm_bytes(compiled) == cap * block * 4


def test_pipe_nonpow2_capacity_nested_rank2():
    cap, t, k, block = 3, 3, 5, 64
    total = t * k * block
    x = torch.arange(total, device="cuda", dtype=torch.float32) + 1
    oa = torch.zeros_like(x)
    ob = torch.zeros_like(x)
    compiled = _nested2_kernel[(1,)](
        x, oa, ob, t, k, BLOCK=block, CAP=cap, num_warps=1,
    )
    tile_id = torch.arange(t * k, device="cuda",
                           dtype=torch.float32).repeat_interleave(block)
    base = x + tile_id
    _assert_exact(oa, base * 2.0)
    _assert_exact(ob, base + 1.0)
    gcuir = _stage_ir(compiled, "gcuir")
    assert f"memref<{cap}x{block}xf32, 2>" in gcuir
    assert f"gcu.pipeline<{cap}, 1, 4, <local>, true>" in gcuir
    assert "arith.remsi" in gcuir
    assert _shared_dsm_bytes(compiled) == cap * block * 4


def test_pipe_nonpow2_capacity_nested_rank3():
    cap, t, k, m, n = 3, 3, 5, 8, 8
    total = t * k * m * n
    x = torch.arange(total, device="cuda", dtype=torch.float32) + 1
    oa = torch.zeros_like(x)
    ob = torch.zeros_like(x)
    compiled = _nested3_kernel[(1,)](
        x, oa, ob, t, k, M=m, N=n, CAP=cap, num_warps=1,
    )
    tile_id = torch.arange(t * k, device="cuda",
                           dtype=torch.float32).repeat_interleave(m * n)
    base = x + tile_id
    _assert_exact(oa, base * 2.0)
    _assert_exact(ob, base + 1.0)
    ttgir = _stage_ir(compiled, "ttgir")
    assert f"memdesc<{cap}x{m}x{n}xf32" in ttgir
    gcuir = _stage_ir(compiled, "gcuir")
    assert f"memref<{cap}x{m}x{n}xf32, 2>" in gcuir
    assert f"gcu.pipeline<{cap}, 1, 4, <local>, true>" in gcuir
    assert "arith.remsi" in gcuir
    assert _shared_dsm_bytes(compiled) == cap * m * n * 4


@pytest.mark.parametrize("stages", [3, 5])
def test_logical_alloc_stage_slot(stages):
    r, c = 16, 64
    total = stages * r * c
    inp = torch.arange(total, device="cuda", dtype=torch.float32) + 1
    out = torch.zeros_like(inp)
    compiled = _stage_slot_kernel[(1,)](
        inp, out, STAGES=stages, R=r, C=c, num_warps=1,
    )
    _assert_exact(out, inp + 5.0)
    ttgir = _stage_ir(compiled, "ttgir")
    assert f"memdesc<{stages}x{r}x{c}xf32" in ttgir
    gcuir = _stage_ir(compiled, "gcuir")
    assert f"memref<{stages}x{r}x{c}xf32, 2>" in gcuir
    assert _shared_dsm_bytes(compiled) == total * 4


@pytest.mark.parametrize("k_tiles", [3, 7])
def test_pipe_nonpow2_with_dot(k_tiles):
    cap, bm, bk, bn = 3, 16, 16, 16
    k = k_tiles * bk
    n = bn
    a = (torch.arange(bm * k, device="cuda") % 5).reshape(bm, k).float()
    b = (torch.arange(k * n, device="cuda") % 3).reshape(k, n).float()
    c = torch.zeros((bm, n), device="cuda", dtype=torch.float32)
    compiled = _dot_pipe_kernel[(1,)](
        a, b, c, K_TILES=k_tiles, K=k,
        BM=bm, BK=bk, BN=bn, N=n, CAP=cap, num_warps=1,
    )
    expected = (a.cpu() + 1.0) @ (b.cpu() + 1.0)
    _assert_exact(c.cpu(), expected)
    ttgir = _stage_ir(compiled, "ttgir")
    assert f"memdesc<{cap}x{bm}x{bk}xf32" in ttgir
    assert f"memdesc<{cap}x{bk}x{bn}xf32" in ttgir
    gcuir = _stage_ir(compiled, "gcuir")
    assert f"memref<{cap}x{bm}x{bk}xf32, 2>" in gcuir
    assert f"memref<{cap}x{bk}x{bn}xf32, 2>" in gcuir
    assert f"gcu.pipeline<{cap}, 1, 4, <local>, true>" in gcuir
    assert "gcu.matmul" in gcuir
    assert "arith.remsi" in gcuir
    assert _shared_dsm_bytes(compiled) == cap * (bm * bk + bk * bn) * 4


@pytest.mark.parametrize("cap", [0, -1], ids=["zero", "neg"])
def test_pipe_negative_capacity(cap):
    x = torch.zeros(64, device="cuda", dtype=torch.float32)
    with pytest.raises(Exception, match="capacity must be positive"):
        _neg_pipe_capacity_kernel[(1,)](x, CAP=cap, num_warps=1)


def test_pipe_field_capacity_mismatch():
    x = torch.zeros(64, device="cuda", dtype=torch.float32)
    with pytest.raises(Exception, match="leading dimension must equal capacity"):
        _neg_mismatch_kernel[(1,)](x, num_warps=1)


def test_pipe_rank2_nonpow2_requires_explicit_layout():
    x = torch.zeros(64, device="cuda", dtype=torch.float32)
    with pytest.raises(Exception,
                       match="non-power-of-two payload dimension must be a multiple of 16"):
        _neg_rank2_layout_none_kernel[(1,)](x, num_warps=1)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
