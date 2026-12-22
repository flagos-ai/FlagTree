"""非 2 幂次 TLE 的边界与 mask 行为测试（GCU400）。

覆盖场景：
  * 全局 ``tl.load`` / ``tl.store`` 在非 2 幂元素数 arena 上的边界 mask、
    ``other``（0 / -inf / NaN）以及尾部哨兵不被写穿；
  * ``tle.gpu.copy`` 的 GMEM->SMEM 与 SMEM->GMEM 带 mask/other 复制，
    包括非 2 幂前导维 slot 与 DTE 路径断言；
  * 非 2 幂 arena 的 alias 视图在带 mask / 不带 mask 下的复制；
  * 运行时 stage 偏移的带 mask 与不带 mask 复制循环；
  * 非连续（转置）local_ptr 视图的尾部 mask 访问；
  * 运行时循环零次迭代时的安全性。

legacy 与 CommonIR 两种 lowering 路径均需通过。``subslice(dim=1)`` 非连续视图在非 2 幂
父 buffer 上仍被 Verifier/copy shape 校验阻塞，相关 strict xfail 见
``test_tle_non_pow2_views.py``；此处直接覆盖 local_ptr 转置回退路径。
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
    _device_guard,
    assert_exact as _assert_exact,
    shared_alloc_count as _shared_alloc_count,
    stage_ir as _stage_ir,
)


def _assert_tail(out, start, expected):
    tail = out[start:]
    if isinstance(expected, float) and expected != expected:  # NaN
        assert torch.isnan(tail).all(), "tail must be NaN"
    else:
        _assert_exact(tail, torch.full_like(tail, expected))


# ---------------------------------------------------------------------------
# Kernels.
# ---------------------------------------------------------------------------

@triton.jit
def _global_mask_kernel(inp, out_masked, out_pad,
                        N: tl.constexpr, BLOCK: tl.constexpr,
                        OTHER: tl.constexpr):
    arena = tle.gpu.alloc([N], dtype=tl.float32, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    offs = tl.arange(0, BLOCK)
    for chunk in tl.range(0, (N + BLOCK - 1) // BLOCK):
        idx = chunk * BLOCK + offs
        m = idx < N
        vals = tl.load(inp + idx, mask=m, other=OTHER)
        tl.store(tle.gpu.local_ptr(arena, (idx,), (BLOCK,)), vals, mask=m)
        tl.store(out_pad + idx, vals)
    tl.debug_barrier()
    for chunk in tl.range(0, (N + BLOCK - 1) // BLOCK):
        idx = chunk * BLOCK + offs
        m = idx < N
        vals = tl.load(tle.gpu.local_ptr(arena, (idx,), (BLOCK,)), mask=m,
                       other=0.0)
        tl.store(out_masked + idx, vals, mask=m)


@triton.jit
def _copy_g2s_mask_kernel(inp, out, out_pad,
                          N: tl.constexpr, TILE: tl.constexpr,
                          CHUNKS: tl.constexpr, OTHER: tl.constexpr):
    arena = tle.gpu.alloc([N], dtype=tl.float32, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    stage = tle.gpu.alloc([3, TILE], dtype=tl.float32, layout=L2,
                          scope=tle.gpu.smem, nv_mma_shared_layout=False)
    s = stage.slot(0)
    on = tl.arange(0, TILE)
    for c in tl.range(0, CHUNKS):
        idx = c * TILE + on
        m = idx < N
        tle.gpu.copy(inp + idx, s, [TILE], mask=m, other=OTHER)
        vals = tl.load(tle.gpu.local_ptr(s, (on,)))
        tl.store(tle.gpu.local_ptr(arena, (idx,), (TILE,)), vals, mask=m)
        tl.store(out_pad + idx, vals)
    tl.debug_barrier()
    for c in tl.range(0, CHUNKS):
        idx = c * TILE + on
        m = idx < N
        vals = tl.load(tle.gpu.local_ptr(arena, (idx,), (TILE,)), mask=m,
                       other=0.0)
        tl.store(out + idx, vals, mask=m)


@triton.jit
def _copy_s2g_mask_kernel(inp, out,
                          N: tl.constexpr, TILE: tl.constexpr,
                          CHUNKS: tl.constexpr):
    stage = tle.gpu.alloc([3, TILE], dtype=tl.float32, layout=L2,
                          scope=tle.gpu.smem, nv_mma_shared_layout=False)
    s = stage.slot(0)
    on = tl.arange(0, TILE)
    for c in tl.range(0, CHUNKS):
        idx = c * TILE + on
        m = idx < N
        tl.store(tle.gpu.local_ptr(s, (on,)),
                 tl.load(inp + idx, mask=m, other=0.0))
        tl.debug_barrier()
        tle.gpu.copy(s, out + idx, [TILE], mask=m)
        tl.debug_barrier()


@triton.jit
def _copy_alias_view_kernel(inp, out,
                            ARENA_N: tl.constexpr, TILE: tl.constexpr,
                            OFF: tl.constexpr, KEEP: tl.constexpr,
                            OTHER: tl.constexpr, MASK: tl.constexpr):
    arena = tle.gpu.alloc([ARENA_N], dtype=tl.float32, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    on = tl.arange(0, TILE)
    for c in tl.range(0, ARENA_N // TILE):
        idx = c * TILE + on
        tl.store(tle.gpu.local_ptr(arena, (idx,), (TILE,)),
                 tl.zeros((TILE,), tl.float32) + 7.0)
    tl.debug_barrier()
    view = tle.gpu.alloc([TILE], dtype=tl.float32, scope=tle.gpu.smem,
                         alias=arena, alias_offset_bytes=OFF * 4,
                         nv_mma_shared_layout=False)
    # OTHER is only consumed by the masked branch; the unmasked case ignores it.
    if MASK:
        m = on < KEEP
        tle.gpu.copy(inp + on, view, [TILE], mask=m, other=OTHER)
    else:
        tle.gpu.copy(inp + on, view, [TILE])
    tl.debug_barrier()
    for c in tl.range(0, ARENA_N // TILE):
        idx = c * TILE + on
        vals = tl.load(tle.gpu.local_ptr(arena, (idx,), (TILE,)))
        tl.store(out + idx, vals)


@triton.jit
def _copy_dynamic_stage_kernel(inp, out,
                               N: tl.constexpr, TILE: tl.constexpr,
                               STAGES: tl.constexpr, OTHER: tl.constexpr,
                               USE_MASK: tl.constexpr):
    # OTHER is only consumed by the masked branch; the unmasked case ignores it.
    buf = tle.gpu.alloc([STAGES, TILE], dtype=tl.float32, layout=L2,
                        scope=tle.gpu.smem, nv_mma_shared_layout=False)
    on = tl.arange(0, TILE)
    for s in tl.range(0, STAGES):
        idx = s * TILE + on
        if USE_MASK:
            m = idx < N
            tle.gpu.copy(inp + idx, buf.slot(s), [TILE], mask=m, other=OTHER)
        else:
            tle.gpu.copy(inp + idx, buf.slot(s), [TILE])
    tl.debug_barrier()
    for s in tl.range(0, STAGES):
        idx = s * TILE + on
        m = idx < N
        vals = tl.load(tle.gpu.local_ptr(buf.slot(s), (on,)))
        tl.store(out + idx, vals, mask=m)


@triton.jit
def _noncontiguous_local_ptr_kernel(inp, out,
                                    M: tl.constexpr, K: tl.constexpr,
                                    MT: tl.constexpr, READ_START: tl.constexpr):
    arena = tle.gpu.alloc([M, K], dtype=tl.float32, layout=L2,
                          scope=tle.gpu.smem, nv_mma_shared_layout=False)
    mi = tl.arange(0, MT)
    ki = tl.arange(0, K)
    row = mi[:, None] + ki[None, :] * 0
    col = ki[None, :] + mi[:, None] * 0
    for chunk in tl.range(0, (M + MT - 1) // MT):
        rows = chunk * MT + row
        m = rows < M
        tl.store(tle.gpu.local_ptr(arena, (rows, col)),
                 tl.load(inp + rows * K + col, mask=m, other=0.0), mask=m)
    tl.debug_barrier()
    zeros = tl.zeros((K, MT), tl.int32)
    tr_row = READ_START + tl.arange(0, MT)[None, :] + zeros
    tr_col = tl.arange(0, K)[:, None] + zeros
    tr_mask = tr_row < M
    tr = tl.load(tle.gpu.local_ptr(arena, (tr_row, tr_col)), mask=tr_mask,
                 other=0.0)
    out_off = tl.arange(0, K)[:, None] * MT + tl.arange(0, MT)[None, :]
    tl.store(out + out_off, tr)


@triton.jit
def _empty_loop_kernel(inp, out, n_active,
                       N: tl.constexpr, BLOCK: tl.constexpr):
    arena = tle.gpu.alloc([N], dtype=tl.float32, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    offs = tl.arange(0, BLOCK)
    for c in tl.range(0, n_active):
        idx = c * BLOCK + offs
        m = idx < N
        vals = tl.load(inp + idx, mask=m, other=7.0)
        tl.store(tle.gpu.local_ptr(arena, (idx,), (BLOCK,)), vals, mask=m)
    tl.debug_barrier()
    for c in tl.range(0, n_active):
        idx = c * BLOCK + offs
        m = idx < N
        vals = tl.load(tle.gpu.local_ptr(arena, (idx,), (BLOCK,)), mask=m,
                       other=3.0)
        tl.store(out + idx, vals, mask=m)


# ---------------------------------------------------------------------------
# Tests.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "n, block",
    [(1, 16), (7, 16), (17, 16), (1000, 64), (40960, 256)],
    ids=lambda v: str(v),
)
def test_global_load_mask(n, block):
    pad = ((n + block - 1) // block) * block
    inp = torch.arange(n, device="cuda", dtype=torch.float32) + 1
    out_masked = torch.full((n,), -99.0, device="cuda", dtype=torch.float32)
    out_pad = torch.full((pad,), -88.0, device="cuda", dtype=torch.float32)
    compiled = _global_mask_kernel[(1,)](
        inp, out_masked, out_pad, N=n, BLOCK=block, OTHER=0.0, num_warps=1,
    )
    _assert_exact(out_masked, inp)
    _assert_exact(out_pad[:n], inp)
    _assert_tail(out_pad, n, 0.0)
    assert f"memdesc<{n}xf32" in _stage_ir(compiled, "ttgir")
    assert _shared_alloc_count(compiled) == 1


@pytest.mark.parametrize(
    "other",
    [0.0, float("-inf"), float("nan")],
    ids=["zero", "ninf", "nan"],
)
def test_global_load_mask_other_values(other):
    n, block = 17, 16
    pad = ((n + block - 1) // block) * block
    inp = torch.arange(n, device="cuda", dtype=torch.float32) + 1
    out_masked = torch.full((n,), -99.0, device="cuda", dtype=torch.float32)
    out_pad = torch.full((pad,), -88.0, device="cuda", dtype=torch.float32)
    _global_mask_kernel[(1,)](
        inp, out_masked, out_pad, N=n, BLOCK=block, OTHER=other, num_warps=1,
    )
    _assert_exact(out_masked, inp)
    _assert_exact(out_pad[:n], inp)
    _assert_tail(out_pad, n, other)


@pytest.mark.parametrize(
    "n, block",
    [(17, 16), (1000, 64)],
    ids=lambda v: str(v),
)
def test_global_store_mask_boundary(n, block):
    pad = ((n + block - 1) // block) * block
    inp = torch.arange(n, device="cuda", dtype=torch.float32) + 1
    sentinel = -99.0
    # Size out_masked to the padded extent so the tail sentinel proves the
    # masked store never writes past n.
    out_masked = torch.full((pad,), sentinel, device="cuda", dtype=torch.float32)
    out_pad = torch.full((pad,), -88.0, device="cuda", dtype=torch.float32)
    _global_mask_kernel[(1,)](
        inp, out_masked, out_pad, N=n, BLOCK=block, OTHER=-7.0, num_warps=1,
    )
    _assert_exact(out_masked[:n], inp)
    _assert_tail(out_masked, n, sentinel)
    # Unmasked store on a padded output shows the same masked load lanes.
    _assert_exact(out_pad[:n], inp)
    _assert_tail(out_pad, n, -7.0)


@pytest.mark.parametrize(
    "n, tile, chunks",
    [(1000, 64, 16), (1000, 128, 8), (17, 16, 2)],
    ids=lambda v: str(v),
)
def test_copy_global_to_smem_mask(n, tile, chunks):
    pad = chunks * tile
    inp = torch.arange(pad, device="cuda", dtype=torch.float32) + 1
    out = torch.full((n,), -99.0, device="cuda", dtype=torch.float32)
    out_pad = torch.full((pad,), -88.0, device="cuda", dtype=torch.float32)
    compiled = _copy_g2s_mask_kernel[(1,)](
        inp, out, out_pad, N=n, TILE=tile, CHUNKS=chunks, OTHER=-1.0,
        num_warps=1,
    )
    _assert_exact(out, inp[:n])
    _assert_exact(out_pad[:n], inp[:n])
    _assert_tail(out_pad, n, -1.0)
    assert f"memdesc<3x{tile}xf32" in _stage_ir(compiled, "ttgir")
    # Large copies lower to the DTE copy_global_to_local op; tiny tails
    # scalarize instead, so only assert the DTE path for the 1000-element case.
    if n >= 1000:
        assert "copy_global_to_local" in _stage_ir(compiled, "gcuir")


@pytest.mark.parametrize(
    "n, tile, chunks",
    [(1000, 64, 16), (17, 16, 2)],
    ids=lambda v: str(v),
)
def test_copy_smem_to_global_mask(n, tile, chunks):
    pad = chunks * tile
    inp = torch.arange(n, device="cuda", dtype=torch.float32) + 1
    out = torch.full((pad,), -77.0, device="cuda", dtype=torch.float32)
    _copy_s2g_mask_kernel[(1,)](
        inp, out, N=n, TILE=tile, CHUNKS=chunks, num_warps=1,
    )
    _assert_exact(out[:n], inp)
    _assert_tail(out, n, -77.0)


def test_copy_alias_view_mask():
    arena_n, tile, off, keep, other = 960, 64, 128, 40, -5.0
    inp = torch.arange(tile, device="cuda", dtype=torch.float32) + 1
    out = torch.zeros(arena_n, device="cuda", dtype=torch.float32)
    _copy_alias_view_kernel[(1,)](
        inp, out, ARENA_N=arena_n, TILE=tile, OFF=off, KEEP=keep,
        OTHER=other, MASK=True, num_warps=1,
    )
    expected = torch.full((arena_n,), 7.0, device="cuda", dtype=torch.float32)
    expected[off:off + keep] = inp[:keep]
    expected[off + keep:off + tile] = other
    _assert_exact(out, expected)


def test_copy_alias_view_unmasked():
    arena_n, tile, off, keep, other = 960, 64, 128, 40, -5.0
    inp = torch.arange(tile, device="cuda", dtype=torch.float32) + 1
    out = torch.zeros(arena_n, device="cuda", dtype=torch.float32)
    compiled = _copy_alias_view_kernel[(1,)](
        inp, out, ARENA_N=arena_n, TILE=tile, OFF=off, KEEP=keep,
        OTHER=other, MASK=False, num_warps=1,
    )
    expected = torch.full((arena_n,), 7.0, device="cuda", dtype=torch.float32)
    expected[off:off + tile] = inp
    _assert_exact(out, expected)
    assert f"memdesc<{arena_n}xf32" in _stage_ir(compiled, "ttgir")
    assert _shared_alloc_count(compiled) == 1


def test_copy_dynamic_stage_mask():
    stages, tile, n = 3, 64, 160
    pad = stages * tile
    inp = torch.arange(pad, device="cuda", dtype=torch.float32) + 1
    out = torch.full((pad,), -55.0, device="cuda", dtype=torch.float32)
    compiled = _copy_dynamic_stage_kernel[(1,)](
        inp, out, N=n, TILE=tile, STAGES=stages, OTHER=-2.0, USE_MASK=True,
        num_warps=1,
    )
    _assert_exact(out[:n], inp[:n])
    _assert_tail(out, n, -55.0)
    assert f"memdesc<{stages}x{tile}xf32" in _stage_ir(compiled, "ttgir")
    assert _shared_alloc_count(compiled) == 1


def test_copy_dynamic_stage_unmasked():
    stages, tile, n = 3, 64, 160
    pad = stages * tile
    inp = torch.arange(pad, device="cuda", dtype=torch.float32) + 1
    out = torch.full((pad,), -55.0, device="cuda", dtype=torch.float32)
    compiled = _copy_dynamic_stage_kernel[(1,)](
        inp, out, N=n, TILE=tile, STAGES=stages, OTHER=-2.0, USE_MASK=False,
        num_warps=1,
    )
    _assert_exact(out[:n], inp[:n])
    _assert_tail(out, n, -55.0)
    assert f"memdesc<{stages}x{tile}xf32" in _stage_ir(compiled, "ttgir")
    assert _shared_alloc_count(compiled) == 1


@pytest.mark.parametrize(
    "m, mt, read_start",
    [(96, 32, 64), (80, 32, 64), (80, 16, 64)],
    ids=lambda v: str(v),
)
def test_noncontiguous_local_ptr_view(m, mt, read_start):
    k = 64
    inp = (torch.arange(m * k, device="cuda", dtype=torch.float32) + 1).reshape(m, k)
    out = torch.zeros(k * mt, device="cuda", dtype=torch.float32)
    compiled = _noncontiguous_local_ptr_kernel[(1,)](
        inp, out, M=m, K=k, MT=mt, READ_START=read_start, num_warps=1,
    )
    expected = torch.zeros((k, mt), device="cuda", dtype=torch.float32)
    valid = m - read_start
    assert 0 < valid <= mt, "test relies on a masked transpose read"
    expected[:, :valid] = inp[read_start:read_start + valid, :].T
    _assert_exact(out.reshape(k, mt), expected)
    ttgir = _stage_ir(compiled, "ttgir")
    assert f"memdesc<{m}x{k}xf32" in ttgir
    assert "memdesc_trans" not in ttgir
    assert "memdesc_subslice" not in ttgir
    assert _shared_alloc_count(compiled) == 1


@pytest.mark.parametrize("n_active", [0, 1, 2])
def test_empty_or_zero_extent(n_active):
    n, block = 17, 16
    inp = torch.arange(n, device="cuda", dtype=torch.float32) + 1
    sentinel = -33.0
    out = torch.full((n,), sentinel, device="cuda", dtype=torch.float32)
    compiled = _empty_loop_kernel[(1,)](
        inp, out, n_active, N=n, BLOCK=block, num_warps=1,
    )
    if n_active == 0:
        _assert_exact(out, torch.full_like(out, sentinel))
    else:
        chunks = (n + block - 1) // block
        active = min(n_active, chunks) * block
        valid = min(active, n)
        _assert_exact(out[:valid], inp[:valid])
        _assert_tail(out, valid, sentinel)
    assert f"memdesc<{n}xf32" in _stage_ir(compiled, "ttgir")
    assert _shared_alloc_count(compiled) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
