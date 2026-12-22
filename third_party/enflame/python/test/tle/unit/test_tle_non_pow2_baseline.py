"""非 2 幂次 TLE alloc/load 的 GCU400 基线行为矩阵。

覆盖场景：
  * rank-1 物理 arena 承载非 2 幂元素个数（f32 / uint8）；
  * rank-2 显式 swizzled layout，前导维为非 2 幂；
  * 非 2 幂 arena 上的 tl.dot（M = 160 / 48 / 96）；
  * local_ptr 使用显式 ``shape=`` 关键字。

已知缺口均用 strict xfail 固定，修复后应移除对应 xfail 并改为正向断言：
  * 逻辑 rank-2 alloc 被前端 NVIDIA 后端门控拒绝；
  * 逻辑 rank-3 alloc + slot 被同一门控拒绝；
  * 整块 load() 抛出原始 Triton block_type 2 幂错误，缺少 TLE 级诊断；
  * 非 2 幂 memdesc 的 reshape 在 CommonIR/legacy 路径均触发断言；
  * 非 2 幂 memdesc 的 subslice().load() 在 lowering 阶段失败。

会触发 abort 的用例放在子进程中执行，避免 C++ 断言终止 pytest 进程。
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
    ELEMENT_BYTES,
    L2,
    _device_guard,
    assert_exact as _assert_exact,
    count_local_allocs as _count_local_allocs,
    run_kernel_script as _run_kernel_script,
    shared_dsm_bytes as _shared_dsm_bytes,
    stage_ir as _stage_ir,
)


# ---------------------------------------------------------------------------
# Working baseline kernels.
# ---------------------------------------------------------------------------

@triton.jit
def _arena_rank1_kernel(src, dst, N: tl.constexpr, CT: tl.constexpr, DTYPE: tl.constexpr):
    arena = tle.gpu.alloc([N], dtype=DTYPE, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    offsets = tl.arange(0, CT)
    for chunk in tl.range(0, N // CT):
        idx = chunk * CT + offsets
        tl.store(tle.gpu.local_ptr(arena, (idx, )), tl.load(src + idx))
    tl.debug_barrier()
    for chunk in tl.range(0, N // CT):
        idx = chunk * CT + offsets
        tl.store(dst + idx, tl.load(tle.gpu.local_ptr(arena, (idx, ))))


@triton.jit
def _rank2_explicit_swizzled(src, dst, M: tl.constexpr, K: tl.constexpr, MT: tl.constexpr):
    arena = tle.gpu.alloc([M, K], dtype=tl.float32, layout=L2, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    mi = tl.arange(0, MT)
    ki = tl.arange(0, K)
    row = mi[:, None] + ki[None, :] * 0
    col = ki[None, :] + mi[:, None] * 0
    for m in tl.range(0, M // MT):
        rows = m * MT + row
        tl.store(tle.gpu.local_ptr(arena, (rows, col)), tl.load(src + rows * K + col))
    tl.debug_barrier()
    for m in tl.range(0, M // MT):
        rows = m * MT + row
        tl.store(dst + rows * K + col, tl.load(tle.gpu.local_ptr(arena, (rows, col))))


@triton.jit
def _dot_nonpow2_m(a_ptr, b_ptr, c_ptr, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr, MT: tl.constexpr):
    arena = tle.gpu.alloc([M, K], dtype=tl.float32, layout=L2, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    mi = tl.arange(0, MT)
    ki = tl.arange(0, K)
    ni = tl.arange(0, N)
    row = mi[:, None] + ki[None, :] * 0
    col = ki[None, :] + mi[:, None] * 0
    for m in tl.range(0, M // MT):
        rows = m * MT + row
        tl.store(tle.gpu.local_ptr(arena, (rows, col)), tl.load(a_ptr + rows * K + col))
    tl.debug_barrier()
    for m in tl.range(0, M // MT):
        a = tl.load(tle.gpu.local_ptr(arena, (m * MT + row, col)))
        b = tl.load(b_ptr + ki[:, None] * N + ni[None, :])
        acc = tl.dot(a, b)
        tl.store(c_ptr + (m * MT + row) * N + (ni[None, :] + mi[:, None] * 0), acc)


@triton.jit
def _local_ptr_shape_kw(src, dst, M: tl.constexpr, K: tl.constexpr, MT: tl.constexpr):
    arena = tle.gpu.alloc([M, K], dtype=tl.float32, layout=L2, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    mi = tl.arange(0, MT)
    ki = tl.arange(0, K)
    row = mi[:, None] + ki[None, :] * 0
    col = ki[None, :] + mi[:, None] * 0
    for m in tl.range(0, M // MT):
        rows = m * MT + row
        tl.store(tle.gpu.local_ptr(arena, (rows, col), shape=[MT, K]), tl.load(src + rows * K + col))
    tl.debug_barrier()
    for m in tl.range(0, M // MT):
        rows = m * MT + row
        tl.store(dst + rows * K + col, tl.load(tle.gpu.local_ptr(arena, (rows, col), shape=[MT, K])))


# ---------------------------------------------------------------------------
# Known-gap kernels (strict xfail).
# ---------------------------------------------------------------------------

@triton.jit
def _logical_alloc_kernel(src, dst, M: tl.constexpr, K: tl.constexpr, MT: tl.constexpr):
    # layout=None + non-power-of-two rank-2 payload: logical tiled-smem path.
    arena = tle.gpu.alloc([M, K], dtype=tl.float16, scope=tle.gpu.smem)
    mi = tl.arange(0, MT)
    ki = tl.arange(0, K)
    row = mi[:, None] + ki[None, :] * 0
    col = ki[None, :] + mi[:, None] * 0
    for m in tl.range(0, M // MT):
        rows = m * MT + row
        tl.store(tle.gpu.local_ptr(arena, (rows, col)), tl.load(src + rows * K + col))
    tl.debug_barrier()
    for m in tl.range(0, M // MT):
        rows = m * MT + row
        tl.store(dst + rows * K + col, tl.load(tle.gpu.local_ptr(arena, (rows, col))))


@triton.jit
def _slot_nonpow2_kernel(dst, STAGES: tl.constexpr, M: tl.constexpr, K: tl.constexpr, MT: tl.constexpr):
    # Rank-3 logical allocation with a non-power-of-two leading payload axis.
    arena = tle.gpu.alloc([STAGES, M, K], dtype=tl.float16, scope=tle.gpu.smem)
    slot = arena.slot(0)
    mi = tl.arange(0, MT)
    ki = tl.arange(0, K)
    row = mi[:, None] + ki[None, :] * 0
    col = ki[None, :] + mi[:, None] * 0
    ones = tl.full((MT, K), 1.0, tl.float16)
    for m in tl.range(0, M // MT):
        rows = m * MT + row
        tl.store(tle.gpu.local_ptr(slot, (rows, col)), ones)
    tl.debug_barrier()
    for m in tl.range(0, M // MT):
        rows = m * MT + row
        tl.store(dst + rows * K + col, tl.load(tle.gpu.local_ptr(slot, (rows, col))))


@triton.jit
def _whole_load_kernel(dst, M: tl.constexpr, K: tl.constexpr):
    arena = tle.gpu.alloc([M, K], dtype=tl.float32, layout=L2, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    value = arena.load()
    tl.store(dst, tl.sum(value))


def _root_exception(exc):
    cur = exc
    seen = set()
    while id(cur) not in seen:
        seen.add(id(cur))
        nxt = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
        if nxt is None:
            return cur
        cur = nxt
    return cur


# ---------------------------------------------------------------------------
# Tests.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "n, tl_dtype, torch_dtype, mlir_elem",
    [
        (40960, tl.float32, torch.float32, "f32"),
        (135168, tl.uint8, torch.uint8, "i8"),
    ],
    ids=["N40960-f32", "N135168-u8"],
)
def test_baseline_arena_rank1(n, tl_dtype, torch_dtype, mlir_elem):
    if torch_dtype == torch.uint8:
        src = (torch.arange(n, device="cuda", dtype=torch.int32) % 251).to(torch.uint8)
    else:
        src = torch.arange(n, device="cuda", dtype=torch_dtype)
    dst = torch.empty_like(src)
    compiled = _arena_rank1_kernel[(1,)](
        src, dst, N=n, CT=2048, DTYPE=tl_dtype, num_warps=1
    )
    _assert_exact(dst, src)
    assert _count_local_allocs(compiled) == 1
    assert f"memdesc<{n}x{mlir_elem}" in _stage_ir(compiled, "ttgir")
    assert _shared_dsm_bytes(compiled) == n * ELEMENT_BYTES[mlir_elem]


def test_baseline_rank2_explicit_swizzled():
    m, k, mt = 160, 64, 32
    src = torch.arange(m * k, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    compiled = _rank2_explicit_swizzled[(1,)](src, dst, M=m, K=k, MT=mt, num_warps=1)
    _assert_exact(dst, src)
    ttgir = _stage_ir(compiled, "ttgir")
    assert "memdesc<160x64xf32" in ttgir
    assert "swizzled_shared" in ttgir
    assert _count_local_allocs(compiled) == 1
    assert _shared_dsm_bytes(compiled) == m * k * 4


@pytest.mark.parametrize(
    "m, k, n, mt",
    [
        (160, 64, 64, 32),
        (48, 32, 32, 16),
        (96, 64, 64, 32),
    ],
    ids=["M160-K64-N64", "M48-K32-N32", "M96-K64-N64"],
)
def test_baseline_dot_nonpow2_m(m, k, n, mt):
    torch.manual_seed(0)
    a = torch.randn(m, k, device="cuda", dtype=torch.float32)
    b = torch.randn(k, n, device="cuda", dtype=torch.float32)
    c = torch.empty(m, n, device="cuda", dtype=torch.float32)
    compiled = _dot_nonpow2_m[(1,)](a, b, c, M=m, K=k, N=n, MT=mt, num_warps=4)
    max_err = (c - a @ b).abs().max().item()
    assert max_err == 0.0, f"max_err={max_err}"
    assert f"memdesc<{m}x{k}xf32" in _stage_ir(compiled, "ttgir")


def test_baseline_local_ptr_shape_kw():
    m, k, mt = 160, 64, 32
    src = torch.arange(m * k, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    _local_ptr_shape_kw[(1,)](src, dst, M=m, K=k, MT=mt, num_warps=1)
    _assert_exact(dst, src)


@pytest.mark.xfail(
    strict=True,
    reason="current frontend error: logical non-power-of-two alloc requires the NVIDIA backend, but got 'enflame'",
)
def test_baseline_logical_alloc_rejected():
    m, k, mt = 160, 64, 32
    src = torch.arange(m * k, device="cuda", dtype=torch.float32).to(torch.float16)
    dst = torch.empty_like(src)
    _logical_alloc_kernel[(1,)](src, dst, M=m, K=k, MT=mt, num_warps=1)
    _assert_exact(dst, src)


@pytest.mark.xfail(
    strict=True,
    reason="current frontend error: logical non-power-of-two alloc requires the NVIDIA backend, but got 'enflame'",
)
def test_baseline_slot_nonpow2_rejected():
    stages, m, k, mt = 2, 160, 64, 32
    dst = torch.empty(m * k, device="cuda", dtype=torch.float16)
    _slot_nonpow2_kernel[(1,)](dst, STAGES=stages, M=m, K=k, MT=mt, num_warps=1)
    _assert_exact(dst, torch.ones_like(dst))


@pytest.mark.xfail(
    strict=True,
    reason="current error is the raw Triton block_type 'Shape element 0 must be a power of 2'; "
    "clear TLE-level diagnostic pending",
)
def test_baseline_whole_load_rejected():
    out = torch.empty(1, device="cuda", dtype=torch.float32)
    with pytest.raises(Exception) as excinfo:
        _whole_load_kernel[(1,)](out, M=160, K=64, num_warps=1)
    message = str(_root_exception(excinfo.value))
    assert "power of 2" in message or "power-of-two" in message, message
    # The raw Triton block_type error says nothing about TLE or supported
    # operations; a clear TLE diagnostic must name the rejection itself.
    assert any(word in message.lower() for word in ("tle", "buffered_tensor", "not supported", "unsupported")), message


def _format_process_failure(result):
    stderr = (result.stderr or "").strip().splitlines()
    stdout = (result.stdout or "").strip().splitlines()
    tail = "\n".join((stdout + stderr)[-20:])
    return f"returncode={result.returncode}\n{tail}"


_RESHAPE_SCRIPT = """
import importlib.util

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from torch_gcu import transfer_to_gcu  # noqa: F401

if importlib.util.find_spec("triton.backends.enflame") is None:
    import triton_gcu.triton  # noqa: F401

L2 = tl.constexpr(tle.gpu.swizzled_shared_layout.make_default(rank=2))


@triton.jit
def k_reshape(dst):
    arena = tle.gpu.alloc([160, 64], dtype=tl.float32, layout=L2, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    flat = arena.reshape([10240])
    tl.store(dst + tl.arange(0, 256), tl.zeros((256,), tl.float32))


out = torch.zeros(256, dtype=torch.float32, device="cuda")
k_reshape[(1,)](out, num_warps=1)
print("RESHAPE_OK")
"""


_SUBSLICE_SCRIPT = """
import importlib.util

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from torch_gcu import transfer_to_gcu  # noqa: F401

if importlib.util.find_spec("triton.backends.enflame") is None:
    import triton_gcu.triton  # noqa: F401

L2 = tl.constexpr(tle.gpu.swizzled_shared_layout.make_default(rank=2))


@triton.jit
def k_subslice_load(dst):
    arena = tle.gpu.alloc([160, 64], dtype=tl.float32, layout=L2, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    tile = arena.subslice((0, 0), (32, 64))
    value = tile.load()
    rows = tl.arange(0, 32)[:, None]
    cols = tl.arange(0, 64)[None, :]
    tl.store(dst + rows * 64 + cols, value)


out = torch.zeros(32 * 64, dtype=torch.float32, device="cuda")
k_subslice_load[(1,)](out, num_warps=1)
print("SUBSLICE_OK")
"""


@pytest.mark.xfail(
    strict=True,
    reason="current non-power-of-two memdesc reshape aborts: CommonIR casts a non-MemDescType "
    "(legacy aborts in toLinearLayout); subprocess isolates the abort",
)
def test_baseline_reshape_abort(tmp_path):
    result = _run_kernel_script(tmp_path, "non_pow2_reshape", _RESHAPE_SCRIPT)
    assert result.returncode == 0, _format_process_failure(result)
    assert "RESHAPE_OK" in result.stdout


@pytest.mark.xfail(
    strict=True,
    reason="current non-power-of-two subslice().load() fails during lowering "
    "(legacy aborts in toLinearLayout); subprocess isolates the failure",
)
def test_baseline_subslice_load_abort(tmp_path):
    result = _run_kernel_script(tmp_path, "non_pow2_subslice", _SUBSLICE_SCRIPT)
    assert result.returncode == 0, _format_process_failure(result)
    assert "SUBSLICE_OK" in result.stdout


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
