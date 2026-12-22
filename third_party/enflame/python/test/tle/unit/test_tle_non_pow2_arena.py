"""非 2 幂次 TLE 的物理 arena、alias 与对齐测试（GCU400）。

覆盖场景：
  * rank-1 物理 arena 接纳任意非 2 幂元素个数（u8/f32/i32/bf16 多 dtype）；
  * 共享 arena 上按显式字节偏移建立 alias 视图（含链式 alias）；
  * alias / alignment 的前端校验与 verifier 诊断；
  * alignment_bytes 在 legacy ttg.local_alloc 与 GCU memref.alloc 上保留。

已知限制：CommonIR 下对齐属性会被上游丢弃（FlagTree PR #1973），
因此对齐用例在 CommonIR 模式为 strict xfail。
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
    COMMON_IR_ENABLED,
    ELEMENT_BYTES,
    _device_guard,
    assert_exact as _assert_exact,
    count_local_allocs as _count_local_allocs,
    exception_text as _exception_text,
    run_kernel_script as _run_kernel_script,
    shared_alloc_count as _shared_alloc_count,
    shared_dsm_bytes as _shared_dsm_bytes,
    stage_ir as _stage_ir,
)


# ---------------------------------------------------------------------------
# Kernels.
# ---------------------------------------------------------------------------

@triton.jit
def _arena_rank1_kernel(inp, out, N: tl.constexpr, BLOCK: tl.constexpr, DTYPE: tl.constexpr):
    arena = tle.gpu.alloc([N], dtype=DTYPE, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    offs = tl.arange(0, BLOCK)
    for chunk in tl.range(0, (N + BLOCK - 1) // BLOCK):
        idx = chunk * BLOCK + offs
        mask = idx < N
        ptr = tle.gpu.local_ptr(arena, (idx,), (BLOCK,))
        tl.store(ptr, tl.load(inp + idx, mask=mask, other=0), mask=mask)
    tl.debug_barrier()
    for chunk in tl.range(0, (N + BLOCK - 1) // BLOCK):
        idx = chunk * BLOCK + offs
        mask = idx < N
        ptr = tle.gpu.local_ptr(arena, (idx,), (BLOCK,))
        tl.store(out + idx, tl.load(ptr, mask=mask, other=0), mask=mask)


@triton.jit
def _alias_views_kernel(inp_a, inp_b, out_a, out_b,
                        ARENA_BYTES: tl.constexpr,
                        OFF_A: tl.constexpr, OFF_B: tl.constexpr,
                        N: tl.constexpr, BLOCK: tl.constexpr):
    arena = tle.gpu.alloc([ARENA_BYTES], dtype=tl.uint8, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    view_a = tle.gpu.alloc([N], dtype=tl.int32, scope=tle.gpu.smem,
                           alias=arena, alias_offset_bytes=OFF_A,
                           nv_mma_shared_layout=False)
    view_b = tle.gpu.alloc([N], dtype=tl.int32, scope=tle.gpu.smem,
                           alias=arena, alias_offset_bytes=OFF_B,
                           nv_mma_shared_layout=False)
    offs = tl.arange(0, BLOCK)
    for chunk in tl.range(0, N // BLOCK):
        idx = chunk * BLOCK + offs
        pa = tle.gpu.local_ptr(view_a, (idx,), (BLOCK,))
        pb = tle.gpu.local_ptr(view_b, (idx,), (BLOCK,))
        tl.store(pa, tl.load(inp_a + idx))
        tl.store(pb, tl.load(inp_b + idx))
    tl.debug_barrier()
    for chunk in tl.range(0, N // BLOCK):
        idx = chunk * BLOCK + offs
        pa = tle.gpu.local_ptr(view_a, (idx,), (BLOCK,))
        pb = tle.gpu.local_ptr(view_b, (idx,), (BLOCK,))
        tl.store(out_a + idx, tl.load(pa))
        tl.store(out_b + idx, tl.load(pb))


@triton.jit
def _alias_chain_kernel(inp, out):
    arena = tle.gpu.alloc([4096], dtype=tl.uint8, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    mid = tle.gpu.alloc([256], dtype=tl.int32, scope=tle.gpu.smem,
                        alias=arena, alias_offset_bytes=512,
                        nv_mma_shared_layout=False)
    tail = tle.gpu.alloc([128], dtype=tl.int32, scope=tle.gpu.smem,
                         alias=mid, alias_offset_bytes=512,
                         nv_mma_shared_layout=False)
    direct = tle.gpu.alloc([128], dtype=tl.int32, scope=tle.gpu.smem,
                           alias=arena, alias_offset_bytes=1024,
                           nv_mma_shared_layout=False)
    i = tl.arange(0, 128)
    p_tail = tle.gpu.local_ptr(tail, (i,), (128,))
    p_direct = tle.gpu.local_ptr(direct, (i,), (128,))
    # mid(512..) + tail(512..) == arena byte 1024 == direct base.
    tl.store(p_tail, tl.load(inp + i))
    tl.debug_barrier()
    tl.store(out + i, tl.load(p_direct))
    tl.store(p_direct, tl.load(inp + i) + 7)
    tl.debug_barrier()
    tl.store(out + 128 + i, tl.load(p_tail))


@triton.jit
def _alignment_kernel(inp, out, ALIGN: tl.constexpr):
    arena = tle.gpu.alloc([4096], dtype=tl.uint8, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False, alignment_bytes=ALIGN)
    view = tle.gpu.alloc([128], dtype=tl.int32, scope=tle.gpu.smem,
                         alias=arena, alias_offset_bytes=1024,
                         nv_mma_shared_layout=False)
    i = tl.arange(0, 128)
    p = tle.gpu.local_ptr(view, (i,), (128,))
    tl.store(p, tl.load(inp + i))
    tl.debug_barrier()
    tl.store(out + i, tl.load(p))


@triton.jit
def _invalid_alloc_kernel(out, MODE: tl.constexpr, OFF: tl.constexpr, ALIGN: tl.constexpr):
    arena = tle.gpu.alloc([1024], dtype=tl.uint8, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    if MODE == 0:
        tle.gpu.alloc([64], dtype=tl.int32, scope=tle.gpu.smem,
                      alias=arena, alias_offset_bytes=0,
                      init_value=1.0, nv_mma_shared_layout=False)
    elif MODE == 1:
        tle.gpu.alloc([64], dtype=tl.int32, scope=tle.gpu.smem,
                      alias=arena, alias_offset_bytes=OFF,
                      nv_mma_shared_layout=False)
    elif MODE == 2:
        tle.gpu.alloc([64], dtype=tl.int32, scope=tle.gpu.smem,
                      nv_mma_shared_layout=False, alignment_bytes=ALIGN)
    elif MODE == 3:
        tle.gpu.alloc([64], dtype=tl.int32, scope=tle.gpu.smem,
                      alias=arena, alignment_bytes=ALIGN,
                      nv_mma_shared_layout=False)
    else:
        tl.static_assert(False, "unknown alloc error mode")
    tl.store(out, tl.full((), 0, tl.int32))


# ---------------------------------------------------------------------------
# Arena tests.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [17, 1000, 40960, 135168], ids=lambda n: f"N{n}")
@pytest.mark.parametrize(
    "tl_dtype, torch_dtype, mlir_elem",
    [
        (tl.uint8, torch.uint8, "i8"),
        (tl.float32, torch.float32, "f32"),
        (tl.int32, torch.int32, "i32"),
        (tl.bfloat16, torch.bfloat16, "bf16"),
    ],
    ids=["u8", "f32", "i32", "bf16"],
)
def test_arena_rank1_non_pow2_matrix(n, tl_dtype, torch_dtype, mlir_elem):
    block = 256
    src = (torch.arange(n, device="cuda", dtype=torch.int32) % 100).to(torch_dtype)
    dst = torch.full_like(src, 3)
    compiled = _arena_rank1_kernel[(1,)](
        src, dst, N=n, BLOCK=block, DTYPE=tl_dtype, num_warps=1
    )
    _assert_exact(dst, src)
    ttgir = _stage_ir(compiled, "ttgir")
    assert f"memdesc<{n}x{mlir_elem}" in ttgir
    assert _count_local_allocs(compiled) == 1
    assert _shared_alloc_count(compiled) == 1
    assert _shared_dsm_bytes(compiled) == n * ELEMENT_BYTES[mlir_elem]


def test_alias_views_share_one_arena():
    arena_bytes = 135168
    n = 128
    block = 32
    off_a = 1024
    off_b = 134656
    src_a = torch.arange(n, device="cuda", dtype=torch.int32) + 11
    src_b = torch.arange(n, device="cuda", dtype=torch.int32) + 777
    out_a = torch.zeros_like(src_a)
    out_b = torch.zeros_like(src_b)
    compiled = _alias_views_kernel[(1,)](
        src_a, src_b, out_a, out_b,
        ARENA_BYTES=arena_bytes, OFF_A=off_a, OFF_B=off_b,
        N=n, BLOCK=block, num_warps=1,
    )
    _assert_exact(out_a, src_a)
    _assert_exact(out_b, src_b)
    assert _count_local_allocs(compiled) == 1
    assert _shared_alloc_count(compiled) == 1
    assert _shared_dsm_bytes(compiled) == arena_bytes


def test_alias_chain_absolute_offset():
    x = torch.arange(128, device="cuda", dtype=torch.int32)
    y = torch.zeros(256, device="cuda", dtype=torch.int32)
    compiled = _alias_chain_kernel[(1,)](x, y, num_warps=1)
    _assert_exact(y[:128], x)
    _assert_exact(y[128:], x + 7)
    assert _shared_alloc_count(compiled) == 1
    assert _shared_dsm_bytes(compiled) == 4096


@pytest.mark.parametrize(
    "mode, off, align, expected",
    [
        (0, 0, 0, "alloc alias mode cannot be combined with init_value"),
        (1, -1, 0, "alias_offset_bytes must be non-negative"),
        (1, 1.5, 0, "alias_offset_bytes must be a compile-time integer"),
        (2, 0, 1000, "alignment_bytes must be a positive power of two fitting signed i32"),
        (2, 0, 0, "alignment_bytes must be a positive power of two fitting signed i32"),
        (2, 0, 1 << 31, "alignment_bytes must be a positive power of two fitting signed i32"),
        (3, 0, 1024, "alignment_bytes is valid only for a new Shared allocation, not an alias"),
    ],
    ids=["alias+init", "neg-offset", "float-offset", "align-nonpow2",
         "align-zero", "align-too-big", "align-alias"],
)
def test_alloc_frontend_errors(mode, off, align, expected):
    out = torch.zeros(1, device="cuda", dtype=torch.int32)
    with pytest.raises(Exception) as excinfo:
        _invalid_alloc_kernel[(1,)](
            out, MODE=mode, OFF=off, ALIGN=align, num_warps=1
        )
    assert expected in _exception_text(excinfo.value)


_ALIAS_VERIFIER_SCRIPT = """
import importlib.util

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from torch_gcu import transfer_to_gcu  # noqa: F401

if importlib.util.find_spec("triton.backends.enflame") is None:
    import triton_gcu.triton  # noqa: F401


@triton.jit
def k_misaligned(out):
    arena = tle.gpu.alloc([1024], dtype=tl.uint8, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    view = tle.gpu.alloc([64], dtype=tl.int32, scope=tle.gpu.smem,
                         alias=arena, alias_offset_bytes=3,
                         nv_mma_shared_layout=False)
    tl.store(out, tl.full((), 0, tl.int32))


@triton.jit
def k_oob(out):
    arena = tle.gpu.alloc([1024], dtype=tl.uint8, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    view = tle.gpu.alloc([64], dtype=tl.int32, scope=tle.gpu.smem,
                         alias=arena, alias_offset_bytes=800,
                         nv_mma_shared_layout=False)
    tl.store(out, tl.full((), 0, tl.int32))


out = torch.zeros(1, device="cuda", dtype=torch.int32)
for name, kernel in (("MISALIGNED", k_misaligned), ("OOB", k_oob)):
    try:
        kernel[(1,)](out, num_warps=1)
        print(f"{name}_OK")
    except Exception as exc:
        print(f"{name}_ERR {type(exc).__name__}")
print("BOTH_REACHED")
"""


def test_alias_offset_verifier_diagnostics(tmp_path):
    result = _run_kernel_script(tmp_path, "alias_verifier", _ALIAS_VERIFIER_SCRIPT)
    assert result.returncode == 0, (result.stdout + result.stderr)[-2000:]
    assert "MISALIGNED_ERR" in result.stdout
    assert "OOB_ERR" in result.stdout
    assert "BOTH_REACHED" in result.stdout
    assert "offset_bytes to be aligned to the result element byte width" in result.stderr
    assert "result byte range must fit within the source view" in result.stderr


@pytest.mark.xfail(
    COMMON_IR_ENABLED,
    strict=True,
    reason="FlagTree PR #1973: CommonIR drops the alloc alignment attribute",
)
@pytest.mark.parametrize("align", [1024, 4096], ids=["1024", "4096"])
def test_alignment_bytes_valid(align):
    n = 128
    src = torch.arange(n, device="cuda", dtype=torch.int32)
    dst = torch.zeros_like(src)
    compiled = _alignment_kernel[(1,)](src, dst, ALIGN=align, num_warps=1)
    _assert_exact(dst, src)
    ttir = _stage_ir(compiled, "ttir")
    assert f"alignment = {align} : i32" in ttir, ttir
    gcuir = _stage_ir(compiled, "gcuir")
    assert f"alignment = {align} : i64" in gcuir, gcuir


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
