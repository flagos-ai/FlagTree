"""Compile and runtime coverage for the mthreads TLE SQMMA contract."""

import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton._C import libtriton
from triton._C.libtriton import ir
from triton.compiler import ASTSource
from triton.compiler.errors import CompilationError

from test_tle_utils import compile_musa, compile_to_ttir, mthreads_backend, musa_target, require_mthreads_libtriton

require_mthreads_libtriton()

_SQMMA_MN_SHAPES = (
    (16, 64),
    (32, 32),
    (32, 64),
    (32, 128),
    (64, 16),
    (64, 32),
    (64, 64),
    (64, 128),
    (128, 32),
    (128, 64),
    (128, 128),
)
_SQMMA_DTYPE_CASES = (
    ("float16", 0, 2, "fmma", (16, 32, 64), 1.0, 1.0e-1, 5.0e-2),
    ("bfloat16", 1, 2, "bfmma", (16, 32, 64), 1.0, 3.0e-1, 1.0e-1),
    ("float8_e4m3fn", 2, 1, "e4m3", (32, 64, 128), 0.5, 5.0e-1, 1.5e-1),
)
_SQMMA_SHAPE_CASES = tuple(
    pytest.param(
        torch_dtype_name,
        dtype_kind,
        input_bytes,
        intrinsic_tag,
        m,
        n,
        k,
        scale,
        atol,
        rtol,
        id=f"{intrinsic_tag}-m{m}-n{n}-k{k}",
    )
    for torch_dtype_name, dtype_kind, input_bytes, intrinsic_tag, k_shapes, scale, atol, rtol in _SQMMA_DTYPE_CASES
    for m, n in _SQMMA_MN_SHAPES
    for k in k_shapes)

_SQMMA_TRANSPOSE_CASES = (
    pytest.param(False, False, 0, 0, id="nn"),
    pytest.param(True, False, 1, 0, id="tn"),
    pytest.param(False, True, 0, 1, id="nt"),
    pytest.param(True, True, 1, 1, id="tt"),
)


def _tce_calls(llir):
    return re.findall(r"call void @llvm\.musa\.tce\.(commit\.group\(\)|wait\.group\(i32 \d+\))", llir)


def _sqmma_encoding_fixture(warps_per_cta, shape=(64, 64)):
    warps = ", ".join(str(value) for value in warps_per_cta)
    m, n = shape
    mma = ("#mma = #ttg.musa_sqmma<{versionMajor = 3, versionMinor = 1, "
           f"warpsPerCTA = [{warps}], instrShape = [64, 64, 64]}}>")
    module_attrs = ('module attributes {"ttg.num-ctas" = 1 : i32, '
                    '"ttg.num-warps" = 8 : i32, ttg.target = "musa:31", '
                    '"ttg.threads-per-warp" = 32 : i32}')
    return f"""{mma}
{module_attrs} {{
  tt.func public @carrier_probe(%arg0: !mtgpu.sqmma_accumulator<tensor<{m}x{n}xf32, #mma>>) {{
    tt.return
  }}
}}
"""


@pytest.mark.parametrize("warps_per_cta", [(4, 1), (4, 2), (8, 2, 1)])
def test_musa_sqmma_encoding_accepts_power_of_two_warp_domains(tmp_path, warps_per_cta):
    _, backend = mthreads_backend()
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    fixture_path = tmp_path / "valid_sqmma_encoding.ttgir"
    fixture_path.write_text(_sqmma_encoding_fixture(warps_per_cta))

    module = ir.parse_mlir_module(str(fixture_path), context)
    assert "#ttg.musa_sqmma" in module.str_nodebug()


@pytest.mark.parametrize("warps_per_cta", [(4, 3), (12, 1), (4, 2, 3)])
def test_musa_sqmma_encoding_rejects_non_power_of_two_warp_domains(tmp_path, capfd, warps_per_cta):
    _, backend = mthreads_backend()
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    fixture_path = tmp_path / "invalid_sqmma_encoding.ttgir"
    fixture_path.write_text(_sqmma_encoding_fixture(warps_per_cta))

    with pytest.raises(RuntimeError):
        ir.parse_mlir_module(str(fixture_path), context)
    assert ("SQMMA warpsPerCTA elements must be powers of two" in capfd.readouterr().err)


def _lower_sqmma_carrier_type(tmp_path, shape):
    _, backend = mthreads_backend()
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    fixture_path = tmp_path / f"sqmma_carrier_{shape[0]}x{shape[1]}.ttgir"
    fixture_path.write_text(_sqmma_encoding_fixture((4, 1), shape))
    module = ir.parse_mlir_module(str(fixture_path), context)

    pm = ir.pass_manager(context)
    libtriton.passes.convert.add_scf_to_cf(pm)
    libtriton.passes.convert.add_index_to_llvmir(pm)
    libtriton.mthreads.passes.ttgpuir.add_allocate_shared_memory(pm, 31)
    libtriton.mthreads.passes.ttgpuir.add_mtgpu_to_llvm(pm, 31)
    libtriton.mthreads.passes.ttgpuir.add_to_llvmir(pm, 31)
    pm.run(module, "lower_sqmma_carrier_type")
    return module.str_nodebug()


def _sqmma_carrier_roundtrip_fixture():
    tensor = "tensor<128x128xf32, #mma>"
    carrier = f"!mtgpu.sqmma_accumulator<{tensor}>"
    return f"""#mma = #ttg.musa_sqmma<{{versionMajor = 3, versionMinor = 1,
    warpsPerCTA = [4, 1], instrShape = [64, 64, 64]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32,
    ttg.target = "musa:31", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func public @carrier_roundtrip(%arg0: {carrier}) {{
    %unpacked = mtgpu.unpack_sqmma_accumulator %arg0 : {carrier} -> {tensor}
    %packed = mtgpu.pack_sqmma_accumulator %unpacked : {tensor} -> {carrier}
    %ready = mtgpu.sqmma_wait %packed : {carrier}
    tt.return
  }}
}}
"""


def _lower_sqmma_carrier_roundtrip(tmp_path):
    _, backend = mthreads_backend()
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    fixture_path = tmp_path / "sqmma_carrier_roundtrip.ttgir"
    fixture_path.write_text(_sqmma_carrier_roundtrip_fixture())
    module = ir.parse_mlir_module(str(fixture_path), context)

    pm = ir.pass_manager(context)
    libtriton.passes.convert.add_scf_to_cf(pm)
    libtriton.passes.convert.add_index_to_llvmir(pm)
    libtriton.mthreads.passes.ttgpuir.add_allocate_shared_memory(pm, 31)
    libtriton.mthreads.passes.ttgpuir.add_mtgpu_to_llvm(pm, 31)
    libtriton.mthreads.passes.ttgpuir.add_to_llvmir(pm, 31)
    pm.run(module, "lower_sqmma_carrier_roundtrip")
    return module.str_nodebug()


def test_multi_fragment_sqmma_carrier_lowers_to_literal_struct(tmp_path):
    lowered = _lower_sqmma_carrier_type(tmp_path, (128, 128))
    assert "!llvm.struct<(" in lowered
    assert lowered.count("vector<32xf32>") >= 4


def test_multi_fragment_sqmma_carrier_roundtrip_uses_struct_fields(tmp_path):
    lowered = _lower_sqmma_carrier_roundtrip(tmp_path)
    carrier = ("!llvm.struct<(vector<32xf32>, vector<32xf32>, "
               "vector<32xf32>, vector<32xf32>)>")
    assert carrier in lowered, lowered
    for index in range(4):
        assert re.search(rf"llvm\.extractvalue .*\[{index}\]", lowered), lowered
        assert re.search(rf"llvm\.insertvalue .*\[{index}\]", lowered), lowered
    assert 'llvm.call_intrinsic "llvm.musa.sqmma.wait"' in lowered, lowered


def test_single_fragment_sqmma_carrier_remains_vector(tmp_path):
    lowered = _lower_sqmma_carrier_type(tmp_path, (64, 64))
    assert "!llvm.struct<(" not in lowered
    assert "vector<32xf32>" in lowered


@triton.jit
def _tle_sqmma_kernel(out):
    a = tle.gpu.alloc((128, 64), dtype=tl.float16, layout=None)
    b = tle.gpu.alloc((64, 128), dtype=tl.float16, layout=None)
    acc = tl.zeros((128, 128), dtype=tl.float32)
    acc = tle.gpu.wgmma(a, b, acc)
    acc = tle.gpu.wgmma_wait(0, acc)
    offsets = tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_dead_result_wait_kernel(out, block_k: tl.constexpr):
    a = tle.gpu.alloc((128, block_k), dtype=tl.float16, layout=None)
    b = tle.gpu.alloc((block_k, 128), dtype=tl.float16, layout=None)
    acc = tl.zeros((128, 128), dtype=tl.float32)
    acc = tle.gpu.wgmma(a, b, acc)
    completed = tle.gpu.wgmma_wait(0, acc)
    # Keep the source completion boundary while deliberately leaving its SSA
    # result dead.  The native wait is global and may also drain unrelated
    # outstanding SQMMA operations.
    _ = completed
    tl.store(out, 1.0)


@triton.jit
def _tle_sqmma_loop_direct_yield_kernel(out, k_tiles: tl.constexpr):
    a = tle.gpu.alloc(
        (128, 64),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    b = tle.gpu.alloc(
        (64, 128),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    acc = tl.zeros((128, 128), dtype=tl.float32)
    for _ in range(0, k_tiles):
        acc = tle.gpu.wgmma(a, b, acc)
    offsets = tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_loop_if_yield_kernel(out, k_tiles: tl.constexpr):
    a = tle.gpu.alloc(
        (128, 64),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    b = tle.gpu.alloc(
        (64, 128),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    acc = tl.zeros((128, 128), dtype=tl.float32)
    for k_iter in tl.range(0, k_tiles, num_stages=1):
        if k_iter < k_tiles:
            acc = tle.gpu.wgmma(a, b, acc)
    offsets = tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_loop_nested_if_yield_kernel(
    out,
    outer_gate,
    inner_gate,
    k_tiles: tl.constexpr,
):
    a = tle.gpu.alloc(
        (128, 64),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    b = tle.gpu.alloc(
        (64, 128),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    acc = tl.zeros((128, 128), dtype=tl.float32)
    for _ in tl.range(0, k_tiles, num_stages=1):
        if outer_gate != 0:
            if inner_gate != 0:
                acc = tle.gpu.wgmma(a, b, acc)
    acc = tle.gpu.wgmma_wait(0, acc)
    offsets = tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_loop_wait_chain_kernel(out, k_tiles: tl.constexpr):
    a = tle.gpu.alloc(
        (128, 64),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    b = tle.gpu.alloc(
        (64, 128),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    acc = tl.zeros((128, 128), dtype=tl.float32)
    for _ in range(0, k_tiles):
        acc = tle.gpu.wgmma(a, b, acc)
        acc = tle.gpu.wgmma_wait(0, acc)
        acc = tle.gpu.wgmma(a, b, acc)
        acc = tle.gpu.wgmma_wait(0, acc)
    offsets = tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_loop_post_wait_kernel(out, k_tiles: tl.constexpr):
    """Keep the source result type when a completed loop is waited again."""
    a = tle.gpu.alloc(
        (128, 64),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    b = tle.gpu.alloc(
        (64, 128),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    acc = tl.zeros((128, 128), dtype=tl.float32)
    for _ in range(0, k_tiles):
        acc = tle.gpu.wgmma(a, b, acc)
        acc = tle.gpu.wgmma_wait(0, acc)
    acc = tle.gpu.wgmma_wait(0, acc)
    offsets = tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_loop_carrier_runtime_kernel(
    a_desc,
    b_desc,
    out,
    k_tiles: tl.constexpr,
    BRANCH: tl.constexpr,
):
    block_m: tl.constexpr = 128
    block_n: tl.constexpr = 128
    block_k: tl.constexpr = 64
    a = tle.gpu.alloc(
        (block_m, block_k),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    b = tle.gpu.alloc(
        (block_k, block_n),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    a_full = tle.gpu.alloc_barrier(expect_bytes=block_m * block_k * 2)
    b_full = tle.gpu.alloc_barrier(expect_bytes=block_k * block_n * 2)
    tle.gpu.copy(a_desc, a, (block_m, block_k), (0, 0), barrier=a_full)
    tle.gpu.copy(b_desc, b, (block_k, block_n), (0, 0), barrier=b_full)
    tle.gpu.barrier_wait(a_full, phaseIdx=0)
    tle.gpu.barrier_wait(b_full, phaseIdx=0)

    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    for k_iter in tl.range(0, k_tiles, num_stages=1):
        if BRANCH:
            if k_iter < k_tiles:
                acc = tle.gpu.wgmma(a, b, acc)
        else:
            acc = tle.gpu.wgmma(a, b, acc)

    offsets = tl.arange(0, block_m)[:, None] * block_n + tl.arange(0, block_n)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_ph1_bf16_k128_static_kernel(out):
    a = tle.gpu.alloc(
        (16, 128),
        dtype=tl.bfloat16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    b = tle.gpu.alloc(
        (128, 64),
        dtype=tl.bfloat16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    acc = tle.gpu.wgmma(a, b, tl.zeros((16, 64), dtype=tl.float32))
    acc = tle.gpu.wgmma_wait(0, acc)
    offsets = tl.arange(0, 16)[:, None] * 64 + tl.arange(0, 64)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_nonzero_wait_kernel(out):
    a = tle.gpu.alloc((128, 64), dtype=tl.float16, layout=None)
    b = tle.gpu.alloc((64, 128), dtype=tl.float16, layout=None)
    acc = tle.gpu.wgmma(a, b, tl.zeros((128, 128), dtype=tl.float32))
    acc = tle.gpu.wgmma_wait(1, acc)
    offsets = tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_non_auto_layout_kernel(out):
    a = tle.gpu.alloc((128, 64), dtype=tl.float16, layout=None, nv_mma_shared_layout=False)
    b = tle.gpu.alloc((64, 128), dtype=tl.float16, layout=None)
    acc = tle.gpu.wgmma(a, b, tl.zeros((128, 128), dtype=tl.float32))
    acc = tle.gpu.wgmma_wait(0, acc)
    offsets = tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_runtime_kernel(a_desc, b_desc, out):
    block_m: tl.constexpr = 128
    block_n: tl.constexpr = 128
    block_k: tl.constexpr = 64
    a = tle.gpu.alloc(
        (block_m, block_k),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    b = tle.gpu.alloc(
        (block_k, block_n),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    a_full = tle.gpu.alloc_barrier(expect_bytes=block_m * block_k * 2)
    b_full = tle.gpu.alloc_barrier(expect_bytes=block_k * block_n * 2)

    tle.gpu.copy(a_desc, a, (block_m, block_k), (0, 0), barrier=a_full)
    tle.gpu.copy(b_desc, b, (block_k, block_n), (0, 0), barrier=b_full)
    tle.gpu.barrier_wait(a_full, phaseIdx=0)
    tle.gpu.barrier_wait(b_full, phaseIdx=0)

    acc = tle.gpu.wgmma(a, b, tl.zeros((block_m, block_n), dtype=tl.float32))
    acc = tle.gpu.wgmma_wait(0, acc)
    offsets = tl.arange(0, block_m)[:, None] * block_n + tl.arange(0, block_n)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_sliced_bias_runtime_kernel(a_desc, b_desc, bias, out):
    """Exercise SliceEncoding views whose parent is an SQMMA accumulator."""
    block_m: tl.constexpr = 64
    block_n: tl.constexpr = 256
    block_k: tl.constexpr = 64
    a = tle.gpu.alloc(
        (block_m, block_k),
        dtype=tl.bfloat16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    b = tle.gpu.alloc(
        (block_k, block_n),
        dtype=tl.bfloat16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    a_full = tle.gpu.alloc_barrier(expect_bytes=block_m * block_k * 2)
    b_full = tle.gpu.alloc_barrier(expect_bytes=block_k * block_n * 2)
    tle.gpu.copy(a_desc, a, (block_m, block_k), (0, 0), barrier=a_full)
    tle.gpu.copy(b_desc, b, (block_k, block_n), (0, 0), barrier=b_full)
    tle.gpu.barrier_wait(a_full, phaseIdx=0)
    tle.gpu.barrier_wait(b_full, phaseIdx=0)

    acc = tle.gpu.wgmma(a, b, tl.zeros((block_m, block_n), dtype=tl.float32))
    acc = tle.gpu.wgmma_wait(0, acc)
    columns = tl.arange(0, block_n)
    bias_values = tl.load(bias + columns).to(tl.float32)
    acc += bias_values[None, :]
    rows = tl.arange(0, block_m)
    tl.store(out + rows[:, None] * block_n + columns[None, :], acc)


@triton.jit
def _tle_sqmma_dual_wait_kernel(out):
    """Keep two independent SQMMA accumulators live through adjacent waits."""
    block_m: tl.constexpr = 256
    block_n: tl.constexpr = 256
    half_n: tl.constexpr = 128
    block_k: tl.constexpr = 64
    a = tle.gpu.alloc(
        (block_m, block_k),
        dtype=tl.bfloat16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    b = tle.gpu.alloc(
        (block_k, block_n),
        dtype=tl.bfloat16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    b_lo = b.subslice(0, half_n, dim=1)
    b_hi = b.subslice(half_n, half_n, dim=1)
    acc_lo = tle.gpu.wgmma(a, b_lo, tl.zeros((block_m, half_n), tl.float32))
    acc_hi = tle.gpu.wgmma(a, b_hi, tl.zeros((block_m, half_n), tl.float32))
    acc_lo = tle.gpu.wgmma_wait(0, acc_lo)
    acc_hi = tle.gpu.wgmma_wait(0, acc_hi)
    rows = tl.arange(0, block_m)
    cols = tl.arange(0, half_n)
    tl.store(out + rows[:, None] * block_n + cols[None, :], acc_lo)
    tl.store(out + rows[:, None] * block_n + half_n + cols[None, :], acc_hi)


@triton.jit
def _tle_sqmma_trans_compile_kernel(
    out,
    TRANS_A: tl.constexpr,
    TRANS_B: tl.constexpr,
):
    block_m: tl.constexpr = 128
    block_n: tl.constexpr = 128
    block_k: tl.constexpr = 64
    a_rows: tl.constexpr = block_k if TRANS_A else block_m
    a_cols: tl.constexpr = block_m if TRANS_A else block_k
    b_rows: tl.constexpr = block_n if TRANS_B else block_k
    b_cols: tl.constexpr = block_k if TRANS_B else block_n
    a = tle.gpu.alloc(
        (a_rows, a_cols),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    b = tle.gpu.alloc(
        (b_rows, b_cols),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    acc = tle.gpu.wgmma(
        a,
        b,
        tl.zeros((block_m, block_n), dtype=tl.float32),
        trans_a=TRANS_A,
        trans_b=TRANS_B,
    )
    acc = tle.gpu.wgmma_wait(0, acc)
    offsets = tl.arange(0, block_m)[:, None] * block_n + tl.arange(0, block_n)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_staged_trans_compile_kernel(
    out,
    STAGES: tl.constexpr,
    TRANS_A: tl.constexpr,
    TRANS_B: tl.constexpr,
):
    block_m: tl.constexpr = 128
    block_n: tl.constexpr = 128
    block_k: tl.constexpr = 64
    a_rows: tl.constexpr = block_k if TRANS_A else block_m
    a_cols: tl.constexpr = block_m if TRANS_A else block_k
    b_rows: tl.constexpr = block_n if TRANS_B else block_k
    b_cols: tl.constexpr = block_k if TRANS_B else block_n
    a_staged = tle.gpu.alloc(
        (STAGES, a_rows, a_cols),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    b_staged = tle.gpu.alloc(
        (STAGES, b_rows, b_cols),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    a = a_staged.slot(0)
    b = b_staged.slot(0)
    acc = tle.gpu.wgmma(
        a,
        b,
        tl.zeros((block_m, block_n), dtype=tl.float32),
        trans_a=TRANS_A,
        trans_b=TRANS_B,
    )
    acc = tle.gpu.wgmma_wait(0, acc)
    offsets = tl.arange(0, block_m)[:, None] * block_n + tl.arange(0, block_n)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_trans_invalid_rank_kernel(out):
    a = tle.gpu.alloc(
        (2, 128, 64),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    b = tle.gpu.alloc(
        (64, 128),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    acc = tle.gpu.wgmma(
        a,
        b,
        tl.zeros((128, 128), dtype=tl.float32),
        trans_a=True,
    )
    acc = tle.gpu.wgmma_wait(0, acc)
    offsets = tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_trans_runtime_kernel(
    a_desc,
    b_desc,
    out,
    dtype_kind: tl.constexpr,
    input_bytes: tl.constexpr,
    TRANS_A: tl.constexpr,
    TRANS_B: tl.constexpr,
):
    block_m: tl.constexpr = 128
    block_n: tl.constexpr = 128
    block_k: tl.constexpr = 64
    a_rows: tl.constexpr = block_k if TRANS_A else block_m
    a_cols: tl.constexpr = block_m if TRANS_A else block_k
    b_rows: tl.constexpr = block_n if TRANS_B else block_k
    b_cols: tl.constexpr = block_k if TRANS_B else block_n
    if dtype_kind == 0:
        a = tle.gpu.alloc(
            (a_rows, a_cols),
            dtype=tl.float16,
            layout=None,
            nv_mma_shared_layout=True,
        )
        b = tle.gpu.alloc(
            (b_rows, b_cols),
            dtype=tl.float16,
            layout=None,
            nv_mma_shared_layout=True,
        )
    elif dtype_kind == 1:
        a = tle.gpu.alloc(
            (a_rows, a_cols),
            dtype=tl.bfloat16,
            layout=None,
            nv_mma_shared_layout=True,
        )
        b = tle.gpu.alloc(
            (b_rows, b_cols),
            dtype=tl.bfloat16,
            layout=None,
            nv_mma_shared_layout=True,
        )
    else:
        a = tle.gpu.alloc(
            (a_rows, a_cols),
            dtype=tl.float8e4nv,
            layout=None,
            nv_mma_shared_layout=True,
        )
        b = tle.gpu.alloc(
            (b_rows, b_cols),
            dtype=tl.float8e4nv,
            layout=None,
            nv_mma_shared_layout=True,
        )
    a_full = tle.gpu.alloc_barrier(expect_bytes=block_m * block_k * input_bytes)
    b_full = tle.gpu.alloc_barrier(expect_bytes=block_k * block_n * input_bytes)
    tle.gpu.copy(a_desc, a, (a_rows, a_cols), (0, 0), barrier=a_full)
    tle.gpu.copy(b_desc, b, (b_rows, b_cols), (0, 0), barrier=b_full)
    tle.gpu.barrier_wait(a_full, phaseIdx=0)
    tle.gpu.barrier_wait(b_full, phaseIdx=0)
    acc = tle.gpu.wgmma(
        a,
        b,
        tl.zeros((block_m, block_n), dtype=tl.float32),
        trans_a=TRANS_A,
        trans_b=TRANS_B,
    )
    acc = tle.gpu.wgmma_wait(0, acc)
    offsets = tl.arange(0, block_m)[:, None] * block_n + tl.arange(0, block_n)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_trans_for_loop_runtime_kernel(a_desc, b_desc, out, k_tiles: tl.constexpr):
    block_m: tl.constexpr = 128
    block_n: tl.constexpr = 128
    block_k: tl.constexpr = 64
    a = tle.gpu.alloc(
        (block_k, block_m),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    b = tle.gpu.alloc(
        (block_n, block_k),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    a_full = tle.gpu.alloc_barrier(expect_bytes=block_m * block_k * 2)
    b_full = tle.gpu.alloc_barrier(expect_bytes=block_k * block_n * 2)
    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    for k_iter in range(0, k_tiles):
        k_offset = k_iter * block_k
        tle.gpu.copy(a_desc, a, (block_k, block_m), (k_offset, 0), barrier=a_full)
        tle.gpu.copy(b_desc, b, (block_n, block_k), (0, k_offset), barrier=b_full)
        tle.gpu.barrier_wait(a_full, phaseIdx=k_iter)
        tle.gpu.barrier_wait(b_full, phaseIdx=k_iter)
        acc = tle.gpu.wgmma(a, b, acc, trans_a=True, trans_b=True)
        acc = tle.gpu.wgmma_wait(0, acc)
    offsets = tl.arange(0, block_m)[:, None] * block_n + tl.arange(0, block_n)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_staged_trans_runtime_kernel(
    a_desc,
    b_desc,
    out,
    STAGES: tl.constexpr,
):
    block_m: tl.constexpr = 128
    block_n: tl.constexpr = 128
    block_k: tl.constexpr = 64
    a_staged = tle.gpu.alloc(
        (STAGES, block_k, block_m),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    b_staged = tle.gpu.alloc(
        (STAGES, block_n, block_k),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    a = a_staged.slot(0)
    b = b_staged.slot(0)
    a_full = tle.gpu.alloc_barrier(expect_bytes=block_m * block_k * 2)
    b_full = tle.gpu.alloc_barrier(expect_bytes=block_k * block_n * 2)
    tle.gpu.copy(a_desc, a, (block_k, block_m), (0, 0), barrier=a_full)
    tle.gpu.copy(b_desc, b, (block_n, block_k), (0, 0), barrier=b_full)
    tle.gpu.barrier_wait(a_full, phaseIdx=0)
    tle.gpu.barrier_wait(b_full, phaseIdx=0)
    acc = tle.gpu.wgmma(
        a,
        b,
        tl.zeros((block_m, block_n), dtype=tl.float32),
        trans_a=True,
        trans_b=True,
    )
    acc = tle.gpu.wgmma_wait(0, acc)
    offsets = tl.arange(0, block_m)[:, None] * block_n + tl.arange(0, block_n)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_for_loop_runtime_kernel(a_desc, b_desc, out, k_tiles: tl.constexpr):
    block_m: tl.constexpr = 128
    block_n: tl.constexpr = 128
    block_k: tl.constexpr = 64
    a = tle.gpu.alloc(
        (block_m, block_k),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    b = tle.gpu.alloc(
        (block_k, block_n),
        dtype=tl.float16,
        layout=None,
        nv_mma_shared_layout=True,
    )
    a_full = tle.gpu.alloc_barrier(expect_bytes=block_m * block_k * 2)
    b_full = tle.gpu.alloc_barrier(expect_bytes=block_k * block_n * 2)

    acc = tl.zeros((block_m, block_n), dtype=tl.float32)
    for k_iter in range(0, k_tiles):
        k_offset = k_iter * block_k
        tle.gpu.copy(a_desc, a, (block_m, block_k), (0, k_offset), barrier=a_full)
        tle.gpu.copy(b_desc, b, (block_k, block_n), (k_offset, 0), barrier=b_full)
        tle.gpu.barrier_wait(a_full, phaseIdx=k_iter)
        tle.gpu.barrier_wait(b_full, phaseIdx=k_iter)
        acc = tle.gpu.wgmma(a, b, acc)
        acc = tle.gpu.wgmma_wait(0, acc)

    offsets = tl.arange(0, block_m)[:, None] * block_n + tl.arange(0, block_n)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_dtype_runtime_kernel(
    a_desc,
    b_desc,
    out,
    input_bytes: tl.constexpr,
):
    block_m: tl.constexpr = 128
    block_n: tl.constexpr = 128
    block_k: tl.constexpr = 64
    if input_bytes == 1:
        a = tle.gpu.alloc(
            (block_m, block_k),
            dtype=tl.float8e4nv,
            layout=None,
            nv_mma_shared_layout=True,
        )
        b = tle.gpu.alloc(
            (block_k, block_n),
            dtype=tl.float8e4nv,
            layout=None,
            nv_mma_shared_layout=True,
        )
    else:
        a = tle.gpu.alloc(
            (block_m, block_k),
            dtype=tl.bfloat16,
            layout=None,
            nv_mma_shared_layout=True,
        )
        b = tle.gpu.alloc(
            (block_k, block_n),
            dtype=tl.bfloat16,
            layout=None,
            nv_mma_shared_layout=True,
        )
    a_full = tle.gpu.alloc_barrier(expect_bytes=block_m * block_k * input_bytes, )
    b_full = tle.gpu.alloc_barrier(expect_bytes=block_k * block_n * input_bytes, )

    tle.gpu.copy(a_desc, a, (block_m, block_k), (0, 0), barrier=a_full)
    tle.gpu.copy(b_desc, b, (block_k, block_n), (0, 0), barrier=b_full)
    tle.gpu.barrier_wait(a_full, phaseIdx=0)
    tle.gpu.barrier_wait(b_full, phaseIdx=0)
    acc = tle.gpu.wgmma(a, b, tl.zeros((block_m, block_n), dtype=tl.float32))
    acc = tle.gpu.wgmma_wait(0, acc)
    offsets = tl.arange(0, block_m)[:, None] * block_n + tl.arange(0, block_n)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_all_shapes_runtime_kernel(
    a_desc,
    b_desc,
    out,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    dtype_kind: tl.constexpr,
    input_bytes: tl.constexpr,
):
    if dtype_kind == 0:
        a = tle.gpu.alloc(
            (block_m, block_k),
            dtype=tl.float16,
            layout=None,
            nv_mma_shared_layout=True,
        )
        b = tle.gpu.alloc(
            (block_k, block_n),
            dtype=tl.float16,
            layout=None,
            nv_mma_shared_layout=True,
        )
    elif dtype_kind == 1:
        a = tle.gpu.alloc(
            (block_m, block_k),
            dtype=tl.bfloat16,
            layout=None,
            nv_mma_shared_layout=True,
        )
        b = tle.gpu.alloc(
            (block_k, block_n),
            dtype=tl.bfloat16,
            layout=None,
            nv_mma_shared_layout=True,
        )
    else:
        a = tle.gpu.alloc(
            (block_m, block_k),
            dtype=tl.float8e4nv,
            layout=None,
            nv_mma_shared_layout=True,
        )
        b = tle.gpu.alloc(
            (block_k, block_n),
            dtype=tl.float8e4nv,
            layout=None,
            nv_mma_shared_layout=True,
        )

    a_full = tle.gpu.alloc_barrier(expect_bytes=block_m * block_k * input_bytes, )
    b_full = tle.gpu.alloc_barrier(expect_bytes=block_k * block_n * input_bytes, )
    tle.gpu.copy(a_desc, a, (block_m, block_k), (0, 0), barrier=a_full)
    tle.gpu.copy(b_desc, b, (block_k, block_n), (0, 0), barrier=b_full)
    tle.gpu.barrier_wait(a_full, phaseIdx=0)
    tle.gpu.barrier_wait(b_full, phaseIdx=0)
    acc = tle.gpu.wgmma(a, b, tl.zeros((block_m, block_n), dtype=tl.float32))
    acc = tle.gpu.wgmma_wait(0, acc)
    offsets = tl.arange(0, block_m)[:, None] * block_n + tl.arange(0, block_n)[None, :]
    tl.store(out + offsets, acc)


def test_mthreads_tle_sqmma_ttir_uses_backend_local_names():
    ttir = compile_to_ttir(_tle_sqmma_kernel, {"out": "*fp32"})
    assert "musa_tle.sqmma" in ttir, ttir
    assert "musa_tle.sqmma_wait" in ttir, ttir
    assert "musa_tle.wgmma" not in ttir, ttir
    assert "musa_tle.auto_shared_layout" in ttir


def test_mthreads_tle_sqmma_accepts_nonzero_pending_groups():
    ttir = compile_to_ttir(_tle_sqmma_nonzero_wait_kernel, {"out": "*fp32"})
    assert re.search(r"musa_tle\.sqmma_wait .*pendings = 1", ttir), ttir


def test_mthreads_tle_sqmma_rejects_non_byte_explicit_shared_layout(capfd):
    with pytest.raises(RuntimeError, match="PassManager::run failed"):
        compile_musa(_tle_sqmma_non_auto_layout_kernel, {"out": "*fp32"})
    captured = capfd.readouterr()
    assert "explicit SQMMA shared operands require a rank-2 byte allocation" in captured.err


def test_mthreads_tle_sqmma_lowers_to_tce_groups():
    llir = compile_musa(_tle_sqmma_kernel, {"out": "*fp32"}).asm["llir"]
    assert "@llvm.musa.sqmma.wait" not in llir
    assert _tce_calls(llir) == ["commit.group()", "wait.group(i32 0)"]


def test_mthreads_ph1_bf16_k128_opt_in_lowers_to_two_k64_intrinsics(monkeypatch, ):
    monkeypatch.delenv("TRITON_OVERRIDE_ARCH", raising=False)
    monkeypatch.setenv("TRITON_MUSA_ARCH", "ph1")
    monkeypatch.setenv("TRITON_MUSA_ENABLE_K128_SQMMA", "1")
    monkeypatch.setattr(triton.knobs.compilation, "always_compile", True)
    _tle_sqmma_ph1_bf16_k128_static_kernel.device_caches.clear()

    compiled = compile_musa(
        _tle_sqmma_ph1_bf16_k128_static_kernel,
        {"out": "*fp32"},
        options={"num_warps": 4, "num_stages": 1},
    )
    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "instrShape = [16, 64, 128]" in ttgir, ttgir
    assert "llvm.musa.sqmma.bfmma.m16n64k128.mma" not in llir, llir
    assert llir.count("@llvm.musa.sqmma.bfmma.m16n64k64.mma(") >= 3, llir
    # The k128 opt-in splits one issue, which still closes a single group.
    assert _tce_calls(llir) == ["commit.group()", "wait.group(i32 0)"], llir


@pytest.mark.parametrize("opt_in", ["", "10", "1debug"])
def test_mthreads_ph1_bf16_k128_requires_exact_opt_in(monkeypatch, opt_in):
    monkeypatch.delenv("TRITON_OVERRIDE_ARCH", raising=False)
    monkeypatch.setenv("TRITON_MUSA_ARCH", "ph1")
    monkeypatch.setenv("TRITON_MUSA_ENABLE_K128_SQMMA", opt_in)
    monkeypatch.setattr(triton.knobs.compilation, "always_compile", True)
    _tle_sqmma_ph1_bf16_k128_static_kernel.device_caches.clear()

    compiled = compile_musa(
        _tle_sqmma_ph1_bf16_k128_static_kernel,
        {"out": "*fp32"},
        options={"num_warps": 4, "num_stages": 1},
    )
    assert "instrShape = [16, 64, 128]" not in compiled.asm["ttgir"]


def test_mthreads_tle_sqmma_merges_adjacent_equal_pending_waits():
    llir = compile_musa(_tle_sqmma_dual_wait_kernel, {"out": "*fp32"}).asm["llir"]
    # Two issues, one wait: the adjacent equal-pending waits became one.
    assert _tce_calls(llir) == ["commit.group()", "commit.group()", "wait.group(i32 0)"], llir


@pytest.mark.parametrize("block_k", [64, 128])
def test_mthreads_tle_sqmma_keeps_dead_result_completion_wait(block_k):
    """A dead issue leaves no commit behind, whether it is one mma or a chain."""
    compiled = compile_musa(
        _tle_sqmma_dead_result_wait_kernel,
        {"out": "*fp32", "block_k": "constexpr"},
        {"block_k": block_k},
    )
    assert "ttmg.squad_dot_wait" in compiled.asm["ttgir"], compiled.asm["ttgir"]
    assert "call void @llvm.musa.sqmma.wait()" in compiled.asm["llir"], compiled.asm["llir"]
    assert _tce_calls(compiled.asm["llir"]) == [], compiled.asm["llir"]


def test_mthreads_tle_sqmma_lowers_direct_loop_yield():
    compiled = compile_musa(
        _tle_sqmma_loop_direct_yield_kernel,
        {"out": "*fp32", "k_tiles": "constexpr"},
        {"k_tiles": 2},
    )
    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "mtgpu.sqmma" in ttgir, ttgir
    assert "mtgpu.sqmma_wait" in ttgir, ttgir
    assert llir.count("call void @llvm.musa.sqmma.wait()") == 1, llir


def test_mthreads_tle_sqmma_lowers_if_carried_loop_yield():
    compiled = compile_musa(
        _tle_sqmma_loop_if_yield_kernel,
        {"out": "*fp32", "k_tiles": "constexpr"},
        {"k_tiles": 2},
    )
    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "mtgpu.sqmma_accumulator" in ttgir, ttgir
    assert "mtgpu.sqmma" in ttgir, ttgir
    assert "mtgpu.sqmma_wait" in ttgir, ttgir
    assert "ttg.convert_layout" not in ttgir, ttgir
    # Each branch-local async result must reach a completion boundary before
    # the carrier is merged.  Current loop canonicalization may keep one wait
    # per branch/iteration in addition to the final consumer wait; requiring a
    # single LLVM wait would incorrectly reward moving completion across the
    # conditional.
    # Keep both the branch-local completion and the source-level global
    # boundary.  The latter also drains unrelated outstanding SQMMA.
    assert llir.count("call void @llvm.musa.sqmma.wait()") >= 2, llir


def test_mthreads_tle_sqmma_lowers_nested_if_carried_loop_yield():
    compiled = compile_musa(
        _tle_sqmma_loop_nested_if_yield_kernel,
        {
            "out": "*fp32",
            "outer_gate": "i32",
            "inner_gate": "i32",
            "k_tiles": "constexpr",
        },
        {"k_tiles": 2},
    )
    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert ttgir.count("scf.if") >= 2, ttgir
    assert "mtgpu.sqmma_accumulator" in ttgir, ttgir
    assert "mtgpu.sqmma" in ttgir, ttgir
    assert "mtgpu.sqmma_wait" in ttgir, ttgir
    # Nested branch completion does not make the source global wait redundant.
    assert llir.count("call void @llvm.musa.sqmma.wait()") >= 2, llir


def test_mthreads_tle_sqmma_keeps_wait_inside_loop_chain():
    compiled = compile_musa(
        _tle_sqmma_loop_wait_chain_kernel,
        {"out": "*fp32", "k_tiles": "constexpr"},
        {"k_tiles": 2},
    )
    ttgir = compiled.asm["ttgir"]
    assert ttgir.count("sqmma_wait") >= 2, ttgir
    assert "mtgpu.sqmma_accumulator" in ttgir, ttgir
    assert ttgir.count("ttg.convert_layout") == 0, ttgir


def test_mthreads_tle_sqmma_lowers_wait_after_completed_loop():
    compiled = compile_musa(
        _tle_sqmma_loop_post_wait_kernel,
        {"out": "*fp32", "k_tiles": "constexpr"},
        {"k_tiles": 2},
    )
    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "tt.store" in ttgir, ttgir
    assert "mtgpu.sqmma_accumulator" in ttgir, ttgir
    assert llir.count("call void @llvm.musa.sqmma.wait()") >= 2, llir


def _convert_sqmma_carrier_fixture(path):
    _, backend = mthreads_backend()
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    module = ir.parse_mlir_module(str(path), context)
    pm = ir.pass_manager(context)
    libtriton.mthreads.passes.ttgpuir.add_convert_sqmma_to_mtgpu(pm)
    pm.run(module, "convert_sqmma_carrier_fixture")
    return module.str_nodebug()


def _invalid_sqmma_carrier_fixture(yield_kind):
    if yield_kind == "wrong-root":
        iter_args = "%lhs = %zero, %rhs = %zero"
        result_types = f"{_SQMMA_CARRIER_TENSOR}, {_SQMMA_CARRIER_TENSOR}"
        result_binding = "%result:2"
        dot_c = "%rhs"
        after_dot = ""
        yielded = "%dot, %rhs"
    else:
        iter_args = "%acc = %zero"
        result_types = _SQMMA_CARRIER_TENSOR
        result_binding = "%result"
        dot_c = "%acc"
        after_dot = f"%neg = arith.negf %dot : {_SQMMA_CARRIER_TENSOR}"
        yielded = "%neg"

    return f"""#mma = #ttg.musa_sqmma<{{versionMajor = 3, versionMinor = 1,
    warpsPerCTA = [4, 1], instrShape = [128, 128, 64]}}>
#shared_a = #ttg.swizzled_shared<{{vec = 8, perPhase = 2, maxPhase = 16, order = [1, 0]}}>
#shared_b = #ttg.swizzled_shared<{{vec = 16, perPhase = 1, maxPhase = 8, order = [1, 0]}}>
#smem = #ttg.shared_memory
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32,
    ttg.target = "musa:ph1", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func public @invalid_carrier() attributes {{noinline = false}} {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %true = arith.constant true
    %zero = arith.constant dense<0.000000e+00> : {_SQMMA_CARRIER_TENSOR}
    %a = ttg.local_alloc : () -> !ttg.memdesc<128x64xf16, #shared_a, #smem, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<64x128xf16, #shared_b, #smem, mutable>
    {result_binding} = scf.for %iv = %c0 to %c1 step %c1 iter_args({iter_args}) -> ({result_types}) {{
      %dot = ttmg.squad_dot %a, %b, {dot_c}, %true {{
        eltTypeA = 4 : i32, eltTypeB = 4 : i32, eltTypeC = 7 : i32,
        inputPrecision = 2 : i32, isAsync = true, k = 64 : i32,
        layoutA = 0 : i32, layoutB = 0 : i32, m = 128 : i32,
        musa_tle.explicit_sqmma, n = 128 : i32
      }} : !ttg.memdesc<128x64xf16, #shared_a, #smem, mutable> *
           !ttg.memdesc<64x128xf16, #shared_b, #smem, mutable> ->
           {_SQMMA_CARRIER_TENSOR}
      {after_dot}
      scf.yield {yielded} : {result_types}
    }}
    tt.return
  }}
}}
"""


_SQMMA_CARRIER_TENSOR = "tensor<128x128xf32, #mma>"


@pytest.mark.parametrize("yield_kind", ["wrong-root", "unary"])
def test_mthreads_sqmma_carrier_rejects_unproven_paths(tmp_path, yield_kind):
    fixture_path = tmp_path / f"invalid_carrier_{yield_kind}.ttgir"
    fixture_path.write_text(_invalid_sqmma_carrier_fixture(yield_kind))
    converted = _convert_sqmma_carrier_fixture(fixture_path)
    assert "mtgpu.sqmma_accumulator" not in converted, converted
    assert "ttmg.squad_dot" in converted, converted


def test_mthreads_tle_sqmma_can_disable_m_split_preference_per_kernel():
    signature = {"out": "*fp32"}
    default = compile_musa(
        _tle_sqmma_dual_wait_kernel,
        signature,
        options={"num_warps": 16},
    )
    n_split = compile_musa(
        _tle_sqmma_dual_wait_kernel,
        signature,
        options={
            "num_warps": 16,
            "disable_sqmma_m_split_preference": True,
        },
    )
    assert "llvm.musa.sqmma.bfmma.m64n128k64" in default.asm["llir"]
    assert "llvm.musa.sqmma.bfmma.m128n64k64" in n_split.asm["llir"]


def test_mthreads_tle_sqmma_sliced_accumulator_layout_compiles():
    compiled = compile_musa(
        _tle_sqmma_sliced_bias_runtime_kernel,
        {
            "a_desc": "tensordesc<bf16[64, 64]>",
            "b_desc": "tensordesc<bf16[64, 256]>",
            "bias": "*bf16",
            "out": "*fp32",
        },
    )
    ttgir = compiled.asm["ttgir"]
    assert "parent = #" in ttgir and "musa_sqmma" in ttgir, ttgir
    assert "llvm.musa.sqmma.bfmma." in compiled.asm["llir"]


@pytest.mark.parametrize("trans_a,trans_b,layout_a,layout_b", _SQMMA_TRANSPOSE_CASES)
def test_mthreads_tle_sqmma_transpose_ir(trans_a, trans_b, layout_a, layout_b):
    signature = {
        "out": "*fp32",
        "TRANS_A": "constexpr",
        "TRANS_B": "constexpr",
    }
    constexprs = {"TRANS_A": trans_a, "TRANS_B": trans_b}
    ttir = compile_to_ttir(_tle_sqmma_trans_compile_kernel, signature, constexprs)
    assert ("ttg.memdesc_trans" in ttir) == (trans_a or trans_b)
    assert "tt.trans" not in ttir
    compiled = compile_musa(_tle_sqmma_trans_compile_kernel, signature, constexprs)
    # Operand orientation is the contract; SSA names and view counts are not.
    assert f"layoutA = {layout_a} : i32, layoutB = {layout_b} : i32" in compiled.asm["ttgir"]


def test_mthreads_tle_sqmma_transpose_adds_no_shared_memory():
    signature = {
        "out": "*fp32",
        "TRANS_A": "constexpr",
        "TRANS_B": "constexpr",
    }
    shared_bytes = set()
    for trans_a, trans_b, _, _ in ((False, False, 0, 0), (True, False, 1, 0), (False, True, 0, 1), (True, True, 1, 1)):
        compiled = compile_musa(
            _tle_sqmma_trans_compile_kernel,
            signature,
            {"TRANS_A": trans_a, "TRANS_B": trans_b},
        )
        shared_bytes.add(compiled.metadata.shared)
    assert len(shared_bytes) == 1, shared_bytes


def test_mthreads_tle_sqmma_staged_transpose_ir():
    compiled = compile_musa(
        _tle_sqmma_staged_trans_compile_kernel,
        {
            "out": "*fp32",
            "STAGES": "constexpr",
            "TRANS_A": "constexpr",
            "TRANS_B": "constexpr",
        },
        {"STAGES": 3, "TRANS_A": True, "TRANS_B": True},
    )
    assert "layoutA = 1 : i32, layoutB = 1 : i32" in compiled.asm["ttgir"]


def test_mthreads_tle_sqmma_transpose_validates_before_building_view():
    with pytest.raises(CompilationError, match="requires rank-2 a"):
        compile_to_ttir(_tle_sqmma_trans_invalid_rank_kernel, {"out": "*fp32"})


@pytest.mark.parametrize("branch", [False, True], ids=["direct", "scf-if"])
def test_mthreads_tle_sqmma_loop_carrier_runtime_precision(branch):
    from triton.tools.tensor_descriptor import TensorDescriptor

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device is not available")

    torch.manual_seed(20261014)
    a_cpu = torch.randn((128, 64), dtype=torch.float16)
    b_cpu = torch.randn((64, 128), dtype=torch.float16)
    a = a_cpu.to("musa")
    b = b_cpu.to("musa")
    out = torch.empty((128, 128), device="musa", dtype=torch.float32)
    a_desc = TensorDescriptor.from_tensor(a, block_shape=[128, 64])
    b_desc = TensorDescriptor.from_tensor(b, block_shape=[64, 128])

    kernel = _tle_sqmma_loop_carrier_runtime_kernel[(1, )](
        a_desc,
        b_desc,
        out,
        2,
        branch,
        num_warps=4,
        num_stages=1,
    )
    torch.musa.synchronize()

    expected = 2.0 * torch.matmul(a_cpu.float(), b_cpu.float())
    torch.testing.assert_close(out.cpu(), expected, atol=1.4e-1, rtol=5.0e-2)
    assert "llvm.musa.sqmma.fmma." in kernel.asm["llir"]


def test_mthreads_tle_sqmma_runtime_precision():
    import torch
    from triton.tools.tensor_descriptor import TensorDescriptor

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device is not available")

    torch.manual_seed(1234)
    a_cpu = torch.randn((128, 64), dtype=torch.float16)
    b_cpu = torch.randn((64, 128), dtype=torch.float16)
    a = a_cpu.to("musa")
    b = b_cpu.to("musa")
    out = torch.empty((128, 128), device="musa", dtype=torch.float32)
    a_desc = TensorDescriptor.from_tensor(a, block_shape=[128, 64])
    b_desc = TensorDescriptor.from_tensor(b, block_shape=[64, 128])

    kernel = _tle_sqmma_runtime_kernel[(1, )](a_desc, b_desc, out, num_warps=4, num_stages=1)
    torch.musa.synchronize()

    expected = torch.matmul(a_cpu.float(), b_cpu.float())
    torch.testing.assert_close(out.cpu(), expected, atol=5e-2, rtol=5e-2)
    assert "llvm.musa.sqmma.fmma." in kernel.asm["llir"]


def test_mthreads_tle_sqmma_sliced_accumulator_layout_runtime():
    from triton.tools.tensor_descriptor import TensorDescriptor

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device is not available")

    block_m, block_n, block_k = 64, 256, 64
    torch.manual_seed(20260925)
    a_cpu = torch.randn((block_m, block_k), dtype=torch.bfloat16)
    b_cpu = torch.randn((block_k, block_n), dtype=torch.bfloat16)
    bias_cpu = torch.randn((block_n, ), dtype=torch.bfloat16)
    a = a_cpu.to("musa")
    b = b_cpu.to("musa")
    bias = bias_cpu.to("musa")
    out = torch.empty((block_m, block_n), device="musa", dtype=torch.float32)
    a_desc = TensorDescriptor.from_tensor(a, block_shape=[block_m, block_k])
    b_desc = TensorDescriptor.from_tensor(b, block_shape=[block_k, block_n])

    kernel = _tle_sqmma_sliced_bias_runtime_kernel[(1, )](
        a_desc,
        b_desc,
        bias,
        out,
        num_warps=4,
        num_stages=1,
    )
    torch.musa.synchronize()

    expected = torch.matmul(a_cpu.float(), b_cpu.float()) + bias_cpu.float()
    torch.testing.assert_close(out.cpu(), expected, atol=3e-1, rtol=1e-1)
    assert "llvm.musa.sqmma.bfmma." in kernel.asm["llir"]


@pytest.mark.parametrize("trans_a,trans_b,layout_a,layout_b", _SQMMA_TRANSPOSE_CASES)
@pytest.mark.parametrize(
    "torch_dtype_name,dtype_kind,input_bytes,intrinsic_tag,scale,atol,rtol",
    [
        ("float16", 0, 2, "fmma", 1.0, 1.0e-1, 5.0e-2),
        ("bfloat16", 1, 2, "bfmma", 1.0, 3.0e-1, 1.0e-1),
        ("float8_e4m3fn", 2, 1, "e4m3", 0.5, 5.0e-1, 1.5e-1),
    ],
)
def test_mthreads_tle_sqmma_transpose_runtime_precision(
    trans_a,
    trans_b,
    layout_a,
    layout_b,
    torch_dtype_name,
    dtype_kind,
    input_bytes,
    intrinsic_tag,
    scale,
    atol,
    rtol,
):
    import torch
    from triton.tools.tensor_descriptor import TensorDescriptor

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device is not available")

    block_m, block_n, block_k = 128, 128, 64
    a_shape = (block_k, block_m) if trans_a else (block_m, block_k)
    b_shape = (block_n, block_k) if trans_b else (block_k, block_n)
    torch.manual_seed(20260810)
    torch_dtype = getattr(torch, torch_dtype_name)
    a_cpu = (torch.randn(a_shape, dtype=torch.float32) * scale).to(torch_dtype)
    b_cpu = (torch.randn(b_shape, dtype=torch.float32) * scale).to(torch_dtype)
    a = a_cpu.to("musa")
    b = b_cpu.to("musa")
    out = torch.empty((block_m, block_n), device="musa", dtype=torch.float32)
    a_desc = TensorDescriptor.from_tensor(a, block_shape=list(a_shape))
    b_desc = TensorDescriptor.from_tensor(b, block_shape=list(b_shape))

    kernel = _tle_sqmma_trans_runtime_kernel[(1, )](
        a_desc,
        b_desc,
        out,
        dtype_kind,
        input_bytes,
        trans_a,
        trans_b,
        num_warps=4,
        num_stages=1,
    )
    torch.musa.synchronize()

    a_ref = a_cpu.T if trans_a else a_cpu
    b_ref = b_cpu.T if trans_b else b_cpu
    expected = torch.matmul(a_ref.float(), b_ref.float())
    torch.testing.assert_close(out.cpu(), expected, atol=atol, rtol=rtol)
    assert f"llvm.musa.sqmma.{intrinsic_tag}" in kernel.asm["llir"]


def test_mthreads_tle_sqmma_transpose_for_loop_runtime_precision():
    import torch
    from triton.tools.tensor_descriptor import TensorDescriptor

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device is not available")

    torch.manual_seed(20260811)
    a_cpu = torch.randn((128, 128), dtype=torch.float16)
    b_cpu = torch.randn((128, 128), dtype=torch.float16)
    a = a_cpu.to("musa")
    b = b_cpu.to("musa")
    out = torch.empty((128, 128), device="musa", dtype=torch.float32)
    a_desc = TensorDescriptor.from_tensor(a, block_shape=[64, 128])
    b_desc = TensorDescriptor.from_tensor(b, block_shape=[128, 64])
    kernel = _tle_sqmma_trans_for_loop_runtime_kernel[(1, )](
        a_desc,
        b_desc,
        out,
        2,
        num_warps=4,
        num_stages=1,
    )
    torch.musa.synchronize()

    expected = torch.matmul(a_cpu.T.float(), b_cpu.T.float())
    torch.testing.assert_close(out.cpu(), expected, atol=7.0e-2, rtol=5.0e-2)
    assert "llvm.musa.sqmma.fmma." in kernel.asm["llir"]


@pytest.mark.parametrize("stages", [1, 2, 3])
def test_mthreads_tle_sqmma_staged_transpose_runtime_precision(stages):
    import torch
    from triton.tools.tensor_descriptor import TensorDescriptor

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device is not available")

    torch.manual_seed(20260812 + stages)
    a_cpu = torch.randn((64, 128), dtype=torch.float16)
    b_cpu = torch.randn((128, 64), dtype=torch.float16)
    a = a_cpu.to("musa")
    b = b_cpu.to("musa")
    out = torch.empty((128, 128), device="musa", dtype=torch.float32)
    a_desc = TensorDescriptor.from_tensor(a, block_shape=[64, 128])
    b_desc = TensorDescriptor.from_tensor(b, block_shape=[128, 64])
    kernel = _tle_sqmma_staged_trans_runtime_kernel[(1, )](
        a_desc,
        b_desc,
        out,
        stages,
        num_warps=4,
        num_stages=stages,
    )
    torch.musa.synchronize()

    expected = torch.matmul(a_cpu.T.float(), b_cpu.T.float())
    torch.testing.assert_close(out.cpu(), expected, atol=7.0e-2, rtol=5.0e-2)
    assert "llvm.musa.sqmma.fmma." in kernel.asm["llir"]


@triton.jit
def _tle_sqmma_pending_groups_kernel(out):
    a = tle.gpu.alloc((2, 128, 64), dtype=tl.float16, layout=None)
    b = tle.gpu.alloc((2, 64, 128), dtype=tl.float16, layout=None)
    zero = tl.zeros((128, 128), dtype=tl.float32)
    first = tle.gpu.wgmma(a.slot(0), b.slot(0), zero)
    second = tle.gpu.wgmma(a.slot(1), b.slot(1), zero)
    acc = tle.gpu.wgmma_wait(1, first)
    acc = acc + tle.gpu.wgmma_wait(0, second)
    offsets = tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_pending_groups_runtime_kernel(a_desc, b_desc, out, k_tiles: tl.constexpr):
    block_m: tl.constexpr = 128
    block_n: tl.constexpr = 128
    block_k: tl.constexpr = 64
    a = tle.gpu.alloc((k_tiles, block_m, block_k), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    b = tle.gpu.alloc((k_tiles, block_k, block_n), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    a_full = tle.gpu.alloc_barriers(k_tiles, arrive_count=1, init=tle.gpu.PENDING, expect_bytes=block_m * block_k * 2)
    b_full = tle.gpu.alloc_barriers(k_tiles, arrive_count=1, init=tle.gpu.PENDING, expect_bytes=block_k * block_n * 2)
    for k in tl.static_range(0, k_tiles):
        tle.gpu.copy(a_desc, a.slot(k), (block_m, block_k), (0, k * block_k), barrier=a_full[k])
        tle.gpu.copy(b_desc, b.slot(k), (block_k, block_n), (k * block_k, 0), barrier=b_full[k])

    # Each K tile gets a fresh accumulator in its own group; tile k-1 is
    # waited for only after tile k has been issued.
    zero = tl.zeros((block_m, block_n), dtype=tl.float32)
    acc = zero
    prev = zero
    for k in tl.static_range(0, k_tiles):
        tle.gpu.barrier_wait(a_full[k], phaseIdx=0)
        tle.gpu.barrier_wait(b_full[k], phaseIdx=0)
        cur = tle.gpu.wgmma(a.slot(k), b.slot(k), zero)
        if k > 0:
            acc = acc + tle.gpu.wgmma_wait(1, prev)
        prev = cur
    acc = acc + tle.gpu.wgmma_wait(0, prev)

    offsets = tl.arange(0, block_m)[:, None] * block_n + tl.arange(0, block_n)[None, :]
    tl.store(out + offsets, acc)


def test_mthreads_tle_sqmma_commits_each_issue_and_waits_pending_groups():
    llir = compile_musa(_tle_sqmma_pending_groups_kernel, {"out": "*fp32"}).asm["llir"]
    assert "@llvm.musa.sqmma.wait" not in llir
    # One group per issue; wait(1) leaves the newest one in flight.
    assert _tce_calls(llir) == ["commit.group()", "commit.group()", "wait.group(i32 1)", "wait.group(i32 0)"]


@triton.jit
def _tle_sqmma_drained_pending_groups_kernel(out):
    a = tle.gpu.alloc((3, 128, 64), dtype=tl.float16, layout=None)
    b = tle.gpu.alloc((3, 64, 128), dtype=tl.float16, layout=None)
    zero = tl.zeros((128, 128), dtype=tl.float32)
    first = tle.gpu.wgmma(a.slot(0), b.slot(0), zero)
    second = tle.gpu.wgmma(a.slot(1), b.slot(1), zero)
    acc = tle.gpu.wgmma_wait(0, first)
    acc = acc + tle.gpu.wgmma_wait(0, second)
    third = tle.gpu.wgmma(a.slot(2), b.slot(2), zero)
    acc = acc + tle.gpu.wgmma_wait(1, third)
    offsets = tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(out + offsets, acc)


def test_mthreads_tle_sqmma_falls_back_when_one_issue_is_in_flight():
    """A single issue cannot leave one group behind, so the wait drains."""
    llir = compile_musa(_tle_sqmma_nonzero_wait_kernel, {"out": "*fp32"}).asm["llir"]
    assert _tce_calls(llir) == ["commit.group()"], llir
    assert "call void @llvm.musa.sqmma.wait()" in llir, llir


def test_mthreads_tle_sqmma_falls_back_after_a_full_drain():
    """tce.wait.group counts the groups still in flight, not every commit."""
    llir = compile_musa(_tle_sqmma_drained_pending_groups_kernel, {"out": "*fp32"}).asm["llir"]
    # Two issues, wait(0), one more issue, then wait(1) with one group left.
    assert _tce_calls(llir) == ["commit.group()", "commit.group()", "wait.group(i32 0)", "commit.group()"], llir
    assert llir.count("call void @llvm.musa.sqmma.wait()") == 1, llir


@triton.jit
def _tle_sqmma_copy_between_issues_kernel(a_desc, b_desc, out):
    a = tle.gpu.alloc((2, 128, 64), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    b = tle.gpu.alloc((2, 64, 128), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    zero = tl.zeros((128, 128), dtype=tl.float32)
    first = tle.gpu.wgmma(a.slot(0), b.slot(0), zero)
    # A TME copy lowers to a branch, which ends the block the first commit
    # lives in, so the waits below cannot count it.
    tle.gpu.copy(a_desc, a.slot(1), (128, 64), (0, 64))
    tle.gpu.copy(b_desc, b.slot(1), (64, 128), (64, 0))
    second = tle.gpu.wgmma(a.slot(1), b.slot(1), zero)
    acc = tle.gpu.wgmma_wait(1, first)
    acc = acc + tle.gpu.wgmma_wait(0, second)
    offsets = tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(out + offsets, acc)


def test_mthreads_tle_sqmma_falls_back_across_a_copy_between_issues():
    """A copy between two issues splits the block, so neither wait can count both."""
    llir = compile_musa(
        _tle_sqmma_copy_between_issues_kernel,
        {"a_desc": "tensordesc<fp16[128, 64]>", "b_desc": "tensordesc<fp16[64, 128]>", "out": "*fp32"},
    ).asm["llir"]
    assert _tce_calls(llir) == ["commit.group()", "commit.group()"], llir
    assert llir.count("call void @llvm.musa.sqmma.wait()") == 2, llir


@triton.jit
def _tle_sqmma_dot_then_dead_explicit_kernel(xa_ptr, ya_ptr, d_out, out, block_k: tl.constexpr):
    rm = tl.arange(0, 64)
    rk = tl.arange(0, 64)
    xa = tl.load(xa_ptr + rm[:, None] * 64 + rk[None, :])
    ya = tl.load(ya_ptr + rk[:, None] * 64 + rm[None, :])
    d = tl.dot(xa, ya)
    tl.store(d_out + rm[:, None] * 64 + rm[None, :], d)
    a = tle.gpu.alloc((128, block_k), dtype=tl.float16, layout=None)
    b = tle.gpu.alloc((block_k, 128), dtype=tl.float16, layout=None)
    acc = tle.gpu.wgmma(a, b, tl.zeros((128, 128), dtype=tl.float32))
    _ = tle.gpu.wgmma_wait(0, acc)
    tl.store(out, 1.0)


@pytest.mark.parametrize("block_k", [64, 128])
def test_mthreads_tle_sqmma_dead_explicit_issue_after_dot(block_k):
    """A preceding tl.dot (and its sqmma.wait) must not keep a dead explicit commit alive."""
    compiled = compile_musa(
        _tle_sqmma_dot_then_dead_explicit_kernel,
        {"xa_ptr": "*fp16", "ya_ptr": "*fp16", "d_out": "*fp32", "out": "*fp32", "block_k": "constexpr"},
        {"block_k": block_k},
    )
    llir = compiled.asm["llir"]
    assert compiled.asm["mubin"]
    assert _tce_calls(llir) == [], llir
    assert llir.count("call void @llvm.musa.sqmma.wait()") >= 2, llir


@triton.jit
def _tle_sqmma_many_independent_issues_kernel(a_desc, b_desc, out, num_issues: tl.constexpr):
    block_m: tl.constexpr = 32
    block_n: tl.constexpr = 64
    block_k: tl.constexpr = 64
    a = tle.gpu.alloc((num_issues, block_m, block_k), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    b = tle.gpu.alloc((num_issues, block_k, block_n), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    a_full = tle.gpu.alloc_barriers(8, arrive_count=1, init=tle.gpu.PENDING, expect_bytes=block_m * block_k * 2)
    b_full = tle.gpu.alloc_barriers(8, arrive_count=1, init=tle.gpu.PENDING, expect_bytes=block_k * block_n * 2)
    for i in tl.static_range(0, num_issues):
        tle.gpu.copy(a_desc, a.slot(i), (block_m, block_k), (0, i * block_k), barrier=a_full[i])
        tle.gpu.copy(b_desc, b.slot(i), (block_k, block_n), (i * block_k, 0), barrier=b_full[i])
    for i in tl.static_range(0, num_issues):
        tle.gpu.barrier_wait(a_full[i], phaseIdx=0)
        tle.gpu.barrier_wait(b_full[i], phaseIdx=0)

    zero = tl.zeros((block_m, block_n), dtype=tl.float32)
    pending = ()
    for i in tl.static_range(0, num_issues):
        pending = pending + (tle.gpu.wgmma(a.slot(i), b.slot(i), zero), )
    done = ()
    for i in tl.static_range(0, num_issues):
        done = done + (tle.gpu.wgmma_wait(0, pending[i]), )
    acc = zero
    for i in tl.static_range(0, num_issues):
        acc = acc + done[i]
    offsets = tl.arange(0, block_m)[:, None] * block_n + tl.arange(0, block_n)[None, :]
    tl.store(out + offsets, acc)


@pytest.mark.parametrize("num_issues", [4, 5, 8])
def test_mthreads_tle_sqmma_coalesces_beyond_four_in_flight_groups(num_issues):
    """More than 4 in-flight explicit issues coalesce commits so llc stays within its 4-group limit."""
    compiled = compile_musa(
        _tle_sqmma_many_independent_issues_kernel,
        {
            "a_desc": "tensordesc<fp16[32, 64]>",
            "b_desc": "tensordesc<fp16[64, 64]>",
            "out": "*fp32",
            "num_issues": "constexpr",
        },
        {"num_issues": num_issues},
    )
    llir = compiled.asm["llir"]
    assert compiled.asm["mubin"]
    assert _tce_calls(llir) == ["commit.group()"] * 4 + ["wait.group(i32 0)"], llir
    assert "@llvm.musa.sqmma.wait" not in llir, llir


@triton.jit
def _tle_sqmma_coalesced_nonzero_wait_kernel(out):
    a = tle.gpu.alloc((5, 32, 64), dtype=tl.float16, layout=None)
    b = tle.gpu.alloc((5, 64, 64), dtype=tl.float16, layout=None)
    zero = tl.zeros((32, 64), dtype=tl.float32)
    pending = ()
    for i in tl.static_range(0, 5):
        pending = pending + (tle.gpu.wgmma(a.slot(i), b.slot(i), zero), )
    acc = tle.gpu.wgmma_wait(1, pending[0])
    acc = acc + tle.gpu.wgmma_wait(1, pending[1])
    acc = acc + tle.gpu.wgmma_wait(1, pending[2])
    acc = acc + tle.gpu.wgmma_wait(1, pending[3])
    acc = acc + tle.gpu.wgmma_wait(0, pending[4])
    offsets = tl.arange(0, 32)[:, None] * 64 + tl.arange(0, 64)[None, :]
    tl.store(out + offsets, acc)


def test_mthreads_tle_sqmma_falls_back_for_nonzero_wait_after_coalescing():
    """After coalescing issues 4 and 5 into group 4, a nonzero wait must drain instead of keeping wait(1)."""
    compiled = compile_musa(_tle_sqmma_coalesced_nonzero_wait_kernel, {"out": "*fp32"})
    llir = compiled.asm["llir"]
    assert compiled.asm["mubin"]
    assert _tce_calls(llir) == ["commit.group()"] * 4, llir
    assert "wait.group(i32 1)" not in llir, llir
    assert "call void @llvm.musa.sqmma.wait()" in llir, llir


@triton.jit
def _tle_sqmma_sliding_window_kernel(a_desc, b_desc, out, k_tiles: tl.constexpr, pendings: tl.constexpr):
    block_m: tl.constexpr = 32
    block_n: tl.constexpr = 64
    block_k: tl.constexpr = 64
    a = tle.gpu.alloc((k_tiles, block_m, block_k), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    b = tle.gpu.alloc((k_tiles, block_k, block_n), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    a_full = tle.gpu.alloc_barriers(8, arrive_count=1, init=tle.gpu.PENDING, expect_bytes=block_m * block_k * 2)
    b_full = tle.gpu.alloc_barriers(8, arrive_count=1, init=tle.gpu.PENDING, expect_bytes=block_k * block_n * 2)
    for k in tl.static_range(0, k_tiles):
        tle.gpu.copy(a_desc, a.slot(k), (block_m, block_k), (0, k * block_k), barrier=a_full[k])
        tle.gpu.copy(b_desc, b.slot(k), (block_k, block_n), (k * block_k, 0), barrier=b_full[k])

    zero = tl.zeros((block_m, block_n), dtype=tl.float32)
    acc = zero
    queue = ()
    for k in tl.static_range(0, k_tiles):
        tle.gpu.barrier_wait(a_full[k], phaseIdx=0)
        tle.gpu.barrier_wait(b_full[k], phaseIdx=0)
        cur = tle.gpu.wgmma(a.slot(k), b.slot(k), zero)
        queue = queue + (cur, )
        if k >= pendings:
            acc = acc + tle.gpu.wgmma_wait(pendings, queue[k - pendings])
    tail_done = ()
    for tail in tl.static_range(0, pendings):
        tail_done = tail_done + (tle.gpu.wgmma_wait(0, queue[k_tiles - pendings + tail]), )
    for tail in tl.static_range(0, pendings):
        acc = acc + tail_done[tail]

    offsets = tl.arange(0, block_m)[:, None] * block_n + tl.arange(0, block_n)[None, :]
    tl.store(out + offsets, acc)


@pytest.mark.parametrize("pendings", [3, 4])
def test_mthreads_tle_sqmma_sliding_window_pendings_limit(pendings):
    """Sliding windows keep wait.group(3) at pendings=3 and fall back cleanly at pendings=4."""
    k_tiles = 6
    compiled = compile_musa(
        _tle_sqmma_sliding_window_kernel,
        {
            "a_desc": "tensordesc<fp16[32, 64]>",
            "b_desc": "tensordesc<fp16[64, 64]>",
            "out": "*fp32",
            "k_tiles": "constexpr",
            "pendings": "constexpr",
        },
        {"k_tiles": k_tiles, "pendings": pendings},
    )
    llir = compiled.asm["llir"]
    assert compiled.asm["mubin"]
    calls = _tce_calls(llir)
    if pendings == 3:
        assert calls.count("commit.group()") == k_tiles, calls
        assert calls.count("wait.group(i32 3)") == k_tiles - pendings, calls
        assert calls.count("wait.group(i32 0)") == 1, calls
        assert "@llvm.musa.sqmma.wait" not in llir, llir
    else:
        assert "wait.group(i32 4)" not in llir, llir
        assert calls.count("commit.group()") <= 4, calls
        assert "call void @llvm.musa.sqmma.wait()" in llir, llir


@triton.jit
def _tle_sqmma_repeated_fallback_wait_kernel(out):
    a = tle.gpu.alloc((5, 32, 64), dtype=tl.float16, layout=None)
    b = tle.gpu.alloc((5, 64, 64), dtype=tl.float16, layout=None)
    zero = tl.zeros((32, 64), dtype=tl.float32)
    acc = zero
    for i in tl.static_range(0, 5):
        cur = tle.gpu.wgmma(a.slot(i), b.slot(i), zero)
        acc = acc + tle.gpu.wgmma_wait(1, cur)
    offsets = tl.arange(0, 32)[:, None] * 64 + tl.arange(0, 64)[None, :]
    tl.store(out + offsets, acc)


def test_mthreads_tle_sqmma_repeated_fallback_waits_stay_within_commit_limit():
    """sqmma.wait() does not pop llc's commit queue, so 5 repeated fallback waits must still stay <= 4 commits."""
    compiled = compile_musa(_tle_sqmma_repeated_fallback_wait_kernel, {"out": "*fp32"})
    llir = compiled.asm["llir"]
    assert compiled.asm["mubin"]
    assert _tce_calls(llir) == ["commit.group()"] * 4, llir
    assert llir.count("call void @llvm.musa.sqmma.wait()") == 5, llir


@pytest.mark.parametrize("num_issues", [5, 8])
def test_mthreads_tle_sqmma_many_issues_runtime_precision(num_issues):
    from triton.tools.tensor_descriptor import TensorDescriptor

    pytest.importorskip("torch_musa")
    if not torch.musa.is_available():
        pytest.skip("MUSA device is not available")

    torch.manual_seed(20261225 + num_issues)
    a_cpu = torch.randn((32, 64 * num_issues), dtype=torch.float16)
    b_cpu = torch.randn((64 * num_issues, 64), dtype=torch.float16)
    out = torch.empty((32, 64), device="musa", dtype=torch.float32)
    a_desc = TensorDescriptor.from_tensor(a_cpu.to("musa"), block_shape=[32, 64])
    b_desc = TensorDescriptor.from_tensor(b_cpu.to("musa"), block_shape=[64, 64])

    _tle_sqmma_many_independent_issues_kernel[(1, )](a_desc, b_desc, out, num_issues, num_warps=4, num_stages=1)
    torch.musa.synchronize()
    torch.testing.assert_close(out.cpu(), a_cpu.float() @ b_cpu.float(), atol=2e-1, rtol=5e-2)


@pytest.mark.parametrize("pendings", [3, 4])
def test_mthreads_tle_sqmma_sliding_window_runtime_precision(pendings):
    from triton.tools.tensor_descriptor import TensorDescriptor

    pytest.importorskip("torch_musa")
    if not torch.musa.is_available():
        pytest.skip("MUSA device is not available")

    k_tiles = 6
    torch.manual_seed(20261226 + pendings)
    a_cpu = torch.randn((32, 64 * k_tiles), dtype=torch.float16)
    b_cpu = torch.randn((64 * k_tiles, 64), dtype=torch.float16)
    out = torch.empty((32, 64), device="musa", dtype=torch.float32)
    a_desc = TensorDescriptor.from_tensor(a_cpu.to("musa"), block_shape=[32, 64])
    b_desc = TensorDescriptor.from_tensor(b_cpu.to("musa"), block_shape=[64, 64])

    _tle_sqmma_sliding_window_kernel[(1, )](a_desc, b_desc, out, k_tiles, pendings, num_warps=4, num_stages=1)
    torch.musa.synchronize()
    torch.testing.assert_close(out.cpu(), a_cpu.float() @ b_cpu.float(), atol=2e-1, rtol=5e-2)


def test_mthreads_tle_sqmma_pending_groups_runtime_precision():
    from triton.tools.tensor_descriptor import TensorDescriptor

    pytest.importorskip("torch_musa")
    if not torch.musa.is_available():
        pytest.skip("MUSA device is not available")

    k_tiles = 4
    torch.manual_seed(1234)
    a_cpu = torch.randn((128, 64 * k_tiles), dtype=torch.float16)
    b_cpu = torch.randn((64 * k_tiles, 128), dtype=torch.float16)
    a = a_cpu.to("musa")
    b = b_cpu.to("musa")
    out = torch.empty((128, 128), device="musa", dtype=torch.float32)
    a_desc = TensorDescriptor.from_tensor(a, block_shape=[128, 64])
    b_desc = TensorDescriptor.from_tensor(b, block_shape=[64, 128])

    kernel = _tle_sqmma_pending_groups_runtime_kernel[(1, )](a_desc, b_desc, out, k_tiles, num_warps=4, num_stages=1)
    torch.musa.synchronize()

    expected = torch.matmul(a_cpu.float(), b_cpu.float())
    torch.testing.assert_close(out.cpu(), expected, atol=1e-1, rtol=5e-2)
    # Every K tile has its own slot here, so only the generated sequence can
    # show that a wait is missing.  Slot reuse is covered by the promote
    # mainloop test above.
    calls = _tce_calls(kernel.asm["llir"])
    assert calls.count("commit.group()") == k_tiles
    assert calls.count("wait.group(i32 1)") == k_tiles - 1
    assert calls.count("wait.group(i32 0)") == 1


@triton.jit
def _tle_sqmma_promote_writer(writer, a_desc, b_desc, groups: tl.constexpr, stages: tl.constexpr):
    block_m: tl.constexpr = 128
    block_n: tl.constexpr = 128
    block_k: tl.constexpr = 64
    for it in tl.range(0, groups, num_stages=1):
        for s in tl.static_range(0, stages):
            token = it * stages + s
            slot = writer.acquire(token)
            tle.gpu.copy(a_desc, slot.a, (block_m, block_k), (0, token * block_k))
            tle.gpu.copy(b_desc, slot.b, (block_k, block_n), (token * block_k, 0))
            writer.commit(token)


@triton.jit
def _tle_sqmma_promote_reader(reader, out, groups: tl.constexpr, stages: tl.constexpr):
    """The promote mainloop of FlagGems-vllm #893.

    Every step issues into a fresh accumulator before waiting for the previous
    one, so the group of step k overlaps the fold-in of step k-1.  A step hands
    its operand slot back only once its wait has retired the issue reading it.
    """
    block_m: tl.constexpr = 128
    block_n: tl.constexpr = 128
    zero = tl.zeros((block_m, block_n), dtype=tl.float32)
    acc = zero
    for it in tl.range(0, groups, num_stages=1):
        prev = zero
        for s in tl.static_range(0, stages):
            token = it * stages + s
            ready = reader.wait(token)
            cur = tle.gpu.wgmma(ready.slot.a, ready.slot.b, zero)
            if s > 0:
                done = tle.gpu.wgmma_wait(1, prev)
                reader.release(token - 1)
                acc = acc + done
            prev = cur
        # The last step of a group is drained before the next group starts.
        done = tle.gpu.wgmma_wait(0, prev)
        reader.release(it * stages + stages - 1)
        acc = acc + done
    offsets = tl.arange(0, block_m)[:, None] * block_n + tl.arange(0, block_n)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _tle_sqmma_promote_mainloop_kernel(a_desc, b_desc, out, GROUPS: tl.constexpr, STAGES: tl.constexpr,
                                       CAPACITY: tl.constexpr):
    a = tle.gpu.alloc((CAPACITY, 128, 64), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    b = tle.gpu.alloc((CAPACITY, 64, 128), dtype=tl.float16, layout=None, nv_mma_shared_layout=True)
    pipe = tle.pipe(capacity=CAPACITY, scope="cta", name="sqmma_promote", a=a, b=b)
    tle.gpu.warp_specialize(
        [
            (_tle_sqmma_promote_reader, (pipe.reader(), out, GROUPS, STAGES)),
            (_tle_sqmma_promote_writer, (pipe.writer(), a_desc, b_desc, GROUPS, STAGES)),
        ],
        worker_num_warps=[4],
        worker_num_regs=[192],
    )


def test_mthreads_tle_sqmma_promote_mainloop_keeps_one_group_in_flight():
    """A dynamic K loop whose body keeps one group in flight, as #893 writes it."""
    from triton.tools.tensor_descriptor import TensorDescriptor

    pytest.importorskip("torch_musa")
    if not torch.musa.is_available():
        pytest.skip("MUSA device is not available")

    groups, stages, capacity = 2, 3, 4
    k = groups * stages * 64
    torch.manual_seed(20261103)
    a_cpu = torch.randn((128, k), dtype=torch.float16)
    b_cpu = torch.randn((k, 128), dtype=torch.float16)
    out = torch.empty((128, 128), device="musa", dtype=torch.float32)
    a_desc = TensorDescriptor.from_tensor(a_cpu.to("musa"), block_shape=[128, 64])
    b_desc = TensorDescriptor.from_tensor(b_cpu.to("musa"), block_shape=[64, 128])

    kernel = _tle_sqmma_promote_mainloop_kernel[(1, )](a_desc, b_desc, out, groups, stages, capacity, num_warps=8,
                                                       num_stages=1)
    torch.musa.synchronize()
    torch.testing.assert_close(out.cpu(), a_cpu.float() @ b_cpu.float(), atol=2e-1, rtol=5e-2)

    # The loop body commits every issue and retires the previous group right
    # after the next one has been issued, so no wait degrades to a full drain.
    assert _tce_calls(kernel.asm["llir"]) == [
        "commit.group()", "commit.group()", "wait.group(i32 1)", "commit.group()", "wait.group(i32 1)",
        "wait.group(i32 0)"
    ], kernel.asm["llir"]
    assert "call void @llvm.musa.sqmma.wait()" not in kernel.asm["llir"], kernel.asm["llir"]


@triton.jit
def _tle_sqmma_zero_init_loop_kernel(out, k_tiles):
    a = tle.gpu.alloc((128, 64), dtype=tl.float16, layout=None)
    b = tle.gpu.alloc((64, 128), dtype=tl.float16, layout=None)
    acc = tl.zeros((128, 128), dtype=tl.float32)
    for _ in range(0, k_tiles):
        acc = tle.gpu.wgmma(a, b, acc)
        acc = tle.gpu.wgmma_wait(0, acc)
    offsets = tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
    tl.store(out + offsets, acc)


@triton.jit
def _dot_zero_init_loop_kernel(a_ptr, b_ptr, c_ptr, k_tiles):
    rm = tl.arange(0, 64)
    rk = tl.arange(0, 64)
    acc = tl.zeros((64, 64), dtype=tl.float32)
    for kt in range(0, k_tiles):
        a = tl.load(a_ptr + rm[:, None] * 64 + rk[None, :] + kt * 4096)
        b = tl.load(b_ptr + rk[:, None] * 64 + rm[None, :] + kt * 4096)
        acc = tl.dot(a, b, acc)
    tl.store(c_ptr + rm[:, None] * 64 + rm[None, :], acc)


@pytest.mark.parametrize(
    "kernel,signature",
    [
        pytest.param(_tle_sqmma_zero_init_loop_kernel, {"out": "*fp32", "k_tiles": "i32"}, id="wgmma"),
        pytest.param(_dot_zero_init_loop_kernel,
                     {"a_ptr": "*fp16", "b_ptr": "*fp16", "c_ptr": "*fp32", "k_tiles": "i32"}, id="dot"),
    ],
)
def test_mthreads_sqmma_zero_init_accumulator_keeps_constant_use_c(kernel, signature):
    # A zero accumulator entering the loop stays a zero fill before the loop:
    # no loop-carried use-C flag, which would be a non-constant flag on every
    # SQMMA issue.
    ttgir = compile_musa(kernel, signature).asm["ttgir"]
    loops = re.findall(r"scf\.for .*?iter_args\(([^)]*)\)", ttgir)
    assert loops, ttgir
    assert not any("= %false" in args for args in loops), loops


def test_mthreads_sqmma_zero_init_accumulator_runtime_precision():
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device is not available")

    k_tiles = 4
    torch.manual_seed(1234)
    a = torch.randn((k_tiles, 64, 64), dtype=torch.float16)
    b = torch.randn((k_tiles, 64, 64), dtype=torch.float16)
    out = torch.empty((64, 64), device="musa", dtype=torch.float32)
    _dot_zero_init_loop_kernel[(1, )](a.to("musa"), b.to("musa"), out, k_tiles, num_warps=4, num_stages=1)
    torch.musa.synchronize()

    expected = sum(torch.matmul(a[k].float(), b[k].float()) for k in range(k_tiles))
    torch.testing.assert_close(out.cpu(), expected, atol=1e-1, rtol=5e-2)


def test_mthreads_tle_sqmma_for_loop_runtime_precision():
    import torch
    from triton.tools.tensor_descriptor import TensorDescriptor

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device is not available")

    torch.manual_seed(1234)
    a_cpu = torch.randn((128, 128), dtype=torch.float16)
    b_cpu = torch.randn((128, 128), dtype=torch.float16)
    a = a_cpu.to("musa")
    b = b_cpu.to("musa")
    out = torch.empty((128, 128), device="musa", dtype=torch.float32)
    a_desc = TensorDescriptor.from_tensor(a, block_shape=[128, 64])
    b_desc = TensorDescriptor.from_tensor(b, block_shape=[64, 128])

    kernel = _tle_sqmma_for_loop_runtime_kernel[(1, )](
        a_desc,
        b_desc,
        out,
        2,
        num_warps=4,
        num_stages=1,
    )
    torch.musa.synchronize()

    expected = torch.matmul(a_cpu.float(), b_cpu.float())
    torch.testing.assert_close(out.cpu(), expected, atol=7e-2, rtol=5e-2)
    assert "llvm.musa.sqmma.fmma." in kernel.asm["llir"]


@pytest.mark.parametrize(
    "torch_dtype_name,input_bytes,intrinsic_tag,atol,rtol",
    [
        ("bfloat16", 2, "bfmma", 1.5e-1, 5e-2),
        ("float8_e4m3fn", 1, "e4m3", 2.5e-1, 1e-1),
    ],
)
def test_mthreads_tle_sqmma_dtype_runtime_precision(
    torch_dtype_name,
    input_bytes,
    intrinsic_tag,
    atol,
    rtol,
):
    import torch
    from triton.tools.tensor_descriptor import TensorDescriptor

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device is not available")

    torch.manual_seed(1234)
    torch_dtype = getattr(torch, torch_dtype_name)
    scale = 0.5 if input_bytes == 1 else 1.0
    a_cpu = (torch.randn((128, 64), dtype=torch.float32) * scale).to(torch_dtype)
    b_cpu = (torch.randn((64, 128), dtype=torch.float32) * scale).to(torch_dtype)
    a = a_cpu.to("musa")
    b = b_cpu.to("musa")
    out = torch.empty((128, 128), device="musa", dtype=torch.float32)
    a_desc = TensorDescriptor.from_tensor(a, block_shape=[128, 64])
    b_desc = TensorDescriptor.from_tensor(b, block_shape=[64, 128])

    kernel = _tle_sqmma_dtype_runtime_kernel[(1, )](
        a_desc,
        b_desc,
        out,
        input_bytes,
        num_warps=4,
        num_stages=1,
    )
    torch.musa.synchronize()

    expected = torch.matmul(a_cpu.float(), b_cpu.float())
    torch.testing.assert_close(out.cpu(), expected, atol=atol, rtol=rtol)
    assert f"llvm.musa.sqmma.{intrinsic_tag}" in kernel.asm["llir"]


@pytest.mark.parametrize(
    "torch_dtype_name,dtype_kind,input_bytes,intrinsic_tag,m,n,k,scale,atol,rtol",
    _SQMMA_SHAPE_CASES,
)
def test_mthreads_tle_sqmma_all_supported_shapes_runtime(
    torch_dtype_name,
    dtype_kind,
    input_bytes,
    intrinsic_tag,
    m,
    n,
    k,
    scale,
    atol,
    rtol,
):
    import torch
    from triton.tools.tensor_descriptor import TensorDescriptor

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device is not available")

    torch.manual_seed(1234)
    torch_dtype = getattr(torch, torch_dtype_name)
    a_cpu = (torch.randn((m, k), dtype=torch.float32) * scale).to(torch_dtype)
    b_cpu = (torch.randn((k, n), dtype=torch.float32) * scale).to(torch_dtype)
    a = a_cpu.to("musa")
    b = b_cpu.to("musa")
    out = torch.empty((m, n), device="musa", dtype=torch.float32)
    a_desc = TensorDescriptor.from_tensor(a, block_shape=[m, k])
    b_desc = TensorDescriptor.from_tensor(b, block_shape=[k, n])

    kernel = _tle_sqmma_all_shapes_runtime_kernel[(1, )](
        a_desc,
        b_desc,
        out,
        m,
        n,
        k,
        dtype_kind,
        input_bytes,
        num_warps=4,
        num_stages=1,
    )
    torch.musa.synchronize()

    expected = torch.matmul(a_cpu.float(), b_cpu.float())
    torch.testing.assert_close(out.cpu(), expected, atol=atol, rtol=rtol)
    intrinsic = f"llvm.musa.sqmma.{intrinsic_tag}.m{m}n{n}k{k}.mma"
    assert intrinsic in kernel.asm["llir"]


@pytest.mark.parametrize("m,n", [(16, 64), (64, 16)])
def test_mthreads_tle_sqmma_ph1_bf16_narrow_k128_runtime(monkeypatch, m, n):
    from triton.tools.tensor_descriptor import TensorDescriptor

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device is not available")

    monkeypatch.delenv("TRITON_OVERRIDE_ARCH", raising=False)
    monkeypatch.setenv("TRITON_MUSA_ARCH", "ph1")
    monkeypatch.setenv("TRITON_MUSA_ENABLE_K128_SQMMA", "1")
    monkeypatch.setattr(triton.knobs.compilation, "always_compile", True)
    _tle_sqmma_all_shapes_runtime_kernel.device_caches.clear()

    k = 128
    torch.manual_seed(4321)
    a_cpu = torch.randn((m, k), dtype=torch.float32).to(torch.bfloat16)
    b_cpu = torch.randn((k, n), dtype=torch.float32).to(torch.bfloat16)
    a = a_cpu.to("musa")
    b = b_cpu.to("musa")
    out = torch.empty((m, n), device="musa", dtype=torch.float32)
    a_desc = TensorDescriptor.from_tensor(a, block_shape=[m, k])
    b_desc = TensorDescriptor.from_tensor(b, block_shape=[k, n])

    kernel = _tle_sqmma_all_shapes_runtime_kernel[(1, )](
        a_desc,
        b_desc,
        out,
        m,
        n,
        k,
        1,
        2,
        num_warps=4,
        num_stages=1,
    )
    torch.musa.synchronize()

    expected = torch.matmul(a_cpu.float(), b_cpu.float())
    torch.testing.assert_close(out.cpu(), expected, atol=3.0e-1, rtol=1.0e-1)
    assert f"instrShape = [{m}, {n}, 128]" in kernel.asm["ttgir"]
    assert f"llvm.musa.sqmma.bfmma.m{m}n{n}k128.mma" not in kernel.asm["llir"]
    assert kernel.asm["llir"].count(f"@llvm.musa.sqmma.bfmma.m{m}n{n}k64.mma(") >= 3


def test_mthreads_tle_sqmma_macro_tile_auto_decomposition_runtime():
    import torch
    from triton.tools.tensor_descriptor import TensorDescriptor

    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device is not available")

    m, n, k = 256, 256, 64
    torch.manual_seed(5256)
    a_cpu = torch.randn((m, k), dtype=torch.float16)
    b_cpu = torch.randn((k, n), dtype=torch.float16)
    a = a_cpu.to("musa")
    b = b_cpu.to("musa")
    out = torch.empty((m, n), device="musa", dtype=torch.float32)
    a_desc = TensorDescriptor.from_tensor(a, block_shape=[m, k])
    b_desc = TensorDescriptor.from_tensor(b, block_shape=[k, n])

    kernel = _tle_sqmma_all_shapes_runtime_kernel[(1, )](
        a_desc,
        b_desc,
        out,
        m,
        n,
        k,
        0,
        2,
        num_warps=16,
        num_stages=1,
    )
    torch.musa.synchronize()

    expected = torch.matmul(a_cpu.float(), b_cpu.float())
    torch.testing.assert_close(out.cpu(), expected, atol=1.0e-1, rtol=5.0e-2)

    assert "llvm.musa.sqmma.fmma." in kernel.asm["llir"]


@triton.jit
def _sqmma_partition_dot_role(a, b, out, N: tl.constexpr):
    r = tl.arange(0, 16)
    k = tl.arange(0, 32)
    c = tl.arange(0, 64)
    sx = tle.gpu.alloc((16, 32), dtype=a.dtype.element_ty)
    sy = tle.gpu.alloc((32, 64), dtype=b.dtype.element_ty)
    for i in tl.range(0, N, num_stages=1):
        x = tl.load(a + i * 512 + r[:, None] * 32 + k[None, :])
        y = tl.load(b + i * 2048 + k[:, None] * 64 + c[None, :])
        tl.store(tle.gpu.local_ptr(sx), x)
        tl.store(tle.gpu.local_ptr(sy), y)
        x = tl.load(tle.gpu.local_ptr(sx))
        y = tl.load(tle.gpu.local_ptr(sy))
        z = tl.dot(x, y)
        tl.store(out + i * 1024 + r[:, None] * 64 + c[None, :], z)


@triton.jit
def _sqmma_partition_idle_role():
    pass


@triton.jit
def _sqmma_partition_dot_kernel(a, b, out, N: tl.constexpr, MODE: tl.constexpr):
    if MODE == 0:
        tle.gpu.warp_specialize([(_sqmma_partition_dot_role, (a, b, out, N)), (_sqmma_partition_idle_role, ())], [4],
                                [24])
    elif MODE == 1:
        tle.gpu.warp_specialize([(_sqmma_partition_idle_role, ()), (_sqmma_partition_dot_role, (a, b, out, N))], [4],
                                [24])
    elif MODE == 2:
        tle.gpu.warp_specialize([(_sqmma_partition_idle_role, ()), (_sqmma_partition_dot_role, (a, b, out, N)),
                                 (_sqmma_partition_idle_role, ())], [4, 4], [240, 168])
    else:
        _sqmma_partition_dot_role(a, b, out, N)


def test_mthreads_arch_alias_is_canonical_before_sqmma_lowering(monkeypatch):
    monkeypatch.delenv("TRITON_OVERRIDE_ARCH", raising=False)
    monkeypatch.setenv("TRITON_MUSA_ARCH", "mp_31")
    monkeypatch.setattr(triton.knobs.compilation, "always_compile", True)
    _sqmma_partition_dot_kernel.device_caches.clear()

    compiled = compile_musa(
        _sqmma_partition_dot_kernel,
        {
            "a": "*fp16",
            "b": "*fp16",
            "out": "*fp32",
            "N": "constexpr",
            "MODE": "constexpr",
        },
        {"N": 1, "MODE": 3},
        options={"num_warps": 4, "num_stages": 1},
    )
    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    # The raw alias used to reach the C++ pass, miss capability detection,
    # and leave this otherwise eligible dot on the scalar FMA fallback.
    assert 'ttg.target = "musa:31"' in ttgir, ttgir
    assert "llvm.musa.sqmma.fmma." in llir, llir


def _run_sqmma_partition_dot(mode, dtype_name, stages):
    torch.manual_seed(20260905)
    dtype = getattr(torch, dtype_name)
    n = 9
    # Independent inputs on every iteration detect stale shared operands.
    a_cpu = torch.randn((n, 16, 32)).to(dtype)
    b_cpu = torch.randn((n, 32, 64)).to(dtype)
    expected = a_cpu.double() @ b_cpu.double()
    a, b = a_cpu.to("musa"), b_cpu.to("musa")
    out = torch.empty((n, 16, 64), device="musa", dtype=torch.float32)
    compiled = _sqmma_partition_dot_kernel.warmup(a, b, out, n, mode, grid=(1, ), num_warps=4, num_stages=stages)
    llir = compiled.asm["llir"]
    intrinsic = "bfmma" if dtype_name == "bfloat16" else "fmma"
    assert f"llvm.musa.sqmma.{intrinsic}." in llir
    if mode != 3:
        # A CTA-wide rendezvous inside a static partition can deadlock.
        assert "llvm.musa.barrier0" not in llir
    for _ in range(3):
        out.fill_(float("nan"))
        compiled[(1, 1, 1)](a, b, out, n, mode)
        torch.musa.synchronize()
        torch.testing.assert_close(out.cpu().double(), expected, atol=0.002, rtol=0.002)
    print("SQMMA_PARTITION_PASS", mode, dtype_name, stages, flush=True)


@pytest.mark.parametrize("mode", [0, 1, 2, 3], ids=["default", "worker", "three_roles", "no_ws"])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
@pytest.mark.parametrize("stages", [1, 3])
def test_sqmma_partition_runtime(mode, dtype, stages):
    completed = subprocess.run(
        [sys.executable,
         str(Path(__file__).resolve()), "--partition-dot",
         str(mode), dtype,
         str(stages)], capture_output=True, text=True, timeout=120, env={**os.environ, "TRITON_ALWAYS_COMPILE": "1"})
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "SQMMA_PARTITION_PASS" in completed.stdout


_SQMMA_ALIAS_WAITS = ("ttmg.squad_dot_wait", "mtgpu.sqmma_wait")
_SQMMA_ALIAS_CASES = ("single", "multiple", "tensor_first", "duplicate", "chain", "swapped", "view")


def _sqmma_alias_fixture(wait, case, reuse=False):
    n = 64
    storage = 128 if case == "view" else n
    mem = f"!ttg.memdesc<{n}xf32, #shared, #smem, mutable>"
    base = f"!ttg.memdesc<{storage}xf32, #shared, #smem, mutable>"
    tensor = f"tensor<{n}xf32, #blocked>"
    base_tensor = f"tensor<{storage}xf32, #blocked>"
    lines = [
        f"%va = arith.constant dense<11.0> : {base_tensor}",
        f"%vb = arith.constant dense<23.0> : {base_tensor}",
        f"%vc = arith.constant dense<37.0> : {tensor}",
        f'%a = ttg.local_alloc %va {{test.alias_id = "a"}} : ({base_tensor}) -> {base}',
        f'%b = ttg.local_alloc %vb {{test.alias_id = "b"}} : ({base_tensor}) -> {base}',
    ]
    a, b = "%a", "%b"
    if case == "view":
        lines += [
            f"%av = ttg.memdesc_subslice %a [64] : {base} -> {mem}",
            f"%bv = ttg.memdesc_subslice %b [0] : {base} -> {mem}",
        ]
        a, b = "%av", "%bv"
    inputs, types = [a, b], [mem, mem]
    ai, bi = 0, 1
    if case == "single":
        inputs, types = [a], [mem]
    elif case == "tensor_first":
        inputs, types = ["%vc", a, b], [tensor, mem, mem]
        ai, bi = 1, 2
    elif case == "carrier_first":
        acc = "tensor<64x64xf32, #mma>"
        carrier = f"!mtgpu.sqmma_accumulator<{acc}>"
        lines += [
            f"%zero = arith.constant dense<0.0> : {acc}",
            f"%acc = mtgpu.pack_sqmma_accumulator %zero : {acc} -> {carrier}",
        ]
        inputs, types = ["%acc", a, b], [carrier, mem, mem]
        ai, bi = 1, 2
    elif case == "duplicate":
        inputs, types = [a, a, b], [mem, mem, mem]
        ai, bi = 0, 2
    elif case == "swapped":
        inputs, types = [b, a], [mem, mem]
        ai, bi = 1, 0
    lines += [f"%ready:{len(inputs)} = {wait} {', '.join(inputs)} : {', '.join(types)}"]
    a_ready = f"%ready#{ai}"
    b_ready = b if case == "single" else f"%ready#{bi}"
    if case == "chain":
        lines += [f"%again:2 = {wait} {b_ready}, {a_ready} : {mem}, {mem}"]
        a_ready, b_ready = "%again#1", "%again#0"
    if reuse:
        lines += [f"%la = ttg.local_load {a_ready} : {mem} -> {tensor}"]
    lines += [f'%c = ttg.local_alloc %vc {{test.alias_id = "c"}} : ({tensor}) -> {mem}']
    if not reuse:
        lines += [f"%la = ttg.local_load {a_ready} : {mem} -> {tensor}"]
    lines += [
        f"%lb = ttg.local_load {b_ready} : {mem} -> {tensor}",
        f"%lc = ttg.local_load %c : {mem} -> {tensor}",
        "%r = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #blocked>",
        "%c64 = arith.constant dense<64> : tensor<64xi32, #blocked>",
        "%c128 = arith.constant dense<128> : tensor<64xi32, #blocked>",
        "%r1 = arith.addi %r, %c64 : tensor<64xi32, #blocked>",
        "%r2 = arith.addi %r, %c128 : tensor<64xi32, #blocked>",
        "%p = tt.splat %out : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #blocked>",
    ]
    for index, value in enumerate(("%la", "%lb", "%lc")):
        offset = "%r" if index == 0 else f"%r{index}"
        lines += [
            f"%p{index} = tt.addptr %p, {offset} : tensor<64x!tt.ptr<f32>, #blocked>, tensor<64xi32, #blocked>",
            f"tt.store %p{index}, {value} : tensor<64x!tt.ptr<f32>, #blocked>",
        ]
    return """#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
#mma = #ttg.musa_sqmma<{versionMajor = 3, versionMinor = 1, warpsPerCTA = [4, 1], instrShape = [64, 64, 64]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "musa:31", "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @alias_probe(%out: !tt.ptr<f32>) {
""" + "\n".join(lines) + "\ntt.return\n}\n}\n"


def _allocate_sqmma_alias(path):
    _, backend = mthreads_backend()
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    module = ir.parse_mlir_module(str(path), context)
    pm = ir.pass_manager(context)
    # Deliberately no canonicalizer: wait forwarding itself must be understood.
    libtriton.mthreads.passes.ttgpuir.add_allocate_shared_memory(pm, 31)
    pm.run(module, "sqmma_wait_alias")
    return module.str_nodebug()


def _assert_sqmma_alias_allocation(text, case, reuse):
    buffers = {}
    for line in text.splitlines():
        tag = re.search(r'test.alias_id = "([abc])"', line)
        if not tag:
            continue
        offset = int(re.search(r"allocation.offset = (\d+) : i32", line)[1])
        elements = int(re.search(r"!ttg.memdesc<(\d+)xf32", line)[1])
        buffers[tag[1]] = (offset, offset + 4 * elements)
    assert set(buffers) == {"a", "b", "c"}, text

    def separate(x, y):
        return x[1] <= y[0] or y[1] <= x[0]

    assert separate(buffers["a"], buffers["b"]), text
    assert separate(buffers["b"], buffers["c"]), text
    if reuse:
        # A ends before C starts; B remains live. Unioning all input aliases
        # into every wait result would incorrectly keep A live with B.
        assert buffers["a"][0] <= buffers["c"][0] < buffers["c"][1] <= buffers["a"][1], text
        expected = 2 * (128 if case == "view" else 64) * 4
        assert f"ttg.shared = {expected} : i32" in text, text
    else:
        assert separate(buffers["a"], buffers["c"]), text


@pytest.mark.parametrize("wait", _SQMMA_ALIAS_WAITS)
@pytest.mark.parametrize("case", _SQMMA_ALIAS_CASES)
@pytest.mark.parametrize("reuse", [False, True], ids=["overlap", "reuse"])
def test_wait_alias_allocation(tmp_path, wait, case, reuse):
    path = tmp_path / "alias.ttgir"
    path.write_text(_sqmma_alias_fixture(wait, case, reuse))
    _assert_sqmma_alias_allocation(_allocate_sqmma_alias(path), case, reuse)


@pytest.mark.parametrize("reuse", [False, True])
def test_carrier_first_wait_alias_allocation(tmp_path, reuse):
    path = tmp_path / "carrier.ttgir"
    path.write_text(_sqmma_alias_fixture("mtgpu.sqmma_wait", "carrier_first", reuse))
    _assert_sqmma_alias_allocation(_allocate_sqmma_alias(path), "carrier_first", reuse)


def _run_sqmma_alias_runtime(path):
    compiled = triton.compile(str(path), target=musa_target(), options={"num_warps": 4, "num_stages": 1})
    assert "llvm.musa.sqmma.wait" in compiled.asm["llir"]
    out = torch.empty(3 * 64, dtype=torch.float32, device="musa")
    expected = torch.tensor([11., 23., 37.]).reshape(3, 1).expand(3, 64)
    for _ in range(3):
        out.fill_(float("nan"))
        compiled[(1, 1, 1)](out)
        torch.musa.synchronize()
        torch.testing.assert_close(out.cpu().reshape(3, 64), expected, atol=0, rtol=0)
    print("ALIAS_RUNTIME_PASS", flush=True)


@pytest.mark.parametrize("wait", _SQMMA_ALIAS_WAITS)
@pytest.mark.parametrize("case", ["multiple", "tensor_first", "chain", "swapped", "view"])
@pytest.mark.parametrize("reuse", [False, True])
def test_wait_alias_runtime(tmp_path, wait, case, reuse):
    path = tmp_path / "runtime.ttgir"
    path.write_text(_sqmma_alias_fixture(wait, case, reuse))
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--wait-alias-runtime",
         str(path)], capture_output=True, text=True, timeout=120, env={**os.environ, "TRITON_ALWAYS_COMPILE": "1"})
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "ALIAS_RUNTIME_PASS" in completed.stdout


def test_unknown_memdesc_operation_still_rejected(tmp_path):
    mem = "!ttg.memdesc<64xf32, #shared, #smem, mutable>"
    source = _sqmma_alias_fixture("ttmg.squad_dot_wait", "multiple")
    source = source.replace(f"%ready:2 = ttmg.squad_dot_wait %a, %b : {mem}, {mem}",
                            f"%ready:2 = builtin.unrealized_conversion_cast %a, %b : {mem}, {mem} to {mem}, {mem}")
    path = tmp_path / "unknown.ttgir"
    path.write_text(source)
    # The fix must not turn arbitrary descriptor-producing operations into
    # guessed aliases. Isolate the intentionally failing compiler invocation.
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--wait-alias-allocate",
         str(path)], capture_output=True, text=True, timeout=120)
    assert completed.returncode != 0
    assert "unknown operation creating memory descriptor" in completed.stderr


# SQMMA must recover shared allocations captured by an isolated WS worker.


@triton.jit
def _sqmma_capture_marker(markers, ROLE: tl.constexpr):
    tl.store(markers + tl.program_id(0) * 2 + ROLE, ROLE + 31)


@triton.jit
def _sqmma_capture_consumer(a, b, out, sa, sb, ready, N: tl.constexpr, K: tl.constexpr, TRANS_B: tl.constexpr):
    pid = tl.program_id(0)
    m = tl.arange(0, 64)[:, None]
    k = tl.arange(0, K)[None, :]
    av = tl.load(a + pid * 64 * K + m * K + k)
    if TRANS_B:
        bv = tl.load(b + pid * N * K + tl.arange(0, N)[:, None] * K + k)
    else:
        bv = tl.load(b + pid * N * K + tl.arange(0, K)[:, None] * N + tl.arange(0, N)[None, :])
    tl.store(tle.gpu.local_ptr(sa), av)
    tl.store(tle.gpu.local_ptr(sb), bv)
    tle.gpu.barrier_arrive(ready, phaseIdx=0)
    tle.gpu.barrier_wait(ready, phaseIdx=0)
    acc = tle.gpu.wgmma(sa, sb, tl.zeros((64, N), tl.float32), trans_b=TRANS_B)
    acc = tle.gpu.wgmma_wait(0, acc)
    tl.store(out + pid * 64 * N + m * N + tl.arange(0, N)[None, :], acc)


@triton.jit
def _captured_sqmma(a, b, out, markers, N: tl.constexpr, K: tl.constexpr, TRANS_B: tl.constexpr):
    sa = tle.gpu.alloc((64, K), tl.bfloat16)
    sb = tle.gpu.alloc((N, K) if TRANS_B else (K, N), tl.bfloat16)
    ready = tle.gpu.alloc_barrier(arrive_count=8)
    tle.gpu.warp_specialize(
        [(_sqmma_capture_marker, (markers, 0)), (_sqmma_capture_consumer, (a, b, out, sa, sb, ready, N, K, TRANS_B)),
         (_sqmma_capture_marker, (markers, 1))],
        worker_num_warps=[8, 4],
        worker_num_regs=[128, 32],
    )


@pytest.mark.parametrize('n,k,trans_b', [(64, 256, True), (128, 64, False)], ids=['qk', 'pv'])
def test_sqmma_worker_capture_compile(n, k, trans_b):
    signature = {
        'a': '*bf16', 'b': '*bf16', 'out': '*fp32', 'markers': '*i32', 'N': 'constexpr', 'K': 'constexpr', 'TRANS_B':
        'constexpr'
    }
    source = ASTSource(_captured_sqmma, signature, constexprs={'N': n, 'K': k, 'TRANS_B': trans_b})
    compiled = triton.compile(source, target=musa_target(), options={'num_warps': 8, 'num_stages': 1})
    assert compiled.metadata.num_warps == 20
    assert 'llvm.musa.sqmma.bfmma.' in compiled.asm['llir']
    assert 'llvm.musa.barrier0' not in compiled.asm['llir']
    assert 'alloca ' not in compiled.asm['llir'], 'phase state must remain promotable at entry'


@pytest.mark.skipif(not hasattr(torch, 'musa') or not torch.musa.is_available(), reason='MUSA device required')
@pytest.mark.parametrize('n,k,trans_b', [(64, 256, True), (128, 64, False)], ids=['qk', 'pv'])
def test_sqmma_worker_capture_runtime(n, k, trans_b):
    torch.manual_seed(31)
    ctas = 3
    a_cpu = torch.randint(-8, 9, (ctas, 64, k)).float().div(8).to(torch.bfloat16)
    b_cpu = torch.randint(-8, 9, (ctas, n, k) if trans_b else (ctas, k, n)).float().div(8).to(torch.bfloat16)
    expected = a_cpu.float() @ (b_cpu.float().transpose(-1, -2) if trans_b else b_cpu.float())
    a, b = a_cpu.to('musa'), b_cpu.to('musa')
    out = torch.empty((ctas, 64, n), dtype=torch.float32, device='musa')
    markers = torch.empty((ctas, 2), dtype=torch.int32, device='musa')
    for _ in range(3):
        out.fill_(float('nan'))
        markers.fill_(-1)
        _captured_sqmma[(ctas, )](a, b, out, markers, n, k, trans_b, num_warps=8, num_stages=1)
        torch.musa.synchronize()
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(markers.cpu(),
                                   torch.tensor([31, 32], dtype=torch.int32).expand(ctas, 2), rtol=0, atol=0)


# Explicit SQMMA accumulators may use a different instruction layout.


@triton.jit
def _sqmma_accumulator_layout_kernel(a, b, c, out, ACC: tl.constexpr):
    pid = tl.program_id(0)
    sa = tle.gpu.alloc((64, 64), tl.bfloat16)
    sb = tle.gpu.alloc((64, 128), tl.bfloat16)
    COPY: tl.constexpr = tle.gpu.BlockEncoding([1, 4], [4, 8], [8, 1], [1, 0])
    ax = tle.gpu.set_layout(tl.arange(0, 4096).reshape(64, 64), COPY)
    bx = tle.gpu.set_layout((tl.arange(8192, 16384) - 8192).reshape(64, 128), COPY)
    tl.store(tle.gpu.set_layout(tle.gpu.local_ptr(sa), COPY), tl.load(a + pid * 4096 + ax))
    tl.store(tle.gpu.set_layout(tle.gpu.local_ptr(sb), COPY), tl.load(b + pid * 8192 + bx))
    cr = tl.arange(1024, 1088) - 1024
    cn = tl.arange(2048, 2176) - 2048
    acc = tle.gpu.set_layout(tl.load(c + pid * 8192 + cr[:, None] * 128 + cn[None, :]), ACC)
    value = tle.gpu.wgmma(sa, sb, acc)
    value = tle.gpu.wgmma_wait(0, value)
    rr = tl.arange(4096, 4160) - 4096
    rc = tl.arange(8192, 8320) - 8192
    tl.store(out + pid * 8192 + rr[:, None] * 128 + rc[None, :], value)


def _sqmma_accumulator_encoding(n):
    return tle.gpu.mthreads.MusaSqmmaEncoding([3, 1], [8, 1], [32, n, 64])


@pytest.mark.parametrize('input_n', [64, 128])
def test_sqmma_accumulator_layout_compile(input_n):
    signature = {'a': '*bf16', 'b': '*bf16', 'c': '*fp32', 'out': '*fp32', 'ACC': 'constexpr'}
    source = ASTSource(_sqmma_accumulator_layout_kernel, signature,
                       constexprs={'ACC': _sqmma_accumulator_encoding(input_n)})
    compiled = triton.compile(source, target=musa_target(), options={'num_warps': 8, 'num_stages': 1})
    assert 'llvm.musa.sqmma.bfmma.m32n128k64.mma' in compiled.asm['llir']


@pytest.mark.skipif(not hasattr(torch, 'musa') or not torch.musa.is_available(), reason='MUSA required')
@pytest.mark.parametrize('input_n', [64, 128])
def test_sqmma_accumulator_layout_runtime(input_n):
    torch.manual_seed(219)
    a_cpu = torch.randint(-8, 9, (3, 64, 64)).float().div(8).to(torch.bfloat16)
    b_cpu = torch.randint(-8, 9, (3, 64, 128)).float().div(8).to(torch.bfloat16)
    c_cpu = torch.randint(-64, 65, (3, 64, 128)).float().div(64)
    expected = a_cpu.float() @ b_cpu.float() + c_cpu
    a, b, c = (x.to('musa') for x in (a_cpu, b_cpu, c_cpu))
    out = torch.empty_like(c)
    for _ in range(3):
        out.fill_(float('nan'))
        _sqmma_accumulator_layout_kernel[(3, )](a, b, c, out, _sqmma_accumulator_encoding(input_n), num_warps=8,
                                                num_stages=1)
        torch.musa.synchronize()
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--partition-dot":
        _run_sqmma_partition_dot(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    elif len(sys.argv) > 1 and sys.argv[1] == "--wait-alias-runtime":
        _run_sqmma_alias_runtime(Path(sys.argv[2]))
    elif len(sys.argv) > 1 and sys.argv[1] == "--wait-alias-allocate":
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        print(_allocate_sqmma_alias(Path(sys.argv[2])))
    else:
        raise SystemExit("Use pytest to run SQMMA tests.")
