import subprocess
from pathlib import Path

import pytest
import torch

import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton._flagtree_backend import FLAGTREE_BACKEND
from triton.experimental.tle import get_supported_primitives

from python.build_helpers import get_cmake_dir

pytestmark = pytest.mark.skipif(FLAGTREE_BACKEND != "hcu", reason="requires the FlagTree HCU backend")


@triton.jit
def _set_layout_kernel(src, dst, BLOCK: tl.constexpr, LAYOUT: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    values = tle.gpu.set_layout(tl.load(src + offsets), LAYOUT)
    tl.store(tle.gpu.set_layout(dst + offsets, LAYOUT), values)


def test_set_layout_lowers_with_hard_layout():
    target = triton.runtime.driver.active.get_current_target()
    block = target.warp_size * 4
    layout = tle.gpu.BlockEncoding([2], [target.warp_size], [2], [0])
    source = triton.compiler.ASTSource(
        fn=_set_layout_kernel,
        signature={
            "src": "*fp32",
            "dst": "*fp32",
            "BLOCK": "constexpr",
            "LAYOUT": "constexpr",
        },
        constexprs={"BLOCK": block, "LAYOUT": layout},
    )

    compiled = triton.compile(source, target=target, options={"num_warps": 2})
    assert "gpu.set_layout" in compiled.asm["ttir"]
    assert "gpu.set_layout" not in compiled.asm["ttgir"]
    assert "tle.explicit" in compiled.asm["ttgir"]
    assert "gpu.set_layout" not in compiled.asm["llir"]
    assert "gpu.set_layout" in get_supported_primitives()


@pytest.mark.parametrize("arch", ["gfx938", "gfx936"])
def test_tle_set_layout_isolation_mlir(arch):
    triton_opt = get_cmake_dir() / "third_party/hcu/bin/triton-opt"
    test = Path(__file__).resolve().parents[4] / "test/Conversion/tle_set_layout_isolation.mlir"
    filecheck = Path(triton.__file__).parent / "FileCheck"
    if not triton_opt.is_file():
        pytest.fail(f"Missing triton-opt at {triton_opt}")
    if not filecheck.is_file():
        pytest.fail(f"Missing bundled FileCheck at {filecheck}")
    output = subprocess.check_output([
        triton_opt, test, "-split-input-file",
        f"--convert-triton-to-tritongpu=target=hip:{arch} num-warps=4 threads-per-warp=64", "-verify-each"
    ])
    subprocess.run([filecheck, "--enable-var-scope", test], input=output, check=True)


@triton.jit
def _dot_with_set_layout_kernel(a_ptr, b_ptr, c_ptr, idx_out_ptr, LAYOUT: tl.constexpr):
    offs_m = tl.arange(0, 32)
    offs_n = tl.arange(0, 32)
    offs_k = tl.arange(0, 32)
    a = tl.load(a_ptr + offs_m[:, None] * 32 + offs_k[None, :])
    b = tl.load(b_ptr + offs_k[:, None] * 32 + offs_n[None, :])
    c = tl.dot(a, b)
    tl.store(c_ptr + offs_m[:, None] * 32 + offs_n[None, :], c)
    # Coexist with an explicit layout hint on an independent 1D index tensor.
    idx = tle.gpu.set_layout(tl.arange(0, 64), LAYOUT)
    tl.store(idx_out_ptr + idx, idx + 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an HCU GPU")
def test_hcu_set_layout_coexists_with_tl_dot():
    a = torch.randn((32, 32), device="cuda", dtype=torch.float16)
    b = torch.randn((32, 32), device="cuda", dtype=torch.float16)
    c = torch.empty((32, 32), device="cuda", dtype=torch.float32)
    idx_out = torch.empty((64, ), device="cuda", dtype=torch.int32)
    warp_size = triton.runtime.driver.active.get_current_target().warp_size
    layout = tle.gpu.BlockEncoding([1], [warp_size], [4], [0])
    _dot_with_set_layout_kernel[(1, )](a, b, c, idx_out, layout, num_warps=4)
    torch.testing.assert_close(c, a.float() @ b.float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(idx_out, torch.arange(64, device="cuda", dtype=torch.int32) + 3)


@triton.jit
def _transpose_and_reshape_layout_kernel(src_ptr, trans_out_ptr, reshape_out_ptr, MATRIX: tl.constexpr,
                                         FLAT: tl.constexpr, DST: tl.constexpr):
    r = tl.arange(0, 16)[:, None]
    c = tl.arange(0, 16)[None, :]
    mat = tle.gpu.set_layout(tl.load(src_ptr + r * 16 + c), MATRIX)
    tr = tle.gpu.set_layout(tl.trans(mat), DST)
    tl.store(trans_out_ptr + r * 16 + c, tr)

    flat = tle.gpu.set_layout(tl.load(src_ptr + tl.arange(0, 256)), FLAT)
    rs = tle.gpu.set_layout(tl.reshape(flat, (16, 16)), DST)
    tl.store(reshape_out_ptr + r * 16 + c, rs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an HCU GPU")
def test_hcu_set_layout_transpose_and_reshape():
    src = torch.arange(256, device="cuda", dtype=torch.int32).reshape(16, 16)
    trans_out = torch.empty_like(src)
    reshape_out = torch.empty_like(src)
    warp_size = triton.runtime.driver.active.get_current_target().warp_size
    matrix = tle.gpu.BlockEncoding([1, 4], [4, warp_size // 4], [4, 1], [1, 0])
    flat = tle.gpu.BlockEncoding([1], [warp_size], [4], [0])
    dst = tle.gpu.BlockEncoding([1, 2], [8, warp_size // 8], [4, 1], [1, 0])
    _transpose_and_reshape_layout_kernel[(1, )](src, trans_out, reshape_out, matrix, flat, dst, num_warps=4)
    torch.testing.assert_close(trans_out, src.t().contiguous())
    torch.testing.assert_close(reshape_out, src)


@triton.jit
def _set_layout_masked_load_store_kernel(src, dst, n, BLOCK: tl.constexpr, LAYOUT: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(src + offs, mask=mask, other=0.0)
    y = tle.gpu.set_layout(x, LAYOUT)
    tl.store(dst + offs, y, mask=mask)


def test_set_layout_memory_operands_rematerialize_without_lds():
    target = triton.runtime.driver.active.get_current_target()
    block = target.warp_size * 4 * 16
    layout = tle.gpu.BlockEncoding([16], [target.warp_size], [4], [0])
    source = triton.compiler.ASTSource(
        fn=_set_layout_masked_load_store_kernel,
        signature={
            "src": "*fp16",
            "dst": "*fp16",
            "n": "i32",
            "BLOCK": "constexpr",
            "LAYOUT": "constexpr",
        },
        constexprs={"BLOCK": block, "LAYOUT": layout},
    )
    compiled = triton.compile(source, target=target, options={"num_warps": 4})
    assert "sizePerThread = [16]" in compiled.asm["ttgir"]
    assert "ttg.convert_layout" not in compiled.asm["ttgir"]
    assert compiled.metadata.shared == 0


@triton.jit
def _set_layout_impure_asm_kernel(src, dst_a, dst_b, BLOCK: tl.constexpr, LAYOUT: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    impure = tl.inline_asm_elementwise(
        "v_mov_b32 $0, $1",
        "=v,v",
        args=[offs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    tl.store(dst_a + offs, impure)
    x = tl.load(src + offs, mask=impure >= 0, other=0.0)
    y = tle.gpu.set_layout(x, LAYOUT)
    tl.store(dst_b + offs, y, mask=impure >= 0)


def test_set_layout_does_not_rematerialize_write_effect_op():
    target = triton.runtime.driver.active.get_current_target()
    block = target.warp_size * 4 * 16
    layout = tle.gpu.BlockEncoding([16], [target.warp_size], [4], [0])
    source = triton.compiler.ASTSource(
        fn=_set_layout_impure_asm_kernel,
        signature={
            "src": "*fp16",
            "dst_a": "*i32",
            "dst_b": "*fp16",
            "BLOCK": "constexpr",
            "LAYOUT": "constexpr",
        },
        constexprs={"BLOCK": block, "LAYOUT": layout},
    )
    compiled = triton.compile(source, target=target, options={"num_warps": 4})
    assert compiled.asm["ttgir"].count("tt.elementwise_inline_asm") == 1


@triton.jit
def _dot_and_scan_explicit_result_kernel(a_ptr, b_ptr, dot_out_ptr, scan_in_ptr, scan_out_ptr, DOT_OUT: tl.constexpr,
                                         SCAN_OUT: tl.constexpr):
    offs_m = tl.arange(0, 64)
    offs_n = tl.arange(0, 16)
    offs_k = tl.arange(0, 64)
    a = tl.load(a_ptr + offs_m[:, None] * 64 + offs_k[None, :])
    b = tl.load(b_ptr + offs_k[:, None] * 16 + offs_n[None, :])
    d = tle.gpu.set_layout(tl.dot(a, b), DOT_OUT)
    tl.store(dot_out_ptr + offs_m[:, None] * 16 + offs_n[None, :], d)

    vals = tl.load(scan_in_ptr + offs_m[:, None] * 16 + offs_n[None, :])
    prefix = tle.gpu.set_layout(tl.cumsum(vals, axis=0), SCAN_OUT)
    tl.store(scan_out_ptr + offs_m[:, None] * 16 + offs_n[None, :], prefix)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an HCU GPU")
def test_hcu_set_layout_dot_result_and_scan():
    a = torch.randn((64, 64), device="cuda", dtype=torch.float16)
    b = torch.randn((64, 16), device="cuda", dtype=torch.float16)
    dot_out = torch.empty((64, 16), device="cuda", dtype=torch.float32)
    scan_in = torch.arange(64 * 16, device="cuda", dtype=torch.float32).reshape(64, 16)
    scan_out = torch.empty_like(scan_in)
    warp_size = triton.runtime.driver.active.get_current_target().warp_size
    dot_layout = tle.gpu.BlockEncoding([1, 4], [warp_size // 4, 4], [4, 1], [0, 1])
    scan_layout = tle.gpu.BlockEncoding([1, 2], [warp_size // 8, 8], [4, 1], [0, 1])
    _dot_and_scan_explicit_result_kernel[(1, )](a, b, dot_out, scan_in, scan_out, dot_layout, scan_layout, num_warps=4)
    torch.testing.assert_close(dot_out, a.float() @ b.float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(scan_out, torch.cumsum(scan_in, dim=0))
