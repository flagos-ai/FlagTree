# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
from pathlib import Path

import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.experimental.tle as tle
import triton.language as tl
from triton.backends.ascend.utils import is_ascend_910b_arch
from triton.experimental.tle.language import raw
from triton.experimental.tle.raw import dialect


@triton.jit
def _two_tiles(A, B, C, TRANSPOSE: tl.constexpr, N: tl.constexpr, K: tl.constexpr, ACC: tl.constexpr):
    rows = tl.arange(0, 32)
    cols = tl.arange(0, N)
    ks = tl.arange(0, K)
    acc = tl.full((32, N), 7, ACC)
    for tile in tl.static_range(2):
        k = tile * K + ks
        a = tl.load(A + rows[:, None] * (2 * K) + k[None, :])
        if TRANSPOSE:
            b = tl.load(B + cols[:, None] * (2 * K) + k[None, :])
        else:
            b = tl.load(B + k[:, None] * N + cols[None, :])
        acc = tle.dsa.ascend.mmad_l1(a, b, acc, init=tile == 0, transpose_b=TRANSPOSE)
    tl.store(C + rows[:, None] * N + cols[None, :], acc)


@pytest.mark.parametrize("dtype", [torch.int8, torch.bfloat16])
@pytest.mark.parametrize("transpose", [False, True])
def test_two_tile_mmad_l1(dtype, transpose):
    gen = torch.Generator().manual_seed(42)
    a = torch.randint(-6, 7, (32, 256), generator=gen).to(dtype)
    b = torch.randint(-6, 7, (256, 64), generator=gen).to(dtype)
    if dtype == torch.bfloat16:
        a *= 0.25
        b *= 0.125
    acc_dtype = torch.int32 if dtype == torch.int8 else torch.float32
    guard = torch.full((32 * 64 + 32, ), -12345, dtype=acc_dtype, device="npu")
    k = _two_tiles[(1, )](a.npu(), (b.T if transpose else b).contiguous().npu(), guard[16:-16], transpose, 64, 128,
                          tl.int32 if dtype == torch.int8 else tl.float32, num_warps=1)
    assert k.metadata.mix_mode in ("mix", "aic")
    assert "hivm.hir.mmadL1" in k.asm["ttadapter"]
    assert "hivm.hir.custom" not in k.asm["ttadapter"]
    result = guard.cpu()
    assert torch.equal(result[16:-16].reshape(32, 64), (a.double() @ b.double()).to(acc_dtype))
    assert torch.all(result[:16] == -12345) and torch.all(result[-16:] == -12345)


@pytest.mark.parametrize("dtype,acc_type,error", [
    (torch.float32, tl.float32, "matching signed INT8 or BF16"),
    (torch.int8, tl.float32, "accumulator"),
])
def test_mmad_l1_invalid_types(dtype, acc_type, error):
    from triton.compiler.errors import CompilationError
    with pytest.raises(CompilationError, match=error):
        _two_tiles.warmup(dtype, dtype, torch.float32, False, 64, 128, acc_type, grid=(1, ), num_warps=1)


# Test the native multiply against caller-managed load/store fixtures using
# the CANN source-JIT entry, with no extra installed Cube primitives.
@dialect(name="cann", file="./mmad_l1_store.cpp", extern_func_name="load_int8_nz_tile",
         pipeline={"core": "cube", "pipe": "PIPE_MTE2"},
         includes=[Path(__file__).resolve().parents[2] / "AscendNPU-IR/bishengir/lib/Template/include"])
def _load_nz(*args, **kwargs):
    ...


@dialect(name="cann", file="./mmad_l1_store.cpp", extern_func_name="store_int32_tile",
         pipeline={"core": "cube", "pipe": "PIPE_FIX"},
         includes=[Path(__file__).resolve().parents[2] / "AscendNPU-IR/bishengir/lib/Template/include"])
def _store_nz(*args, **kwargs):
    ...


@triton.jit
def _packed_mmad(A, B, C):
    src_a = tl.make_block_ptr(A, (32, 64), (64, 1), (0, 0), (32, 64), (1, 0))
    src_b = tl.make_block_ptr(B, (32, 64), (64, 1), (0, 0), (32, 64), (1, 0))
    dst = tl.make_block_ptr(C, (32, 32), (32, 1), (0, 0), (32, 32), (1, 0))
    a_buf = tle.dsa.alloc([2, 2, 16, 32], tl.int8, tle.dsa.ascend.L1)
    b_buf = tle.dsa.alloc([2, 2, 16, 32], tl.int8, tle.dsa.ascend.L1)
    a = raw.call(_load_nz, [src_a, tle.dsa.to_tensor(a_buf, writable=True)], output_indices=[1])
    b = raw.call(_load_nz, [src_b, tle.dsa.to_tensor(b_buf, writable=True)], output_indices=[1])
    buf = tle.dsa.alloc([2, 2, 16, 16], tl.int32, tle.dsa.ascend.L0C)
    acc = tle.dsa.to_tensor(buf, writable=True)
    acc = tle.dsa.ascend.mmad_l1(a, b, acc, transpose_b=True, keep_l0c=True)
    acc = tle.dsa.ascend.mmad_l1(a, b, acc, init=False, transpose_b=True, keep_l0c=True)
    raw.call(_store_nz, [dst, acc], output_indices=[])


def test_mmad_l1_packed_int8_keep_l0c():
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B/910C caller-managed L0C writeback")
    gen = torch.Generator().manual_seed(1805)
    a = torch.randint(-128, 128, (32, 64), dtype=torch.int8, generator=gen)
    b = torch.randint(-128, 128, (32, 64), dtype=torch.int8, generator=gen)
    guard = torch.full((32 * 32 + 32, ), -123456789, device="npu", dtype=torch.int32)
    args = (a.npu(), b.npu(), guard[16:-16])
    options = dict(enable_legacy_insert_load_store_for_mix_cv=True, num_warps=1)
    kernel = _packed_mmad.warmup(*args, grid=(1, ), **options)
    assert kernel.metadata.mix_mode in ("mix", "aic")
    ir = kernel.asm["ttadapter"]
    assert ir.count("hivm.hir.mmadL1") == 2
    assert ir.count("already_set_real_mkn") == 2
    assert ir.count("fixpipe_for_result_already_inserted = true") == 2
    assert "store_int32_tile" in ir
    _packed_mmad[(1, )](*args, **options)
    expected = 2 * (a.long() @ b.long().T)
    result = guard.cpu()
    assert torch.equal(result[16:-16].view(32, 32), expected.int())
    assert torch.all(result[:16] == -123456789) and torch.all(result[-16:] == -123456789)
