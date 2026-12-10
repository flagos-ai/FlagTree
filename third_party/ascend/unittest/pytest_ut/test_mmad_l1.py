# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.experimental.tle as tle
import triton.language as tl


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
