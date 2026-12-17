# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
import pytest
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.backends.ascend.utils import is_ascend_910b_arch


@triton.jit(do_not_specialize=["runtime_stride"])
def _int8_dot(A, B, Init, Y, runtime_stride, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, ROW: tl.constexpr,
              COL: tl.constexpr, BLOCK_PTR: tl.constexpr, LOAD_ACC: tl.constexpr, ACC_N: tl.constexpr,
              TILE_N: tl.constexpr = 32):
    m, n = tl.program_id(0) * 16, tl.program_id(1) * TILE_N
    ap = tl.make_block_ptr(A, (M, K), (K, 1), (m, 0), (16, 64), (1, 0))
    bp = tl.make_block_ptr(B, (K, N), (N, 1), (0, n), (64, TILE_N), (1, 0))
    if LOAD_ACC and ACC_N == 0:
        acc = tl.load(Init)
    elif LOAD_ACC:
        indices = tl.arange(0, 16)[:, None] * ACC_N + tl.arange(0, ACC_N)[None, :]
        acc = tl.load(Init + indices)
    else:
        acc = tl.full((16, ACC_N), 0, tl.int32)
    for _ in range(tl.cdiv(K, 64)):
        a = tl.load(ap, boundary_check=(0, 1), padding_option="zero")
        b = tl.load(bp, boundary_check=(0, 1), padding_option="zero")
        if LOAD_ACC:
            acc = tl.dot(a, b, acc)
        else:
            acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        ap = tl.advance(ap, (0, 64))
        bp = tl.advance(bp, (64, 0))
    step = runtime_stride if COL == 0 else COL
    if BLOCK_PTR:
        yp = tl.make_block_ptr(Y, (M, N), (ROW, step), (m, n), (16, TILE_N), (1, 0))
        tl.store(yp, acc, boundary_check=(0, 1))
    else:
        i, j = m + tl.arange(0, 16), n + tl.arange(0, TILE_N)
        tl.store(Y + i[:, None] * ROW + j[None, :] * step, acc, (i[:, None] < M) & (j[None, :] < N))


@pytest.mark.parametrize("step,static,block_ptr,load_acc", [
    (1, True, True, True),
    (2, True, True, False),
    (2, True, False, False),
    (3, False, True, False),
    (1, False, True, False),
    (1, False, False, False),
])
def test_int8_dot_store(step, static, block_ptr, load_acc):
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B INT8 dot lowering")
    # Adjacent programs update disjoint words of shared GM cache lines.
    m, n, k = 129, 257, 129
    rng = torch.Generator().manual_seed(1805)
    a = torch.randint(-128, 128, (m, k), dtype=torch.int8, generator=rng)
    b = torch.randint(-128, 128, (k, n), dtype=torch.int8, generator=rng)
    tile_n = 32 if static else 64
    init = torch.arange(16 * tile_n, dtype=torch.int32).reshape(16, tile_n) - 23
    ref = a.long() @ b.long()
    if load_acc:
        ref += init.repeat(triton.cdiv(m, 16), triton.cdiv(n, tile_n))[:m, :n]
    row = n * step + 7
    expected = torch.full((64 + row * m + 64, ), -123456789, dtype=torch.int32)
    actual = expected.npu()
    expected.as_strided((m, n), (row, step), 64).copy_(ref)
    _int8_dot[(triton.cdiv(m, 16), triton.cdiv(n, tile_n))](a.npu(), b.npu(), init.npu(), actual[64:], step, m, n, k,
                                                            row, step if static else 0, block_ptr, load_acc, tile_n,
                                                            tile_n, num_warps=1)
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("acc_dtype,acc_n,diagnostic", [
    (torch.float32, 32, "expected accumulator dtype int32, got fp32"),
    (torch.int32, 16, "expected accumulator shape"),
    (torch.int32, 0, "expected accumulator shape"),
])
def test_int8_dot_invalid_accumulator(acc_dtype, acc_n, diagnostic):
    a = torch.empty((16, 64), dtype=torch.int8, device="npu")
    b = torch.empty((64, 32), dtype=torch.int8, device="npu")
    init = torch.empty((16, max(acc_n, 1)), dtype=acc_dtype, device="npu")
    y = torch.empty((16, 32), dtype=torch.int32, device="npu")
    with pytest.raises(triton.CompilationError) as exc:
        _int8_dot.warmup(a, b, init, y, 1, 16, 32, 64, 32, 1, True, True, acc_n, grid=(1, 1), num_warps=1)
    assert diagnostic in str(exc.value.__cause__)


def test_int8_dot_bf16_output():
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B signed INT32 conversion")
    # 1044 * 127**2 + 32 * 127 + 13 is one above a BF16 midpoint.
    m, n, k = 16, 32, 1088
    a = torch.zeros((m, k), dtype=torch.int8)
    b = torch.zeros((k, n), dtype=torch.int8)
    a[:, :1045], a[:, 1045] = 127, 1
    b[:1044], b[1044], b[1045] = 127, 32, 13
    b[:, 1::2].neg_()
    y = torch.empty((m, n), dtype=torch.bfloat16, device="npu")
    _int8_dot[(1, 1)](a.npu(), b.npu(), None, y, 1, m, n, k, n, 1, False, False, n, num_warps=1)
    ref = torch.tensor([16908288, -16908288], dtype=torch.int32).repeat(m, n // 2)
    assert torch.equal(y.cpu().int(), ref)


def test_int8_dot_accumulation_boundary():
    if not is_ascend_910b_arch(triton.runtime.driver.active.get_current_target().arch):
        pytest.skip("910B INT32 accumulation boundary")
    # Even columns sum to 2**31. Odd columns are 128 below that limit.
    # Observe the Cube loop and a reloaded accumulator separately.
    k = 1 << 17
    a = torch.full((16, k), -128, dtype=torch.int8)
    b = torch.full((k, 16), -128, dtype=torch.int8)
    b[0, 1::2] = -127

    def run(x, w, init=None):
        out = torch.empty((16, 16), dtype=torch.int32, device="npu")
        _int8_dot[(1, 1)](x.contiguous().npu(), w.contiguous().npu(), init, out, 1, 16, 16, x.shape[1], 16, 1, True,
                          init is not None, 16, 16, num_warps=1, multibuffer=False)
        return out

    single = run(a, b).cpu()
    partial = run(a[:, :-64], b[:-64])
    split = run(a[:, -64:], b[-64:], partial).cpu()
    exact = a.long() @ b.long()
    assert torch.equal(partial.cpu().long(), exact - 64 * 128 * 128)
    assert torch.equal(single.long(), exact.clamp(max=2**31 - 1))
    assert torch.equal(split, exact.int())
