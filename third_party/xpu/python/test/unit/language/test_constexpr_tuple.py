import pytest
import torch

import triton
import triton.language as tl
from triton._filecheck import run_parser
from triton.backends.compiler import GPUTarget
from triton.compiler.errors import CompilationError


def test_mixed_tuple_argument(device):

    @triton.jit
    def kernel(out_ptr, values):
        tl.static_assert(values[1].type == tl.constexpr_type(3))
        tl.store(out_ptr, tl.load(values[0]) + values[1])

    x = torch.tensor([8], dtype=torch.int32, device=device)
    out = torch.empty_like(x)
    kernel[(1, )](out, (x, tl.constexpr(3)))
    assert out.item() == 11


def test_nested_constexpr_tuple_unpack(device):

    @triton.jit
    def kernel(out_ptr, shape: tl.constexpr):
        d0: tl.constexpr
        d1: tl.constexpr
        d2: tl.constexpr
        (d0, d1), d2 = shape
        x = tl.full((d0, d1), d0 * 100 + d1 * 10 + d2, dtype=tl.int32)
        x = tl.reshape(x, (shape[0][0] * shape[0][1], ))
        tl.store(out_ptr + tl.arange(0, d0 * d1), x)

    out = torch.zeros(32, dtype=torch.int32, device=device)
    kernel[(1, )](out, shape=((8, 4), 2))
    torch.testing.assert_close(out.cpu(), torch.full((32, ), 842, dtype=torch.int32))


def test_tuple_assignment_and_comprehension():

    @triton.jit
    def kernel():
        y: tl.constexpr
        x, y = 0, 0
        tl.static_assert(x.dtype == tl.int32)
        tl.static_assert(y.type == tl.constexpr_type(0))
        vals: tl.constexpr = [a + b for a, b in ((1, 2), (3, 4)) if a > 1]
        tl.static_assert(len(vals) == 1)
        tl.static_assert(vals[0] == 7)

    run_parser(kernel, target=GPUTarget("xpu", 3, 1))


def test_nested_tuple_assignment_mismatch():

    @triton.jit
    def kernel():
        a, (b, c) = 1, (2, 3, 4)  # noqa: F841

    with pytest.raises(CompilationError, match="too many values to unpack"):
        run_parser(kernel, target=GPUTarget("xpu", 3, 1))
