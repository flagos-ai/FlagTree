# Copyright (c) 2026 Iluvatar CoreX. All rights reserved.
"""Runtime checks for packed fp16/bf16 add/sub/mul on Iluvatar.

Lower fp16/bf16 add/sub/mul as scalar LLVM half ops and verify IXCC emits
ml_pk_* instructions instead of the bf16 f32 expand path.
"""

import re

import pytest
import torch
import triton
import triton.language as tl

N = 4096
BLOCK = 1024


@triton.jit
def binary_kernel(x_ptr, y_ptr, o_ptr, n_elements, BLOCK: tl.constexpr, OP: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    if OP == 0:
        out = x + y
    elif OP == 1:
        out = x - y
    else:
        out = x * y
    tl.store(o_ptr + offs, out, mask=mask)


def _ref(op: str, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if op == "add":
        return x + y
    if op == "sub":
        return x - y
    return x * y


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("op", ["add", "sub", "mul"])
def test_iluvatar_packed_half_elementwise(dtype, op, device):
    torch.manual_seed(0)
    x = (torch.randn(N, device=device, dtype=torch.float32) / 4).to(dtype)
    y = (torch.randn(N, device=device, dtype=torch.float32) / 4).to(dtype)
    out = torch.empty_like(x)
    compiled = binary_kernel[(triton.cdiv(N, BLOCK), )](
        x,
        y,
        out,
        N,
        BLOCK=BLOCK,
        OP={"add": 0, "sub": 1, "mul": 2}[op],
        num_warps=4,
        num_stages=1,
    )
    torch.testing.assert_close(out, _ref(op, x, y), equal_nan=True, rtol=0, atol=0)

    suffix = "f16" if dtype == torch.float16 else "bf16"
    packed = f"ml_pk_{op}_{suffix}"
    asm = compiled.asm.get("asm", "") or ""
    assert re.search(rf"\b{packed}\b", asm), f"missing packed instruction {packed}"
    if op in {"add", "sub"}:
        assert not re.search(rf"\bml_{op}_f32\b", asm), f"{dtype} {op} still uses scalar f32 ALU"
    if dtype == torch.bfloat16 and op in {"add", "sub"}:
        assert "ml_cvt_bf16x2_f32x2" not in asm
        assert "ml_cvt_f32_bf16" not in asm
