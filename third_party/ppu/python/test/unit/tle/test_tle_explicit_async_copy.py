import re

import pytest
import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton import _common_ir


@triton.jit
def _copy_groups(src, dst, block: tl.constexpr, mixed: tl.constexpr):
    idx = tl.arange(0, block)
    first = tle.gpu.alloc([block], dtype=tl.float32, nv_mma_shared_layout=False)
    second = tle.gpu.alloc([block], dtype=tl.float32, nv_mma_shared_layout=False)
    tle.gpu.copy(src + idx, first, [block], is_async=True)
    if mixed:
        scratch = tle.gpu.alloc([block], dtype=tl.float32, nv_mma_shared_layout=False)
        tle.gpu.copy(src + 2 * block + idx, scratch, [block])
        tle.gpu.copy(scratch, dst + 2 * block + idx, [block])
    tle.gpu.async_commit_group()
    tle.gpu.copy(src + block + idx, second, [block], is_async=True)
    tle.gpu.async_commit_group()
    tle.gpu.async_wait_group(1)
    tle.gpu.copy(first, dst + idx, [block])
    tle.gpu.async_wait_group(0)
    tle.gpu.copy(second, dst + block + idx, [block])


@pytest.mark.skipif(not _common_ir.ENABLED, reason="requires PPU CommonIR enabled")
@pytest.mark.parametrize("mixed", [False, True])
def test_commonir_explicit_copy_preserves_async_groups(mixed):
    if not torch.cuda.is_available():
        pytest.skip("requires a PPU device")

    block = 128
    src = torch.arange((3 if mixed else 2) * block, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    compiled = _copy_groups[(1, )](src, dst, block, mixed)
    torch.testing.assert_close(dst, src, rtol=0, atol=0)

    ttgir = compiled.asm["ttgir"]
    assert "tile.copy" not in ttgir
    assert ttgir.count("tle.required_async_copy") == 2, ttgir
    assert re.findall(r"ttg\.(async_copy_global_to_local|async_commit_group|async_wait)\b", ttgir) == [
        "async_copy_global_to_local", "async_commit_group", "async_copy_global_to_local", "async_commit_group",
        "async_wait", "async_wait"
    ], ttgir
    assert re.findall(r"ttg\.async_wait[^\n]*num = (\d+)", ttgir) == ["1", "0"], ttgir
