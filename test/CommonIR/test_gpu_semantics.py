"""Full-buffer GPU copy contract and frontend diagnostics for CommonIR."""
import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton._common_ir import ENABLED
from triton._flagtree_backend import FLAGTREE_BACKEND

pytestmark = pytest.mark.skipif(not ENABLED, reason="requires FLAGTREE_COMMON_IR build")


@triton.jit
def _roundtrip(src, dst, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    buf = tle.gpu.alloc([BLOCK], tl.float32, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    tle.gpu.copy(src + idx, buf, [BLOCK])
    value = tle.gpu.to_tensor(buf, writable=False)
    tle.gpu.store_tensor(value + 1, buf)
    tle.gpu.copy(buf, dst + idx, [BLOCK])


@pytest.mark.parametrize("block", [16, 128, 1024])
def test_copy_roundtrip(block):
    src = torch.arange(block, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    kernel = _roundtrip[(1, )](src, dst, block)
    torch.testing.assert_close(dst, src + 1, rtol=0, atol=0)
    assert "tile." not in kernel.asm["ttgir"]
    assert "unrealized_conversion_cast" not in kernel.asm["ttgir"]


@triton.jit
def _invalid(src, CASE: tl.constexpr):
    idx = tl.arange(0, 16)
    buf = tle.gpu.alloc([16], tl.float32, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    if CASE == 0:
        tle.gpu.copy(src + idx, buf, [8])
    elif CASE == 1:
        tle.gpu.copy(src + tl.arange(0, 8), buf, [16])
    elif CASE == 2:
        tle.gpu.copy(src + idx, buf, [16], offsets=[1])
    elif CASE == 3:
        tle.gpu.to_tensor(buf, target_shape=[8])
    elif CASE == 4:
        tle.gpu.store_tensor(tl.full([8], 0, tl.float32), buf)
    elif CASE == 5:
        tle.gpu.store_tensor(tl.full([16], 0, tl.int32), buf)
    elif CASE == 6:
        tle.gpu.copy((src + idx).to(tl.pointer_type(tl.int32)), buf, [16])
    elif CASE == 7:
        tle.gpu.alloc([32, 32], tl.float32, scope=tle.gpu.tmem)
    else:
        barrier = tle.gpu.alloc_barrier(expect_bytes=64)
        tle.gpu.copy(src + idx, buf, [16], barrier=barrier)


@pytest.mark.parametrize("case, message", [
    (0, "shape and pointer tensor shape"),
    (1, "shape and pointer tensor shape"),
    (2, "normal copy does not support offsets"),
    (3, "to_tensor requires the full buffer shape"),
    (4, "store_tensor requires the full buffer shape and element type"),
    (5, "store_tensor requires the full buffer shape and element type"),
    (6, "copy requires pointers with the buffer element type"),
    (7, "currently supports only shared-memory buffers"),
    (8, "barrier is only supported for global-to-shared TMA copy"),
])
def test_invalid_buffer_semantics(case, message):
    src = torch.empty(16, dtype=torch.float32, device="cuda")
    with pytest.raises(triton.CompilationError, match=message):
        _invalid[(1, )](src, case)


@triton.jit
def _logical_pointer_copy(src, ROWS: tl.constexpr, COPY_ROWS: tl.constexpr):
    buf = tle.gpu.alloc([ROWS, 256], tl.float16)
    rows = tl.arange(0, 128)
    ptrs = src + rows[:, None] * 256 + tl.arange(0, 256)[None, :]
    tle.gpu.copy(ptrs, buf, [COPY_ROWS, 256], mask=rows[:, None] < 80)


@pytest.mark.skipif(FLAGTREE_BACKEND != "", reason="logical shared allocations require NVIDIA")
def test_masked_pointer_copy_to_dense_buffer():
    # As in the native path, the mask controls reads on a dense destination.
    _logical_pointer_copy.warmup(torch.float16, 128, 80, grid=(1, ))


@pytest.mark.skipif(FLAGTREE_BACKEND != "", reason="logical shared allocations require NVIDIA")
@pytest.mark.parametrize("rows, copy_rows", [(96, 80), (80, 96)])
def test_logical_pointer_copy_requires_matching_stage(rows, copy_rows, capfd):
    with pytest.raises(RuntimeError, match="PassManager::run failed"):
        _logical_pointer_copy.warmup(torch.float16, rows, copy_rows, grid=(1, ))
    assert "logical pointer copy shape must match the logical stage shape" in capfd.readouterr().err


@pytest.mark.skipif(FLAGTREE_BACKEND != "", reason="logical shared allocations require NVIDIA")
@pytest.mark.parametrize("copy_rows", [80.5, "80", True, 0, -1])
def test_logical_pointer_copy_requires_static_integers(copy_rows):
    with pytest.raises(triton.CompilationError, match="shape must contain only positive static integers"):
        _logical_pointer_copy.warmup(torch.float16, 80, copy_rows, grid=(1, ))
