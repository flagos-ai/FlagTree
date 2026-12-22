"""非 2 幂次 TLE buffered_tensor 视图测试（GCU400）。

非 2 幂物理 arena（leading 维或 stage 维非 2 幂，如 ``[96, 64]`` /
``[5, 64, 64]``）上的视图能力：

当前可用（legacy 与 CommonIR 模式均需保持通过）：
  * 物理 ``[96, 64]`` / ``[5, 64, 64]`` buffer 上的 ``slot(stage)``，
    支持编译期与运行时 stage，包括非 2 幂 stage 数；
  * ``slot`` / ``subslice`` / ``reshape`` 的前端校验错误诊断。

已知上游阻塞（strict xfail；会 abort 的用例放在子进程执行，避免 C++ 断言
杀死 pytest 进程）：
  * 非 2 幂父 buffer 上的 ``subslice`` 在上游 GCU
    ``MemDescSubsliceOp::verify`` -> ``toLinearLayout`` 断言中 abort（不在
    kurama 侧 lowering 内），包括作为 ``local_ptr`` base、``tle.gpu.copy``
    目标以及 ``store()/load()``；
  * 非 2 幂 buffer 的 ``reshape`` 在上游 CommonIR ``cast<MemDescType>`` /
    legacy ``toLinearLayout`` 中 abort；
  * 整块 ``load()`` / ``load(target_shape=...)`` 抛出原始 Triton
    ``block_type`` / arange 错误，缺少 TLE 级诊断；
  * 常量越界 ``slot`` 仅由上游 mthreads 后端校验，enflame 暂未校验。

在上游修复落地前，物理非 2 幂 buffer 的工作视图 API 请使用
``local_ptr``（见 test_tle_non_pow2_local_ptr.py）。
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
    L2,
    L3,
    _device_guard,
    assert_exact as _assert_exact,
    exception_text as _exception_text,
    run_kernel_script as _run_kernel_script,
    shared_alloc_count as _shared_alloc_count,
    shared_dsm_bytes as _shared_dsm_bytes,
    stage_ir as _stage_ir,
)


def _root_exception(exc):
    cur = exc
    seen = set()
    while id(cur) not in seen:
        seen.add(id(cur))
        nxt = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
        if nxt is None:
            return cur
        cur = nxt
    return cur


def _format_process_failure(result):
    stderr = (result.stderr or "").strip().splitlines()
    stdout = (result.stdout or "").strip().splitlines()
    tail = "\n".join((stdout + stderr)[-20:])
    return f"returncode={result.returncode}\n{tail}"


# ---------------------------------------------------------------------------
# Working slot kernels (non-power-of-two leading / stage dimension).
# ---------------------------------------------------------------------------

@triton.jit
def _slot_leading_kernel(inp, out, STAGE: tl.constexpr, M: tl.constexpr, K: tl.constexpr):
    buf = tle.gpu.alloc([M, K], dtype=tl.float32, layout=L2,
                        scope=tle.gpu.smem, nv_mma_shared_layout=False)
    slot = buf.slot(STAGE)
    ki = tl.arange(0, K)
    ptr = tle.gpu.local_ptr(slot, (ki,), shape=(K,))
    tl.store(ptr, tl.load(inp + ki))
    tl.debug_barrier()
    tl.store(out + ki, tl.load(ptr))


@triton.jit
def _slot_runtime_stages_kernel(inp, out, STAGES: tl.constexpr, M: tl.constexpr,
                                K: tl.constexpr, MT: tl.constexpr):
    buf = tle.gpu.alloc([STAGES, M, K], dtype=tl.float32, layout=L3,
                        scope=tle.gpu.smem, nv_mma_shared_layout=False)
    mi = tl.arange(0, MT)
    ki = tl.arange(0, K)
    row = mi[:, None] + ki[None, :] * 0
    col = ki[None, :] + mi[:, None] * 0
    for stage in tl.range(0, STAGES):
        slot = buf.slot(stage)
        for chunk in tl.range(0, M // MT):
            rows = chunk * MT + row
            src_off = stage * (M * K) + rows * K + col
            ptr = tle.gpu.local_ptr(slot, (rows, col))
            tl.store(ptr, tl.load(inp + src_off))
    tl.debug_barrier()
    for stage in tl.range(0, STAGES):
        slot = buf.slot(stage)
        for chunk in tl.range(0, M // MT):
            rows = chunk * MT + row
            dst_off = stage * (M * K) + rows * K + col
            ptr = tle.gpu.local_ptr(slot, (rows, col))
            tl.store(out + dst_off, tl.load(ptr))


# ---------------------------------------------------------------------------
# Validation-error kernels (all fail before any memdesc view is created).
# ---------------------------------------------------------------------------

@triton.jit
def _invalid_slot_kernel(out, MODE: tl.constexpr):
    buf2 = tle.gpu.alloc([96, 64], dtype=tl.float32, layout=L2,
                         scope=tle.gpu.smem, nv_mma_shared_layout=False)
    buf1 = tle.gpu.alloc([96], dtype=tl.float32, scope=tle.gpu.smem,
                         nv_mma_shared_layout=False)
    # out is a dummy tensor argument; invalid forms fail in the frontend.
    if MODE == 0:
        buf1.slot(0)
    elif MODE == 1:
        idx = tl.arange(0, 4)
        buf2.slot(idx)
    elif MODE == 2:
        stage = tl.full((), 1, tl.int64)
        buf2.slot(stage)
    elif MODE == 3:
        stage = tl.full((), 1.0, tl.float32)
        buf2.slot(stage)
    else:
        tl.static_assert(False, "unknown slot error mode")
    tl.store(out, tl.full((), 0, tl.int32))


@triton.jit
def _slot_oob_kernel(out):
    buf = tle.gpu.alloc([96, 64], dtype=tl.float32, layout=L2,
                        scope=tle.gpu.smem, nv_mma_shared_layout=False)
    slot = buf.slot(100)
    ki = tl.arange(0, 64)
    ptr = tle.gpu.local_ptr(slot, (ki,), shape=(64,))
    tl.store(ptr, tl.zeros((64,), tl.float32))
    tl.store(out, tl.full((), 0, tl.int32))


@triton.jit
def _invalid_subslice_kernel(out, MODE: tl.constexpr):
    buf = tle.gpu.alloc([96, 64], dtype=tl.float32, layout=L2,
                        scope=tle.gpu.smem, nv_mma_shared_layout=False)
    if MODE == 0:
        buf.subslice((0,), (32, 64))
    elif MODE == 1:
        buf.subslice((80, 0), (32, 64))
    elif MODE == 2:
        buf.subslice((0, 0), (48, 64))
    elif MODE == 3:
        buf.subslice((16, 0), (32, 64))
    elif MODE == 4:
        buf.subslice(0, 32, dim=2)
    elif MODE == 5:
        buf.subslice(80, 32, dim=0)
    elif MODE == 6:
        buf.subslice(0.0, 32, dim=0)
    elif MODE == 7:
        buf.subslice(0, 32, dim=-5)
    elif MODE == 8:
        buf.subslice((0.0, 0), (32, 64))
    elif MODE == 9:
        buf.subslice(0, 32.0, dim=0)
    else:
        tl.static_assert(False, "unknown subslice error mode")
    tl.store(out, tl.full((), 0, tl.int32))


@triton.jit
def _invalid_reshape_kernel(out, MODE: tl.constexpr):
    buf = tle.gpu.alloc([96, 64], dtype=tl.float32, layout=L2,
                        scope=tle.gpu.smem, nv_mma_shared_layout=False)
    if MODE == 0:
        buf.reshape([64, 64])
    elif MODE == 1:
        buf.reshape([0])
    elif MODE == 2:
        buf.reshape([])
    elif MODE == 3:
        buf.reshape([-64, -96])
    else:
        tl.static_assert(False, "unknown reshape error mode")
    tl.store(out, tl.full((), 0, tl.int32))


@triton.jit
def _whole_load_kernel(out):
    buf = tle.gpu.alloc([1000], dtype=tl.float32, scope=tle.gpu.smem,
                        nv_mma_shared_layout=False)
    value = buf.load()
    tl.store(out, tl.sum(value))


@triton.jit
def _target_shape_load_kernel(out):
    buf = tle.gpu.alloc([1000], dtype=tl.float32, scope=tle.gpu.smem,
                        nv_mma_shared_layout=False)
    value = buf.load(target_shape=[16, 32])
    offs = tl.arange(0, 512)
    tl.store(out + offs, tl.reshape(value, [512]))


# ---------------------------------------------------------------------------
# Slot tests.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stage", [0, 1], ids=["stage0", "stage1"])
def test_slot_leading_nonpow2(stage):
    m, k = 96, 64
    src = torch.arange(k, device="cuda", dtype=torch.float32) + 100 * (stage + 1)
    dst = torch.zeros_like(src)
    compiled = _slot_leading_kernel[(1,)](
        src, dst, STAGE=stage, M=m, K=k, num_warps=1
    )
    _assert_exact(dst, src)
    ttgir = _stage_ir(compiled, "ttgir")
    assert "memdesc<96x64xf32" in ttgir
    assert "ttg.memdesc_index" in ttgir
    assert _shared_alloc_count(compiled) == 1
    assert _shared_dsm_bytes(compiled) == m * k * 4


def test_slot_stage_nonpow2_runtime():
    stages, m, k, mt = 5, 64, 64, 32
    src = torch.arange(stages * m * k, device="cuda", dtype=torch.float32).reshape(stages, m, k)
    dst = torch.zeros_like(src)
    compiled = _slot_runtime_stages_kernel[(1,)](
        src, dst, STAGES=stages, M=m, K=k, MT=mt, num_warps=1
    )
    _assert_exact(dst, src)
    ttgir = _stage_ir(compiled, "ttgir")
    assert "memdesc<5x64x64xf32" in ttgir
    assert "ttg.memdesc_index" in ttgir
    assert _shared_alloc_count(compiled) == 1
    assert _shared_dsm_bytes(compiled) == stages * m * k * 4


@pytest.mark.parametrize(
    "mode, expected",
    [
        (0, "buffered_tensor.slot requires a rank >= 2 buffer"),
        (1, "buffered_tensor.slot stage must be a scalar int32 value"),
        (2, "buffered_tensor.slot stage must be int32, got int64"),
        (3, "buffered_tensor.slot stage must be integer, got fp32"),
    ],
    ids=["rank1", "block-stage", "int64-stage", "float-stage"],
)
def test_slot_errors(mode, expected):
    out = torch.zeros(1, device="cuda", dtype=torch.int32)
    with pytest.raises(Exception) as excinfo:
        _invalid_slot_kernel[(1,)](out, MODE=mode, num_warps=1)
    assert expected in _exception_text(excinfo.value)


@pytest.mark.xfail(
    strict=True,
    reason="upstream TLE only validates constant slot OOB for mthreads; "
    "enflame must reject out-of-range constants at the frontend",
)
def test_slot_constant_oob_rejected():
    out = torch.zeros(1, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError) as excinfo:
        # Compile only: never launch an out-of-bounds slot.
        _slot_oob_kernel.warmup(out, grid=(1,), num_warps=1)
    assert "out of bounds" in str(_root_exception(excinfo.value)).lower()


# ---------------------------------------------------------------------------
# Subslice / reshape validation errors.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "mode, expected",
    [
        (0, "offsets and shape must match the buffer rank"),
        (1, "buffered_tensor.subslice is outside extent"),
        (2, "buffered_tensor.subslice requires an aligned power-of-two tile"),
        (3, "buffered_tensor.subslice requires an aligned power-of-two tile"),
        (4, "buffered_tensor.subslice dim 2 is out of range for rank 2"),
        (5, "is out of range for dimension 0 with size 96"),
        (6, "buffered_tensor.subslice start must be a compile-time int"),
        (7, "buffered_tensor.subslice dim -3 is out of range for rank 2"),
        (8, "buffered_tensor.subslice offsets must be compile-time integers"),
        (9, "buffered_tensor.subslice length must be a compile-time int"),
    ],
    ids=["tuple-rank", "outside-extent", "nonpow2-tile", "unaligned-offset",
         "dim-range", "dim-extent", "start-type", "neg-dim-range",
         "tuple-offset-type", "length-type"],
)
def test_subslice_errors(mode, expected):
    out = torch.zeros(1, device="cuda", dtype=torch.int32)
    with pytest.raises(Exception) as excinfo:
        _invalid_subslice_kernel[(1,)](out, MODE=mode, num_warps=1)
    assert expected in _exception_text(excinfo.value)


@pytest.mark.parametrize(
    "mode, expected",
    [
        (0, "buffered_tensor.reshape total elements mismatch"),
        (1, "buffered_tensor.reshape dimensions must be positive"),
        (2, "buffered_tensor.reshape dimensions must be positive"),
        (3, "buffered_tensor.reshape dimensions must be positive"),
    ],
    ids=["product-mismatch", "zero-dim", "empty-shape", "negative-dims"],
)
def test_reshape_errors(mode, expected):
    out = torch.zeros(1, device="cuda", dtype=torch.int32)
    with pytest.raises(Exception) as excinfo:
        _invalid_reshape_kernel[(1,)](out, MODE=mode, num_warps=1)
    assert expected in _exception_text(excinfo.value)


# ---------------------------------------------------------------------------
# Known upstream blockers (strict xfail; isolated in subprocesses when abort).
# ---------------------------------------------------------------------------

_SCRIPT_PREAMBLE = """import importlib.util

import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from torch_gcu import transfer_to_gcu  # noqa: F401

if importlib.util.find_spec("triton.backends.enflame") is None:
    import triton_gcu.triton  # noqa: F401
"""

_SUBSLICE_LOCALPTR_SCRIPT = _SCRIPT_PREAMBLE + """
L2 = tl.constexpr(tle.gpu.swizzled_shared_layout.make_default(rank=2))


@triton.jit
def k_sub_localptr(inp, out, M: tl.constexpr, K: tl.constexpr, R0: tl.constexpr):
    buf = tle.gpu.alloc([M, K], dtype=tl.float32, layout=L2,
                        scope=tle.gpu.smem, nv_mma_shared_layout=False)
    mi = tl.arange(0, 32)
    ki = tl.arange(0, K)
    row = mi[:, None] + ki[None, :] * 0
    col = ki[None, :] + mi[:, None] * 0
    for c in tl.range(0, M // 32):
        rows = c * 32 + row
        tl.store(tle.gpu.local_ptr(buf, (rows, col)), tl.load(inp + rows * K + col))
    tl.debug_barrier()
    sub = buf.subslice((R0, 0), (32, K))
    ptr = tle.gpu.local_ptr(sub, (row, col))
    tl.store(out + row * K + col, tl.load(ptr))


m, k, r0 = 96, 64, 32
x = torch.arange(m * k, device="cuda", dtype=torch.float32).reshape(m, k)
y = torch.zeros(32 * k, device="cuda", dtype=torch.float32)
k_sub_localptr[(1,)](x, y, M=m, K=k, R0=r0, num_warps=1)
expected = x[r0:r0 + 32, :].reshape(-1)
if not torch.equal(y, expected):
    raise SystemExit("wrong data")
print("SUBSLICE_LOCALPTR_OK")
"""


_SUBSLICE_COPY_SCRIPT = _SCRIPT_PREAMBLE + """
L2 = tl.constexpr(tle.gpu.swizzled_shared_layout.make_default(rank=2))


@triton.jit
def k_sub_copy(inp, out, M: tl.constexpr, K: tl.constexpr, R0: tl.constexpr):
    buf = tle.gpu.alloc([M, K], dtype=tl.float32, layout=L2,
                        scope=tle.gpu.smem, nv_mma_shared_layout=False)
    mi = tl.arange(0, 32)
    ki = tl.arange(0, K)
    row = mi[:, None] + ki[None, :] * 0
    col = ki[None, :] + mi[:, None] * 0
    sub = buf.subslice((R0, 0), (32, K))
    tle.gpu.copy(inp + row * K + col, sub, [32, K])
    tl.debug_barrier()
    ptr = tle.gpu.local_ptr(buf, (R0 + row, col))
    tl.store(out + row * K + col, tl.load(ptr))


m, k, r0 = 96, 64, 32
x = torch.arange(32 * k, device="cuda", dtype=torch.float32)
y = torch.zeros_like(x)
c = k_sub_copy[(1,)](x, y, M=m, K=k, R0=r0, num_warps=1)
if not torch.equal(x, y):
    raise SystemExit("wrong data")
ir = c.asm["gcuir"]
if "memref_ext.slice_start" not in ir or "memref_ext.deslice_start" in ir:
    raise SystemExit("copy did not stay on the DTE path")
print("SUBSLICE_COPY_OK")
"""


_SUBSLICE_LOAD_SCRIPT = _SCRIPT_PREAMBLE + """
L2 = tl.constexpr(tle.gpu.swizzled_shared_layout.make_default(rank=2))


@triton.jit
def k_sub_load_store(inp, out, M: tl.constexpr, K: tl.constexpr, R0: tl.constexpr):
    buf = tle.gpu.alloc([M, K], dtype=tl.float32, layout=L2,
                        scope=tle.gpu.smem, nv_mma_shared_layout=False)
    mi = tl.arange(0, 32)
    ki = tl.arange(0, K)
    row = mi[:, None] + ki[None, :] * 0
    col = ki[None, :] + mi[:, None] * 0
    sub = buf.subslice((R0, 0), (32, K))
    sub.store(tl.load(inp + row * K + col))
    tl.debug_barrier()
    tl.store(out + row * K + col, sub.load())


m, k, r0 = 96, 64, 32
x = torch.arange(32 * k, device="cuda", dtype=torch.float32)
y = torch.zeros_like(x)
k_sub_load_store[(1,)](x, y, M=m, K=k, R0=r0, num_warps=1)
if not torch.equal(x, y):
    raise SystemExit("wrong data")
print("SUBSLICE_LOAD_STORE_OK")
"""


_RESHAPE_SCRIPT = _SCRIPT_PREAMBLE + """

@triton.jit
def k_reshape_view(inp, out, M: tl.constexpr, K: tl.constexpr, MT: tl.constexpr):
    buf = tle.gpu.alloc([M * K], dtype=tl.float32, scope=tle.gpu.smem,
                        nv_mma_shared_layout=False)
    view = buf.reshape([M, K])
    mi = tl.arange(0, MT)
    ki = tl.arange(0, K)
    row = mi[:, None] + ki[None, :] * 0
    col = ki[None, :] + mi[:, None] * 0
    for c in tl.range(0, M // MT):
        rows = c * MT + row
        ptr = tle.gpu.local_ptr(view, (rows, col))
        tl.store(ptr, tl.load(inp + rows * K + col))
    tl.debug_barrier()
    for c in tl.range(0, M // MT):
        rows = c * MT + row
        ptr = tle.gpu.local_ptr(view, (rows, col))
        tl.store(out + rows * K + col, tl.load(ptr))


m, k, mt = 160, 64, 32
x = torch.arange(m * k, device="cuda", dtype=torch.float32)
y = torch.zeros_like(x)
k_reshape_view[(1,)](x, y, M=m, K=k, MT=mt, num_warps=1)
if not torch.equal(x, y):
    raise SystemExit("wrong data")
print("RESHAPE_VIEW_OK")
"""


@pytest.mark.xfail(
    strict=True,
    reason="upstream GCU MemDescSubsliceOp::verify calls toLinearLayout on the "
    "non-power-of-two parent and aborts; local_ptr on the parent is the "
    "working workaround",
)
def test_subslice_localptr_nonpow2_abort(tmp_path):
    result = _run_kernel_script(tmp_path, "subslice_localptr", _SUBSLICE_LOCALPTR_SCRIPT)
    if result.returncode != 0:
        assert any(sig in result.stderr for sig in
                   ("toLinearLayout", "MemDescSubsliceOp", "Assertion", "assertion")), \
            _format_process_failure(result)
        pytest.fail(_format_process_failure(result))
    assert "SUBSLICE_LOCALPTR_OK" in result.stdout


@pytest.mark.xfail(
    strict=True,
    reason="upstream GCU MemDescSubsliceOp::verify calls toLinearLayout on the "
    "non-power-of-two parent and aborts; DTE copy into a subslice is blocked",
)
def test_view_dte_copy_nonpow2(tmp_path):
    result = _run_kernel_script(tmp_path, "subslice_copy", _SUBSLICE_COPY_SCRIPT)
    if result.returncode != 0:
        assert any(sig in result.stderr for sig in
                   ("toLinearLayout", "MemDescSubsliceOp", "Assertion", "assertion")), \
            _format_process_failure(result)
        pytest.fail(_format_process_failure(result))
    assert "SUBSLICE_COPY_OK" in result.stdout


@pytest.mark.xfail(
    strict=True,
    reason="upstream GCU MemDescSubsliceOp::verify calls toLinearLayout on the "
    "non-power-of-two parent and aborts; subslice load/store is blocked",
)
def test_subslice_load_store_nonpow2(tmp_path):
    result = _run_kernel_script(tmp_path, "subslice_load", _SUBSLICE_LOAD_SCRIPT)
    if result.returncode != 0:
        assert any(sig in result.stderr for sig in
                   ("toLinearLayout", "MemDescSubsliceOp", "Assertion", "assertion")), \
            _format_process_failure(result)
        pytest.fail(_format_process_failure(result))
    assert "SUBSLICE_LOAD_STORE_OK" in result.stdout


@pytest.mark.xfail(
    strict=True,
    reason="upstream CommonIR casts a non-MemDescType for reshape and legacy "
    "aborts in toLinearLayout; subprocess isolates the abort",
)
def test_reshape_nonpow2_commonir_abort(tmp_path):
    result = _run_kernel_script(tmp_path, "reshape_view", _RESHAPE_SCRIPT)
    if result.returncode != 0:
        assert any(sig in result.stderr for sig in
                   ("toLinearLayout", "cast<MemDescType>", "Assertion", "assertion")), \
            _format_process_failure(result)
        pytest.fail(_format_process_failure(result))
    assert "RESHAPE_VIEW_OK" in result.stdout


@pytest.mark.xfail(
    strict=True,
    reason="raw Triton block_type 'Shape element 0 must be a power of 2' error "
    "instead of a clear TLE-level diagnostic",
)
def test_whole_load_nonpow2_clear_error():
    out = torch.zeros(1, device="cuda", dtype=torch.float32)
    with pytest.raises(Exception) as excinfo:
        _whole_load_kernel[(1,)](out, num_warps=1)
    message = str(_root_exception(excinfo.value))
    assert "power of 2" in message or "power-of-two" in message, message
    assert any(word in message.lower() for word in ("tle", "buffered_tensor", "not supported", "unsupported")), message


@pytest.mark.xfail(
    strict=True,
    reason="load(target_shape=...) is not supported on a non-power-of-two buffer: "
    "legacy raises an arange power-of-two error and CommonIR requires the full "
    "buffer shape, instead of a clear TLE-level diagnostic",
)
def test_target_shape_load_nonpow2_clear_error():
    out = torch.zeros(512, device="cuda", dtype=torch.float32)
    with pytest.raises(Exception) as excinfo:
        _target_shape_load_kernel[(1,)](out, num_warps=1)
    message = str(_root_exception(excinfo.value))
    assert any(word in message.lower() for word in ("tle", "buffered_tensor", "not supported", "unsupported")), message


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
