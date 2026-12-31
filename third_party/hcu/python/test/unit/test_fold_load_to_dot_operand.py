"""fold_load_to_dot_operand fires only where the K dimension is truly contiguous.

The gate asks the axis analysis for the pointer's contiguity along K rather than
reading the layout order, because a stride or a gather keeps order [1, 0] while
the addresses it computes are no longer contiguous.
"""

import importlib

import pytest
import triton
import triton.language as tl


@triton.jit
def _dot_contiguous(q_ptr, k_ptr, out_ptr, BK: tl.constexpr, TQ: tl.constexpr):
    q = tl.load(q_ptr + tl.arange(0, 64)[:, None] * TQ + tl.arange(0, TQ)[None, :])
    k = tl.load(k_ptr + tl.arange(0, TQ)[:, None] * BK + tl.arange(0, BK)[None, :])
    acc = tl.dot(q, k)
    tl.store(out_ptr + tl.arange(0, 64)[:, None] * BK + tl.arange(0, BK)[None, :], acc)


@triton.jit
def _dot_transposed(q_ptr, k_ptr, out_ptr, BK: tl.constexpr, TQ: tl.constexpr):
    # Memory is contiguous along the 64-wide axis, so the dot operand's K
    # dimension ends up strided.
    q = tl.load(q_ptr + tl.arange(0, TQ)[:, None] * 64 + tl.arange(0, 64)[None, :])
    k = tl.load(k_ptr + tl.arange(0, TQ)[:, None] * BK + tl.arange(0, BK)[None, :])
    acc = tl.dot(tl.trans(q), k)
    tl.store(out_ptr + tl.arange(0, 64)[:, None] * BK + tl.arange(0, BK)[None, :], acc)


@triton.jit
def _dot_strided(q_ptr, k_ptr, out_ptr, BK: tl.constexpr, TQ: tl.constexpr):
    # Order is still [1, 0] but every K element is two apart.
    q = tl.load(q_ptr + tl.arange(0, 64)[:, None] * TQ * 2 + tl.arange(0, TQ)[None, :] * 2)
    k = tl.load(k_ptr + tl.arange(0, TQ)[:, None] * BK + tl.arange(0, BK)[None, :])
    acc = tl.dot(q, k)
    tl.store(out_ptr + tl.arange(0, 64)[:, None] * BK + tl.arange(0, BK)[None, :], acc)


@triton.jit
def _dot_masked(q_ptr, k_ptr, out_ptr, n, BK: tl.constexpr, TQ: tl.constexpr):
    offs = tl.arange(0, 64)[:, None] * TQ + tl.arange(0, TQ)[None, :]
    q = tl.load(q_ptr + offs, mask=tl.arange(0, 64)[:, None] < n, other=0.0)
    k = tl.load(k_ptr + tl.arange(0, TQ)[:, None] * BK + tl.arange(0, BK)[None, :])
    acc = tl.dot(q, k)
    tl.store(out_ptr + tl.arange(0, 64)[:, None] * BK + tl.arange(0, BK)[None, :], acc)


@triton.jit
def _dot_gather(q_ptr, idx_ptr, k_ptr, out_ptr, BK: tl.constexpr, TQ: tl.constexpr):
    rows = tl.load(idx_ptr + tl.arange(0, 64))
    q = tl.load(q_ptr + rows.to(tl.int64)[:, None] * TQ + tl.arange(0, TQ)[None, :])
    k = tl.load(k_ptr + tl.arange(0, TQ)[:, None] * BK + tl.arange(0, BK)[None, :])
    acc = tl.dot(q, k)
    tl.store(out_ptr + tl.arange(0, 64)[:, None] * BK + tl.arange(0, BK)[None, :], acc)


_PLAIN = {"q_ptr": "*bf16", "k_ptr": "*bf16", "out_ptr": "*fp32", "BK": "constexpr", "TQ": "constexpr"}


def _has_fold_option():
    from triton.backends import backends
    for backend in backends.values():
        module = importlib.import_module(backend.compiler.__module__)
        fields = getattr(getattr(module, "HIPOptions", None), "__dataclass_fields__", {})
        if "fold_load_to_dot_operand" in fields:
            return True
    return False


def _staging(fn, signature, fold, target):
    src = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs={"BK": 128, "TQ": 512})
    ttgir = triton.compile(src, target=target, options={"fold_load_to_dot_operand": fold}).asm["ttgir"]
    return ttgir.count("ttg.local_alloc"), ttgir.count("ttg.local_load")


pytestmark = pytest.mark.skipif(not _has_fold_option(), reason="HCU backend only")


@pytest.fixture
def target():
    try:
        return triton.runtime.driver.active.get_current_target()
    except Exception:
        pytest.skip("no active device")


def _folded(fn, signature, target):
    off = _staging(fn, signature, False, target)
    on = _staging(fn, signature, True, target)
    assert on[0] <= off[0] and on[1] <= off[1]
    return on[0] < off[0]


def test_contiguous_k_folds(target):
    assert _folded(_dot_contiguous, _PLAIN, target)


def test_masked_contiguous_k_folds(target):
    assert _folded(_dot_masked, dict(_PLAIN, n="i32"), target)


def test_gather_with_contiguous_rows_folds(target):
    assert _folded(_dot_gather, {
        "q_ptr": "*bf16", "idx_ptr": "*i32", "k_ptr": "*bf16", "out_ptr": "*fp32", "BK": "constexpr", "TQ": "constexpr"
    }, target)


def test_transposed_k_keeps_staging(target):
    assert not _folded(_dot_transposed, _PLAIN, target)


def test_strided_k_keeps_staging(target):
    assert not _folded(_dot_strided, _PLAIN, target)


@triton.jit
def _dot_blocked(q_ptr, k_ptr, out_ptr, BK: tl.constexpr, TQ: tl.constexpr, BLOCK: tl.constexpr):
    # The K loop is what num_stages pipelines; fold must not change its result.
    acc = tl.zeros((64, BK), dtype=tl.float32)
    for t in range(0, TQ, BLOCK):
        q = tl.load(q_ptr + tl.arange(0, 64)[:, None] * TQ + (t + tl.arange(0, BLOCK))[None, :])
        k = tl.load(k_ptr + (t + tl.arange(0, BLOCK))[:, None] * BK + tl.arange(0, BK)[None, :])
        acc = tl.dot(q, k, acc)
    tl.store(out_ptr + tl.arange(0, 64)[:, None] * BK + tl.arange(0, BK)[None, :], acc)


def test_fold_matches_reference_with_num_stages(target):
    import torch

    torch.manual_seed(0)
    q = torch.randn((64, 512), dtype=torch.bfloat16, device="cuda")
    k = torch.randn((512, 128), dtype=torch.bfloat16, device="cuda")
    ref = q.float() @ k.float()
    for fold in (False, True):
        out = torch.empty((64, 128), dtype=torch.float32, device="cuda")
        _dot_blocked[(1, )](q, k, out, 128, 512, 128, num_warps=4, num_stages=2, fold_load_to_dot_operand=fold)
        torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
