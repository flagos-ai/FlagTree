import logging

import pytest
import torch

import triton.ops
from triton._internal_testing import is_ivcore11
from triton.ops import fp8_matmul
from triton.ops.fp8_matmul import _select_fp8_sme_mode
from triton.ops.matmul import _pad_operand_for_sme

pytestmark = pytest.mark.skipif(not is_ivcore11(), reason="Requires Iluvatar ivcore11")


def _rand_fp8(shape, dtype=torch.float8_e4m3fn):
    return (0.3 * torch.randn(*shape, device="cuda")).to(dtype)


@pytest.mark.parametrize(
    "M, N, K",
    [
        (64, 64, 64),
        (256, 128, 64),
        (128, 256, 192),
        (512, 512, 256),
    ],
)
@pytest.mark.parametrize("mode", ["TN", "NN"])
@pytest.mark.parametrize("output_dtype", [None, torch.float16, torch.bfloat16])
def test_fp8_mm_fast_path(M, N, K, mode, output_dtype, monkeypatch):
    monkeypatch.delenv("TRITON_DISABLE_GLUON_FP8_MM", raising=False)
    monkeypatch.delenv("TRITON_FP8_MM_PRESERVE_NAN", raising=False)

    torch.manual_seed(0)
    a = _rand_fp8((M, K))
    b_kn = _rand_fp8((K, N))
    b = b_kn.T.contiguous().T if mode == "TN" else b_kn

    assert _select_fp8_sme_mode(a, b, None, None, True, output_dtype) == mode

    expected_dtype = output_dtype or torch.float16
    ref = torch.matmul(a.float(), b.float()).to(expected_dtype)
    out = triton.ops.matmul(a, b, None, None, True, output_dtype)

    assert out.dtype == expected_dtype
    torch.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("mode", ["TN", "NN"])
def test_fp8_mm_preserve_nan(mode, monkeypatch):
    monkeypatch.delenv("TRITON_DISABLE_GLUON_FP8_MM", raising=False)

    # Identity probe: directly verify 0x7F -> +NaN / +480 and 0xFF -> -NaN / -480.
    eye = torch.eye(64, device="cuda", dtype=torch.float8_e4m3fn)
    eye_b = eye.T.contiguous().T if mode == "TN" else eye
    a_id = torch.zeros((64, 64), device="cuda", dtype=torch.float8_e4m3fn)
    a_id.view(torch.uint8)[0, 0] = 0x7F  # +NaN
    a_id.view(torch.uint8)[0, 1] = 0xFF  # -NaN

    monkeypatch.setenv("TRITON_FP8_MM_PRESERVE_NAN", "1")
    out_id_nan = triton.ops.matmul(a_id, eye_b)
    assert torch.isnan(out_id_nan[0, 0]) and torch.isnan(out_id_nan[0, 1])

    monkeypatch.setenv("TRITON_FP8_MM_PRESERVE_NAN", "0")
    out_id_fast = triton.ops.matmul(a_id, eye_b)
    assert out_id_fast[0, 0].item() == 480.0
    assert out_id_fast[0, 1].item() == -480.0

    torch.manual_seed(0)
    a = _rand_fp8((128, 128))
    b_kn = _rand_fp8((128, 128))
    a.view(torch.uint8)[3, 7] = 0x7F  # +NaN
    a.view(torch.uint8)[40, 19] = 0xFF  # -NaN
    b_kn.view(torch.uint8)[11, 22] = 0x7F
    b_kn.view(torch.uint8)[65, 99] = 0xFF
    b = b_kn.T.contiguous().T if mode == "TN" else b_kn

    ref_torch = torch.matmul(a.float(), b.float()).half()
    ref_nan = torch.isnan(ref_torch)
    assert ref_nan.any()

    monkeypatch.setenv("TRITON_DISABLE_GLUON_FP8_MM", "1")
    ref_triton = triton.ops.matmul(a, b)
    monkeypatch.delenv("TRITON_DISABLE_GLUON_FP8_MM", raising=False)

    monkeypatch.delenv("TRITON_FP8_MM_PRESERVE_NAN", raising=False)
    out_nan = triton.ops.matmul(a, b)
    assert torch.equal(torch.isnan(out_nan), ref_nan)
    assert torch.equal(torch.isnan(out_nan), torch.isnan(ref_triton))
    torch.testing.assert_close(out_nan[~ref_nan], ref_torch[~ref_nan], atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(out_nan[~ref_nan], ref_triton[~ref_nan], atol=5e-2, rtol=5e-2)

    a_480 = a.float()
    a_480[3, 7] = 480.0
    a_480[40, 19] = -480.0
    b_480 = b_kn.float()
    b_480[11, 22] = 480.0
    b_480[65, 99] = -480.0
    ref_480 = torch.matmul(a_480, b_480).half()

    monkeypatch.setenv("TRITON_FP8_MM_PRESERVE_NAN", "0")
    out_fast = triton.ops.matmul(a, b)
    assert not torch.isnan(out_fast).any()
    torch.testing.assert_close(out_fast, ref_480, atol=5e-2, rtol=5e-2)


def test_fp8_mm_warns_once(monkeypatch, caplog):
    monkeypatch.delenv("TRITON_DISABLE_GLUON_FP8_MM", raising=False)
    torch.manual_seed(0)
    a = _rand_fp8((64, 64))
    b = _rand_fp8((64, 64))
    a_masked = _rand_fp8((100, 128))
    b_masked = _rand_fp8((128, 128))

    prev_fp8 = fp8_matmul._warned_fp8_to_fp16
    prev_nan = fp8_matmul._warned_preserve_nan
    try:
        fp8_matmul._warned_fp8_to_fp16 = False
        fp8_matmul._warned_preserve_nan = False
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            _ = triton.ops.matmul(a_masked, b_masked)
            monkeypatch.setenv("TRITON_DISABLE_GLUON_FP8_MM", "1")
            _ = triton.ops.matmul(a, b)
            monkeypatch.delenv("TRITON_DISABLE_GLUON_FP8_MM", raising=False)
        assert len(caplog.records) == 1
        assert "FP8->FP16" in caplog.records[0].getMessage()
        assert "ivcore11" in caplog.records[0].getMessage()

        fp8_matmul._warned_fp8_to_fp16 = False
        fp8_matmul._warned_preserve_nan = False
        monkeypatch.setenv("TRITON_FP8_MM_PRESERVE_NAN", "0")
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            for _ in range(5):
                _ = triton.ops.matmul(a, b)
        assert len(caplog.records) == 1
        assert "FP8->FP16" in caplog.records[0].getMessage()
        assert "ivcore11" in caplog.records[0].getMessage()

        fp8_matmul._warned_fp8_to_fp16 = False
        fp8_matmul._warned_preserve_nan = False
        monkeypatch.delenv("TRITON_FP8_MM_PRESERVE_NAN", raising=False)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            for _ in range(5):
                _ = triton.ops.matmul(a, b)
        assert len(caplog.records) == 2
        msgs = [r.getMessage() for r in caplog.records]
        assert any("FP8->FP16" in m and "ivcore11" in m for m in msgs)
        assert any("TRITON_FP8_MM_PRESERVE_NAN" in m for m in msgs)
    finally:
        fp8_matmul._warned_fp8_to_fp16 = prev_fp8
        fp8_matmul._warned_preserve_nan = prev_nan


def test_fp8_mm_disable_env(monkeypatch):
    torch.manual_seed(0)
    a = _rand_fp8((64, 64))
    b = _rand_fp8((64, 64))

    monkeypatch.setenv("TRITON_DISABLE_GLUON_FP8_MM", "1")
    assert _select_fp8_sme_mode(a, b, None, None, True, None) is None

    out = triton.ops.matmul(a, b)
    ref = torch.matmul(a.float(), b.float()).half()
    torch.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("mode", ["TN", "NN"])
def test_fp8_mm_aligned_strided_slice(mode, monkeypatch):
    monkeypatch.delenv("TRITON_DISABLE_GLUON_FP8_MM", raising=False)
    torch.manual_seed(0)
    big_a = _rand_fp8((128, 256))
    big_b = _rand_fp8((128, 256))
    a = big_a[:, :128]
    b = big_b[:, :128].T if mode == "TN" else big_b[:, :128]

    assert _select_fp8_sme_mode(a, b, None, None, True, None) == mode

    out = triton.ops.matmul(a, b)
    ref = torch.matmul(a.float(), b.float()).half()
    torch.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize(
    "case",
    [
        "masked_m",
        "masked_n",
        "masked_k",
        "small_m",
        "dtype_e5m2",
        "dtype_fp16",
        "layout_col_a_row_b",
        "layout_tt",
        "misaligned_stride",
        "misaligned_ptr",
        "broadcast_stride_zero",
        "output_fp32",
        "fast_accum_false",
    ],
)
def test_fp8_mm_fallback(case, monkeypatch):
    monkeypatch.delenv("TRITON_DISABLE_GLUON_FP8_MM", raising=False)
    torch.manual_seed(0)
    acc_dtype = None
    input_precision = None
    fp8_fast_accum = True
    output_dtype = None
    if case == "masked_m":
        a, b = _rand_fp8((100, 128)), _rand_fp8((128, 128))
    elif case == "masked_n":
        a, b = _rand_fp8((128, 128)), _rand_fp8((128, 100))
    elif case == "masked_k":
        a, b = _rand_fp8((128, 96)), _rand_fp8((96, 128))
    elif case == "small_m":
        a, b = _rand_fp8((32, 64)), _rand_fp8((64, 64))
    elif case == "dtype_e5m2":
        a = _rand_fp8((128, 128), torch.float8_e5m2)
        b = _rand_fp8((128, 128), torch.float8_e5m2)
    elif case == "dtype_fp16":
        a = torch.randn(128, 128, device="cuda", dtype=torch.float16) * 0.1
        b = torch.randn(128, 128, device="cuda", dtype=torch.float16) * 0.1
    elif case == "layout_col_a_row_b":
        a = _rand_fp8((128, 128)).T.contiguous().T
        b = _rand_fp8((128, 128))
    elif case == "layout_tt":
        a = _rand_fp8((128, 128)).T.contiguous().T
        b = _rand_fp8((128, 128)).T.contiguous().T
    elif case == "misaligned_stride":
        a = _rand_fp8((128, 96))[:, :64]
        b = _rand_fp8((64, 64))
    elif case == "misaligned_ptr":
        a = _rand_fp8((64, 128))[:, 1:65]
        b = _rand_fp8((64, 64))
    elif case == "broadcast_stride_zero":
        a = _rand_fp8((1, 64)).expand(64, 64)
        b = _rand_fp8((64, 64))
    elif case == "output_fp32":
        a, b = _rand_fp8((64, 64)), _rand_fp8((64, 64))
        output_dtype = torch.float32
    elif case == "fast_accum_false":
        a, b = _rand_fp8((64, 64)), _rand_fp8((64, 64))
        fp8_fast_accum = False
    else:
        raise ValueError(f"Unknown case: {case}")

    assert _select_fp8_sme_mode(a, b, acc_dtype, input_precision, fp8_fast_accum, output_dtype) is None

    out = triton.ops.matmul(a, b, acc_dtype, input_precision, fp8_fast_accum, output_dtype)
    ref_dtype = output_dtype or (torch.float16 if a.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) else a.dtype)
    ref = torch.matmul(a.float(), b.float()).to(ref_dtype)
    assert out.dtype == ref_dtype
    torch.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("mode", ["TN", "NN"])
@pytest.mark.parametrize("kind", ["misaligned_stride", "misaligned_ptr", "masked_n_after_pad"])
def test_fp8_mm_after_sme_pad(mode, kind, monkeypatch):
    """Cover matmul._pad_operand_for_sme (K > 128, K % 64 == 0) + Gluon FP8 dispatch."""
    monkeypatch.delenv("TRITON_DISABLE_GLUON_FP8_MM", raising=False)
    torch.manual_seed(0)
    M, K = 128, 192  # K > 128 and K % 64 == 0 triggers _pad_operand_for_sme in matmul._call

    if kind == "misaligned_stride":
        N = 128
        a = _rand_fp8((M, K + 8))[:, :K]  # stride (200, 1), not 64B-aligned
        b = _rand_fp8((N, K + 8))[:, :K].T if mode == "TN" else _rand_fp8((K, N + 8))[:, :N]
        expected_after_pad = mode
    elif kind == "misaligned_ptr":
        N = 128
        a = _rand_fp8((M, K + 64))[:, 1:1 + K]  # data_ptr % 64 != 0
        b = _rand_fp8((N, K + 64))[:, 1:1 + K].T if mode == "TN" else _rand_fp8((K, N + 64))[:, 1:1 + N]
        expected_after_pad = mode
    else:  # masked_n_after_pad: logical N=100 is preserved by _pad_operand_for_sme -> must still fallback
        N = 100
        a = _rand_fp8((M, K + 8))[:, :K]
        b = _rand_fp8((N, K + 8))[:, :K].T if mode == "TN" else _rand_fp8((K, N))
        expected_after_pad = None

    assert _select_fp8_sme_mode(a, b, None, None, True, None) is None

    a_pad = _pad_operand_for_sme(a)
    b_pad = _pad_operand_for_sme(b)
    assert a_pad.shape == (M, K) and b_pad.shape == (K, N)
    assert _select_fp8_sme_mode(a_pad, b_pad, None, None, True, None) == expected_after_pad

    out = triton.ops.matmul(a, b)
    ref = torch.matmul(a.float(), b.float()).half()
    torch.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)
