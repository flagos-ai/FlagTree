"""gfx938 operand routing. Check both the value and the actual instruction path."""
import re

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import make_backend


def test_consumer_grid_gate():
    for arch in ("gfx938", "gfx936", "gfx942"):
        backend = make_backend(GPUTarget("hip", arch, 64))
        if not hasattr(backend.parse_options({}), "fp8_warps_m"):
            pytest.skip("HCU compiler required")
        assert backend.parse_options({"fp8_warps_m": 4}).fp8_warps_m == (4 if arch == "gfx938" else 0)
        with pytest.raises(ValueError, match="fp8_warps_m"):
            backend.parse_options({"fp8_warps_m": 3})


@pytest.fixture
def gfx938(monkeypatch):
    if not torch.cuda.is_available() or triton.runtime.driver.active.get_current_target().arch != "gfx938":
        pytest.skip("gfx938 required")
    monkeypatch.setenv("AMDGCN_USE_BUFFER_OPS", "1")
    torch.manual_seed(377)


@triton.jit
def _loop(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BK: tl.constexpr, STRIDE: tl.constexpr,
          VALID: tl.constexpr):
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    acc = tl.full((M, N), 0., tl.float32)
    for i in range(K // BK):
        k = i * BK + tl.arange(0, BK)
        if VALID:
            a = tl.load(A + m[:, None] * K + k[None, :], mask=m[:, None] < VALID, other=0.)
        else:
            a = tl.load(A + m[:, None] * K + k[None, :])
        b = tl.load(B + n[None, :] * (K * STRIDE) + k[:, None] * STRIDE)
        acc = tl.dot(a, b, acc)
    tl.store(C + m[:, None] * N + n[None, :], acc)


def _check(m, n, bk, wm, pack, stride=1, valid=0, fold_offsets=False):
    k = 1280
    a = torch.randn((m, k), device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn((n, k * stride), device="cuda").to(torch.float8_e4m3fn)
    c = torch.full((m, n), float("nan"), device="cuda", dtype=torch.float32)
    f = _loop[(1, )](a, b, c, m, n, k, bk, stride, valid, num_warps=4, num_stages=2, kpack=pack,
                     gemm_buffer_mode="double", fp8_warps_m=wm, fold_load_to_dot_operand=True,
                     fold_buffer_offsets=fold_offsets)
    ref = a.cpu().float() @ b.cpu().float()[:, ::stride].T
    if valid:
        ref[valid:] = 0
    torch.testing.assert_close(c.cpu(), ref, atol=.01, rtol=.01)
    assert f.n_spills == 0
    return f


@pytest.mark.parametrize("m,n,wm", [(128, 32, 4), (32, 128, 1)])
@pytest.mark.parametrize("pack", [1, 2])
def test_private_fp8(gfx938, m, n, wm, pack):
    f = _check(m, n, 128, wm, pack)
    isa = f.asm["amdgcn"]
    assert re.search(rf"buffer_load_dwordx{2 * pack} (?!.* lds)", isa)
    assert "v_mmac" in isa
    assert f.metadata.shared <= 8192
    assert "hcug.buffer_load_to_local" in f.asm["ttgir"]


@pytest.mark.parametrize("m,bk,pack,suffix", [(16, 64, 1, ""), (32, 64, 2, "x2"), (32, 256, 1, "x2"),
                                              (32, 128, 2, "x4")])
def test_direct_width(gfx938, m, bk, pack, suffix):
    f = _check(m, m, bk, 2, pack)
    assert re.search(rf"buffer_load_dword{suffix} .* lds", f.asm["amdgcn"])
    assert "ds_bpermute" not in f.asm["amdgcn"]


@pytest.mark.parametrize("stride,valid", [(1, 127), (1, 128), (2, 0)])
def test_mask_stride(gfx938, stride, valid):
    if stride == 2:
        _check(32, 128, 128, 1, 2, stride=stride)
    else:
        f = _check(128, 32, 128, 4, 2, valid=valid)
        if valid == 128:
            assert f.metadata.shared <= 8192
