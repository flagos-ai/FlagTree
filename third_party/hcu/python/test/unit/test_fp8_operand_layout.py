"""gfx938 operand routing. Check both the value and the actual instruction path."""
import re

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import make_backend


def test_legacy_pass_bindings():
    from triton._C import libtriton

    if not hasattr(libtriton, "hcu"):
        pytest.skip("HCU compiler required")
    context = libtriton.ir.context()
    pm = libtriton.ir.pass_manager(context)
    passes = libtriton.hcu.passes.ttgpuir
    # Existing callers omit the optional FP8 controls.
    passes.add_accelerate_matmul(pm, "gfx938", 0, 1, -1)
    passes.add_optimize_epilogue(pm)
    passes.add_optimize_dot_operands(pm, "gfx938", False)
    passes.add_convert_to_buffer_ops(pm, "gfx938", False, False)


def test_plan_diagnostics_are_cache_neutral(monkeypatch):
    from triton._C.libtriton import get_cache_invalidating_env_vars

    monkeypatch.delenv("HCU_DUMP_GEMM_PLAN", raising=False)
    baseline = get_cache_invalidating_env_vars()
    monkeypatch.setenv("HCU_DUMP_GEMM_PLAN", "1")
    assert get_cache_invalidating_env_vars() == baseline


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


@triton.jit
def _transposed_private(A, B, C, rows, K: tl.constexpr, STRIDE: tl.constexpr, GUARDED: tl.constexpr):
    i = tl.arange(0, 128)
    j = tl.arange(0, 128)
    row = tl.where(i < rows, i, 0) if GUARDED else i
    acc = tl.full((128, 128), 0., tl.float32)
    for tile in range(K // 128):
        k = tile * 128 + tl.arange(0, 128)
        a = tl.load(A + row[:, None] * (K * STRIDE) + k[None, :] * STRIDE)
        b = tl.load(B + j[:, None] * K + k[None, :])
        acc = tl.dot(b, tl.trans(a), acc)
    tl.store(C + j[:, None] * 128 + i[None, :], acc)


@pytest.mark.parametrize("rows,stride", [(128, 1), (105, 1), (105, 2)])
def test_transposed_private(gfx938, rows, stride):
    k = 512
    a = torch.randn((rows, k * stride), device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn((128, k), device="cuda").to(torch.float8_e4m3fn)
    c = torch.empty((128, 128), device="cuda", dtype=torch.float32)
    f = _transposed_private[(1, )](a, b, c, rows, k, stride, rows != 128, num_warps=4, num_stages=1, kpack=2,
                                  fp8_warps_m=1, fold_load_to_dot_operand=True)
    ref = b.cpu().float() @ a.cpu().float()[:, ::stride].T
    torch.testing.assert_close(c.cpu()[:, :rows], ref, atol=.01, rtol=.01)
    if rows < 128:
        torch.testing.assert_close(c.cpu()[:, rows:], ref[:, :1].expand(-1, 128 - rows), atol=.01, rtol=.01)

    # A is consumed as the RHS of B @ A.T. Only the contiguous case can
    # bypass the original cross-wave conversion.
    ir = f.asm["ttgir"]
    load = re.search(r"(%[\w]+) = hcug.buffer_load %A\[", ir)
    assert load
    direct = re.search(rf"tt.trans {re.escape(load[1])} ", ir)
    assert bool(direct) == (stride == 1)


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


@triton.jit
def _read(A, B, C):
    m = tl.arange(0, 64)
    k = tl.arange(0, 128)
    a = tl.load(A + m[:, None] * 128 + k[None, :])
    b = tl.load(B + k[:, None] * 64 + m[None, :])
    tl.store(C + m[:, None] * 64 + m[None, :], tl.dot(a, b))


@pytest.mark.parametrize("enabled", [False, True])
def test_matrix_read(gfx938, enabled):
    a = torch.randn((64, 128), device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn((128, 64), device="cuda").to(torch.float8_e4m3fn)
    c = torch.empty((64, 64), device="cuda", dtype=torch.float32)
    f = _read[(1, )](a, b, c, num_warps=4, num_stages=1, kpack=1, lds_dot_operands=enabled)
    torch.testing.assert_close(c.cpu(), a.cpu().float() @ b.cpu().float(), atol=.01, rtol=.01)
    assert ("ds_read_m32x32_b8" in f.asm["amdgcn"]) == enabled
    assert f.n_spills == 0


def test_buffer_offset_gate(monkeypatch):
    backend = make_backend(GPUTarget("hip", "gfx938", 64))
    if not hasattr(backend.parse_options({}), "fold_buffer_offsets"):
        pytest.skip("HCU compiler required")
    baseline = backend.parse_options({})
    assert not baseline.fold_buffer_offsets and not baseline.fp8_warp_epilogue
    monkeypatch.setattr(backend, "path_to_rocm_clang", lambda: "test-clang")
    monkeypatch.setattr(backend, "_supports_buffer_offsets", lambda _: False)
    assert backend.parse_options({"fold_buffer_offsets": True}).hash() == baseline.hash()
    monkeypatch.setattr(backend, "_supports_buffer_offsets", lambda _: True)
    enabled = backend.parse_options({"fold_buffer_offsets": True})
    assert enabled.fold_buffer_offsets and enabled.hash() != baseline.hash()
    for arch in ("gfx936", "gfx942"):
        other = make_backend(GPUTarget("hip", arch, 64))
        opts = other.parse_options({"fold_buffer_offsets": True, "fp8_warp_epilogue": True})
        assert not opts.fold_buffer_offsets and not opts.fp8_warp_epilogue


@pytest.mark.parametrize("m,n,wm,stride,valid", [(128, 32, 4, 1, 0), (32, 128, 1, 1, 0), (128, 32, 4, 1, 127),
                                                 (32, 128, 1, 2, 0)])
def test_buffer_offsets(gfx938, m, n, wm, stride, valid):
    backend = make_backend(GPUTarget("hip", "gfx938", 64))
    if not getattr(backend.parse_options({"fold_buffer_offsets": True}), "fold_buffer_offsets", False):
        pytest.skip("DTK buffer offset selection unavailable")
    f = _check(m, n, 128, wm, 2, stride=stride, valid=valid, fold_offsets=True)
    if stride == 1 and not valid:
        # The small loop is unrolled. The folded displacement can span several K tiles.
        assert re.search(r"buffer_load_dwordx4 (?!.* lds).*offen offset:[1-9]\d*", f.asm["amdgcn"])


@triton.jit
def _scaled_grid(A, B, C, SA, SB, N: tl.constexpr, MASK: tl.constexpr):
    i = tl.program_id(0) * 128
    j = tl.program_id(1) * 256
    m = tl.arange(0, 128)
    n = tl.arange(0, 256)
    acc = tl.full((128, 256), 0., tl.float32)
    for t in range(10):
        k = t * 128 + tl.arange(0, 128)
        a = tl.load(A + i * 1280 + m[:, None] * 1280 + k[None, :])
        b = tl.load(B + j * 1280 + n[None, :] * 1280 + k[:, None])
        acc = tl.dot(a, b, acc)
    out = acc * (tl.load(SA + i + m)[:, None] * tl.load(SB + j + n)[None, :])
    ptr = C + (i + m[:, None]) * N + n[None, :] + j
    if MASK:
        tl.store(ptr, out.to(tl.bfloat16), mask=n[None, :] < 243)
    else:
        tl.store(ptr, out.to(tl.bfloat16))


@pytest.mark.parametrize("masked,fold,warp", [(False, True, False), (False, False, True), (False, True, True),
                                              (True, True, True)])
@pytest.mark.parametrize("generic", [False, True])
def test_scaled_grid(gfx938, masked, fold, warp, generic):
    m, n = 128, 512
    a, b = [torch.randn((d, 1280), device="cuda").to(torch.float8_e4m3fn) for d in (m, n)]
    sa, sb = [torch.rand(d, device="cuda") * .06 for d in (m, n)]
    c = torch.full((m, n), -7., dtype=torch.bfloat16, device="cuda")
    f = _scaled_grid[(1, 2)](a, b, c, sa, sb, n, masked, num_warps=4, num_stages=2, kpack=2, gemm_buffer_mode="double",
                             fp8_warps_m=4, fold_load_to_dot_operand=True, fold_buffer_offsets=fold,
                             fp8_warp_epilogue=warp, optimize_epilogue=generic)
    ref = ((a.float() @ b.float().T) * (sa[:, None] * sb[None, :])).bfloat16()
    if masked:
        ref.view(m, 2, 256)[:, :, 243:] = -7.
    torch.testing.assert_close(c, ref, rtol=.01, atol=.01)
    isa = f.asm["amdgcn"]
    if fold and f.metadata.fold_buffer_offsets and not masked and not generic:
        assert re.search(r"buffer_load_dwordx4 (?!.* lds).*offen offset:64\b", isa)
    # Wave-local stores must still take precedence when the generic pass runs next.
    if warp and not masked:
        assert "ds_write" not in isa and "buffer_store_dwordx4" in isa
        assert f.n_spills == 0
    if masked and not generic:
        assert "ds_write" in isa


@pytest.mark.parametrize("option", ["fp8_a_cache_swizzle", "fp8_b_cache_swizzle", "fp8_warp_epilogue"])
def test_fp8_option_gate(option):
    for arch in ("gfx938", "gfx936", "gfx942"):
        backend = make_backend(GPUTarget("hip", arch, 64))
        default = backend.parse_options({})
        if not hasattr(default, option):
            pytest.skip("HCU compiler required")
        assert not getattr(default, option)
        enabled = backend.parse_options({option: True})
        assert getattr(enabled, option) == (arch == "gfx938")
        assert (enabled.hash() != default.hash()) == (arch == "gfx938")


@triton.jit
def _cache_grid(A, B, C, K: tl.constexpr, STEP: tl.constexpr, MASK: tl.constexpr, TEST_B: tl.constexpr):
    m = tl.program_id(0) * 128 + tl.arange(0, 128)
    n = tl.program_id(1) * 128 + tl.arange(0, 128)
    acc = tl.full((128, 128), 0., tl.float32)
    for t in range(K // 128):
        k = t * 128 + tl.arange(0, 128)
        ap = A + m[:, None] * K + k[None, :]
        bp = B + n[None, :] * K + k[:, None]
        if TEST_B:
            bp = B + n[None, :] * (K * STEP) + k[:, None] * STEP
        else:
            ap = A + m[:, None] * (K * STEP) + k[None, :] * STEP
        a = tl.load(ap, mask=m[:, None] < 253, other=0.) if MASK and not TEST_B else tl.load(ap)
        b = tl.load(bp, mask=n[None, :] < 253, other=0.) if MASK and TEST_B else tl.load(bp)
        acc = tl.dot(a, b, acc)
    tl.store(C + m[:, None] * 256 + n[None, :], acc)


@pytest.mark.parametrize("test_b", [False, True])
@pytest.mark.parametrize("k,step,masked,expected", [(1280, 1, False, True), (1280, 2, False, False),
                                                    (1280, 1, True, False), (8192, 1, False, True),
                                                    (8320, 1, False, False)])
def test_fp8_cache_swizzle(gfx938, test_b, k, step, masked, expected):
    sa, sb = (1, step) if test_b else (step, 1)
    a = torch.randn((256, k * sa), device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn((256, k * sb), device="cuda").to(torch.float8_e4m3fn)
    c = torch.full((256, 256), float("nan"), device="cuda")
    f = _cache_grid[(2, 2)](a, b, c, k, step, masked, test_b, num_warps=4, num_stages=2, kpack=2,
                            gemm_buffer_mode="double", fp8_warps_m=1 if test_b else 4, fold_load_to_dot_operand=True,
                            fp8_a_cache_swizzle=not test_b, fp8_b_cache_swizzle=test_b)
    ref = a.float()[:, ::sa] @ b.float()[:, ::sb].T
    if masked:
        if test_b:
            ref[:, 253:] = 0
        else:
            ref[253:] = 0
    torch.testing.assert_close(c, ref, atol=.01, rtol=.01)
    assert ("hcug.fp8_cache_stride" in f.asm["ttgir"]) == expected
    assert (f"i16 {0x4000 | k}," in f.asm["llir"]) == expected
    if expected:
        assert f"0x{(0x4000 | k) << 16:x}" in f.asm["amdgcn"]
        assert re.search(r"buffer_load_dwordx4 (?!.* lds).*offen", f.asm["amdgcn"])
        assert f.n_spills == 0
