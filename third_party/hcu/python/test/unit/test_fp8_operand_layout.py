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
    passes.add_block_pingpong(pm, 2)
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
def _scaled_grid(A, B, C, SA, SB, N: tl.constexpr, MASK: tl.constexpr, BK: tl.constexpr = 128):
    i = tl.program_id(0) * 128
    j = tl.program_id(1) * 256
    m = tl.arange(0, 128)
    n = tl.arange(0, 256)
    acc = tl.full((128, 256), 0., tl.float32)
    for t in range(1280 // BK):
        k = t * BK + tl.arange(0, BK)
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


def _prefetch_options(wm, waves):
    return dict(num_warps=waves, num_stages=2, kpack=2, gemm_buffer_mode="double", fp8_warps_m=wm,
                fold_load_to_dot_operand=True, fold_buffer_offsets=True, fp8_warp_epilogue=True,
                optimize_epilogue=False, fp8_a_cache_swizzle=True, fp8_b_cache_swizzle=True)


def _scaled_grid_source(n):
    from triton.compiler import ASTSource
    sig = dict(zip(_scaled_grid.arg_names, ["*fp8e4nv", "*fp8e4nv", "*bf16", "*fp32", "*fp32"] + ["constexpr"] * 3))
    attrs = {(i, ): [["tt.divisibility", 16], ["tt.pointer_range", 32]] for i in range(5)}
    return ASTSource(_scaled_grid, sig, {"N": n, "MASK": False, "BK": 128}, attrs)


@pytest.mark.parametrize("wm,waves,pack", [(4, 4, 2), (1, 8, 2), (4, 4, 1)])
def test_fp8_prefetch_codegen(monkeypatch, wm, waves, pack):
    monkeypatch.setenv("AMDGCN_USE_BUFFER_OPS", "1")
    target = GPUTarget("hip", "gfx938", 64)
    if not hasattr(make_backend(target).parse_options({}), "fp8_b_cache_swizzle"):
        pytest.skip("HCU compiler required")
    opts = _prefetch_options(wm, waves)
    opts["kpack"] = pack
    for hint in ("none", "local-prefetch"):
        src = _scaled_grid_source(512)
        f = triton.compile(src, target=target, options=dict(opts, schedule_hint=hint))
        prefetched = hint == "local-prefetch"
        assert f.metadata.fp8_prefetched == prefetched
        assert ("hcug.fp8_prefetched = true" in f.asm["ttgir"]) == prefetched
        enabled = prefetched and pack == 2
        assert ("call void @llvm.amdgcn.sched.group.barrier" in f.asm["llir"]) == enabled
        if enabled:
            assert "llvm.loop.unroll.disable" in f.asm["llir"]
            assert "phi <4 x i8>" not in f.asm["llir"]
            assert f.asm["ttgir"].count("hcug.fp8_cache_stride = 1280") == 2
            assert "0x45000000" in f.asm["amdgcn"]
            # The 1x8 grid still exchanges output fragments in the epilogue.
            main, last, _ = f.asm["amdgcn"].rpartition("v_mmac")
            assert last and "ds_write" not in main


@pytest.mark.parametrize("wm,waves", [(4, 4), (1, 8)])
def test_fp8_private_prefetch(gfx938, wm, waves):
    m, n = 128, 512
    a, b = [torch.randn((d, 1280), device="cuda").to(torch.float8_e4m3fn) for d in (m, n)]
    sa, sb = [torch.rand(d, device="cuda") * .06 for d in (m, n)]
    ref = ((a.float() @ b.float().T) * (sa[:, None] * sb[None, :])).bfloat16()
    result = []
    for hint in ("none", "local-prefetch"):
        buf = torch.full((m * n + 512, ), -7., dtype=torch.bfloat16, device="cuda")
        c = buf[256:-256].view(m, n)
        c.fill_(float("nan"))
        f = _scaled_grid[(1, 2)](a, b, c, sa, sb, n, False, schedule_hint=hint, **_prefetch_options(wm, waves))
        torch.testing.assert_close(c, ref, rtol=.01, atol=.01)
        assert (buf[:256] == -7).all() and (buf[-256:] == -7).all()
        assert f.n_spills == 0
        assert ("hcug.fp8_prefetched = true" in f.asm["ttgir"]) == (hint == "local-prefetch")
        result.append(c)
    assert torch.equal(*result)


@pytest.mark.parametrize("wm,waves", [(4, 4), (1, 8)])
@pytest.mark.parametrize("steps", [1, 2, 3, 5, 9, 10, 11])
def test_prefetch_drain(gfx938, wm, waves, steps):
    # Only the final K tile contributes. A missing fill or an early slot
    # overwrite cannot hide behind the tolerance of the other tiles.
    m, n, k = 128, 256, steps * 128
    a, b = [torch.zeros((d, k), device="cuda") for d in (m, n)]
    a[:, -128:] = (1 + torch.arange(m, device="cuda") % 7)[:, None]
    b[:, -128:] = (1 + torch.arange(n, device="cuda") % 5)[:, None]
    expected = 128 * a[:, -1:] * b[:, -1:].T
    a, b = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn)
    buf = torch.full((m * n + 512, ), -7., device="cuda")
    c = buf[256:-256].view(m, n)
    f = _loop[(1, )](a, b, c, m, n, k, 128, 1, 0, schedule_hint="local-prefetch", **_prefetch_options(wm, waves))
    torch.testing.assert_close(c, expected, atol=0., rtol=0.)
    assert (buf[:256] == -7).all() and (buf[-256:] == -7).all()
    assert ("hcug.fp8_prefetched = true" in f.asm["ttgir"]) == (steps > 1)
    if steps >= 5:
        assert "llvm.loop.unroll.disable" in f.asm["llir"]
        assert f.asm["llir"].count("call void @llvm.amdgcn.sched.group.barrier") == 5


@pytest.mark.parametrize("wm,waves", [(4, 4), (1, 8)])
@pytest.mark.parametrize("bk,stride,valid", [(128, 1, 123), (128, 2, 0)])
def test_prefetch_guards(gfx938, wm, waves, bk, stride, valid):
    m, n, k = 128, 128, 1280
    a = torch.randn((m, k), device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn((n, k * stride), device="cuda").to(torch.float8_e4m3fn)
    c = torch.full((m, n), float("nan"), device="cuda")
    f = _loop[(1, )](a, b, c, m, n, k, bk, stride, valid, schedule_hint="local-prefetch",
                     **_prefetch_options(wm, waves))
    ref = a.cpu().float() @ b.cpu().float()[:, ::stride].T
    if valid:
        ref[valid:] = 0
    torch.testing.assert_close(c.cpu(), ref, atol=.01, rtol=.01)
    # A loop-invariant mask is safe on the shared operand only.
    enabled = bool(valid) and wm == 1
    assert ("hcug.fp8_prefetched" in f.asm["ttgir"]) == enabled
    if not enabled:
        assert "call void @llvm.amdgcn.sched.group.barrier" not in f.asm["llir"]


@triton.jit
def _prefetch_pair(A, B, C, D, E, F, REVERSE: tl.constexpr):
    if REVERSE:
        _loop(D, E, F, 128, 128, 1280, 128, 1, 119)
    _loop(A, B, C, 128, 128, 1280, 128, 1, 0)
    if not REVERSE:
        _loop(D, E, F, 128, 128, 1280, 128, 1, 119)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("mode", ["single", "double"])
def test_mixed_prefetch_loops(gfx938, reverse, mode):

    def inputs():
        a, b = [torch.randn((d, 1280), device="cuda").to(torch.float8_e4m3fn) for d in (128, 128)]
        c = torch.full((128, 128), float("nan"), device="cuda")
        return a, b, c

    a, b, c = inputs()
    d, e, f = inputs()
    # The masked A tile stays double buffered when it is shared. The
    # other loop can reuse a single slot, in either program order.
    opts = _prefetch_options(1, 8) if mode == "single" else _prefetch_options(4, 4)
    opts["gemm_buffer_mode"] = mode
    compiled = _prefetch_pair[(1, )](a, b, c, d, e, f, reverse, schedule_hint="local-prefetch", **opts)
    for x, y, z, valid in [(a, b, c, 128), (d, e, f, 119)]:
        ref = x.cpu().float() @ y.cpu().float().T
        ref[valid:] = 0
        torch.testing.assert_close(z.cpu(), ref, atol=.01, rtol=.01)
    if mode == "single":
        md = compiled.metadata
        assert md.fp8_prefetched and md.fp8_lds_slots == -1
        assert md.fp8_protected_loops == md.fp8_scheduled_loops == 0
        assert "schedule:unknown_or_mixed_lds_slots" in md.fp8_pipeline_fallback
        assert "call void @llvm.amdgcn.sched.group.barrier" not in compiled.asm["llir"]
        return
    assert compiled.asm["llir"].count("call void @llvm.amdgcn.sched.group.barrier") == 5
    assert compiled.asm["ttgir"].count("hcug.fp8_cache_stride = 1280") == 2


@triton.jit
def _two_dots(A, B, D, C, F, UNROLL: tl.constexpr, DUAL: tl.constexpr):
    m = tl.arange(0, 64)
    n = tl.arange(0, 128)
    acc = tl.full((64, 128), 0., tl.float32)
    acc2 = tl.full((64, 128), 0., tl.float32)
    for i in tl.range(0, 10, loop_unroll_factor=UNROLL):
        k = i * 128 + tl.arange(0, 128)
        a = tl.load(A + m[:, None] * 1280 + k[None, :])
        b = tl.load(B + n[None, :] * 1280 + k[:, None])
        acc = tl.dot(a, b, acc)
        if DUAL:
            d = tl.load(D + m[:, None] * 1280 + k[None, :])
            acc2 = tl.dot(d, b, acc2)
    tl.store(C + m[:, None] * 128 + n[None, :], acc)
    if DUAL:
        tl.store(F + m[:, None] * 128 + n[None, :], acc2)


@pytest.mark.parametrize("unroll,dual", [(1, True), (1, False), (2, False)])
def test_extra_prefetch_multi_dot(gfx938, unroll, dual):
    a, b, d = [torch.randn((x, 1280), device="cuda").to(torch.float8_e4m3fn) for x in (64, 128, 64)]
    c, f = [torch.full((64, 128), float("nan"), device="cuda") for _ in range(2)]
    kernel = _two_dots[(1, )](a, b, d, c, f, unroll, dual, schedule_hint="local-prefetch", **_prefetch_options(4, 4))
    torch.testing.assert_close(c.cpu(), a.cpu().float() @ b.cpu().float().T, atol=.01, rtol=.01)
    if dual:
        torch.testing.assert_close(f.cpu(), d.cpu().float() @ b.cpu().float().T, atol=.01, rtol=.01)
    if dual or unroll == 2:
        assert "hcug.fp8_prefetched" not in kernel.asm["ttgir"]
        assert "call void @llvm.amdgcn.sched.group.barrier" not in kernel.asm["llir"]


@pytest.mark.parametrize("wm,waves", [(4, 4), (1, 8)])
@pytest.mark.parametrize("bk", [32, 64, 128, 256])
@pytest.mark.parametrize("mode", ["single", "double"])
def test_asymmetric_panels(gfx938, wm, waves, bk, mode):
    m, n, k = 128, 128, bk * 5
    a, b = [torch.randn((d, k), device="cuda").to(torch.float8_e4m3fn) for d in (m, n)]
    c = torch.full((m, n), float("nan"), device="cuda")
    opts = _prefetch_options(wm, waves)
    opts["gemm_buffer_mode"] = mode
    f = _loop[(1, )](a, b, c, m, n, k, bk, 1, 0, schedule_hint="local-prefetch", **opts)
    torch.testing.assert_close(c.cpu(), a.cpu().float() @ b.cpu().float().T, atol=.01, rtol=.01)
    assert "hcug.fp8_prefetched" in f.asm["ttgir"]
    if mode == "double":
        assert f.metadata.fp8_lds_slots == 2
    if bk == 32:
        assert "kWidth = 8" in f.asm["ttgir"]
    if mode == "single" and bk >= 128:
        assert f.metadata.fp8_lds_slots == 1
        assert "gpu.barrier" in f.asm["ttgir"]
        # Kernel-wide LDS includes scratch used by the FP32 store.
        assert "ttg.memdesc<1x128x" in f.asm["ttgir"] or f"ttg.memdesc<1x{bk}x128x" in f.asm["ttgir"]


@pytest.mark.parametrize("bk", [64, 128, 256])
def test_prefetch_issue_groups(gfx938, bk):
    a, b = [torch.randn((d, 1280), device="cuda").to(torch.float8_e4m3fn) for d in (128, 256)]
    c = torch.empty((128, 256), device="cuda", dtype=torch.bfloat16)
    sa, sb = [torch.rand(d, device="cuda") * .06 for d in (128, 256)]
    f = _scaled_grid[(1, 1)](a, b, c, sa, sb, 256, False, bk, schedule_hint="local-prefetch", **_prefetch_options(1, 8))
    ref = ((a.float() @ b.float().T) * (sa[:, None] * sb[None, :])).bfloat16()
    torch.testing.assert_close(c, ref, atol=.01, rtol=.01)
    assert f.asm["llir"].count("call void @llvm.amdgcn.sched.group.barrier") == 2 * (bk // 64) + 1


@triton.jit
def _matrix_ring(A, B, C, K: tl.constexpr):
    m = tl.arange(0, 64)
    acc = tl.full((64, 64), 0., tl.float32)
    for i in range(K // 128):
        k = i * 128 + tl.arange(0, 128)
        a = tl.load(A + m[:, None] * K + k[None, :])
        b = tl.load(B + k[:, None] * 64 + m[None, :])
        acc = tl.dot(a, b, acc)
    tl.store(C + m[:, None] * 64 + m[None, :], acc)


@pytest.mark.parametrize("wm", [0, 1, 4])
@pytest.mark.parametrize("steps", [5, 10])
def test_matrix_ring(gfx938, wm, steps):
    k = steps * 128
    a = torch.randn((64, k), device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn((k, 64), device="cuda").to(torch.float8_e4m3fn)
    c = torch.full((64, 64), float("nan"), device="cuda")
    f = _matrix_ring[(1, )](a, b, c, k, num_warps=4, num_stages=2, kpack=1, fp8_warps_m=wm, lds_dot_operands=True,
                            gemm_buffer_mode="double")
    torch.testing.assert_close(c.cpu(), a.cpu().float() @ b.cpu().float(), atol=.01, rtol=.01)
    assert f.metadata.fp8_matrix_reads == f.asm["amdgcn"].count("ds_read_m32x32_b8") > 0
    assert f.n_spills == 0


@pytest.mark.parametrize("wm,waves", [(4, 4), (1, 8)])
@pytest.mark.parametrize("mode", ["single", "double"])
def test_asymmetric_pingpong(gfx938, monkeypatch, wm, waves, mode):
    monkeypatch.delenv("TRITON_HIP_USE_BLOCK_PINGPONG", raising=False)
    a, b = [torch.randn((d, 1280), device="cuda").to(torch.float8_e4m3fn) for d in (128, 256)]
    c = torch.empty((128, 256), device="cuda", dtype=torch.bfloat16)
    sa, sb = [torch.rand(d, device="cuda") * .06 for d in (128, 256)]
    opts = _prefetch_options(wm, waves)
    opts["gemm_buffer_mode"] = mode

    def launch(enabled):
        return _scaled_grid[(1, 1)](a, b, c, sa, sb, 256, False, use_block_pingpong=enabled, **opts)

    disabled = launch(False)
    assert not disabled.metadata.fp8_asymmetric_pingpong
    f = launch(True)
    assert f.hash != disabled.hash
    assert launch(True) is f
    ref = ((a.float() @ b.float().T) * (sa[:, None] * sb[None, :])).bfloat16()
    torch.testing.assert_close(c, ref, atol=.01, rtol=.01)
    # The pingpong transform runs before single-slot contraction.
    if mode == "single":
        assert f.metadata.fp8_lds_slots == 1
        assert not f.metadata.fp8_asymmetric_pingpong
        assert "gpu.barrier" in f.asm["ttgir"]
    else:
        assert f.metadata.fp8_lds_slots == 2
        assert "s_setprio" in f.asm["amdgcn"]
        assert f.metadata.fp8_asymmetric_pingpong
    # A legal schedule can still spill. Report the actual allocation.
    spills = re.search(r"\.vgpr_spill_count:\s+(\d+)", f.asm["amdgcn"])
    assert f.metadata.hcu_vgpr_spill_count == int(spills[1])


@pytest.mark.parametrize("steps", [2, 5, 10, 11])
@pytest.mark.parametrize("wm,waves", [(4, 4), (1, 8)])
def test_paired_rounds(gfx938, steps, wm, waves):
    k = 128 * steps
    a, b = [torch.randn((d, k), device="cuda").to(torch.float8_e4m3fn) for d in (128, 256)]
    ref = a.cpu().float() @ b.cpu().float().T
    results = []
    for unroll in (1, 2):
        buf = torch.full((128 * 256 + 512, ), -7., device="cuda")
        c = buf[256:-256].view(128, 256)
        f = _loop[(1, )](a, b, c, 128, 256, k, 128, 1, 0, schedule_hint="local-prefetch", fp8_prefetch_unroll=unroll,
                         **_prefetch_options(wm, waves))
        torch.testing.assert_close(c.cpu(), ref, atol=.01, rtol=.01)
        assert (buf[:256] == -7).all() and (buf[-256:] == -7).all()
        results.append(c)
        if unroll == 1 or steps == 2:
            assert f.metadata.fp8_paired_loops == 0
        if steps >= 5 and unroll == 2:
            assert f.metadata.fp8_paired_loops == 1
            assert "llvm.loop.unroll.disable" in f.asm["llir"]
            assert f.metadata.fp8_schedule_hints == (15 if steps % 2 == 0 else 10)
    assert torch.equal(*results)


def test_block_pingpong_option(monkeypatch):
    monkeypatch.delenv("TRITON_HIP_USE_BLOCK_PINGPONG", raising=False)
    backend = make_backend(GPUTarget("hip", "gfx938", 64))
    default = backend.parse_options({})
    if not hasattr(default, "fp8_prefetch_unroll"):
        pytest.skip("HCU compiler required")
    assert default.use_block_pingpong is None
    assert backend.parse_options({"use_block_pingpong": None}).hash() == default.hash()
    hashes = {default.hash()}
    for value in (True, False):
        opts = backend.parse_options({"use_block_pingpong": value})
        assert opts.use_block_pingpong is value
        assert backend.parse_options(vars(opts).copy()).hash() == opts.hash()
        hashes.add(opts.hash())
    assert len(hashes) == 3
    for bad in (0, 1, "false"):
        with pytest.raises(ValueError, match="use_block_pingpong"):
            backend.parse_options({"use_block_pingpong": bad})


@pytest.mark.parametrize("name", ["use_block_pingpong", "use_in_thread_transpose", "use_async_copy"])
def test_hcu_pipeline_snapshot(monkeypatch, name):
    backend = make_backend(GPUTarget("hip", "gfx938", 64))
    if not hasattr(backend.parse_options({}), "env_options_resolved"):
        pytest.skip("HCU compiler required")
    env = "TRITON_HIP_" + name.upper()
    monkeypatch.setenv(env, "0")
    before = {}
    backend.set_env_option_defaults(before)
    monkeypatch.setenv(env, "1")
    after = {}
    backend.set_env_option_defaults(after)
    assert before != after
    frozen = backend.parse_options(before)
    assert getattr(frozen, name) is False
    assert backend.parse_options(vars(frozen).copy()).hash() == frozen.hash()
    current = backend.parse_options({})
    assert getattr(current, name) is True
    assert current.hash() != frozen.hash()
    assert current.hash() == backend.parse_options(after).hash()
    with pytest.raises(ValueError, match=name):
        backend.parse_options({name: "false"})


def test_block_pingpong_jit_cache(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    target = GPUTarget("hip", "gfx938", 64)
    if not hasattr(make_backend(target).parse_options({}), "env_options_resolved"):
        pytest.skip("HCU compiler required")
    driver = SimpleNamespace(get_current_target=lambda: target, get_current_device=lambda: 0,
                             get_current_stream=lambda device: 0)
    monkeypatch.setattr(triton.runtime.driver, "_active", driver)
    monkeypatch.setattr(_scaled_grid, "device_caches", _scaled_grid.device_caches.copy())
    _scaled_grid.device_caches.clear()
    monkeypatch.setenv("AMDGCN_USE_BUFFER_OPS", "1")
    env = "TRITON_HIP_USE_BLOCK_PINGPONG"
    monkeypatch.delenv(env, raising=False)

    def warmup():
        return _scaled_grid.warmup(torch.float8_e4m3fn, torch.float8_e4m3fn, torch.bfloat16, torch.float32,
                                   torch.float32, 256, False, grid=(1, 1), use_block_pingpong=False,
                                   **_prefetch_options(4, 4))

    specializations = []

    def capture(**kwargs):
        specializations.append(kwargs["compile"]["specialization_data"])

    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", capture)
    # Delay compilation until after the process override changes.
    gate = Event()
    with ThreadPoolExecutor(max_workers=1) as pool, triton.AsyncCompileMode(pool):
        pool.submit(gate.wait, 30)
        try:
            pending = warmup()
        finally:
            monkeypatch.setenv(env, "1")
            gate.set()
    disabled = pending.result()
    assert not disabled.metadata.fp8_asymmetric_pingpong
    enabled = warmup()
    assert enabled.metadata.fp8_asymmetric_pingpong
    assert warmup() is enabled
    monkeypatch.delenv(env)
    assert warmup() is disabled
    assert len(specializations) == 2

    # A serialized specialization retains its original key and schedule.
    monkeypatch.setenv(env, "1")
    _scaled_grid.device_caches[0][0].clear()
    restored = _scaled_grid.preload(specializations[0])
    assert not restored.metadata.fp8_asymmetric_pingpong
    monkeypatch.delenv(env)
    assert warmup() is restored


def test_block_pingpong_codegen(monkeypatch):
    monkeypatch.setenv("AMDGCN_USE_BUFFER_OPS", "1")
    monkeypatch.delenv("TRITON_HIP_USE_BLOCK_PINGPONG", raising=False)
    target = GPUTarget("hip", "gfx938", 64)
    if not hasattr(make_backend(target).parse_options({}), "fp8_prefetch_unroll"):
        pytest.skip("HCU compiler required")
    src = _scaled_grid_source(256)
    opts = _prefetch_options(4, 4)

    def compile_kernel(**kwargs):
        return triton.compile(src, target=target, options=dict(opts, **kwargs))

    assert not compile_kernel().metadata.fp8_asymmetric_pingpong
    enabled = compile_kernel(use_block_pingpong=True)
    disabled = compile_kernel(use_block_pingpong=False)
    assert enabled.metadata.fp8_asymmetric_pingpong
    assert not disabled.metadata.fp8_asymmetric_pingpong
    assert enabled.hash != disabled.hash
    assert compile_kernel(use_block_pingpong=True).hash == enabled.hash
    for override in (False, True):
        monkeypatch.setenv("TRITON_HIP_USE_BLOCK_PINGPONG", str(int(override)))
        assert compile_kernel(use_block_pingpong=not override).metadata.fp8_asymmetric_pingpong is override


def test_prefetch_unroll_option():
    backend = make_backend(GPUTarget("hip", "gfx938", 64))
    if not hasattr(backend.parse_options({}), "fp8_prefetch_unroll"):
        pytest.skip("HCU compiler required")
    for bad in (0, True, -1, 129, 2.0):
        with pytest.raises(ValueError, match="fp8_prefetch_unroll"):
            backend.parse_options({"fp8_prefetch_unroll": bad})


def test_pipeline_fallback_metadata(monkeypatch):
    monkeypatch.setenv("AMDGCN_USE_BUFFER_OPS", "1")
    target = GPUTarget("hip", "gfx938", 64)
    if not hasattr(make_backend(target).parse_options({}), "fp8_prefetch_unroll"):
        pytest.skip("HCU compiler required")
    opts = _prefetch_options(4, 4)
    opts.update(schedule_hint="local-prefetch", fp8_prefetch_unroll=2, gemm_buffer_mode="single")
    src = _scaled_grid_source(512)
    f = triton.compile(src, target=target, options=opts)
    assert f.metadata.fp8_lds_slots == 1
    assert f.metadata.fp8_prefetched and not f.metadata.fp8_paired_loops
    assert "unroll:" in f.metadata.fp8_pipeline_fallback
    assert "gpu.barrier" in f.asm["ttgir"]


@triton.jit
def _long_grid(A, B, C, SA, SB, N: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, K: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0., tl.float32)
    for i in range(K // BK):
        k = i * BK + tl.arange(0, BK)
        a = tl.load(A + m[:, None] * K + k[None, :])
        b = tl.load(B + n[None, :] * K + k[:, None])
        acc = tl.dot(a, b, acc)
    scale = tl.load(SA + m)[:, None] * tl.load(SB + n)[None, :]
    tl.store(C + m[:, None] * N + n[None, :], (acc * scale).to(tl.bfloat16))


@pytest.mark.parametrize("bk,factor,short_n", [
    (128, 3, None),
    (128, 5, None),
    (64, 127, None),
    (128, 5, 4096),
    (128, 5, 32768),
])
def test_scoped_rounds(gfx938, bk, factor, short_n):
    # Nine steady-state rounds with factor five peel four iterations.
    # The remaining group has no backedge to protect the drain.
    m, n, k = (16, short_n, 1280) if short_n else (512, 5120, 8192)
    bm, bn, waves = (16, 64, 4) if short_n else (128, 256, 8)
    a, b = [torch.randn((d, k), device="cuda").to(torch.float8_e4m3fn) for d in (m, n)]
    sa, sb = [torch.rand(d, device="cuda") * .06 for d in (m, n)]
    buf = torch.full((m * n + 2 * n, ), -7., dtype=torch.bfloat16, device="cuda")
    c = buf[n:-n].view(m, n)
    opts = _prefetch_options(1, waves)
    opts["schedule_hint"] = "local-prefetch"
    ref = torch.empty_like(c)
    grid = (m // bm, n // bn)
    _long_grid[grid](a, b, ref, sa, sb, n, bk, bm, bn, k, **opts)
    for _ in range(3):
        c.fill_(float("nan"))
        f = _long_grid[grid](a, b, c, sa, sb, n, bk, bm, bn, k, fp8_prefetch_unroll=factor, **opts)
        assert torch.equal(c, ref)
        assert (buf[:n] == -7).all() and (buf[-n:] == -7).all()
    assert f.metadata.fp8_lds_slots == 2 and f.metadata.fp8_paired_loops == 1
    scopes = re.findall(r"call void @llvm.experimental.noalias.scope.decl\(metadata !(\d+)\)", f.asm["llir"])
    assert len(scopes) == len(set(scopes)) == factor + (k // bk - 1) % factor
    if (k // bk - 1) // factor == 1:
        assert "br i1 true" in f.asm["llir"]
    if factor == k // bk - 1:
        # The last panel must be read before waves reuse LDS for writeback.
        before_store = f.asm["amdgcn"].split("ds_write", 1)[0]
        assert "ds_read" in before_store and "s_barrier" in before_store.rsplit("ds_read", 1)[1]


@pytest.mark.parametrize("wm,waves", [(1, 8), (4, 4)])
@pytest.mark.parametrize("bk,mode,factor", [
    (32, "double", 1),
    (64, "double", 3),
    (128, "single", 1),
    (256, "single", 1),
])
def test_prefetch_schedule_boundaries(gfx938, wm, waves, bk, mode, factor):
    # Exercise a compact loop previously unrolled by O3 and the two possible
    # operand orientations. Integer FP8 values make races visible without atol.
    m = n = 128
    k = 10 * bk
    a, b = [torch.randint(-3, 4, (d, k), device="cuda").to(torch.float8_e4m3fn) for d in (m, n)]
    ref = a.cpu().float() @ b.cpu().float().T
    buf = torch.full((m * n + 512, ), -7., device="cuda")
    c = buf[256:-256].view(m, n)
    opts = _prefetch_options(wm, waves)
    opts.update(gemm_buffer_mode=mode, schedule_hint="local-prefetch", fp8_prefetch_unroll=factor)
    for _ in range(8):
        c.fill_(float("nan"))
        f = _loop[(1, )](a, b, c, m, n, k, bk, 1, 0, **opts)
        torch.testing.assert_close(c.cpu(), ref, atol=0., rtol=0.)
    assert (buf[:256] == -7).all() and (buf[-256:] == -7).all()
    md = f.metadata
    assert md.fp8_prefetched
    # A dwordx2 load can be paired into a single DS instruction. Do not
    # assume one scheduler group entry per IR read for that lowering.
    if bk == 32:
        assert md.fp8_protected_loops == md.fp8_scheduled_loops == 0
        assert md.fp8_schedule_hints == 0
        return
    assert md.fp8_protected_loops == md.fp8_scheduled_loops == 1
    assert md.fp8_paired_loops == int(factor > 1)
    assert md.fp8_schedule_hints == (2 * (bk // 64) + 1) * factor
    assert md.hcu_vgpr_spill_count == 0
    if mode == "single":
        assert md.fp8_lds_slots == 1
        # Check the machine schedule, not just LLVM IR: the last LDS
        # read must precede release and the first refill must follow it.
        asm = f.asm["amdgcn"]
        loop = asm.split("Inner Loop Header", 1)[1].split("s_cbranch", 1)[0]
        before, current, refill = loop.split("s_barrier")
        assert "ds_read" in current and "ds_read" not in before + refill
        assert "lgkmcnt(0)" in current.rsplit("ds_read", 1)[1]
        copies = r"buffer_load\w*[^\n]*\blds\b"
        assert re.search(copies, refill) and not re.search(copies, before + current)
