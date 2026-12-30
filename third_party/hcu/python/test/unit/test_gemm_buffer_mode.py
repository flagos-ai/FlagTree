"""gfx938 opt-in direct-to-LDS scheduling and fallback coverage."""
import subprocess
from pathlib import Path

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import make_backend


@pytest.mark.parametrize("arch", ["gfx936", "gfx942", "gfx950", "gfx938"])
def test_mode_gate(arch):
    backend = make_backend(GPUTarget("hip", arch, 64))
    baseline = backend.parse_options({})
    if not hasattr(baseline, "gemm_buffer_mode"):
        pytest.skip("requires HCU backend")
    assert baseline.gemm_buffer_mode == "default"
    assert backend.parse_options({"gemm_buffer_mode": "default"}).hash() == baseline.hash()
    keys = {baseline.hash()}
    for mode in ("sync", "single", "double", "auto"):
        options = backend.parse_options({"gemm_buffer_mode": mode})
        assert options.gemm_buffer_mode == (mode if arch == "gfx938" else "default")
        keys.add(options.hash())
    assert len(keys) == (5 if arch == "gfx938" else 1)
    assert backend.parse_options({"wasp_enabled": True, "gemm_buffer_mode": "single"}).gemm_buffer_mode == "default"
    with pytest.raises(ValueError, match="gemm_buffer_mode"):
        backend.parse_options({"gemm_buffer_mode": "invalid"})


@pytest.mark.parametrize("arch,mode,stages,wait,prefix", [
    ("gfx938", "single", 2, 0, "CHECK"),
    ("gfx938", "auto", 2, 0, "CHECK"),
    ("gfx938", "double", 2, 0, "KEEP"),
    ("gfx938", "single", 3, 0, "KEEP"),
    ("gfx938", "single", 2, 1, "KEEP"),
    ("gfx936", "single", 2, 0, "KEEP"),
])
def test_staging_ir(arch, mode, stages, wait, prefix):
    from python.build_helpers import get_cmake_dir

    triton_opt = get_cmake_dir() / "third_party/hcu/bin/triton-opt"
    filecheck = Path(triton.__file__).parent / "FileCheck"
    test = Path(__file__).resolve().parents[3] / "test/TritonHCUGPU/optimize-fp8-staging.mlir"
    # Change only the loop wait, leaving the final drain unchanged.
    source = test.read_text().replace("num_inst = 0 : i32", f"num_inst = {wait} : i32", 1)
    options = f"arch-generation-name={arch} buffer-mode={mode} num-stages={stages}"
    staging = f"tritonhcugpu-optimize-fp8-staging{{{options}}}"
    # Running the pass twice must not insert a second barrier.
    pipeline = f"builtin.module({staging},{staging})"
    output = subprocess.check_output([triton_opt, "-verify-each", f"--pass-pipeline={pipeline}"], input=source.encode())
    subprocess.run([filecheck, test, f"--check-prefix={prefix}"], input=output, check=True)


@triton.jit
def _probe(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, STRIDE: tl.constexpr, TILE: tl.constexpr = 128):
    i = tl.arange(0, TILE)
    acc = tl.full((TILE, TILE), 0., tl.float32)
    for t in range(tl.cdiv(K, 128)):
        k = t * 128 + tl.arange(0, 128)
        ap = A + i[:, None] * K + k[None, :]
        bp = B + (i[None, :] * K + k[:, None]) * STRIDE
        if M == TILE and N == TILE and K % 128 == 0:
            a = tl.load(ap)
            b = tl.load(bp)
        else:
            a = tl.load(ap, (i[:, None] < M) & (k[None, :] < K), 0.)
            b = tl.load(bp, (i[None, :] < N) & (k[:, None] < K), 0.)
        acc = tl.dot(a, b, acc)
    tl.store(C + i[:, None] * N + i[None, :], acc, (i[:, None] < M) & (i[None, :] < N))


@pytest.mark.parametrize("m,n,k,stride", [(64, 64, 1280, 1), (128, 128, 1280, 1), (111, 128, 1280, 1),
                                          (128, 117, 1280, 1), (128, 128, 1157, 1), (119, 115, 1193, 1),
                                          (128, 128, 1280, 2)])
def test_staging(m, n, k, stride, monkeypatch):
    if not torch.cuda.is_available() or triton.runtime.driver.active.get_current_target().arch != "gfx938":
        pytest.skip("requires gfx938")
    monkeypatch.setenv("AMDGCN_USE_BUFFER_OPS", "1")
    torch.manual_seed(71)
    a = torch.randn(m, k, device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn(n, k * stride, device="cuda").to(torch.float8_e4m3fn)
    ref = a.float() @ b[:, ::stride].float().T
    storage = torch.full((m * n + 512, ), -7., device="cuda")
    out = storage[256:-256].view(m, n)
    tile = triton.next_power_of_2(max(m, n))
    for mode in ("default", "sync", "double", "single", "auto"):
        out.fill_(float("nan"))
        fn = _probe[(1, )](a, b, out, m, n, k, stride, tile, num_warps=8, num_stages=2, kpack=2, gemm_buffer_mode=mode)
        torch.testing.assert_close(out, ref, atol=.01, rtol=.01)
        assert (storage[:256] == -7).all() and (storage[-256:] == -7).all()
        ir = fn.asm["ttgir"]
        if mode == "sync":
            assert "hcug.buffer_load_to_local" not in ir
        if mode in ("default", "sync") or m != tile or n != tile or k % 128:
            assert "hcug.linear_row" not in ir
            continue

        # Address folding is independent of the number of LDS slots.
        copies = [line for line in ir.splitlines() if "hcug.linear_row" in line]
        assert copies and all("hcug.buffer_load_to_local" in line for line in copies)
        if stride == 2:
            assert all("buffer_load_to_local %A[" in line for line in copies)
            continue

        # Each FP8 slot holds A and B. Auto keeps two slots at 16 KiB
        # (tile 64) and reuses one at 32 KiB (tile 128).
        single = mode == "single" or (mode == "auto" and tile == 128)
        slot_bytes = 2 * tile * 128
        assert fn.metadata.shared == slot_bytes * (1 if single else 2)
        assert fn.n_spills == 0
        assert "ds_bpermute" not in fn.asm["amdgcn"]
        if single:
            assert "gpu.barrier" in ir
            assert any("buffer_load_dwordx4" in x and " lds" in x for x in fn.asm["amdgcn"].splitlines())
