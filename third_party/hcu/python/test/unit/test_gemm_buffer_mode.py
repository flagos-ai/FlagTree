"""gfx938 opt-in direct-to-LDS scheduling and fallback coverage."""
import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import make_backend


@pytest.mark.parametrize("arch", ["gfx936", "gfx942", "gfx950", "gfx938"])
def test_mode_gate(arch):
    backend = make_backend(GPUTarget("hip", arch, 64))
    if not hasattr(backend.parse_options({}), "gemm_buffer_mode"):
        pytest.skip("requires HCU backend")
    for mode in ("sync", "single", "double", "auto"):
        options = backend.parse_options({"gemm_buffer_mode": mode})
        assert options.gemm_buffer_mode == (mode if arch == "gfx938" else "default")
    assert backend.parse_options({"wasp_enabled": True, "gemm_buffer_mode": "single"}).gemm_buffer_mode == "default"
    with pytest.raises(ValueError, match="gemm_buffer_mode"):
        backend.parse_options({"gemm_buffer_mode": "invalid"})


@triton.jit
def _probe(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, STRIDE: tl.constexpr):
    i = tl.arange(0, 128)
    acc = tl.full((128, 128), 0., tl.float32)
    for t in range(tl.cdiv(K, 128)):
        k = t * 128 + tl.arange(0, 128)
        ap = A + i[:, None] * K + k[None, :]
        bp = B + (i[None, :] * K + k[:, None]) * STRIDE
        if M == 128 and N == 128 and K % 128 == 0:
            a = tl.load(ap)
            b = tl.load(bp)
        else:
            a = tl.load(ap, (i[:, None] < M) & (k[None, :] < K), 0.)
            b = tl.load(bp, (i[None, :] < N) & (k[:, None] < K), 0.)
        acc = tl.dot(a, b, acc)
    tl.store(C + i[:, None] * N + i[None, :], acc, (i[:, None] < M) & (i[None, :] < N))


@pytest.mark.parametrize("m,n,k,stride", [(128, 128, 1280, 1), (111, 128, 1280, 1), (128, 117, 1280, 1),
                                          (128, 128, 1157, 1), (119, 115, 1193, 1), (128, 128, 1280, 2)])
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
    for mode in ("default", "double", "single", "auto"):
        out.fill_(float("nan"))
        fn = _probe[(1, )](a, b, out, m, n, k, stride, num_warps=8, num_stages=2, kpack=2, gemm_buffer_mode=mode)
        torch.testing.assert_close(out, ref, atol=.01, rtol=.01)
        assert (storage[:256] == -7).all() and (storage[-256:] == -7).all()
        ir = fn.asm["ttgir"]
        if (m, n, k, stride) == (128, 128, 1280, 1) and mode in ("single", "auto"):
            assert "hcug.linear_row" in ir and "gpu.barrier" in ir
            assert fn.metadata.shared == 32768 and fn.n_spills == 0
            assert "ds_bpermute" not in fn.asm["amdgcn"]
            assert any("buffer_load_dwordx4" in x and " lds" in x for x in fn.asm["amdgcn"].splitlines())
        elif (m, n, k) == (128, 128, 1280) and mode != "default":
            # Address folding is independent of the number of LDS slots.
            # Strided B cannot use the proof, but contiguous A still can.
            copies = [line for line in ir.splitlines() if "hcug.linear_row" in line]
            assert copies and all("hcug.buffer_load_to_local" in line for line in copies)
            if stride == 2:
                assert all("buffer_load_to_local %A[" in line for line in copies)
            else:
                assert fn.metadata.shared == 65536 and fn.n_spills == 0
                assert "ds_bpermute" not in fn.asm["amdgcn"]
        else:
            assert "hcug.linear_row" not in ir
