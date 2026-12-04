from pathlib import Path

import pytest
import torch
import triton
import triton.language as tl


@triton.jit
def masked_buffer_kernel(a, b):
    x = tl.arange(0, 128)
    value = tl.load(a + x, mask=x < 117, other=-7)
    tl.store(b + x, value, mask=x < 121)


@pytest.mark.parametrize("explicit_env", [False, True])
def test_buffer_descriptor_lowering_and_execution(explicit_env, monkeypatch, device):
    if explicit_env:
        monkeypatch.setenv("AMDGCN_USE_BUFFER_OPS", "1")
    else:
        monkeypatch.delenv("AMDGCN_USE_BUFFER_OPS", raising=False)

    src = torch.arange(140, dtype=torch.int32, device=device)
    dst = torch.full_like(src, -19)
    kernel = masked_buffer_kernel[(1, )](src[3:], dst[5:])

    llir = kernel.asm["llir"]
    amdgcn = kernel.asm["amdgcn"]
    assert "llvm.amdgcn.make.buffer.rsrc" not in llir
    assert "ptr addrspace(8)" in llir
    assert "llvm.amdgcn.raw.ptr.buffer.load" in llir
    assert "buffer_load_" in amdgcn
    assert "buffer_store_" in amdgcn

    expected = torch.full_like(src, -19)
    expected[5:122] = src[3:120]
    expected[122:126] = -7
    torch.testing.assert_close(dst, expected)


def test_buffer_descriptor_tle_raw_skips_dcc(device):
    tle_raw = pytest.importorskip("triton.experimental.tle.language.raw")
    raw_mod = pytest.importorskip("triton.experimental.tle.raw")
    raw_src = (Path(__file__).resolve().parents[3] / "tutorials/tle/raw/hip/01-vector-add.cu")
    if not raw_src.is_file():
        pytest.skip("HIP tle.raw tutorial source is unavailable")

    @raw_mod.dialect(name="cuda", file=raw_src)
    def raw_add(*args, **kwargs):
        ...

    @triton.jit
    def raw_with_buffer_kernel(a, b, out, copied, n, WITH_BUFFER: tl.constexpr):
        tle_raw.call(raw_add, [out, a, b, n])
        if WITH_BUFFER:
            idx = tl.arange(0, 128)
            tl.store(copied + idx, tl.load(a + idx))

    a = torch.randn(128, device=device, dtype=torch.float32)
    b = torch.randn_like(a)
    copied = torch.empty_like(a)

    for with_buffer in (False, True):
        out = torch.full_like(a, float("nan"))
        kernel = raw_with_buffer_kernel[(1, )](a, b, out, copied, a.numel(), with_buffer)
        assert kernel.metadata.hcu_tle_raw
        torch.testing.assert_close(out, a + b)
        if with_buffer:
            assert "buffer_store_" in kernel.asm["amdgcn"]
            assert not kernel.metadata.hcu_raw_dcc
            torch.testing.assert_close(copied, a)
