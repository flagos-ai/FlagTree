from pathlib import Path
import subprocess

import pytest
import torch
import triton
import triton.language as tl
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
from triton.backends.hcu import compiler_hcu
from triton.compiler import ASTSource

HIPBackend = compiler_hcu.HIPBackend

SAMPLE_TLE_ONLY_LLIR = """\
define amdgpu_kernel void @tle_only_kernel(ptr addrspace(1) %out) {
entry:
  store i32 7, ptr addrspace(1) %out, align 4
  ret void
}
"""

SAMPLE_TLE_WITH_BUFFER_LLIR = """\
define amdgpu_kernel void @tle_buffer_kernel(i128 %desc, ptr addrspace(1) %out) {
entry:
  %rsrc = inttoptr i128 %desc to ptr addrspace(8)
  %val = call i32 @llvm.amdgcn.raw.ptr.buffer.load.i32(ptr addrspace(8) %rsrc, i32 0, i32 0, i32 0)
  store i32 %val, ptr addrspace(1) %out, align 4
  ret void
}

declare i32 @llvm.amdgcn.raw.ptr.buffer.load.i32(ptr addrspace(8), i32, i32, i32)
"""

SAMPLE_TLE_WITH_HCU_INTRINSIC_LLIR = """\
define amdgpu_kernel void @tle_hcu_intrinsic_kernel(ptr addrspace(1) %out) {
entry:
  call void @llvm.hcu.nop()
  store i32 7, ptr addrspace(1) %out, align 4
  ret void
}

declare void @llvm.hcu.nop()
"""


@triton.jit
def masked_buffer_kernel(a, b):
    x = tl.arange(0, 128)
    value = tl.load(a + x, mask=x < 117, other=-7)
    tl.store(b + x, value, mask=x < 121)


@pytest.mark.parametrize("explicit_env", [False, True])
def test_buffer_descriptor_lowering_and_execution(explicit_env, monkeypatch, fresh_triton_cache, device):
    masked_buffer_kernel.device_caches.clear()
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


@pytest.mark.parametrize(
    "arch,expect_native_desc",
    [
        ("gfx928", True),
        ("gfx92a", True),
        ("gfx936", True),
        ("gfx938", True),
        ("gfx946", True),
        ("gfx1100", False),
    ],
)
def test_buffer_descriptor_target_gating(arch, expect_native_desc, monkeypatch):
    monkeypatch.setenv("AMDGCN_USE_BUFFER_OPS", "1")
    target = GPUTarget("hip", arch, 32 if arch.startswith("gfx11") else 64)
    backend = HIPBackend(target)
    options = backend.parse_options({})
    ptr_range = [["tt.pointer_range", 32]]
    src = ASTSource(fn=masked_buffer_kernel, signature={"a": "*i32", "b": "*i32"}, attrs={(0, ): ptr_range, (1, ):
                                                                                          ptr_range})
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    mod = src.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(), ctx)
    metadata = {}
    mod = backend.make_ttir(mod, metadata, options)
    mod = backend.make_ttgir(mod, metadata, options)
    llir = backend.make_llir(mod, metadata, options)

    assert "ptr addrspace(8)" in llir
    if expect_native_desc:
        assert "llvm.amdgcn.make.buffer.rsrc" not in llir
    else:
        assert "llvm.amdgcn.make.buffer.rsrc" in llir


@pytest.mark.parametrize(
    "llir,dcc_exists,dcc_fails,expected_calls,expected_raw_dcc",
    [
        (SAMPLE_TLE_ONLY_LLIR, True, False, ["dcc"], True),
        (SAMPLE_TLE_WITH_BUFFER_LLIR, True, False, ["clang-18"], False),
        (SAMPLE_TLE_WITH_HCU_INTRINSIC_LLIR, True, False, ["clang-18"], False),
        (SAMPLE_TLE_ONLY_LLIR, False, False, ["clang-18"], False),
        (SAMPLE_TLE_ONLY_LLIR, True, True, ["dcc", "clang-18"], False),
    ],
)
def test_make_amdgcn_toolchain_routing(llir, dcc_exists, dcc_fails, expected_calls, expected_raw_dcc, monkeypatch,
                                       tmp_path):
    rocm_dir = tmp_path / "dtk"
    dcc_bin = rocm_dir / "dcc" / "bin" / "dcc"
    clang_bin = rocm_dir / "aillvm" / "bin" / "clang-18"
    clang_bin.parent.mkdir(parents=True, exist_ok=True)
    clang_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    if dcc_exists:
        dcc_bin.parent.mkdir(parents=True, exist_ok=True)
        dcc_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setattr(HIPBackend, "path_to_rocm", staticmethod(lambda: str(rocm_dir)))
    monkeypatch.setattr(HIPBackend, "path_to_rocm_clang", staticmethod(lambda: clang_bin))
    monkeypatch.setattr(compiler_hcu.subprocess, "check_output", lambda *a, **kw: b"clang version 18.0.0\n")

    invoked = []

    def fake_run(cmd, *args, **kwargs):
        compiler = Path(cmd[0])
        invoked.append(compiler.name)
        if compiler == dcc_bin and dcc_fails:
            return subprocess.CompletedProcess(cmd, returncode=1, stdout="", stderr="dcc compile error")
        Path(cmd[cmd.index("-o") + 1]).write_text(f"; compiled by {compiler.name}\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(compiler_hcu.subprocess, "run", fake_run)
    options = HIPBackend(GPUTarget("hip", "gfx936", 64)).parse_options({})
    metadata = {"hcu_tle_raw": True, "use_dushmem": False}

    amdgcn = HIPBackend.make_amdgcn(llir, metadata, options)

    assert invoked == expected_calls
    assert metadata["hcu_raw_dcc"] is expected_raw_dcc
    assert amdgcn == f"; compiled by {expected_calls[-1]}\n"


def test_buffer_descriptor_tle_raw_skips_dcc(monkeypatch, fresh_triton_cache, device):
    tle_raw = pytest.importorskip("triton.experimental.tle.language.raw")
    raw_mod = pytest.importorskip("triton.experimental.tle.raw")
    raw_src = Path(__file__).resolve().parents[3] / "tutorials/tle/raw/hip/01-vector-add.cu"
    if not raw_src.is_file():
        pytest.skip("HIP tle.raw tutorial source is unavailable")

    dcc_bin = Path(HIPBackend.path_to_rocm()) / "dcc" / "bin" / "dcc"
    if not dcc_bin.is_file():
        pytest.skip("DTK dcc is unavailable")
    clang_bin = Path(HIPBackend.path_to_rocm_clang())

    monkeypatch.setenv("AMDGCN_USE_BUFFER_OPS", "1")
    real_run = compiler_hcu.subprocess.run
    asm_compilers = []

    def spy_run(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and "-o" in cmd and str(cmd[cmd.index("-o") + 1]).endswith(".amdgcn"):
            asm_compilers.append(Path(cmd[0]))
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(compiler_hcu.subprocess, "run", spy_run)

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
        asm_compilers.clear()
        out = torch.full_like(a, float("nan"))
        kernel = raw_with_buffer_kernel[(1, )](a, b, out, copied, a.numel(), with_buffer)
        assert kernel.metadata.hcu_tle_raw
        torch.testing.assert_close(out, a + b)
        if with_buffer:
            assert asm_compilers == [clang_bin]
            assert not kernel.metadata.hcu_raw_dcc
            assert "ptr addrspace(8)" in kernel.asm["llir"]
            assert "buffer_store_" in kernel.asm["amdgcn"]
            torch.testing.assert_close(copied, a)
        else:
            assert asm_compilers == [dcc_bin]
            assert kernel.metadata.hcu_raw_dcc
