# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Compile ordinary Triton kernels with the packaged EVAS frontend, without an SDK.

Run against an installed EVAS backend with pytest. This covers AST/TTIR/Linalg
integration; it does not execute kernels or validate hardware.
"""

from pathlib import Path

import pytest
import triton
import triton.language as tl
from evas_test_support.frontend import (
    FRONTEND_CASES,
    add_kernel,
    atomic_kernel,
    compile_frontend,
    descriptor_copy_kernel,
    early_return_kernel,
    inclusive_select_kernel,
    integer_scan_kernel,
    scalar_masked_access_kernel,
)
from triton._C import libtriton
from triton._C.libtriton import ir
from triton.backends import Backend, backends, get_backend
from triton.backends.compiler import GPUTarget
from triton.backends.evas import compiler
from triton.backends.evas.driver import EvasDriver
from triton.compiler import ASTSource


def test_scalar_masks_guard_real_jit_memory_accesses(tmp_path):
    _, lowered, _ = compile_frontend(scalar_masked_access_kernel, {"source": "*fp32", "out": "*fp32", "active": "i1"},
                                     {}, tmp_path)
    assert "scf.if" in lowered
    # Both the read and the write must remain inside the true region.
    before, guarded = lowered.split("scf.if", 1)
    assert "affine.load" not in before and "affine.store" not in before
    assert "affine.load" not in lowered and "affine.store" not in lowered
    assert "__evas_read_local_scalar" in guarded and "__evas_write_local_scalar" in guarded
    assert "memref.copy" in guarded and 'emitc.call_opaque "FENCE_TE"' in guarded


def test_inclusive_compare_select_compiles_real_jit(tmp_path):
    _, lowered, _ = compile_frontend(inclusive_select_kernel, {"x": "*i32", "y": "*i32", "out": "*i32"}, {}, tmp_path)
    assert "kernel.where" in lowered
    assert "kernel.shift_right_logical" in lowered


@pytest.mark.parametrize("block", [65536, 131072])
def test_integer_scan_keeps_the_exact_chunk_accumulation_bound(tmp_path, block):

    def compile_scan():
        return compile_frontend(integer_scan_kernel, {"x": "*i32", "out": "*i32"}, {"BLOCK": block}, tmp_path)

    if block > 65536:
        with pytest.raises(RuntimeError):
            compile_scan()
    else:
        _, lowered, _ = compile_scan()
        assert lowered.count("kernel.cumsum") == 4


def test_installed_backend():
    assert backends["evas"].compiler is compiler.EvasBackend
    assert backends["evas"].driver is EvasDriver
    assert libtriton.evas.is_evas_available()
    package = Path(compiler.__file__).parent
    assert not (package / "bin/triton-opt").exists()
    assert not (package / "include").exists()


def test_evas_target_routes_independently_of_generic_tpu(monkeypatch):

    class TpuCompiler:

        @staticmethod
        def supports_target(target):
            return target.backend == "tpu"

    other = Backend(TpuCompiler, EvasDriver)
    monkeypatch.setitem(backends, "test_tpu", other)
    target = EvasDriver().get_current_target()
    assert target == GPUTarget("evaca", "epoch100", 0)
    assert get_backend(target) is backends["evas"]
    assert isinstance(triton.compiler.make_backend(target), compiler.EvasBackend)
    assert get_backend(GPUTarget("tpu", 0, 0)) is other


def test_jit_warmup_without_torch_or_sdk(tmp_path, monkeypatch):
    import sys

    from triton.runtime import driver
    from triton.runtime.jit import MockTensor

    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.delenv("EVAS_SDK_ROOT", raising=False)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "offline-cache"))
    monkeypatch.setattr(driver, "_active", EvasDriver())
    monkeypatch.setattr(compiler, "sdk_toolchain_key", lambda: pytest.fail("offline warmup requested SDK tools"))
    value = MockTensor(tl.float32)
    compiled = add_kernel.warmup(value, value, value, 100, BLOCK=128, grid=(1, ), to_ttsharedir=True)
    assert b"linalg.add" in compiled.asm["elf"]
    assert compiled.metadata.target == GPUTarget("evaca", "epoch100", 0)


@pytest.mark.parametrize("fn,signature,constexprs,expected", FRONTEND_CASES,
                         ids=[f"{case[0].__name__}-{case[3]}" for case in FRONTEND_CASES])
def test_jit_to_linalg(fn, signature, constexprs, expected, tmp_path, monkeypatch):
    with monkeypatch.context() as check:
        check.setattr(compiler, "run_command", lambda *_: pytest.fail("default frontend spawned a command"))
        ttir, lowered, metadata = compile_frontend(fn, signature, constexprs, tmp_path)
    assert expected in lowered
    assert "tt.load" not in lowered and "tt.store" not in lowered


def test_hardware_agnostic_add_access_metadata(tmp_path):
    ttir, lowered, metadata = compile_frontend(add_kernel, {"x": "*fp32", "y": "*fp32", "out": "*fp32", "n": "i32"},
                                               {"BLOCK": 64}, tmp_path)
    assert "linalg.add" in lowered
    assert metadata["buffer_access"]["supported"]
    assert metadata["buffer_access"]["roles"] == ["r", "r", "w", "none"]
    assert metadata["local_access"]["supported"] and metadata["local_access"]["abi"]


def test_descriptor_normalization_preserves_argument_effects(tmp_path):
    ttir, lowered, metadata = compile_frontend(descriptor_copy_kernel, {"x": "*fp32", "out": "*fp32"}, {}, tmp_path)
    assert "tt.make_tensor_descriptor" not in ttir and "tt.descriptor_" not in ttir
    assert "tt.load" in ttir and "tt.store" in ttir
    assert metadata["buffer_access"] == {"supported": True, "roles": ["r", "w"], "reasons": []}
    assert "memref.copy" in lowered


def test_atomic_reports_unsupported(tmp_path, capfd):
    with pytest.raises(RuntimeError, match="PassManager::run failed"):
        compile_frontend(atomic_kernel, {"out": "*fp32"}, {}, tmp_path)
    assert "EVAS FLIR does not support atomic operations yet" in capfd.readouterr().err


def test_early_return_preserves_argument_effects(tmp_path):
    ttir, _, metadata = compile_frontend(early_return_kernel, {"x": "*fp32", "out": "*fp32", "n": "i32"}, {}, tmp_path)
    assert "cf.cond_br" in ttir
    assert metadata["buffer_access"]["supported"]
    assert metadata["buffer_access"]["roles"] == ["r", "w", "none"]


def test_ir_source_metadata(tmp_path):
    ttir, lowered, metadata = compile_frontend(add_kernel, {"x": "*fp32", "y": "*fp32", "out": "*fp32", "n": "i32"},
                                               {"BLOCK": 64}, tmp_path)
    context = ir.context()
    ir.load_dialects(context)
    libtriton.evas.load_dialects(context)
    module = libtriton.evas.parse_module(ttir, context)
    from_ir = {"hash": metadata["hash"]}
    assert compiler._lower_ttir_to_linalg(module, from_ir) == lowered
    assert from_ir == metadata


def test_ttir_override_refreshes_entry_and_argument_effects(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    override = tmp_path / "writer.ttir"
    override.write_text("""module {
      tt.func public @writer(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>,
                             %out: !tt.ptr<f32>, %n: i32) {
        %value = arith.constant 1.0 : f32
        tt.store %x, %value : !tt.ptr<f32>
        tt.return
      }
    }""")
    source = ASTSource(add_kernel, {"x": "*fp32", "y": "*fp32", "out": "*fp32", "n": "i32"}, constexprs={"BLOCK": 64})
    options = dict(to_ttsharedir=True, ir_override=str(override))
    compiled = triton.compile(source, target=GPUTarget("evaca", "epoch100", 0), options=options)
    assert compiled.metadata.name == "writer"
    assert compiled.metadata.buffer_access == dict(supported=True, roles=["w", "none", "none", "none"], reasons=[])
    assert compiled.metadata.local_access["abi"]
    assert [access["argument"] for access in compiled.metadata.local_access["accesses"]] == [0]


def test_sdk_toolchain_cache_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    sdk = tmp_path / "sdk"
    for relative in ("base_env/hgss/bin", "base_env/hgss/include", "base_env/hgss/dev/include/devrt",
                     "base_env/hgss/misc/include", "application/visa/include"):
        (sdk / relative).mkdir(parents=True)
    (sdk / "base_env/hgss/bin/evcc").write_text("#!/bin/sh\nexit 0\n")
    (sdk / "base_env/hgss/bin/evcc").chmod(0o700)
    monkeypatch.setenv("EVAS_SDK_ROOT", str(sdk))
    for name in ("fc-opt", "fc-translate"):
        (tmp_path / name).write_text("first")
        (tmp_path / name).chmod(0o700)
    backend = compiler.EvasBackend(GPUTarget("evaca", "epoch100", 0))
    first = backend.parse_options({"toolchain_key": "untrusted"})
    assert first.toolchain_key != "untrusted"
    tool = tmp_path / "fc-opt"
    tool.write_text("second")
    second = backend.parse_options({})
    assert first.hash() != second.hash()
    tool.unlink()
    with pytest.raises(FileNotFoundError):
        backend.parse_options({})


def test_dump_all_frontend_ir(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_KERNEL_DUMP", "1")
    monkeypatch.setenv("TRITON_DUMP_DIR", str(tmp_path / "dump"))
    compile_frontend(add_kernel, {"x": "*fp32", "y": "*fp32", "out": "*fp32", "n": "i32"}, {"BLOCK": 64}, tmp_path)
    for stage in ("ttir_ir", "ttshared_ir"):
        dumps = list((tmp_path / "dump").glob(f"*/{stage}/**/*.mlir"))
        assert dumps, stage
        headers = [path.read_text().splitlines()[0] for path in dumps]
        assert any("IR Dump Before" in header for header in headers), headers
        assert any("IR Dump After" in header for header in headers), headers


def test_public_compile_cache_and_ir_source(tmp_path, monkeypatch):
    monkeypatch.setattr(compiler, "sdk_toolchain_key",
                        lambda: pytest.fail("frontend-only compilation resolved the SDK"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TRITON_ALWAYS_COMPILE", "0")
    target = GPUTarget("evaca", "epoch100", 0)
    options = {"to_ttsharedir": True}
    source = ASTSource(add_kernel, {"x": "*fp32", "y": "*fp32", "out": "*fp32", "n": "i32"}, constexprs={"BLOCK": 64})
    compiled = triton.compile(source, target=target, options=options)
    assert b"linalg.add" in compiled.asm["elf"]  # Debug option: IR, not a launchable ELF.
    assert compiled.metadata.local_access["abi"]
    with monkeypatch.context() as check:
        check.setattr(compiler, "_lower_ttir_to_linalg", lambda *_: pytest.fail("expected a cache hit"))
        cached = triton.compile(source, target=target, options=options)
    assert cached.hash == compiled.hash
    assert cached.metadata.target == compiled.metadata.target == target
    path = tmp_path / "add.ttir"
    path.write_text(compiled.asm["ttir"])
    from_ir = triton.compile(str(path), target=target, options=options)
    assert from_ir.metadata.target == target
    assert from_ir.asm["elf"] == compiled.asm["elf"]
    assert from_ir.metadata.local_access == compiled.metadata.local_access
    assert from_ir.metadata.buffer_access == compiled.metadata.buffer_access
