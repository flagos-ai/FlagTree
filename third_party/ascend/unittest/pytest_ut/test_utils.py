import os
import platform
import hashlib
from unittest.mock import patch, mock_open
import unittest
import pytest
from triton.backends.ascend.utils import (
    get_cann_version_file_hash,
    get_machine_arch,
    is_ascend_910b_arch,
    is_ffts_supported,
)


@patch.object(platform, "machine")
def test_get_machine_arch_normal_case(mock_machine):
    mock_machine.return_value = "x86_64"
    result = get_machine_arch()
    assert result == "x86_64"


@patch.object(platform, "machine")
def test_get_machine_arch_arm_case(mock_machine):
    mock_machine.return_value = "arm64"
    result = get_machine_arch()
    assert result == "aarch64"


@patch.object(platform, "machine")
def test_get_machine_arch_unknown_case(mock_machine):
    mock_machine.return_value = "unknown"
    with pytest.raises(KeyError):
        get_machine_arch()


def test_get_cann_version_file_hash_normal_case():
    test_version = "9.0.0"
    test_inner_version = "v100rc00"
    test_file_context = f"version={test_version}\ninnerversion={test_inner_version}".encode("utf-8")
    with patch("builtins.open", mock_open(read_data=test_file_context)):
        result = get_cann_version_file_hash()
        excepted_hash = hashlib.sha256(test_file_context).hexdigest()
        assert result == excepted_hash


def test_get_cann_version_file_hash_file_not_find_case():
    with patch("builtins.open") as mock_open_file:
        mock_open_file.side_effect = FileNotFoundError
        with pytest.raises(FileNotFoundError):
            get_cann_version_file_hash()


@pytest.mark.parametrize("arch,expected", [
    ("Ascend910B4", False),
    ("Ascend910_9391", False),
    ("Ascend310B4", False),
    ("Ascend910_9579", True),
    ("Ascend950PR_9579", True),
])
def test_vec_ops_hw_saturate_uses_target_arch(arch, expected):
    from types import SimpleNamespace
    from triton.language.extra.cann.extension import vec_ops
    from triton.runtime.interpreter import InterpreterBuilder

    sem = SimpleNamespace(builder=SimpleNamespace(options=SimpleNamespace(arch=arch)))
    assert vec_ops._use_910_95_hw_saturate(sem) is expected
    interp_sem = SimpleNamespace(builder=InterpreterBuilder())
    assert vec_ops._use_910_95_hw_saturate(interp_sem) is False


def test_is_ascend_910b_arch_covers_910b_and_910c():
    assert is_ascend_910b_arch("Ascend910B4") is True
    assert is_ascend_910b_arch("Ascend910_9391") is True
    assert is_ascend_910b_arch("Ascend910_9382") is True
    assert is_ascend_910b_arch("Ascend910_9589") is False
    assert is_ascend_910b_arch("Ascend310B4") is False
    assert is_ascend_910b_arch("") is False
    assert is_ascend_910b_arch(None) is False


@pytest.mark.parametrize("host_950", [False, True])
@pytest.mark.parametrize("arch,target_950", [("Ascend910B4", False), ("Ascend910_9391", False),
                                             ("Ascend910_9579", True), ("Ascend950PR_9579", True)])
def test_explicit_compile_target(monkeypatch, arch, target_950, host_950):
    from triton.backends.ascend import compiler, utils

    monkeypatch.setattr(compiler, "is_compile_on_910_95", host_950)
    monkeypatch.setattr(utils, "is_compile_on_910_95", host_950)
    options = compiler.NPUOptions(arch=arch)
    assert options.compile_on_910_95 == target_950
    assert options.num_stages == (1 if target_950 else 2)
    assert options.multibuffer != target_950
    assert is_ffts_supported(arch) != target_950
    override = compiler.NPUOptions(arch=arch, num_stages=4, multibuffer=target_950)
    assert override.num_stages == 4 and override.multibuffer == target_950


def test_options_hash_effective_flags(monkeypatch):
    from triton.backends.ascend import compiler

    monkeypatch.setattr(compiler, "get_cann_version_file_hash", lambda: "test")
    monkeypatch.delenv("TRITON_ALL_BLOCKS_PARALLEL", raising=False)
    monkeypatch.delenv("TRITON_ENABLE_SANITIZER", raising=False)
    options = compiler.NPUOptions(arch="Ascend910B4")
    explicit = compiler.NPUOptions(arch=options.arch, enable_auto_blockify=False)
    base, fixed = options.hash(), explicit.hash()
    monkeypatch.setenv("TRITON_ALL_BLOCKS_PARALLEL", "1")
    parallel = options.hash()
    assert parallel != base and explicit.hash() == fixed
    monkeypatch.setenv("TRITON_ALL_BLOCKS_PARALLEL", "TRUE")
    assert options.hash() == parallel
    monkeypatch.setenv("TRITON_ENABLE_SANITIZER", "true")
    assert options.hash() != parallel


@pytest.mark.parametrize("flag", ["TRITON_DISABLE_FFTS", "TRITON_ALL_BLOCKS_PARALLEL", "TRITON_ENABLE_SANITIZER"])
def test_effective_compile_flag_cache_keys(monkeypatch, flag):
    from triton.backends.ascend import compiler
    from triton.runtime.jit import compute_cache_key

    monkeypatch.setattr(compiler, "get_cann_version_file_hash", lambda: "test")
    options = compiler.NPUOptions(arch="Ascend910B4")
    cache = {}
    monkeypatch.delenv(flag, raising=False)
    base, jit_base = options.hash(), compute_cache_key(cache, [], {})
    monkeypatch.setenv(flag, "1")
    changed, jit_changed = options.hash(), compute_cache_key(cache, [], {})
    assert changed != base and jit_changed != jit_base
    monkeypatch.setenv(flag, "TRUE")
    assert options.hash() == changed and compute_cache_key(cache, [], {}) == jit_changed
    monkeypatch.delenv(flag)
    assert options.hash() == base and compute_cache_key(cache, [], {}) == jit_base


@pytest.mark.parametrize("override", [False, True])
def test_jit_auto_blockify_override(monkeypatch, override):
    from triton.runtime.jit import compute_cache_key

    cache = {}
    options = {"enable_auto_blockify": override}
    monkeypatch.setenv("TRITON_ALL_BLOCKS_PARALLEL", "0")
    key = compute_cache_key(cache, [], options)
    monkeypatch.setenv("TRITON_ALL_BLOCKS_PARALLEL", "1")
    assert compute_cache_key(cache, [], options) == key


@pytest.mark.parametrize("changed",
                         ["core", "math", "semantic", "standard", "libdevice", "mem_ops", "vec_ops", "core.py"])
def test_ascend_backend_frontend_hash(changed, tmp_path, monkeypatch):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.backends.ascend.compiler import AscendBackend
    from triton.language import core, math, semantic, standard
    from triton.language.extra.cann import libdevice
    from triton.language.extra.cann.extension import mem_ops, vec_ops

    monkeypatch.setattr(triton, "__file__", str(tmp_path / "__init__.py"))
    tle = tmp_path / "experimental/tle/language/dsa/ascend"
    tle.mkdir(parents=True)
    sources = [tle / "core.py"]
    for module in (core, math, semantic, standard, libdevice, mem_ops, vec_ops):
        path = tmp_path / module.__name__.split(".")[-1]
        sources.append(path)
        monkeypatch.setattr(module, "__file__", str(path))
    for path in sources:
        path.write_text("original")
    target = GPUTarget("npu", "Ascend910B4", 32)
    original = AscendBackend(target).hash()
    next(path for path in sources if path.name == changed).write_text("modified")
    assert AscendBackend(target).hash() != original
