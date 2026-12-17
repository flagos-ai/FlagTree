import os
import platform
import hashlib
from unittest.mock import patch, mock_open
import unittest
import pytest
from triton.backends.ascend.utils import (
    get_cann_version,
    get_cann_version_file_hash,
    get_machine_arch,
    is_ascend_910b_arch,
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


def test_get_cann_version_reads_version_or_empty():
    with patch("builtins.open", mock_open(read_data="version=9.2.1\ninnerversion=v100\n")):
        assert get_cann_version() == "9.2.1"
    with patch("builtins.open", side_effect=FileNotFoundError):
        assert get_cann_version() == ""


def test_is_ascend_910b_arch_covers_910b_and_910c():
    assert is_ascend_910b_arch("Ascend910B4") is True
    assert is_ascend_910b_arch("Ascend910_9391") is True
    assert is_ascend_910b_arch("Ascend910_9382") is True
    assert is_ascend_910b_arch("Ascend910_9589") is False
    assert is_ascend_910b_arch("Ascend310B4") is False
    assert is_ascend_910b_arch("") is False
    assert is_ascend_910b_arch(None) is False


@pytest.mark.parametrize(
    "changed",
    ["core", "semantic", "standard", "libdevice", "mem_ops", "vec_ops", "core.py", "registry.py", "custom_ops.bc"])
def test_ascend_backend_frontend_hash(changed, tmp_path, monkeypatch):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.backends.ascend.compiler import AscendBackend
    from triton.language import core, semantic, standard
    from triton.language.extra.cann import libdevice
    from triton.language.extra.cann.extension import mem_ops, vec_ops

    monkeypatch.setattr(triton, "__file__", str(tmp_path / "__init__.py"))
    tle = tmp_path / "experimental/tle/language/dsa/ascend"
    (tle / "custom_ops").mkdir(parents=True)
    sources = [tle / "core.py", tle / "custom_ops/registry.py", tle / "custom_ops/custom_ops.bc"]
    for module in (core, semantic, standard, libdevice, mem_ops, vec_ops):
        path = tmp_path / module.__name__.split(".")[-1]
        sources.append(path)
        monkeypatch.setattr(module, "__file__", str(path))
    for path in sources:
        path.write_text("original")
    target = GPUTarget("npu", "Ascend910B4", 32)
    original = AscendBackend(target).hash()
    next(path for path in sources if path.name == changed).write_text("modified")
    assert AscendBackend(target).hash() != original
