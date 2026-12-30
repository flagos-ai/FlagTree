# Copyright 2025-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Contract tests for the shared shim builder and its publishing CLI.

Load by path: importing python.setup_tools runs setup_helper's module-level
third-party downloads. These tests need no compiler, hardware or network.
"""

import base64
import hashlib
import importlib.util
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load(relative_path, name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


version_mod = _load("python/setup_tools/version.py", "flagtree_version")
shim_mod = _load("python/setup_tools/shim_wheel.py", "flagtree_shim")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("FLAGTREE_BACKEND", "FLAGTREE_SHIM_VERSION", "FLAGTREE_SHIM_LOCAL", "FLAGTREE_PUBLIC_VERSION"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("backend", ["", "amd", "mthreads", "iluvatar", "enflame"])
def test_all_backends_share_one_exact_pin(monkeypatch, backend):
    monkeypatch.setenv("FLAGTREE_BACKEND", backend)
    assert version_mod.get_shim_requirements() == ["triton==3.6.0+flagtree"]


def test_shim_uses_the_triton_line_from_the_checkout():
    assert version_mod.get_shim_version() == version_mod.get_triton_version() + "+flagtree"


def test_local_label_and_complete_version_overrides(monkeypatch):
    monkeypatch.setenv("FLAGTREE_SHIM_LOCAL", "flagtree1")
    assert version_mod.get_shim_version() == "3.6.0+flagtree1"
    monkeypatch.setenv("FLAGTREE_SHIM_VERSION", "3.5.1+flagtree")
    assert version_mod.get_shim_version() == "3.5.1+flagtree"


@pytest.mark.parametrize("version", ["3.6.0+flagtree", "3.6.0+flagtree1", "3.5.1+flag.tree"])
def test_validate_accepts_normalized_versions(version):
    assert version_mod.validate_shim_version(version) == version


@pytest.mark.parametrize("version", [
    "3.6.0", "3.6.0+FlagTree", "3.6.0+flag_tree", "3.6.0+flag-tree", "3.6.0.dev1+flagtree", "v3.6.0+flagtree", "3.6.0+"
])
def test_validate_rejects_versions_the_index_could_rename(version):
    with pytest.raises(ValueError):
        version_mod.validate_shim_version(version)


def test_shim_matches_plain_torch_pin_and_exact_flagtree_pin():
    specifiers = pytest.importorskip("packaging.specifiers")
    versions = pytest.importorskip("packaging.version")
    shim = versions.Version(version_mod.get_shim_version())
    assert specifiers.SpecifierSet("==3.6.0").contains(shim)
    assert not specifiers.SpecifierSet("==3.7.0").contains(shim)
    assert not specifiers.SpecifierSet("==3.6.0+flagtree").contains(versions.Version("3.6.0"))
    assert specifiers.SpecifierSet("==3.6.0+flagtree").contains(shim)


def test_shim_contains_only_valid_dist_info_and_no_dependencies(tmp_path):
    wheel = shim_mod.build_shim("triton", "3.6.0+flagtree", tmp_path)
    assert wheel.name == "triton-3.6.0+flagtree-py3-none-any.whl"
    with zipfile.ZipFile(wheel) as archive:
        assert archive.testzip() is None
        assert sorted(archive.namelist()) == [
            "triton-3.6.0+flagtree.dist-info/METADATA",
            "triton-3.6.0+flagtree.dist-info/RECORD",
            "triton-3.6.0+flagtree.dist-info/WHEEL",
        ]
        metadata = shim_mod.read_metadata(wheel)
        assert "Name: triton\n" in metadata
        assert "Version: 3.6.0+flagtree\n" in metadata
        assert not any(line.startswith("Requires-Dist:") for line in metadata.splitlines())
        for record in archive.read("triton-3.6.0+flagtree.dist-info/RECORD").decode().splitlines():
            path, digest, size = record.split(",")
            if path.endswith("/RECORD"):
                assert not digest and not size
                continue
            data = archive.read(path)
            assert digest == "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            assert int(size) == len(data)


def test_rebuild_is_byte_for_byte_reproducible(tmp_path):
    first = shim_mod.build_shim("triton", "3.6.0+flagtree", tmp_path / "a").read_bytes()
    second = shim_mod.build_shim("triton", "3.6.0+flagtree", tmp_path / "b").read_bytes()
    assert first == second


def test_cli_builds_explicit_shared_version(tmp_path):
    assert shim_mod.main(["-d", str(tmp_path), "--name", "triton", "--version", "3.6.0+flagtree"]) == 0
    assert [p.name for p in tmp_path.iterdir()] == ["triton-3.6.0+flagtree-py3-none-any.whl"]


def test_cli_builds_shared_version_without_explicit_version(tmp_path, monkeypatch):
    """Default invocation requires no helpers for FlagTree's own distribution."""
    for name in ("get_wheel_name", "get_flagtree_version"):
        assert not hasattr(version_mod, name)
        monkeypatch.setattr(version_mod, name,
                            lambda: pytest.fail("shim_wheel must not depend on FlagTree's version helpers"),
                            raising=False)
    monkeypatch.setenv("FLAGTREE_BACKEND", "mthreads")
    assert shim_mod.main(["-d", str(tmp_path)]) == 0
    assert [p.name for p in tmp_path.iterdir()] == ["triton-3.6.0+flagtree-py3-none-any.whl"]
    assert "provided by FlagTree" in shim_mod.read_metadata(tmp_path / "triton-3.6.0+flagtree-py3-none-any.whl")


def test_cli_explicit_opt_out_builds_nothing(tmp_path, capsys):
    assert shim_mod.main(["-d", str(tmp_path), "--no-triton-shims"]) == 0
    assert not list(tmp_path.iterdir()) if tmp_path.exists() else True
    assert "disabled" in capsys.readouterr().err


def test_cli_refuses_a_normalized_version_before_building(tmp_path, capsys):
    assert shim_mod.main(["-d", str(tmp_path), "--version", "3.6.0+FlagTree"]) == 1
    assert "normalized PEP 440" in capsys.readouterr().err
    assert not list(tmp_path.iterdir()) if tmp_path.exists() else True


def test_print_metadata_returns_exact_file_content(tmp_path, capsys):
    wheel = shim_mod.build_shim("triton", "3.6.0+flagtree", tmp_path)
    assert shim_mod.main(["--print-metadata", str(wheel)]) == 0
    assert capsys.readouterr().out == shim_mod.read_metadata(wheel)
