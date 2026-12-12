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
"""Packaging contract: wheel name/version composition and the mixed-install guard.

Both modules under test are loaded by path. ``python.setup_tools`` cannot be
imported here because its package ``__init__`` pulls in ``setup_helper``, which
downloads third-party dependencies at import time.
"""

import hashlib
import importlib.util

import pytest

_REPO_ROOT = None


def _load(relative_path, module_name):
    global _REPO_ROOT
    from pathlib import Path
    _REPO_ROOT = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location(module_name, _REPO_ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


version_mod = _load("python/setup_tools/version.py", "flagtree_setup_version")
check_mod = _load("python/triton/_flagtree_install_check.py", "flagtree_install_check")

HASH_FN = lambda: "+gitdeadbeef"  # noqa: E731


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("FLAGTREE_WHEEL_NAME", "FLAGTREE_WHEEL_VERSION", "FLAGTREE_RELEASE_VERSION", "FLAGTREE_BACKEND",
                 "FLAGTREE_CHIP", "FLAGTREE_PYPI_KEY", "FLAGTREE_ALLOW_MIXED_TRITON"):
        monkeypatch.delenv(name, raising=False)


def _accept_key(monkeypatch, key="unit-test-key"):
    """Make the release gate accept ``key`` without hardcoding the real one."""
    monkeypatch.setattr(version_mod, "_PYPI_KEY_MD5", hashlib.md5(key.encode()).hexdigest())
    monkeypatch.setenv("FLAGTREE_PYPI_KEY", key)


def test_default_name_is_triton():
    assert version_mod.get_wheel_name() == "triton"


def test_wheel_name_override(monkeypatch):
    monkeypatch.setenv("FLAGTREE_WHEEL_NAME", "flagtree")
    assert version_mod.get_wheel_name() == "flagtree"


def test_public_part_is_the_triton_line(monkeypatch):
    _accept_key(monkeypatch)
    monkeypatch.setenv("FLAGTREE_RELEASE_VERSION", "0.8.0")
    composed = version_mod.compose_version(HASH_FN)
    public, _, local = composed.partition("+")
    assert public == version_mod.get_triton_version()
    assert local == "flagtree0.8.0"


def test_backend_and_chip_land_in_the_local_label(monkeypatch):
    _accept_key(monkeypatch)
    monkeypatch.setenv("FLAGTREE_RELEASE_VERSION", "0.8.0")
    monkeypatch.setenv("FLAGTREE_BACKEND", "enflame")
    monkeypatch.setenv("FLAGTREE_CHIP", "gcu300")
    assert version_mod.compose_version(HASH_FN).endswith("+flagtree0.8.0.enflame.gcu300")


def test_release_marker_is_mirrored_onto_the_public_part(monkeypatch):
    _accept_key(monkeypatch)
    monkeypatch.setenv("FLAGTREE_RELEASE_VERSION", "0.8.0rc1")
    composed = version_mod.compose_version(HASH_FN)
    assert composed == version_mod.get_triton_version() + "rc1+flagtree0.8.0rc1"


def test_missing_key_stamps_the_commit_hash(monkeypatch):
    monkeypatch.setenv("FLAGTREE_RELEASE_VERSION", "0.8.0")
    monkeypatch.setenv("FLAGTREE_BACKEND", "iluvatar")
    assert version_mod.compose_version(HASH_FN).endswith("+flagtree0.8.0.iluvatar.gitdeadbeef")


def test_release_gate_is_idempotent(monkeypatch):
    once = version_mod.apply_release_gate("3.6.0+flagtree0.8.0.iluvatar", HASH_FN)
    assert once == "3.6.0+flagtree0.8.0.iluvatar.gitdeadbeef"
    assert version_mod.apply_release_gate(once, HASH_FN) == once


def test_release_gate_opens_a_local_label_when_absent(monkeypatch):
    assert version_mod.apply_release_gate("3.6.0", HASH_FN) == "3.6.0+gitdeadbeef"


def test_explicit_version_override_wins(monkeypatch):
    _accept_key(monkeypatch)
    monkeypatch.setenv("FLAGTREE_WHEEL_VERSION", "9.9.9+custom")
    assert version_mod.get_flagtree_version(HASH_FN) == "9.9.9+custom"


def test_composed_versions_satisfy_a_plain_triton_pin(monkeypatch):
    """The whole point of scheme A: torch/vLLM's ``triton==<x.y.z>`` must match."""
    specifiers = pytest.importorskip("packaging.specifiers")
    versions = pytest.importorskip("packaging.version")
    _accept_key(monkeypatch)
    monkeypatch.setenv("FLAGTREE_RELEASE_VERSION", "0.8.0")
    triton_line = version_mod.get_triton_version()
    for backend in ("", "iluvatar", "mthreads"):
        monkeypatch.setenv("FLAGTREE_BACKEND", backend)
        composed = versions.Version(version_mod.compose_version(HASH_FN))
        assert specifiers.SpecifierSet(f"=={triton_line}").contains(composed)


def test_prerelease_does_not_satisfy_a_stable_pin(monkeypatch):
    specifiers = pytest.importorskip("packaging.specifiers")
    versions = pytest.importorskip("packaging.version")
    _accept_key(monkeypatch)
    monkeypatch.setenv("FLAGTREE_RELEASE_VERSION", "0.8.0.dev1")
    composed = versions.Version(version_mod.compose_version(HASH_FN))
    assert not specifiers.SpecifierSet(f"=={version_mod.get_triton_version()}").contains(composed)


def test_release_ladder_orders(monkeypatch):
    versions = pytest.importorskip("packaging.version")
    _accept_key(monkeypatch)
    composed = []
    for release in ("0.8.0.dev1", "0.8.0a1", "0.8.0rc1", "0.8.0", "0.8.0.post1"):
        monkeypatch.setenv("FLAGTREE_RELEASE_VERSION", release)
        composed.append(versions.Version(version_mod.compose_version(HASH_FN)))
    assert composed == sorted(composed)


def test_every_composed_version_is_valid_pep440(monkeypatch):
    versions = pytest.importorskip("packaging.version")
    for release in ("0.8.0", "0.8.0.dev1", "0.8.0a1", "0.8.0rc1", "0.8.0.post1"):
        for backend, chip in (("", ""), ("iluvatar", ""), ("enflame", "gcu300")):
            monkeypatch.setenv("FLAGTREE_RELEASE_VERSION", release)
            monkeypatch.setenv("FLAGTREE_BACKEND", backend)
            monkeypatch.setenv("FLAGTREE_CHIP", chip)
            versions.Version(version_mod.compose_version(HASH_FN))


def test_single_owner_is_accepted():
    check_mod.check_install(owners=[("triton", "3.6.0+flagtree0.8.0", True)])


def test_no_owner_is_accepted():
    check_mod.check_install(owners=[])


def test_mixed_install_raises_and_names_the_stranger():
    owners = [("triton", "3.6.0+flagtree0.8.0.iluvatar", True), ("flagtree", "0.8.0+iluvatar", False)]
    with pytest.raises(RuntimeError) as excinfo:
        check_mod.check_install(owners=owners)
    message = str(excinfo.value)
    assert "pip uninstall -y flagtree" in message
    assert "provides the triton package imported here" in message


def test_mixed_install_without_a_known_owner_names_all(monkeypatch):
    owners = [("triton", "3.6.0", False), ("pytorch-triton", "3.0.0", False)]
    with pytest.raises(RuntimeError) as excinfo:
        check_mod.check_install(owners=owners)
    assert "pip uninstall -y triton pytorch-triton" in str(excinfo.value)


def test_mixed_install_bypass_downgrades_to_warning(monkeypatch):
    monkeypatch.setenv("FLAGTREE_ALLOW_MIXED_TRITON", "1")
    owners = [("triton", "3.6.0", True), ("flagtree", "0.8.0", False)]
    with pytest.warns(RuntimeWarning, match="more than one installed distribution"):
        check_mod.check_install(owners=owners)


def test_collect_owners_runs_against_the_real_environment():
    """Smoke test: the metadata lookup must never raise, whatever is installed."""
    for name, version, owns in check_mod.collect_owners():
        assert isinstance(name, str) and isinstance(version, str) and isinstance(owns, bool)
