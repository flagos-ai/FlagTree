# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""SDK-free environment and FlagTree-only deployment checks."""

import json
import os
import shlex
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
SDK_PACKAGES = ("torch", "torch-lpu", "epu")


def run(*args, **kwargs):
    return subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kwargs)


def site_directory(python):
    return Path(
        subprocess.check_output(
            [str(python / "bin/python"), "-I", "-c", 'import sysconfig; print(sysconfig.get_path("platlib"))'],
            text=True).strip())


def package_metadata(site, name, version="0.0.0"):
    info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")


def executable(path, contents="#!/bin/sh\nexit 0\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents)
    path.chmod(0o755)


def make_sdk(root):
    (root / "base_env/hgss/bin").mkdir(parents=True, exist_ok=True)
    for relative in ("base_env/hgss/include", "base_env/hgss/dev/include/devrt", "base_env/hgss/misc/include"):
        (root / relative).mkdir(parents=True, exist_ok=True)
    (root / "application/visa/include").mkdir(parents=True, exist_ok=True)
    executable(root / "base_env/hgss/bin/evcc")
    return root


@pytest.fixture
def sdk(tmp_path):
    return make_sdk(tmp_path / "sdk with spaces")


@pytest.fixture
def sdk_venv(python_venv):
    site = site_directory(python_venv)
    for name in ("fc-opt", "fc-translate"):
        executable(site / "jax_plugins/epu" / name)
    for name in SDK_PACKAGES:
        package_metadata(site, name)
    # Stop after installation without importing real SDK/device libraries.
    (site / "torch.py").write_text('raise ImportError("SDK-free test: no device runtime")\n')
    return python_venv


def flagtree_wheel(directory, *, evas=True, marker="evas", include_marker=True, include_extra=True,
                   include_license=True):
    # The synthetic wheel deliberately requires an unavailable dependency.
    # Installing its metadata verifies --no-deps even though the final SDK
    # check cannot pass in this SDK-free environment.
    wheel = directory / "flagtree-0.0.0-py3-none-any.whl"
    info = "flagtree-0.0.0.dist-info"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            f"{info}/METADATA", "Metadata-Version: 2.1\nName: flagtree\nVersion: 0.0.0\n"
            "Requires-Dist: evas-test-dependency-must-not-be-resolved==0.0.0\n")
        archive.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        archive.writestr(f"{info}/RECORD", "")
        if include_marker:
            archive.writestr("triton/FLAGTREE_BACKEND", marker)
        if evas:
            archive.writestr("triton/_C/libtriton.so", b"test payload, not loaded")
            for name in ("compiler", "driver"):
                archive.writestr(f"triton/backends/evas/{name}.py", "")
            if include_license:
                archive.writestr("triton/backends/evas/LICENSE.FLIR", "MIT\n")
            if include_extra:
                archive.writestr("triton/language/extra/evas/__init__.py", "")
    return wheel


def install_sdk_stubs(site, sdk_root, *, backend_marker="evas", target_backend="evaca", target_arch="epoch100",
                      evas_available=True):
    """Stub device bindings while retaining production host command/env helpers."""
    (site /
     "torch.py").write_text("from types import SimpleNamespace\n_C = SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True)\n")
    packages = ("torch_lpu", "triton", "triton/_C", "triton/backends", "triton/backends/evas", "triton/language",
                "triton/language/extra", "triton/language/extra/evas")
    for package in packages:
        directory = site / package
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "__init__.py").write_text("")
    (site / "triton/FLAGTREE_BACKEND").write_text(backend_marker)
    (site / "triton/_flagtree_backend.py").write_text(
        'from pathlib import Path\nFLAGTREE_BACKEND = (Path(__file__).parent / "FLAGTREE_BACKEND").read_text().strip()\n'
    )
    (site / "triton/_C/libtriton.py").write_text(
        f"from types import SimpleNamespace\nevas = SimpleNamespace(is_evas_available=lambda: {evas_available!r})\n")
    (site / "triton/backends/compiler.py").write_text("from dataclasses import dataclass\n"
                                                      "@dataclass(frozen=True)\n"
                                                      "class GPUTarget:\n"
                                                      "    backend: str\n"
                                                      "    arch: object\n"
                                                      "    warp_size: int\n")
    (site / "triton/backends/__init__.py").write_text(
        "from types import SimpleNamespace\n"
        "from triton.backends.evas import compiler as _evas_compiler\n"
        "def get_backend(target):\n"
        "    if _evas_compiler.EvasBackend.supports_target(target):\n"
        "        return SimpleNamespace(compiler=_evas_compiler.EvasBackend)\n"
        '    raise RuntimeError(f"0 compatible backends for target ({target.backend})")\n')
    backend = site / "triton/backends/evas"
    for name in ("utils", "hardware"):
        shutil.copy2(SCRIPTS.parent / "backend" / f"{name}.py", backend / f"{name}.py")
    (backend / "launcher.py").write_text("from .utils import evcc_command as compile_mod_command\n")
    (backend / "compiler.py").write_text('import shutil\n'
                                         'class EvasBackend:\n'
                                         '    @staticmethod\n'
                                         '    def supports_target(target):\n'
                                         '        return target.backend == "evaca"\n'
                                         'def sdk_compiler_paths():\n'
                                         '    return tuple(shutil.which(n) for n in ("fc-opt", "fc-translate"))\n')
    (backend / "driver.py").write_text('from triton.backends.compiler import GPUTarget\n'
                                       'class EvasDriver:\n'
                                       '    @staticmethod\n'
                                       '    def is_active():\n'
                                       '        return True\n'
                                       '    def get_current_target(self):\n'
                                       f'        return GPUTarget({target_backend!r}, {target_arch!r}, 0)\n')
    package_metadata(site, "flagtree", "0.0.0")
    executable(site / "jax_plugins/epu/fc-opt", "#!/bin/sh\necho --evofc-flagtree-evas-codegen-pipeline\n")
    executable(
        sdk_root / "base_env/hgss/bin/evcc", '''#!/usr/bin/env python3
import json, os, pathlib, sys
source = next(pathlib.Path(arg) for arg in sys.argv if arg.endswith(".cc"))
pathlib.Path(os.environ["TEST_HOST_LOG"]).write_text(json.dumps({
    "args": sys.argv, "source": source.read_text(), "path": os.environ["PATH"]}))
output = pathlib.Path(sys.argv[sys.argv.index("-o") + 1])
mode = os.environ.get("TEST_HOST_MODE", "ok")
if mode != "missing":
    output.write_bytes(b"\\x7fELF" if mode == "ok" else b"not ELF")
if mode == "error":
    print("fixture link failure")
    sys.exit(3)
''')


def test_help_and_missing_option_value():
    script = "deploy_evas.sh"
    result = run("bash", str(SCRIPTS / script), "--help")
    assert result.returncode == 0 and "--sdk-root" in result.stdout and "--check" in result.stdout
    result = run("bash", str(SCRIPTS / script), "--venv")
    assert result.returncode != 0 and "requires a value" in result.stdout


# TODO: Re-enable after SDK compiler discovery is isolated from host-installed
# jax_plugins/epu tools.
@pytest.mark.skip(reason="TODO: isolate SDK compiler discovery from host-installed tools")
def test_environment_selects_sdk_pair_and_preserves_explicit_settings(sdk, python_venv):
    fc_bin = site_directory(python_venv) / "jax_plugins/epu"
    for name in ("fc-opt", "fc-translate"):
        executable(fc_bin / name)
    environment = dict(os.environ, GLIBC_TUNABLES="glibc.malloc.trim_threshold=65536",
                       EVAS_GCC_INSTALL_DIR="/explicit/gcc")
    command = '''
source "$1" "$2" "$3" || exit 1
python -c 'import json, os, shutil, sys; print(json.dumps({
    "python": sys.executable, "fc": shutil.which("fc-opt"), "evcc": shutil.which("evcc"),
    "sdk": os.environ["EVAS_SDK_ROOT"],
    "tls": os.environ["GLIBC_TUNABLES"],
    "gcc": os.environ["EVAS_GCC_INSTALL_DIR"], "proton": os.environ["TRITON_BUILD_PROTON"]}))'
'''
    result = run("bash", "-c", command, "_", str(SCRIPTS / "env_evas.sh"), str(sdk), str(python_venv), env=environment)
    assert result.returncode == 0, result.stdout
    state = json.loads(result.stdout)
    assert state["python"] == str(python_venv / "bin/python")
    assert state["fc"] == str(fc_bin / "fc-opt")
    assert state["evcc"] == str(sdk / "base_env/hgss/bin/evcc")
    assert state["sdk"] == str(sdk)
    assert state["tls"] == "glibc.malloc.trim_threshold=65536:glibc.rtld.optional_static_tls=262144"
    assert state["gcc"] == "/explicit/gcc" and state["proton"] == "OFF"


def test_environment_does_not_autodetect_gcc_install_dir(sdk, python_venv):
    fc_bin = site_directory(python_venv) / "jax_plugins/epu"
    for name in ("fc-opt", "fc-translate"):
        executable(fc_bin / name)
    environment = dict(os.environ)
    environment.pop("EVAS_GCC_INSTALL_DIR", None)
    command = 'source "$1" "$2" "$3" && test -z "${EVAS_GCC_INSTALL_DIR:-}"'
    result = run("bash", "-c", command, "_", str(SCRIPTS / "env_evas.sh"), str(sdk), str(python_venv), env=environment)
    assert result.returncode == 0, result.stdout


def test_environment_override_and_existing_tls(sdk, python_venv, tmp_path):
    fc_bin = tmp_path / "explicit compiler"
    for name in ("fc-opt", "fc-translate"):
        executable(fc_bin / name)
    environment = dict(os.environ, GLIBC_TUNABLES="glibc.rtld.optional_static_tls=524288")
    command = '''
source "$1" "$2" "$3" "$4" || exit 1
test "$(command -v fc-opt)" = "$4/fc-opt" || exit 2
test "$GLIBC_TUNABLES" = glibc.rtld.optional_static_tls=524288
'''
    result = run("bash", "-c", command, "_", str(SCRIPTS / "env_evas.sh"), str(sdk), str(python_venv), str(fc_bin),
                 env=environment)
    assert result.returncode == 0, result.stdout


def test_environment_switching_sdk_cleans_previous_sdk_entries(sdk, python_venv, tmp_path):
    import venv as venv_mod

    second_sdk = make_sdk(tmp_path / "sdk second")
    second_venv = tmp_path / "second venv"
    venv_mod.EnvBuilder(system_site_packages=True, with_pip=False, symlinks=True).create(second_venv)
    fc_one = tmp_path / "fc one"
    fc_two = tmp_path / "fc two"
    for directory in (fc_one, fc_two):
        for name in ("fc-opt", "fc-translate"):
            executable(directory / name)
    command = '''
source "$1" "$2" "$4" "$6" || exit 1
source "$1" "$3" "$5" "$7" || exit 2
python -c 'import json, os; print(json.dumps({"path": os.environ["PATH"].split(":"), "ld": os.environ["LD_LIBRARY_PATH"].split(":")}))'
'''
    result = run("bash", "-c", command, "_", str(SCRIPTS / "env_evas.sh"), str(sdk), str(second_sdk), str(python_venv),
                 str(second_venv), str(fc_one), str(fc_two))
    assert result.returncode == 0, result.stdout
    state = json.loads(result.stdout)
    assert str(second_sdk / "base_env/hgss/bin") in state["path"]
    assert str(sdk / "base_env/hgss/bin") not in state["path"]
    assert str(fc_two) in state["path"] and str(fc_one) not in state["path"]
    assert str(second_venv / "bin") in state["path"] and str(python_venv / "bin") not in state["path"]
    assert str(second_sdk / "base_env/hgss/lib") in state["ld"]
    assert str(sdk / "base_env/hgss/lib") not in state["ld"]
    assert str(site_directory(second_venv) / "torch_lpu/lib") in state["ld"]
    assert str(site_directory(python_venv) / "torch_lpu/lib") not in state["ld"]


def test_failed_source_preserves_caller_path(sdk, python_venv):
    (sdk / "base_env/hgss/bin/evcc").unlink()
    command = '''
original_path="$PATH"
if source "$1" "$2" "$3"; then exit 2; fi
test "$PATH" = "$original_path"
'''
    result = run("bash", "-c", command, "_", str(SCRIPTS / "env_evas.sh"), str(sdk), str(python_venv))
    assert result.returncode == 0 and "missing evcc or VISA/HGSS headers" in result.stdout


def test_deploy_requires_local_wheel_without_creating_venv(sdk, tmp_path):
    directory = tmp_path / "not-created"
    result = run("bash", str(SCRIPTS / "deploy_evas.sh"), "--sdk-root", str(sdk), "--venv", str(directory))
    assert result.returncode != 0 and "--wheel requires a local FlagTree wheel" in result.stdout
    assert not directory.exists()


def test_deploy_installs_flagtree_without_resolving_sdk_dependencies(sdk, sdk_venv, tmp_path):
    wheel = flagtree_wheel(tmp_path)
    environment = dict(os.environ, PIP_CONFIG_FILE=os.devnull, PIP_NO_INDEX="1")
    result = run("bash", str(SCRIPTS / "deploy_evas.sh"), "--sdk-root", str(sdk), "--venv", str(sdk_venv), "--wheel",
                 str(wheel), env=environment)
    installed = run(str(sdk_venv / "bin/python"), "-I", "-c",
                    'import importlib.metadata as m; print(m.version("flagtree"))')
    assert installed.returncode == 0 and installed.stdout.strip() == "0.0.0", result.stdout
    assert "Successfully installed flagtree-0.0.0" in result.stdout


def test_deploy_rejects_sdk_wheel(sdk, sdk_venv, tmp_path):
    wheel = tmp_path / "epu-0.0.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("epu-0.0.0.dist-info/METADATA", "Metadata-Version: 2.1\nName: epu\nVersion: 0.0.0\n")
    result = run("bash", str(SCRIPTS / "deploy_evas.sh"), "--sdk-root", str(sdk), "--venv", str(sdk_venv), "--wheel",
                 str(wheel))
    assert result.returncode != 0 and "--wheel must be a FlagTree wheel" in result.stdout


# TODO: Re-enable after env_evas.sh validates only the compiler pair supplied
# by the test venv instead of accepting tools from the caller environment.
@pytest.mark.skip(reason="TODO: isolate invalid compiler-pair validation from host tools")
@pytest.mark.parametrize("failure", ["missing", "partial", "split"])
def test_environment_rejects_invalid_compiler_pair_before_activation(sdk, python_venv, tmp_path, failure):
    fc_bin = site_directory(python_venv) / "jax_plugins/epu"
    if failure != "missing":
        executable(fc_bin / "fc-opt")
    if failure == "split":
        executable(tmp_path / "other/fc-translate")
        (fc_bin / "fc-translate").symlink_to(tmp_path / "other/fc-translate")
    command = '''
before="$(export -p)"
options="$-"
directory="$PWD"
if source "$1" "$2" "$3"; then exit 2; fi
test "$(export -p)" = "$before" && test "$-" = "$options" && test "$PWD" = "$directory"
! declare -F _evas_sdk_environment && ! declare -F _evas_strip_path_entry
'''
    result = run("bash", "-uc", command, "_", str(SCRIPTS / "env_evas.sh"), str(sdk), str(python_venv))
    assert result.returncode == 0, result.stdout
    assert "[evas-env]" in result.stdout


def test_environment_is_repeatable_and_ignores_pythonpath(sdk, sdk_venv, tmp_path):
    (tmp_path / "sysconfig.py").write_text('raise AssertionError("injected sysconfig")\n')
    command = '''
options="$-"
source "$1" "$2" "$3" || exit 1
first_path="$PATH"
first_libs="$LD_LIBRARY_PATH"
source "$1" "$2" "$3" || exit 2
test "$PATH" = "$first_path" && test "$LD_LIBRARY_PATH" = "$first_libs" && test "$-" = "$options"
'''
    result = run("bash", "-uc", command, "_", str(SCRIPTS / "env_evas.sh"), str(sdk), str(sdk_venv),
                 env=dict(os.environ, PYTHONPATH=str(tmp_path)))
    assert result.returncode == 0, result.stdout


def test_deploy_rejects_check_with_wheel(sdk):
    result = run("bash", str(SCRIPTS / "deploy_evas.sh"), "--sdk-root", str(sdk), "--check", "--wheel", "unused.whl")
    assert result.returncode != 0 and "cannot be combined" in result.stdout


@pytest.mark.parametrize(
    "kind", ["corrupt", "wrong_backend", "missing_marker", "wrong_marker", "missing_extra", "triton_conflict"])
def test_deploy_rejects_invalid_input_before_installing(sdk, sdk_venv, tmp_path, kind):
    wheel = flagtree_wheel(tmp_path, evas=kind != "wrong_backend", include_marker=kind != "missing_marker",
                           marker="nvidia" if kind == "wrong_marker" else "evas", include_extra=kind != "missing_extra")
    if kind == "corrupt":
        wheel.write_bytes(b"not a wheel")
    site = site_directory(sdk_venv)
    if kind == "triton_conflict":
        package_metadata(site, "triton", "0.0.0")
    result = run("bash", str(SCRIPTS / "deploy_evas.sh"), "--sdk-root", str(sdk), "--venv", str(sdk_venv), "--wheel",
                 str(wheel))
    assert result.returncode != 0, result.stdout
    message = {
        "corrupt": "Invalid FlagTree wheel",
        "wrong_backend": "must contain the EVAS backend",
        "missing_marker": "triton/FLAGTREE_BACKEND",
        "wrong_marker": "FLAGTREE_BACKEND must be 'evas'",
        "missing_extra": "triton/language/extra/evas/__init__.py",
        "triton_conflict": "separate triton distribution",
    }[kind]
    assert message in result.stdout
    assert not (site / "flagtree-0.0.0.dist-info").exists()


# TODO: Re-enable after deployment validation reports missing SDK metadata
# before importing SDK/device Python modules from the surrounding environment.
@pytest.mark.skip(reason="TODO: make missing-EPU validation independent of host SDK modules")
def test_deploy_rejects_missing_epu_without_fc_bin(sdk, sdk_venv, tmp_path):
    wheel = flagtree_wheel(tmp_path)
    site = site_directory(sdk_venv)
    shutil.rmtree(site / "epu-0.0.0.dist-info")
    result = run("bash", str(SCRIPTS / "deploy_evas.sh"), "--sdk-root", str(sdk), "--venv", str(sdk_venv), "--wheel",
                 str(wheel))
    assert result.returncode != 0 and "Missing SDK package: epu" in result.stdout
    assert not (site / "flagtree-0.0.0.dist-info").exists()


@pytest.fixture
def installed_sdk(sdk, sdk_venv, tmp_path):
    site = site_directory(sdk_venv)
    install_sdk_stubs(site, sdk)
    stage = tmp_path / "host temporary files"
    stage.mkdir()
    environment = dict(os.environ, TMPDIR=str(stage), TEST_HOST_LOG=str(tmp_path / "host.json"))
    return sdk_venv, environment


@pytest.mark.parametrize("mode", ["ok", "invalid", "missing", "error"])
def test_deployment_check_compiles_only_temporary_host_probe(sdk, installed_sdk, mode):
    python, environment = installed_sdk
    environment["TEST_HOST_MODE"] = mode
    result = run("bash", str(SCRIPTS / "deploy_evas.sh"), "--sdk-root", str(sdk), "--venv", str(python), "--check",
                 env=environment)
    if mode == "ok":
        assert result.returncode == 0, result.stdout
        assert "No device kernel was run" in result.stdout
        assert "Target: GPUTarget(backend='evaca', arch='epoch100', warp_size=0)" in result.stdout
        setup = result.stdout.splitlines()[-1].split(": ", 1)[1]
        assert shlex.split(setup)[0] == "source"
        assert shlex.split(setup)[2:] == [str(sdk), str(python)]
    elif mode == "error":
        assert result.returncode != 0 and "fixture link failure" in result.stdout
    else:
        assert result.returncode != 0 and "did not produce an ELF" in result.stdout
    call = json.loads(Path(environment["TEST_HOST_LOG"]).read_text())
    assert "#include <hpe.h>" in call["source"]
    assert "evDeviceSynchronize()" in call["source"]
    assert "-shared" in call["args"] and "--ac-device-only" not in call["args"]
    assert call["path"].split(os.pathsep)[0] == str(sdk / "base_env/hgss/bin")
    assert not list(Path(environment["TMPDIR"]).iterdir())


def test_deployment_check_allows_explicit_fc_bin_without_epu_package(sdk, python_venv, tmp_path):
    site = site_directory(python_venv)
    for name in ("torch", "torch-lpu"):
        package_metadata(site, name)
    install_sdk_stubs(site, sdk)
    shutil.rmtree(site / "jax_plugins")
    fc_bin = tmp_path / "custom evofc"
    executable(fc_bin / "fc-opt", "#!/bin/sh\necho --evofc-flagtree-evas-codegen-pipeline\n")
    executable(fc_bin / "fc-translate")
    environment = dict(os.environ, TEST_HOST_LOG=str(tmp_path / "host.json"))
    result = run("bash", str(SCRIPTS / "deploy_evas.sh"), "--sdk-root", str(sdk), "--venv", str(python_venv),
                 "--fc-bin", str(fc_bin), "--check", env=environment)
    assert result.returncode == 0, result.stdout
    assert str(fc_bin / "fc-opt") in result.stdout


def test_deployment_check_rejects_wrong_target_or_marker(sdk, installed_sdk):
    python, environment = installed_sdk
    site = site_directory(python)
    (site / "triton/backends/evas/driver.py").write_text('from triton.backends.compiler import GPUTarget\n'
                                                         'class EvasDriver:\n'
                                                         '    @staticmethod\n'
                                                         '    def is_active():\n'
                                                         '        return True\n'
                                                         '    def get_current_target(self):\n'
                                                         '        return GPUTarget("evas", 0, 0)\n')
    result = run("bash", str(SCRIPTS / "deploy_evas.sh"), "--sdk-root", str(sdk), "--venv", str(python), "--check",
                 env=environment)
    assert result.returncode != 0 and "Unexpected EVAS target" in result.stdout
    assert not Path(environment["TEST_HOST_LOG"]).exists()


def test_check_rejects_conflicting_triton_distribution(sdk, installed_sdk):
    python, environment = installed_sdk
    package_metadata(site_directory(python), "triton", "0.0.0")
    result = run("bash", str(SCRIPTS / "deploy_evas.sh"), "--sdk-root", str(sdk), "--venv", str(python), "--check",
                 env=environment)
    assert result.returncode != 0 and "separate triton distribution" in result.stdout
    assert not Path(environment["TEST_HOST_LOG"]).exists()
