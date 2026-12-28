# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""SDK selection, explicit configuration and compiler cache identity."""

import os
from dataclasses import replace
from types import SimpleNamespace

import pytest
from triton.backends.compiler import GPUTarget
from triton.backends.evas import compiler, hardware, launcher, utils


def executable(directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(0o700)
    return path


def make_sdk(root):
    executable(root / "base_env/hgss/bin", "evcc")
    for relative in ("application/visa/include", "base_env/hgss/include", "base_env/hgss/dev/include/devrt",
                     "base_env/hgss/misc/include"):
        (root / relative).mkdir(parents=True)
    return root


@pytest.fixture(autouse=True)
def sdk(tmp_path, monkeypatch):
    root = make_sdk(tmp_path / "sdk with spaces")
    monkeypatch.setenv("EVAS_SDK_ROOT", str(root))
    return root


def test_path_compiler_pair_precedes_sdk_package(tmp_path, monkeypatch):
    paths = tuple(executable(tmp_path, name) for name in ("fc-opt", "fc-translate"))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(compiler.importlib.util, "find_spec", lambda _: pytest.fail("PATH pair should win"))
    assert compiler.sdk_compiler_paths() == tuple(map(str, paths))


@pytest.mark.parametrize("present", ["fc-opt", "fc-translate"])
def test_partial_path_does_not_mix_with_sdk_package(tmp_path, monkeypatch, present):
    executable(tmp_path, present)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(compiler.importlib.util, "find_spec", lambda _: pytest.fail("partial PATH must fail"))
    with pytest.raises(FileNotFoundError, match="both fc-opt and fc-translate"):
        compiler.sdk_compiler_paths()


def test_compiler_pair_must_share_installation(tmp_path, monkeypatch):
    executable(tmp_path / "first", "fc-opt")
    executable(tmp_path / "second", "fc-translate")
    monkeypatch.setenv("PATH", f"{tmp_path}/first:{tmp_path}/second")
    with pytest.raises(ValueError, match="same installation directory"):
        compiler.sdk_compiler_paths()


def test_sdk_package_fallback(tmp_path, monkeypatch):
    package = tmp_path / "sdk"
    paths = tuple(executable(package, name) for name in ("fc-opt", "fc-translate"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setattr(compiler.importlib.util, "find_spec",
                        lambda _: SimpleNamespace(origin=str(package / "__init__.py")))
    assert compiler.sdk_compiler_paths() == tuple(map(str, paths))


def test_missing_sdk_has_actionable_diagnostic(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))

    def missing(_):
        raise ModuleNotFoundError("No module named jax_plugins")

    monkeypatch.setattr(compiler.importlib.util, "find_spec", missing)
    with pytest.raises(FileNotFoundError, match="on PATH or install"):
        compiler.sdk_compiler_paths()


def test_frontend_only_without_sdk(monkeypatch):
    monkeypatch.setattr(compiler, "sdk_toolchain_key", lambda: pytest.fail("frontend-only mode needs no SDK"))
    backend = compiler.EvasBackend(GPUTarget("evaca", "epoch100", 0))
    options = backend.parse_options({"to_ttsharedir": True})
    assert options.to_ttsharedir and options.toolchain_key == ""


@pytest.mark.parametrize("value", [None, ""])
def test_sdk_root_is_required_even_with_evcc_on_path(sdk, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("EVAS_SDK_ROOT")
    else:
        monkeypatch.setenv("EVAS_SDK_ROOT", value)
    monkeypatch.setenv("PATH", str(sdk / "base_env/hgss/bin"))
    for command in (compiler.device_compile_command, launcher.compile_mod_command):
        with pytest.raises(EnvironmentError, match="Set EVAS_SDK_ROOT"):
            command("in.cc", "out")


def test_sdk_root_controls_both_compilers_over_path(sdk, monkeypatch, tmp_path):
    other = make_sdk(tmp_path / "other sdk")
    monkeypatch.setenv("PATH", str(other / "base_env/hgss/bin"))
    monkeypatch.setenv("EVAS_GCC_INSTALL_DIR", "/explicit/gcc")
    device = compiler.device_compile_command("in.cc", "out.elf")
    host = launcher.compile_mod_command("in.cc", "out.so")
    assert device[0] == host[0] == str(sdk / "base_env/hgss/bin/evcc")
    assert str(sdk / "application/visa/include") in device
    assert str(sdk / "base_env/hgss/dev/include/devrt") in device
    assert str(sdk / "base_env/hgss/misc/include") in device
    assert str(sdk / "base_env/hgss/include") in host
    assert "--gcc-install-dir=/explicit/gcc" in host
    assert "--gcc-install-dir=/explicit/gcc" not in device
    assert "-D__riscv_v_vlen=1024" in device and "-D__riscv_v_vlen=1024" in host
    assert "-Wno-unused-but-set-variable" in device and "-Wno-unused-but-set-variable" in host
    assert "-D__evamind_v1" in device and "-D__EVAMIND_DEVICE_V1" in device
    assert str(sdk / "application/visa/include/target/evamind/evamind-v1") in device
    assert not any(str(other) in part for part in device + host)


@pytest.mark.parametrize("changes", [
    {"name": "simulated"},
    {"die_count": 4},
    {"clusters_per_die": 3, "cores_per_cluster": 2},
    {"vector_bits": 512},
    {"visa_target": "simulated/v2"},
    {"device_defines": ("__simulated_v2", )},
])
def test_profile_parameters_reach_sdk_commands_and_invalidate_kernel_cache(sdk, monkeypatch, tmp_path, changes):
    for name in ("fc-opt", "fc-translate"):
        executable(tmp_path, name)
    monkeypatch.setenv("PATH", str(tmp_path))
    backend = compiler.EvasBackend(GPUTarget("evaca", "epoch100", 0))
    before = backend.parse_options({}).hash()
    profile = replace(hardware.EPOCH100, **changes)
    monkeypatch.setattr(hardware, "EPOCH100", profile)
    assert before != backend.parse_options({}).hash()
    device = compiler.device_compile_command("in.cc", "out.elf")
    host = launcher.compile_mod_command("in.cc", "out.so")
    assert f"-D__riscv_v_vlen={profile.vector_bits}" in device
    assert f"-D__riscv_v_vlen={profile.vector_bits}" in host
    assert str(sdk / "application/visa/include/target" / profile.visa_target) in device
    assert [part for part in device if part.startswith("-D")
            ] == [f"-D__riscv_v_vlen={profile.vector_bits}", *(f"-D{define}" for define in profile.device_defines)]
    assert not any(f"-D{define}" in host for define in profile.device_defines)


@pytest.mark.parametrize("missing", ["evcc", "execute permission", "visa", "hgss headers"])
def test_incomplete_sdk_does_not_fall_back_to_path(sdk, monkeypatch, tmp_path, missing):
    other = make_sdk(tmp_path / "working sdk")
    monkeypatch.setenv("PATH", str(other / "base_env/hgss/bin"))
    if missing == "evcc":
        (sdk / "base_env/hgss/bin/evcc").unlink()
    elif missing == "execute permission":
        (sdk / "base_env/hgss/bin/evcc").chmod(0o600)
    elif missing == "visa":
        (sdk / "application/visa/include").rmdir()
    else:
        (sdk / "base_env/hgss/include").rmdir()
    with pytest.raises(FileNotFoundError, match="Set EVAS_SDK_ROOT"):
        utils.get_sdk_root()


@pytest.mark.parametrize("stage", ["device", "host"])
def test_sdk_compile_uses_its_own_child_tools(sdk, monkeypatch, tmp_path, stage):
    evcc = sdk / "base_env/hgss/bin/evcc"
    evcc.write_text('#!/bin/sh\nexec ev-clang "$@"\n')
    child = executable(evcc.parent, "ev-clang")
    child.write_text('''#!/bin/sh
case "$LD_LIBRARY_PATH" in
  "$EVAS_SDK_ROOT/base_env/hgss/lib"*) ;;
  *) exit 41 ;;
esac
while [ "$#" -gt 1 ]; do
  if [ "$1" = -o ]; then printf 'selected-sdk' > "$2"; exit 0; fi
  shift
done
exit 42
''')
    wrong = executable(tmp_path / "unrelated", "ev-clang")
    wrong.write_text("#!/bin/sh\nexit 43\n")
    monkeypatch.setenv("PATH", str(wrong.parent))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/unrelated/lib")
    result = (compiler.compile_device_cpp(b"unused", {})
              if stage == "device" else launcher.compile_module_from_src(b"unused"))
    assert result == b"selected-sdk"
    assert os.environ["PATH"] == str(wrong.parent)
    assert os.environ["LD_LIBRARY_PATH"] == "/unrelated/lib"


def test_sdk_root_and_evcc_changes_invalidate_kernel_and_launcher_keys(sdk, monkeypatch, tmp_path):
    for name in ("fc-opt", "fc-translate"):
        executable(tmp_path, name)
    monkeypatch.setenv("PATH", str(tmp_path))
    backend = compiler.EvasBackend(GPUTarget("evaca", "epoch100", 0))
    first = backend.parse_options({})
    first_host = launcher.compile_mod_command("in.cc", "out.so")
    other = make_sdk(tmp_path / "second sdk")
    monkeypatch.setenv("EVAS_SDK_ROOT", str(other))
    second = backend.parse_options({})
    assert first.hash() != second.hash()
    assert first_host != launcher.compile_mod_command("in.cc", "out.so")
    (other / "base_env/hgss/bin/evcc").write_text("#!/bin/sh\nexit 1\n")
    assert second.hash() != backend.parse_options({}).hash()
