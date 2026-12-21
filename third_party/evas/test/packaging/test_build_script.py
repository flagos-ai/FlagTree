# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Exercise build orchestration with real wheel tools and a substituted pip build.

The source fixture is deliberately tiny: no FlagTree compiler, SDK, downloads or
in-place checkout changes are needed. Only the wheel stripping test compiles a
small host shared library.
"""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import wheel
from wheel.wheelfile import WheelFile

import packaging

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/build_flagtree_evas.sh"


def run(script, mode, environment):
    return subprocess.run(["bash", str(script), *mode], env=environment, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT)


@pytest.fixture
def build_tree(tmp_path, python_venv):
    root = tmp_path / "source tree"
    script = root / "third_party/evas/scripts" / SCRIPT.name
    script.parent.mkdir(parents=True)
    shutil.copy2(SCRIPT, script)
    for name in ("CMakeLists.txt", "backend/compiler.py", "backend/driver.py", "triton_evas.cc", "include/placeholder",
                 "lib/placeholder", "bin/CMakeLists.txt", "bin/triton-opt.cpp", "language/placeholder"):
        target = root / "third_party/evas" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    for name in ("CMakeLists.txt", "LICENSE"):
        target = root / "third_party/flir" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    llvm = tmp_path / "LLVM installation"
    for name in ("bin/mlir-tblgen", "lib/cmake/llvm/LLVMConfig.cmake", "lib/cmake/mlir/MLIRConfig.cmake"):
        target = llvm / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    # Preflight only checks module availability; pip calls are intercepted by
    # the wrapper and only wheel/packaging run for real during unpack/pack.
    modules = tmp_path / "build modules"
    modules.mkdir()
    for name in ("pip", "setuptools", "pybind11", "pybind11_stubgen"):
        (modules / f"{name}.py").touch()
    for module in (wheel, packaging):
        (modules / module.__name__).symlink_to(Path(module.__file__).parent, target_is_directory=True)
    wrapper = tmp_path / "python wrapper.py"
    wrapper.write_text('''import json, os, pathlib, shutil, signal, sys
if sys.argv[1:4] == ["-m", "wheel", "pack"] and os.environ.get("TEST_PACK_STATUS"):
    destination = pathlib.Path(sys.argv[sys.argv.index("--dest-dir") + 1])
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "partial.whl").write_bytes(b"incomplete wheel")
    sys.exit(int(os.environ["TEST_PACK_STATUS"]))
if sys.argv[1:3] != ["-m", "pip"]:
    os.execv(os.environ["TEST_PYTHON"], [os.environ["TEST_PYTHON"], *sys.argv[1:]])
with open(os.environ["TEST_CALL_LOG"], "a") as log:
    log.write(json.dumps({"args": sys.argv[1:], "backend": os.environ["FLAGTREE_BACKEND"],
                          "offline": os.environ.get("TRITON_OFFLINE_BUILD", ""),
                          "cmake": os.environ.get("TRITON_APPEND_CMAKE_ARGS", "")}) + "\\n")
if sys.argv[3] == "wheel":
    destination = pathlib.Path(sys.argv[sys.argv.index("--wheel-dir") + 1])
    destination.mkdir(parents=True)
    for index in range(int(os.environ.get("TEST_WHEEL_COUNT", "1"))):
        name = pathlib.Path(os.environ["TEST_INPUT_WHEEL"]).name
        if index:
            name = "extra-" + name
        shutil.copy2(os.environ["TEST_INPUT_WHEEL"], destination / name)
if os.environ.get("TEST_PARENT_SIGNAL"):
    os.kill(os.getppid(), signal.SIGTERM)
sys.exit(int(os.environ.get("TEST_PIP_STATUS", "0")))
''')
    python = tmp_path / "python wrapper"
    python.write_text(f'#!/usr/bin/env bash\nexec {shlex.quote(str(python_venv / "bin/python"))} '
                      f'{shlex.quote(str(wrapper))} "$@"\n')
    python.chmod(0o755)
    stage = tmp_path / "temporary stages"
    stage.mkdir()
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("LLVM_", "TRITON_", "FLAGTREE_", "USE_FLIR", "USE_FLAGTREE_MLIR_BUILD", "MAX_JOBS",
                               "WHEEL_DIR"))
    }
    environment.update(PYTHON=str(python), TEST_PYTHON=str(python_venv / "bin/python"),
                       TEST_CALL_LOG=str(tmp_path / "calls.jsonl"), PYTHONPATH=str(modules), LLVM_SYSPATH=str(llvm),
                       TMPDIR=str(stage))
    return script, environment


def input_wheel(directory, payload=b"not used by preflight"):
    path = directory / "flagtree-0.0.0-py3-none-any.whl"
    with WheelFile(path, "w") as wheel:
        if payload is not None:
            for name in ("triton/_C/libtriton.so", "triton/libversioned.so.1"):
                wheel.writestr(name, payload)
        wheel.writestr("triton/LICENSE", b"retained notice")
        wheel.writestr("flagtree-0.0.0.dist-info/METADATA", b"Metadata-Version: 2.1\nName: flagtree\nVersion: 0.0.0\n")
        wheel.writestr("flagtree-0.0.0.dist-info/WHEEL",
                       b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
    return path


def test_help_and_invalid_mode():
    assert run(SCRIPT, ["--help"], os.environ).returncode == 0
    for args in (["--help", "--wheel"], ["--unknown"], ["--wheel", "--editable"]):
        result = run(SCRIPT, args, os.environ)
        assert result.returncode != 0, result.stdout


def test_wrong_python_fails_before_building(tmp_path):
    fake = tmp_path / "python39"
    fake.write_text(f'#!/usr/bin/env bash\nexec {shlex.quote(sys.executable)} -c '
                    '\'import sys; sys.version_info = (3, 9, 18); exec(sys.stdin.read())\'\n')
    fake.chmod(0o755)
    result = run(SCRIPT, ["--check"], dict(os.environ, PYTHON=str(fake)))
    assert result.returncode != 0 and "Python 3.10-3.14 is required" in result.stdout


def test_offline_build_normalizes_truthy_flag(build_tree):
    script, environment = build_tree
    environment["TRITON_OFFLINE_BUILD"] = "1"
    result = run(script, ["--editable"], environment)
    assert result.returncode == 0, result.stdout
    call, = [json.loads(line) for line in Path(environment["TEST_CALL_LOG"]).read_text().splitlines()]
    assert call["offline"] == "ON"


def test_preflight_does_not_run_pip(build_tree):
    script, environment = build_tree
    result = run(script, ["--check"], environment)
    assert result.returncode == 0, result.stdout
    assert "compilation was not run" in result.stdout
    assert not Path(environment["TEST_CALL_LOG"]).exists()


@pytest.mark.parametrize("setting", ["TRITON_OFFLINE_BUILD", "FLAGTREE_OFFLINE_BUILD_DIR", "USE_FLIR"])
def test_missing_flir_is_rejected_before_offline_build(build_tree, setting):
    script, environment = build_tree
    shutil.rmtree(script.parents[2] / "flir")
    environment[setting] = "OFF" if setting == "USE_FLIR" else "ON"
    result = run(script, ["--wheel"], environment)
    assert result.returncode != 0 and "FLIR requires CMakeLists.txt and LICENSE" in result.stdout
    assert not Path(environment["TEST_CALL_LOG"]).exists()


def test_online_build_can_defer_flir_download(build_tree):
    script, environment = build_tree
    shutil.rmtree(script.parents[2] / "flir")
    result = run(script, ["--editable"], environment)
    assert result.returncode == 0, result.stdout
    assert "will obtain the pinned public FLIR checkout" in result.stdout


def test_flir_license_is_required_for_packaging(build_tree):
    script, environment = build_tree
    (script.parents[2] / "flir/LICENSE").unlink()
    result = run(script, ["--check"], environment)
    assert result.returncode != 0 and "FLIR requires CMakeLists.txt and LICENSE" in result.stdout


def test_offline_build_requires_explicit_llvm(build_tree):
    script, environment = build_tree
    environment.pop("LLVM_SYSPATH")
    environment["TRITON_OFFLINE_BUILD"] = "ON"
    result = run(script, ["--check"], environment)
    assert result.returncode != 0 and "Offline build requires LLVM_SYSPATH" in result.stdout
    assert not Path(environment["TEST_CALL_LOG"]).exists()


@pytest.mark.parametrize("override", [False, True])
def test_mlir_wheel_selection_matches_setup(build_tree, override):
    script, environment = build_tree
    modules = Path(environment["PYTHONPATH"])
    info = modules / "mlir-0.0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: mlir\nVersion: 0.0.0\n")
    (modules / "mlir.py").touch()
    environment["LLVM_SYSPATH"] = "/unused-when-mlir-wheel-is-selected"
    if override:
        environment["USE_FLAGTREE_MLIR_BUILD"] = "1"
    result = run(script, ["--check"], environment)
    if override:
        assert result.returncode == 0 and "installed mlir wheel" in result.stdout
    else:
        assert result.returncode != 0 and "Choose the mlir wheel or explicit LLVM paths" in result.stdout


@pytest.mark.parametrize("setting,value,message", [
    ("MAX_JOBS", "0", "positive integer"),
    ("LLVM_SYSPATH", "/missing-llvm", "LLVM_SYSPATH is missing"),
])
def test_invalid_build_settings(build_tree, setting, value, message):
    script, environment = build_tree
    environment[setting] = value
    result = run(script, ["--check"], environment)
    assert result.returncode != 0 and message in result.stdout
    assert not Path(environment["TEST_CALL_LOG"]).exists()


def test_editable_forwards_selected_environment(build_tree):
    script, environment = build_tree
    result = run(script, ["--editable"], environment)
    assert result.returncode == 0, result.stdout
    call, = [json.loads(line) for line in Path(environment["TEST_CALL_LOG"]).read_text().splitlines()]
    assert call["backend"] == "evas"
    assert call["args"] == ["-m", "pip", "install", "--editable", ".", "--no-build-isolation", "--no-deps", "--verbose"]
    assert not list(Path(environment["TMPDIR"]).iterdir())


def test_wheel_stripping_updates_record_and_keeps_originals(build_tree, tmp_path):
    script, environment = build_tree
    compiler = shutil.which("cc")
    if not compiler:
        pytest.skip("Requires a host C compiler for the shared-library fixture")
    source = tmp_path / "fixture.c"
    source.write_text("int probe(void) { return 0; }\n")
    library = source.with_suffix(".so")
    subprocess.run([compiler, "-g", "-shared", "-fPIC", str(source), "-o", str(library)], check=True)
    payload = library.read_bytes()
    assert b".debug_info" in payload
    wheel = input_wheel(tmp_path, payload)
    original = wheel.read_bytes()
    # A relative WHEEL_DIR is relative to FlagTree, even from another cwd.
    environment.update(TEST_INPUT_WHEEL=str(wheel), WHEEL_DIR="release output",
                       TRITON_APPEND_CMAKE_ARGS="-DCMAKE_BUILD_TYPE=RelWithDebInfo -DTRITON_BUILD_UT=OFF")
    result = run(script, ["--wheel"], environment)
    assert result.returncode == 0, result.stdout
    output, = list((script.parents[3] / "release output").glob("*.whl"))
    with WheelFile(output) as archive:
        # WheelFile.read verifies the regenerated RECORD hash for each entry.
        for name in ("triton/_C/libtriton.so", "triton/libversioned.so.1"):
            stripped = archive.read(name)
            assert stripped.startswith(b"\x7fELF") and b".debug_info" not in stripped
            assert len(stripped) < len(payload)
        assert archive.read("triton/LICENSE") == b"retained notice"
    assert wheel.read_bytes() == original and library.read_bytes() == payload
    call = json.loads(Path(environment["TEST_CALL_LOG"]).read_text())
    assert call["cmake"] == "-DCMAKE_BUILD_TYPE=Release -DCMAKE_BUILD_TYPE=RelWithDebInfo -DTRITON_BUILD_UT=OFF"
    assert "--no-deps" in call["args"] and "--no-build-isolation" in call["args"]
    assert not list(Path(environment["TMPDIR"]).iterdir())


@pytest.mark.parametrize("failure", ["pip", "signal", "no_wheel", "two_wheels", "strip", "find", "pack", "cp", "mv"])
def test_wheel_failure_cleans_stage_and_does_not_publish(build_tree, tmp_path, failure):
    script, environment = build_tree
    publication = failure in ("pack", "cp", "mv")
    wheel = input_wheel(tmp_path, payload=None if publication else b"unused library")
    environment["TEST_INPUT_WHEEL"] = str(wheel)
    output = script.parents[3] / "dist"
    existing = output / wheel.name
    if publication:
        output.mkdir()
        existing.write_bytes(b"previous release")
    if failure == "pip":
        environment["TEST_PIP_STATUS"] = "7"
    elif failure == "signal":
        environment["TEST_PARENT_SIGNAL"] = "TERM"
    elif failure == "pack":
        environment["TEST_PACK_STATUS"] = "8"
    elif failure in ("no_wheel", "two_wheels"):
        environment["TEST_WHEEL_COUNT"] = "0" if failure == "no_wheel" else "2"
    else:
        tools = tmp_path / "failing tools"
        tools.mkdir()
        tool = tools / failure
        tool.write_text("#!/bin/sh\nexit 9\n")
        tool.chmod(0o755)
        environment["PATH"] = str(tools) + os.pathsep + environment["PATH"]
    result = run(script, ["--wheel"], environment)
    assert result.returncode != 0, result.stdout
    assert Path(environment["TEST_CALL_LOG"]).exists(), result.stdout
    if failure in ("strip", "find", "cp", "mv"):
        assert result.returncode == 9, result.stdout
    elif failure == "pip":
        assert result.returncode == 7, result.stdout
    elif failure == "signal":
        assert result.returncode == 143, result.stdout
    elif failure == "pack":
        assert result.returncode == 8, result.stdout
    else:
        assert "Expected exactly one built wheel" in result.stdout
    if publication:
        assert existing.read_bytes() == b"previous release"
        assert list(output.iterdir()) == [existing]
    else:
        assert not output.exists()
    assert not list(Path(environment["TMPDIR"]).iterdir())
