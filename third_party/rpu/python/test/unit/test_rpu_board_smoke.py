"""Host checks for board-test dispatch and per-core result validation."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def smoke():
    path = Path(__file__).parents[1] / "board" / "lk_board_smoke.py"
    spec = importlib.util.spec_from_file_location("rpu_board_smoke", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_explicit_runner_overrides_path(smoke, tmp_path, monkeypatch):
    current = tmp_path / "current" / "launch_kernel_runner"
    stale = tmp_path / "old" / "launch_kernel_runner"
    for path in (current, stale):
        path.parent.mkdir()
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)
    monkeypatch.setenv("PATH", str(stale.parent))
    monkeypatch.setenv("RPU_LK_RUNNER", str(current))
    assert smoke._resolve_runner() == str(current)
    current.unlink()
    with pytest.raises(smoke.Skip, match="not found"):
        smoke._resolve_runner()


@pytest.mark.parametrize("corrupt", ["none", "value", "guard"])
def test_each_core_output_is_checked(smoke, tmp_path, monkeypatch, corrupt):
    runner = tmp_path / "runner"
    runner.write_text(f"#!{sys.executable}\n"
                      "import os, pathlib, sys\n"
                      "cores = int(sys.argv[2])\n"
                      "specs = [arg.split(':', 2) for arg in sys.argv[5:]]\n"
                      "output = next(arg for arg in specs if arg[0] == 'out')\n"
                      "source = next(arg for arg in specs if arg[0] == 'in')\n"
                      "for core in range(cores):\n"
                      "    data = bytearray(pathlib.Path(source[2]).read_bytes())\n"
                      "    data.extend(bytes(int(output[1]) - len(data)))\n"
                      "    if core == 2 and os.environ['CORRUPT'] == 'value': data[0:2] = b'\\x00\\x7c'\n"
                      "    if core == 2 and os.environ['CORRUPT'] == 'guard': data[-1] = 1\n"
                      "    path = output[2] % core if cores > 1 else output[2]\n"
                      "    pathlib.Path(path).write_bytes(data)\n")
    runner.chmod(0o755)
    monkeypatch.setenv("RPU_LK_SUDO", "0")
    monkeypatch.setenv("CORRUPT", corrupt)
    monkeypatch.setattr(smoke, "_compile_case", lambda _: b"test ELF")
    golden = np.arange(16, dtype=np.float16)
    case = dict(name="copy", kernel=lambda: None, args=[None, golden], out_index=0, out_elems=16, golden=golden,
                compare="exact", metadata={})
    result = smoke._run_one(case, str(runner), tmp_path, False, (1, 4))
    if corrupt == "none":
        assert result == "PASS"
    else:
        assert "cores=4 core=2" in result
        assert ("guard changed" if corrupt == "guard" else "mismatch") in result


@pytest.fixture
def profile_board():
    path = Path(__file__).parents[1] / "board" / "_profile_board.py"
    spec = importlib.util.spec_from_file_location("rpu_profile_board", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("changed", ["elf", "geometry"])
def test_profile_prepared_binding_rejects_drift(profile_board, tmp_path, changed):
    from types import SimpleNamespace

    contract = SimpleNamespace(cores=2, launch_grid=(1, 2, 1))
    ref = tmp_path / "kernel.ref"
    ref.write_bytes(b"prepared ELF")
    manifest = tmp_path / "test.launch"
    manifest.write_text('ref "kernel.ref"\ncores 2\ngrid 1 2 1\n')
    generation = dict(cores=2, grid=[1, 2, 1], artifacts={"ref": profile_board.sha256(ref)},
                      manifest_sha256=profile_board.sha256(manifest), inputs={})
    profile_board.write_json(tmp_path / "generation.json", generation)
    profile_board.verify_prepared(tmp_path, contract)
    if changed == "elf":
        ref.write_bytes(b"another ELF")
    else:
        contract = SimpleNamespace(cores=4, launch_grid=(1, 2, 1))
    with pytest.raises(AssertionError, match="Prepared"):
        profile_board.verify_prepared(tmp_path, contract)


def test_profile_output_guard_checked_on_each_core(profile_board, tmp_path):
    elements = 8
    for core in range(4):
        value = np.concatenate([
            np.arange(elements, dtype="<f2").view("<u2"),
            np.full(profile_board.GUARD_ELEMENTS, profile_board.GUARD, dtype="<u2")
        ])
        value.tofile(tmp_path / f"output_{core}.bin")
    assert profile_board.read_outputs(tmp_path, 4, elements).shape == (4, elements)
    value[-1] ^= 1
    value.tofile(tmp_path / "output_2.bin")
    with pytest.raises(AssertionError, match="core 2: output guard"):
        profile_board.read_outputs(tmp_path, 4, elements)


def test_profile_timeout_keeps_log_and_targets_only_own_launch(profile_board, tmp_path, monkeypatch):
    import re
    import subprocess

    runner = tmp_path / "profile_runner"
    runner.write_text("#!/bin/sh\nexit 0\n")
    runner.chmod(0o755)
    monkeypatch.setenv("RPU_PROFILE_RUNNER", str(runner))
    monkeypatch.setattr(profile_board.os, "geteuid", lambda: 1000)
    (tmp_path / "test.launch").write_text("test")
    (tmp_path / "launch.json").write_text('{"completed":true}')
    (tmp_path / "output_0.bin").write_bytes(b"stale")
    commands = []
    waits = []

    class BlockedLaunch:
        pid = 123456

        def communicate(self, timeout):
            waits.append(timeout)
            raise subprocess.TimeoutExpired("owned dispatch", timeout, output="partial output", stderr="partial error")

    def run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    def cannot_kill_group(pid, sig):
        assert pid == BlockedLaunch.pid
        raise PermissionError("sudo created another session")

    monkeypatch.setattr(profile_board.subprocess, "run", run)
    monkeypatch.setattr(profile_board.subprocess, "Popen", lambda *args, **kwargs: BlockedLaunch())
    monkeypatch.setattr(profile_board.os, "killpg", cannot_kill_group)
    with pytest.raises(RuntimeError, match="board launch timed out"):
        profile_board.launch(tmp_path)
    log = (tmp_path / "launch.log").read_text()
    assert "partial output" in log and "partial error" in log and "not reaped" in log
    assert str(BlockedLaunch.pid) in log and waits == [120, 5]
    assert not (tmp_path / "launch.json").exists() and not (tmp_path / "output_0.bin").exists()
    cleanup, = [command for command in commands if "pkill" in command]
    assert cleanup[:5] == ["sudo", "-n", "pkill", "-KILL", "-f"]
    pattern = cleanup[-1]
    own_command = f"{runner} {tmp_path / 'test.launch'} {tmp_path / 'launch.json'}"
    assert pattern.startswith("^") and pattern.endswith("$")
    assert re.fullmatch(pattern, own_command)
    assert not re.search(pattern, own_command.replace("test.launch", "other.launch"))
    assert not re.search(pattern, "unrelated-shell " + own_command)


def test_failed_profile_prepare_cannot_reuse_old_completion(profile_board, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from triton.backends.rpu import profile

    directory = tmp_path / "case"
    directory.mkdir()
    contract = SimpleNamespace(cores=1, launch_grid=(1, 1, 1))
    (directory / "kernel.ref").write_bytes(b"old ELF")
    (directory / "test.launch").write_text('ref "kernel.ref"\ncores 1\ngrid 1 1 1\n')
    profile_board.write_json(
        directory / "generation.json", {
            "cores": 1, "grid": [1, 1, 1], "artifacts": {"ref": profile_board.sha256(directory / "kernel.ref")},
            "manifest_sha256": profile_board.sha256(directory / "test.launch"), "inputs": {}
        })
    profile_board.write_json(directory / "launch.json", {"completed": True, "cores": 1, "grid": [1, 1, 1]})
    profile_board.write_json(
        directory / "execution.json", {
            "ref_sha256": profile_board.sha256(directory / "kernel.ref"), "manifest_sha256": profile_board.sha256(
                directory / "test.launch")
        })
    for name in ("output_0.bin", "output_7.bin"):
        (directory / name).write_bytes(b"old successful output")
    (directory / "output_init.bin").write_bytes(b"input guard")

    def fail_compile(*args, **kwargs):
        raise RuntimeError("injected compilation failure")

    monkeypatch.setattr(profile, "compile_profile", fail_compile)
    with pytest.raises(RuntimeError, match="injected compilation failure"):
        profile_board.compile_contract(contract, directory)
    assert not any(
        (directory / name).exists() for name in ("launch.json", "execution.json", "output_0.bin", "output_7.bin"))
    assert (directory / "output_init.bin").read_bytes() == b"input guard"
    args = SimpleNamespace(output=tmp_path, cases=["case"], prepare_only=False, check_only=True, require_board=False)
    with pytest.raises(FileNotFoundError):
        profile_board.run_suite(args, {"case": contract}, None,
                                lambda *_: pytest.fail("stale results reached the numerical check"))


@pytest.mark.parametrize("argument", ['u32 1 0', 'spm 1 1 4 "-" "-"', 'ddr 1 256 4 "-" "-"'])
def test_profile_runner_rejects_odd_paired_register(argument, tmp_path):
    import os
    import subprocess

    runner = os.environ.get("RPU_PROFILE_RUNNER")
    if not runner:
        pytest.skip("set RPU_PROFILE_RUNNER to test the compiled manifest parser")
    manifest = tmp_path / "test.launch"
    manifest.write_text('ref "missing.ref"\nkernel "unused"\ncores 1\ngrid 1 1 1\n' + argument + "\n")
    result = tmp_path / "result.json"
    result.write_text("unchanged")
    process = subprocess.run([runner, str(manifest), str(result)], capture_output=True, text=True, timeout=10)
    assert process.returncode != 0
    assert "Paired argument registers must start at an even index" in process.stderr
    assert result.read_text() == "unchanged"


def test_board_preflight_accepts_official_hxcc_only_package(smoke, tmp_path, monkeypatch):
    compiler = tmp_path / "bin/hxcc"
    compiler.parent.mkdir()
    compiler.write_text("#!/bin/sh\nexit 0\n")
    compiler.chmod(0o755)
    monkeypatch.setenv("RPU_LLVM_ROOT", str(tmp_path))
    monkeypatch.delenv("HXCC_ROOT", raising=False)
    monkeypatch.delenv("RPU_HXCC", raising=False)
    assert smoke._resolve_hxcc() == compiler
    compiler.unlink()
    with pytest.raises(smoke.Skip, match="no official Hxcc"):
        smoke._resolve_hxcc()
