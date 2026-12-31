# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""SDK-free tests for the EVAS CI test runner and release verification scripts."""

import base64
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from wheel.wheelfile import WheelFile

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
FLIR_LICENSE = Path(__file__).resolve().parents[4] / "third_party/flir/LICENSE"
TEST_SCRIPT = SCRIPTS / "test_evas.sh"
RELEASE_SCRIPT = SCRIPTS / "verify_release_evas.sh"
ENV_SCRIPT = SCRIPTS / "env_evas.sh"


def run(*args, **kwargs):
    return subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kwargs)


def _record_digest(payload: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=").decode("ascii")


def _build_synthetic_evas_wheel(
    directory: Path,
    *,
    name: str = "flagtree",
    version: str = "0.7.0+evas3.6",
    marker: str = "evas",
    include_marker: bool = True,
    include_flir_license: bool = True,
    flir_license_bytes: bytes | None = None,
    include_top_license: bool = True,
    so_payload: bytes = b"\x7fELF\x02\x01\x01\x00stripped-test-so",
    lowered_ir: str = "func.func @add() { linalg.add; memref.copy }",
    extra_files: dict[str, bytes] | None = None,
    corrupt_record: bool = False,
) -> Path:
    wheel_path = directory / f"{name}-{version}-py3-none-any.whl"
    dist_info = f"{name}-{version}.dist-info"
    if flir_license_bytes is None:
        flir_license_bytes = FLIR_LICENSE.read_bytes() if FLIR_LICENSE.is_file() else b"MIT License\n"

    entries: dict[str, bytes] = {
        "triton/__init__.py": ("from .backends.compiler import GPUTarget\n"
                               "def compile(src, target=None, options=None):\n"
                               "    class _Result:\n"
                               f"        asm = {{'elf': {lowered_ir.encode()!r}}}\n"
                               "    return _Result()\n").encode(),
        "triton/_flagtree_backend.py":
        ("from pathlib import Path\n"
         "FLAGTREE_BACKEND = (Path(__file__).parent / 'FLAGTREE_BACKEND').read_text().strip()\n").encode(),
        "triton/_C/__init__.py":
        ("from types import SimpleNamespace\n"
         "libtriton = SimpleNamespace(evas=SimpleNamespace(is_evas_available=lambda: True))\n").encode(),
        "triton/_C/libtriton.so":
        so_payload,
        "triton/backends/__init__.py":
        b"",
        "triton/backends/compiler.py": ("from dataclasses import dataclass\n"
                                        "@dataclass(frozen=True)\n"
                                        "class GPUTarget:\n"
                                        "    backend: str\n"
                                        "    arch: str\n"
                                        "    warp_size: int\n").encode(),
        "triton/backends/evas/__init__.py":
        b"",
        "triton/backends/evas/compiler.py":
        b"class EvasBackend: pass\n",
        "triton/backends/evas/driver.py":
        b"",
        "triton/backends/evas/launcher.py":
        b"",
        "triton/backends/evas/arg_access.py":
        b"",
        "triton/backends/evas/access_regions.py":
        b"",
        "triton/backends/evas/buffer_bridge.py":
        b"",
        "triton/backends/evas/local_shards.py":
        b"",
        "triton/backends/evas/readonly_data.py":
        b"",
        "triton/backends/evas/eager.py":
        b"",
        "triton/backends/evas/hardware.py":
        b"",
        "triton/backends/evas/utils.py":
        b"",
        "triton/language/__init__.py":
        b"",
        "triton/language/extra/__init__.py":
        b"",
        "triton/language/extra/evas/__init__.py":
        b"def topk(*args, **kwargs): pass\n",
        "triton/language/extra/evas/libdevice.py":
        b"",
        f"{dist_info}/METADATA":
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n".encode(),
        f"{dist_info}/WHEEL":
        b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    if include_marker:
        entries["triton/FLAGTREE_BACKEND"] = marker.encode()
    if include_flir_license:
        entries["triton/backends/evas/LICENSE.FLIR"] = flir_license_bytes
    if include_top_license:
        entries[f"{dist_info}/LICENSE"] = b"MIT License\n"
    if extra_files:
        entries.update(extra_files)

    if corrupt_record:
        record_lines = [f"{k},{_record_digest(v)},{len(v)}" for k, v in sorted(entries.items())]
        record_lines[0] = record_lines[0].replace("sha256=", "sha256=BADHASH")
        record_lines.append(f"{dist_info}/RECORD,,")
        with zipfile.ZipFile(wheel_path, "w") as archive:
            for k, v in sorted(entries.items()):
                archive.writestr(k, v)
            archive.writestr(f"{dist_info}/RECORD", "\n".join(record_lines) + "\n")
    else:
        with WheelFile(wheel_path, "w") as archive:
            for k, v in sorted(entries.items()):
                archive.writestr(k, v)
    return wheel_path


def test_all_scripts_help_and_usage():
    res_test = run("bash", str(TEST_SCRIPT), "--help")
    assert res_test.returncode == 0, res_test.stdout
    for token in ("--host", "--standalone", "--lit", "--sdk", "--all", "--junit-dir", "--rebuild"):
        assert token in res_test.stdout

    res_rel = run("bash", str(RELEASE_SCRIPT), "--help")
    assert res_rel.returncode == 0, res_rel.stdout
    for token in ("--wheel", "--build-wheel", "--expected-version", "--sdk-root", "Stage 1", "Stage 2", "Stage 3"):
        assert token in res_rel.stdout

    res_env = run("bash", "-c", 'source "$1" --help', "_", str(ENV_SCRIPT))
    assert res_env.returncode == 0, res_env.stdout
    assert "EVAS_GCC_INSTALL_DIR" in res_env.stdout and "SDK_ROOT" in res_env.stdout


@pytest.mark.parametrize(
    "args,expected",
    [
        (["--unknown"], "Unknown option"),
        (["--build-dir"], "requires a value"),
        (["--host", "--sdk"], "Choose only one mode"),
        (["--sdk"], "--sdk requires --sdk-root"),
        (["--lit", "--build-dir", "/nonexistent-evas-build-dir"], "Build directory does not exist"),
    ],
)
def test_test_evas_script_argument_validation(args, expected):
    env = dict(os.environ)
    env.pop("EVAS_SDK_ROOT", None)
    result = run("bash", str(TEST_SCRIPT), *args, env=env)
    assert result.returncode != 0
    assert expected in result.stdout


def test_test_evas_lit_rejects_build_dir_without_triton_opt(tmp_path):
    build_dir = tmp_path / "empty-build"
    build_dir.mkdir()
    result = run("bash", str(TEST_SCRIPT), "--lit", "--build-dir", str(build_dir), "--python", sys.executable)
    assert result.returncode != 0
    assert "bin/triton-opt" in result.stdout


@pytest.mark.parametrize(
    "args,expected",
    [
        ([], "Specify either --wheel FILE or --build-wheel"),
        (["--unknown"], "Unknown option"),
        (["--wheel", "a.whl", "--build-wheel"], "cannot be combined"),
        (["--wheel", "a.whl", "--deploy-to-sdk-venv", "--check-sdk-venv"], "cannot be combined"),
        (["--wheel", "a.whl", "--deploy-to-sdk-venv"], "require both --sdk-root and --sdk-venv"),
        (["--wheel", "a.whl", "--sdk-root", "/tmp", "--skip-frontend-smoke"], "cannot be combined"),
        (["--wheel", "/nonexistent-flagtree.whl"], "existing .whl file"),
    ],
)
def test_verify_release_argument_validation(args, expected):
    result = run("bash", str(RELEASE_SCRIPT), *args)
    assert result.returncode != 0
    assert expected in result.stdout


def test_verify_release_static_audit_and_isolated_smoke_pass(tmp_path):
    wheel = _build_synthetic_evas_wheel(tmp_path)
    stage_tmp = tmp_path / "tmp"
    stage_tmp.mkdir()
    env = dict(os.environ, TMPDIR=str(stage_tmp))

    # Stage 1 + Stage 2 with isolated venv install and out-of-tree import check.
    result = run(
        "bash",
        str(RELEASE_SCRIPT),
        "--wheel",
        str(wheel),
        "--python",
        sys.executable,
        "--expected-version",
        "0.7.0+evas3.6",
        env=env,
    )
    assert result.returncode == 0, result.stdout
    assert "Stage 1 passed" in result.stdout
    assert "Stage 2 passed" in result.stdout
    assert not list(stage_tmp.iterdir())


def test_verify_release_stage2_rejects_residual_triton_ir(tmp_path):
    wheel = _build_synthetic_evas_wheel(tmp_path, lowered_ir="func.func @add() { linalg.add; memref.copy; tts.gather }")
    result = run("bash", str(RELEASE_SCRIPT), "--wheel", str(wheel), "--python", sys.executable)
    assert result.returncode != 0
    assert "Stage 1 passed" in result.stdout
    assert "residual 'tts.'" in result.stdout


def test_verify_release_rejects_version_mismatch(tmp_path):
    wheel = _build_synthetic_evas_wheel(tmp_path, version="0.7.0+evas3.6")
    result = run(
        "bash",
        str(RELEASE_SCRIPT),
        "--wheel",
        str(wheel),
        "--python",
        sys.executable,
        "--expected-version",
        "0.8.0+evas3.6",
        "--skip-frontend-smoke",
    )
    assert result.returncode != 0
    assert "Expected wheel Version" in result.stdout


@pytest.mark.parametrize(
    "kind,kwargs,expected",
    [
        ("wrong_name", {"name": "triton"}, "Expected wheel Name 'flagtree'"),
        ("missing_marker", {"include_marker": False}, "missing required EVAS entries"),
        ("wrong_marker", {"marker": "nvidia"}, "FLAGTREE_BACKEND must be 'evas'"),
        ("missing_flir_license", {"include_flir_license": False}, "LICENSE.FLIR"),
        ("wrong_flir_license", {"flir_license_bytes": b"tampered"}, "does not match third_party/flir/LICENSE"),
        ("missing_top_license", {"include_top_license": False}, "missing top-level LICENSE"),
        ("leaked_plugin", {"extra_files": {"triton/instrumentation/libGPUInstrumentationTestLib.so": b"\x7fELF"}
                           }, "forbidden files"),
        ("leaked_nvidia", {"extra_files": {"triton/backends/nvidia/compiler.py": b""}}, "forbidden files"),
        ("leaked_triton_opt", {"extra_files": {"triton/bin/triton-opt": b"\x7fELF"}}, "forbidden files"),
        ("unstripped_so", {"so_payload": b"\x7fELF\x00.debug_info\x00"}, "was not stripped"),
        ("non_elf_so", {"so_payload": b"not-an-elf"}, "not an ELF file"),
        ("corrupt_record", {"corrupt_record": True}, "RECORD sha256 mismatch"),
    ],
)
def test_verify_release_static_audit_rejects_regressions(tmp_path, kind, kwargs, expected):
    wheel = _build_synthetic_evas_wheel(tmp_path, **kwargs)
    release_script = RELEASE_SCRIPT
    if kind == "wrong_flir_license":
        release_script = tmp_path / "third_party/evas/scripts" / RELEASE_SCRIPT.name
        release_script.parent.mkdir(parents=True)
        shutil.copy2(RELEASE_SCRIPT, release_script)
        license_path = tmp_path / "third_party/flir/LICENSE"
        license_path.parent.mkdir(parents=True)
        license_path.write_bytes(b"Synthetic FLIR license for testing release validation.\n")
    result = run(
        "bash",
        str(release_script),
        "--wheel",
        str(wheel),
        "--python",
        sys.executable,
        "--skip-frontend-smoke",
    )
    assert result.returncode != 0, f"{kind} unexpectedly passed:\n{result.stdout}"
    assert expected in result.stdout, result.stdout


def test_verify_release_rejects_unstripped_real_compiled_so(tmp_path):
    compiler = shutil.which("cc")
    if not compiler:
        pytest.skip("Requires a host C compiler")
    src = tmp_path / "probe.c"
    src.write_text("int probe(void) { return 42; }\n")
    so = tmp_path / "libprobe.so"
    subprocess.run([compiler, "-g", "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    wheel = _build_synthetic_evas_wheel(tmp_path, so_payload=so.read_bytes())
    result = run(
        "bash",
        str(RELEASE_SCRIPT),
        "--wheel",
        str(wheel),
        "--python",
        sys.executable,
        "--skip-frontend-smoke",
    )
    assert result.returncode != 0
    assert "was not stripped" in result.stdout


def test_verify_release_accepts_stripped_so_with_rodata_debug_strings(tmp_path):
    compiler = shutil.which("cc")
    strip_bin = shutil.which("strip")
    if not compiler or not strip_bin:
        pytest.skip("Requires host C compiler and strip")
    src = tmp_path / "llvm_like.c"
    # Mirrors statically linked LLVM DWARF diagnostic literals inside .rodata.
    src.write_text('const char *probe_msg(void) { return "Verifying .debug_info .debug_line .debug_abbrev"; }\n')
    so = tmp_path / "libllvm_like.so"
    subprocess.run([compiler, "-g", "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    unstripped_dir = tmp_path / "unstripped"
    unstripped_dir.mkdir()
    unstripped_wheel = _build_synthetic_evas_wheel(unstripped_dir, so_payload=so.read_bytes())
    res_unstripped = run(
        "bash",
        str(RELEASE_SCRIPT),
        "--wheel",
        str(unstripped_wheel),
        "--python",
        sys.executable,
        "--skip-frontend-smoke",
    )
    assert res_unstripped.returncode != 0
    assert "was not stripped" in res_unstripped.stdout

    subprocess.run([strip_bin, "--strip-debug", str(so)], check=True)
    stripped_bytes = so.read_bytes()
    assert b".debug_info" in stripped_bytes
    stripped_dir = tmp_path / "stripped"
    stripped_dir.mkdir()
    stripped_wheel = _build_synthetic_evas_wheel(stripped_dir, so_payload=stripped_bytes)
    res_stripped = run(
        "bash",
        str(RELEASE_SCRIPT),
        "--wheel",
        str(stripped_wheel),
        "--python",
        sys.executable,
        "--skip-frontend-smoke",
    )
    assert res_stripped.returncode == 0, res_stripped.stdout
    assert "Stage 1 passed" in res_stripped.stdout
