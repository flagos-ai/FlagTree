"""Shared fresh compilation and synchronous board checks for RPU profiles."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile

GUARD = 0x7E55
GUARD_ELEMENTS = 16


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def arguments(description, cases):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--cases", nargs="+", choices=list(cases), default=list(cases))
    parser.add_argument("--output", type=Path, help="retain inputs, fresh artifacts and numeric results here")
    parser.add_argument("--require-board", action="store_true", help="fail if the device or runner is unavailable")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-only", action="store_true", help="compile and pack on a host; do not launch")
    modes.add_argument("--check-only", action="store_true", help="check outputs produced from prepared manifests")
    args = parser.parse_args()
    if args.check_only and not args.output:
        parser.error("--check-only requires --output")
    if args.require_board and (args.prepare_only or args.check_only):
        parser.error("--require-board requires a complete compile/launch/check run")
    args.output = (args.output or Path(tempfile.mkdtemp(prefix="rpu-profile-"))).resolve()
    return args


def runner_available(required):
    runner = os.environ.get("RPU_PROFILE_RUNNER")
    path = shutil.which(runner) if runner else None
    reason = None
    if not Path("/dev/rpu").exists():
        reason = "/dev/rpu is unavailable"
    elif not path:
        reason = "set RPU_PROFILE_RUNNER to the profile_runner built from tools/launch_runner"
    if reason:
        if required:
            raise RuntimeError(reason)
        print("SKIP: " + reason)
        return False
    return True


def compile_contract(contract, directory):
    from triton.backends.rpu.profile import compile_profile

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("generation.json", "launch.json", "execution.json", "numeric.json"):
        (directory / name).unlink(missing_ok=True)
    for old in directory.glob("output_[0-9]*.bin"):
        old.unlink()
    settings = {"TRITON_ALWAYS_COMPILE": "1", "TRITON_RPU_ACTIVE": "1", "TRITON_CACHE_DIR": str(directory / "cache")}
    previous = {key: os.environ.get(key) for key in settings}
    os.environ.update(settings)
    try:
        kernel = compile_profile(contract, board=True)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    for stage in ("ttir", "rpuplan", "rpurc"):
        (directory / ("kernel." + stage)).write_text(kernel.asm[stage])
    binary = bytes(kernel.asm["rpuelf"])
    if binary[:4] != b"\x7fELF":
        raise RuntimeError("The rpuelf stage did not return an ELF image")
    (directory / "kernel.ref").write_bytes(binary)
    if sha256(directory / "kernel.ref") != kernel.metadata.rpu_artifacts["rpuelf"]["sha256"]:
        raise RuntimeError("ELF bytes do not match compiler metadata")
    contract.validate_launch(cores=kernel.metadata.rpu_launch_cores, grid=tuple(kernel.metadata.rpu_launch_grid))
    write_json(
        directory / "generation.json", {
            "entry": "compile_profile(contract, board=True)",
            "compiler_root": os.environ.get("HXCC_ROOT") or os.environ.get("RPU_LLVM_ROOT"),
            "name": kernel.metadata.name,
            "cores": kernel.metadata.rpu_launch_cores,
            "grid": kernel.metadata.rpu_launch_grid,
            "artifacts":
            {stage: sha256(directory / ("kernel." + stage))
             for stage in ("ttir", "rpuplan", "rpurc", "ref")},
            "command": kernel.metadata.rpu_compiler_command,
            "compiler_identity": kernel.metadata.rpu_compiler_identity,
        })
    return kernel.metadata.name


def manifest(directory, contract, kernel, bindings):
    lines = [
        'ref "kernel.ref"', f"kernel {json.dumps(kernel)}", f"cores {contract.cores}",
        "grid " + " ".join(map(str, contract.launch_grid)), *bindings
    ]
    path = Path(directory) / "test.launch"
    path.write_text("\n".join(lines) + "\n")
    generation_path = Path(directory) / "generation.json"
    generation = json.loads(generation_path.read_text())
    generation["manifest_sha256"] = sha256(path)
    generation["inputs"] = {p.name: sha256(p) for p in Path(directory).iterdir() if p.suffix in (".bin", ".npy")}
    write_json(generation_path, generation)
    return path


def output_buffer(directory, elements):
    import numpy as np

    np.full(elements + GUARD_ELEMENTS, GUARD, dtype=np.uint16).tofile(Path(directory) / "output_init.bin")
    return (elements + GUARD_ELEMENTS) * 2


def read_outputs(directory, cores, elements):
    import numpy as np

    values = []
    for core in range(cores):
        value = np.fromfile(Path(directory) / f"output_{core}.bin", dtype="<u2")
        if value.size != elements + GUARD_ELEMENTS:
            raise AssertionError(f"core {core}: output length differs from the manifest")
        if not np.all(value[elements:] == GUARD):
            raise AssertionError(f"core {core}: output guard was overwritten")
        values.append(value[:elements].view("<f2"))
    return np.stack(values)


def numeric_metrics(actual, expected, groups, *, atol, rtol=0, min_cosine):
    import numpy as np

    if not (np.isfinite(atol) and atol >= 0 and np.isfinite(rtol) and rtol >= 0 and np.isfinite(min_cosine)
            and -1 <= min_cosine <= 1):
        raise ValueError("Numerical tolerances must be finite and nonnegative; cosine must be in [-1, 1]")
    if actual.shape != expected.shape:
        raise AssertionError(f"output shape {actual.shape} != reference {expected.shape}")
    a = actual.astype(np.float64).reshape(groups, -1)
    r = expected.astype(np.float64).reshape(groups, -1)
    finite = bool(np.isfinite(a).all() and np.isfinite(r).all())
    if not finite:
        return {"passed": False, "finite": False}
    error = np.abs(a - r)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(r, axis=1)
    cosine = np.zeros_like(norms)
    np.divide(np.sum(a * r, axis=1), norms, out=cosine, where=norms > 0)
    cosine[(norms == 0) & np.all(a == r, axis=1)] = 1
    magnitude = np.abs(r)
    allowed = atol + rtol * magnitude
    violations = int(np.count_nonzero(error > allowed))
    nonzero = magnitude > 0
    # Report absolute error at zero references and relative error elsewhere;
    # acceptance uses the combined absolute/relative allowance above.
    max_rel = float((error[nonzero] / magnitude[nonzero]).max()) if nonzero.any() else None
    zero_max = float(error[~nonzero].max()) if (~nonzero).any() else None
    ratio = np.zeros_like(error)
    np.divide(error, allowed, out=ratio, where=allowed > 0)
    zero_tolerance_violations = int(np.count_nonzero((allowed == 0) & (error > 0)))
    max_ratio = None if zero_tolerance_violations else float(ratio.max())
    return {
        "passed": violations == 0 and float(cosine.min()) >= min_cosine, "finite": True, "max_abs": float(error.max()),
        "max_rel": max_rel, "zero_reference_max_abs": zero_max, "max_tolerance_ratio": max_ratio,
        "zero_tolerance_violations": zero_tolerance_violations, "cosine_min": float(cosine.min()), "violations":
        violations, "atol": atol, "rtol": rtol, "required_cosine": min_cosine
    }


def verify_prepared(directory, contract=None):
    directory = Path(directory)
    generation = json.loads((directory / "generation.json").read_text())
    if contract is not None and (generation["cores"] != contract.cores
                                 or tuple(generation["grid"]) != contract.launch_grid):
        raise AssertionError("Prepared launch geometry differs from the selected contract")
    for stage, digest in generation["artifacts"].items():
        if sha256(directory / ("kernel." + stage)) != digest:
            raise AssertionError(f"Prepared {stage} artifact changed")
    if sha256(directory / "test.launch") != generation["manifest_sha256"]:
        raise AssertionError("Prepared manifest changed")
    for name, digest in generation["inputs"].items():
        if sha256(directory / name) != digest:
            raise AssertionError(f"Prepared input {name} changed")
    return generation


def launch(directory):
    directory = Path(directory)
    # A failed run must never reuse a previous run's output.
    for old in directory.glob("output_[0-9]*.bin"):
        old.unlink()
    result = directory / "launch.json"
    for name in ("launch.json", "execution.json", "numeric.json"):
        (directory / name).unlink(missing_ok=True)
    runner = Path(shutil.which(os.environ["RPU_PROFILE_RUNNER"])).resolve()
    locks = ("/run/lock/rpu.device", "/run/lock/rpu/board-workload.lock", "/run/lock/rpu-board.lock")
    privilege = [] if os.geteuid() == 0 else ["sudo", "-n"]
    subprocess.run([*privilege, "mkdir", "-p", "/run/lock/rpu"], check=True, timeout=10)
    command = privilege + ["env", "LD_LIBRARY_PATH=" + os.environ.get("LD_LIBRARY_PATH", "")]
    # flock owns the launch process, including the device-availability check.
    for lock in locks:
        command += ["flock", "-n", lock]
    guard = ('test -c /dev/rpu || exit 73; '
             'status=0; detail=$(fuser /dev/rpu 2>&1) || status=$?; '
             'if [ "$status" -ne 1 ] || [ -n "$detail" ]; then '
             'echo "RPU device busy or occupancy check failed" >&2; exit 73; fi; '
             'exec "$@"')
    command += ["sh", "-c", guard, "profile-board", str(runner), str(directory / "test.launch"), str(result)]
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        stdout, stderr = child.communicate(timeout=120)
    except subprocess.TimeoutExpired as error:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        # sudo may create a separate session: target only this exact manifest's
        # runner command, with no board-wide process-name matching.
        runner_command = " ".join([str(runner), str(directory / "test.launch"), str(result)])
        try:
            subprocess.run([*privilege, "pkill", "-KILL", "-f", "^" + re.escape(runner_command) + "$"],
                           capture_output=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass
        try:
            stdout, stderr = child.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            stdout, stderr = str(error.stdout or ""), str(error.stderr or "")
            stderr += f"\nRunner process group {child.pid} was not reaped; inspect device occupancy before retrying.\n"
        (directory / "launch.log").write_text(stdout + stderr + f"\nTIMEOUT process group {child.pid}\n")
        raise RuntimeError(f"board launch timed out; see {directory / 'launch.log'}") from error
    (directory / "launch.log").write_text(stdout + stderr)
    if child.returncode:
        raise RuntimeError(f"profile_runner exited {child.returncode}; see {directory / 'launch.log'}")
    if not json.loads(result.read_text()).get("completed"):
        raise RuntimeError("profile_runner did not confirm completion")
    write_json(
        directory / "execution.json", {
            "runner": str(runner), "runner_sha256": sha256(runner), "ref_sha256": sha256(directory / "kernel.ref"),
            "manifest_sha256": sha256(directory / "test.launch")
        })


def run_suite(args, cases, prepare, check):
    if not (args.prepare_only or args.check_only) and not runner_available(args.require_board):
        return
    for name in args.cases:
        destination = args.output / name
        contract = cases[name]
        if not args.check_only:
            prepare(name, contract, destination)
        if args.prepare_only:
            print(f"PREPARED {name}: {destination}", flush=True)
            continue
        generation = verify_prepared(destination, contract)
        if not args.check_only:
            launch(destination)
        completed = json.loads((destination / "launch.json").read_text())
        if not completed.get(
                "completed") or completed["cores"] != generation["cores"] or completed["grid"] != generation["grid"]:
            raise AssertionError("Runner completion does not match the prepared launch")
        execution = json.loads((destination / "execution.json").read_text())
        if (execution["ref_sha256"] != generation["artifacts"]["ref"]
                or execution["manifest_sha256"] != generation["manifest_sha256"]):
            raise AssertionError("Execution receipt does not match the prepared artifacts")
        result = check(contract, destination)
        write_json(destination / "numeric.json", result)
        print(f"{'PASS' if result['passed'] else 'FAIL'} {name}: {result}", flush=True)
        if not result["passed"]:
            raise AssertionError(f"{name}: board output failed the original numeric gate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch prepared profile test directories on an RPU board.")
    parser.add_argument("directories", nargs="+", type=Path)
    prepared = parser.parse_args()
    runner_available(required=True)
    for directory in prepared.directories:
        directory = directory.resolve()
        verify_prepared(directory)
        launch(directory)
        print(f"LAUNCHED {directory}", flush=True)
