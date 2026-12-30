#!/usr/bin/env python3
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

"""Run selected FlagGems benchmarks in one pytest process per GPU.

The operator list contains pytest markers, not individual tensor workloads. The
selected dtypes, shapes and level are shared by the pytest invocation so that
PyTorch, pytest and FlagGems imports are paid once for the whole batch.
"""

import argparse
import atexit
import datetime
import importlib
import importlib.metadata
import json
import math
import os
import re
import selectors
import shlex
import signal
import statistics
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path


GREEN = "\033[32m"
RED = "\033[31m"
YELLOW = "\033[93m"
NC = "\033[0m"
TIMEOUT_EXIT_CODE = -100
MAX_OPTION_VALUES = 256
REPORT_SCHEMA = "flagtree.gems-benchmark/v1"

ROOT = None
BENCHMARK_DIR = None
OPS_LIB = None

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
_MARK_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_LOG_FILE_HANDLE = None


class _Tee:
    """Keep console output, but remove terminal escapes from the log copy."""

    def __init__(self, *streams, strip_ansi_for=None):
        self._streams = streams
        self._strip_ansi_for = strip_ansi_for or set()

    def write(self, data):
        for stream in self._streams:
            if stream in self._strip_ansi_for:
                stream.write(_ANSI_ESCAPE_RE.sub("", data))
            else:
                stream.write(data)
        return len(data)

    def flush(self):
        for stream in self._streams:
            try:
                stream.flush()
            except ValueError:
                pass

    def isatty(self):
        # pytest/tqdm should produce stable log files, not cursor control output.
        return False


def info(msg, **kwargs):
    print(f"{GREEN}[INFO]{NC} {msg}", flush=True, **kwargs)


def error(msg, **kwargs):
    print(f"{RED}[ERROR]{NC} {msg}", flush=True, **kwargs)


def warn(msg, **kwargs):
    print(f"{YELLOW}[WARN]{NC} {msg}", flush=True, **kwargs)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _close_log_file() -> None:
    global _LOG_FILE_HANDLE
    if _LOG_FILE_HANDLE is not None:
        try:
            _LOG_FILE_HANDLE.flush()
            _LOG_FILE_HANDLE.close()
        except ValueError:
            pass
        _LOG_FILE_HANDLE = None


def setup_logging(output_dir: Path) -> None:
    global _LOG_FILE_HANDLE
    if _LOG_FILE_HANDLE is not None:
        return
    path = output_dir / "test_output.log"
    _LOG_FILE_HANDLE = path.open("w", buffering=1, encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, _LOG_FILE_HANDLE, strip_ansi_for={_LOG_FILE_HANDLE})
    sys.stderr = _Tee(sys.__stderr__, _LOG_FILE_HANDLE, strip_ansi_for={_LOG_FILE_HANDLE})
    atexit.register(_close_log_file)
    info(f"Log file: {path}")


def atomic_write_json(path: Path, data) -> None:
    """Do not mix partial or concurrent writes into an archived JSON result."""
    ensure_dir(path.parent)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, default=str)
        stream.write("\n")
    os.replace(temporary, path)


def get_catalog_operators(flaggems_path: Path, stages: str) -> list[str]:
    """Discover the default stable set from the exact checkout's catalog."""
    import yaml

    accepted = set()
    for stage in stages.split(","):
        stage = stage.strip()
        if stage not in {"alpha", "beta", "stable", "all"}:
            raise ValueError(f"Unknown stage {stage!r}; use alpha, beta, stable, or all")
        accepted.add(stage)
    if "all" in accepted and accepted != {"all"}:
        raise ValueError("Use --stages all alone, not combined with explicit stages")
    catalog_path = flaggems_path.expanduser().resolve() / "conf" / "operators.yaml"
    with catalog_path.open(encoding="utf-8") as stream:
        ops = yaml.safe_load(stream).get("ops", [])
    if not isinstance(ops, list):
        raise ValueError(f"Invalid operator catalog: {catalog_path}")
    raw_ids = [op["id"] for op in ops if isinstance(op, dict) and isinstance(op.get("id"), str)]
    all_op_ids = {name.lstrip("_") for name in raw_ids}
    selected = []
    for op in ops:
        history = op.get("stages") if isinstance(op, dict) else None
        if not isinstance(history, list) or not history:
            continue
        latest = history[-1]
        if not isinstance(latest, dict) or len(latest) != 1:
            continue
        stage = next(iter(latest))
        if accepted == {"all"} or stage in accepted:
            identifier = op["id"]
            stripped = identifier.lstrip("_")
            if identifier.startswith("_") and stripped in all_op_ids:
                selected.append(f"underscore_{stripped}")
            else:
                selected.append(stripped)
    if not selected:
        raise ValueError(f"No catalog operators match --stages {stages} in {catalog_path}")
    if len(selected) != len(set(selected)):
        raise ValueError(f"Duplicate pytest markers for --stages {stages}")
    return selected
def load_operator_identifier_sets(flaggems_path: Path) -> set[str]:
    import yaml

    catalog_path = flaggems_path.expanduser().resolve() / "conf" / "operators.yaml"
    with catalog_path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream).get("ops", [])
    return {op["id"] for op in raw if isinstance(op, dict) and isinstance(op.get("id"), str)}


def benchmark_marker(identifier: str, all_op_ids: set[str]) -> str:
    """Apply FlagGems' collision-aware mapping for underscore-prefixed IDs."""
    if not identifier.startswith("_"):
        return identifier
    stripped = identifier.lstrip("_")
    return f"underscore_{stripped}" if stripped in all_op_ids else stripped


def load_operator_list(path=None) -> dict:
    """Load optional YAML/text allow-list and accuracy skip-list fields."""
    import yaml

    default_settings = {
        "skip_operators": [],
        "skip_test_patterns": [],
        "skip_test_files": [],
    }
    if path is None:
        return {"operators": [], "source_file": None, "selected_operators": None, **default_settings}
    path = Path(path).expanduser().resolve()
    content = path.read_text(encoding="utf-8")
    lines = [line.split("#", 1)[0].strip() for line in content.splitlines()]
    bare = [line for line in lines if line]
    settings = {
        "operators": [],
        "skip_operators": [],
        "skip_test_patterns": [],
        "skip_test_files": [],
        "source_file": str(path),
    }
    if bare and all(_MARK_RE.fullmatch(line) for line in bare):
        settings["operators"] = bare
    else:
        try:
            data = yaml.safe_load(content)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid operator-list YAML: {exc}") from exc
        if isinstance(data, dict):
            allowed = {"operators", "skip_operators", "skip_test_patterns", "skip_test_files"}
            unknown = set(data) - allowed
            if unknown:
                raise ValueError(f"Unknown operator-list keys: {sorted(unknown)}")
            for key in allowed:
                value = data.get(key) or []
                if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
                    raise ValueError(f"{key} must be a list of strings")
                settings[key] = value
        elif isinstance(data, list):
            if any(not isinstance(item, str) for item in data):
                raise ValueError("Operator-list YAML must contain strings")
            settings["operators"] = data
        else:
            raise ValueError("Operator-list YAML must be a mapping, list, or plain text list")
    operators = settings["operators"]
    if len(set(operators)) != len(operators):
        raise ValueError(f"Duplicate operators in {path}")
    for key in ("operators", "skip_operators"):
        for name in settings[key]:
            if _MARK_RE.fullmatch(name) is None:
                raise ValueError(f"Invalid marker name in {path}: {name!r}")
    selected = [name for name in operators if name not in set(settings["skip_operators"])]
    if len(selected) > MAX_OPTION_VALUES or len(set(selected)) != len(selected):
        raise ValueError(f"Invalid or oversized operator list: {path}")
    settings["selected_operators"] = selected or None
    return settings



def build_mark_expression(operators: list[str]) -> str:
    if not operators:
        raise ValueError("No benchmark operators selected")
    for name in operators:
        if _MARK_RE.fullmatch(name) is None:
            raise ValueError(f"Invalid pytest marker name: {name!r}")
    # Leave --case-id/GenericBenchmark semantics unchanged for tests which lack
    # provider support: plain marker selection does not require case enumeration.
    return " or ".join(operators)


def append_skip_arguments(command: list[str], args) -> None:
    patterns = args.operator_list_settings["skip_test_patterns"]
    if patterns:
        command.extend(["-k", " and ".join(f'not "{pattern}"' for pattern in patterns)])
    for filename in args.operator_list_settings["skip_test_files"]:
        path = Path(filename)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Skip test file must be relative to benchmark/: {filename}")
        path = BENCHMARK_DIR / path
        if not path.is_file():
            raise ValueError(f"Skip test file does not exist: {path}")
        command.extend(["--ignore", str(path)])


def result_suffix(gpu_ids: list[int], gpu_id: int) -> str:
    return f"_gpu{gpu_id}" if len(gpu_ids) > 1 else ""


def output_file(output_dir: Path, basename: str, suffix: str) -> Path:
    return output_dir / f"{basename}{suffix}"


PROGRESS_HOOK = """
import time


def progress(line, connection):
    print(line, flush=True)
    # Send structured lines before Pytest replaces/redirects stdout.
    connection.send(line)


class GemsProgressPlugin:
    def __init__(self, total, connection):
        self.connection = connection
        self.total = total
        self.started = time.monotonic()
        self.finished = 0

    def pytest_collection_finish(self, session):
        progress(f'[gems-progress] COLLECTED {len(session.items)} tests', self.connection)

    def pytest_runtest_setup(self, item):
        self.started_case = time.monotonic()
        progress(f'[gems-progress] START {item.nodeid} (elapsed {self.started_case - self.started:.1f}s)', self.connection)

    def pytest_runtest_logreport(self, report):
        if (report.when == 'call' or report.when == 'setup' and report.outcome in {'failed', 'skipped'}):
            self.finished += 1
            progress(f'[gems-progress] [{self.finished}/{self.total}] {report.outcome} {report.nodeid} (case {report.duration:.1f}s, elapsed {time.monotonic() - self.started:.1f}s)', self.connection)
"""


def run_collection_subprocess(command: list[str], env: dict, timeout: int) -> dict:
    started = time.monotonic()
    result = {"exit_code": -1, "timed_out": False}
    with subprocess.Popen(command, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True) as process:
            try:
                stdout, stderr = process.communicate(timeout=timeout)
                result["exit_code"] = process.returncode
            except subprocess.TimeoutExpired:
                result["timed_out"] = True
                result["exit_code"] = TIMEOUT_EXIT_CODE
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    stdout, stderr = process.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    stdout, stderr = process.communicate()
    result.update(stdout=stdout, stderr=stderr, duration_seconds=time.monotonic() - started)
    return result


def select_test_nodes(operators: list[str], args, env: dict, output_dir: Path, suffix: str = "") -> list[str]:
    """Discover selected node ids once and pass them to one timed pytest run."""
    ensure_dir(output_dir)
    marks_path = output_dir / f"collected_benchmark_marks{suffix}.yaml"
    command = [
        sys.executable,
        "-m",
        "pytest",
        "benchmark",
        "--collect-marks",
        str(marks_path),
        "--continue-on-collection-errors",
        "-m",
        build_mark_expression(operators),
    ]
    append_skip_arguments(command, args)
    completed = run_collection_subprocess(command, env, args.timeout)
    (output_dir / f"collection_stdout{suffix}.log").write_text(completed.get("stdout") or "", encoding="utf-8")
    (output_dir / f"collection_stderr{suffix}.log").write_text(completed.get("stderr") or "", encoding="utf-8")
    if not marks_path.is_file():
        raise RuntimeError(f"Benchmark target collection failed; see {output_dir}")
    import yaml

    collected = yaml.safe_load(marks_path.read_text(encoding="utf-8"))
    if not isinstance(collected, list):
        raise ValueError(f"Invalid collected benchmark marks: {marks_path}")
    selected_marks = set(operators)
    skip_patterns = set(args.operator_list_settings["skip_test_patterns"])
    skip_files = set(args.operator_list_settings["skip_test_files"])
    nodes = []
    for item in collected:
        file_name = Path(item.get("file", ""))
        if (
            selected_marks.intersection(item.get("marks", []))
            and file_name.name not in skip_files
            and item.get("function") not in skip_patterns
        ):
            parts = file_name.parts
            relative = Path(*parts[parts.index("benchmark") + 1 :]).as_posix()
            node = relative
            if item.get("class"):
                node += f"::{item['class']}"
            node += f"::{item['function']}"
            nodes.append(node)
    return sorted(nodes)

def resolve_path(path: Path | None) -> str | None:
    return str(path.expanduser().resolve()) if path is not None else None


def build_pytest_command(args, output_path: Path) -> list[str]:
    """Build an argv list; never pass user-configured paths through a shell."""
    # workdir is FlagGems root. An explicit "benchmark" overrides testpaths=tests.
    # pytest rootdir detection needs a path that exists on the invocation host.
    command = [
        sys.executable,
        "-m",
        "pytest",
        *(args.test_nodes if args.select_targets else ["benchmark"]),
        "-m",
        build_mark_expression(args.operators),
        "--mode",
        args.mode,
        "--level",
        args.level,
        "--warmup",
        str(args.warmup),
        "--iter",
        str(args.iter),
        "--record",
        "json",
        "--output",
        str(output_path),
        "--continue-on-collection-errors",
        "--tb=short",
        "-ra",
        "-s",
    ]
    append_skip_arguments(command, args)
    for dtype in args.dtypes or []:
        command.extend(["--dtypes", dtype])
    if args.shape_file is not None:
        command.extend(["--shape_file", resolve_path(args.shape_file)])
    if args.mm_layout is not None:
        command.extend(["--mm-layout", args.mm_layout])
    if args.maxfail > 0:
        command.append(f"--maxfail={args.maxfail}")
    if args.verbose:
        command.append("-v")
    return command


def run_pytest_with_timeout(command: list[str], env: dict, timeout: int, progress_connection=None) -> dict:
    """Run one batch in-process so stdout is live and the in-file hook is usable."""
    import contextlib
    import pytest

    started = time.monotonic()
    argv = command[3:]
    # Make the timeout escape Pytest's per-test exception capture. Pytest
    # re-raises KeyboardInterrupt subclasses instead of recording a normal
    # test failure, so the remaining tests do not run after the deadline.
    class BenchmarkTimeout(KeyboardInterrupt):
        pass

    timed_out = {"value": False}

    def exceeded_timeout(signum, frame):
        timed_out["value"] = True
        raise BenchmarkTimeout(f"Benchmark did not finish within {timeout} seconds")

    previous_handler = signal.signal(signal.SIGALRM, exceeded_timeout)
    signal.alarm(timeout)
    result = {"exit_code": 1, "timed_out": False, "duration_seconds": 0}
    directory = Path(env["PYTEST_LOG_DIR"])
    working_directory = Path(env["PYTEST_RUN_CWD"])
    stdout_name = "pytest_stdout.log" if env.get("_gems_benchmark_stdout") is None else env["_gems_benchmark_stdout"]
    stderr_name = "pytest_stderr.log" if env.get("_gems_benchmark_stderr") is None else env["_gems_benchmark_stderr"]
    # The worker owns one end of the progress pipe; the parent is the sole
    # test_output.log writer and appends the received lines promptly.
    plugins = []
    if env.get("GEMS_BENCHMARK_PROGRESS") == "1":
        namespace = {}
        exec(PROGRESS_HOOK, namespace)
        plugins.append(namespace["GemsProgressPlugin"](
            int(env["GEMS_BENCHMARK_TOTAL"]), progress_connection,
        ))
    try:
        os.chdir(working_directory)
        sys.path.insert(0, str(working_directory))
        with (
            (directory / stdout_name).open("w", encoding="utf-8", buffering=1) as stdout,
            (directory / stderr_name).open("w", encoding="utf-8", buffering=1) as stderr,
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            result["exit_code"] = pytest.main(argv, plugins=plugins)
    except BenchmarkTimeout as exc:
        result["timed_out"] = True
        result["timeout_error"] = str(exc)
    finally:
        if timed_out["value"]:
            result["timed_out"] = True
            result["exit_code"] = TIMEOUT_EXIT_CODE
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
        result["duration_seconds"] = time.monotonic() - started
    if result["timed_out"]:
        with (directory / stderr_name).open("a", encoding="utf-8") as stream:
            stream.write(f"Benchmark did not finish within {timeout} seconds\n")
    return result


def parse_gpu_ids(value: str) -> list[int]:
    if value.strip().lower() != "all":
        try:
            result = [int(item.strip()) for item in value.split(",") if item.strip()]
        except ValueError as exc:
            raise ValueError(f"Invalid GPU list: {value!r}") from exc
    else:
        try:
            import torch

            result = list(range(torch.cuda.device_count()))
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"Cannot enumerate CUDA GPUs: {exc}") from exc
    if not result or any(item < 0 for item in result):
        raise ValueError(f"No valid GPU IDs specified: {value!r}")
    if len(set(result)) != len(result):
        raise ValueError(f"Duplicate GPU IDs are not allowed: {value!r}")
    if len(result) > MAX_OPTION_VALUES:
        raise ValueError(f"Too many GPUs: {len(result)}")
    return result


def split_gpu_work(operators: list[str], gpu_ids: list[int]) -> list[list[str]]:
    """Distribute operators without starting one pytest process per operator."""
    groups = [[] for _ in gpu_ids]
    for index, operator in enumerate(operators):
        groups[index % len(gpu_ids)].append(operator)
    return [group for group in groups if group]


def build_gpu_env(base_env: dict, gpu_id: int) -> dict:
    env = base_env.copy()
    vendor_env_map = {
        "ascend": "ASCEND_RT_VISIBLE_DEVICES",
        "hygon": "HIP_VISIBLE_DEVICES",
        "metax": "MACA_VISIBLE_DEVICES",
        "mthreads": "MUSA_VISIBLE_DEVICES",
        "tsingmicro": "TXDA_VISIBLE_DEVICES",
        "iluvatar": "CUDA_VISIBLE_DEVICES",
        "thead": "CUDA_VISIBLE_DEVICES",
        "cambricon": "MLU_VISIBLE_DEVICES",
        "enflame": "TOPS_VISIBLE_DEVICES",
        "kunlunxin": "CUDA_VISIBLE_DEVICES",
        "sunrise": "TANG_VISIBLE_DEVICES",
    }
    vendor = getattr(OPS_LIB, "vendor_name", "") if OPS_LIB is not None else ""
    env[vendor_env_map.get(vendor, "CUDA_VISIBLE_DEVICES")] = str(gpu_id)
    return env


def _import_flaggems(root: Path) -> None:
    """Import the selected checkout after device visibility has been selected."""
    global OPS_LIB
    sys.path.insert(0, str(root / "src"))
    OPS_LIB = importlib.import_module("flag_gems")


def probe_environment() -> dict:
    """Record the imported checkout and runtime, not merely CLI path arguments."""
    import torch
    import triton

    environment = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": sys.platform,
        "flag_gems": {
            "version": getattr(OPS_LIB, "__version__", "unknown"),
            "file": getattr(OPS_LIB, "__file__", None),
            "vendor": getattr(OPS_LIB, "vendor_name", None),
            "device": getattr(OPS_LIB, "device", None),
        },
        "torch": {"version": torch.__version__, "file": torch.__file__},
        "triton": {"version": getattr(triton, "__version__", None), "file": triton.__file__},
        "device": {
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count(),
        },
        "packages": {
            name: _package_version(name)
            for name in ("pytest", "flagtree", "flag-gems", "triton")
        },
    }
    if environment["device"]["cuda_available"]:
        device = torch.cuda.current_device()
        environment["device"].update(
            current_cuda_device=device,
            name=torch.cuda.get_device_name(device),
            capability=list(torch.cuda.get_device_capability(device)),
        )
    return environment


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def flaggems_source_git(root: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return completed.stdout.strip() if completed.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _metric_status(entry: dict) -> str:
    if entry.get("result", "passed") in {"failed", "skipped", "error"}:
        return entry["result"]
    metrics = [
        metric
        for detail in entry.get("details", [])
        for metric in detail.get("result", [])
    ]
    failed = sum(item.get("error_msg") is not None for item in metrics)
    passed = sum(item.get("error_msg") is None for item in metrics)
    if not metrics:
        return "no_results"
    if failed and passed:
        return "partial"
    return "failed" if failed else "passed"


def summarize_results(raw_data: dict) -> dict:
    """Summarize metrics without hiding per-shape failures or missing baseline."""
    operators = {}
    totals = Counter()
    speedups = []
    for operator, entry in raw_data.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid benchmark report entry for {operator!r}")
        details = entry.get("details", [])
        rows = []
        for detail in details:
            if not isinstance(detail, dict):
                raise ValueError(f"Invalid benchmark dtype entry for {operator!r}")
            result = detail.get("result", [])
            if not isinstance(result, list):
                raise ValueError(f"Invalid benchmark result list for {operator!r}")
            dtype = detail.get("dtype")
            speedup_values = [
                float(item["speedup"])
                for item in result
                if isinstance(item.get("speedup"), (int, float))
                and math.isfinite(item["speedup"])
            ]
            speedups.extend(speedup_values)
            rows.append(
                {
                    "dtype": dtype,
                    "mode": detail.get("mode"),
                    "level": detail.get("level"),
                    "case_count": len(result),
                    "failed_count": sum(
                        item.get("error_msg") is not None for item in result
                    ),
                    "latency_base_ms_median": _median_field(result, "latency_base"),
                    "latency_gems_ms_median": _median_field(result, "latency"),
                    "speedup_arithmetic_mean": (
                        statistics.fmean(speedup_values) if speedup_values else None
                    ),
                    "speedup_median": statistics.median(speedup_values)
                    if speedup_values
                    else None,
                    "result": result,
                }
            )
            totals["cases"] += len(result)
            totals["failed_cases"] += sum(
                item.get("error_msg") is not None for item in result
            )
        status = _metric_status(entry)
        totals[status] += 1
        operators[operator] = {
            "status": status,
            "result": entry.get("result"),
            "test_case": entry.get("test_case"),
            "reason": entry.get("reason"),
            "dtype_results": rows,
        }
    return {
        "operators": operators,
        "totals": {
            key: totals[key]
            for key in ("passed", "partial", "failed", "skipped", "error", "no_results", "cases", "failed_cases")
        },
        "overall_speedup_arithmetic_mean": statistics.fmean(speedups)
        if speedups
        else None,
        "overall_speedup_geometric_mean": (
            math.exp(statistics.fmean(math.log(value) for value in speedups))
            if speedups and all(value > 0 for value in speedups)
            else None
        ),
    }


def _median_field(rows: list[dict], field: str):
    values = [
        float(row[field])
        for row in rows
        if isinstance(row.get(field), (int, float)) and math.isfinite(row[field])
    ]
    return statistics.median(values) if values else None


def expected_missing(operators: list[str], raw_data: dict) -> list[str]:
    # torch_op can name e.g. abs (not abs_forward) or abs_backward.
    def covered(operator, reported_key):
        if reported_key == operator:
            return True
        return operator.endswith("_backward") and reported_key in {
            operator[: -len("_backward")],
            f"{operator[: -len('_backward')]}_forward",
        }

    return [
        operator
        for operator in operators
        if not any(
            covered(operator, key) and raw_data[key].get("result") == "passed"
            for key in raw_data
        )
    ]


def _use_anonymous_mp_locks() -> None:
    """Use Linux's normal fork-context locks for FlagGems' import-time locks.

    FlagGems' LibEntry creates thousands of multiprocessing.Lock() objects at
    import time. Under a worker's inherited ``spawn`` context these become
    named POSIX semaphores registered with the resource tracker; if a name
    disappears before shutdown, SemLock._cleanup raises FileNotFoundError and
    the resource tracker reports every lock as leaked. On Linux the normal
    default is ``fork``, which unlinks each semaphore immediately after
    creation, so switch before importing torch/FlagGems to avoid creating
    named semaphores. Workers are still launched with an explicit spawn
    context, so this does not change how GPU workers are started.
    """
    if sys.platform != "linux":
        return
    import multiprocessing

    try:
        multiprocessing.set_start_method("fork", force=True)
    except (ImportError, RuntimeError, ValueError):
        pass


def run_gpu_batch(gpu_id: int, operators: list[str], args, env: dict, output_dir: Path, progress_connection=None) -> None:
    started = time.monotonic()
    suffix = result_suffix(args.gpu_ids, gpu_id)
    worker_dir = output_dir
    ensure_dir(worker_dir)
    summary = {
        "schema_version": REPORT_SCHEMA,
        "gpu_id": gpu_id,
        "operators_requested": operators,
        "duration_seconds": 0.0,
        "pytest_exit_code": None,
        "timed_out": False,
        "success": False,
    }
    os.environ.update(env)
    _use_anonymous_mp_locks()
    try:
        _run_gpu_batch(gpu_id, operators, args, env, output_dir, summary, progress_connection)
    except Exception as exc:
        summary["report_error"] = f"Worker exception: {type(exc).__name__}: {exc}"
        traceback.print_exc()
        try:
            worker_dir.mkdir(parents=True, exist_ok=True)
            (worker_dir / f"worker_traceback{suffix}.log").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
        except OSError as log_exc:
            error(f"Cannot save GPU {gpu_id} worker traceback: {log_exc}")
    finally:
        if summary["duration_seconds"] == 0.0:
            summary["duration_seconds"] = time.monotonic() - started
        summary["success"] = bool(summary.get("success", False))
        worker_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(output_file(output_dir, "summary", suffix).with_suffix(".json"), summary)
        if progress_connection is not None:
            progress_connection.close()


def relay_worker_output(processes) -> None:
    """Forward worker progress promptly; only this process writes test_output.log."""
    with selectors.DefaultSelector() as selector:
        streams = {}
        for gpu_id, process, reader in processes:
            streams[reader.fileno()] = reader
            selector.register(reader, selectors.EVENT_READ, gpu_id)
            info(f"Launched GPU {gpu_id} worker, pid={process.pid}")
        try:
            while selector.get_map():
                for key, _ in selector.select():
                    reader = streams[key.fd]
                    try:
                        line = reader.recv()
                    except (EOFError, OSError):
                        line = None
                    if line is not None:
                        info(f"GPU {key.data}: {line}")
                    else:
                        selector.unregister(reader)
                        reader.close()
                        del streams[key.fd]
        finally:
            for reader in streams.values():
                selector.unregister(reader)
                reader.close()


def _run_gpu_batch(gpu_id: int, operators: list[str], args, env: dict, output_dir: Path, summary: dict, progress_connection=None) -> None:
    global ROOT, BENCHMARK_DIR, OPS_LIB
    ROOT = args.flaggems_path.expanduser().resolve()
    BENCHMARK_DIR = ROOT / "benchmark"
    suffix = result_suffix(args.gpu_ids, gpu_id)
    worker_dir = output_dir
    ensure_dir(worker_dir)
    ensure_dir(worker_dir)
    # Visibility is forwarded by the main process. Runtime discovery happens
    # inside pytest, after the device visibility environment takes effect.
    os.environ.update(env)
    try:
        _import_flaggems(ROOT)
    except Exception as exc:
        summary["report_error"] = f"Cannot import FlagGems: {exc}"
        return
    information = probe_environment()
    information["device"]["requested_gpu"] = gpu_id
    information["flag_gems_git_commit"] = flaggems_source_git(ROOT)
    environment_path = output_file(output_dir, "environment", suffix).with_suffix(".json")
    atomic_write_json(environment_path, information)

    selected_nodes = []
    if args.select_targets:
        selected_nodes = select_test_nodes(operators, args, env, output_dir, suffix)
        if not selected_nodes:
            raise RuntimeError(f"No test node matched {operators}; see {output_dir}")
        info(f"GPU {gpu_id}: selected {len(selected_nodes)} test functions")
    worker_args = argparse.Namespace(**vars(args))
    worker_args.operators = operators
    worker_args.test_nodes = selected_nodes
    report_path = output_file(output_dir, "benchmark_result", suffix).with_suffix(".json")
    if report_path.exists():
        report_path.unlink()
    command = build_pytest_command(worker_args, report_path)
    run_env = env.copy()
    run_env["PYTEST_RUN_CWD"] = str(BENCHMARK_DIR)
    run_env["PYTEST_LOG_DIR"] = str(output_dir)
    run_env["GEMS_BENCHMARK_TOTAL"] = str(len(selected_nodes))
    if args.progress:
        run_env["GEMS_BENCHMARK_PROGRESS"] = "1"
    if suffix:
        run_env["_gems_benchmark_stdout"] = f"pytest_stdout{suffix}.log"
        run_env["_gems_benchmark_stderr"] = f"pytest_stderr{suffix}.log"
    atomic_write_json(
        output_file(output_dir, "command", suffix).with_suffix(".json"),
        {"argv": command, "shell": shlex.join(command), "cwd": str(ROOT), "pytest_process_count": 1},
    )
    info(f"GPU {gpu_id}: {len(operators)} operators, one pytest process")
    result = run_pytest_with_timeout(command, run_env, args.timeout, progress_connection)
    info(f"GPU {gpu_id}: live logs are pytest_stdout{suffix}.log and pytest_stderr{suffix}.log")
    summary.update({
        "duration_seconds": result["duration_seconds"],
        "pytest_exit_code": result["exit_code"],
        "timed_out": result["timed_out"],
        "report_file": report_path.name,
        "environment_file": environment_path.name,
    })
    raw = {}
    if report_path.exists():
        try:
            with report_path.open(encoding="utf-8") as stream:
                raw = json.load(stream)
            if not raw:
                raise ValueError("Benchmark report is empty")
            summary.update(summarize_results(raw))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            summary["report_error"] = f"Cannot parse benchmark report: {exc}"
    else:
        summary["report_error"] = "No benchmark JSON report was written"
    summary["operators_missing"] = expected_missing(operators, raw)
    # pytest failures cannot become a successful CI run. Expected backend
    # skips remain visible in their operator results.
    if summary.get("operators_missing"):
        summary["missing_error"] = "Requested operators absent, skipped or not completed"
    summary["success"] = (
        result["exit_code"] == 0
        and "report_error" not in summary
        and not summary["operators_missing"]
    )



def print_summary(summary: dict) -> None:
    info("=" * 70)
    info("FlagGems Benchmark Summary")
    for worker in summary["workers"]:
        status = "PASSED" if worker.get("success") else "FAILED"
        duration = worker.get("duration_seconds")
        duration_text = f"{duration:.2f}s" if duration is not None else "N/A"
        info(
            f"GPU {worker['gpu_id']}: {status}, "
            f"operators={len(worker['operators_requested'])}, "
            f"duration={duration_text}, "
            f"pytest_exit_code={worker['pytest_exit_code']}"
        )
        if worker.get("report_error"):
            warn(worker["report_error"])
        if worker.get("operators_missing"):
            warn(f"Missing operators: {', '.join(worker['operators_missing'])}")
    info(
        "Results are directional benchmark samples, not numerical-correctness results. "
        "See per-shape JSON details before aggregate speedups."
    )
    info(f"Summary: {summary['output_dir']}/summary.json")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run selected FlagGems benchmarks in one pytest process per GPU.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Operator list resolution:
  Default: all stable operators from <FlagGems>/conf/operators.yaml.
  --stages alpha|beta|stable|stable,beta|all changes the catalog filter.
  --op-list narrows this selection using YAML or a plain text operator list.

YAML forms:
  operators: [abs, add, softmax]
  skip_operators: [add]                 # optional exclusion

  # A direct YAML list is accepted too: [abs, add, softmax].
  # skip_test_patterns and skip_test_files follow accuracy skip-list names.
  # YAML is required when using any skip_* field. When --op-list contains no
  # explicit operators key, the catalog/stages selection is the allow-list.

Both filtering forms are applied during collection and timing. A single GPU
puts all files at the output root. Multiple GPUs use flat *_gpu<N> suffixes,
never gpu_<N>/ subdirectories. Timing processes remain one per GPU subset.
Core may include large shapes; use --op-list/--shape-file for short CI runs.
""",
    )
    parser.add_argument(
        "--op-list",
        dest="operator_list",
        type=Path,
        default=None,
        help="Optional YAML/text operator allow-list; default: use the stage-filtered catalog",
    )
    parser.add_argument("--stages", default="stable", help="Default selection: alpha, beta, stable, stable,beta, or all")
    parser.add_argument("--flaggems-path", type=Path, required=True, help="FlagGems repository root")
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU indexes or 'all'; default: 0")
    parser.add_argument("--mode", choices=["kernel", "operator", "wrapper", "cudagraph"], default="kernel")
    parser.add_argument("--level", choices=["core", "comprehensive"], default="core")
    parser.add_argument("--dtypes", action="append", help="Repeat a dtype or use comma-separated values")
    parser.add_argument("--shape-file", type=Path, help="Override benchmark/core_shapes.yaml")
    parser.add_argument("--mm-layout", choices=["nn", "nt", "both"], default=None)
    parser.add_argument("--warmup", type=int, default=1000, help="Pytest warmup duration in ms; default: 1000")
    parser.add_argument("--iter", type=int, default=100, help="Pytest benchmark duration in ms; default: 100")
    parser.add_argument("--timeout", type=int, default=43200, help="Seconds per GPU pytest process; default: 43200")
    parser.add_argument("--maxfail", type=int, default=0, help="Stop each process after N failures; default: unlimited")
    parser.add_argument("--output-dir", type=Path, help="Default: logs_gems_benchmarks_YYYYMMDD_HHMMSS_microseconds")
    parser.add_argument(
        "--no-select-targets",
        dest="select_targets",
        action="store_false",
        default=True,
        help="Do not preselect target nodes; discover the entire benchmark directory",
    )
    parser.add_argument("--verbose", action="store_true", help="Show individual pytest test progress")
    parser.add_argument("--progress", action="store_true", help="Print the current test node and completion count to the live log")
    parser.add_argument("--dry-run", action="store_true", help="Print pytest commands without importing or running")
    return parser


def validate_arguments(parser, args) -> None:
    if args.warmup < 0 or args.iter <= 0 or args.timeout <= 0:
        parser.error("--warmup must be >= 0; --iter and --timeout must be > 0")
    if args.maxfail < 0:
        parser.error("--maxfail must be >= 0")
    if args.dtypes:
        dtypes = [name.strip() for value in args.dtypes for name in value.split(",") if name.strip()]
        if not dtypes:
            parser.error("--dtypes cannot be empty")
        if len(dtypes) > MAX_OPTION_VALUES or len(set(dtypes)) != len(dtypes):
            parser.error("--dtypes must not contain duplicates or oversized lists")
        args.dtypes = dtypes
    if args.shape_file is not None and not args.shape_file.expanduser().is_file():
        parser.error(f"Shape file not found: {args.shape_file}")


def main(argv=None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    validate_arguments(parser, args)
    if args.progress and not args.select_targets:
        parser.error("--progress requires target-node preselection; do not use --no-select-targets")
    try:
        args.operator_list_settings = load_operator_list(args.operator_list)
        catalog_ops = get_catalog_operators(args.flaggems_path, args.stages)
        all_op_ids = load_operator_identifier_sets(args.flaggems_path)
        if args.operator_list_settings["selected_operators"] is None:
            operators = catalog_ops
        else:
            operators = [
                benchmark_marker(name, all_op_ids)
                for name in args.operator_list_settings["selected_operators"]
            ]
            operators = [name for name in operators if name in set(catalog_ops)]
        excluded_ops = {
            benchmark_marker(name, all_op_ids)
            for name in args.operator_list_settings["skip_operators"]
        }
        operators = [name for name in operators if name not in excluded_ops]
        if not operators:
            raise ValueError("No operators remain after stage and op-list filtering")
        gpu_ids = parse_gpu_ids(args.gpus)
        args.gpu_ids = gpu_ids
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    groups = split_gpu_work(operators, gpu_ids)
    ops_by_gpu = {}
    for gpu_id, batch in zip(gpu_ids, groups):
        ops_by_gpu[gpu_id] = batch
    args.operators = operators
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else Path.cwd() / f"logs_gems_benchmarks_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    )
    ensure_dir(output_dir)
    setup_logging(output_dir)
    info(f"Selected {len(operators)} operators with --stages {args.stages}")
    if args.operator_list_settings["source_file"] is None:
        info("No --op-list allow-list; using the full selected stage set")

    if args.dry_run:
        for index, (gpu_id, batch) in enumerate(zip(gpu_ids, groups), start=1):
            command_args = argparse.Namespace(**vars(args))
            command_args.operators = batch
            command_args.test_nodes = []
            path = output_file(output_dir, "benchmark_result", result_suffix(gpu_ids, gpu_id)).with_suffix(".json")
            command = build_pytest_command(command_args, path)
            info(f"[dry-run GPU {gpu_id}, batch {index}] in {args.flaggems_path}: {shlex.join(command)}")
        info("Dry run: no imports, collection, benchmark execution or final summary")
        return 0

    global ROOT, BENCHMARK_DIR, OPS_LIB
    ROOT = args.flaggems_path.expanduser().resolve()
    if not (ROOT / "benchmark").is_dir() or not (ROOT / "src" / "flag_gems").is_dir():
        error(f"Not a FlagGems checkout (expected benchmark/ and src/flag_gems): {ROOT}")
        return 1
    BENCHMARK_DIR = ROOT / "benchmark"
    if not sys.path or Path(sys.path[0]).resolve() != (ROOT / "src"):
        sys.path.insert(0, str(ROOT / "src"))
    # Import validation may load torch/triton. For multi-GPU workers use spawn,
    # avoiding inherited CUDA state and imported module globals from the parent.
    try:
        _import_flaggems(ROOT)
    except Exception as exc:
        error(f"Cannot import FlagGems and its runtime: {exc}")
        return 1
    module_path = Path(OPS_LIB.__file__).resolve()
    if not module_path.is_relative_to((ROOT / "src").resolve()):
        error(f"Imported FlagGems from another checkout: {module_path}")
        return 1
    info(f"FlagGems import: {module_path}")

    copied_list = output_dir / "operators_list.yaml"
    import yaml

    copied_list.write_text(
        yaml.safe_dump(
            {
                "operators": operators,
                "selection": {
                    "stages": args.stages,
                    "op_list": args.operator_list_settings["source_file"],
                },
                "skip_operators": args.operator_list_settings["skip_operators"],
                "skip_test_patterns": args.operator_list_settings["skip_test_patterns"],
                "skip_test_files": args.operator_list_settings["skip_test_files"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    atomic_write_json(
        output_dir / "run_manifest.json",
        {
            "schema_version": REPORT_SCHEMA,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "flaggems_path": str(ROOT),
            "flaggems_git_commit": flaggems_source_git(ROOT),
            "operator_list_file": args.operator_list_settings["source_file"],
            "selection_stages": args.stages,
            "operator_list_settings": args.operator_list_settings,
            "operators": operators,
            "gpus": gpu_ids,
            "dtypes": args.dtypes,
            "shape_file": resolve_path(args.shape_file),
            "mode": args.mode,
            "level": args.level,
            "warmup_ms": args.warmup,
            "iter_ms": args.iter,
            "mm_layout": args.mm_layout,
            "timeout_seconds": args.timeout,
            "pytest_process_count": len(groups),
        },
    )

    from multiprocessing import get_context

    context = get_context("spawn")

    def start_worker(gpu_id, batch):
        # The child gets its own end of the progress pipe. Do not let spawn
        # try to pickle the parent's _Tee, which points at the log file.
        saved_stdout, saved_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        reader, writer = context.Pipe(duplex=False)
        try:
            env = build_gpu_env(os.environ.copy(), gpu_id)
            process = context.Process(target=run_gpu_batch, args=(gpu_id, batch, args, env, output_dir, writer))
            process.start()
            writer.close()
            return process, reader
        except BaseException:
            reader.close()
            writer.close()
            raise
        finally:
            sys.stdout, sys.stderr = saved_stdout, saved_stderr

    processes = [
        (gpu_id, *start_worker(gpu_id, batch))
        for gpu_id, batch in zip(gpu_ids, groups)
    ]
    try:
        relay_worker_output(processes)
        for gpu_id, process, _ in processes:
            process.join()
            if process.exitcode != 0:
                error(f"Worker pid={process.pid} exited with code {process.exitcode}")
        workers = []
        for gpu_id, process, _ in processes:
            path = output_file(output_dir, "summary", result_suffix(gpu_ids, gpu_id)).with_suffix(".json")
            if path.is_file() and process.exitcode == 0:
                try:
                    with path.open(encoding="utf-8") as stream:
                        workers.append(json.load(stream))
                    continue
                except (OSError, ValueError) as exc:
                    error(f"Cannot read {path}: {exc}")
            workers.append(
                {
                    "gpu_id": gpu_id,
                    "success": False,
                    "operators_requested": ops_by_gpu[gpu_id],
                    "duration_seconds": None,
                    "pytest_exit_code": process.exitcode,
                    "report_error": "Worker crashed or did not produce a readable summary",
                }
            )
    except KeyboardInterrupt:
        error("Interrupted; terminating benchmark workers")
        for _, process, _ in processes:
            if process.is_alive():
                process.terminate()
        for _, process, _ in processes:
            process.join(timeout=10)
            if process.is_alive():
                process.kill()
        return 130

    summary = {
        "schema_version": REPORT_SCHEMA,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "success": all(worker.get("success") for worker in workers),
        "workers": workers,
    }
    if len(gpu_ids) == 1 and "report_error" not in workers[0]:
        # A single worker's native summary is also the task summary. Keep all
        # per-case metrics at the directory root, just like accuracy CI.
        summary = dict(workers[0])
        summary.update({
            "schema_version": REPORT_SCHEMA,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "output_dir": str(output_dir),
            "workers": workers,
        })
    else:
        merged_operators = {}
        totals = Counter()
        for worker in workers:
            merged_operators.update(worker.get("operators", {}))
            for key, value in worker.get("totals", {}).items():
                totals[key] += value or 0
        summary["operators"] = merged_operators
        summary["totals"] = dict(totals)
    atomic_write_json(output_dir / "summary.json", summary)
    print_summary(summary)
    if not summary["success"]:
        error("Benchmark execution failed, timed out or produced incomplete results")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
