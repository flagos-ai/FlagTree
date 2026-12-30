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
# copies or substantial portions of the SOFTWARE.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Compare FlagGems latency in baseline/candidate benchmark result directories.

Read per-GPU benchmark_result.json, not the human-oriented aggregate summaries.
No FlagGems, torch, triton, GPU or CI checkout is needed by this script.
"""

import argparse
import datetime
import json
import math
import statistics
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path


REPORT_BASENAME = "compare_report"
REPORT_SCHEMA = "flagtree.gems-benchmark-comparison/v1"
TIMING_FIELDS = ("mode", "level", "dtypes", "warmup_ms", "iter_ms", "mm_layout")


@dataclass(frozen=True)
class Workload:
    """Workload identity, excluding the non-content-derived case-id ordinal."""

    device_id: str
    operator: str
    dtype: str
    mode: str
    level: str
    shape_detail: str
    case_metadata: str = "null"

    def label(self) -> str:
        metadata = "" if self.case_metadata == "null" else f" | metadata={self.case_metadata}"
        return (
            f"{self.operator} | dtype={self.dtype} | mode={self.mode} | "
            f"level={self.level} | shape={self.shape_detail}{metadata}"
        )


@dataclass
class Measurement:
    latency_gems_ms: float
    latency_base_ms: float | None
    speedup: float | None
    case_id: str | None
    source: str
    device_id: str
    device_name: str | None
    samples: int = 1

    @classmethod
    def aggregate(cls, measurements):
        mid = len(measurements) // 2
        ordered = sorted(measurements, key=lambda item: item.latency_gems_ms)
        primary = ordered[mid]
        base_values = [item.latency_base_ms for item in measurements if item.latency_base_ms is not None]
        speedups = [item.speedup for item in measurements if isinstance(item.speedup, (int, float))]
        base = statistics.median(base_values) if base_values else None
        speedup = statistics.median(speedups) if speedups else None
        return cls(
            latency_gems_ms=statistics.median(item.latency_gems_ms for item in measurements),
            latency_base_ms=float(base) if base is not None else None,
            speedup=float(speedup) if speedup is not None else None,
            case_id=primary.case_id,
            source=primary.source,
            device_id=primary.device_id,
            device_name=primary.device_name,
            samples=len(measurements),
        )


@dataclass
class Comparison:
    workload: Workload
    status: str
    baseline_latency_ms: float | None = None
    candidate_latency_ms: float | None = None
    latency_change_ratio: float | None = None
    latency_change_percent: float | None = None
    latency_change_ms: float | None = None
    candidate_vs_baseline: float | None = None
    baseline_torch_speedup: float | None = None
    candidate_torch_speedup: float | None = None
    baseline_latency_base_ms: float | None = None
    candidate_latency_base_ms: float | None = None
    baseline_case_id: str | None = None
    candidate_case_id: str | None = None
    baseline_source: str | None = None
    candidate_source: str | None = None
    baseline_samples: int | None = None
    candidate_samples: int | None = None
    device: str | None = None
    reason: str | None = None


@dataclass
class ComparisonReport:
    schema_version: str
    timestamp: str
    verdict: str
    baseline_path: str
    candidate_path: str
    baseline_label: str
    candidate_label: str
    baseline_commit: str | None
    candidate_commit: str | None
    thresholds: dict
    valid: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    configuration_checks: list = field(default_factory=list)
    configuration_mismatches: list[str] = field(default_factory=list)
    comparisons: list[Comparison] = field(default_factory=list)
    totals: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)
    aggregate_comparison: dict = field(default_factory=dict)


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def finite_positive(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return float(value)


def worker_artifact(run_directory: Path, device_id: str, worker: dict, field_name: str, default: Path) -> Path:
    """Prefer flat artifacts, retaining compatibility with legacy gpu_N/ dirs."""
    named = Path(worker.get(field_name) or default)
    flat = run_directory / named
    if flat.is_file():
        return flat
    # Legacy summaries used the same basename for both these artifacts, and
    # stored them in a per-GPU subdirectory (which new runs deliberately avoid).
    legacy_name = "environment.json" if field_name == "environment_file" else "benchmark_result.json"
    legacy = run_directory / device_id / legacy_name
    return legacy if legacy.is_file() else flat


def load_run(run_path: Path) -> tuple[dict | None, dict[Workload, Measurement], list[str], dict, bool]:
    """Load raw results, preserving the failure status of incomplete reports."""
    run_path = run_path.expanduser().resolve()
    run_directory = run_path.parent if run_path.is_file() else run_path
    summary_path = run_path if run_path.is_file() else run_directory / "summary.json"
    cases = {}
    errors = []
    compatibility = {}
    try:
        summary = read_json(summary_path)
    except (OSError, ValueError) as exc:
        return None, cases, [f"Cannot read {summary_path}: {exc}"], compatibility, False
    workers = summary.get("workers")
    if not isinstance(workers, list) or not workers:
        return summary, cases, [f"No workers in {summary_path}"], compatibility, bool(summary.get("success"))

    try:
        manifest_path = run_directory / "run_manifest.json"
        manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    except (OSError, ValueError) as exc:
        errors.append(f"Invalid {manifest_path}: {exc}")
        manifest = {}
    for name in TIMING_FIELDS:
        value = manifest.get(name)
        compatibility[name] = canonical(sorted(value)) if name == "dtypes" and isinstance(value, list) else value
    compatibility["flaggems_vendor"] = None
    compatibility["torch"] = None
    compatibility["triton"] = None

    for worker in workers:
        if not isinstance(worker, dict) or isinstance(worker.get("gpu_id"), bool) or not isinstance(worker.get("gpu_id"), int):
            errors.append("Worker lacks an integer gpu_id")
            continue
        device_id = f"gpu_{worker['gpu_id']}"
        report_path = worker_artifact(
            run_directory,
            device_id,
            worker,
            "report_file",
            Path(device_id) / "benchmark_result.json",
        )
        env_path = worker_artifact(
            run_directory,
            device_id,
            worker,
            "environment_file",
            Path(device_id) / "environment.json",
        )
        if not worker.get("success"):
            errors.append(
                f"{device_id} execution failed: exit={worker.get('pytest_exit_code')}, "
                f"error={worker.get('report_error')}, missing={worker.get('operators_missing')}"
            )
        try:
            raw = read_json(report_path)
            metadata = read_json(env_path)
        except (OSError, ValueError) as exc:
            errors.append(f"Cannot read {device_id} raw report or environment: {exc}")
            continue
        device = metadata.get("device")
        if not isinstance(device, dict) or not device.get("name"):
            errors.append(f"Missing device identity in {env_path}")
            continue
        gpu_compatibility = {
            f"{device_id}.name": device.get("name"),
            f"{device_id}.capability": canonical(device.get("capability")),
        }
        overlap = compatibility.keys() & gpu_compatibility.keys()
        if any(compatibility[key] != gpu_compatibility[key] for key in overlap):
            errors.append(f"Conflicting devices for {device_id}")
        compatibility.update(gpu_compatibility)
        for package_name in ("torch", "triton"):
            package = metadata.get(package_name, {})
            value = package.get("version") if isinstance(package, dict) else None
            if compatibility[package_name] is None:
                compatibility[package_name] = value
            elif compatibility[package_name] != value:
                errors.append(f"Conflicting {package_name} versions between workers")
        vendor = metadata.get("flag_gems", {})
        if isinstance(vendor, dict):
            vendor_name = vendor.get("vendor")
            if compatibility["flaggems_vendor"] is None:
                compatibility["flaggems_vendor"] = vendor_name
            elif compatibility["flaggems_vendor"] != vendor_name:
                errors.append(f"Conflicting vendors between workers: {device_id}")
        for operator, operator_data in raw.items():
            if not isinstance(operator_data, dict):
                errors.append(f"Invalid operator entry: {device_id}/{operator}")
                continue
            if operator_data.get("result") != "passed":
                errors.append(
                    f"Non-passed operator {device_id}/{operator}: "
                    f"result={operator_data.get('result')}, reason={operator_data.get('reason')}"
                )
                continue
            details = operator_data.get("details")
            if not isinstance(details, list):
                errors.append(f"Missing result details: {device_id}/{operator}")
                continue
            for detail in details:
                if not isinstance(detail, dict) or not isinstance(detail.get("result"), list):
                    errors.append(f"Invalid dtype result: {device_id}/{operator}")
                    continue
                rows = detail["result"]
                for row in rows:
                    if not isinstance(row, dict):
                        errors.append(f"Invalid workload row: {device_id}/{operator}")
                        continue
                    workload = Workload(
                        device_id=device_id,
                        operator=operator,
                        dtype=str(detail.get("dtype")),
                        mode=str(detail.get("mode")),
                        level=str(detail.get("level")),
                        shape_detail=canonical(row.get("shape_detail")),
                        case_metadata=canonical(row.get("case_metadata")),
                    )
                    latency = finite_positive(row.get("latency"))
                    if latency is None or row.get("error_msg"):
                        errors.append(f"Invalid measurement: {workload.label()}, error={row.get('error_msg')}")
                        continue
                    measurement = Measurement(
                        latency_gems_ms=latency,
                        latency_base_ms=finite_positive(row.get("latency_base")),
                        speedup=row.get("speedup"),
                        case_id=row.get("case_id"),
                        source=str(report_path.relative_to(run_directory)),
                        device_id=device_id,
                        device_name=device["name"],
                    )
                    cases.setdefault(workload, []).append(measurement)
    cases = {
        workload: Measurement.aggregate(measurements)
        for workload, measurements in cases.items()
    }
    successful = bool(summary.get("success"))
    if not successful:
        errors.insert(0, f"Task summary does not report success: {summary_path}")
    if not cases:
        errors.append("No valid measurements found")
    return summary, cases, errors, compatibility, successful


def compare_configuration(baseline: dict, candidate: dict) -> tuple[list, list]:
    checks = []
    mismatches = []
    for key in sorted(set(baseline) | set(candidate)):
        before = baseline.get(key)
        after = candidate.get(key)
        matched = before == after
        check = {"field": key, "baseline": before, "candidate": after, "matched": matched}
        checks.append(check)
        if not matched:
            mismatches.append(f"{key}: {before!r} != {after!r}")
    return checks, mismatches


def classify(
    ratio: float,
    delta_ms: float,
    regression_threshold: float,
    improvement_threshold: float,
    min_regression_absolute_us: float = 0.0,
    min_improvement_absolute_us: float = 0.0,
) -> str:
    delta_us = delta_ms * 1000
    if ratio > regression_threshold and delta_us >= min_regression_absolute_us:
        return "regressed"
    if ratio <= -improvement_threshold and -delta_us >= min_improvement_absolute_us:
        return "improved"
    return "unchanged"


def compare_cases(baseline: dict, candidate: dict, args) -> list[Comparison]:
    comparisons = []
    for key in sorted(set(baseline) | set(candidate), key=Workload.label):
        before = baseline.get(key)
        after = candidate.get(key)
        if before is None or after is None:
            comparisons.append(
                Comparison(
                    workload=key,
                    status="added" if before is None else "missing_in_candidate",
                    baseline_latency_ms=before.latency_gems_ms if before is not None else None,
                    candidate_latency_ms=after.latency_gems_ms if after is not None else None,
                    baseline_samples=before.samples if before is not None else None,
                    candidate_samples=after.samples if after is not None else None,
                    device=f"{after.device_name} / {after.device_id}" if after is not None else None,
                    reason="Absent in one run; cannot calculate a latency ratio.",
                )
            )
            continue
        ratio = after.latency_gems_ms / before.latency_gems_ms - 1
        delta_ms = after.latency_gems_ms - before.latency_gems_ms
        comparisons.append(
            Comparison(
                workload=key,
                status=classify(
                    ratio,
                    delta_ms,
                    args.regression_threshold,
                    args.improvement_threshold,
                    args.min_regression_absolute_us,
                    args.min_improvement_absolute_us,
                ),
                baseline_latency_ms=before.latency_gems_ms,
                candidate_latency_ms=after.latency_gems_ms,
                latency_change_ratio=ratio,
                latency_change_percent=100 * ratio,
                latency_change_ms=delta_ms,
                candidate_vs_baseline=before.latency_gems_ms / after.latency_gems_ms,
                baseline_torch_speedup=before.speedup,
                candidate_torch_speedup=after.speedup,
                baseline_latency_base_ms=before.latency_base_ms,
                candidate_latency_base_ms=after.latency_base_ms,
                baseline_case_id=before.case_id,
                candidate_case_id=after.case_id,
                baseline_source=before.source,
                candidate_source=after.source,
                baseline_samples=before.samples,
                candidate_samples=after.samples,
                device=f"{after.device_name} / {after.device_id}",
            )
        )
    return comparisons


def new_report(args) -> ComparisonReport:
    return ComparisonReport(
        schema_version=REPORT_SCHEMA,
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        verdict="ACCEPT",
        baseline_path=str(args.baseline.resolve()),
        candidate_path=str(args.candidate.resolve()),
        baseline_label=args.baseline_label,
        candidate_label=args.candidate_label,
        baseline_commit=None,
        candidate_commit=None,
        thresholds={
            "regression_ratio": args.regression_threshold,
            "improvement_ratio": args.improvement_threshold,
            "warning_regression_ratio": args.warning_threshold,
            "min_regression_absolute_us": args.min_regression_absolute_us,
            "min_improvement_absolute_us": args.min_improvement_absolute_us,
            "min_warning_absolute_us": args.min_warning_absolute_us,
        },
    )


def emit_markdown(report: ComparisonReport, show_unchanged: bool = False) -> str:
    icon = "✅" if report.verdict == "ACCEPT" else "❌"
    lines = [
        "# FlagGems Performance Comparison",
        "",
        f"**{icon} {report.verdict}**",
        "",
        f"- Baseline: `{report.baseline_label}` — `{report.baseline_path}`",
        f"- Candidate: `{report.candidate_label}` — `{report.candidate_path}`",
        f"- Baseline commit: `{report.baseline_commit or 'unknown'}`",
        f"- Candidate commit: `{report.candidate_commit or 'unknown'}`",
        f"- Regression threshold: `{report.thresholds['regression_ratio']:+.1%}` Gems latency "
        f"and >= `{report.thresholds['min_regression_absolute_us']:.1f} µs` slower",
        f"- Improvement threshold: `{report.thresholds['improvement_ratio']:+.1%}` Gems latency "
        f"and >= `{report.thresholds['min_improvement_absolute_us']:.1f} µs` faster",
        f"- Warning threshold: `{report.thresholds['warning_regression_ratio']:+.1%}` Gems latency "
        f"and >= `{report.thresholds['min_warning_absolute_us']:.1f} µs` slower",
        "",
        "## Overview",
        "",
        "| Case result | Count |",
        "|---|---:|",
    ]
    for status in ("matched", "improved", "unchanged", "warning", "regressed", "added", "missing_in_candidate"):
        lines.append(f"| {status} | {report.totals.get(status, 0)} |")
    ratio = report.aggregate_comparison.get("geomean_latency_change_ratio")
    hidden_unchanged = 0 if show_unchanged else report.totals.get("unchanged", 0)
    lines.extend([
        "",
        f"- Data errors: **{len(report.errors)}**",
        f"- Incompatible configuration fields: **{len(report.configuration_mismatches)}**",
        f"- Geomean change in matched-case latency ratios: **{ratio:+.2%}**" if ratio is not None else "- Geomean change: **N/A**",
        "- The primary metric is the direct **candidate Gems latency vs baseline Gems latency**, not a change in the Torch/Gems speedup.",
        "- Counts are per GPU/workload, not summed device timings. Per-case results, not the aggregate alone, drive the verdict.",
        "- A relative threshold only upgrades a change when the absolute latency delta also reaches its configured minimum.",
        "- Repeated measurements for the same workload identity are aggregated by median; Samples shows the number used.",
        f"- Unchanged cases are hidden from the per-case table ({hidden_unchanged} hidden); pass --show-unchanged to include them."
        if not show_unchanged
        else "- Unchanged cases are included in the per-case table.",
        "",
    ])
    if report.errors:
        lines.extend(["## Result errors", ""] + [f"- `{message}`" for message in report.errors] + [""])
    if report.configuration_mismatches:
        lines.extend([
            "## Incompatible environments",
            "",
            "Latency cannot explain a cross-environment comparison as a code optimization effect.",
            "",
        ] + [f"- `{message}`" for message in report.configuration_mismatches] + [""])
    if report.warnings:
        lines.extend(["## Warnings", ""] + [f"- {message}" for message in report.warnings] + [""])
    lines.extend([
        "## Per-Case Comparison",
        "",
        "| Device | Operator | Dtype | Mode/Level | Shape and parameters | Baseline Gems (ms) | Candidate Gems (ms) | Latency change | Absolute change (µs) | PR/Baseline ratio | Samples (base/PR) | Status |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for item in sorted(report.comparisons, key=lambda comparison: comparison.workload.label()):
        if not show_unchanged and item.status == "unchanged":
            continue
        baseline = f"{item.baseline_latency_ms:.6f}" if item.baseline_latency_ms is not None else "N/A"
        candidate = f"{item.candidate_latency_ms:.6f}" if item.candidate_latency_ms is not None else "N/A"
        change = f"{item.latency_change_ratio:+.2%}" if item.latency_change_ratio is not None else "N/A"
        absolute_change = f"{item.latency_change_ms * 1000:+.2f}" if item.latency_change_ms is not None else "N/A"
        ratio_text = f"{item.candidate_vs_baseline:.4f}x" if item.candidate_vs_baseline is not None else "N/A"
        metadata = "" if item.workload.case_metadata == "null" else f" metadata={item.workload.case_metadata}"
        samples = (
            f"{item.baseline_samples}/{item.candidate_samples}"
            if item.baseline_samples and item.candidate_samples
            else "N/A"
        )
        lines.append(
            f"| {item.workload.device_id} | {item.workload.operator} | {item.workload.dtype} "
            f"| {item.workload.mode}/{item.workload.level} | `{item.workload.shape_detail}{metadata}` "
            f"| {baseline} | {candidate} | {change} | {absolute_change} | {ratio_text} | {samples} | {item.status} |"
        )
    lines.extend([
        "",
        "This is a latency comparison, not numerical-correctness validation. Both runs must use the same",
        "hardware, backend, timing parameters and tensor workloads. Added/missing cases are reported separately.",
        "",
    ])
    return "\n".join(lines)


def print_report(report: ComparisonReport, show_unchanged: bool = False) -> None:
    thresholds = report.thresholds
    print("FlagGems performance comparison")
    print(f"Verdict: {report.verdict}")
    print(f"Baseline: {report.baseline_label}: {report.baseline_path}")
    print(f"Candidate: {report.candidate_label}: {report.candidate_path}")
    print(
        "Decision thresholds: "
        f"regressed if latency >{thresholds['regression_ratio']:+.1%} "
        f"and +{thresholds['min_regression_absolute_us']:.1f} µs; "
        f"warning if >{thresholds['warning_regression_ratio']:+.1%} "
        f"and +{thresholds['min_warning_absolute_us']:.1f} µs; "
        f"improved if <=-{thresholds['improvement_ratio']:.1%} "
        f"and -{thresholds['min_improvement_absolute_us']:.1f} µs"
    )
    print(
        "Matched/improved/unchanged/warning/regressed: "
        f"{report.totals['matched']}/{report.totals['improved']}/"
        f"{report.totals['unchanged']}/{report.totals['warning']}/{report.totals['regressed']}"
    )
    for message in report.errors:
        print(f"[ERROR] {message}")
    for message in report.configuration_mismatches:
        print(f"[ERROR] incompatible environment: {message}")
    for message in report.warnings:
        print(f"[WARN] {message}")
    for comparison in sorted(report.comparisons, key=lambda item: item.workload.label()):
        if not show_unchanged and comparison.status == "unchanged":
            continue
        if comparison.latency_change_ratio is not None:
            print(
                f"{comparison.workload.device_id}: {comparison.workload.label()}: "
                f"{comparison.baseline_latency_ms:.6f} -> {comparison.candidate_latency_ms:.6f} ms, "
                f"{comparison.latency_change_ratio:+.2%}, {comparison.status}"
            )
        elif comparison.status in {"added", "missing_in_candidate"}:
            latency = (
                f"candidate={comparison.candidate_latency_ms:.6f} ms"
                if comparison.candidate_latency_ms is not None
                else f"baseline={comparison.baseline_latency_ms:.6f} ms"
            )
            print(
                f"{comparison.workload.device_id}: {comparison.workload.label()}: "
                f"{latency}, {comparison.status}"
            )
    if not show_unchanged and report.totals.get("unchanged", 0):
        print(
            f"Note: {report.totals['unchanged']} unchanged case(s) hidden; "
            "pass --show-unchanged to display them."
        )


def write_atomic(path: Path, content: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)
    print(f"[INFO] Saved {path}")


def save_reports(
    report: ComparisonReport,
    save_dir: Path,
    formats: list[str],
    show_unchanged: bool = False,
) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    if "json" in formats:
        write_atomic(save_dir / f"{REPORT_BASENAME}.json", json.dumps(asdict(report), indent=2, ensure_ascii=False))
    if "markdown" in formats:
        write_atomic(save_dir / f"{REPORT_BASENAME}.md", emit_markdown(report, show_unchanged=show_unchanged))


def load_commit(run_directory: Path) -> str | None:
    try:
        return read_json(run_directory / "run_manifest.json").get("flaggems_git_commit")
    except (OSError, ValueError):
        return None


def validate_args(parser, args) -> None:
    for name in ("regression_threshold", "warning_threshold", "improvement_threshold"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be a positive finite ratio")
    for name in (
        "min_regression_absolute_us",
        "min_warning_absolute_us",
        "min_improvement_absolute_us",
    ):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name.replace('_', '-')} must be a non-negative finite number")
    if args.warning_threshold > args.regression_threshold:
        parser.error("--warning-threshold must not exceed --regression-threshold")
    if args.min_warning_absolute_us > args.min_regression_absolute_us:
        parser.error(
            "--min-warning-absolute-us must not exceed --min-regression-absolute-us"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare per-case FlagGems latency in two benchmark result directories.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
The inputs may be run directories or their outer summary.json paths. The
per-GPU benchmark_result.json files are the timing source of truth.

  python compare_gems_benchmark.py --baseline baseline --candidate pr
  python compare_gems_benchmark.py --baseline baseline --candidate pr --exit-code

Default: >10% and >=100 µs slower is a regression; >=5% and >=50 µs slower
is a warning; <=5% and >=100 µs faster is an improvement. Unchanged cases are
hidden unless --show-unchanged is passed. Saves JSON and Markdown under the
candidate directory; --no-save keeps console output only.
""",
    )
    parser.add_argument("--baseline", required=True, type=Path, help="Baseline directory or summary.json")
    parser.add_argument("--candidate", required=True, type=Path, help="Candidate (PR) directory or summary.json")
    parser.add_argument("--baseline-label", default="Baseline", help="Label in the report")
    parser.add_argument("--candidate-label", default="Candidate", help="Label in the report")
    parser.add_argument("--regression-threshold", type=float, default=0.10, help="Regression ratio; default: 0.10 (10%%)")
    parser.add_argument("--improvement-threshold", type=float, default=0.05, help="Improvement ratio; default: 0.05 (5%%)")
    parser.add_argument("--warning-threshold", type=float, default=0.05, help="Latency-increase warning ratio; default: 0.05 (5%%)")
    parser.add_argument(
        "--min-regression-absolute-us",
        type=float,
        default=100.0,
        help="Minimum absolute latency increase for a regression, in microseconds; default: 100",
    )
    parser.add_argument(
        "--min-warning-absolute-us",
        type=float,
        default=50.0,
        help="Minimum absolute latency increase for a warning, in microseconds; default: 50",
    )
    parser.add_argument(
        "--min-improvement-absolute-us",
        type=float,
        default=100.0,
        help="Minimum absolute latency decrease for an improvement, in microseconds; default: 100",
    )
    parser.add_argument("--exit-code", action="store_true", help="Exit 1 on regression, missing results or incompatible environments")
    parser.add_argument(
        "--show-unchanged",
        action="store_true",
        help="Include unchanged cases in console and Markdown per-case output; JSON always includes every case",
    )
    parser.add_argument("--save-dir", type=Path, help="Output directory for compare_report.*; default: candidate directory")
    parser.add_argument("--save-format", choices=["json", "markdown"], action="append", help="Save this format; repeatable; default: both")
    parser.add_argument("--no-save", action="store_true", help="Do not save comparison files")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    baseline_dir = args.baseline.parent if args.baseline.is_file() else args.baseline
    candidate_dir = args.candidate.parent if args.candidate.is_file() else args.candidate
    baseline_summary, baseline_cases, baseline_errors, baseline_env, _ = load_run(args.baseline)
    candidate_summary, candidate_cases, candidate_errors, candidate_env, _ = load_run(args.candidate)
    report = new_report(args)
    report.errors = baseline_errors + candidate_errors
    report.baseline_commit = load_commit(baseline_dir)
    report.candidate_commit = load_commit(candidate_dir)
    if baseline_summary is None or candidate_summary is None:
        checks = [{"field": "input_summary", "matched": False}]
        mismatches = ["Baseline or candidate summary could not be read"]
    else:
        checks, mismatches = compare_configuration(baseline_env, candidate_env)
    report.configuration_checks = checks
    report.configuration_mismatches = mismatches
    report.comparisons = compare_cases(baseline_cases, candidate_cases, args)
    for comparison in report.comparisons:
        if (
            comparison.latency_change_ratio is not None
            and comparison.latency_change_ms is not None
            and comparison.status == "unchanged"
            and comparison.latency_change_ratio > args.warning_threshold
            and comparison.latency_change_ms * 1000 >= args.min_warning_absolute_us
        ):
            comparison.status = "warning"
            report.warnings.append(
                f"{comparison.workload.label()}: slower by {comparison.latency_change_ratio:+.2%} "
                f"({comparison.latency_change_ms * 1000:+.2f} µs), below critical regression threshold"
            )
    counts = Counter(comparison.status for comparison in report.comparisons)
    report.totals = {
        "all_cases": len(report.comparisons),
        "improved": counts.get("improved", 0),
        "unchanged": counts.get("unchanged", 0),
        "warning": counts.get("warning", 0),
        "regressed": counts.get("regressed", 0),
        "added": counts.get("added", 0),
        "missing_in_candidate": counts.get("missing_in_candidate", 0),
    }
    report.totals["matched"] = sum(
        report.totals[key] for key in ("improved", "unchanged", "warning", "regressed")
    )
    has_errors = bool(report.errors or report.configuration_mismatches)
    if has_errors:
        report.verdict = "ERROR"
    elif report.totals["regressed"] or report.totals["missing_in_candidate"]:
        report.verdict = "REJECT"
    report.valid = not has_errors
    report.summary = {
        "has_critical_changes": report.verdict in {"REJECT", "ERROR"},
        "has_regressions": report.totals["regressed"] > 0,
        "has_warnings": bool(report.warnings),
        "is_comparison_valid": report.valid,
        "missing_cases": report.totals["missing_in_candidate"],
        "added_cases": report.totals["added"],
    }
    ratios = [item.latency_change_ratio for item in report.comparisons if item.latency_change_ratio is not None]
    report.aggregate_comparison = {
        "geomean_latency_change_ratio": (
            math.exp(sum(math.log1p(ratio) for ratio in ratios) / len(ratios)) - 1 if ratios else None
        ),
        "description": "Geometric mean of matched baseline/candidate Gems latency ratios; per-case results drive the verdict.",
    }
    print_report(report, show_unchanged=args.show_unchanged)
    if not args.no_save:
        save_reports(
            report,
            args.save_dir or candidate_dir,
            args.save_format or ["json", "markdown"],
            show_unchanged=args.show_unchanged,
        )
    if args.exit_code and report.summary["has_critical_changes"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
