#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compare_test_result.py - Compare Two Test Result Summaries

Compares two test result summary.json files, identifies differences,
regressions, improvements, and other changes. Generates both human-readable
and JSON reports.

Usage:
    python compare_test_result.py --baseline baseline/summary.json --candidate candidate/summary.json
"""

import argparse
import datetime
import json
import sys
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Set

# ============================================================================
# Data Models
# ============================================================================


class ChangeType(Enum):
    """Types of status changes between baseline and candidate"""

    # Critical regressions (block merge)
    PASSED_TO_FAILED = "PASSED_TO_FAILED"
    PASSED_TO_ERROR = "PASSED_TO_ERROR"
    PASSED_TO_SKIPPED = "PASSED_TO_SKIPPED"
    PASSED_TO_NOT_FOUND = "PASSED_TO_NOT_FOUND"
    SKIPPED_TO_FAILED = "SKIPPED_TO_FAILED"
    NOT_FOUND_TO_FAILED = "NOT_FOUND_TO_FAILED"
    NOT_FOUND_TO_ERROR = "NOT_FOUND_TO_ERROR"

    # Improvements (good)
    FAILED_TO_PASSED = "FAILED_TO_PASSED"
    ERROR_TO_PASSED = "ERROR_TO_PASSED"
    SKIPPED_TO_PASSED = "SKIPPED_TO_PASSED"
    NOT_FOUND_TO_PASSED = "NOT_FOUND_TO_PASSED"

    # Warnings (caution)
    FAILED_TO_ERROR = "FAILED_TO_ERROR"
    ERROR_TO_FAILED = "ERROR_TO_FAILED"
    NOT_FOUND_TO_SKIPPED = "NOT_FOUND_TO_SKIPPED"

    # Info (informational)
    FAILED_TO_SKIPPED = "FAILED_TO_SKIPPED"
    SKIPPED_TO_SKIPPED = "SKIPPED_TO_SKIPPED"
    FAILED_TO_FAILED = "FAILED_TO_FAILED"
    ERROR_TO_ERROR = "ERROR_TO_ERROR"

    # Unchanged
    UNCHANGED = "UNCHANGED"


class Severity(Enum):
    """Severity levels for changes"""

    CRITICAL = "critical"  # Blocks merge
    GOOD = "good"  # Improvement
    WARNING = "warning"  # Needs attention
    INFO = "info"  # Informational only
    UNCHANGED = "unchanged"  # No change


class Verdict(Enum):
    """Overall outcome of a comparison.

    Deliberately binary, and aligned 1:1 with the --exit-code result: only
    regressions block a merge. Warnings stay visible through
    summary["has_warnings"] and totals["warnings"] instead of splitting the
    verdict into a third state that callers would have to fold back together.

    These plain tokens are the stable, machine-readable contract for
    downstream consumers (CI reporting, dashboards); emoji and wording live
    in VERDICT_EMOJI / VERDICT_ADVICE and may change freely.
    """

    REJECT = "REJECT"  # Regressions found
    ACCEPT = "ACCEPT"  # No regressions


VERDICT_EMOJI = {
    Verdict.REJECT: "❌",
    Verdict.ACCEPT: "✅",
}

VERDICT_ADVICE = {
    Verdict.REJECT: "Critical regressions detected. Please fix before proceeding.",
    Verdict.ACCEPT: "No critical issues detected.",
}

# Severity mapping for each change type
CHANGE_SEVERITY = {
    ChangeType.PASSED_TO_FAILED: Severity.CRITICAL,
    ChangeType.PASSED_TO_ERROR: Severity.CRITICAL,
    ChangeType.PASSED_TO_SKIPPED: Severity.CRITICAL,
    ChangeType.PASSED_TO_NOT_FOUND: Severity.CRITICAL,
    ChangeType.SKIPPED_TO_FAILED: Severity.CRITICAL,
    ChangeType.NOT_FOUND_TO_FAILED: Severity.CRITICAL,
    ChangeType.NOT_FOUND_TO_ERROR: Severity.CRITICAL,
    ChangeType.FAILED_TO_PASSED: Severity.GOOD,
    ChangeType.ERROR_TO_PASSED: Severity.GOOD,
    ChangeType.SKIPPED_TO_PASSED: Severity.GOOD,
    ChangeType.NOT_FOUND_TO_PASSED: Severity.GOOD,
    ChangeType.FAILED_TO_ERROR: Severity.WARNING,
    ChangeType.ERROR_TO_FAILED: Severity.WARNING,
    ChangeType.NOT_FOUND_TO_SKIPPED: Severity.WARNING,
    ChangeType.FAILED_TO_SKIPPED: Severity.INFO,
    ChangeType.SKIPPED_TO_SKIPPED: Severity.INFO,
    ChangeType.FAILED_TO_FAILED: Severity.INFO,
    ChangeType.ERROR_TO_ERROR: Severity.INFO,
    ChangeType.UNCHANGED: Severity.UNCHANGED,
}

# Human-readable labels for change types
CHANGE_LABELS = {
    ChangeType.PASSED_TO_FAILED: "Passed → Failed",
    ChangeType.PASSED_TO_ERROR: "Passed → Error",
    ChangeType.PASSED_TO_SKIPPED: "Passed → Skipped",
    ChangeType.PASSED_TO_NOT_FOUND: "Test Removed",
    ChangeType.SKIPPED_TO_FAILED: "Skipped → Failed",
    ChangeType.NOT_FOUND_TO_FAILED: "New Test Failed",
    ChangeType.NOT_FOUND_TO_ERROR: "New Test Error",
    ChangeType.FAILED_TO_PASSED: "Failed → Passed",
    ChangeType.ERROR_TO_PASSED: "Error → Passed",
    ChangeType.SKIPPED_TO_PASSED: "Skipped → Passed",
    ChangeType.NOT_FOUND_TO_PASSED: "New Test Passed",
    ChangeType.FAILED_TO_ERROR: "Failed → Error",
    ChangeType.ERROR_TO_FAILED: "Error → Failed",
    ChangeType.NOT_FOUND_TO_SKIPPED: "New Test Skipped",
    ChangeType.FAILED_TO_SKIPPED: "Failed → Skipped",
    ChangeType.SKIPPED_TO_SKIPPED: "Skipped → Skipped",
    ChangeType.FAILED_TO_FAILED: "Still Failed",
    ChangeType.ERROR_TO_ERROR: "Still Error",
    ChangeType.UNCHANGED: "Unchanged",
}


@dataclass
class TestCaseResult:
    """Represents a single test case result"""

    test_name: str
    status: str  # PASSED, FAILED, SKIPPED, ERROR, NOT_FOUND


@dataclass
class OperatorResult:
    """Represents results for a single operator"""

    name: str
    total: int
    passed: int
    failed: int
    skipped: int
    errors: int
    status: str
    passed_cases: List[str] = field(default_factory=list)
    failed_cases: List[str] = field(default_factory=list)
    skipped_cases: List[str] = field(default_factory=list)
    error_cases: List[str] = field(default_factory=list)


@dataclass
class TestSummary:
    """Complete test summary"""

    timestamp: str
    duration_seconds: float
    operators: Dict[str, OperatorResult]
    totals: Dict[str, int]
    skip_lists: Optional[Dict] = None


@dataclass
class Change:
    """A single change between baseline and candidate"""

    operator: str
    test_case: str
    baseline_status: str
    candidate_status: str
    change_type: ChangeType
    severity: Severity
    # pytest node id ("test_mm.py::test_mm[False-dtype2-1-1-32]"), resolved
    # from the candidate run's collected_marks.yaml. None when that file is
    # absent or does not list this case, in which case reports fall back to
    # printing "<operator>: <test_case>".
    node_id: Optional[str] = None


def repro_command(change: "Change") -> str:
    """A copy-pasteable pytest command for one change.

    An explicit node id selects the case directly, so --first-parameter-only
    is deliberately omitted: CI only uses it to pick one case per function,
    and passing it here would filter the very case being reproduced.

    Falls back to "<operator>: <test_case>" when the node id is unknown,
    which is all summary.json alone can tell us.
    """
    if not change.node_id:
        return f"{change.operator}: {change.test_case}"
    return f'python3 -m pytest -v --tb=short "{change.node_id}"'


def md_repro(change: "Change") -> str:
    """The repro command as a markdown table cell.

    Node ids contain `[`/`]` and the command contains quotes, so it is wrapped
    in a code span. Pipes would end the cell early, hence the escape.
    """
    if not change.node_id:
        return "n/a"
    return "`" + repro_command(change).replace("|", "\\|") + "`"


@dataclass
class ComparisonReport:
    """Complete comparison report"""

    timestamp: str
    baseline_path: str
    candidate_path: str
    baseline_label: str
    candidate_label: str

    # Statistics
    statistics: Dict
    totals: Dict

    # Changes categorized
    regressions: List[Change] = field(default_factory=list)
    improvements: List[Change] = field(default_factory=list)
    warnings: List[Change] = field(default_factory=list)
    info_changes: List[Change] = field(default_factory=list)

    # Operator-level changes
    new_operators: List[str] = field(default_factory=list)
    removed_operators: List[str] = field(default_factory=list)

    # Summary counts
    summary: Dict = field(default_factory=dict)


# ============================================================================
# Core Comparison Logic
# ============================================================================


class TestComparator:
    """Compare two test summaries"""

    def __init__(
        self,
        baseline_path: Path,
        candidate_path: Path,
        baseline_label: Optional[str] = None,
        candidate_label: Optional[str] = None,
    ):
        self.baseline_path = baseline_path
        self.candidate_path = candidate_path
        self.baseline_label = baseline_label or "Baseline"
        self.candidate_label = candidate_label or "Candidate"
        self.baseline: Optional[TestSummary] = None
        self.candidate: Optional[TestSummary] = None
        self.report: Optional[ComparisonReport] = None
        # test_case -> pytest node id, built lazily from the candidate run's
        # collected_marks.yaml. Empty when that file is missing or unreadable.
        self._node_ids: Optional[Dict[str, str]] = None

    def _load_node_ids(self) -> Dict[str, str]:
        """Map each test case name to a runnable pytest node id.

        summary.json records only the case name ("test_mm[False-dtype2]"),
        which is not enough to re-run it: pytest needs the file too. The
        candidate run writes collected_marks.yaml next to summary.json, and
        that does carry the file (and class, for the few cases inside one).

        Missing or unparseable marks are not an error. Mark collection is
        known to break on its own (a stray pytest plugin is enough), and a
        comparison that still reports the status changes is far more useful
        than one that fails because it could not decorate them.
        """
        if self._node_ids is not None:
            return self._node_ids

        self._node_ids = {}
        marks_file = Path(self.candidate_path).parent / "collected_marks.yaml"
        if not marks_file.is_file():
            return self._node_ids

        try:
            # Imported here rather than at module scope: this script is
            # deliberately dependency-light so it can run straight from the
            # action without the checkout, and node ids are a nicety.
            import yaml

            entries = yaml.safe_load(marks_file.read_text()) or []
        except Exception as exc:
            print(f"[WARN] Could not read {marks_file}: {exc}")
            print("[WARN] Reports will name test cases without a repro command.")
            return self._node_ids

        for item in entries:
            if not isinstance(item, dict):
                continue
            test_case = item.get("test_case") or ""
            test_file = item.get("file") or ""
            if not test_case or not test_file:
                continue
            # pytest runs with cwd=tests (pytest.ini sets pythonpath), so the
            # node id must be relative to that directory, not the repo root.
            if test_file.startswith("tests/"):
                test_file = test_file[len("tests/"):]
            test_class = item.get("class") or ""
            parts = [test_file] + ([test_class] if test_class else []) + [test_case]
            # First entry wins: duplicates name the same case.
            self._node_ids.setdefault(test_case, "::".join(parts))

        return self._node_ids

    def load_summaries(self) -> bool:
        """Load both summary files"""
        try:
            with open(self.baseline_path, "r") as f:
                baseline_data = json.load(f)

            with open(self.candidate_path, "r") as f:
                candidate_data = json.load(f)

            self.baseline = self._parse_summary(baseline_data, self.baseline_path)
            self.candidate = self._parse_summary(candidate_data, self.candidate_path)
            return True
        except Exception as e:
            print(f"[ERROR] Failed to load summaries: {e}")
            return False

    def _parse_summary(self, data: Dict, path: Path) -> TestSummary:
        """Parse summary JSON into structured data"""
        operators = {}
        for op_name, op_data in data.get("operators", {}).items():
            operators[op_name] = OperatorResult(
                name=op_name,
                total=op_data.get("total", 0),
                passed=op_data.get("passed", 0),
                failed=op_data.get("failed", 0),
                skipped=op_data.get("skipped", 0),
                errors=op_data.get("errors", 0),
                status=op_data.get("status", "Unknown"),
                passed_cases=op_data.get("passed_cases", []),
                failed_cases=op_data.get("failed_cases", []),
                skipped_cases=op_data.get("skipped_cases", []),
                error_cases=op_data.get("error_cases", []),
            )

        return TestSummary(
            timestamp=data.get("timestamp", ""),
            duration_seconds=data.get("duration_seconds", 0),
            operators=operators,
            totals=data.get("totals", {}),
            skip_lists=data.get("skip_lists", {}),
        )

    def _get_test_status(self, operator_result: Optional[OperatorResult], test_case: str) -> str:
        """Get the status of a specific test case"""
        if operator_result is None:
            return "NOT_FOUND"

        if test_case in operator_result.passed_cases:
            return "PASSED"
        elif test_case in operator_result.failed_cases:
            return "FAILED"
        elif test_case in operator_result.skipped_cases:
            return "SKIPPED"
        elif test_case in operator_result.error_cases:
            return "ERROR"
        return "NOT_FOUND"

    @staticmethod
    def _side_statistics(summary: TestSummary) -> Dict[str, int]:
        """Per-status case counts for one side, from its own operator results.

        Deliberately not derived from the comparison loop. That loop walks a
        set of case *names*, and a name is not unique: FlagGems has test
        functions of the same name in two files (tests/test_uniform.py and
        tests/test_uniform_.py both define test_uniform_), so two real cases
        collapse into one and every count below it comes out short. Counting
        each side separately keeps the report's "Baseline"/"Candidate" columns
        equal to that side's summary.json.
        """
        stats = {k: 0 for k in ("passed", "failed", "skipped", "errors", "total")}
        for op in summary.operators.values():
            stats["passed"] += op.passed
            stats["failed"] += op.failed
            stats["skipped"] += op.skipped
            stats["errors"] += op.errors
            stats["total"] += op.total
        return stats

    def _get_all_test_cases(self, operator: str) -> Set[str]:
        """Get all test cases for an operator from both baseline and candidate.

        Returns names, so same-named cases in different files are one entry.
        That is a limitation of comparing by name, and it is why the statistics
        come from _side_statistics instead of from the loop over this set.
        """
        cases = set()

        # From baseline
        if operator in self.baseline.operators:
            op = self.baseline.operators[operator]
            cases.update(op.passed_cases)
            cases.update(op.failed_cases)
            cases.update(op.skipped_cases)
            cases.update(op.error_cases)

        # From candidate
        if operator in self.candidate.operators:
            op = self.candidate.operators[operator]
            cases.update(op.passed_cases)
            cases.update(op.failed_cases)
            cases.update(op.skipped_cases)
            cases.update(op.error_cases)

        return cases

    def _classify_change(self, baseline_status: str, candidate_status: str) -> ChangeType:
        """Classify the change between two statuses"""
        key = f"{baseline_status}_TO_{candidate_status}"
        try:
            return ChangeType(key)
        except ValueError:
            print(f"[WARN] Unknown status transition: {baseline_status} → {candidate_status}")
            return ChangeType.UNCHANGED

    def compare(self) -> ComparisonReport:
        """Execute the comparison"""
        all_operators = set(self.baseline.operators.keys()) | set(self.candidate.operators.keys())

        report = ComparisonReport(
            timestamp=datetime.datetime.now().isoformat(),
            baseline_path=str(self.baseline_path),
            candidate_path=str(self.candidate_path),
            baseline_label=self.baseline_label,
            candidate_label=self.candidate_label,
            statistics={},
            totals={},
        )

        # Each side's totals come from its own summary, so they match the
        # numbers that run reported. See _side_statistics for why they are not
        # accumulated in the comparison loop below.
        base_stats = self._side_statistics(self.baseline)
        cand_stats = self._side_statistics(self.candidate)

        # Compare each operator
        for op in sorted(all_operators):
            baseline_op = self.baseline.operators.get(op)
            candidate_op = self.candidate.operators.get(op)

            # Track new/removed operators
            if baseline_op is None and candidate_op is not None:
                report.new_operators.append(op)
            elif baseline_op is not None and candidate_op is None:
                report.removed_operators.append(op)

            # Get all test cases for this operator
            all_cases = self._get_all_test_cases(op)

            for test_case in all_cases:
                baseline_status = self._get_test_status(baseline_op, test_case)
                candidate_status = self._get_test_status(candidate_op, test_case)

                # Skip unchanged
                if baseline_status == candidate_status:
                    continue

                # Classify the change
                change_type = self._classify_change(baseline_status, candidate_status)
                severity = CHANGE_SEVERITY.get(change_type, Severity.UNCHANGED)

                change = Change(
                    operator=op,
                    test_case=test_case,
                    baseline_status=baseline_status,
                    candidate_status=candidate_status,
                    change_type=change_type,
                    severity=severity,
                    node_id=self._load_node_ids().get(test_case),
                )

                # Add to appropriate category
                if severity == Severity.CRITICAL:
                    report.regressions.append(change)
                elif severity == Severity.GOOD:
                    report.improvements.append(change)
                elif severity == Severity.WARNING:
                    report.warnings.append(change)
                elif severity == Severity.INFO:
                    report.info_changes.append(change)

        # Save statistics
        report.statistics = {
            "operators": {
                "baseline": len(self.baseline.operators),
                "candidate": len(self.candidate.operators),
                "delta": len(self.candidate.operators) - len(self.baseline.operators),
            },
            "test_cases": {
                "baseline": base_stats["total"],
                "candidate": cand_stats["total"],
                "delta": cand_stats["total"] - base_stats["total"],
            },
            "passed": {
                "baseline": base_stats["passed"],
                "candidate": cand_stats["passed"],
                "delta": cand_stats["passed"] - base_stats["passed"],
            },
            "failed": {
                "baseline": base_stats["failed"],
                "candidate": cand_stats["failed"],
                "delta": cand_stats["failed"] - base_stats["failed"],
            },
            "skipped": {
                "baseline": base_stats["skipped"],
                "candidate": cand_stats["skipped"],
                "delta": cand_stats["skipped"] - base_stats["skipped"],
            },
            "errors": {
                "baseline": base_stats["errors"],
                "candidate": cand_stats["errors"],
                "delta": cand_stats["errors"] - base_stats["errors"],
            },
        }

        # Calculate totals
        report.totals = {
            "total_operators": len(all_operators),
            "new_operators": len(report.new_operators),
            "removed_operators": len(report.removed_operators),
            "regressions": len(report.regressions),
            "improvements": len(report.improvements),
            "warnings": len(report.warnings),
            "info_changes": len(report.info_changes),
        }

        # Summary for quick reference
        verdict = Verdict.REJECT if report.regressions else Verdict.ACCEPT
        report.summary = {
            "has_critical_changes": len(report.regressions) > 0,
            "has_improvements": len(report.improvements) > 0,
            "has_warnings": len(report.warnings) > 0,
            # Plain token, safe to store and filter on in a database.
            "verdict": verdict.value,
            # Human-facing variant; keep display concerns out of `verdict`.
            "recommendation": f"{VERDICT_EMOJI[verdict]} {verdict.value}",
        }

        self.report = report
        return report


# ============================================================================
# Report Generators
# ============================================================================


def _label_suffix(label: str, default: str) -> str:
    """Render a label as ' (label)', or '' when it adds nothing."""
    return f" ({label})" if label and label != default else ""


class ReportGenerator:
    """Generate reports in various formats"""

    @staticmethod
    def to_json(report: ComparisonReport, pretty: bool = True) -> str:
        """Convert report to JSON"""

        def convert(obj):
            if isinstance(obj, Enum):
                return obj.value
            if isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [convert(i) for i in obj]
            return obj

        return json.dumps(
            convert(asdict(report)),
            indent=2 if pretty else None,
            default=str,
        )

    @staticmethod
    def to_markdown(report: ComparisonReport) -> str:
        """Convert report to Markdown"""
        lines = []

        # Header
        lines.append("## 🧪 Test Comparison Report")
        lines.append(f"\n**Baseline**{_label_suffix(report.baseline_label, 'Baseline')}: "
                     f"`{report.baseline_path}`")
        lines.append(f"**Candidate**{_label_suffix(report.candidate_label, 'Candidate')}: "
                     f"`{report.candidate_path}`")
        lines.append(f"**Report Time**: {report.timestamp}")

        # Overall Summary
        lines.append("\n### 📊 Overall Summary")
        lines.append("| Metric | Baseline | Candidate | Delta |")
        lines.append("|--------|----------|-----------|-------|")

        stats = report.statistics
        lines.append(f"| Total Operators | {stats['operators']['baseline']} "
                     f"| {stats['operators']['candidate']} "
                     f"| {stats['operators']['delta']:+d} |")
        lines.append(f"| Total Test Cases | {stats['test_cases']['baseline']} "
                     f"| {stats['test_cases']['candidate']} "
                     f"| {stats['test_cases']['delta']:+d} |")
        lines.append(f"| ✅ Passed | {stats['passed']['baseline']} "
                     f"| {stats['passed']['candidate']} "
                     f"| {stats['passed']['delta']:+d} |")
        lines.append(f"| ❌ Failed | {stats['failed']['baseline']} "
                     f"| {stats['failed']['candidate']} "
                     f"| {stats['failed']['delta']:+d} |")
        lines.append(f"| ⏭️ Skipped | {stats['skipped']['baseline']} "
                     f"| {stats['skipped']['candidate']} "
                     f"| {stats['skipped']['delta']:+d} |")
        lines.append(f"| ⚠ Errors | {stats['errors']['baseline']} "
                     f"| {stats['errors']['candidate']} "
                     f"| {stats['errors']['delta']:+d} |")

        # Changes Summary
        lines.append("\n### 🔄 Changes Summary")
        lines.append(f"- 🔴 **Regressions**: {len(report.regressions)}")
        lines.append(f"- 🟢 **Improvements**: {len(report.improvements)}")
        lines.append(f"- 🟡 **Warnings**: {len(report.warnings)}")
        lines.append(f"- ℹ️ **Info Changes**: {len(report.info_changes)}")

        # New/Removed Operators
        if report.new_operators:
            lines.append(f"\n### 🆕 New Operators ({len(report.new_operators)})")
            for op in report.new_operators[:10]:
                lines.append(f"- `{op}`")
            if len(report.new_operators) > 10:
                lines.append(f"- ... and {len(report.new_operators) - 10} more")

        if report.removed_operators:
            lines.append(f"\n### ❌ Removed Operators ({len(report.removed_operators)})")
            for op in report.removed_operators[:10]:
                lines.append(f"- `{op}`")
            if len(report.removed_operators) > 10:
                lines.append(f"- ... and {len(report.removed_operators) - 10} more")

        # Regressions (Critical)
        if report.regressions:
            lines.append(f"\n### 🔴 Critical Regressions ({len(report.regressions)})")
            lines.append("| Operator | Test Case | Baseline | Candidate | Repro |")
            lines.append("|----------|-----------|----------|-----------|-------|")
            for change in report.regressions[:20]:
                lines.append(f"| `{change.operator}` | `{change.test_case}` |"
                             f" {change.baseline_status} | {change.candidate_status} |"
                             f" {md_repro(change)} |")
            if len(report.regressions) > 20:
                lines.append("| ... | ... | ... | ... | ... |")
                lines.append(f"| **Total** | **{len(report.regressions)} regressions** | | | |")

        # Improvements
        if report.improvements:
            lines.append(f"\n### 🟢 Improvements ({len(report.improvements)})")
            lines.append("| Operator | Test Case | Baseline | Candidate | Repro |")
            lines.append("|----------|-----------|----------|-----------|-------|")
            for change in report.improvements[:20]:
                lines.append(f"| `{change.operator}` | `{change.test_case}` |"
                             f" {change.baseline_status} | {change.candidate_status} |"
                             f" {md_repro(change)} |")
            if len(report.improvements) > 20:
                lines.append("| ... | ... | ... | ... | ... |")
                lines.append(f"| **Total** | **{len(report.improvements)} improvements** | | | |")

        # Warnings
        if report.warnings:
            lines.append(f"\n### 🟡 Warnings ({len(report.warnings)})")
            lines.append("| Operator | Test Case | Change | Repro |")
            lines.append("|----------|-----------|--------|-------|")
            for change in report.warnings[:10]:
                label = CHANGE_LABELS.get(change.change_type, change.change_type.value)
                lines.append(f"| `{change.operator}` | `{change.test_case}` | {label} |"
                             f" {md_repro(change)} |")
            if len(report.warnings) > 10:
                lines.append("| ... | ... | ... | ... |")
                lines.append(f"| **Total** | **{len(report.warnings)} warnings** | | |")

        # Recommendation
        lines.append("\n### 📝 Recommendation")
        verdict = Verdict(report.summary["verdict"])
        lines.append(f"{VERDICT_EMOJI[verdict]} **{verdict.value}** - {VERDICT_ADVICE[verdict]}")

        return "\n".join(lines)

    @staticmethod
    def to_console(report: ComparisonReport) -> str:
        """Convert report to console-friendly text with colors"""
        try:
            import colorama

            colorama.init()
            has_color = True
        except ImportError:
            has_color = False

        lines = []

        # Header
        lines.append("=" * 80)
        lines.append("                    Test Comparison Report")
        lines.append("=" * 80)
        # Labels are only shown when they carry information beyond the default
        lines.append(f"Baseline{_label_suffix(report.baseline_label, 'Baseline')}: "
                     f"{report.baseline_path}")
        lines.append(f"Candidate{_label_suffix(report.candidate_label, 'Candidate')}: "
                     f"{report.candidate_path}")
        lines.append("")

        # Overall Statistics
        lines.append("📊 Overall Statistics")
        lines.append("─" * 80)
        lines.append(f"{'Metric':<20} {'Baseline':>12} {'Candidate':>12} {'Delta':>10}")
        lines.append("─" * 80)

        stats = report.statistics
        lines.append(f"{'Total Operators':<20} "
                     f"{stats['operators']['baseline']:>12} "
                     f"{stats['operators']['candidate']:>12} "
                     f"{stats['operators']['delta']:>+10}")
        lines.append(f"{'Total Test Cases':<20} "
                     f"{stats['test_cases']['baseline']:>12} "
                     f"{stats['test_cases']['candidate']:>12} "
                     f"{stats['test_cases']['delta']:>+10}")

        if has_color:

            def color_delta(delta):
                if delta > 0:
                    return f"\033[32m{delta:+d}\033[0m"
                elif delta < 0:
                    return f"\033[31m{delta:+d}\033[0m"
                return f"{delta:+d}"

        else:

            def color_delta(delta):
                return f"{delta:+d}"

        # Format passed with percentage
        baseline_total = stats["test_cases"]["baseline"]
        candidate_total = stats["test_cases"]["candidate"]

        if baseline_total > 0:
            baseline_pass_rate = (f"({stats['passed']['baseline'] * 100 / baseline_total:.1f}%)")
        else:
            baseline_pass_rate = "(0.0%)"

        if candidate_total > 0:
            candidate_pass_rate = (f"({stats['passed']['candidate'] * 100 / candidate_total:.1f}%)")
        else:
            candidate_pass_rate = "(0.0%)"

        lines.append(f"{'✅ Passed':<20} "
                     f"{stats['passed']['baseline']:>8} "
                     f"{baseline_pass_rate:>6} "
                     f"{stats['passed']['candidate']:>8} "
                     f"{candidate_pass_rate:>6} "
                     f"{color_delta(stats['passed']['delta']):>10}")
        lines.append(f"{'❌ Failed':<20} "
                     f"{stats['failed']['baseline']:>12} "
                     f"{stats['failed']['candidate']:>12} "
                     f"{color_delta(stats['failed']['delta']):>10}")
        lines.append(f"{'⏭ Skipped':<20} "
                     f"{stats['skipped']['baseline']:>12} "
                     f"{stats['skipped']['candidate']:>12} "
                     f"{color_delta(stats['skipped']['delta']):>10}")
        lines.append(f"{'⚠ Errors':<20} "
                     f"{stats['errors']['baseline']:>12} "
                     f"{stats['errors']['candidate']:>12} "
                     f"{color_delta(stats['errors']['delta']):>10}")
        lines.append("─" * 80)

        # Changes Summary
        lines.append("")
        lines.append("🔄 Changes Summary")
        lines.append("─" * 80)

        if has_color:

            def color_severity(count, emoji, color):
                if count > 0:
                    return f"{color}{emoji} {count}{colorama.Style.RESET_ALL}"
                return f"{emoji} {count}"

        else:

            def color_severity(count, emoji, color):
                return f"{emoji} {count}"

        lines.append(
            f"  {color_severity(len(report.regressions), '🔴', colorama.Fore.RED if has_color else '')} Regressions")
        lines.append(
            f"  {color_severity(len(report.improvements), '🟢', colorama.Fore.GREEN if has_color else '')} Improvements")
        lines.append(
            f"  {color_severity(len(report.warnings), '🟡', colorama.Fore.YELLOW if has_color else '')} Warnings")
        lines.append(f"  ℹ️ {len(report.info_changes)} Info Changes")

        # New/Removed Operators
        if report.new_operators:
            lines.append("")
            lines.append(f"🆕 New Operators ({len(report.new_operators)})")
            for op in report.new_operators[:5]:
                lines.append(f"  - {op}")
            if len(report.new_operators) > 5:
                lines.append(f"  ... and {len(report.new_operators) - 5} more")

        if report.removed_operators:
            lines.append("")
            lines.append(f"❌ Removed Operators ({len(report.removed_operators)})")
            for op in report.removed_operators[:5]:
                lines.append(f"  - {op}")
            if len(report.removed_operators) > 5:
                lines.append(f"  ... and {len(report.removed_operators) - 5} more")

        # Show changes - REGRESSIONS
        if report.regressions:
            lines.append("")
            if has_color:
                lines.append(f"{colorama.Fore.RED}🔴 Regressions ({len(report.regressions)}){colorama.Style.RESET_ALL}")
            else:
                lines.append(f"🔴 Regressions ({len(report.regressions)})")
            lines.append("─" * 80)
            for change in report.regressions[:10]:
                lines.append(f"  {change.operator}: {change.test_case}")
                lines.append(f"    {change.baseline_status} → {change.candidate_status}")
                if change.node_id:
                    lines.append(f"    {repro_command(change)}")
            if len(report.regressions) > 10:
                lines.append(f"  ... and {len(report.regressions) - 10} more")

        # Show changes - IMPROVEMENTS
        if report.improvements:
            lines.append("")
            if has_color:
                lines.append(
                    f"{colorama.Fore.GREEN}🟢 Improvements ({len(report.improvements)}){colorama.Style.RESET_ALL}")
            else:
                lines.append(f"🟢 Improvements ({len(report.improvements)})")
            lines.append("─" * 80)
            for change in report.improvements[:10]:
                lines.append(f"  {change.operator}: {change.test_case}")
                lines.append(f"    {change.baseline_status} → {change.candidate_status}")
                if change.node_id:
                    lines.append(f"    {repro_command(change)}")
            if len(report.improvements) > 10:
                lines.append(f"  ... and {len(report.improvements) - 10} more")

        # Show changes - WARNINGS (FIX: This section was missing proper display)
        if report.warnings:
            lines.append("")
            if has_color:
                lines.append(f"{colorama.Fore.YELLOW}🟡 Warnings ({len(report.warnings)}){colorama.Style.RESET_ALL}")
            else:
                lines.append(f"🟡 Warnings ({len(report.warnings)})")
            lines.append("─" * 80)
            for change in report.warnings[:10]:
                label = CHANGE_LABELS.get(change.change_type, change.change_type.value)
                lines.append(f"  {change.operator}: {change.test_case}")
                lines.append(f"    {change.baseline_status} → {change.candidate_status} ({label})")
                if change.node_id:
                    lines.append(f"    {repro_command(change)}")
            if len(report.warnings) > 10:
                lines.append(f"  ... and {len(report.warnings) - 10} more")

        # Show changes - INFO
        if report.info_changes:
            lines.append("")
            lines.append(f"ℹ️ Info Changes ({len(report.info_changes)})")
            lines.append("─" * 80)
            for change in report.info_changes[:10]:
                label = CHANGE_LABELS.get(change.change_type, change.change_type.value)
                lines.append(f"  {change.operator}: {change.test_case}")
                lines.append(f"    {change.baseline_status} → {change.candidate_status} ({label})")
                if change.node_id:
                    lines.append(f"    {repro_command(change)}")
            if len(report.info_changes) > 10:
                lines.append(f"  ... and {len(report.info_changes) - 10} more")

        # Recommendation
        lines.append("")
        lines.append("📝 Recommendation")
        lines.append("=" * 80)
        verdict = Verdict(report.summary["verdict"])
        headline = f"{VERDICT_EMOJI[verdict]} {verdict.value}"
        if has_color:
            verdict_color = {
                Verdict.REJECT: colorama.Fore.RED,
                Verdict.ACCEPT: colorama.Fore.GREEN,
            }[verdict]
            headline = f"{verdict_color}{headline}{colorama.Style.RESET_ALL}"
        lines.append(headline)
        lines.append(f"  {VERDICT_ADVICE[verdict]}")
        lines.append("=" * 80)

        return "\n".join(lines)


# ============================================================================
# Report Persistence
# ============================================================================

# Fixed artifact names: downstream consumers (CI reporting, dashboards) rely on
# a stable contract, so these are intentionally not configurable.
REPORT_BASENAME = "compare_report"

# Saveable formats, mapped to (file extension, renderer). The console format is
# deliberately not saveable: it carries ANSI escapes and is meant for terminals.
SAVE_FORMATS = {
    "json": ("json", ReportGenerator.to_json),
    "markdown": ("md", ReportGenerator.to_markdown),
}


def save_reports(report: ComparisonReport, save_dir: Path, formats: List[str]) -> bool:
    """Save the comparison report into save_dir, one file per format.

    Writes <save_dir>/compare_report.<ext>. Each file is written to a temporary
    path first and then moved into place, so a consumer never sees a
    half-written report.

    This function never raises: a failed save must not change the exit code of
    this script, which is used as the CI merge gate verdict.

    Returns True if all artifacts were saved.
    """
    try:
        save_dir.mkdir(parents=True, exist_ok=True)
        for fmt in formats:
            ext, render = SAVE_FORMATS[fmt]
            dest = save_dir / f"{REPORT_BASENAME}.{ext}"
            tmp = dest.with_name(dest.name + ".tmp")
            # Reports contain emoji (✅ 🔴 ⚠️), so the encoding must be explicit
            # rather than relying on the runner's locale.
            tmp.write_text(render(report), encoding="utf-8")
            tmp.replace(dest)
            print(f"[INFO] Saved {dest}")
        return True
    except Exception as e:
        print(f"[WARN] Failed to save reports to {save_dir}: {e}")
        return False


# ============================================================================
# Main Entry Point
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Compare two test result summary files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
The console report is always printed to stdout, so the comparison stays visible
in the terminal and in the CI log. Options below only affect what is saved.

Examples:
  # Default: save both compare_report.json and compare_report.md next to the
  # candidate summary (into candidate/ here)
  python compare_test_result.py --baseline baseline/summary.json \\
      --candidate candidate/summary.json

  # Save only one format
  python compare_test_result.py --baseline baseline/summary.json \\
      --candidate candidate/summary.json --save-format json

  # Save elsewhere, or not at all
  python compare_test_result.py --baseline baseline/summary.json \\
      --candidate candidate/summary.json --save-dir /path/to/reports
  python compare_test_result.py --baseline baseline/summary.json \\
      --candidate candidate/summary.json --no-save

  # Custom labels
  python compare_test_result.py --baseline baseline/summary.json \\
      --candidate candidate/summary.json \\
      --baseline-label "v1.0" --candidate-label "v1.1"
        """,
    )

    parser.add_argument("--baseline", required=True, type=Path, help="Path to baseline summary.json")
    parser.add_argument("--candidate", required=True, type=Path, help="Path to candidate summary.json")
    parser.add_argument(
        "--baseline-label",
        type=str,
        default="Baseline",
        help="Label for baseline (default: Baseline)",
    )
    parser.add_argument(
        "--candidate-label",
        type=str,
        default="Candidate",
        help="Label for candidate (default: Candidate)",
    )
    parser.add_argument(
        "--exit-code",
        action="store_true",
        help="Exit with non-zero code if regressions found",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help=(f"Directory to save {REPORT_BASENAME}.* "
              "(default: the directory holding the candidate summary)"),
    )
    parser.add_argument(
        "--save-format",
        choices=sorted(SAVE_FORMATS),
        action="append",
        default=None,
        metavar="FORMAT",
        help=("Format to save; repeatable. "
              f"Choices: {', '.join(sorted(SAVE_FORMATS))}. "
              "Does not affect the console report on stdout. "
              "(default: save all formats)"),
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save report files (overrides --save-dir/--save-format)",
    )

    args = parser.parse_args()

    # Validate input files
    if not args.baseline.exists():
        print(f"[ERROR] Baseline file not found: {args.baseline}")
        sys.exit(1)

    if not args.candidate.exists():
        print(f"[ERROR] Candidate file not found: {args.candidate}")
        sys.exit(1)

    # Compare
    comparator = TestComparator(args.baseline, args.candidate, args.baseline_label, args.candidate_label)

    if not comparator.load_summaries():
        print("[ERROR] Failed to load summaries")
        sys.exit(1)

    report = comparator.compare()

    # The console report is always printed, so the comparison is visible in the
    # terminal and in the CI log regardless of what gets saved.
    print(ReportGenerator.to_console(report))

    # Persist next to the candidate results by default, so both the PR test
    # flow and the baseline flow keep a copy in their own output dir without
    # the CI having to pass an extra path.
    if not args.no_save:
        save_reports(
            report,
            args.save_dir or args.candidate.parent,
            args.save_format or sorted(SAVE_FORMATS),
        )

    # Exit with error code if regressions found
    if args.exit_code and report.summary["has_critical_changes"]:
        sys.exit(1)
    else:
        sys.exit(0)


if __name__ == "__main__":
    main()
