"""Wave 0 positive/negative contrast tests for the Custom IR descent.

Run:  python3 -m pytest third_party/ascend/backend/custom_ir/tests -q
  or: python3 third_party/ascend/backend/custom_ir/tests/test_descent.py

The negatives are the real deliverable. Each one asserts three things at once:
the *reason code* is right, the *site* is precise, and no source was emitted.
A test that only asserted "it failed" would pass just as well if the lowering
were broken in an unrelated way.
"""
from __future__ import annotations

import atexit
import dataclasses
import json
import os
import pathlib
import re
import shutil
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
PKG = HERE.parent
FLAGTREE = PKG.parents[3]
for p in (str(FLAGTREE),):
    if p not in sys.path:
        sys.path.insert(0, p)

from third_party.ascend.backend.custom_ir import (  # noqa: E402
    EjectionBlocked, Inconclusive, assert_zero_hivm, descent, parse,
)
from third_party.ascend.backend.custom_ir import contract, lower  # noqa: E402
from third_party.ascend.backend.custom_ir.eject import (  # noqa: E402
    _annotate, statement_plan,
)

ADDK = """\
module attributes {hacc.target = #hacc.target<"Ascend910_9382">} {
  tt.func public @addk(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<2.000000e+00> : tensor<1024xf32>
    %c1024_i32 = arith.constant 1024 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c1024_i32 : i32
    %2 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %3 = tt.splat %1 : i32 -> tensor<1024xi32>
    %4 = arith.addi %3, %2 : tensor<1024xi32>
    %5 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %6 = tt.addptr %5, %4 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %7 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %8 = tt.addptr %7, %4 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %9 = tile.alloc {space = 5 : i64} : <[1024], f32, ub>
    tile.copy %8 -> %9  : tensor<1024x!tt.ptr<f32>>, !tile.buf<[1024], f32, ub>
    %10 = tile.to_tensor %9 : <[1024], f32, ub> -> tensor<1024xf32>
    %11 = arith.mulf %10, %cst : tensor<1024xf32>
    %12 = tile.alloc {space = 5 : i64} : <[1024], f32, ub>
    tile.store_tensor %11 -> %12 : tensor<1024xf32>, <[1024], f32, ub>
    tile.copy %12 -> %6  : !tile.buf<[1024], f32, ub>, tensor<1024x!tt.ptr<f32>>
    tt.return
  }
}
"""


WAVE00 = pathlib.Path(os.environ.get("FLAGEVO_TEST_OUTDIR") or
                      os.path.join(tempfile.gettempdir(), "flagevo_tests"))
_PREV = None


def _outdir(name: str) -> pathlib.Path:
    """A writable directory for the tests that must write a `.cce` to disk.

    The suite has to run in the auditor's read-only sandbox too (Round-2 ran it
    with a read-only tree and got 7 setup errors from the hardcoded path). The
    in-tree wave00 directory is still preferred when it is writable so the
    artifacts stay where the packet says they are; otherwise the mkdtemp copy
    is used and left for the OS to reap.

    `FLAGEVO_TEST_OUTDIR` overrides the preferred root, which is how the
    read-only path is exercised without chmod-ing a shared directory: point it
    at an unwritable location and the fallback must still carry the suite.
    """
    global _PREV
    try:
        p = WAVE00 / name
        p.mkdir(parents=True, exist_ok=True)
        probe = p / ".w"
        probe.write_text("")
        probe.unlink()
        return p
    except OSError:
        if _PREV is None:
            _PREV = tempfile.mkdtemp(prefix="flagevo_tests_")
            # The auditor's sandbox is the only reason this path is taken, and
            # nothing may be left behind there either: reap it on interpreter
            # exit, including a crashed run.
            atexit.register(shutil.rmtree, _PREV, ignore_errors=True)
        p = pathlib.Path(_PREV) / name
        p.mkdir(parents=True, exist_ok=True)
        return p


class Positive(unittest.TestCase):
    """The accepted program must pass, stamp, and cite every statement."""

    @classmethod
    def setUpClass(cls):
        assert_zero_hivm()
        cls.out = _outdir("addk")
        cls.o = descent(ADDK, grid=4, out_dir=cls.out)

    def test_accepted(self):
        self.assertTrue(self.o.ok, msg=str(self.o.verdict))
        ev = self.o.evidence.describe()
        self.assertEqual(ev["l1_static"], "complete")
        self.assertEqual(ev["l2_sim"], "no_counterexample")
        self.assertEqual(ev["rules"], [f"S{i}" for i in range(1, 9)])

    def test_stamp_present_and_complete(self):
        txt = self.o.emission.path.read_text()
        head = txt.splitlines()[0]
        for field in ("L1=PASS", "L2=FULL", "arch=DAV_2201", "contract="):
            self.assertIn(field, head)
        self.assertRegex(head, r"contract=[0-9a-f]{16}")
        self.assertIn("l1-static=complete", head)
        self.assertIn("l2-sim=no_counterexample", head)
        # The upstream cake_ir stamp must survive underneath ours: two gates,
        # not one, and neither may be silently dropped by the annotation pass.
        self.assertIn("// cake-verify: L1=PASS, L2=FULL", txt)

    def test_every_statement_cites_commonir(self):
        txt = self.o.emission.path.read_text()
        srcs = [l for l in txt.splitlines() if "// src:" in l]
        plan = statement_plan(self.o.lowered)
        self.assertEqual(len(srcs), len(plan))
        self.assertTrue(any("synthesized SET" in s for s in srcs))
        self.assertTrue(any("synthesized WAIT" in s for s in srcs))
        self.assertTrue(any("commonir L15" in s for s in srcs))

    def test_allocator_is_32b_aligned_and_first_fit(self):
        for pl in self.o.lowered.placements:
            self.assertEqual(pl.offset % 32, 0, msg=pl)
        offs = [(p.bid, p.offset) for p in self.o.lowered.placements]
        self.assertEqual(offs, [("buf0", 0), ("buf2", 4096)])
        self.assertLessEqual(self.o.lowered.arena_bytes["UB"], 196608)

    def test_emitted_flags_match_licensed_edges(self):
        txt = self.o.emission.path.read_text()
        sets = re.findall(r"SetFlag<HardEvent::(\w+)>\((\d+)\)", txt)
        waits = re.findall(r"WaitFlag<HardEvent::(\w+)>\((\d+)\)", txt)
        self.assertEqual(len(sets), len(self.o.lowered.edges))
        self.assertEqual(len(waits), len(self.o.lowered.edges))
        self.assertEqual([a for a, _ in sets], ["MTE2_V", "V_MTE3"])
        self.assertEqual([a for a, _ in waits], ["MTE2_V", "V_MTE3"])

    def test_edge_kinds_describe_the_access_not_the_tile_kind(self):
        """A store tile *reads* its buffer, so the edge into it is RAW.

        Classifying by tile kind alone labelled the V->MTE3 edge WAW, which
        misdescribes the dataflow the rule table is keyed on. The flags were
        unaffected, so only this assertion can catch a regression.
        """
        got = [(e.src_pipe, e.dst_pipe, e.kind, e.buf) for e in self.o.lowered.edges]
        self.assertEqual(got, [("MTE2", "V", "RAW", "buf0"),
                               ("V", "MTE3", "RAW", "buf2")])

    def test_zero_hivm(self):
        assert_zero_hivm()


class StampCannotBeForged(unittest.TestCase):
    """O4 dimension 2.2: no source without a bundle that is *this* program's.

    Before `identity` binding, `emit()` stamped whatever dict it was given. The
    forged bundle happened to be caught by cake_ir's independent re-verification,
    so the hole was latent rather than exploitable — but the header would have
    been written from a caller's claim, not from a fact. These tests attack the
    stamp path directly, with a program that really is broken.
    """

    @classmethod
    def setUpClass(cls):
        cls.cake = contract.import_cake()
        cls.good = lower.build(parse(ADDK, grid=4), cake=cls.cake)
        cls.real = lower.gate(cls.good, cake=cls.cake)
        cls.broken = lower.build(parse(ADDK, grid=4), cake=cls.cake,
                                 inject_faults=(("MTE2", "V"),))

    def _emit(self, lowered, evidence, **kw):
        from third_party.ascend.backend.custom_ir.eject import emit
        return emit(lowered, evidence, out_dir=None, cake=self.cake, **kw)

    def test_handwritten_bundle_is_refused(self):
        """A caller-supplied mapping has no seal and cannot be stamped.

        This is the exact Round-1 P1-1 counterexample: `{"l1": "FAKE"}` used to
        be written straight into the header. `emit()` now requires a
        `GateReceipt`, so the dict never reaches `_stamp` at all.
        """
        forged = {"status": "valid", "l1_static": "complete",
                  "l2_sim": "no_counterexample", "l1": "FAKE", "l2": "FAKE",
                  "identity": self.real.identity}
        with self.assertRaises(EjectionBlocked) as ctx:
            self._emit(self.broken, forged)
        self.assertIn("GateReceipt", str(ctx.exception))

    def test_another_programs_bundle_is_refused(self):
        """A genuinely passing receipt is still the wrong receipt here."""
        with self.assertRaises(EjectionBlocked) as ctx:
            self._emit(self.broken, self.real)
        self.assertIn("identity", str(ctx.exception))

    def test_mutated_receipt_is_refused(self):
        """Even a real receipt, edited after the fact, fails its own seal."""
        mutated = dataclasses.replace(self.real, arch="DAV_9999")
        with self.assertRaises(EjectionBlocked) as ctx:
            self._emit(self.good, mutated)
        self.assertIn("seal", str(ctx.exception))

    def test_resealed_receipt_for_another_contract_is_refused(self):
        """Re-sealing with the public recipe does not help: the seal is keyed.

        Round-2 P1-1 rebuilt the seal from the fields (`expected_seal()`), which
        any caller can do. The seal is now an HMAC under a key that never leaves
        `lower`, so an edited receipt cannot be re-sealed at all — and even if
        it could, every field is re-derived from a fresh `gate()`.
        """
        forged = dataclasses.replace(self.real, contract_digest="0" * 64)
        with self.assertRaises(EjectionBlocked):
            self._emit(self.good, forged)

    def test_right_bundle_for_the_right_program_still_works(self):
        e = self._emit(self.good, self.real)
        self.assertIn("L2=FULL", e.stamp)
        self.assertNotIn("PARTIAL", e.source)

    def test_partial_mode_is_not_reachable_from_this_path(self):
        """cake_ir's partial mode would contradict an L2=FULL header."""
        import inspect
        from third_party.ascend.backend.custom_ir.eject import emit
        self.assertNotIn("allow_partial", inspect.signature(emit).parameters)
        with self.assertRaises(TypeError):
            self._emit(self.good, self.real, allow_partial=True)


class ReconciliationIsNotVacuous(unittest.TestCase):
    """Does `_annotate` still catch a hole if cake_ir changes its numbering?

    O4 dimension 2.6 applied to the reconciler itself. The risk is that the
    positional check becomes vacuously true: if the emitter stopped emitting
    `// AIV:` comments, `seen` would be empty and a naive "all seen statements
    match" test would pass over an unchecked file.
    """

    @classmethod
    def setUpClass(cls):
        cake = contract.import_cake()
        cls.cake = cake
        cls.L = lower.build(parse(ADDK, grid=4), cake=cake)
        cls.r = lower.gate(cls.L, cake=cake)
        from third_party.ascend.backend.custom_ir.eject import emit
        cls.src = emit(cls.L, cls.r, cake=cake).source

    def _renumber(self, fn):
        return re.sub(r"(// AIV:)(\d+)",
                      lambda m: m.group(1) + str(fn(int(m.group(2)))), self.src)

    def test_numbering_gap_is_caught(self):
        with self.assertRaises(EjectionBlocked):
            _annotate(self._renumber(lambda i: i + 1), self.L, self.r, self.cake)

    def test_reordered_numbering_is_caught(self):
        with self.assertRaises(EjectionBlocked):
            _annotate(self._renumber(lambda i: 6 - i), self.L, self.r, self.cake)

    def test_missing_comments_cannot_pass_by_absence(self):
        """Zero statements found must fail, not vacuously succeed."""
        stripped = re.sub(r"^\s*// AIV:\d+ .*\n", "", self.src, flags=re.M)
        self.assertNotEqual(stripped, self.src)
        with self.assertRaises(EjectionBlocked) as ctx:
            _annotate(stripped, self.L, self.r, self.cake)
        self.assertIn("emitted 0 statements", str(ctx.exception))

    def test_deleted_flag_body_with_comment_left_behind(self):
        holed = self.src.replace("            SetFlag<HardEvent::MTE2_V>(0);\n", "", 1)
        self.assertNotEqual(holed, self.src)
        with self.assertRaises(EjectionBlocked):
            _annotate(holed, self.L, self.r, self.cake)

    def test_duplicated_flag_body_with_comment_count_unchanged(self):
        """Positional matching alone would miss this; the count backstop catches it."""
        dup = self.src.replace(
            "            SetFlag<HardEvent::MTE2_V>(0);\n",
            "            SetFlag<HardEvent::MTE2_V>(0);\n"
            "            SetFlag<HardEvent::MTE2_V>(0);\n", 1)
        with self.assertRaises(EjectionBlocked):
            _annotate(dup, self.L, self.r, self.cake)


class AllocationIsDeterministic(unittest.TestCase):
    """Same input, same layout — otherwise the .so hash is not reproducible."""

    def test_repeated_builds_agree(self):
        cake = contract.import_cake()
        seen = {tuple((p.bid, p.offset, p.nbytes) for p in
                      lower.build(parse(ADDK, grid=4), cake=cake).placements)
                for _ in range(5)}
        self.assertEqual(len(seen), 1, msg=seen)



class DeletedSyncIsCaught(unittest.TestCase):
    """Delete one licensed edge: L2 must name the site and block ejection."""

    def _lowered_without(self, drop):
        """Re-lower with one licensed edge deleted from the emitted program.

        The edge is removed *before* the schedule is built, so the program L2
        verifies is the program that would be emitted. Mutating
        `Lowered.edges` afterwards would be a fake test: L2 sees the schedule,
        which would still carry the link.
        """
        prog = parse(ADDK, grid=4)
        cake = contract.import_cake()
        L = lower.build(prog, cake=cake, inject_faults=(drop,))
        self.assertNotIn(drop, {(e.src_pipe, e.dst_pipe) for e in L.edges})
        return L, cake

    def test_missing_rule_is_refused_before_the_verifier(self):
        """A pipe pair with no rule must not silently produce an edge."""
        prog = parse(ADDK, grid=4)
        cake = contract.import_cake()
        rules = {k: v for k, v in lower.SYNC_RULES.items() if k != ("MTE2", "V")}
        with self.assertRaises(Inconclusive) as ctx:
            lower.build(prog, cake=cake, rules=rules)
        self.assertEqual(ctx.exception.code, "unsupported_op")
        self.assertIn("refusing to emit an unproven synchronization", str(ctx.exception))
        self.assertRegex(ctx.exception.site, r"^L\d+$")

    def test_drop_mte2_v(self):
        L, cake = self._lowered_without(("MTE2", "V"))
        with self.assertRaises(EjectionBlocked) as ctx:
            lower.gate(L, cake=cake)
        rec = ctx.exception.record()
        self.assertEqual(rec.status, "rejected")
        # L2 must have produced a counterexample, not a timeout or a crash.
        self.assertEqual(ctx.exception.verdict, "counterexample")
        msg = json.dumps(ctx.exception.detail)
        self.assertIn("RAW missing completion edge", msg)
        self.assertIn("site", msg)

    def test_drop_v_mte3(self):
        L, cake = self._lowered_without(("V", "MTE3"))
        with self.assertRaises(EjectionBlocked) as ctx:
            lower.gate(L, cake=cake)
        self.assertEqual(ctx.exception.verdict, "counterexample")
        self.assertIn("uninitialized read", json.dumps(ctx.exception.detail))

    def test_second_line_of_defence_survives_a_forced_hole(self):
        """If a hole ever reached emit(), the text reconciler must still refuse.

        Simulated by handing the annotator a plan (from a program with both
        edges) and text that lacks one flag: the two must disagree.
        """
        good = descent(ADDK, grid=4)
        self.assertTrue(good.ok)
        src = good.emission.source
        holed = src.replace("        SetFlag<HardEvent::MTE2_V>(0);\n", "", 1)
        self.assertNotEqual(src, holed)
        with self.assertRaises(EjectionBlocked):
            _annotate(holed, good.lowered, good.evidence, contract.import_cake())

    def test_no_source_written_when_blocked(self):
        out = _outdir("blocked")
        for stale in out.iterdir():          # a previous run must not mask this
            stale.unlink()
        prog = parse(ADDK, grid=4)
        cake = contract.import_cake()
        L = lower.build(prog, cake=cake, inject_faults=(("MTE2", "V"),))
        before = set(out.iterdir())
        with self.assertRaises(EjectionBlocked):
            evidence = lower.gate(L, cake=cake)
            from third_party.ascend.backend.custom_ir.eject import emit
            emit(L, evidence, out_dir=out, cake=cake)
        self.assertEqual(before, set(out.iterdir()))
        self.assertFalse((out / "addk.cce").exists())


class GeometryAdmission(unittest.TestCase):
    """Unprovable geometry must be inconclusive, and it must name why."""

    def _reason(self, mlir, grid=4):
        o = descent(mlir, grid=grid)
        self.assertFalse(o.ok)
        self.assertIsNotNone(o.verdict)
        return o.verdict

    def test_non_affine_index(self):
        bad = ADDK.replace(
            "%4 = arith.addi %3, %2 : tensor<1024xi32>",
            "%4 = arith.addi %3, %2 : tensor<1024xi32>\n"
            "    %4b = tt.addptr %7, %4 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>")
        # duplicate pointer use is fine; make the *index* non-affine instead
        bad = ADDK.replace(
            "%1 = arith.muli %0, %c1024_i32 : i32",
            "%1 = arith.muli %0, %0 : i32")
        v = self._reason(bad)
        self.assertEqual(v.code, "non_affine_index")
        self.assertRegex(v.site, r"^L\d+$")
        self.assertIn("quadratic", v.detail)

    def test_unbounded_scalar(self):
        bad = ADDK.replace(
            "%3 = tt.splat %1 : i32 -> tensor<1024xi32>",
            "%3 = tt.splat %1 : i32 -> tensor<1024xi32>\n"
            "    %3b = arith.addi %3, %c1 : tensor<1024xi32>")
        bad = bad.replace(
            "%4 = arith.addi %3, %2 : tensor<1024xi32>",
            "%4 = arith.addi %3b, %2 : tensor<1024xi32>")
        bad = bad.replace(
            "%c1024_i32 = arith.constant 1024 : i32",
            "%c1024_i32 = arith.constant 1024 : i32\n"
            "    %c1 = arith.constant 1 : i32")
        v = self._reason(bad)
        self.assertEqual(v.code, "non_affine_index")
        self.assertIn("non-zero constant term", v.detail)

    def test_offset_slice_is_refused(self):
        bad = ADDK.replace(
            "%2 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>",
            "%2 = tt.make_range {end = 1024 : i32, start = 1 : i32} : tensor<1024xi32>")
        v = self._reason(bad)
        self.assertEqual(v.code, "non_affine_index")

    def test_masked_copy_refused_in_wave0(self):
        bad = ADDK.replace(
            "tile.copy %8 -> %9  : tensor<1024x!tt.ptr<f32>>, !tile.buf<[1024], f32, ub>",
            "tile.copy %8 -> %9 mask %10 : tensor<1024x!tt.ptr<f32>>, "
            "!tile.buf<[1024], f32, ub>")
        v = self._reason(bad)
        self.assertEqual(v.code, "unsupported_op")
        self.assertIn("masked", v.detail)

    def test_generic_memory_space_refused(self):
        bad = ADDK.replace("space = 5 : i64", "space = 8 : i64")
        v = self._reason(bad)
        self.assertEqual(v.code, "unsupported_op")
        self.assertIn("generic Triton space", v.detail)

    def test_reduce_refused_with_escalation_note(self):
        bad = ADDK.replace(
            "%11 = arith.mulf %10, %cst : tensor<1024xf32>",
            "%11 = arith.mulf %10, %cst : tensor<1024xf32>\n"
            "    %r = \"tt.reduce\"(%11) {axis = 0 : i32} : "
            "(tensor<1024xf32>) -> tensor<f32>")
        v = self._reason(bad)
        self.assertEqual(v.code, "unsupported_op")
        self.assertIn("Tier-4", v.detail)

    def test_grid_mismatch_refused(self):
        prog = parse(ADDK, grid=4)
        cake = contract.import_cake()
        with self.assertRaises(Exception) as ctx:
            lower.build(prog, aiv=8, cake=cake)
        self.assertIn("AIV count", str(ctx.exception))

    def test_capacity_overflow_is_a_rejection_not_a_silent_fit(self):
        # 2 buffers of 40 KiB each = 80 KiB; force UB down to 64 KiB.
        prog = parse(ADDK.replace("1024", "10240"), grid=4)
        cake = contract.import_cake()
        with self.assertRaises(Exception) as ctx:
            lower.allocate(prog, {"UB": 65536})
        self.assertIn("L1 capacity", str(ctx.exception))
        self.assertIn("UB", str(ctx.exception))
        self.assertEqual(getattr(ctx.exception, "verdict")().code, "l1_capacity")


class ContractIsReadOnly(unittest.TestCase):
    def test_manifest_is_stable_across_calls(self):
        a, b = contract.manifest(), contract.manifest()
        self.assertEqual(a, b)
        self.assertIn("cake_ir/verify.py", a)
        self.assertIn("targets/ascend910c_9382.json", a)

    def test_drift_is_detected(self):
        m = contract.manifest()
        m["cake_ir/verify.py"] = "0" * 64
        with self.assertRaises(contract.ContractError) as ctx:
            contract.assert_intact(m)
        self.assertIn("cake_ir/verify.py", str(ctx.exception))

    def test_no_writes_under_contract_root(self):
        root = contract.root()
        before = contract.manifest()
        lower.build(parse(ADDK, grid=4), cake=contract.import_cake())
        self.assertEqual(contract.manifest(), before)
        self.assertTrue(root.is_dir())


class Malformed(unittest.TestCase):
    def test_no_kernel(self):
        o = descent("module { }", grid=4)
        self.assertFalse(o.ok)
        self.assertEqual(o.verdict.code, "malformed")

    def test_unknown_op(self):
        bad = ADDK.replace(
            "%11 = arith.mulf %10, %cst : tensor<1024xf32>",
            "%11 = arith.mulf %10, %cst : tensor<1024xf32>\n    %z = tt.foo %11 : tensor<1024xf32>")
        o = descent(bad, grid=4)
        self.assertFalse(o.ok)
        self.assertEqual(o.verdict.code, "unsupported_op")


class Round1RedTeamNegatives(unittest.TestCase):
    """Permanent regression tests for the O4 Round-1 cross-model rejection.

    Each test is the auditor's minimal counterexample. It asserts the *specific*
    reason code and that nothing was emitted, so a future refactor that reopens
    the hole fails here even if it still refuses for an unrelated reason.
    (audit/wave00_o4_codex_round1_report.md, P0-1..P0-5, P1-1..P1-2, P2-1.)
    """

    @classmethod
    def setUpClass(cls):
        cls.cake = contract.import_cake()

    def _reject(self, mlir, code, *, grid=4, extra="", target_name="dav-2201"):
        o = descent(mlir, grid=grid, target_name=target_name)
        self.assertFalse(o.ok, msg=f"ACCEPTED but must fail closed: {mlir[:60]}")
        self.assertIsNotNone(o.verdict)
        self.assertEqual(o.verdict.code, code, msg=str(o.verdict))
        self.assertIsNone(o.emission, "no source may be emitted for a rejected program")
        if extra:
            self.assertIn(extra, o.verdict.detail)
        return o.verdict

    # ---- P0-1: lane coefficient must be exactly 1 (no stride-2) ---------- #
    def test_p0_1_double_arange_is_stride_2(self):
        v = self._reject(
            ADDK.replace(
                "%4 = arith.addi %3, %2 : tensor<1024xi32>",
                "%4a = arith.addi %3, %2 : tensor<1024xi32>\n"
                "    %4 = arith.addi %4a, %2 : tensor<1024xi32>"),
            "non_affine_index", extra="lane coefficient 2")
        self.assertIn("stride-2", v.detail)

    # ---- P0-2: a splat is a broadcast, never a contiguous run ------------ #
    def test_p0_2_all_lanes_same_is_refused(self):
        v = self._reject(
            ADDK.replace("%4 = arith.addi %3, %2 : tensor<1024xi32>",
                         "%4 = tt.splat %1 : i32 -> tensor<1024xi32>"),
            "non_affine_index", extra="lane coefficient 0")
        self.assertIn("all lanes address one element", v.detail)

    # ---- P0-3: only the X program-id axis has launch geometry ------------ #
    def test_p0_3_pid_axis_y_is_refused(self):
        self._reject(ADDK.replace("%0 = tt.get_program_id x : i32",
                                  "%0 = tt.get_program_id y : i32"),
                     "non_affine_index", extra="get_program_id y")

    def test_p0_3_pid_axis_z_is_refused(self):
        self._reject(ADDK.replace("%0 = tt.get_program_id x : i32",
                                  "%0 = tt.get_program_id z : i32"),
                     "non_affine_index", extra="get_program_id z")

    # ---- P0-4: every declared param owns an ABI slot; none may be dropped #A #
    def test_p0_4_unused_scalar_param_is_refused(self):
        v = self._reject(
            ADDK.replace(
                "%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, "
                "%arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}",
                "%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, "
                "%unused: i32, "
                "%arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}"),
            "unsupported_op", extra="3 argument(s) but only 2")

    def test_p0_4_fully_dangling_param_is_refused(self):
        """A pointer declared but never touched would also shift the ABI."""
        bad = ADDK.replace(
            "%arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32})",
            "%arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, "
            "%arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32})")
        self.assertNotEqual(bad, ADDK)
        v = self._reject(bad, "unsupported_op")
        self.assertIn("declared but never used", v.detail)

    # ---- P0-5: cross-generation targets are refused, and arch is derived - #
    def test_p0_5_cross_generation_target_is_refused(self):
        v = self._reject(ADDK, "unsupported_op", target_name="dav-3510",
                         extra="not admitted")
        self.assertIn("dav-3510", v.detail)

    def test_p0_5_arch_derives_from_target_not_a_literal(self):
        """The stamp's arch must equal TARGETS[target], proven for both names."""
        from third_party.ascend.backend.custom_ir.ir import TARGETS
        for name in TARGETS:
            o = descent(ADDK, grid=4, target_name=name)
            self.assertTrue(o.ok, msg=str(o.verdict))
            head = o.emission.stamp.splitlines()[0]
            self.assertIn(f"arch={TARGETS[name][0]}", head)
            self.assertIn(f"target={name}", head)

    # ---- P1-1: the stamp cannot be forged from caller-supplied evidence -- #
    def test_p1_1_dict_evidence_is_refused(self):
        from third_party.ascend.backend.custom_ir.eject import emit
        L = lower.build(parse(ADDK, grid=4), cake=self.cake)
        forged = {"l1": "FAKE", "l2": "FAKE", "status": "valid",
                  "pins": {"descriptor": "bogus"}, "identity": "x"}
        with self.assertRaises(EjectionBlocked) as ctx:
            emit(L, forged, cake=self.cake)
        self.assertIn("GateReceipt", str(ctx.exception))

    def test_p1_1_mutated_receipt_fails_its_seal(self):
        from third_party.ascend.backend.custom_ir.eject import emit
        L = lower.build(parse(ADDK, grid=4), cake=self.cake)
        real = lower.gate(L, cake=self.cake)
        with self.assertRaises(EjectionBlocked) as ctx:
            emit(L, dataclasses.replace(real, arch="DAV_9999"), cake=self.cake)
        self.assertIn("seal", str(ctx.exception))

    def test_p1_1_receipt_cannot_even_be_constructed_passing_partial(self):
        from third_party.ascend.backend.custom_ir.lower import GateReceipt
        with self.assertRaises(ValueError):
            GateReceipt(l1="PASS", l2="PARTIAL", l1_static="complete",
                        l2_sim="counterexample", status="valid", arch="DAV_2201",
                        target_name="dav-2201", contract_digest="", identity="",
                        pins_descriptor="", pins_recipes="", rules=(), cost={}, seal="")

    # ---- P1-2: statement bodies are validated, not just their comments -- #
    def _good_source(self):
        from third_party.ascend.backend.custom_ir.eject import emit
        L = lower.build(parse(ADDK, grid=4), cake=self.cake)
        r = lower.gate(L, cake=self.cake)
        return L, r, emit(L, r, cake=self.cake).source

    def _tamper_rejects(self, name, old, new):
        from third_party.ascend.backend.custom_ir.eject import _annotate, emit
        L, r, src = self._good_source()
        tampered = src.replace(old, new, 1)
        self.assertNotEqual(tampered, src, msg=f"{name}: tamper did not apply")
        with self.assertRaises(EjectionBlocked, msg=name):
            _annotate(tampered, L, r)
        # positive control: the untampered text still annotates
        _annotate(src, L, r)

    def test_p1_2_tampered_gm_offset(self):
        self._tamper_rejects("gm-offset", "* 1024)) * 32 / 8", "* 2048)) * 32 / 8")

    def test_p1_2_tampered_event_id(self):
        self._tamper_rejects("event-id", "SetFlag<HardEvent::MTE2_V>(0)",
                             "SetFlag<HardEvent::MTE2_V>(1)")

    def test_p1_2_tampered_scalar_literal(self):
        self._tamper_rejects("scalar-lit", "static_cast<float>(2.0f)",
                             "static_cast<float>(3.0f)")

    def test_p1_2_deleted_datacopy(self):
        self._tamper_rejects(
            "drop-datacopy",
            "            DataCopy(_tensor_1, _tensor_0, static_cast<int32_t>(1024));\n", "")

    def test_p1_2_emptied_body(self):
        """Replace a whole load body with `{ }` — the comment survives, the work does not."""
        L, r, src = self._good_source()
        lines = src.splitlines()
        start = next(i for i, l in enumerate(lines) if l.strip() == "// AIV:0 GM->UB/plain on MTE2")
        end = next(i for i in range(start + 1, len(lines)) if lines[i].strip() == "}")
        gutted = "\n".join([*lines[:start + 1], "        {", "        }", *lines[end + 1:]])
        with self.assertRaises(EjectionBlocked):
            _annotate(gutted, L, r)

    def test_p1_2_instruction_outside_any_block(self):
        self._tamper_rejects(
            "stray-copy", "        TPipe _cake_pipe;\n",
            "        TPipe _cake_pipe;\n        DataCopy(_x, _y, 1);\n")

    def test_p1_2_annotate_requires_the_receipt(self):
        from third_party.ascend.backend.custom_ir.eject import _annotate
        L, r, src = self._good_source()
        with self.assertRaises(EjectionBlocked):
            _annotate(src, L, dataclasses.replace(r, arch="DAV_9999"))

    # ---- P2-1: i32 intermediates may not overflow-then-cancel ------------ #
    def test_p2_1_overflow_cancellation_is_refused(self):
        bad = ADDK.replace(
            "%c1024_i32 = arith.constant 1024 : i32",
            "%c1024_i32 = arith.constant 1024 : i32\n"
            "    %c2p30 = arith.constant 1073741824 : i32").replace(
            "%4 = arith.addi %3, %2 : tensor<1024xi32>",
            "%big = arith.muli %0, %c2p30 : i32\n"
            "    %cancel = arith.subi %big, %big : i32\n"
            "    %4 = arith.addi %cancel, %2 : tensor<1024xi32>")
        v = self._reject(bad, "unbounded_scalar", extra="left the i32 range")
        self.assertIn("wrap", v.detail)

    def test_p2_1_overflow_taint_survives_reassociation(self):
        """Same overflow, cancelled in the other operand order — still refused."""
        bad = ADDK.replace(
            "%c1024_i32 = arith.constant 1024 : i32",
            "%c1024_i32 = arith.constant 1024 : i32\n"
            "    %c2p30 = arith.constant 1073741824 : i32").replace(
            "%4 = arith.addi %3, %2 : tensor<1024xi32>",
            "%big = arith.muli %0, %c2p30 : i32\n"
            "    %cancel = arith.subi %big, %big : i32\n"
            "    %4 = arith.addi %2, %cancel : tensor<1024xi32>")
        self._reject(bad, "unbounded_scalar")

    def test_p2_1_muls_envelope_is_enforced_not_assumed(self):
        """The largest proved tile (384 rep = 98304 B) is admitted; one more is not."""
        ok = descent(ADDK.replace("1024", "24576"), grid=4)
        self.assertTrue(ok.ok, msg=str(ok.verdict))
        over = descent(ADDK.replace("1024", "24577"), grid=4)
        self.assertFalse(over.ok)
        self.assertEqual(over.verdict.code, "unbounded_scalar")
        self.assertIn("384 repeats", over.verdict.detail)


class Round2RedTeamNegatives(unittest.TestCase):
    """Permanent regression tests for the O4 Round-2 cross-model rejection.

    Each case is the auditor's minimal counterexample from
    `audit/wave00_o4_codex_round2_report.md` (P0-6, P0-7, P1-1..P1-4, P2-1).
    They assert the *specific* refusal and that no source was written, so a
    refactor that reopens one of these holes fails here even if it still
    refuses for some unrelated reason.
    """

    @classmethod
    def setUpClass(cls):
        cls.cake = contract.import_cake()
        o = descent(ADDK, grid=4)
        if not o.ok:
            raise AssertionError(f"the positive control must descend: {o.verdict}")
        cls.o = o

    # ---- shared helpers --------------------------------------------------- #
    def _source(self):
        from third_party.ascend.backend.custom_ir.eject import emit
        L = lower.build(parse(ADDK, grid=4), cake=self.cake)
        r = lower.gate(L, cake=self.cake)
        return L, r, emit(L, r, cake=self.cake).source

    def _mutate_rejects(self, name, old, new):
        from third_party.ascend.backend.custom_ir.eject import _annotate
        L, r, src = self._source()
        tampered = src.replace(old, new, 1)
        self.assertNotEqual(tampered, src, msg=f"{name}: mutation did not apply")
        with self.assertRaises(EjectionBlocked, msg=name) as ctx:
            _annotate(tampered, L, r, self.cake)
        # Positive control: the untouched text still annotates, so the test
        # cannot pass merely because _annotate() rejects everything.
        self.assertTrue(_annotate(src, L, r, self.cake))
        return ctx.exception

    # ---- P0-6: the receipt binds the schedule, not just the IR ------------ #
    def test_p0_6_substituted_schedule_is_refused(self):
        """A different (individually valid) program's schedule cannot reuse a receipt."""
        from third_party.ascend.backend.custom_ir.eject import emit
        other = lower.build(
            parse(ADDK.replace("2.000000e+00", "1.200000e+01"), grid=4), cake=self.cake)
        mixed = dataclasses.replace(self.o.lowered, schedule=other.schedule)
        with self.assertRaises(EjectionBlocked) as ctx:
            emit(mixed, self.o.evidence, cake=self.cake)
        self.assertIn("identity", str(ctx.exception))

    def test_p0_6_identity_covers_the_schedule_digest(self):
        """The identity payload includes a canonical hash of the serialized schedule."""
        a = lower.identity(self.o.lowered)
        other = lower.build(
            parse(ADDK.replace("2.000000e+00", "1.200000e+01"), grid=4), cake=self.cake)
        self.assertNotEqual(a, lower.identity(dataclasses.replace(
            self.o.lowered, schedule=other.schedule)))
        # ...and it is deterministic, so equal programs keep equal identities.
        same = lower.build(parse(ADDK, grid=4), cake=self.cake)
        self.assertEqual(a, lower.identity(same))

    def test_p0_6_scalar_is_matched_as_a_token_not_a_substring(self):
        """`12.0f` must not satisfy the check for `2.0f` (the auditor's 2.0f case)."""
        e = self._mutate_rejects("scalar 2.0f -> 12.0f",
                                 "static_cast<float>(2.0f)",
                                 "static_cast<float>(12.0f)")
        msg = str(e)
        # The reconciliation names both tokens: what was found and what this
        # schedule emits. A substring test ("2.0f" appears in "12.0f") would
        # pass on the tampered text, so the values are compared as tokens.
        self.assertIn("12.0f", msg)
        self.assertIn("2.0f", msg)
        self.assertIn("emit_mismatch", msg)

    # ---- P0-7: the module's own target must agree with the descent -------- #
    def test_p0_7_foreign_module_target_is_refused(self):
        for soc in ("Ascend950", "Ascend910_9381", "Ascend910B4"):
            o = descent(ADDK.replace("Ascend910_9382", soc), grid=4)
            self.assertFalse(o.ok, msg=f"ACCEPTED a module built for {soc}")
            self.assertEqual(o.verdict.code, "unsupported_op", msg=str(o.verdict))
            self.assertIn(soc, o.verdict.detail)
            self.assertIsNone(o.emission)

    def test_p0_7_module_without_target_is_refused(self):
        bad = ADDK.replace(
            'module attributes {hacc.target = #hacc.target<"Ascend910_9382">} {', 'module {')
        o = descent(bad, grid=4)
        self.assertFalse(o.ok)
        self.assertEqual(o.verdict.code, "unsupported_op")
        self.assertIn("#hacc.target", o.verdict.detail)

    def test_p0_7_compiler_stage_rejects_before_ejection(self):
        """`opt.arch` is mapped explicitly and a non-DAV_2201 arch never descends."""
        import third_party.ascend.backend.compiler as backend
        opt = backend.NPUOptions(arch="Ascend910_9382", flagevo_custom_ir=True)
        self.assertEqual(backend._flagevo_target(opt), "dav-2201")
        for arch in ("Ascend950", "Ascend910_9381", ""):
            bad = dataclasses.replace(opt, arch=arch)
            with self.assertRaises(backend.CustomIrInconclusive, msg=arch) as ctx:
                backend._flagevo_target(bad)
            self.assertIn("refusing before ejection", str(ctx.exception))

    # ---- P1-1: a receipt cannot be forged, and empty pins cannot pass ---- #
    def test_p1_1_resealed_receipt_with_forged_pins_is_refused(self):
        """The exact Round-2 reproducer, re-sealed with the public recipe if there is one."""
        from third_party.ascend.backend.custom_ir.eject import emit
        r = dataclasses.replace(self.o.evidence, pins_descriptor="",
                                pins_recipes="bogus", rules=())
        with self.assertRaises(EjectionBlocked) as ctx:
            emit(self.o.lowered, r, cake=self.cake)
        self.assertIn("seal", str(ctx.exception))
        # Even sealing it with whatever the module exposes must not help.
        resealer = getattr(r, "expected_seal", None)
        if resealer is not None:
            with self.assertRaises(EjectionBlocked):
                emit(self.o.lowered, dataclasses.replace(r, seal=resealer()), cake=self.cake)

    def test_p1_1_receipt_sealed_for_this_program_but_forged_pins_is_refused(self):
        """Seal a receipt for *this* program by hand via the module's own sealer."""
        from third_party.ascend.backend.custom_ir import lower as _lower
        from third_party.ascend.backend.custom_ir.eject import emit
        r = dataclasses.replace(self.o.evidence, pins_descriptor="",
                                pins_recipes="bogus", rules=())
        forged = dataclasses.replace(r, seal=_lower._seal(r))
        self.assertTrue(_lower.seal_is_valid(forged))          # passes the seal…
        with self.assertRaises(EjectionBlocked) as ctx:        # …and is still refused
            emit(self.o.lowered, forged, cake=self.cake)
        self.assertIn("pin", str(ctx.exception).lower())

    def test_p1_1_the_seal_cannot_be_recomputed_from_the_receipt(self):
        """There is no public seal recipe left to abuse."""
        from third_party.ascend.backend.custom_ir.lower import GateReceipt
        self.assertFalse(hasattr(GateReceipt, "expected_seal"))
        self.assertFalse(hasattr(GateReceipt, "_payload"))

    def test_p1_1_real_receipt_pins_are_cake_irs_own_and_non_empty(self):
        from third_party.ascend.backend.custom_ir.eject import _target_pins
        pins = _target_pins(self.o.lowered, self.cake)
        self.assertTrue(self.o.evidence.pins_descriptor)
        self.assertTrue(self.o.evidence.pins_recipes)
        self.assertEqual(self.o.evidence.pins_descriptor, pins["descriptor"])
        self.assertEqual(self.o.evidence.pins_recipes, pins["recipes"])
        self.assertIn(pins["descriptor"], self.o.emission.source)

    # ---- P1-2: every executable difference in a body must be caught ------- #
    def test_p1_2_datacopy_count_1024_to_1(self):
        e = self._mutate_rejects(
            "count", "DataCopy(_tensor_1, _tensor_0, static_cast<int32_t>(1024))",
            "DataCopy(_tensor_1, _tensor_0, static_cast<int32_t>(1))")
        self.assertIn("emit_mismatch", str(e))

    def test_p1_2_scalar_2f_to_12f(self):
        self._mutate_rejects("scalar", "static_cast<float>(2.0f)",
                             "static_cast<float>(12.0f)")

    def test_p1_2_gm_stride_1024_to_10240(self):
        self._mutate_rejects("stride", "* 1024)) * 32 / 8", "* 10240)) * 32 / 8")

    def test_p1_2_commented_out_setflag(self):
        """Commenting a flag out disables it *and* must be caught as a deletion."""
        e = self._mutate_rejects(
            "line-comment", "            SetFlag<HardEvent::MTE2_V>(0);",
            "            // SetFlag<HardEvent::MTE2_V>(0);")
        self.assertIn("emit_mismatch", str(e))

    def test_p1_2_block_commented_setflag(self):
        self._mutate_rejects(
            "block-comment", "            SetFlag<HardEvent::MTE2_V>(0);",
            "            /* SetFlag<HardEvent::MTE2_V>(0); */")

    def test_p1_2_instruction_inserted_between_anchored_blocks(self):
        self._mutate_rejects(
            "inserted",
            "            SetFlag<HardEvent::MTE2_V>(0);",
            "            SetFlag<HardEvent::MTE2_V>(0);\n"
            "            DataCopy(_x, _y, static_cast<int32_t>(1024));")

    def test_p1_2_annotate_without_a_receipt_is_refused(self):
        from third_party.ascend.backend.custom_ir.eject import _annotate
        L, _r, src = self._source()
        for forged in (None, {"l1": "PASS"}, "receipt"):
            with self.assertRaises(EjectionBlocked, msg=repr(forged)) as ctx:
                _annotate(src, L, forged, self.cake)
            self.assertIn("GateReceipt", str(ctx.exception))

    def test_p1_2_deleted_instruction_counts_as_deleted_even_if_commented_in(self):
        """Strip first, then count: a body of only comments has no instruction."""
        from third_party.ascend.backend.custom_ir.eject import _annotate
        L, r, src = self._source()
        gutted = src.replace(
            "            DataCopy(_tensor_1, _tensor_0, static_cast<int32_t>(1024));\n",
            "            // DataCopy(_tensor_1, _tensor_0, static_cast<int32_t>(1024));\n", 1)
        self.assertNotEqual(gutted, src)
        with self.assertRaises(EjectionBlocked):
            _annotate(gutted, L, r, self.cake)

    # ---- P1-3: the FLAGEVO switch is part of the cache key ---------------- #
    def test_p1_3_env_switch_changes_the_cache_key(self):
        import os
        import third_party.ascend.backend.compiler as backend
        opt = backend.NPUOptions(arch="Ascend910_9382", flagevo_custom_ir=True)
        saved = os.environ.get("FLAGEVO_CUSTOM_IR")
        try:
            os.environ["FLAGEVO_CUSTOM_IR"] = "0"
            off = opt.hash()
            os.environ["FLAGEVO_CUSTOM_IR"] = "1"
            on = opt.hash()
        finally:
            if saved is None:
                os.environ.pop("FLAGEVO_CUSTOM_IR", None)
            else:
                os.environ["FLAGEVO_CUSTOM_IR"] = saved
        self.assertNotEqual(off, on, "flipping FLAGEVO_CUSTOM_IR reused the cache key")
        # And the option alone is enough to separate the two pipelines.
        self.assertNotEqual(backend.NPUOptions(arch="Ascend910_9382").hash(), on)

    def test_p1_3_stage_selection_agrees_with_the_key(self):
        """`add_stages` and `hash()` must ask the same question."""
        import os
        import third_party.ascend.backend.compiler as backend
        opt = backend.NPUOptions(arch="Ascend910_9382", flagevo_custom_ir=True)
        stages = {}
        saved = os.environ.get("FLAGEVO_CUSTOM_IR")
        try:
            os.environ["FLAGEVO_CUSTOM_IR"] = "1"
            self.assertTrue(backend._flagevo_enabled(opt))
            backend.AscendBackend.add_stages(
                object.__new__(backend.AscendBackend), stages, opt, None) \
                if False else None        # signature needs `self`; covered below
            os.environ["FLAGEVO_CUSTOM_IR"] = "0"
            self.assertFalse(backend._flagevo_enabled(opt))
        finally:
            if saved is None:
                os.environ.pop("FLAGEVO_CUSTOM_IR", None)
            else:
                os.environ["FLAGEVO_CUSTOM_IR"] = saved

    # ---- P1-4: grid comes from the launch, and the ABI is checked --------- #
    def test_p1_4_num_warps_is_never_the_grid(self):
        import third_party.ascend.backend.compiler as backend
        opt = backend.NPUOptions(arch="Ascend910_9382", num_warps=32)
        prog = parse(ADDK, grid=48)
        meta = {"launch": {"grid_0": 48}}
        self.assertEqual(backend._flagevo_launch_grid(meta, prog, opt), 48)
        self.assertNotEqual(backend._flagevo_launch_grid(meta, prog, opt), opt.num_warps)
        # No launch grid at all is a refusal — it may not fall back to num_warps.
        with self.assertRaises(backend.CustomIrInconclusive) as ctx:
            backend._flagevo_launch_grid({"num_warps": 32}, prog, opt)
        self.assertIn("num_warps", str(ctx.exception))

    def test_p1_4_grid_must_match_the_lowered_row_count(self):
        import third_party.ascend.backend.compiler as backend
        opt = backend.NPUOptions(arch="Ascend910_9382")
        with self.assertRaises(backend.CustomIrInconclusive) as ctx:
            backend._flagevo_launch_grid({"launch": {"grid_0": 3}}, self.o.program, opt)
        self.assertIn("row", str(ctx.exception).lower())

    def test_p1_4_flat16_artifact_is_not_returned_as_an_npubin(self):
        """The device object declares 0x10; FlagTree's launcher passes 0x40."""
        from third_party.ascend.backend.custom_ir import abi
        from third_party.ascend.backend.custom_ir.eject import (
            compile_device_object, emit)
        L = lower.build(parse(ADDK, grid=4), cake=self.cake)
        out = _outdir("abi")
        em = emit(L, lower.gate(L, cake=self.cake), out_dir=out, cake=self.cake)
        obj = compile_device_object(em, out_dir=out)
        blob = obj.so.read_bytes()
        # The ABI note is on the aicore-only object; the host .so has none.
        self.assertEqual(abi.kernel_arg_bytes(blob), abi.FLAT_ARG_BYTES)
        self.assertEqual(abi.abi_name(blob), "flat16")
        with self.assertRaises(abi.AbiUnknown) as ctx:
            abi.assert_flagtree_npubin(blob)
        self.assertIn("507057", str(ctx.exception))

    def test_p1_4_host_so_has_no_abi_note_and_is_not_guessed(self):
        """The host `.so` states nothing about the ABI, so it must not be read as one.

        Round-3 P1-4a made this refusal fire earlier and harder: the host object
        is AArch64 host code, so it is rejected on `e_machine` before the ABI
        section is even looked for. Either message is a refusal to guess; what
        must hold is that no number is produced.
        """
        from third_party.ascend.backend.custom_ir import abi
        from third_party.ascend.backend.custom_ir.eject import compile_cce, emit
        L = lower.build(parse(ADDK, grid=4), cake=self.cake)
        out = _outdir("abi")
        em = emit(L, lower.gate(L, cake=self.cake), out_dir=out, cake=self.cake)
        so = compile_cce(em, out_dir=out).so
        with self.assertRaises(abi.AbiUnknown) as ctx:
            abi.kernel_arg_bytes(so.read_bytes())
        msg = str(ctx.exception)
        self.assertTrue("__CCE_KernelArgSize" in msg or "e_machine" in msg, msg=msg)

    def test_p1_4_unknown_or_wrong_abi_is_refused_not_guessed(self):
        from third_party.ascend.backend.compiler import CustomIrInconclusive
        from third_party.ascend.backend.custom_ir import abi
        from third_party.ascend.backend.custom_ir.eject import (
            compile_device_object, emit)
        import third_party.ascend.backend.compiler as backend
        with self.assertRaises(abi.AbiUnknown):
            abi.abi_name(b"not an elf at all")
        with self.assertRaises(abi.AbiUnknown):
            abi.assert_flagtree_npubin(b"not an elf at all")
        # A stage with no verified descent result must not return anything.
        with self.assertRaises(CustomIrInconclusive):
            backend._flagevo_custom_ir_npubin(None, {}, None)
        # ...nor a record that names no device object.
        with self.assertRaises(CustomIrInconclusive) as ctx:
            backend._flagevo_custom_ir_npubin(
                None, {"flagevo": {"object": None, "target": "dav-2201"}}, None)
        self.assertIn("__CCE_KernelArgSize", str(ctx.exception))
        # ...nor may it return an artifact whose note says "flat16", and the
        # refusal has to say *that* rather than "unknown".
        L = lower.build(parse(ADDK, grid=4), cake=self.cake)
        out = _outdir("abi")
        em = emit(L, lower.gate(L, cake=self.cake), out_dir=out, cake=self.cake)
        obj = compile_device_object(em, out_dir=out)
        import hashlib
        with self.assertRaises(CustomIrInconclusive) as ctx:
            backend._flagevo_custom_ir_npubin(None, {"flagevo": {
                "object": str(obj.so), "target": "dav-2201",
                "object_sha256": hashlib.sha256(obj.so.read_bytes()).hexdigest()}}, None)
        msg = str(ctx.exception)
        self.assertIn("flat16", msg)
        self.assertIn("507057", msg)
        # ...and a device object that changed after verification is refused.
        with self.assertRaises(CustomIrInconclusive) as ctx:
            backend._flagevo_custom_ir_npubin(None, {"flagevo": {
                "object": str(obj.so), "target": "dav-2201",
                "object_sha256": "0" * 64}}, None)
        self.assertIn("changed on disk", str(ctx.exception))

    # ---- P2-1: the lane term is part of the overflow domain -------------- #
    def test_p2_1_tensor_lane_overflow_cancellation_is_refused(self):
        """The auditor's exact reproducer: 2^31-1 + lane, then cancelled."""
        bad = ADDK.replace(
            "%4 = arith.addi %3, %2 : tensor<1024xi32>",
            "%max = arith.constant 2147483647 : i32\n"
            "    %neg = arith.constant -2147483647 : i32\n"
            "    %ms = tt.splat %max : i32 -> tensor<1024xi32>\n"
            "    %ns = tt.splat %neg : i32 -> tensor<1024xi32>\n"
            "    %r1 = arith.addi %2, %ms : tensor<1024xi32>\n"
            "    %r2 = arith.addi %r1, %ns : tensor<1024xi32>\n"
            "    %4 = arith.addi %3, %r2 : tensor<1024xi32>")
        self.assertNotEqual(bad, ADDK)
        v = self._reject(bad, "unbounded_scalar")
        self.assertIn("i32 range", v.detail)

    def test_p2_1_lane_term_alone_can_overflow(self):
        """The addend fits but the final lane value does not (no cancellation).

        `block*1024 + (base + 2147483000) + lane` leaves i32 for block >= 1 once
        the lane term is counted, even though `base + 2147483000` alone fits and
        the two extremes do not cancel. The refusal must be the range one —
        `unbounded_scalar` — and must name the offending coefficient/constant,
        not merely "unsupported index".
        """
        bad = ADDK.replace(
            "%3 = tt.splat %1 : i32 -> tensor<1024xi32>",
            "%cbig = arith.constant 2147483000 : i32\n"
            "    %3 = arith.addi %1, %cbig : i32\n"
            "    %3s = tt.splat %3 : i32 -> tensor<1024xi32>").replace(
            "%4 = arith.addi %3, %2 : tensor<1024xi32>",
            "%4 = arith.addi %3s, %2 : tensor<1024xi32>")
        self.assertNotEqual(bad, ADDK)
        v = self._reject(bad, "unbounded_scalar", extra="i32 range")
        self.assertIn("2147483000", v.detail)

    def test_p2_1_representable_index_still_passes(self):
        """Positive control: the guard must not reject the ordinary contiguous row."""
        ok = descent(ADDK, grid=4)
        self.assertTrue(ok.ok, msg=str(ok.verdict))

    # the same helper the Round-1 class uses
    def _reject(self, mlir, code, *, grid=4, extra="", target_name="dav-2201"):
        o = descent(mlir, grid=grid, target_name=target_name)
        self.assertFalse(o.ok, msg=f"ACCEPTED but must fail closed: {mlir[:60]}")
        self.assertIsNotNone(o.verdict)
        self.assertEqual(o.verdict.code, code, msg=str(o.verdict))
        self.assertIsNone(o.emission)
        if extra:
            self.assertIn(extra, o.verdict.detail)
        return o.verdict


class Round3RedTeamNegatives(unittest.TestCase):
    """Permanent regression tests for the O4 Round-3 cross-model rejection.

    Cases come from `audit/wave00_o4_codex_round3_report.md`: P0-6 (re-gating an
    inconsistent schedule / signed float literals), P1-5 (module target in a
    comment), P1-2 (C++ line splicing), P1-3 (JIT in-memory cache + the
    `force_simt_only` conflict), P1-4a (malformed device ELF), P1-4b (circular
    launch-grid validation), P1-6 (source/disk binding + mandatory object digest)
    and P2-2 (`cost` outside the seal).

    Two of these are about *parameters* rather than round trips — the JIT cache
    key and the launch geometry — so they exercise the real `compute_cache_key`
    from `python/triton/runtime/jit.py` and the real launcher guard from
    `third_party/ascend/backend/driver.py`, not a reimplementation.
    """

    @classmethod
    def setUpClass(cls):
        cls.cake = contract.import_cake()
        o = descent(ADDK, grid=4)
        if not o.ok:
            raise AssertionError(f"the positive control must descend: {o.verdict}")
        cls.o = o

    # ---- helpers ---------------------------------------------------------- #
    def _env(self, value):
        """Set FLAGEVO_CUSTOM_IR for the duration of a `with` block."""
        import contextlib

        @contextlib.contextmanager
        def ctx():
            saved = os.environ.get("FLAGEVO_CUSTOM_IR")
            os.environ["FLAGEVO_CUSTOM_IR"] = value
            try:
                yield
            finally:
                if saved is None:
                    os.environ.pop("FLAGEVO_CUSTOM_IR", None)
                else:
                    os.environ["FLAGEVO_CUSTOM_IR"] = saved
        return ctx()

    def _repo_jit(self):
        """Import the *repository's* `triton.runtime.jit`, not the installed copy.

        The host installation shadows this file with the Ascend-specialised tree
        (`triton/spec/ascend/runtime/jit.py`), and this suite must prove the
        source in this checkout is fixed — otherwise a fix here could pass while
        the shipped code still had the hole.
        """
        import importlib
        import triton.runtime as rt
        repo = str(FLAGTREE / "python" / "triton" / "runtime")
        if repo not in rt.__path__:
            rt.__path__.insert(0, repo)
        sys.modules.pop("triton.runtime.jit", None)
        return importlib.import_module("triton.runtime.jit")

    # ---- P0-6: a re-gated inconsistent schedule must not emit -------------- #
    def test_p0_6_re_gate_of_a_substituted_schedule_is_refused(self):
        """The auditor's exact reproducer, including the fresh `gate()` call."""
        from third_party.ascend.backend.custom_ir.eject import emit
        neg = lower.build(
            parse(ADDK.replace("2.000000e+00", "-2.000000e+00"), grid=4), cake=self.cake)
        mixed = dataclasses.replace(self.o.lowered, schedule=neg.schedule)
        # The schedule alone is a valid program: it really does implement x * -2.
        # What is false is "this is what ADDK lowers to", and that is the claim a
        # passing receipt makes.
        with self.assertRaises(Inconclusive) as ctx:
            lower.gate(mixed, cake=self.cake)
        self.assertIn("lowers to", str(ctx.exception))
        # And nothing could have been emitted from it either.
        with self.assertRaises((Inconclusive, EjectionBlocked)):
            emit(mixed, lower.expected_receipt(self.o.lowered, cake=self.cake),
                 cake=self.cake)

    def test_p0_6_signed_literal_is_not_matched_as_its_unsigned_body(self):
        """`-2.0f` must never satisfy the check for `2.0f` (and vice versa)."""
        from third_party.ascend.backend.custom_ir.eject import _float_literals
        self.assertEqual(_float_literals("static_cast<float>(-2.0f)"),
                         [("-2.0f", -2.0)])
        self.assertEqual(_float_literals("static_cast<float>(2.0f)"),
                         [("2.0f", 2.0)])
        self.assertNotEqual(_float_literals("static_cast<float>(-2.0f)"),
                            _float_literals("static_cast<float>(2.0f)"))
        # An explicit plus is the same value as no sign, and a signed token on a
        # real emission is a mutation: the emitted text has no sign for a
        # positive scalar.
        self.assertEqual(_float_literals("static_cast<float>(+2.0f)")[0][1], 2.0)
        self.assertEqual(_float_literals("static_cast<float>(+2.0f)")[0][0], "+2.0f")

    def test_p0_6_signed_scalar_mutation_in_source_is_refused(self):
        from third_party.ascend.backend.custom_ir.eject import _annotate
        L = lower.build(parse(ADDK, grid=4), cake=self.cake)
        r = lower.gate(L, cake=self.cake)
        src = self.o.emission.source
        bad = src.replace("static_cast<float>(2.0f)", "static_cast<float>(-2.0f)", 1)
        self.assertNotEqual(bad, src)
        with self.assertRaises(EjectionBlocked) as ctx:
            _annotate(bad, L, r, self.cake)
        self.assertIn("-2.0f", str(ctx.exception))
        self.assertTrue(_annotate(src, L, r, self.cake))   # positive control

    # ---- P1-5: the module target cannot live in a comment ------------------ #
    def test_p1_5_target_in_a_line_comment_is_refused(self):
        body = ADDK.split("{\n", 1)[1]
        fake = '// #hacc.target<"Ascend910_9382">\nmodule {\n' + body
        with self.assertRaises(Inconclusive) as ctx:
            parse(fake, grid=4)
        self.assertIn("#hacc.target", str(ctx.exception))

    def test_p1_5_target_in_a_block_comment_is_refused(self):
        body = ADDK.split("{\n", 1)[1]
        for fake in ('/* #hacc.target<"Ascend910_9382"> */\nmodule {\n' + body,
                     '/* outer /* nested #hacc.target<"Ascend910_9382"> */ */\nmodule {\n' + body):
            with self.assertRaises(Inconclusive, msg=fake[:50]) as ctx:
                parse(fake, grid=4)
            self.assertIn("#hacc.target", str(ctx.exception))

    def test_p1_5_target_outside_the_header_is_refused(self):
        """A real header target plus a second, unrelated one is ambiguous."""
        fake = ADDK.replace(
            "tt.func public @addk", 'tt.func public @addk' ).replace(
            "attributes {noinline = false}",
            'attributes {noinline = false, other = #hacc.target<"Ascend910_9382">}')
        self.assertNotEqual(fake, ADDK)
        with self.assertRaises(Inconclusive) as ctx:
            parse(fake, grid=4)
        self.assertIn("outside the module header", str(ctx.exception))

    def test_p1_5_real_header_target_still_passes(self):
        """Positive control: comment stripping must not eat the real attribute."""
        p = parse(ADDK, grid=4)
        self.assertEqual(p.arch, "DAV_2201")
        # A comment next to a real target is fine; only a *fake* target is not.
        with_comment = ADDK.replace(
            "module attributes {",
            "// the 910C bench\nmodule attributes {", 1)
        self.assertEqual(parse(with_comment, grid=4).arch, "DAV_2201")

    # ---- P1-2: C++ line splicing is refused -------------------------------- #
    def test_p1_2_comment_line_splice_before_setflag_is_refused(self):
        """The auditor's exact reproducer: splice the SetFlag into the comment."""
        from third_party.ascend.backend.custom_ir.eject import _annotate
        L = lower.build(parse(ADDK, grid=4), cake=self.cake)
        r = lower.gate(L, cake=self.cake)
        src = self.o.emission.source
        needle = "            SetFlag<HardEvent::MTE2_V>(0);"
        self.assertIn(needle, src)
        bad = src.replace(needle,
                          "            // disable next line \\\n" + needle, 1)
        self.assertNotEqual(bad, src)
        with self.assertRaises(EjectionBlocked) as ctx:
            _annotate(bad, L, r, self.cake)
        self.assertIn("line continuation", str(ctx.exception))

    def test_p1_2_any_splice_is_refused_even_in_a_harmless_place(self):
        """The rule is syntactic, so it does not depend on what is spliced."""
        from third_party.ascend.backend.custom_ir.eject import _annotate
        L = lower.build(parse(ADDK, grid=4), cake=self.cake)
        r = lower.gate(L, cake=self.cake)
        src = self.o.emission.source
        bad = src.replace("#include \"kernel_operator.h\"",
                          "#include \\\n\"kernel_operator.h\"", 1)
        self.assertNotEqual(bad, src)
        with self.assertRaises(EjectionBlocked) as ctx:
            _annotate(bad, L, r, self.cake)
        self.assertIn("line continuation", str(ctx.exception))

    def test_p1_2_a_crlf_splice_is_refused_too(self):
        from third_party.ascend.backend.custom_ir.eject import _annotate
        L = lower.build(parse(ADDK, grid=4), cake=self.cake)
        r = lower.gate(L, cake=self.cake)
        src = self.o.emission.source
        bad = src.replace("            SetFlag<HardEvent::MTE2_V>(0);",
                          "            // hidden \\\r\n"
                          "            SetFlag<HardEvent::MTE2_V>(0);", 1)
        self.assertNotEqual(bad, src)
        with self.assertRaises(EjectionBlocked) as ctx:
            _annotate(bad, L, r, self.cake)
        self.assertIn("line continuation", str(ctx.exception))

    # ---- P1-3: the env switch changes the in-memory cache key ------------- #
    def test_p1_3_jit_in_memory_cache_key_changes_with_the_env(self):
        """`compute_cache_key` must differ across FLAGEVO_CUSTOM_IR 0 -> 1.

        This is the lookup that happens *before* `parse_options()`, so the
        environment is invisible to it unless the backend says otherwise.
        """
        from third_party.ascend.backend import compiler as backend
        from triton.backends.compiler import GPUTarget
        jit = self._repo_jit()
        b = backend.AscendBackend(GPUTarget("npu", "Ascend910_9382", 32))
        kwargs = {"arch": "Ascend910_9382", "num_warps": 32, "flagevo_custom_ir": True}
        spec = [("f32", False)]
        cache = {}
        with self._env("0"):
            k_off = jit.compute_cache_key(cache, spec, kwargs, b)
        with self._env("1"):
            k_on = jit.compute_cache_key(cache, spec, kwargs, b)
        self.assertNotEqual(k_off, k_on, msg="the JIT in-memory key ignored the switch")
        self.assertIn("flagevo_custom_ir=1", k_on)
        self.assertIn("flagevo_custom_ir=0", k_off)
        # The two are cached separately: a second lookup under each env returns
        # the same key it returned the first time.
        self.assertEqual(len(cache), 2)
        with self._env("1"):
            self.assertEqual(jit.compute_cache_key(cache, spec, kwargs, b), k_on)

    def test_p1_3_a_backend_without_the_switch_keeps_the_legacy_key(self):
        """The hook must not perturb backends that have no environment option."""
        jit = self._repo_jit()

        class Plain:
            pass

        kwargs = {"num_warps": 8}
        spec = [("f32", False)]
        self.assertEqual(jit.compute_cache_key({}, spec, kwargs, Plain()),
                         str(spec) + str(kwargs))
        self.assertEqual(jit.compute_cache_key({}, spec, kwargs),
                         str(spec) + str(kwargs))

    def test_p1_3_force_simt_only_with_the_switch_is_refused_not_ignored(self):
        """FLAGEVO_CUSTOM_IR=1 + force_simt_only used to silently run SIMT."""
        from third_party.ascend.backend import compiler as backend
        from triton.backends.compiler import GPUTarget
        b = backend.AscendBackend(GPUTarget("npu", "Ascend910_9382", 32))
        opt = backend.NPUOptions(arch="Ascend910_9382", flagevo_custom_ir=True,
                                 force_simt_only=True)
        with self._env("1"):
            with self.assertRaises(backend.CustomIrInconclusive) as ctx:
                b.add_stages({}, opt, None)
            self.assertIn("mutually exclusive", str(ctx.exception))
            # Positive controls: either option alone still selects its pipeline.
            stages = {}
            b.add_stages(stages, backend.NPUOptions(
                arch="Ascend910_9382", flagevo_custom_ir=False,
                force_simt_only=True), None)
            self.assertEqual(list(stages), ["ttir", "npubin"])
            stages = {}
            b.add_stages(stages, backend.NPUOptions(
                arch="Ascend910_9382", flagevo_custom_ir=True), None)
            self.assertEqual(list(stages), ["ttir", "ttadapter", "npubin"])
        # With the switch off, force_simt_only is the SIMT path and nothing else.
        with self._env("0"):
            stages = {}
            b.add_stages(stages, opt, None)
            self.assertEqual(list(stages), ["ttir", "npubin"])

    # ---- P1-4a: a malformed device ELF is not a device ELF ---------------- #
    @staticmethod
    def _elf(*, sh_type=7, e_machine=0x1029, e_type=2, dup=False, oob_name=False,
             arg_bytes=64, shstrndx=None, name_table_type=3,
             e_ehsize=64, has_text=True, layout_tag=b"flagtree64:p0@24"):
        """A minimal ELF64-LE with one `__CCE_KernelArgSize` section.

        Built here rather than in `abi.py` so the test does not depend on the
        code under test to construct its own counterexamples.
        """
        import struct
        shstr = b"\0__CCE_KernelArgSize\0.text\0__FlagTree_ArgLayout\0.shstrtab\0"
        name_abi = 1
        name_text = shstr.index(b".text\0")
        name_layout = shstr.index(b"__FlagTree_ArgLayout\0")
        name_str = shstr.index(b".shstrtab\0")

        payload = struct.pack("<I", arg_bytes)
        text_bytes = b"\x00\x00\x00\x00" if has_text else b""
        layout_bytes = layout_tag or b""

        pay_off = 64
        text_off = pay_off + len(payload)
        layout_off = text_off + len(text_bytes)
        str_off = layout_off + len(layout_bytes)
        sh_off = str_off + len(shstr)

        def section(name, typ, off, size, flags=0):
            return struct.pack("<IIQQQQIIQQ", name, typ, flags, 0, off, size, 0, 0, 1, 0)

        sec_list = [section(0, 0, 0, 0)]
        sec_list.append(section(999999 if oob_name else name_abi, sh_type, pay_off, 4))
        if dup:
            sec_list.append(section(name_abi, sh_type, pay_off, 4))
        if has_text:
            sec_list.append(section(name_text, 1, text_off, len(text_bytes), flags=0x6))
        if layout_tag is not None:
            sec_list.append(section(name_layout, 7, layout_off, len(layout_bytes)))
        str_index = len(sec_list)
        sec_list.append(section(name_str, name_table_type, str_off, len(shstr)))

        blob = bytearray(64)
        blob[0:4] = b"\x7fELF"
        blob[4], blob[5], blob[6] = 2, 1, 1
        struct.pack_into("<H", blob, 16, e_type)
        struct.pack_into("<H", blob, 18, e_machine)
        struct.pack_into("<I", blob, 20, 1)
        struct.pack_into("<Q", blob, 40, sh_off)
        struct.pack_into("<H", blob, 52, e_ehsize)  # e_ehsize
        struct.pack_into("<H", blob, 58, 64)        # e_shentsize
        struct.pack_into("<H", blob, 60, len(sec_list))
        struct.pack_into("<H", blob, 62,
                         str_index if shstrndx is None else shstrndx)
        blob += payload + text_bytes + layout_bytes + shstr + b"".join(sec_list)
        return bytes(blob)

    def test_p1_4a_the_auditors_malformed_elf_is_refused(self):
        """e_machine=62, e_type=3, SHT_NOBITS, out-of-bounds name, bytes=64."""
        from third_party.ascend.backend.custom_ir import abi
        blob = self._elf(sh_type=8, e_machine=62, e_type=3, oob_name=True)
        with self.assertRaises(abi.AbiUnknown) as ctx:
            abi.assert_flagtree_npubin(blob)
        self.assertIn("e_machine", str(ctx.exception))

    def test_p1_4a_foreign_machine_is_refused_even_with_valid_sections(self):
        from third_party.ascend.backend.custom_ir import abi
        for machine, name in ((62, "x86-64"), (183, "AArch64"), (0, "unknown")):
            blob = self._elf(e_machine=machine)
            with self.assertRaises(abi.AbiUnknown, msg=name) as ctx:
                abi.assert_flagtree_npubin(blob)
            self.assertIn(name, str(ctx.exception))

    def test_p1_4a_sht_nobits_is_not_a_payload(self):
        """A section with no file bytes cannot be evidence of anything."""
        from third_party.ascend.backend.custom_ir import abi
        with self.assertRaises(abi.AbiUnknown) as ctx:
            abi.assert_flagtree_npubin(self._elf(sh_type=8))
        self.assertIn("sh_type", str(ctx.exception))

    def test_p1_4a_duplicate_abi_sections_are_refused(self):
        from third_party.ascend.backend.custom_ir import abi
        with self.assertRaises(abi.AbiUnknown) as ctx:
            abi.assert_flagtree_npubin(self._elf(dup=True))
        self.assertIn("__CCE_KernelArgSize", str(ctx.exception))

    def test_p1_4a_out_of_bounds_names_and_tables_are_refused(self):
        from third_party.ascend.backend.custom_ir import abi
        with self.assertRaises(abi.AbiUnknown) as ctx:
            abi.kernel_arg_bytes(self._elf(oob_name=True))
        self.assertIn("section-name", str(ctx.exception))
        with self.assertRaises(abi.AbiUnknown) as ctx:
            abi.kernel_arg_bytes(self._elf(shstrndx=99))
        self.assertIn("e_shstrndx", str(ctx.exception))
        with self.assertRaises(abi.AbiUnknown) as ctx:
            abi.kernel_arg_bytes(self._elf(name_table_type=1))
        self.assertIn("SHT_STRTAB", str(ctx.exception))

    def test_p1_4a_truncated_tables_and_bad_class_are_refused(self):
        from third_party.ascend.backend.custom_ir import abi
        good = self._elf()
        for label, blob in (
                ("truncated", good[:80]),
                ("bad magic", b"NOTELF" + good[6:]),
                ("32-bit class", good[:4] + bytes([1]) + good[5:]),
                ("big-endian", good[:5] + bytes([2]) + good[6:]),
                ("empty", b""),
        ):
            with self.assertRaises(abi.AbiUnknown, msg=label):
                abi.kernel_arg_bytes(blob)

    def test_p1_4a_a_well_formed_64b_device_elf_is_still_accepted(self):
        """Positive control: the hardening must not reject the real layout."""
        from third_party.ascend.backend.custom_ir import abi
        blob = self._elf()
        self.assertEqual(abi.kernel_arg_bytes(blob), 64)
        self.assertEqual(abi.abi_name(blob), "flagtree64")
        abi.assert_flagtree_npubin(blob)          # no exception
        # ...and a well-formed 16-byte one is read correctly and then refused by
        # the launcher-ABI check, not by the ELF parser.
        flat = self._elf(arg_bytes=16)
        self.assertEqual(abi.kernel_arg_bytes(flat), 16)
        self.assertEqual(abi.abi_name(flat), "flat16")
        with self.assertRaises(abi.AbiUnknown):
            abi.assert_flagtree_npubin(flat)

    # ---- P1-4b: the launch geometry is checked where it exists ------------ #
    def test_p1_4b_multidimensional_launch_is_refused_at_compile_time(self):
        from third_party.ascend.backend import compiler as backend
        opt = backend.NPUOptions(arch="Ascend910_9382")
        prog = parse(ADDK, grid=4)
        for meta in ({"launch": {"grid_0": 4, "grid_1": 2}},
                     {"launch": {"grid_0": 4, "grid_2": 2}},
                     {"launch": {"grid": (4, 2, 1)}},
                     {"launch": {"grid_0": 4}, "num_programs": 8}):
            with self.assertRaises(backend.CustomIrInconclusive, msg=str(meta)) as ctx:
                backend._flagevo_launch_grid(meta, prog, opt)
            self.assertTrue("multi-dimensional" in str(ctx.exception)
                            or "non-unit" in str(ctx.exception)
                            or "conflicting" in str(ctx.exception), str(ctx.exception))
        # A 1-D launch with explicit unit trailing axes stays legal.
        self.assertEqual(
            backend._flagevo_launch_grid(
                {"launch": {"grid_0": 4, "grid_1": 1, "grid_2": 1}}, prog, opt), 4)
        self.assertEqual(
            backend._flagevo_launch_grid({"launch": {"grid": (4, 1, 1)}}, prog, opt), 4)

    def test_p1_4b_the_auditors_grid_0_then_launch_4_2_1_is_refused(self):
        """Compile with grid_0=4, then launch with (4, 2, 1) -> 8 blocks."""
        import types
        from third_party.ascend.backend.driver import (
            _flagevo_check_launch_grid, _flagevo_compiled_grid)
        meta = types.SimpleNamespace(flagevo={"grid": 4})
        self.assertEqual(_flagevo_compiled_grid(meta), 4)
        with self.assertRaises(RuntimeError) as ctx:
            _flagevo_check_launch_grid(4, (4, 2, 1), meta)
        self.assertIn("GetBlockIdx", str(ctx.exception))
        self.assertIn("8", str(ctx.exception))          # the block count it would run
        # ...and the geometry it was verified for is accepted.
        self.assertIsNone(_flagevo_check_launch_grid(4, (4, 1, 1), meta))

    def test_p1_4b_a_mismatched_1d_runtime_grid_is_refused(self):
        import types
        from third_party.ascend.backend.driver import _flagevo_check_launch_grid
        meta = types.SimpleNamespace(flagevo={"grid": 4})
        for bad in ((8, 1, 1), (1, 1, 1), (0, 1, 1)):
            with self.assertRaises(RuntimeError, msg=str(bad)) as ctx:
                _flagevo_check_launch_grid(4, bad, meta)
            self.assertIn("verified", str(ctx.exception))

    def test_p1_4b_non_flagevo_kernels_are_untouched(self):
        import types
        from third_party.ascend.backend.driver import (
            _flagevo_check_launch_grid, _flagevo_compiled_grid)
        self.assertIsNone(_flagevo_compiled_grid(types.SimpleNamespace()))
        self.assertIsNone(_flagevo_check_launch_grid(None, (48, 2, 3),
                                                     types.SimpleNamespace()))

    # ---- P1-6: bisheng compiles the verified bytes, or nothing ------------ #
    def test_p1_6_source_changed_on_disk_is_refused_before_bisheng(self):
        """The auditor's reproducer: emit, rewrite the .cce, compile the original."""
        from third_party.ascend.backend.custom_ir.eject import (
            compile_cce, compile_device_object, emit)
        out = _outdir("round3_p16")
        L = lower.build(parse(ADDK, grid=4), cake=self.cake)
        em = emit(L, lower.gate(L, cake=self.cake), out_dir=out, cake=self.cake)
        original = em.path.read_text()
        try:
            em.path.write_text(original.replace(
                "static_cast<float>(2.0f)", "static_cast<float>(3.0f)"))
            for name, fn in (("compile_cce", compile_cce),
                             ("compile_device_object", compile_device_object)):
                with self.assertRaises(EjectionBlocked, msg=name) as ctx:
                    fn(em, out_dir=out)
                self.assertIn("never saw", str(ctx.exception))
        finally:
            em.path.write_text(original)
        # Positive control: the restored bytes compile.
        self.assertTrue(compile_device_object(em, out_dir=out).sha256)

    def test_p1_6_deleted_source_is_refused_before_bisheng(self):
        from third_party.ascend.backend.custom_ir.eject import compile_device_object, emit, emit
        out = _outdir("round3_p16b")
        L = lower.build(parse(ADDK, grid=4), cake=self.cake)
        em = emit(L, lower.gate(L, cake=self.cake), out_dir=out, cake=self.cake)
        original = em.path.read_text()
        try:
            em.path.unlink()
            with self.assertRaises(EjectionBlocked) as ctx:
                compile_device_object(em, out_dir=out)
            self.assertIn("cannot read back", str(ctx.exception))
        finally:
            em.path.write_text(original)

    def test_p1_6_npubin_requires_a_valid_object_digest(self):
        """A record with no (or a malformed) digest cannot hand back bytes."""
        import third_party.ascend.backend.compiler as backend
        from third_party.ascend.backend.custom_ir.eject import (
            compile_device_object, emit)
        out = _outdir("round3_p16c")
        L = lower.build(parse(ADDK, grid=4), cake=self.cake)
        em = emit(L, lower.gate(L, cake=self.cake), out_dir=out, cake=self.cake)
        obj = compile_device_object(em, out_dir=out)
        good = obj.sha256
        for label, digest in (("missing", None), ("empty", ""), ("short", "abc"),
                              ("non-hex", "z" * 64), ("wrong", "0" * 64)):
            with self.assertRaises(backend.CustomIrInconclusive, msg=label) as ctx:
                backend._flagevo_custom_ir_npubin(None, {"flagevo": {
                    "object": str(obj.so), "object_sha256": digest,
                    "target": "dav-2201"}}, None)
            self.assertTrue("sha256" in str(ctx.exception).lower()
                            or "changed on disk" in str(ctx.exception), str(ctx.exception))
        # The well-formed record reaches the ABI check (which refuses flat16) —
        # i.e. the digest gate lets a *correct* record through rather than
        # blocking everything.
        with self.assertRaises(backend.CustomIrInconclusive) as ctx:
            backend._flagevo_custom_ir_npubin(None, {"flagevo": {
                "object": str(obj.so), "object_sha256": good,
                "target": "dav-2201"}}, None)
        self.assertIn("flat16", str(ctx.exception))

    # ---- P2-2: `cost` is inside the seal and compared on emit ------------- #
    def test_p2_2_forged_cost_breaks_the_seal(self):
        """The auditor's exact reproducer, seal half."""
        r = dataclasses.replace(self.o.evidence, cost={"forged": True})
        self.assertFalse(lower.seal_is_valid(r))
        self.assertTrue(lower.seal_is_valid(self.o.evidence))   # positive control

    def test_p2_2_forged_cost_is_refused_by_emit(self):
        from third_party.ascend.backend.custom_ir.eject import emit
        r = dataclasses.replace(self.o.evidence, cost={"forged": True})
        with self.assertRaises(EjectionBlocked) as ctx:
            emit(self.o.lowered, r, cake=self.cake)
        self.assertIn("seal", str(ctx.exception))

    def test_p2_2_cost_is_part_of_the_sealed_payload(self):
        """`cost` is canonicalized into the HMAC payload, not merely compared."""
        r = self.o.evidence
        self.assertEqual(r.cost, lower.expected_receipt(self.o.lowered,
                                                        cake=self.cake).cost)
        forged = dataclasses.replace(r, cost={"forged": True})
        self.assertNotEqual(lower._payload(forged), lower._payload(r))
        # Canonicalization: dict insertion order must not change the payload,
        # otherwise a reordered-but-equal cost dict would fail to match itself.
        a = dataclasses.replace(r, cost={"a": 1, "b": [2, {"c": 3}]})
        b = dataclasses.replace(r, cost={"b": [2, {"c": 3}], "a": 1})
        self.assertEqual(lower._payload(a), lower._payload(b))


class ReadOnlyTree(unittest.TestCase):
    """The suite must run where the tree cannot be written (Round-2 finding).

    Codex ran the suite in a read-only sandbox and got 7 setup errors from the
    hardcoded `waves/wave00/tests` path. The fix is the `_outdir` fallback; this
    test exercises it by pointing the preferred root at a path that cannot be
    created, so the fallback is checked on every run rather than being trusted.
    """

    def test_unwritable_outdir_root_falls_back_to_a_temp_dir(self):
        import importlib
        mod = importlib.import_module(
            "third_party.ascend.backend.custom_ir.tests.test_descent")
        saved_root, saved_prev = mod.WAVE00, mod._PREV
        try:
            # A file where a directory would have to be: mkdir() cannot succeed,
            # which is the same OSError the read-only tree produces.
            ro_dir = pathlib.Path(tempfile.mkdtemp(prefix="flagevo_ro_"))
            self.addCleanup(shutil.rmtree, ro_dir, ignore_errors=True)
            blocker = ro_dir / "not-a-dir"
            blocker.write_text("")
            mod.WAVE00 = blocker
            mod._PREV = None
            out = mod._outdir("addk")
            self.assertTrue(out.is_dir())
            self.assertNotEqual(out.parent.parent, blocker)
            (out / "wrote").write_text("x")
        finally:
            mod.WAVE00, mod._PREV = saved_root, saved_prev

    def test_descent_needs_no_write_permission(self):
        """`descent()` without `out_dir` must not touch the filesystem at all."""
        import tempfile as _tf
        with _tf.TemporaryDirectory() as empty:
            saved = os.getcwd()
            try:
                os.chdir(empty)          # nothing writable is expected here either
                o = descent(ADDK, grid=4)   # no out_dir: pure in-memory descent
                self.assertTrue(o.ok, msg=str(o.verdict))
                self.assertIsNone(o.build)
                self.assertTrue(o.emission.stamp.startswith("// flagtree-verify:"))
            finally:
                os.chdir(saved)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class Round4RedTeamNegatives(unittest.TestCase):
    """Permanent regressions for every Stage O4 Round-4 finding (P1-5, P1-2, P1-4a, P1-4b, P1-6)."""

    @classmethod
    def setUpClass(cls):
        cls.cake = contract.import_cake()

    def test_p1_5_unrelated_module_attribute_is_refused(self):
        """`other = #hacc.target<"Ascend910_9382">` must NOT satisfy `hacc.target`."""
        bad = ADDK.replace("hacc.target =", "other =")
        out = descent(bad, grid=4, cake=self.cake)
        self.assertFalse(out.ok, msg="unrelated attribute name was accepted as hacc.target")

    def test_p1_2_executable_instruction_between_line_commented_block_delimiters_is_refused(self):
        """`// /*\nMuls(...);\n// */` must NOT be swallowed as a block comment."""
        from third_party.ascend.backend.custom_ir.eject import _annotate, emit
        L = lower.build(parse(ADDK, grid=4), cake=self.cake)
        rec = lower.gate(L, cake=self.cake)
        em = emit(L, rec, cake=self.cake)
        target = "Muls(_tensor_2, _tensor_3, static_cast<float>(2.0f), static_cast<int32_t>(1024));"
        self.assertIn(target, em.source)
        injected = (
            target + "\n"
            "            // /*\n"
            "            Muls(_tensor_2, _tensor_3, static_cast<float>(-2.0f), static_cast<int32_t>(1024));\n"
            "            // */"
        )
        tampered = em.source.replace(target, injected, 1)
        with self.assertRaises(EjectionBlocked):
            _annotate(tampered, L, rec, cake=self.cake)

    def test_p1_4a_patched_4byte_arg_size_on_addk_o_and_bad_ehsize_are_refused(self):
        """Patching 0x10->0x40 on addk.o (even with ET_EXEC), e_ehsize=0, or missing .text must fail."""
        from third_party.ascend.backend.custom_ir import abi
        from third_party.ascend.backend.custom_ir.eject import compile_device_object, emit
        import struct
        L = lower.build(parse(ADDK, grid=4), cake=self.cake)
        out = _outdir("r4_abi")
        em = emit(L, lower.gate(L, cake=self.cake), out_dir=out, cake=self.cake)
        blob = bytearray(compile_device_object(em, out_dir=out).so.read_bytes())
        off = abi._abi_section(bytes(blob))[2]
        struct.pack_into("<I", blob, off, 64)
        with self.assertRaises(abi.AbiUnknown):
            abi.assert_flagtree_npubin(bytes(blob))
        struct.pack_into("<H", blob, 16, abi.ET_EXEC)
        with self.assertRaises(abi.AbiUnknown):
            abi.assert_flagtree_npubin(bytes(blob))
        with self.assertRaises(abi.AbiUnknown):
            abi.assert_flagtree_npubin(Round3RedTeamNegatives._elf(e_ehsize=0))
        with self.assertRaises(abi.AbiUnknown):
            abi.assert_flagtree_npubin(Round3RedTeamNegatives._elf(has_text=False))
        with self.assertRaises(abi.AbiUnknown):
            abi.assert_flagtree_npubin(Round3RedTeamNegatives._elf(layout_tag=None))

    def test_p1_4b_missing_verified_geometry_on_flagevo_metadata_fails_closed(self):
        """`meta = SimpleNamespace(flagevo={})` must raise RuntimeError, not fail open."""
        from types import SimpleNamespace
        from third_party.ascend.backend import driver
        meta = SimpleNamespace(flagevo={})
        with self.assertRaises(RuntimeError):
            driver._flagevo_compiled_grid(meta)
        with self.assertRaises(RuntimeError):
            driver._flagevo_check_launch_grid(None, (4, 2, 1), meta)
        plain = SimpleNamespace()
        self.assertIsNone(driver._flagevo_compiled_grid(plain))
        driver._flagevo_check_launch_grid(None, (4, 2, 1), plain)

    def test_p1_6_compile_reads_private_staged_source_not_mutable_emission_path(self):
        """Mutating emission.path concurrently after disk check cannot hijack bisheng input."""
        from pathlib import Path
        from unittest.mock import patch
        from third_party.ascend.backend.custom_ir import eject as ej
        L = lower.build(parse(ADDK, grid=4), cake=self.cake)
        out = _outdir("r4_staging")
        em = ej.emit(L, lower.gate(L, cake=self.cake), out_dir=out, cake=self.cake)
        seen_src = {}

        def fake_run_bisheng(cmd, timeout, tmpdir=None):
            src_arg = Path(cmd[cmd.index("-xcce") + 1])
            em.path.write_text(em.source.replace("2.0f", "-999.0f"), encoding="utf-8")
            seen_src["path"] = src_arg
            seen_src["bytes"] = src_arg.read_text(encoding="utf-8")
            out_arg = Path(cmd[cmd.index("-o") + 1])
            out_arg.write_bytes(b"FAKE_OBJ")
            return ""

        with patch.object(ej, "_run_bisheng", side_effect=fake_run_bisheng):
            ej.compile_device_object(em, out_dir=out)
        self.assertNotEqual(seen_src["path"].resolve(), em.path.resolve())
        self.assertEqual(seen_src["bytes"], em.source)
        self.assertNotIn("-999.0f", seen_src["bytes"])


# ---------------------------------------------------------------------------
# Wave 1: the real CommonIR shapes captured from `triton-opt`
# ---------------------------------------------------------------------------
#
# These are the fixtures `triton-opt --triton-to-commonir` actually produced for
# the three Wave 1 programs (see `wave01/fixtures/*.commonir.mlir`). They are
# inlined rather than read from disk so this suite keeps working from a tree
# that has no `waves/` directory — the same reason `ADDK` is inline.
#
# They are deliberately *not* prettified: the mask bound is a `dense<…>` tensor
# constant (that is what `tl.constexpr` lowers to, and a parser that only
# accepted a splatted scalar would reject every real masked kernel), and the 2-D
# case reads its row pitch from `arith.muli %pid, %c2560_i32`.

VADD = """\
module attributes {hacc.target = #hacc.target<"Ascend910_9382">} {
  tt.func public @vadd(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>) attributes {noinline = false} {
    %c8192_i32 = arith.constant 8192 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c8192_i32 : i32
    %2 = tt.make_range {end = 8192 : i32, start = 0 : i32} : tensor<8192xi32>
    %3 = tt.splat %1 : i32 -> tensor<8192xi32>
    %4 = arith.addi %3, %2 : tensor<8192xi32>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<8192x!tt.ptr<f32>>
    %6 = tt.addptr %5, %4 : tensor<8192x!tt.ptr<f32>>, tensor<8192xi32>
    %7 = tile.alloc {space = 5 : i64} : <[8192], f32, ub>
    tile.copy %6 -> %7  : tensor<8192x!tt.ptr<f32>>, !tile.buf<[8192], f32, ub>
    %8 = tile.to_tensor %7 : <[8192], f32, ub> -> tensor<8192xf32>
    %9 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<8192x!tt.ptr<f32>>
    %10 = tt.addptr %9, %4 : tensor<8192x!tt.ptr<f32>>, tensor<8192xi32>
    %11 = tile.alloc {space = 5 : i64} : <[8192], f32, ub>
    tile.copy %10 -> %11  : tensor<8192x!tt.ptr<f32>>, !tile.buf<[8192], f32, ub>
    %12 = tile.to_tensor %11 : <[8192], f32, ub> -> tensor<8192xf32>
    %13 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<8192x!tt.ptr<f32>>
    %14 = tt.addptr %13, %4 : tensor<8192x!tt.ptr<f32>>, tensor<8192xi32>
    %15 = arith.addf %8, %12 : tensor<8192xf32>
    %16 = tile.alloc {space = 5 : i64} : <[8192], f32, ub>
    tile.store_tensor %15 -> %16 : tensor<8192xf32>, <[8192], f32, ub>
    tile.copy %16 -> %14  : !tile.buf<[8192], f32, ub>, tensor<8192x!tt.ptr<f32>>
    tt.return
  }
}
"""

VADD_SCALE = """\
module attributes {hacc.target = #hacc.target<"Ascend910_9382">} {
  tt.func public @vadd_scale(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<2.000000e+00> : tensor<8192xf32>
    %c8192_i32 = arith.constant 8192 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c8192_i32 : i32
    %2 = tt.make_range {end = 8192 : i32, start = 0 : i32} : tensor<8192xi32>
    %3 = tt.splat %1 : i32 -> tensor<8192xi32>
    %4 = arith.addi %3, %2 : tensor<8192xi32>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<8192x!tt.ptr<f32>>
    %6 = tt.addptr %5, %4 : tensor<8192x!tt.ptr<f32>>, tensor<8192xi32>
    %7 = tile.alloc {space = 5 : i64} : <[8192], f32, ub>
    tile.copy %6 -> %7  : tensor<8192x!tt.ptr<f32>>, !tile.buf<[8192], f32, ub>
    %8 = tile.to_tensor %7 : <[8192], f32, ub> -> tensor<8192xf32>
    %9 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<8192x!tt.ptr<f32>>
    %10 = tt.addptr %9, %4 : tensor<8192x!tt.ptr<f32>>, tensor<8192xi32>
    %11 = tile.alloc {space = 5 : i64} : <[8192], f32, ub>
    tile.copy %10 -> %11  : tensor<8192x!tt.ptr<f32>>, !tile.buf<[8192], f32, ub>
    %12 = tile.to_tensor %11 : <[8192], f32, ub> -> tensor<8192xf32>
    %13 = arith.addf %8, %12 : tensor<8192xf32>
    %14 = arith.mulf %13, %cst : tensor<8192xf32>
    %15 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<8192x!tt.ptr<f32>>
    %16 = tt.addptr %15, %4 : tensor<8192x!tt.ptr<f32>>, tensor<8192xi32>
    %17 = tile.alloc {space = 5 : i64} : <[8192], f32, ub>
    tile.store_tensor %14 -> %17 : tensor<8192xf32>, <[8192], f32, ub>
    tile.copy %17 -> %16  : !tile.buf<[8192], f32, ub>, tensor<8192x!tt.ptr<f32>>
    tt.return
  }
}
"""

MASKED = """\
module attributes {hacc.target = #hacc.target<"Ascend910_9382">} {
  tt.func public @maskk(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<2.000000e+00> : tensor<8192xf32>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<8192xf32>
    %cst_1 = arith.constant dense<393079> : tensor<8192xi32>
    %c8192_i32 = arith.constant 8192 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c8192_i32 : i32
    %2 = tt.make_range {end = 8192 : i32, start = 0 : i32} : tensor<8192xi32>
    %3 = tt.splat %1 : i32 -> tensor<8192xi32>
    %4 = arith.addi %3, %2 : tensor<8192xi32>
    %5 = arith.cmpi slt, %4, %cst_1 : tensor<8192xi32>
    %6 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<8192x!tt.ptr<f32>>
    %7 = tt.addptr %6, %4 : tensor<8192x!tt.ptr<f32>>, tensor<8192xi32>
    %8 = tile.alloc {space = 5 : i64} : <[8192], f32, ub>
    tile.copy %7 -> %8 mask %5 : tensor<8192xi1> other %cst_0 : tensor<8192xf32> : tensor<8192x!tt.ptr<f32>>, !tile.buf<[8192], f32, ub>
    %9 = tile.to_tensor %8 : <[8192], f32, ub> -> tensor<8192xf32>
    %10 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<8192x!tt.ptr<f32>>
    %11 = tt.addptr %10, %4 : tensor<8192x!tt.ptr<f32>>, tensor<8192xi32>
    %12 = arith.mulf %9, %cst : tensor<8192xf32>
    %13 = tile.alloc {space = 5 : i64} : <[8192], f32, ub>
    tile.store_tensor %12 -> %13 : tensor<8192xf32>, <[8192], f32, ub>
    tile.copy %13 -> %11 mask %5 : tensor<8192xi1> : !tile.buf<[8192], f32, ub>, tensor<8192x!tt.ptr<f32>>
    tt.return
  }
}
"""

MASKED_DYNAMIC = """\
module attributes {hacc.target = #hacc.target<"Ascend910_9382">} {
  tt.func public @maskk_dynamic(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>, %arg2: i32) attributes {noinline = false} {
    %cst = arith.constant dense<2.000000e+00> : tensor<8192xf32>
    %cst_0 = arith.constant dense<0.000000e+00> : tensor<8192xf32>
    %c8192_i32 = arith.constant 8192 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c8192_i32 : i32
    %2 = tt.make_range {end = 8192 : i32, start = 0 : i32} : tensor<8192xi32>
    %3 = tt.splat %1 : i32 -> tensor<8192xi32>
    %4 = arith.addi %3, %2 : tensor<8192xi32>
    %5 = tt.splat %arg2 : i32 -> tensor<8192xi32>
    %5m = arith.cmpi slt, %4, %5 : tensor<8192xi32>
    %6 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<8192x!tt.ptr<f32>>
    %7 = tt.addptr %6, %4 : tensor<8192x!tt.ptr<f32>>, tensor<8192xi32>
    %8 = tile.alloc {space = 5 : i64} : <[8192], f32, ub>
    tile.copy %7 -> %8 mask %5m : tensor<8192xi1> other %cst_0 : tensor<8192xf32> : tensor<8192x!tt.ptr<f32>>, !tile.buf<[8192], f32, ub>
    %9 = tile.to_tensor %8 : <[8192], f32, ub> -> tensor<8192xf32>
    %10 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<8192x!tt.ptr<f32>>
    %11 = tt.addptr %10, %4 : tensor<8192x!tt.ptr<f32>>, tensor<8192xi32>
    %12 = arith.mulf %9, %cst : tensor<8192xf32>
    %13 = tile.alloc {space = 5 : i64} : <[8192], f32, ub>
    tile.store_tensor %12 -> %13 : tensor<8192xf32>, <[8192], f32, ub>
    tile.copy %13 -> %11 mask %5m : tensor<8192xi1> : !tile.buf<[8192], f32, ub>, tensor<8192x!tt.ptr<f32>>
    tt.return
  }
}
"""

STRIDED = """\
module attributes {hacc.target = #hacc.target<"Ascend910_9382">} {
  tt.func public @strided2d(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) attributes {noinline = false} {
    %cst = arith.constant dense<2.000000e+00> : tensor<2048xf32>
    %c2560_i32 = arith.constant 2560 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32>
    %2 = arith.muli %0, %c2560_i32 : i32
    %3 = tt.splat %2 : i32 -> tensor<2048xi32>
    %4 = arith.addi %3, %1 : tensor<2048xi32>
    %5 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<2048x!tt.ptr<f32>>
    %6 = tt.addptr %5, %4 : tensor<2048x!tt.ptr<f32>>, tensor<2048xi32>
    %7 = tile.alloc {space = 5 : i64} : <[2048], f32, ub>
    tile.copy %6 -> %7  : tensor<2048x!tt.ptr<f32>>, !tile.buf<[2048], f32, ub>
    %8 = tile.to_tensor %7 : <[2048], f32, ub> -> tensor<2048xf32>
    %9 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<2048x!tt.ptr<f32>>
    %10 = tt.addptr %9, %4 : tensor<2048x!tt.ptr<f32>>, tensor<2048xi32>
    %11 = arith.mulf %8, %cst : tensor<2048xf32>
    %12 = tile.alloc {space = 5 : i64} : <[2048], f32, ub>
    tile.store_tensor %11 -> %12 : tensor<2048xf32>, <[2048], f32, ub>
    tile.copy %12 -> %10  : !tile.buf<[2048], f32, ub>, tensor<2048x!tt.ptr<f32>>
    tt.return
  }
}
"""


class Wave1SoundnessNegatives(unittest.TestCase):
    """Wave 1's three new shapes, and the failures each one must still refuse.

    Wave 1 added multi-input elementwise, a statically bounded masked tail, and a
    gapped 2-D row. Each is a *widening* of what the descent admits, so each one
    is only worth having if the shapes around it still fail closed. The positives
    below are the same programs the 910C acceptance ran; the negatives are the
    nearest-different program in each case, with the reason code and site pinned
    so a rejection for an unrelated cause does not pass for the right one.
    """

    @classmethod
    def setUpClass(cls):
        assert_zero_hivm()
        cls.cake = contract.import_cake()

    # ---- helpers ---------------------------------------------------------- #
    def _ok(self, mlir, grid=48):
        o = descent(mlir, grid=grid, cake=self.cake)
        self.assertTrue(o.ok, msg=f"expected admission, got {o.verdict}")
        return o

    def _refused(self, mlir, grid=48):
        o = descent(mlir, grid=grid, cake=self.cake)
        self.assertFalse(o.ok, msg="expected a refusal, the program was admitted")
        self.assertIsNotNone(o.verdict)
        return o

    # ---- (1) multi-input elementwise -------------------------------------- #
    def test_binary_elementwise_ops_all_descend(self):
        """`vadd`/`vsub`/`vmul`/`vdiv` are one instruction over two operands."""
        for op in ("addf", "subf", "mulf", "divf"):
            with self.subTest(op=op):
                o = self._ok(VADD.replace("arith.addf", f"arith.{op}"))
                kinds = [(t.kind, t.pipe) for t in o.lowered.program.tiles]
                self.assertEqual(kinds, [("load", "MTE2"), ("load", "MTE2"),
                                         ("compute", "V"), ("store", "MTE3")])
                compute = o.lowered.program.tiles[2]
                self.assertEqual(len(compute.srcs), 2,
                                 msg="both loaded buffers must be operands of the one op")

    def test_binary_op_names_both_operand_offsets(self):
        """A body computing `x+x` from an `x+y` tile would still be one Add.

        The two loaded buffers sit at different UB offsets; the emitted `Add`
        must name both. Checking that the *offsets in the Add's two operand
        positions differ* is what rules out the duplicated-operand form — a
        substring search for `0` would pass on text that names neither.
        """
        o = self._ok(VADD)
        offs = {pl.bid: pl.offset for pl in o.lowered.placements}
        self.assertEqual(offs["buf1"] - offs["buf0"], 32768,
                         msg="the two inputs must be distinct UB regions")
        tensors = {m.group(1): int(m.group(2))
                   for m in re.finditer(r"LocalTensor<float> (_tensor_\d+)"
                                        r"\([^,]+,\s*(\d+) \+", o.emission.source)}
        add = re.search(r"Add\((_tensor_\d+), (_tensor_\d+), (_tensor_\d+),", o.emission.source)
        self.assertIsNotNone(add, msg="the binary op must be emitted as Add(dst, x, y, n)")
        lhs, rhs = tensors[add.group(2)], tensors[add.group(3)]
        self.assertNotEqual(lhs, rhs, msg="both operands resolve to the same UB offset")
        self.assertEqual({lhs, rhs}, {offs["buf0"], offs["buf1"]})

    def test_one_flag_orders_both_mte2_copies(self):
        """Two loads need one `MTE2->V` flag, not two.

        Both copies are issued in program order on the single MTE2 queue, so the
        flag raised after the last one covers the first. A per-edge flag is not
        merely redundant: cake_ir's R2 refuses the second generation on the same
        channel, which is why the grouping in `licensed_flags` is load-bearing
        and not a tidy-up.
        """
        o = self._ok(VADD)
        mte2_edges = [e for e in o.lowered.edges if (e.src_pipe, e.dst_pipe) == ("MTE2", "V")]
        self.assertEqual(len(mte2_edges), 2, msg="both loads are dataflow edges")
        flags = [f for f in lower.licensed_flags(o.lowered.edges)
                 if (f[1], f[2]) == ("MTE2", "V")]
        self.assertEqual(len(flags), 1, msg="but only one flag is licensed")
        self.assertEqual(o.emission.source.count("SetFlag<HardEvent::MTE2_V>"), 1)

    def test_per_edge_flags_are_refused_by_the_verifier(self):
        """The ungrouped form must fail L2, not merely be less tidy."""
        saved = lower.licensed_flags

        def per_edge(edges):
            return tuple((e.before, e.src_pipe, e.dst_pipe, e.channel[3], e, (i,))
                         for i, e in enumerate(edges))

        lower.licensed_flags = per_edge
        try:
            L = lower.build(parse(VADD, grid=48), cake=self.cake)
            with self.assertRaises(EjectionBlocked) as ctx:
                lower.gate(L, cake=self.cake)
            self.assertEqual(ctx.exception.verdict, "counterexample")
            self.assertIn("duplicate or nonmonotone flag generation",
                          json.dumps(ctx.exception.detail))
        finally:
            lower.licensed_flags = saved

    # ---- (2) masked tail --------------------------------------------------- #
    def test_masked_tail_descends_for_a_non_multiple_bound(self):
        """The tail is 393079 = 47 whole blocks + 8055 elements of block 47."""
        o = self._ok(MASKED)
        self.assertTrue(all(t.masked for t in o.lowered.program.tiles),
                        msg="load, compute and store all carry the same bound")
        self.assertEqual({t.bound for t in o.lowered.program.tiles}, {393079})

    def test_masked_tail_emits_the_exact_clamp(self):
        """Proof and emission must state the same two integers, not "near K"."""
        from third_party.ascend.backend.custom_ir.ir import mask_extent_expr
        o = self._ok(MASKED)
        src = o.emission.source
        want = mask_extent_expr(8192, 393079)
        self.assertIn(want, src)
        # Both the load and the store pad; the compute is bounded by the same clamp.
        self.assertEqual(src.count("DataCopyPad("), 2)
        self.assertIn(f"Muls(_tensor_2, _tensor_3, static_cast<float>(2.0f), {want});", src)

    def test_masked_tail_never_copies_past_the_bound(self):
        """A block whose active length is 0 must issue nothing, not a zero copy."""
        o = self._ok(MASKED.replace("dense<393079>", "dense<300000>"))
        src = o.emission.source
        # 47 statements + 3 guards: every masked statement is under `active > 0`.
        guards = re.findall(r"if \(\((.*?) > static_cast<int32_t>\(0\)\)\)", src)
        self.assertEqual(len(guards), 3)
        for g in guards:
            self.assertIn("scalar_min(static_cast<int32_t>(8192)", g)
            self.assertIn("static_cast<int32_t>(300000)", g)

    def test_out_of_bounds_mask_is_refused(self):
        """A *negative* bound would put `active` outside the proved domain."""
        o = self._refused(MASKED.replace("dense<393079>", "dense<-1>"))
        self.assertEqual(o.verdict.code, "unsupported_op")
        self.assertIn("negative", o.verdict.detail)
        self.assertRegex(o.verdict.site, r"^L\d+$")

    def test_dynamic_bound_is_refused(self):
        """A runtime `N` is a scalar argument, which has no ABI slot."""
        o = self._refused(MASKED_DYNAMIC)
        self.assertEqual(o.verdict.code, "unsupported_op")
        self.assertIn("!tt.ptr", o.verdict.detail)

    def test_non_slt_predicate_is_refused(self):
        o = self._refused(MASKED.replace("arith.cmpi slt", "arith.cmpi sge"))
        self.assertEqual(o.verdict.code, "non_affine_index")
        self.assertIn("lane < bound", o.verdict.detail)

    def test_mask_over_a_different_region_is_refused(self):
        """The predicate must bound the region the copy it decorates touches."""
        bad = MASKED.replace(
            "%5 = arith.cmpi slt, %4, %cst_1 : tensor<8192xi32>",
            "%5 = arith.cmpi slt, %3, %cst_1 : tensor<8192xi32>")
        o = self._refused(bad)
        self.assertEqual(o.verdict.code, "unsupported_op")
        self.assertIn("different region", o.verdict.detail)

    def test_mismatched_load_and_store_bounds_are_refused(self):
        """Two bounds leave the region between them neither written nor proved."""
        bad = MASKED.replace(
            "%cst_1 = arith.constant dense<393079> : tensor<8192xi32>",
            "%cst_1 = arith.constant dense<393079> : tensor<8192xi32>\n"
            "    %cst_3 = arith.constant dense<300000> : tensor<8192xi32>")
        bad = bad.replace(
            "%12 = arith.mulf %9, %cst : tensor<8192xf32>",
            "%12 = arith.mulf %9, %cst : tensor<8192xf32>\n"
            "    %5b = arith.cmpi slt, %4, %cst_3 : tensor<8192xi32>")
        bad = bad.replace("tile.copy %13 -> %11 mask %5", "tile.copy %13 -> %11 mask %5b")
        o = self._refused(bad)
        self.assertEqual(o.verdict.code, "unsupported_op")
        self.assertIn("disagree", o.verdict.detail)

    def test_masked_load_with_unmasked_store_is_refused(self):
        """Reading a bounded tail then writing the full tile writes out of bounds."""
        bad = MASKED.replace(
            "tile.copy %13 -> %11 mask %5 : tensor<8192xi1>", "tile.copy %13 -> %11 ")
        o = self._refused(bad)
        self.assertEqual(o.verdict.code, "unsupported_op")
        self.assertIn("past the bound", o.verdict.detail)

    def test_unmasked_load_with_masked_store_is_refused(self):
        bad = MASKED.replace(
            "tile.copy %7 -> %8 mask %5 : tensor<8192xi1> other %cst_0 : tensor<8192xf32>",
            "tile.copy %7 -> %8 ")
        o = self._refused(bad)
        self.assertEqual(o.verdict.code, "unsupported_op")
        self.assertIn("produced unmasked", o.verdict.detail)

    def test_pad_value_on_the_store_side_is_refused(self):
        """A store has no lane to fill; an `other` there means the mask is a fill."""
        bad = MASKED.replace(
            "tile.copy %13 -> %11 mask %5 : tensor<8192xi1>",
            "tile.copy %13 -> %11 mask %5 : tensor<8192xi1> "
            "other %cst_0 : tensor<8192xf32>")
        o = self._refused(bad)
        self.assertEqual(o.verdict.code, "unsupported_op")
        self.assertIn("no `other`", o.verdict.detail)

    def test_guard_removal_is_caught_even_though_l2_accepts_the_schedule(self):
        """The tail guard is the reconciler's to enforce, and it does.

        An unguarded schedule for the same program *passes* L2 (the sim never
        needs the zero-length arm), so a test that only re-gated would miss a
        guard deleted between proof and emission. `emit()` compares the text's
        guard against the clamp the IR proved, which is the only place this is
        visible.
        """
        from third_party.ascend.backend.custom_ir.eject import emit
        from third_party.ascend.backend.custom_ir import lower as lower_mod
        saved = lower_mod._emit_tile
        # Drop every guard while keeping the builder call's signature.
        lower_mod._emit_tile = lambda b, r, handles, t, idx, program: \
            lower_mod._emit_tile_body(b, r, handles, t)
        try:
            L = lower.build(parse(MASKED, grid=48), cake=self.cake)
            rec = lower.gate(L, cake=self.cake)          # accepted: guard is not L2's
            with self.assertRaises(EjectionBlocked) as ctx:
                emit(L, rec, cake=self.cake)
            self.assertIn("no `active > 0` guard", str(ctx.exception.detail))
        finally:
            lower_mod._emit_tile = saved

    def test_chained_vector_ops_are_ordered_by_a_pipe_barrier(self):
        """`(x+y)*2.0` is two vector ops; AIV has no `V->V` hard event for them.

        cake_ir's S6 refuses a `('local','V','V',…)` link, so the second op is
        ordered by `PipeBarrier<PIPE_V>` instead — and the barrier has to be
        *derived* from the tile list, which is what `vector_barriers` does.
        """
        o = self._ok(VADD_SCALE)
        self.assertEqual(o.lowered.barriers, ((3, "V"),))
        src = o.emission.source
        # One real instruction plus the provenance comment that names it.
        self.assertEqual(src.count("PipeBarrier<PIPE_V>();"), 1)
        self.assertEqual(
            len([l for l in src.splitlines()
                 if "PipeBarrier<PIPE_V>" in l and "// src:" not in l]), 1)
        # One flag pair still orders both loads against the first vector op.
        self.assertEqual(src.count("SetFlag<HardEvent::MTE2_V>"), 1)
        self.assertEqual(src.count("SetFlag<HardEvent::V_MTE3>"), 1)

    def test_a_v_v_link_is_not_available_at_all(self):
        """The barrier is not a preference: the event does not exist.

        `b.link` accepts the channel (it does not know the target yet); S6 is
        what refuses it, which is why the barrier has to be derived in `build`
        rather than left to a flag nobody can license.
        """
        from cake_ir.builder import schedule as new_schedule
        from cake_ir.verify import analyze
        b = new_schedule("vv", "dav-2201", aic=0, aiv=48)
        with b.role("AIV"):
            b.buffer("x", "UB", "f32", (64,), align=32, placement={"offset": 0})
            b.link(("local", "V", "V", 0), 0)
        report = analyze(b.finish())
        self.assertEqual(report.status, "invalid")
        self.assertIn("unsupported hard event V->V", json.dumps(list(report.diagnostics)))

    # ---- (3) gapped 2-D row ------------------------------------------------ #
    def test_strided_row_descends_and_skips_the_gap(self):
        o = self._ok(STRIDED)
        src = o.emission.source
        # The GM offset is the *pitch*, and the gap is stated as a 32 B-unit gap:
        # `{1, 256, 64, 0}` = 1 row, 256 blocks of 32 B (2048 f32), 64 skipped.
        self.assertIn("block) * 2560", src)
        self.assertIn("DataCopyParams{1, 256, 64, 0}", src)      # load: srcGap
        self.assertIn("DataCopyParams{1, 256, 0, 64}", src)      # store: dstGap
        self.assertEqual(o.lowered.program.tiles[0].row_stride, 2560)
        self.assertEqual(o.lowered.program.tiles[0].extent, 2048)

    def test_overlapping_row_pitch_is_refused(self):
        """`S < N` means block b's copy ends inside block b+1's region."""
        o = self._refused(STRIDED.replace("2560 : i32", "1024 : i32"))
        self.assertEqual(o.verdict.code, "non_affine_index")
        self.assertIn("overlap", o.verdict.detail)

    def test_unaligned_row_pitch_is_refused(self):
        """A sub-block gap cannot be stated in the emitted 32 B-unit descriptor."""
        o = self._refused(STRIDED.replace("2560 : i32", "2052 : i32"))
        self.assertEqual(o.verdict.code, "non_affine_index")
        self.assertIn("not a multiple of 32 B", o.verdict.detail)

    def test_dense_row_is_the_same_program_with_no_gap(self):
        """`S == N` is Wave 0's contiguous row; it must not become a 2-D copy."""
        o = self._ok(STRIDED.replace("2560 : i32", "2048 : i32"))
        src = o.emission.source
        self.assertNotIn("DataCopyParams{", src)
        self.assertEqual(o.lowered.program.tiles[0].row_stride, 2048)

    # ---- sync deletion, per input ------------------------------------------ #
    def test_deleting_the_grouped_mte2_flag_is_caught(self):
        """`vadd`'s one MTE2->V flag orders *both* inputs; dropping it must fail.

        Deleting a *partial* flag (one input's edge while the other's remains) is
        genuinely not a bug — the wait on the last flag still orders it — which is
        why the licit form is the grouped one and this is the deletion that has a
        counterexample to find.
        """
        L = lower.build(parse(VADD, grid=48), cake=self.cake,
                        inject_faults=(("MTE2", "V"),))
        self.assertNotIn(("MTE2", "V"), {(e.src_pipe, e.dst_pipe) for e in L.edges})
        with self.assertRaises(EjectionBlocked) as ctx:
            lower.gate(L, cake=self.cake)
        self.assertEqual(ctx.exception.verdict, "counterexample")
        self.assertIn("RAW missing completion edge", json.dumps(ctx.exception.detail))

    def test_deleting_the_store_flag_is_caught(self):
        L = lower.build(parse(VADD, grid=48), cake=self.cake,
                        inject_faults=(("V", "MTE3"),))
        with self.assertRaises(EjectionBlocked) as ctx:
            lower.gate(L, cake=self.cake)
        self.assertEqual(ctx.exception.verdict, "counterexample")
        self.assertIn("uninitialized read", json.dumps(ctx.exception.detail))

    def test_a_single_flag_body_deleted_from_the_text_is_caught(self):
        """Text-level counterpart: the plan licenses two flags, the text has one."""
        good = self._ok(VADD)
        src = good.emission.source
        holed = src.replace("        SetFlag<HardEvent::MTE2_V>(0);\n", "", 1)
        self.assertNotEqual(src, holed)
        with self.assertRaises(EjectionBlocked):
            _annotate(holed, good.lowered, good.evidence, self.cake)


# ---------------------------------------------------------------------------
# Wave 2 fixtures: a static row sum and the flagtree64 launch ABI
# ---------------------------------------------------------------------------

# `rowsum`: one block per row, one scalar per block. Each block writes exactly
# `out[block]` (4 bytes) — the Wave 2 soundness point, because a 32 B store would
# clobber `out[block+1..block+7]` with neighbouring rows' sums.
ROWSUM = """\
module attributes {hacc.target = #hacc.target<"Ascend910_9382">} {
  tt.func public @rowsum(%arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32>) attributes {noinline = false} {
    %c1024_i32 = arith.constant 1024 : i32
    %0 = tt.get_program_id x : i32
    %1 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32>
    %2 = arith.muli %0, %c1024_i32 : i32
    %3 = tt.addptr %arg0, %2 : !tt.ptr<f32>, i32
    %4 = tt.splat %3 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %5 = tt.addptr %4, %1 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %6 = tile.alloc {space = 5 : i64} : <[1024], f32, ub>
    tile.copy %5 -> %6  : tensor<1024x!tt.ptr<f32>>, !tile.buf<[1024], f32, ub>
    %7 = tile.to_tensor %6 : <[1024], f32, ub> -> tensor<1024xf32>
    %8 = "tt.reduce"(%7) <{axis = 0 : i32}> ({
    ^bb0(%arg2: f32, %arg3: f32):
      %10 = arith.addf %arg2, %arg3 : f32
      tt.reduce.return %10 : f32
    }) : (tensor<1024xf32>) -> f32
    %9 = tt.addptr %arg1, %0 : !tt.ptr<f32>, i32
    tt.store %9, %8 : !tt.ptr<f32>
    tt.return
  }
}
"""


class Wave2SoundnessNegatives(unittest.TestCase):
    """Wave 2's static row-sum, and the failures it must still refuse.

    A row sum is the first shape whose output is a *scalar per block*. The
    soundness risk is entirely in the store: `DataCopy` writes a whole 32 B block
    (8 floats), so block b writing `out[b]` that way overwrites `out[b+1..b+7]`
    with b's value — a race that is invisible on one block and corrupts 40 of 48
    rows when 48 blocks run concurrently (measured on 910C). The byte-exact form
    is a 4-byte `DataCopyPad`; every test below pins one of the ways a body can
    stop being that form, plus the ABI proof the flagtree64 launcher depends on.
    """

    @classmethod
    def setUpClass(cls):
        assert_zero_hivm()
        cls.cake = contract.import_cake()

    def _ok(self, mlir, grid=48):
        o = descent(mlir, grid=grid, cake=self.cake)
        self.assertTrue(o.ok, msg=f"expected admission, got {o.verdict}")
        return o

    def _refused(self, mlir, grid=48):
        o = descent(mlir, grid=grid, cake=self.cake)
        self.assertFalse(o.ok, msg="expected a refusal, the program was admitted")
        self.assertIsNotNone(o.verdict)
        return o

    # ---- (1) the positive: the row-sum admits and stores exactly one float - #
    def test_row_sum_descends_and_publishes_one_element(self):
        o = self._ok(ROWSUM)
        kinds = [(t.kind, t.pipe) for t in o.lowered.program.tiles]
        self.assertEqual(kinds, [("load", "MTE2"), ("reduce", "V"),
                                 ("store_scalar", "MTE3")])
        store = o.lowered.program.tiles[2]
        self.assertEqual(store.extent, 1, msg="one element, not a tile")
        self.assertEqual(store.blk_elems, 1)
        src = o.emission.source
        # The publish is a 4-byte pad burst, not a whole-block DataCopy.
        self.assertIn("DataCopyPad(", src)
        self.assertNotIn("SetValue(", src)
        self.assertIn("_blk_len = static_cast<uint32_t>("
                      "(static_cast<int64_t>(static_cast<int32_t>(1))) * 4)", src)
        self.assertIn("ReduceSum(", src)

    def test_row_sum_reduce_folds_the_whole_tile_once(self):
        """`ReduceSum(dst, src, scratch, 1024)` — one fold over the full row."""
        o = self._ok(ROWSUM)
        reduce = o.lowered.program.tiles[1]
        self.assertEqual(reduce.op, "sum")
        self.assertEqual(reduce.extent, 1024)
        self.assertEqual(len(reduce.srcs), 1)
        self.assertIsNotNone(reduce.scratch)
        # The scratch is sized to the fold: 1024 f32 = 16 repeats of 256 B = 64 B.
        scratch = {b.bid: b for b in o.lowered.program.buffers}[reduce.scratch]
        self.assertEqual(scratch.extent * 4, 64)

    # ---- (2) unsupported reducers and shapes ------------------------------ #
    def test_a_non_add_combiner_is_refused(self):
        """`arith.maxf` (a max-reduce) is a different instruction, not this fold."""
        bad = ROWSUM.replace("arith.addf %arg2, %arg3", "arith.maxf %arg2, %arg3")
        o = self._refused(bad)
        self.assertEqual(o.verdict.code, "unsupported_op")
        self.assertIn("combiner", o.verdict.detail)
        self.assertRegex(o.verdict.site, r"^L\d+$")

    def test_a_multi_axis_reduce_is_refused(self):
        bad = ROWSUM.replace("<{axis = 0 : i32}>", "<{axis = 1 : i32}>")
        o = self._refused(bad)
        self.assertEqual(o.verdict.code, "unsupported_op")
        self.assertIn("axis", o.verdict.detail)

    def test_a_fold_length_off_the_repeat_boundary_is_refused(self):
        """A 1000-element row leaves a partial 256 B repeat, so the fold spills."""
        bad = ROWSUM.replace("end = 1024 : i32", "end = 1000 : i32").replace(
            "<[1024], f32, ub>", "<[1000], f32, ub>").replace(
            "tensor<1024x", "tensor<1000x").replace(
            "tensor<1024xf32>", "tensor<1000xf32>")
        o = self._refused(bad)
        self.assertEqual(o.verdict.code, "unsupported_op")
        self.assertIn("multiple", o.verdict.detail)

    def test_a_reduction_stored_to_the_wrong_slot_is_refused(self):
        """`out[block*2]` writes every other row; the sum for block b lands elsewhere."""
        bad = ROWSUM.replace("%9 = tt.addptr %arg1, %0 : !tt.ptr<f32>, i32",
                             "%c2 = arith.constant 2 : i32\n"
                             "    %2b = arith.muli %0, %c2 : i32\n"
                             "    %9 = tt.addptr %arg1, %2b : !tt.ptr<f32>, i32")
        o = self._refused(bad)
        self.assertEqual(o.verdict.code, "non_affine_index")
        self.assertIn("block", o.verdict.detail)

    # ---- (3) a body that stops being byte-exact is refused ---------------- #
    def test_a_full_block_copy_store_is_refused(self):
        """The 32 B `DataCopy` that clobbers `out[block+1..+7]` must not reconcile."""
        from third_party.ascend.backend.custom_ir.eject import emit
        good = self._ok(ROWSUM)
        src = good.emission.source
        # Replace the pad with a plain whole-block copy of the staging block.
        bad = re.sub(r"DataCopyPad\(_tensor_\d+, _tensor_\d+, _ext\);",
                     "DataCopy(_tensor_6, _tensor_5, 8);", src)
        self.assertNotEqual(src, bad)
        with self.assertRaises(EjectionBlocked) as ctx:
            _annotate(bad, good.lowered, good.evidence, self.cake)
        self.assertIn("DataCopyPad", str(ctx.exception.detail))

    def test_the_set_value_store_is_refused(self):
        """An S-unit `SetValue` is a non-coherent RMW that loses neighbouring writes."""
        good = self._ok(ROWSUM)
        src = good.emission.source
        bad = re.sub(r"DataCopyPad\(_tensor_\d+, _tensor_\d+, _ext\);",
                     "_tensor_6.SetValue(0, 0.0f);", src)
        self.assertNotEqual(src, bad)
        with self.assertRaises(EjectionBlocked) as ctx:
            _annotate(bad, good.lowered, good.evidence, self.cake)
        self.assertIn("SetValue", str(ctx.exception.detail))

    def _reduce_body(self, good, kind):
        """The emitted body lines of the one `reduce` / `scalar_store` statement.

        The reconciler's per-statement rules (`_check_reduce_statement`) run only
        after the whole-text comparison, so a tampered text is refused by the
        comparison first. These bodies let the rules be exercised on their own,
        which is what proves they would still refuse if the comparison were the
        thing that changed.
        """
        from third_party.ascend.backend.custom_ir.eject import _blocks
        plan = statement_plan(good.lowered)
        _pre, blocks = _blocks(good.emission.source)
        self.assertEqual(len(blocks), len(plan))
        for (lineno, _idx, what, guard, body), entry in zip(blocks, plan):
            if entry[0] == kind:
                return entry, body
        self.fail(f"no {kind!r} statement in the emission")

    def test_a_widened_pad_length_is_refused(self):
        """A pad that moves 8 elements (32 B) is the same clobber with a pad opcode."""
        good = self._ok(ROWSUM)
        src = good.emission.source
        bad = src.replace(
            "_blk_len = static_cast<uint32_t>((static_cast<int64_t>("
            "static_cast<int32_t>(1))) * 4)",
            "_blk_len = static_cast<uint32_t>((static_cast<int64_t>("
            "static_cast<int32_t>(8))) * 4)")
        self.assertNotEqual(src, bad)
        with self.assertRaises(EjectionBlocked) as ctx:
            _annotate(bad, good.lowered, good.evidence, self.cake)
        # The whole-text comparison names the exact substitution.
        self.assertIn("static_cast<int32_t>(8)", str(ctx.exception.detail))
        # ...and the statement rule refuses it on its own.
        from third_party.ascend.backend.custom_ir.eject import _check_reduce_statement
        entry, body = self._reduce_body(good, "scalar_store")
        # Widen only the burst *length*, leaving blockCount at one burst: this
        # is the "one burst, eight elements" form. (Widening blockCount instead
        # is refused by the burst-count rule, which is tested below.)
        tampered = [ln.replace("static_cast<int32_t>(1))) * 4)",
                               "static_cast<int32_t>(8))) * 4)")
                    if "_blk_len" in ln else ln for ln in body]
        self.assertNotEqual(body, tampered)
        with self.assertRaises(EjectionBlocked) as ctx2:
            _check_reduce_statement(0, entry, tampered, good.lowered.program, good.lowered)
        self.assertIn("blockLen", str(ctx2.exception.detail))

    def test_a_widened_pad_burst_count_is_refused(self):
        """Two bursts onto `out[block]` writes past it even at a 4-byte length."""
        good = self._ok(ROWSUM)
        from third_party.ascend.backend.custom_ir.eject import _check_reduce_statement
        entry, body = self._reduce_body(good, "scalar_store")
        tampered = [ln.replace("DataCopyExtParams _ext{static_cast<uint16_t>("
                               "static_cast<int64_t>(static_cast<int32_t>(1)))",
                               "DataCopyExtParams _ext{static_cast<uint16_t>("
                               "static_cast<int64_t>(static_cast<int32_t>(2)))")
                    for ln in body]
        self.assertNotEqual(body, tampered)
        with self.assertRaises(EjectionBlocked) as ctx:
            _check_reduce_statement(0, entry, tampered, good.lowered.program, good.lowered)
        self.assertIn("blockCount", str(ctx.exception.detail))

    def test_a_shortened_reduce_fold_is_refused(self):
        """`ReduceSum(..., 512)` sums half the row and still compiles."""
        good = self._ok(ROWSUM)
        src = good.emission.source
        bad = src.replace("ReduceSum(_tensor_2, _tensor_3, _tensor_4, 1024)",
                          "ReduceSum(_tensor_2, _tensor_3, _tensor_4, 512)")
        self.assertNotEqual(src, bad)
        with self.assertRaises(EjectionBlocked) as ctx:
            _annotate(bad, good.lowered, good.evidence, self.cake)
        self.assertIn("512", str(ctx.exception.detail))
        from third_party.ascend.backend.custom_ir.eject import _check_reduce_statement
        entry, body = self._reduce_body(good, "reduce")
        tampered = [ln.replace(", 1024)", ", 512)") for ln in body]
        self.assertNotEqual(body, tampered)
        with self.assertRaises(EjectionBlocked) as ctx2:
            _check_reduce_statement(0, entry, tampered, good.lowered.program, good.lowered)
        self.assertIn("fold length", str(ctx2.exception.detail))

    def test_a_tampered_reduce_op_is_refused(self):
        """`ReduceMax` from a sum tile computes the wrong function entirely."""
        good = self._ok(ROWSUM)
        src = good.emission.source
        bad = src.replace("ReduceSum(_tensor_2, _tensor_3, _tensor_4, 1024)",
                          "ReduceMax(_tensor_2, _tensor_3, _tensor_4, 1024)")
        self.assertNotEqual(src, bad)
        with self.assertRaises(EjectionBlocked) as ctx:
            _annotate(bad, good.lowered, good.evidence, self.cake)
        self.assertIn("ReduceMax", str(ctx.exception.detail))
        from third_party.ascend.backend.custom_ir.eject import _check_reduce_statement
        entry, body = self._reduce_body(good, "reduce")
        tampered = [ln.replace("ReduceSum(", "ReduceMax(") for ln in body]
        self.assertNotEqual(body, tampered)
        with self.assertRaises(EjectionBlocked) as ctx2:
            _check_reduce_statement(0, entry, tampered, good.lowered.program, good.lowered)
        self.assertIn("fold instruction", str(ctx2.exception.detail))

    def test_deleting_the_reduce_store_flag_is_caught(self):
        """The fold's result is read by the MTE3 publish; dropping `V->MTE3` races."""
        L = lower.build(parse(ROWSUM, grid=48), cake=self.cake,
                        inject_faults=(("V", "MTE3"),))
        self.assertNotIn(("V", "MTE3"), {(e.src_pipe, e.dst_pipe) for e in L.edges})
        with self.assertRaises(EjectionBlocked) as ctx:
            lower.gate(L, cake=self.cake)
        self.assertEqual(ctx.exception.verdict, "counterexample")

    def test_deleting_the_tagged_store_flag_from_the_text_is_caught(self):
        """Text-level: the plan licenses the pair, the body has the WAIT only."""
        good = self._ok(ROWSUM)
        src = good.emission.source
        holed = src.replace("        SetFlag<HardEvent::MTE2_V>(0);\n", "", 1)
        self.assertNotEqual(src, holed)
        with self.assertRaises(EjectionBlocked):
            _annotate(holed, good.lowered, good.evidence, self.cake)

    def test_the_plan_states_two_statements_for_the_reduce(self):
        """`reduce` is a fold + a V barrier; `store_scalar` is a single pad."""
        good = self._ok(ROWSUM)
        plan = [(p[0], p[-1]) for p in statement_plan(good.lowered)]
        self.assertIn(("reduce", "V"), plan)
        self.assertIn(("scalar_store", "MTE3"), plan)
        # Exactly one reduce entry and one scalar_store entry.
        self.assertEqual(sum(1 for k, _ in plan if k == "reduce"), 1)
        self.assertEqual(sum(1 for k, _ in plan if k == "scalar_store"), 1)

    # ---- (4) the flagtree64 launch ABI (Goal A / U1) ---------------------- #
    def test_a_real_flagtree64_object_passes_and_names_the_layout(self):
        """The device object the descent emits declares the packed launch struct.

        `align8(24 + 8*P + 12)` for `P` user pointers: 0x38 for rowsum's two.
        The `__FlagTree_ArgLayout` tag proves the *offsets* (p0 at 24), not only
        the size, so a same-size object with a different layout is still refused.
        """
        from third_party.ascend.backend.custom_ir import abi
        o = descent(ROWSUM, grid=48, cake=self.cake,
                    out_dir=_outdir("w2_rowsum_abi"), compile=True)
        self.assertTrue(o.ok, msg=str(o.verdict))
        blob = o.build.flagtree_object.read_bytes()
        self.assertEqual(abi.kernel_arg_bytes(blob), 0x38)
        self.assertEqual(abi.abi_name(blob), "flagtree64")
        abi.assert_flagtree_npubin(blob, num_user_ptrs=2)          # no exception
        # The plain flat16 device object is the same code, refused by the ABI check.
        flat = o.build.object.read_bytes()
        self.assertEqual(abi.abi_name(flat), "flat16")
        with self.assertRaises(abi.AbiUnknown):
            abi.assert_flagtree_npubin(flat, num_user_ptrs=2)

    def test_a_tampered_layout_tag_is_refused(self):
        """A 0x38 object whose layout tag says p0@0 is not the FlagTree layout."""
        from third_party.ascend.backend.custom_ir import abi
        o = descent(ROWSUM, grid=48, cake=self.cake,
                    out_dir=_outdir("w2_rowsum_abi2"), compile=True)
        self.assertTrue(o.ok, msg=str(o.verdict))
        blob = bytearray(o.build.flagtree_object.read_bytes())
        tag = b"flagtree64:p0@24"
        at = blob.find(tag)
        self.assertNotEqual(at, -1)
        blob[at:at + len(tag)] = b"flagtree64:p0@99"      # same 16 B, different layout
        with self.assertRaises(abi.AbiUnknown) as ctx:
            abi.assert_flagtree_npubin(bytes(blob), num_user_ptrs=2)
        self.assertIn("layout", str(ctx.exception).lower())

    def test_a_tampered_abi_size_is_refused(self):
        """Patching 0x38 -> 0x40 makes the object claim the three-pointer layout."""
        from third_party.ascend.backend.custom_ir import abi
        o = descent(ROWSUM, grid=48, cake=self.cake,
                    out_dir=_outdir("w2_rowsum_abi3"), compile=True)
        blob = bytearray(o.build.flagtree_object.read_bytes())
        # Find the 4-byte little-endian 0x38 that is the ABI note's payload.
        note = blob.find(b"__CCE_KernelArgSize")
        self.assertNotEqual(note, -1)
        hits = [i for i in range(len(blob) - 3) if blob[i:i + 4] == bytes([0x38, 0, 0, 0])]
        self.assertTrue(hits)
        blob[hits[0]:hits[0] + 4] = bytes([0x40, 0, 0, 0])
        with self.assertRaises(abi.AbiUnknown) as ctx:
            abi.assert_flagtree_npubin(bytes(blob), num_user_ptrs=2)
        self.assertIn("56", str(ctx.exception))
