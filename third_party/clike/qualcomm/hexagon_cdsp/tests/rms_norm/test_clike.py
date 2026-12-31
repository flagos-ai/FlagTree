"""Check the IR and generated C++ of kernel.py without a Hexagon toolchain."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KERNEL = HERE.parents[1] / "examples" / "rms_norm_apply"
sys.path[:0] = [str(HERE), str(KERNEL), str(HERE.parents[3])]
import standalone  # noqa: E402

standalone.install()

import triton.language as tl  # noqa: E402
from kernel import rms_norm_apply  # noqa: E402
from triton.clike_backends.qualcomm.hexagon_cdsp import language as tlec  # noqa: E402
from triton.clike_backends.qualcomm.hexagon_cdsp.codegen.cpp import CodegenError  # noqa: E402
from triton.experimental.clike import clike  # noqa: E402
from triton.experimental.clike.ast.parser import ParseError  # noqa: E402
from triton.experimental.clike.ir import ops  # noqa: E402
from triton.experimental.clike.ir.verifier import VerificationError  # noqa: E402


@clike(vendor="qualcomm", target="hexagon_cdsp")
def nested(x):
    workers = tlec.threads()
    with tlec.scope(workers[1]) as i:
        with tlec.scope(workers[2]) as j:
            tl.store(x + j, 1.0)
        tlec.join(workers[2])
    tlec.join(workers[1])


@clike(vendor="qualcomm", target="hexagon_cdsp")
def unjoined(x):
    workers = tlec.threads()
    with tlec.scope(workers[1]) as i:
        tl.store(x + i, 1.0)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def too_many(x):
    workers = tlec.threads()
    with tlec.scope(workers[0:8]):
        tl.store(x, 1.0)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def overlap(x):
    workers = tlec.threads()
    vec = workers[0:4]
    side = workers[4:6]
    with tlec.scope(vec) as tid:
        tl.store(x + tid, 1.0)
    with tlec.scope(side) as tid:
        tl.store(x + 4 + tid, 2.0)
    tlec.join(side)
    tlec.join(vec)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def implicit(x):
    v = tlec.array(tlec.vector, 1)
    v[0] = tl.load(x + tl.arange(0, 32))


@clike(vendor="qualcomm", target="hexagon_cdsp")
def short(x):
    tlec.to_vector(tl.load(x + tl.arange(0, 16)))


class RmsNormApplyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = tempfile.TemporaryDirectory()
        os.environ["CLIKE_CACHE_DIR"] = cls.cache.name
        cls.x = np.zeros((16, 1024), np.float32)
        row = np.zeros(1024, np.float32)
        stats = np.zeros(16, np.float32)
        cls.kernel = rms_norm_apply.compile(cls.x, stats, row, row, cls.x.copy(), 16, 1024, 1e-6)

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("CLIKE_CACHE_DIR", None)
        cls.cache.cleanup()

    def count(self, name):
        return sum(op.name == name for op in self.kernel.module.walk())

    def test_ir(self):
        self.assertEqual(self.count(ops.SCOPE), 1)
        self.assertEqual(self.count(ops.JOIN), 1)
        self.assertEqual(self.count(ops.FOR), 2)
        self.assertEqual(self.count(ops.TO_NATIVE), 12)
        self.assertEqual(self.count(ops.FROM_NATIVE), 4)
        self.assertEqual(self.count(ops.VAR), 3)
        self.assertEqual(len(ops.func_arguments(self.kernel.module.functions[0])), 8)

    def test_codegen(self):
        source = self.kernel.source
        self.assertIn("clike::start(0, 4, tid_body);", source)
        self.assertIn("clike::join(0, 4);", source)
        self.assertIn("HVX_Vector x[4];", source)
        self.assertEqual(source.count("reinterpret_cast<const HVX_UVector *>"), 12)
        self.assertEqual(source.count("reinterpret_cast<HVX_UVector *>"), 4)
        self.assertIn("hexagon_forward_buffers", source)
        self.assertIn("if (count != 6) return 1;", source)
        self.assertNotIn("HAP_perf_get_time_us", source)
        self.assertIn("*us = 0;", source)

    def test_profile_adds_dsp_timing(self):
        source = rms_norm_apply.compile(
            self.x, np.zeros(16, np.float32), np.zeros(1024, np.float32),
            np.zeros(1024, np.float32), self.x.copy(), 16, 1024, 1e-6, profile=True).source
        self.assertIn('#include "HAP_perf.h"', source)
        self.assertIn("const uint64_t t0 = HAP_perf_get_time_us();", source)
        self.assertIn("*us = HAP_perf_get_time_us() - t0;", source)
        self.assertNotEqual(source, self.kernel.source)

    def test_unknown_target(self):
        with self.assertRaises(KeyError):
            clike(vendor="unknown", target="hexagon_cdsp")

    def test_overlap(self):
        source = overlap.compile(self.x).source
        self.assertIn("clike::start(4, 2, tid_1_body);", source)
        self.assertIn("clike::join(4, 2);", source)

    def test_rejected(self):
        with self.assertRaises(VerificationError):
            nested.compile(self.x)
        with self.assertRaises(VerificationError):
            unjoined.compile(self.x)
        with self.assertRaises(ParseError):
            too_many.compile(self.x)
        with self.assertRaises(CodegenError):
            short.compile(self.x)

    def test_implicit_vector_assign(self):
        kernel = implicit.compile(np.zeros(32, np.float32))
        self.assertTrue(any(op.name == ops.TO_NATIVE for op in kernel.module.walk()))
        self.assertIn("HVX_Vector v[1];", kernel.source)


if __name__ == "__main__":
    unittest.main()
