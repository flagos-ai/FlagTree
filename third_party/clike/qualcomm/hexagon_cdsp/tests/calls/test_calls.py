"""Check registered tlec.call inference and the errors for bad calls."""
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
from triton.experimental.clike import clike  # noqa: E402
from triton.experimental.clike.ast.parser import ParseError  # noqa: E402
from triton.experimental.clike.ir import ops  # noqa: E402
from triton.experimental.clike.ir.types import f32  # noqa: E402


@clike(vendor="qualcomm", target="hexagon_cdsp")
def inferred(x):
    zero = tlec.call("Q6_V_vzero")
    scale = tlec.call("sqrtf", 4.0)
    bits = tlec.bitcast(scale, tl.int32)
    splat = tlec.call("Q6_V_vsplat_R", bits)
    prod = tlec.call("Q6_Vqf32_vmpy_VsfVsf", zero, splat)
    tl.store(x, tlec.call("fabsf", scale))
    tl.store(x + tl.arange(0, 32), tlec.from_vector(prod, tl.float32, 32))


@clike(vendor="qualcomm", target="hexagon_cdsp")
def explicit(x):
    scale = tlec.call("sqrtf", 9.0, dtype=tl.float32)
    tl.store(x, scale)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def scalar_cast(x, n):
    tl.store(x, tlec.call("sqrtf", n))


@clike(vendor="qualcomm", target="hexagon_cdsp")
def unknown(x):
    tlec.call("not_registered", dtype=tl.float32)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def wrong_count(x):
    tlec.call("Q6_V_vzero", 1)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def wrong_type(x):
    tlec.call("sqrtf", tl.load(x + tl.arange(0, 32)))


@clike(vendor="qualcomm", target="hexagon_cdsp")
def wrong_dtype(x):
    tlec.call("sqrtf", 1.0, dtype=tlec.vector)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def vector_as_scalar(x):
    tlec.call("Q6_V_vsplat_R", tlec.call("Q6_V_vzero"))


class CallInferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = tempfile.TemporaryDirectory()
        os.environ["CLIKE_CACHE_DIR"] = cls.cache.name
        cls.x = np.zeros(32, np.float32)
        row = np.zeros(1024, np.float32)
        stats = np.zeros(16, np.float32)
        image = np.zeros((16, 1024), np.float32)
        cls.norm = rms_norm_apply.compile(image, stats, row, row, image.copy(), 16, 1024, 1e-6)

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("CLIKE_CACHE_DIR", None)
        cls.cache.cleanup()

    def calls(self, module):
        return [op for op in module.walk() if op.name == ops.CALL]

    def test_norm_infers_registered_calls(self):
        found = {op.attrs["callee"]: op.result.type for op in self.calls(self.norm.module)}
        self.assertEqual(found["sqrtf"], f32)
        self.assertEqual(str(found["Q6_V_vzero"]), "!clike.opaque<HVX_Vector>")
        self.assertEqual(str(found["Q6_V_vsplat_R"]), "!clike.opaque<HVX_Vector>")
        self.assertEqual(str(found["Q6_Vsf_equals_Vqf32"]), "!clike.opaque<HVX_Vector>")
        self.assertIn("HVX_Vector zero = Q6_V_vzero();", self.norm.source)
        self.assertIn("sqrtf(", self.norm.source)

    def test_inferred_calls(self):
        kernel = inferred.compile(self.x)
        found = {op.attrs["callee"]: op.result.type for op in self.calls(kernel.module)}
        self.assertEqual(found["sqrtf"], f32)
        self.assertEqual(found["fabsf"], f32)
        self.assertEqual(str(found["Q6_V_vzero"]), "!clike.opaque<HVX_Vector>")
        self.assertIn("HVX_Vector prod = Q6_Vqf32_vmpy_VsfVsf(zero, splat);", kernel.source)

    def test_explicit_dtype_must_match(self):
        source = explicit.compile(self.x).source
        self.assertIn("sqrtf(", source)

    def test_scalar_argument_is_cast(self):
        kernel = scalar_cast.compile(self.x, 4)
        self.assertTrue(any(op.name == ops.CAST for op in kernel.module.walk()))
        self.assertIn("sqrtf(", kernel.source)

    def test_rejected(self):
        with self.assertRaises(ParseError):
            unknown.compile(self.x)
        with self.assertRaises(ParseError):
            wrong_count.compile(self.x)
        with self.assertRaises(ParseError):
            wrong_type.compile(self.x)
        with self.assertRaises(ParseError):
            wrong_dtype.compile(self.x)
        with self.assertRaises(ParseError):
            vector_as_scalar.compile(self.x)


if __name__ == "__main__":
    unittest.main()
