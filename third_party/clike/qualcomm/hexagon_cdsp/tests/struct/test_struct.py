"""Check struct declaration, field access, codegen and rejected uses."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[3])]
import standalone  # noqa: E402

standalone.install()

import triton.language as tl  # noqa: E402
from triton.clike_backends.qualcomm.hexagon_cdsp import language as tlec  # noqa: E402
from triton.experimental.clike import clike  # noqa: E402
from triton.experimental.clike.ast.parser import ParseError  # noqa: E402
from triton.experimental.clike.ir import ops  # noqa: E402
from triton.experimental.clike.ir.printer import to_string  # noqa: E402
from triton.experimental.clike.ir.types import TensorType, f32  # noqa: E402


@tlec.struct
class RowStats:
    energy: tl.float32
    skipped: tl.int32


@tlec.struct
class Pair:
    stats: RowStats
    tag: tl.int32


@clike(vendor="qualcomm", target="hexagon_cdsp")
def record(out, energy, skip):
    stats = tlec.alloc(RowStats, {})
    stats.energy = energy
    stats.skipped = skip
    tl.store(out, stats.energy)
    tl.store(out + 1, tlec.cast(stats.skipped, tl.float32))


@clike(vendor="qualcomm", target="hexagon_cdsp")
def nested(out):
    pair = tlec.alloc(Pair, {})
    pair.stats.energy = 2.5
    pair.tag = 7
    tl.store(out, pair.stats.energy)
    tl.store(out + 1, tlec.cast(pair.tag, tl.float32))


@clike(vendor="qualcomm", target="hexagon_cdsp")
def copy_struct(out):
    stats = tlec.alloc(RowStats, {})
    other = stats
    tl.store(out, other.energy)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def assign_struct(out):
    stats = tlec.alloc(RowStats, {})
    other = tlec.alloc(RowStats, {})
    stats = other
    tl.store(out, stats.energy)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def unknown_field(out):
    stats = tlec.alloc(RowStats, {})
    tl.store(out, stats.missing)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def wrong_field_type(out):
    stats = tlec.alloc(RowStats, {})
    stats.energy = tlec.call("Q6_V_vzero")
    tl.store(out, 0.0)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def bad_init(out):
    stats = tlec.alloc(RowStats, init=0)
    tl.store(out, stats.energy)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def missing_extent(out):
    buf = tlec.array(tl.float32)
    tl.store(out, 0.0)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def struct_extent(out):
    stats = tlec.alloc(RowStats, 4)
    tl.store(out, stats.energy)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def mixed(out, N):
    stats = tlec.alloc(RowStats, {})
    buf = tlec.array(tl.float32, N)
    stats.energy = 1.5
    buf[0] = stats.energy
    tl.store(out, buf[0])


class StructTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = tempfile.TemporaryDirectory()
        os.environ["CLIKE_CACHE_DIR"] = cls.cache.name
        cls.out = np.zeros(2, np.float32)

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("CLIKE_CACHE_DIR", None)
        cls.cache.cleanup()

    def test_fields_and_codegen(self):
        kernel = record.compile(self.out, 1.5, 1)
        text = to_string(kernel.module)
        self.assertIn("!clike.struct<RowStats>", text)
        self.assertIn("clike.struct @RowStats", text)
        self.assertTrue(any(op.name == ops.VAR for op in kernel.module.walk()))
        self.assertTrue(any(op.name == ops.FIELD for op in kernel.module.walk()))
        source = kernel.source
        self.assertIn("struct RowStats {", source)
        self.assertIn("float energy;", source)
        self.assertIn("int32_t skipped;", source)
        self.assertIn("RowStats stats = {};", source)
        self.assertIn("stats.energy =", source)
        self.assertIn("stats.skipped =", source)
        self.assertNotIn("clike_alloc", source)

    def test_nested_struct_fields(self):
        source = nested.compile(self.out).source
        self.assertIn("struct Pair {", source)
        self.assertIn("RowStats stats;", source)
        self.assertIn("pair.stats.energy =", source)
        self.assertIn("pair.tag =", source)

    def test_rejected(self):
        with self.assertRaises(ParseError):
            copy_struct.compile(self.out)
        with self.assertRaises(ParseError):
            assign_struct.compile(self.out)
        with self.assertRaises(ParseError):
            unknown_field.compile(self.out)
        with self.assertRaises(ParseError):
            wrong_field_type.compile(self.out)
        with self.assertRaises(ParseError):
            bad_init.compile(self.out)
        with self.assertRaises(ParseError):
            missing_extent.compile(self.out)
        with self.assertRaises(ParseError):
            struct_extent.compile(self.out)

    def test_mixed_alloc_codegen(self):
        source = mixed.compile(self.out, 4).source
        self.assertIn("RowStats stats = {};", source)
        self.assertIn("float *buf = static_cast<float *>(clike_alloc((size_t)(N) * sizeof(float)));",
                      source)
        self.assertIn("clike_free(buf);", source)
        self.assertIn("stats.energy =", source)
        self.assertIn("buf[int32_t(0)] =", source)

    def test_tensor_field_is_rejected(self):
        with self.assertRaises(TypeError):
            @tlec.struct
            class Bad:
                tile: TensorType((32,), f32)


if __name__ == "__main__":
    unittest.main()
