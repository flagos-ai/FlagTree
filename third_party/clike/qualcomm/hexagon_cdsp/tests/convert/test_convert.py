"""Check destination-driven tensor/vector conversion and rejected mismatches."""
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


@tlec.struct
class Slot:
    value: tlec.vector


@clike(vendor="qualcomm", target="hexagon_cdsp")
def assign_tile(x):
    regs = tlec.array(tlec.vector, 1)
    regs[0] = tl.load(x + tl.arange(0, 32))
    tl.store(x + tl.arange(0, 32), regs[0])


@clike(vendor="qualcomm", target="hexagon_cdsp")
def annotated(x):
    v: tlec.vector = tl.load(x + tl.arange(0, 32))
    tl.store(x + tl.arange(0, 32), v)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def call_tile(x):
    tile = tl.load(x + tl.arange(0, 32))
    zero = tlec.call("Q6_V_vzero")
    prod = tlec.call("Q6_Vqf32_vmpy_VsfVsf", tile, zero)
    tl.store(x + tl.arange(0, 32), prod)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def name_keeps_tensor(x):
    tile = tl.load(x + tl.arange(0, 32))
    tl.store(x + tl.arange(0, 32), tile)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def name_then_assign(x):
    tile = tl.load(x + tl.arange(0, 32))
    regs = tlec.array(tlec.vector, 1)
    regs[0] = tile
    tl.store(x + tl.arange(0, 32), regs[0])


@clike(vendor="qualcomm", target="hexagon_cdsp")
def field_tile(x):
    slot = tlec.alloc(Slot)
    slot.value = tl.load(x + tl.arange(0, 32))
    tl.store(x + tl.arange(0, 32), slot.value)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def assign_f16(x):
    regs = tlec.array(tlec.vector, 1)
    regs[0] = tl.load(x + tl.arange(0, 64))
    tl.store(x + tl.arange(0, 64), regs[0])


@clike(vendor="qualcomm", target="hexagon_cdsp")
def explicit_still_works(x):
    regs = tlec.array(tlec.vector, 1)
    regs[0] = tlec.to_vector(tl.load(x + tl.arange(0, 32)))
    tl.store(x + tl.arange(0, 32), tlec.from_vector(regs[0], tl.float32, 32))


@clike(vendor="qualcomm", target="hexagon_cdsp")
def short_assign(x):
    regs = tlec.array(tlec.vector, 1)
    regs[0] = tl.load(x + tl.arange(0, 16))


@clike(vendor="qualcomm", target="hexagon_cdsp")
def short_store(x):
    regs = tlec.array(tlec.vector, 1)
    regs[0] = tl.load(x + tl.arange(0, 32))
    tl.store(x + tl.arange(0, 16), regs[0])


@clike(vendor="qualcomm", target="hexagon_cdsp")
def short_call(x):
    tlec.call("Q6_Vqf32_vmpy_VsfVsf", tl.load(x + tl.arange(0, 16)), tlec.call("Q6_V_vzero"))


@clike(vendor="qualcomm", target="hexagon_cdsp")
def short_f16(x):
    regs = tlec.array(tlec.vector, 1)
    regs[0] = tl.load(x + tl.arange(0, 32))


@clike(vendor="qualcomm", target="hexagon_cdsp")
def scalar_store_vector(x):
    regs = tlec.array(tlec.vector, 1)
    regs[0] = tl.load(x + tl.arange(0, 32))
    tl.store(x, regs[0])


@clike(vendor="qualcomm", target="hexagon_cdsp")
def scalar_field_vector(x):
    slot = tlec.alloc(Slot)
    slot.value = 1.0
    tl.store(x, 0.0)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def tensor_into_scalar_array(x):
    buf = tlec.array(tl.float32, 4)
    buf[0] = tl.load(x + tl.arange(0, 32))
    tl.store(x, buf[0])


@clike(vendor="qualcomm", target="hexagon_cdsp")
def annotated_short(x):
    v: tlec.vector = tl.load(x + tl.arange(0, 16))
    tl.store(x + tl.arange(0, 32), v)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def short_field(x):
    slot = tlec.alloc(Slot)
    slot.value = tl.load(x + tl.arange(0, 16))
    tl.store(x + tl.arange(0, 32), slot.value)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def const_into_vector(x):
    regs = tlec.array(tlec.vector, 1)
    regs[0] = 1.0
    tl.store(x + tl.arange(0, 32), regs[0])


class ConvertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = tempfile.TemporaryDirectory()
        os.environ["CLIKE_CACHE_DIR"] = cls.cache.name
        cls.x = np.zeros(32, np.float32)
        cls.h = np.zeros(64, np.float16)

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("CLIKE_CACHE_DIR", None)
        cls.cache.cleanup()

    def names(self, kernel, name):
        return [op for op in kernel.module.walk() if op.name == name]

    def test_assign_and_store_insert_conversion(self):
        kernel = assign_tile.compile(self.x)
        self.assertEqual(len(self.names(kernel, ops.TO_NATIVE)), 1)
        self.assertEqual(len(self.names(kernel, ops.FROM_NATIVE)), 1)
        self.assertIn("HVX_Vector regs[1];", kernel.source)
        self.assertIn("reinterpret_cast<HVX_UVector *>", kernel.source)

    def test_annotated_name_uses_left_type(self):
        kernel = annotated.compile(self.x)
        self.assertEqual(len(self.names(kernel, ops.TO_NATIVE)), 1)
        self.assertEqual(len(self.names(kernel, ops.FROM_NATIVE)), 1)
        self.assertIn("!clike.opaque<HVX_Vector>", str(kernel.module))

    def test_call_converts_matching_tensor_argument(self):
        kernel = call_tile.compile(self.x)
        self.assertEqual(len(self.names(kernel, ops.TO_NATIVE)), 1)
        self.assertEqual(len(self.names(kernel, ops.FROM_NATIVE)), 1)
        self.assertIn("Q6_Vqf32_vmpy_VsfVsf", kernel.source)

    def test_unannotated_name_keeps_tensor(self):
        kernel = name_keeps_tensor.compile(self.x)
        self.assertEqual(self.names(kernel, ops.TO_NATIVE), [])
        self.assertEqual(self.names(kernel, ops.FROM_NATIVE), [])
        self.assertIn("tensor<32xf32>", str(kernel.module))

    def test_name_converts_when_destination_is_known(self):
        kernel = name_then_assign.compile(self.x)
        self.assertEqual(len(self.names(kernel, ops.TO_NATIVE)), 1)
        self.assertEqual(len(self.names(kernel, ops.FROM_NATIVE)), 1)
        self.assertIn("tensor<32xf32>", str(kernel.module))

    def test_struct_field_converts_matching_tensor(self):
        kernel = field_tile.compile(self.x)
        self.assertEqual(len(self.names(kernel, ops.TO_NATIVE)), 1)
        self.assertEqual(len(self.names(kernel, ops.FROM_NATIVE)), 1)
        self.assertIn("HVX_Vector value;", kernel.source)

    def test_f16_tile_fills_one_vector(self):
        kernel = assign_f16.compile(self.h)
        self.assertEqual(len(self.names(kernel, ops.TO_NATIVE)), 1)
        self.assertEqual(len(self.names(kernel, ops.FROM_NATIVE)), 1)

    def test_explicit_conversion_still_works(self):
        kernel = explicit_still_works.compile(self.x)
        self.assertEqual(len(self.names(kernel, ops.TO_NATIVE)), 1)
        self.assertEqual(len(self.names(kernel, ops.FROM_NATIVE)), 1)

    def test_rejected(self):
        with self.assertRaises(ParseError):
            short_assign.compile(self.x)
        with self.assertRaises(ParseError):
            short_store.compile(self.x)
        with self.assertRaises(ParseError):
            short_call.compile(self.x)
        with self.assertRaises(ParseError):
            short_f16.compile(self.h)
        with self.assertRaises(ParseError):
            scalar_store_vector.compile(self.x)
        with self.assertRaises(ParseError):
            scalar_field_vector.compile(self.x)
        with self.assertRaises(ParseError):
            tensor_into_scalar_array.compile(self.x)
        with self.assertRaises(ParseError):
            annotated_short.compile(self.x)
        with self.assertRaises(ParseError):
            short_field.compile(self.x)
        with self.assertRaises(ParseError):
            const_into_vector.compile(self.x)


if __name__ == "__main__":
    unittest.main()
