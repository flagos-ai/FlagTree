"""Check runtime-length arrays, while tensors keep static tl value semantics."""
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
from triton.experimental.clike.ir.printer import to_string  # noqa: E402


@clike(vendor="qualcomm", target="hexagon_cdsp")
def copy_scalar(src, dst, N):
    buf = tlec.array(tl.float32, N)
    for i in tl.range(N):
        buf[i] = tl.load(src + i)
    for i in tl.range(N):
        tl.store(dst + i, buf[i])


@clike(vendor="qualcomm", target="hexagon_cdsp")
def copy_tile(src, dst, N, TILE: tl.constexpr):
    buf = tlec.array(tl.float32, N)
    for start in tl.range(0, N, TILE):
        offs = start + tl.arange(0, TILE)
        tile = tl.load(src + offs)
        tl.store(buf + offs, tile)
        tl.store(dst + offs, tl.load(buf + offs))


@clike(vendor="qualcomm", target="hexagon_cdsp")
def static_regs(x):
    regs = tlec.array(tlec.vector, 4)
    regs[0] = tlec.to_vector(tl.load(x + tl.arange(0, 32)))
    tl.store(x + tl.arange(0, 32), tlec.from_vector(regs[0], tl.float32, 32))


@clike(vendor="qualcomm", target="hexagon_cdsp")
def runtime_arange(x, N):
    tl.store(x + tl.arange(0, N), tl.load(x + tl.arange(0, N)))


@clike(vendor="qualcomm", target="hexagon_cdsp")
def runtime_from_vector(x, N):
    vec = tlec.to_vector(tl.load(x + tl.arange(0, 32)))
    tl.store(x + tl.arange(0, 32), tlec.from_vector(vec, tl.float32, N))


@clike(vendor="qualcomm", target="hexagon_cdsp")
def zero_extent(x):
    tlec.array(tl.float32, 0)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def float_extent(x):
    tlec.array(tl.float32, 1.5)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def tensor_extent(x):
    tlec.array(tl.float32, tl.arange(0, 32))


@clike(vendor="qualcomm", target="hexagon_cdsp")
def dynamic_2d(x, N):
    tlec.array(tl.float32, N, 4)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def static_dynamic(x, N):
    tlec.array(tl.float32, N, static=True)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def alloc_as_array(x):
    tlec.alloc(tlec.vector, 4)


class DynamicArrayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = tempfile.TemporaryDirectory()
        os.environ["CLIKE_CACHE_DIR"] = cls.cache.name
        cls.src16 = np.zeros(16, np.float32)
        cls.dst16 = np.zeros(16, np.float32)
        cls.src64 = np.zeros(64, np.float32)
        cls.dst64 = np.zeros(64, np.float32)
        cls.x = np.zeros(32, np.float32)

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("CLIKE_CACHE_DIR", None)
        cls.cache.cleanup()

    def test_runtime_length_is_a_storage_extent(self):
        kernel = copy_scalar.compile(self.src16, self.dst16, 16)
        text = to_string(kernel.module)
        self.assertIn("!clike.array<?xf32>", text)
        var = next(op for op in kernel.module.walk() if op.name == ops.VAR)
        self.assertEqual(len(var.operands), 1)
        self.assertEqual(str(var.operands[0].type), "i32")
        self.assertIn("float *buf = static_cast<float *>(clike_alloc((size_t)(N) * sizeof(float)));",
                      kernel.source)
        self.assertIn("clike_free(buf);", kernel.source)
        self.assertIn("buf[i]", kernel.source)

    def test_same_kernel_reuses_source_for_new_length(self):
        first = copy_scalar.compile(self.src16, self.dst16, 16)
        second = copy_scalar.compile(self.src64, self.dst64, 64)
        self.assertEqual(first.source, second.source)
        tiled = copy_tile.compile(self.src64, self.dst64, 64, TILE=32)
        again = copy_tile.compile(self.src16, self.dst16, 32, TILE=32)
        self.assertEqual(tiled.source, again.source)
        self.assertIn("reinterpret_cast<HVX_UVector *>((buf + start))", tiled.source)

    def test_static_array_and_tensor_stay_compile_time(self):
        source = static_regs.compile(self.x).source
        self.assertIn("HVX_Vector regs[4];", source)
        self.assertNotIn("clike_alloc", source)
        image = np.zeros((16, 1024), np.float32)
        row = np.zeros(1024, np.float32)
        stats = np.zeros(16, np.float32)
        norm = rms_norm_apply.compile(image, stats, row, row, image.copy(), 16, 1024, 1e-6)
        self.assertIn("HVX_Vector x[4];", norm.source)
        self.assertNotIn("clike_alloc((size_t)(N)", norm.source)

    def test_rejected(self):
        with self.assertRaises(ParseError):
            runtime_arange.compile(self.x, 32)
        with self.assertRaises(ParseError):
            runtime_from_vector.compile(self.x, 32)
        with self.assertRaises(ParseError):
            zero_extent.compile(self.x)
        with self.assertRaises(ParseError):
            float_extent.compile(self.x)
        with self.assertRaises(ParseError):
            tensor_extent.compile(self.x)
        with self.assertRaises(ParseError):
            dynamic_2d.compile(self.x, 8)
        with self.assertRaises(ParseError):
            static_dynamic.compile(self.x, 8)
        with self.assertRaises(ParseError):
            alloc_as_array.compile(self.x)


if __name__ == "__main__":
    unittest.main()
