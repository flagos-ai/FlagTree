"""Check which names a parallel scope can see, and which names it hides."""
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
from triton.experimental.clike.ir import Module, ops, verify  # noqa: E402
from triton.experimental.clike.ir.builder import Builder  # noqa: E402
from triton.experimental.clike.ir.types import PtrType, f32, i32  # noqa: E402
from triton.experimental.clike.ir.verifier import VerificationError  # noqa: E402


@clike(vendor="qualcomm", target="hexagon_cdsp")
def see_outer(x, n):
    buf = tlec.array(tl.float32, 4)
    workers = tlec.threads()
    with tlec.scope(workers[0:4]) as tid:
        buf[tid] = n
        tl.store(x + tid, buf[tid])
    tlec.join(workers[0:4])
    tl.store(x, n)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def see_inner(x):
    workers = tlec.threads()
    with tlec.scope(workers[0:4]) as tid:
        local = tid
        buf = tlec.array(tl.float32, 4)
        buf[tid] = local
        tl.store(x + tid, buf[tid])
    tlec.join(workers[0:4])


@clike(vendor="qualcomm", target="hexagon_cdsp")
def sequential_scopes(x, n):
    workers = tlec.threads()
    with tlec.scope(workers[0:4]) as tid:
        tl.store(x + tid, n)
    tlec.join(workers[0:4])
    with tlec.scope(workers[0:4]) as tid:
        tl.store(x + tid, n)
    tlec.join(workers[0:4])


@clike(vendor="qualcomm", target="hexagon_cdsp")
def rebind_outer(x, n):
    workers = tlec.threads()
    with tlec.scope(workers[0:4]) as tid:
        n = tid
        tl.store(x + tid, n)
    tlec.join(workers[0:4])
    tl.store(x, n)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def use_tid_after(x):
    workers = tlec.threads()
    with tlec.scope(workers[0:4]) as tid:
        tl.store(x + tid, 1.0)
    tlec.join(workers[0:4])
    tl.store(x, tid)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def use_inner_before_join(x):
    workers = tlec.threads()
    with tlec.scope(workers[0:4]) as tid:
        local = tid
        tl.store(x + tid, local)
    tl.store(x, local)
    tlec.join(workers[0:4])


@clike(vendor="qualcomm", target="hexagon_cdsp")
def use_inner_after_join(x):
    workers = tlec.threads()
    with tlec.scope(workers[0:4]) as tid:
        buf = tlec.array(tl.float32, 4)
        buf[tid] = 1.0
    tlec.join(workers[0:4])
    tl.store(x, buf[0])


@clike(vendor="qualcomm", target="hexagon_cdsp")
def sibling_local(x):
    workers = tlec.threads()
    with tlec.scope(workers[0:4]) as tid:
        local = tid
        tl.store(x + tid, local)
    tlec.join(workers[0:4])
    with tlec.scope(workers[0:4]) as tid:
        tl.store(x + tid, local)
    tlec.join(workers[0:4])


@clike(vendor="qualcomm", target="hexagon_cdsp")
def missing_name(x):
    workers = tlec.threads()
    with tlec.scope(workers[0:4]) as tid:
        tl.store(x + tid, missing)
    tlec.join(workers[0:4])


@clike(vendor="qualcomm", target="hexagon_cdsp")
def loop_index_after(x):
    for i in tl.range(4):
        tl.store(x + i, 1.0)
    tl.store(x, i)


class ScopeVisibilityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = tempfile.TemporaryDirectory()
        os.environ["CLIKE_CACHE_DIR"] = cls.cache.name
        cls.x = np.zeros(4, np.float32)

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("CLIKE_CACHE_DIR", None)
        cls.cache.cleanup()

    def test_outer_names_and_storage_are_visible(self):
        source = see_outer.compile(self.x, 1.5).source
        self.assertIn("clike::start(0, 4, tid_body);", source)
        self.assertIn("float buf[4];", source)
        self.assertIn("buf[", source)

    def test_inner_names_are_visible_inside_scope(self):
        source = see_inner.compile(self.x).source
        self.assertIn("float buf[4];", source)
        self.assertIn("clike::join(0, 4);", source)

    def test_later_scope_still_sees_outer_names(self):
        source = sequential_scopes.compile(self.x, 2.0).source
        self.assertEqual(source.count("clike::start(0, 4,"), 2)

    def test_outer_name_stays_visible_after_inner_rebind(self):
        kernel = rebind_outer.compile(self.x, 3.0)
        self.assertIn("tt.store", str(kernel.module))
        stores = [op for op in kernel.module.walk() if op.name == ops.STORE]
        self.assertEqual(stores[-1].operand(1).name_hint, "n")

    def test_rejected(self):
        with self.assertRaisesRegex(ParseError, "not visible here"):
            use_tid_after.compile(self.x)
        with self.assertRaisesRegex(ParseError, "not visible here"):
            use_inner_before_join.compile(self.x)
        with self.assertRaisesRegex(ParseError, "not visible here"):
            use_inner_after_join.compile(self.x)
        with self.assertRaisesRegex(ParseError, "not visible here"):
            sibling_local.compile(self.x)
        with self.assertRaisesRegex(ParseError, "undefined name"):
            missing_name.compile(self.x)
        with self.assertRaisesRegex(ParseError, "not visible here"):
            loop_index_after.compile(self.x)

    def test_ir_rejects_value_leaving_scope(self):
        module = Module({"vendor": "qualcomm", "target": "hexagon_cdsp"})
        func = ops.make_func("leak", [PtrType(f32)], arg_names=["x"])
        module.body.append(func)
        builder = Builder(func.body)
        x = ops.func_arguments(func)[0]
        scope = ops.make_scope(builder, 1, 1)
        with builder.at_end(scope.body):
            inner = ops.const(builder, 1, i32)
            ops.make_yield(builder)
        ops.join(builder, 1, 1)
        ops.store(builder, x, ops.cast(builder, inner, f32))
        ops.make_return(builder)
        with self.assertRaisesRegex(VerificationError, "not visible here"):
            verify(module)


if __name__ == "__main__":
    unittest.main()
