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
"""Frontend and runtime tests for TLE C-interoperable struct/array types."""

import ctypes

import pytest
import triton
import triton.language as tl

try:
    import triton.experimental.tle.language as tle
except Exception as exc:  # pragma: no cover - backend without the TLE package
    pytest.skip(f"TLE language package is not available: {exc}", allow_module_level=True)

from triton._filecheck import run_parser
from triton.runtime.jit import MockTensor


@tle.struct_type
class Inner(ctypes.Structure):
    _fields_ = [("a", ctypes.c_int32), ("b", ctypes.c_float)]


@tle.struct_type
class Outer(ctypes.Structure):
    _fields_ = [("inner", Inner), ("n", ctypes.c_uint32)]


@tle.struct_type
class WithArray(ctypes.Structure):
    _fields_ = [("arr", Inner * 2), ("n", ctypes.c_uint32)]


@tle.struct_type
class PointerField(ctypes.Structure):
    _fields_ = [("data", ctypes.POINTER(ctypes.c_float)), ("n", ctypes.c_int32)]


def _parser_target():
    try:
        from triton.runtime import driver
        target = driver.active.get_current_target()
        if target is not None:
            return target
    except Exception:
        pass
    from triton._filecheck import stub_target
    return stub_target


def _ir(kernel_fn, args):
    return run_parser(kernel_fn, args=args, target=_parser_target()).str_nodebug()


def _runtime_device():
    try:
        import torch
        from triton.runtime import driver
        device = driver.active.get_active_torch_device()
        torch.empty(1, device=device)
        return torch, device
    except Exception as exc:
        pytest.skip(f"no runtime device for custom-types test: {exc}")


def test_layout_and_signature():
    st = Inner._triton_struct_type
    assert st.fields == (("a", tl.int32, 0), ("b", tl.float32, 4))
    assert st.size == 8
    assert st.align == 4
    parsed = tle.parse_signature(st.signature())
    assert parsed == st

    outer = Outer._triton_struct_type
    assert outer.field("inner")[2] == 0
    assert outer.field("n")[2] == Inner._triton_struct_type.size
    assert tle.struct_signature(Outer) == outer.signature()


def test_to_device_roundtrip_without_torch():
    source = Inner(a=7, b=1.5)
    buf = bytearray(Inner._triton_struct_type.size)
    view = source.to_device(buffer=buf)
    assert bytes(view.buffer) == ctypes.string_at(ctypes.addressof(source), len(buf))
    out = tle.from_device(view)
    assert out.a == 7
    assert out.b == pytest.approx(1.5)
    assert view.signature == Inner.tle_signature


def test_parser_scalar_field_and_store():

    @triton.jit
    def kernel(buf, S: tl.constexpr, out):
        view = tle.struct_ptr(buf, S)
        tl.store(out, view.a)
        view.a = view.a + 1

    ir = _ir(kernel, [MockTensor(tl.uint8), Inner.tle_signature, MockTensor(tl.int32)])
    assert "tt.load" in ir
    assert "tt.store" in ir
    assert "addptr" in ir


def test_parser_nested_struct():

    @triton.jit
    def kernel(buf, S: tl.constexpr, out):
        view = tle.struct_ptr(buf, S)
        tl.store(out, view.inner.a)

    ir = _ir(kernel, [MockTensor(tl.uint8), Outer.tle_signature, MockTensor(tl.int32)])
    assert "tt.load" in ir
    assert "addptr" in ir


def test_parser_array_element_read_and_write():

    @triton.jit
    def kernel(buf, S: tl.constexpr, out):
        view = tle.struct_ptr(buf, S)
        value = view.arr[1].a
        tl.store(out, value)
        view.arr[0].a = value

    ir = _ir(kernel, [MockTensor(tl.uint8), WithArray.tle_signature, MockTensor(tl.int32)])
    assert "tt.load" in ir
    assert "tt.store" in ir
    assert "mul" in ir  # index * sizeof(element)


def test_parser_pointer_field():

    @triton.jit
    def kernel(buf, S: tl.constexpr, out, offs):
        view = tle.struct_ptr(buf, S)
        loaded = tl.load(view.data + offs)
        tl.store(out, loaded)
        view.data = view.data + 1

    ir = _ir(kernel, [MockTensor(tl.uint8), PointerField.tle_signature, MockTensor(tl.float32), MockTensor(tl.int32)])
    assert "tt.load" in ir
    assert "tt.store" in ir


def test_runtime_scalar_field():
    torch, device = _runtime_device()
    source = Inner(a=11, b=2.0)
    view = tle.to_device(source, device)
    out = torch.zeros(1, dtype=torch.int32, device=device)

    @triton.jit
    def kernel(buf, S: tl.constexpr, out):
        v = tle.struct_ptr(buf, S)
        tl.store(out, v.a)
        v.a = v.a + 1

    kernel[(1, )](view.buffer, view.signature, out)
    assert int(out.item()) == 11
    assert tle.from_device(view).a == 12


def test_runtime_array_and_nested():
    torch, device = _runtime_device()
    source = WithArray()
    source.n = 5
    source.arr[0] = Inner(a=3, b=0.5)
    source.arr[1] = Inner(a=9, b=1.5)
    view = tle.to_device(source, device)
    out = torch.zeros(1, dtype=torch.int32, device=device)

    @triton.jit
    def kernel(buf, S: tl.constexpr, out):
        v = tle.struct_ptr(buf, S)
        tl.store(out, v.arr[1].a)
        v.arr[0].a = v.arr[1].a

    kernel[(1, )](view.buffer, view.signature, out)
    assert int(out.item()) == 9
    assert tle.from_device(view).arr[0].a == 9


def test_runtime_pointer_field():
    torch, device = _runtime_device()
    n = 16
    src = torch.arange(1, n + 1, dtype=torch.float32, device=device)
    dst = torch.empty(n, dtype=torch.float32, device=device)

    source = PointerField()
    source.data = ctypes.cast(src.data_ptr(), ctypes.POINTER(ctypes.c_float))
    source.n = n
    view = tle.to_device(source, device)

    @triton.jit
    def kernel(buf, S: tl.constexpr, dst, n):
        v = tle.struct_ptr(buf, S)
        offs = tl.arange(0, 16)
        tl.store(dst + offs, tl.load(v.data + offs), mask=offs < n)

    kernel[(1, )](view.buffer, view.signature, dst, n)
    assert torch.equal(dst, src)
