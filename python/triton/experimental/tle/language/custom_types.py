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
"""C-interoperable struct/array types for TLE kernels.

The host describes a struct once with ``ctypes``; :func:`struct_type` records
its byte layout.  A kernel receives a byte buffer plus the struct signature and
opens a typed view with :func:`struct_ptr`.  Field and element access then use
ordinary attribute/subscript syntax::

    @tle.struct_type
    class Params(ctypes.Structure):
        _fields_ = [("n", ctypes.c_int32), ("data", ctypes.POINTER(ctypes.c_float))]

    @triton.jit
    def kernel(buf, S: tl.constexpr):
        view = tle.struct_ptr(buf, S)
        n = view.n
        x = tl.load(view.data + tl.arange(0, 16))
        view.n = n + 1

Everything lowers to ordinary ``tt.addptr``/``tt.cast``/``tt.load``/
``tt.store`` operations in the Python frontend, so the feature needs no new IR
dialect, pass, or native Triton hook.  See
``third_party/tle/docs/custom-types/RFC.md``.
"""

from __future__ import annotations

import ast
import ctypes
import inspect
from typing import Any, List, Optional, Tuple

import triton.language as tl
import triton.language.core as _core

# ---------------------------------------------------------------------------
# ctypes -> Triton mapping
# ---------------------------------------------------------------------------

_CTYPES_SCALAR_MAP = {
    ctypes.c_bool: "int1",
    ctypes.c_byte: "int8",
    ctypes.c_int8: "int8",
    ctypes.c_ubyte: "uint8",
    ctypes.c_uint8: "uint8",
    ctypes.c_short: "int16",
    ctypes.c_int16: "int16",
    ctypes.c_ushort: "uint16",
    ctypes.c_uint16: "uint16",
    ctypes.c_int: "int32",
    ctypes.c_int32: "int32",
    ctypes.c_uint: "uint32",
    ctypes.c_uint32: "uint32",
    ctypes.c_longlong: "int64",
    ctypes.c_int64: "int64",
    ctypes.c_ulonglong: "uint64",
    ctypes.c_uint64: "uint64",
    ctypes.c_float: "float32",
    ctypes.c_double: "float64",
}

_DTYPE_TOKEN = {
    "int1": "i1",
    "int8": "i8",
    "int16": "i16",
    "int32": "i32",
    "int64": "i64",
    "uint8": "u8",
    "uint16": "u16",
    "uint32": "u32",
    "uint64": "u64",
    "fp16": "fp16",
    "bf16": "bf16",
    "fp32": "fp32",
    "fp64": "fp64",
}
_TOKEN_TO_CORE_ATTR = {
    "i1": "int1",
    "i8": "int8",
    "i16": "int16",
    "i32": "int32",
    "i64": "int64",
    "u8": "uint8",
    "u16": "uint16",
    "u32": "uint32",
    "u64": "uint64",
    "fp16": "float16",
    "bf16": "bfloat16",
    "fp32": "float32",
    "fp64": "float64",
}


def _is_structure(ct: Any) -> bool:
    return isinstance(ct, type) and issubclass(ct, ctypes.Structure)


def _classify_ctype(ct: Any, path: str) -> "_core.base_type":
    if ct in _CTYPES_SCALAR_MAP:
        return getattr(_core, _CTYPES_SCALAR_MAP[ct])

    if ct is ctypes.c_void_p:
        return _core.pointer_type(_core.int8)

    pointer_base = getattr(ctypes, "_Pointer", None)
    if pointer_base is not None and isinstance(ct, type) and issubclass(ct, pointer_base):
        return _core.pointer_type(_classify_ctype(ct._type_, path))

    if isinstance(ct, type) and issubclass(ct, ctypes.Array):
        return _array_type(_classify_ctype(ct._type_, path), ct._length_)

    if _is_structure(ct):
        st = getattr(ct, "_triton_struct_type", None)
        if st is None:
            fields, size, align = _struct_layout(ct, path)
            st = _struct_type(fields, size, align, name=getattr(ct, "__name__", None))
        return st

    raise TypeError(f"field {path}: unsupported ctypes type {getattr(ct, '__name__', ct)!r}. "
                    "Only fixed-width C scalars, pointers, fixed-size arrays, and nested "
                    "structures are supported.")


def _struct_layout(cls: Any, path: str):
    fields: List[Tuple[str, Any, int]] = []
    for entry in cls._fields_:
        if len(entry) != 2:
            raise TypeError(f"field {path}: bitfields are not supported")
        name, ct = entry
        ty = _classify_ctype(ct, f"{path}.{name}")
        offset = getattr(cls, name).offset
        fields.append((name, ty, int(offset)))
    return fields, int(ctypes.sizeof(cls)), int(ctypes.alignment(cls))


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


class _array_type(_core.dtype):
    """A fixed-size C array ``element_ty[count]``."""

    def __init__(self, element_ty: "_core.base_type", count: int):
        if int(count) < 1:
            raise ValueError("array element count must be >= 1")
        self.element_ty = element_ty
        self.count = int(count)
        self.name = f"array<{element_ty},{self.count}>"
        self.primitive_bitwidth = type_sizeof(element_ty) * 8
        self.itemsize = type_sizeof(element_ty) * self.count

    def __eq__(self, other) -> bool:
        return isinstance(other, _array_type) and self.element_ty == other.element_ty and self.count == other.count

    def __hash__(self) -> int:
        return hash(("tle.array", self.element_ty, self.count))

    def __str__(self) -> str:
        return self.name

    __repr__ = __str__

    def mangle(self) -> str:
        return f"AR{self.count}_{self.element_ty.mangle()}"


class _struct_type(_core.dtype):
    """A C struct with an explicit byte layout."""

    def __init__(self, fields, size: int, align: int, name: Optional[str] = None):
        self.fields = tuple((str(n), t, int(o)) for (n, t, o) in fields)
        self.size = int(size)
        self.align = int(align)
        self.name = name or "struct"
        self._field_index = {n: i for i, (n, _, _) in enumerate(self.fields)}
        self.primitive_bitwidth = self.size * 8
        self.itemsize = self.size

    def field(self, name: str) -> Tuple[str, Any, int]:
        try:
            return self.fields[self._field_index[name]]
        except KeyError:
            raise KeyError(f"struct {self.name} has no field {name!r}") from None

    def __eq__(self, other) -> bool:
        return (isinstance(other, _struct_type) and self.fields == other.fields and self.size == other.size
                and self.align == other.align)

    def __hash__(self) -> int:
        return hash(("tle.struct", self.fields, self.size, self.align))

    def __str__(self) -> str:
        return f"struct<{self.name}>"

    __repr__ = __str__

    def mangle(self) -> str:
        body = "_".join(f"{n}_{t.mangle()}_{o}" for (n, t, o) in self.fields)
        return f"ST{len(self.fields)}_{body}_s{self.size}a{self.align}"

    def signature(self) -> str:
        body = ";".join(f"{n}:{_type_sig(t)}@{o}" for (n, t, o) in self.fields)
        return f"struct<{self.name}>{{{body}}};size={self.size};align={self.align}"


def type_sizeof(ty) -> int:
    """Size in bytes of a struct/array field type (host layout)."""
    if isinstance(ty, _array_type):
        return type_sizeof(ty.element_ty) * ty.count
    if isinstance(ty, _struct_type):
        return ty.size
    if isinstance(ty, _core.pointer_type):
        return 8
    bitwidth = getattr(ty, "primitive_bitwidth", None)
    if bitwidth is not None:
        return max(1, bitwidth // 8)
    raise TypeError(f"cannot compute the size of {ty!r}")


# ---------------------------------------------------------------------------
# Signature strings
# ---------------------------------------------------------------------------


def _type_sig(ty: Any) -> str:
    if isinstance(ty, _array_type):
        return f"array<{_type_sig(ty.element_ty)}[{ty.count}]>"
    if isinstance(ty, _struct_type):
        return ty.signature()
    if isinstance(ty, _core.pointer_type):
        return "*" + _type_sig(ty.element_ty)
    token = _DTYPE_TOKEN.get(getattr(ty, "name", None))
    if token is None:
        raise TypeError(f"cannot serialize field type {ty!r}")
    return token


class _SigParser:

    def __init__(self, text: str):
        self.text = text
        self.pos = 0

    def _peek(self) -> str:
        return self.text[self.pos] if self.pos < len(self.text) else ""

    def _expect(self, ch: str) -> None:
        if self._peek() != ch:
            raise ValueError(f"expected {ch!r} at position {self.pos} in {self.text!r}")
        self.pos += 1

    def _ident(self) -> str:
        start = self.pos
        while self.pos < len(self.text) and (self.text[self.pos].isalnum() or self.text[self.pos] in "_."):
            self.pos += 1
        if start == self.pos:
            raise ValueError(f"expected identifier at position {self.pos} in {self.text!r}")
        return self.text[start:self.pos]

    def _int(self) -> int:
        start = self.pos
        while self.pos < len(self.text) and self.text[self.pos].isdigit():
            self.pos += 1
        if start == self.pos:
            raise ValueError(f"expected integer at position {self.pos} in {self.text!r}")
        return int(self.text[start:self.pos])

    def parse_type(self) -> Any:
        if self._peek() == "*":
            self.pos += 1
            return _core.pointer_type(self.parse_type())
        name = self._ident()
        if self._peek() == "<":
            self._expect("<")
            if name == "array":
                element_ty = self.parse_type()
                self._expect("[")
                count = self._int()
                self._expect("]")
                self._expect(">")
                return _array_type(element_ty, count)
            if name == "struct":
                label = self._ident()
                self._expect(">")
                return self._parse_struct_body(label)
            raise ValueError(f"unknown parameterized type {name!r}")
        token = _TOKEN_TO_CORE_ATTR.get(name)
        if token is None:
            raise ValueError(f"unknown type token {name!r} in {self.text!r}")
        return getattr(_core, token)

    def _parse_struct_body(self, label: str) -> _struct_type:
        self._expect("{")
        fields: List[Tuple[str, Any, int]] = []
        if self._peek() != "}":
            while True:
                field_name = self._ident()
                self._expect(":")
                field_ty = self.parse_type()
                self._expect("@")
                offset = self._int()
                fields.append((field_name, field_ty, offset))
                if self._peek() == ";":
                    self.pos += 1
                    continue
                break
        self._expect("}")
        size = align = None
        if self.text.startswith(";size=", self.pos):
            self.pos += len(";size=")
            size = self._int()
        if self.text.startswith(";align=", self.pos):
            self.pos += len(";align=")
            align = self._int()
        if size is None:
            raise ValueError(f"struct signature missing ;size= in {self.text!r}")
        if align is None:
            align = max((t.align for (_, t, _) in fields if hasattr(t, "align")), default=1)
        return _struct_type(fields, size, align, name=label)


def parse_signature(text: str) -> "_core.base_type":
    """Parse a struct/array signature produced by :meth:`_struct_type.signature`."""
    parser = _SigParser(text)
    ty = parser.parse_type()
    if parser.pos != len(text):
        raise ValueError(f"trailing characters in signature {text!r}")
    return ty


def _as_struct_type(value) -> _struct_type:
    value = _core._unwrap_if_constexpr(value)
    if isinstance(value, _struct_type):
        return value
    if isinstance(value, str):
        ty = parse_signature(value)
        if not isinstance(ty, _struct_type):
            raise TypeError(f"expected a struct signature, got {value!r}")
        return ty
    st = getattr(value, "_triton_struct_type", None)
    if isinstance(st, _struct_type):
        return st
    raise TypeError("expected a class decorated with @tle.struct_type, a struct type, or its signature")


# ---------------------------------------------------------------------------
# Frontend lowering helpers (ordinary tt.addptr / tt.cast / tt.load / tt.store)
# ---------------------------------------------------------------------------


def _cast(semantic, value, ty):
    return semantic.cast(value, ty)


def _byte_ptr(semantic, ptr):
    if isinstance(ptr, _StructPtr):
        return ptr.base
    if isinstance(ptr, _ArrayPtr):
        return ptr.base
    ty = getattr(ptr, "type", None)
    if isinstance(ty, _core.pointer_type) and ty.element_ty == _core.int8:
        return ptr
    return _cast(semantic, ptr, _core.pointer_type(_core.int8))


def _offset_ptr(semantic, p8, offset: int):
    if offset == 0:
        return p8
    off = semantic.full([], offset, _core.int64)
    return semantic.add(p8, off, sanitize_overflow=False)


def _index_tensor(semantic, index):
    index = _core._unwrap_if_constexpr(index)
    if isinstance(index, tl.tensor):
        return _cast(semantic, index, _core.int64)
    return semantic.full([], index, _core.int64)


def _load(semantic, ptr):
    # Backends carry slightly different TritonSemantic.load signatures: core
    # has flagtree_hints, Iluvatar has stride, MetaX has smem_hints, and some
    # spec copies are the plain upstream signature.  Pass only what this
    # semantic accepts.
    try:
        params = inspect.signature(semantic.load).parameters
    except (TypeError, ValueError):
        params = {}
    kwargs = {
        "boundary_check": (),
        "padding_option": "",
        "cache_modifier": "",
        "eviction_policy": "",
        "is_volatile": False,
    }
    if "stride" in params:
        kwargs["stride"] = None
    if "flagtree_hints" in params:
        kwargs["flagtree_hints"] = ""
    return semantic.load(ptr, None, None, **kwargs)


def _store(semantic, ptr, value):
    semantic.store(ptr, value, None, (), "", "")


def _load_field(ptr: "_StructPtr", name: str):
    semantic = ptr._semantic
    if semantic is None:
        raise RuntimeError(f"TLE struct pointer for {ptr.st.name!r} lost its semantic")
    _, field_ty, offset = ptr.st.field(name)
    p = _offset_ptr(semantic, ptr.base, offset)
    if isinstance(field_ty, _struct_type):
        return _StructPtr(p, field_ty, semantic)
    if isinstance(field_ty, _array_type):
        return _ArrayPtr(p, field_ty, semantic)
    if isinstance(field_ty, _core.pointer_type):
        raw = _load(semantic, _cast(semantic, p, _core.pointer_type(_core.int64)))
        if isinstance(field_ty.element_ty, _struct_type):
            return _StructPtr(_cast(semantic, raw, _core.pointer_type(_core.int8)), field_ty.element_ty, semantic)
        if isinstance(field_ty.element_ty, _array_type):
            return _ArrayPtr(_cast(semantic, raw, _core.pointer_type(_core.int8)), field_ty.element_ty, semantic)
        return _cast(semantic, raw, field_ty)
    return _load(semantic, _cast(semantic, p, _core.pointer_type(field_ty)))


def _store_field(ptr: "_StructPtr", name: str, value) -> None:
    semantic = ptr._semantic
    if semantic is None:
        raise RuntimeError(f"TLE struct pointer for {ptr.st.name!r} lost its semantic")
    _, field_ty, offset = ptr.st.field(name)
    if isinstance(field_ty, (_struct_type, _array_type)):
        raise ValueError(f"cannot assign to aggregate struct field '{name}'")
    p = _offset_ptr(semantic, ptr.base, offset)
    if isinstance(field_ty, _core.pointer_type):
        if isinstance(value, (_StructPtr, _ArrayPtr)):
            value = value.base
        _store(semantic, _cast(semantic, p, _core.pointer_type(_core.int64)), _cast(semantic, value, _core.int64))
        return
    _store(semantic, _cast(semantic, p, _core.pointer_type(field_ty)), value)


def _load_element(ptr: "_ArrayPtr", index, semantic=None):
    semantic = semantic or ptr._semantic
    elem_ty = ptr.at.element_ty
    off = semantic.mul(_index_tensor(semantic, index), type_sizeof(elem_ty), sanitize_overflow=False)
    p = semantic.add(ptr.base, off, sanitize_overflow=False)
    if isinstance(elem_ty, _struct_type):
        return _StructPtr(p, elem_ty, semantic)
    if isinstance(elem_ty, _array_type):
        return _ArrayPtr(p, elem_ty, semantic)
    if isinstance(elem_ty, _core.pointer_type):
        raw = _load(semantic, _cast(semantic, p, _core.pointer_type(_core.int64)))
        if isinstance(elem_ty.element_ty, _struct_type):
            return _StructPtr(_cast(semantic, raw, _core.pointer_type(_core.int8)), elem_ty.element_ty, semantic)
        if isinstance(elem_ty.element_ty, _array_type):
            return _ArrayPtr(_cast(semantic, raw, _core.pointer_type(_core.int8)), elem_ty.element_ty, semantic)
        return _cast(semantic, raw, elem_ty)
    return _load(semantic, _cast(semantic, p, _core.pointer_type(elem_ty)))


def _store_element(ptr: "_ArrayPtr", index, value) -> None:
    semantic = ptr._semantic
    elem_ty = ptr.at.element_ty
    if isinstance(elem_ty, (_struct_type, _array_type)):
        raise ValueError("cannot assign to an aggregate array element")
    off = semantic.mul(_index_tensor(semantic, index), type_sizeof(elem_ty), sanitize_overflow=False)
    p = semantic.add(ptr.base, off, sanitize_overflow=False)
    if isinstance(elem_ty, _core.pointer_type):
        if isinstance(value, (_StructPtr, _ArrayPtr)):
            value = value.base
        _store(semantic, _cast(semantic, p, _core.pointer_type(_core.int64)), _cast(semantic, value, _core.int64))
        return
    _store(semantic, _cast(semantic, p, _core.pointer_type(elem_ty)), value)


class _StructPtr(_core.base_value):
    """A typed view over a byte pointer to a struct."""

    def __init__(self, base, struct_type: _struct_type, semantic):
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "st", struct_type)
        object.__setattr__(self, "_semantic", semantic)
        object.__setattr__(self, "type", base.type)

    def _flatten_ir(self, handles: List[Any]) -> None:
        handles.append(self.base.handle)

    def __getattr__(self, name):
        if name.startswith("_") or name == "handle":
            raise AttributeError(name)
        return _load_field(self, name)

    def __setattr__(self, name, value):
        if name.startswith("_") or name == "handle":
            object.__setattr__(self, name, value)
            return
        _store_field(self, name, value)

    def _set_item(self, index, value):
        raise TypeError("a struct pointer is not indexable; index an array field instead")


class _ArrayPtr(_core.base_value):
    """A typed view over a byte pointer to an array."""

    def __init__(self, base, array_type: _array_type, semantic):
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "at", array_type)
        object.__setattr__(self, "_semantic", semantic)
        object.__setattr__(self, "type", base.type)

    def _flatten_ir(self, handles: List[Any]) -> None:
        handles.append(self.base.handle)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        raise AttributeError(f"array pointer has no attribute {name!r}")

    def __getitem__(self, index, _semantic=None):
        return _load_element(self, index, semantic=_semantic)

    def __setitem__(self, index, value):
        _store_element(self, index, value)

    def _set_item(self, index, value):
        _store_element(self, index, value)


# Compatibility aliases for callers that want to name the view types.
struct_pointer = _StructPtr
array_pointer = _ArrayPtr

# ---------------------------------------------------------------------------
# Public builtins
# ---------------------------------------------------------------------------


def _interpreter_semantic():
    try:
        from triton.runtime.interpreter import interpreter_semantic
        return interpreter_semantic
    except Exception:
        return None


def struct_ptr(buffer, struct_type, _semantic=None):
    """Open a typed struct view over a byte pointer."""
    st = _as_struct_type(struct_type)
    semantic = _semantic or _interpreter_semantic()
    if semantic is None:
        raise ValueError("tle.struct_ptr needs an active Triton semantic")
    return _StructPtr(_byte_ptr(semantic, buffer), st, semantic)


# Mark as a builtin without wrapping it: the JIT injects `_semantic`, while the
# interpreter calls it directly and the fallback above supplies its semantic.
setattr(struct_ptr, _core.TRITON_BUILTIN, True)


def struct_signature(value) -> str:
    """Stable signature string to pass as a ``tl.constexpr`` kernel argument."""
    return _as_struct_type(value).signature()


# ---------------------------------------------------------------------------
# Host helpers
# ---------------------------------------------------------------------------


class StructView:
    """A device buffer holding a struct's bytes, plus its type information."""

    def __init__(self, cls, struct_type: _struct_type, buffer):
        self.cls = cls
        self.struct_type = struct_type
        self.buffer = buffer

    @property
    def signature(self) -> str:
        return self.struct_type.signature()

    @property
    def nbytes(self) -> int:
        return self.struct_type.size

    def data_ptr(self) -> int:
        return self.buffer.data_ptr()

    def to_host(self):
        return from_device(self)


def _require_struct_type(instance) -> _struct_type:
    st = getattr(type(instance), "_triton_struct_type", None)
    if st is None:
        raise TypeError("expected an instance of a class decorated with @tle.struct_type")
    return st


def to_device(instance, device=None, buffer=None) -> StructView:
    """Upload a decorated ctypes instance and return a :class:`StructView`."""
    st = _require_struct_type(instance)
    raw = ctypes.string_at(ctypes.addressof(instance), ctypes.sizeof(type(instance)))
    if buffer is None:
        import torch
        buffer = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(device=device)
    elif hasattr(buffer, "copy_"):
        import torch
        buffer.copy_(torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(buffer.device))
    else:
        buffer[:] = raw
    return StructView(type(instance), st, buffer)


def from_device(view, cls=None):
    """Copy a struct buffer back to the host and return a ctypes instance."""
    if isinstance(view, StructView):
        cls = cls or view.cls
        buffer = view.buffer
    else:
        buffer = view
    if cls is None:
        raise TypeError("from_device needs the decorated struct class")
    st = getattr(cls, "_triton_struct_type", None)
    if st is None:
        raise TypeError("expected a class decorated with @tle.struct_type")
    if hasattr(buffer, "cpu"):
        raw = bytes(buffer.cpu().numpy().tobytes()[:st.size])
    else:
        raw = bytes(buffer[:st.size])
    out = cls()
    ctypes.memmove(ctypes.addressof(out), raw, st.size)
    return out


def struct_type(cls):
    """Decorate a ``ctypes.Structure`` subclass with its TLE layout."""
    if not _is_structure(cls):
        raise TypeError("@tle.struct_type can only be applied to a ctypes.Structure subclass")
    fields, size, align = _struct_layout(cls, cls.__name__)
    st = _struct_type(fields, size, align, name=cls.__name__)
    cls._triton_struct_type = st
    cls.tle_signature = st.signature()
    cls.to_device = lambda self, device=None, buffer=None: to_device(self, device=device, buffer=buffer)
    return cls


# ---------------------------------------------------------------------------
# Code-generator integration for stores
# ---------------------------------------------------------------------------
# Triton's AST code generator rejects `x.attr = v` and `x[i] = v` before the
# object is consulted.  Loads already work through `__getattr__`/`__getitem__`;
# for stores, patch the two generator methods from the TLE side so the core
# frontend stays untouched.


def _install_codegen_patches() -> None:
    try:
        from triton.compiler import code_generator as cg
    except Exception:
        return
    if getattr(cg.CodeGenerator, "_tle_custom_types_patched", False):
        return

    original_assign_target = cg.CodeGenerator.assignTarget

    def assignTarget(self, target, value):
        if isinstance(target, ast.Attribute):
            base = self.visit(target.value)
            if isinstance(base, _StructPtr):
                _store_field(base, target.attr, value)
                return
            raise NotImplementedError("Attribute assignment is not supported in triton")
        return original_assign_target(self, target, value)

    def visit_Subscript_Store(self, node, value):
        lhs = self.visit(node.value)
        if isinstance(lhs, _ArrayPtr):
            slices = self.visit(node.slice)
            return lhs._set_item(slices, value)
        raise NotImplementedError("__setitem__ is not supported in triton")

    cg.CodeGenerator.assignTarget = assignTarget
    cg.CodeGenerator.visit_Subscript_Store = visit_Subscript_Store
    cg.CodeGenerator._tle_custom_types_patched = True


_install_codegen_patches()
