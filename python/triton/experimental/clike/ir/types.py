"""Type system. Types are immutable and compared structurally."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence


class Type:
    pass


# ---------------------------------------------------------------------------
# Scalars
# ---------------------------------------------------------------------------
_SCALAR_BITS = {
    "i1": 1, "i8": 8, "i16": 16, "i32": 32, "i64": 64,
    "u8": 8, "u16": 16, "u32": 32, "u64": 64,
    "f8e4m3": 8, "f16": 16, "bf16": 16, "f32": 32, "f64": 64,
    # Pointer-sized integers; their width is decided by the backend.
    "isize": 0, "usize": 0,
}
SCALAR_KINDS = tuple(_SCALAR_BITS)


@dataclass(frozen=True)
class ScalarType(Type):
    kind: str

    def __post_init__(self) -> None:
        if self.kind not in _SCALAR_BITS:
            raise ValueError(f"unknown scalar kind {self.kind!r}")

    @property
    def bits(self) -> Optional[int]:
        return _SCALAR_BITS[self.kind] or None

    @property
    def is_float(self) -> bool:
        return self.kind.startswith(("f", "bf"))

    @property
    def is_int(self) -> bool:
        return not self.is_float

    @property
    def is_unsigned(self) -> bool:
        return self.kind.startswith("u")

    def __str__(self) -> str:
        return self.kind


@dataclass(frozen=True)
class VoidType(Type):
    """Only valid as a pointer's pointee."""

    def __str__(self) -> str:
        return "void"


# ---------------------------------------------------------------------------
# Pointers and references
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PtrType(Type):
    pointee: Type
    memory_space: str = "global"

    def __post_init__(self) -> None:
        if isinstance(self.pointee, (RefType, TensorType)):
            raise ValueError(f"cannot point to {self.pointee}")

    def __str__(self) -> str:
        space = "" if self.memory_space == "global" else f", {self.memory_space}"
        return f"!tt.ptr<{self.pointee}{space}>"


@dataclass(frozen=True)
class RefType(Type):
    """A storage location that can be read, written or addressed."""

    value: Type

    def __post_init__(self) -> None:
        _check_storable(self.value)

    def __str__(self) -> str:
        return f"!clike.ref<{self.value}>"


# ---------------------------------------------------------------------------
# Tensors
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TensorType(Type):
    """A tile on the skeleton path. Extents are compile-time constants."""

    shape: tuple[int, ...]
    element: Type

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(self.shape))
        if not self.shape or any(d <= 0 for d in self.shape):
            raise ValueError(f"invalid tensor shape {self.shape}")
        if not isinstance(self.element, (ScalarType, PtrType)):
            raise ValueError(f"invalid tensor element {self.element}")

    def __str__(self) -> str:
        return f"tensor<{'x'.join(map(str, self.shape))}x{self.element}>"


# ---------------------------------------------------------------------------
# Backend types
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OpaqueType(Type):
    """A backend type named as in C++, such as ``HVX_Vector``.

    ``auto`` leaves the type to the C++ compiler.
    """

    name: str = "auto"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("opaque type needs a name")

    @property
    def is_auto(self) -> bool:
        return self.name == "auto"

    def __str__(self) -> str:
        return f"!clike.opaque<{self.name}>"


# ---------------------------------------------------------------------------
# Aggregates
# ---------------------------------------------------------------------------
def _array_dim(extent: Any) -> Optional[int]:
    """A positive compile-time extent, or ``None`` for a runtime length."""
    if extent is None:
        return None
    if isinstance(extent, int) and extent > 0:
        return extent
    raise ValueError(f"invalid array extent {extent}")


@dataclass(frozen=True)
class ArrayType(Type):
    """A C array. ``None`` in ``shape`` is a runtime length."""

    element: Type
    shape: tuple[Optional[int], ...]

    def __post_init__(self) -> None:
        raw = (self.shape,) if isinstance(self.shape, int) or self.shape is None else tuple(self.shape)
        shape = tuple(_array_dim(d) for d in raw)
        object.__setattr__(self, "shape", shape)
        if not shape:
            raise ValueError(f"invalid array shape {shape}")
        _check_storable(self.element)

    @property
    def dynamic(self) -> bool:
        return any(d is None for d in self.shape)

    @property
    def dynamic_rank(self) -> int:
        return sum(d is None for d in self.shape)

    def indexed(self, count: int) -> Type:
        """Type of the element reached with ``count`` indices."""
        if not 0 < count <= len(self.shape):
            raise ValueError(f"cannot index {self} with {count} indices")
        rest = self.shape[count:]
        return ArrayType(self.element, rest) if rest else self.element

    def __str__(self) -> str:
        dims = "x".join("?" if d is None else str(d) for d in self.shape)
        return f"!clike.array<{dims}x{self.element}>"


@dataclass(frozen=True)
class Field:
    name: str
    type: Type
    align: int = 0
    default: Any = None

    def __post_init__(self) -> None:
        _check_storable(self.type)
        check_align(self.align)

    def __str__(self) -> str:
        text = f"{self.name}: {self.type}"
        if self.align:
            text += f" align({self.align})"
        return text


@dataclass(frozen=True)
class StructType(Type):
    """A C struct. Layout is left to the C++ compiler."""

    name: str
    fields: tuple[Field, ...] = ()
    align: int = 0

    def __post_init__(self) -> None:
        fields = tuple(f if isinstance(f, Field) else Field(*f) for f in self.fields)
        object.__setattr__(self, "fields", fields)
        if not self.name:
            raise ValueError("struct type needs a name")
        names = [f.name for f in fields]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate field in struct {self.name}")
        check_align(self.align)

    def field(self, name: str) -> Field:
        for f in self.fields:
            if f.name == name:
                return f
        raise KeyError(f"{self.name} has no field {name!r}")

    def __str__(self) -> str:
        return f"!clike.struct<{self.name}>"


# ---------------------------------------------------------------------------
# Shorthands
# ---------------------------------------------------------------------------
i1, i8, i16, i32, i64 = (ScalarType(k) for k in ("i1", "i8", "i16", "i32", "i64"))
u8, u16, u32, u64 = (ScalarType(k) for k in ("u8", "u16", "u32", "u64"))
f16, bf16, f32, f64 = (ScalarType(k) for k in ("f16", "bf16", "f32", "f64"))
isize, usize = ScalarType("isize"), ScalarType("usize")
void = VoidType()
void_ptr = PtrType(void)
opaque = OpaqueType()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def check_align(align: int) -> None:
    if align < 0 or align & (align - 1):
        raise ValueError(f"alignment must be a power of two, got {align}")


def _check_storable(ty: Type) -> None:
    """A type that can be declared as a C++ variable or field."""
    if isinstance(ty, (VoidType, RefType, TensorType)):
        raise ValueError(f"{ty} cannot be stored")
    if isinstance(ty, OpaqueType) and ty.is_auto:
        raise ValueError("stored opaque type needs a C++ name")


def element_type(ty: Type) -> Type:
    return ty.element if isinstance(ty, TensorType) else ty


def shape_of(ty: Type) -> tuple[int, ...]:
    return ty.shape if isinstance(ty, TensorType) else ()


def with_shape(shape: Sequence[int], element: Type) -> Type:
    return TensorType(tuple(shape), element) if shape else element


def is_pointer(ty: Type) -> bool:
    return isinstance(element_type(ty), PtrType)


def is_integer(ty: Type) -> bool:
    element = element_type(ty)
    return isinstance(element, ScalarType) and element.is_int


def is_aggregate(ty: Type) -> bool:
    return isinstance(ty, (ArrayType, StructType))


def is_assignable(source: Type, target: Type) -> bool:
    """Whether a ``source`` value may be stored into a ``target`` location.

    An ``auto`` value may be stored into any non-tensor location.
    """
    if source == target:
        return True
    if isinstance(source, OpaqueType) and source.is_auto:
        return not isinstance(target, (TensorType, RefType, VoidType))
    return False


def broadcast_shapes(a: Sequence[int], b: Sequence[int]) -> tuple[int, ...]:
    rank = max(len(a), len(b))
    left = (1,) * (rank - len(a)) + tuple(a)
    right = (1,) * (rank - len(b)) + tuple(b)
    out = []
    for x, y in zip(left, right):
        if x != y and 1 not in (x, y):
            raise ValueError(f"cannot broadcast {tuple(a)} with {tuple(b)}")
        out.append(max(x, y))
    return tuple(out)


def structs_in(ty: Type) -> list[StructType]:
    """Every struct reachable from ``ty``, dependencies first."""
    found: dict[str, StructType] = {}

    def visit(t: Type) -> None:
        if isinstance(t, PtrType):
            visit(t.pointee)
        elif isinstance(t, RefType):
            visit(t.value)
        elif isinstance(t, (ArrayType, TensorType)):
            visit(t.element)
        elif isinstance(t, StructType):
            for f in t.fields:
                visit(f.type)
            previous = found.setdefault(t.name, t)
            if previous != t:
                raise ValueError(f"conflicting definitions of struct {t.name}")

    visit(ty)
    return list(found.values())
