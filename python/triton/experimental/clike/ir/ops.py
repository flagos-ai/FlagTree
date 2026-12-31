"""Operation set: a TTIR-like skeleton plus the clike extensions."""
from __future__ import annotations

from typing import Any, Optional, Sequence

from .builder import Builder
from .ir import Block, Operation, Value
from .types import (
    ArrayType,
    OpaqueType,
    PtrType,
    RefType,
    ScalarType,
    StructType,
    TensorType,
    Type,
    VoidType,
    broadcast_shapes,
    check_align,
    element_type,
    i1,
    i32,
    is_assignable,
    is_integer,
    is_pointer,
    opaque,
    shape_of,
    with_shape,
)
from .verifier import register_verifier

# Skeleton
FUNC = "tt.func"
RETURN = "tt.return"
MAKE_RANGE = "tt.make_range"
EXPAND_DIMS = "tt.expand_dims"
ADDPTR = "tt.addptr"
LOAD = "tt.load"
STORE = "tt.store"
CONST = "arith.constant"
UNARY = "arith.unary"
BINARY = "arith.binary"
CMP = "arith.cmp"
SELECT = "arith.select"
CAST = "arith.cast"
FOR = "scf.for"
IF = "scf.if"
YIELD = "scf.yield"

# Extensions
CALL = "clike.call"
SCOPE = "clike.scope"
VAR = "clike.var"
GLOBAL = "clike.global"
GLOBAL_REF = "clike.global_ref"
INDEX = "clike.index"
FIELD = "clike.field"
DEREF = "clike.deref"
GET = "clike.get"
SET = "clike.set"
ADDR = "clike.addr"
BITCAST = "clike.bitcast"
PTRCAST = "clike.ptrcast"
TO_NATIVE = "clike.to_native"
FROM_NATIVE = "clike.from_native"
JOIN = "clike.join"

UNARY_OPS = ("neg", "not")
BINARY_OPS = ("add", "sub", "mul", "div", "floordiv", "mod", "and", "or", "xor", "shl", "shr", "min", "max")
CMP_PREDICATES = ("lt", "le", "gt", "ge", "eq", "ne")


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------
def make_func(
    sym_name: str,
    arg_types: Sequence[Type],
    *,
    arg_names: Sequence[str] = (),
    arg_attrs: Sequence[dict[str, Any]] = (),
    result_types: Sequence[Type] = (),
    attrs: Optional[dict[str, Any]] = None,
) -> Operation:
    op = Operation(
        FUNC,
        attrs={
            "sym_name": sym_name,
            "arg_names": list(arg_names) if arg_names else [f"arg{i}" for i in range(len(arg_types))],
            "arg_attrs": [dict(a) for a in arg_attrs] if arg_attrs else [{} for _ in arg_types],
            "result_types": list(result_types),
            **(attrs or {}),
        },
        regions=1,
    )
    block = op.region.add_block(arg_types)
    for arg, name in zip(block.arguments, op.attrs["arg_names"]):
        arg.name_hint = name
    return op


def func_body(func: Operation) -> Block:
    return func.body


def func_arguments(func: Operation):
    return func.body.arguments


def make_return(b: Builder, values: Sequence[Value] = ()) -> Operation:
    return b.create(RETURN, list(values))


@register_verifier(FUNC)
def _verify_func(op: Operation) -> Optional[str]:
    block = op.body
    count = len(block.arguments)
    if len(op.attrs.get("arg_names", [])) != count or len(op.attrs.get("arg_attrs", [])) != count:
        return "argument metadata does not match the argument count"
    terminator = block.terminator
    if terminator is None or terminator.name != RETURN:
        return f"body must end with {RETURN}"
    if [v.type for v in terminator.operands] != list(op.attrs.get("result_types", [])):
        return "returned values do not match result_types"
    for inner in op.walk():
        for region in inner.regions:
            for nested in region.blocks:
                message = _check_threads(nested)
                if message:
                    return message
    return None


# ---------------------------------------------------------------------------
# Index and arithmetic
# ---------------------------------------------------------------------------
def const(b: Builder, value: Any, type: Type, **attrs: Any) -> Value:
    return b.create(CONST, result_types=[type], attrs={"value": value, **attrs}).result


def make_range(b: Builder, start: int, end: int) -> Value:
    return b.create(MAKE_RANGE, result_types=[TensorType((end - start,), i32)],
                    attrs={"start": start, "end": end}).result


def expand_dims(b: Builder, value: Value, axis: int) -> Value:
    shape = list(shape_of(value.type))
    shape.insert(axis, 1)
    return b.create(EXPAND_DIMS, [value], [with_shape(shape, element_type(value.type))], {"axis": axis}).result


def unary(b: Builder, op: str, value: Value) -> Value:
    if op not in UNARY_OPS:
        raise ValueError(f"unknown unary op {op!r}")
    return b.create(UNARY, [value], [value.type], {"op": op}).result


def binary(b: Builder, op: str, lhs: Value, rhs: Value) -> Value:
    if op not in BINARY_OPS:
        raise ValueError(f"unknown binary op {op!r}")
    shape = broadcast_shapes(shape_of(lhs.type), shape_of(rhs.type))
    return b.create(BINARY, [lhs, rhs], [with_shape(shape, element_type(lhs.type))], {"op": op}).result


def cmp(b: Builder, predicate: str, lhs: Value, rhs: Value) -> Value:
    if predicate not in CMP_PREDICATES:
        raise ValueError(f"unknown predicate {predicate!r}")
    shape = broadcast_shapes(shape_of(lhs.type), shape_of(rhs.type))
    return b.create(CMP, [lhs, rhs], [with_shape(shape, i1)], {"predicate": predicate}).result


def select(b: Builder, condition: Value, if_true: Value, if_false: Value) -> Value:
    shape = broadcast_shapes(shape_of(if_true.type), shape_of(if_false.type))
    shape = broadcast_shapes(shape, shape_of(condition.type))
    ty = with_shape(shape, element_type(if_true.type))
    return b.create(SELECT, [condition, if_true, if_false], [ty]).result


def cast(b: Builder, value: Value, to: Type) -> Value:
    """Numeric conversion between scalars."""
    source, target = element_type(value.type), element_type(to)
    if not isinstance(source, ScalarType) or not isinstance(target, ScalarType):
        raise TypeError(f"cannot cast {value.type} to {to}")
    return b.create(CAST, [value], [with_shape(shape_of(value.type), target)]).result


def bitcast(b: Builder, value: Value, to: Type) -> Value:
    """Reinterpret the bits of a scalar as another scalar of the same width."""
    source, target = element_type(value.type), element_type(to)
    if not isinstance(source, ScalarType) or not isinstance(target, ScalarType):
        raise TypeError(f"cannot bitcast {value.type} to {to}")
    if source.bits and target.bits and source.bits != target.bits:
        raise TypeError(f"bitcast widths differ: {source} and {target}")
    return b.create(BITCAST, [value], [with_shape(shape_of(value.type), target)]).result


def ptrcast(b: Builder, value: Value, to: Type) -> Value:
    """Reinterpret a pointer, or convert between a pointer and an integer."""
    source = value.type
    pointer_pair = isinstance(source, PtrType) and isinstance(to, PtrType)
    to_int = isinstance(source, PtrType) and isinstance(to, ScalarType) and to.is_int
    from_int = isinstance(source, ScalarType) and source.is_int and isinstance(to, PtrType)
    if not (pointer_pair or to_int or from_int):
        raise TypeError(f"cannot ptrcast {source} to {to}")
    return b.create(PTRCAST, [value], [to]).result


@register_verifier(BINARY)
def _verify_binary(op: Operation) -> Optional[str]:
    lhs, rhs = (element_type(v.type) for v in op.operands)
    if lhs != rhs:
        return f"operand types differ: {lhs} and {rhs}"
    return None


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------
def addptr(b: Builder, base: Value, offset: Value) -> Value:
    """Pointer plus an element offset; the result takes the offset's shape."""
    if not is_pointer(base.type):
        raise TypeError(f"addptr base must be a pointer, got {base.type}")
    shape = broadcast_shapes(shape_of(base.type), shape_of(offset.type))
    return b.create(ADDPTR, [base, offset], [with_shape(shape, element_type(base.type))]).result


def load(b: Builder, ptr: Value, mask: Optional[Value] = None, other: Optional[Value] = None,
         **attrs: Any) -> Value:
    pointee = element_type(ptr.type)
    if not isinstance(pointee, PtrType) or isinstance(pointee.pointee, VoidType):
        raise TypeError(f"load expects a typed pointer, got {ptr.type}")
    operands = [ptr] + [v for v in (mask, other) if v is not None]
    ty = with_shape(shape_of(ptr.type), pointee.pointee)
    return b.create(LOAD, operands, [ty],
                    {"has_mask": mask is not None, "has_other": other is not None, **attrs}).result


def store(b: Builder, ptr: Value, value: Value, mask: Optional[Value] = None, **attrs: Any) -> Operation:
    if not is_pointer(ptr.type):
        raise TypeError(f"store expects a pointer, got {ptr.type}")
    operands = [ptr, value] + ([mask] if mask is not None else [])
    return b.create(STORE, operands, [], {"has_mask": mask is not None, **attrs})


def load_mask(op: Operation) -> Optional[Value]:
    return op.operand(1) if op.attrs.get("has_mask") else None


def load_other(op: Operation) -> Optional[Value]:
    if not op.attrs.get("has_other"):
        return None
    return op.operand(1 + bool(op.attrs.get("has_mask")))


def store_mask(op: Operation) -> Optional[Value]:
    return op.operand(2) if op.attrs.get("has_mask") else None


@register_verifier(LOAD)
def _verify_load(op: Operation) -> Optional[str]:
    expected = 1 + bool(op.attrs.get("has_mask")) + bool(op.attrs.get("has_other"))
    if len(op.operands) != expected:
        return f"expected {expected} operands"
    return None


@register_verifier(STORE)
def _verify_store(op: Operation) -> Optional[str]:
    expected = 2 + bool(op.attrs.get("has_mask"))
    if len(op.operands) != expected:
        return f"expected {expected} operands"
    ptr, value = op.operand(0).type, op.operand(1).type
    pointee = element_type(ptr).pointee
    if not is_assignable(element_type(value), pointee):
        return f"stored value {value} does not match pointee {pointee}"
    if shape_of(value) != shape_of(ptr):
        return f"stored value {value} does not match pointer {ptr}"
    return None


# ---------------------------------------------------------------------------
# Control flow
# ---------------------------------------------------------------------------
def make_for(b: Builder, lower: Value, upper: Value, step: Value, init_args: Sequence[Value] = (),
             **attrs: Any) -> Operation:
    """Loop-carried values follow the induction variable as block arguments."""
    init_args = list(init_args)
    carried = [v.type for v in init_args]
    op = b.create(FOR, [lower, upper, step, *init_args], carried, attrs, regions=1)
    block = op.region.add_block([lower.type, *carried])
    block.arguments[0].name_hint = "iv"
    return op


def for_induction_var(op: Operation) -> Value:
    return op.body.arguments[0]


def for_iter_args(op: Operation):
    return op.body.arguments[1:]


def for_bounds(op: Operation) -> tuple[Value, Value, Value]:
    return op.operand(0), op.operand(1), op.operand(2)


def make_if(b: Builder, condition: Value, result_types: Sequence[Type] = (), has_else: bool = False,
            **attrs: Any) -> Operation:
    """Region 0 is the then branch; region 1, when present, is the else branch."""
    regions = 2 if has_else or result_types else 1
    op = b.create(IF, [condition], list(result_types), attrs, regions=regions)
    for region in op.regions:
        region.add_block()
    return op


def make_yield(b: Builder, values: Sequence[Value] = ()) -> Operation:
    return b.create(YIELD, list(values))


def _check_yield(op: Operation, block: Block) -> Optional[str]:
    terminator = block.terminator
    if terminator is None or terminator.name != YIELD:
        return f"region must end with {YIELD}"
    if [v.type for v in terminator.operands] != [r.type for r in op.results]:
        return "yielded values do not match results"
    return None


@register_verifier(FOR)
def _verify_for(op: Operation) -> Optional[str]:
    inits = [v.type for v in op.operands[3:]]
    if [a.type for a in op.body.arguments[1:]] != inits or [r.type for r in op.results] != inits:
        return "loop-carried values do not match init_args"
    return _check_yield(op, op.body)


@register_verifier(IF)
def _verify_if(op: Operation) -> Optional[str]:
    if op.operand(0).type != i1:
        return "condition must be i1"
    if op.results and len(op.regions) != 2:
        return "an if with results needs an else region"
    for region in op.regions:
        message = _check_yield(op, region.block)
        if message:
            return message
    return None


# ---------------------------------------------------------------------------
# Extensions
# ---------------------------------------------------------------------------
def call(b: Builder, callee: str, args: Sequence[Value] = (), result_type: Optional[Type] = opaque,
         pure: bool = False, **attrs: Any) -> Operation:
    """A backend primitive passed through by name. ``result_type=None`` means void."""
    if not callee:
        raise ValueError("call needs a callee")
    results = [] if result_type is None else [result_type]
    return b.create(CALL, list(args), results, {"callee": callee, "pure": pure, **attrs})


def to_native(b: Builder, value: Value, to: Type) -> Value:
    """View a tensor as the backend's hardware vector."""
    if not isinstance(value.type, TensorType) or not isinstance(to, OpaqueType) or to.is_auto:
        raise TypeError(f"cannot convert {value.type} to native {to}")
    return b.create(TO_NATIVE, [value], [to]).result


def from_native(b: Builder, value: Value, to: Type) -> Value:
    """View a hardware vector as a tensor."""
    if not isinstance(value.type, OpaqueType) or not isinstance(to, TensorType):
        raise TypeError(f"cannot convert native {value.type} to {to}")
    return b.create(FROM_NATIVE, [value], [to]).result


def make_scope(b: Builder, first: int, count: int, **attrs: Any) -> Operation:
    """Start the body on ``count`` threads from ``first``. The body takes the thread's index in the group."""
    op = b.create(SCOPE, [], [], {"first": first, "count": count, **attrs}, regions=1)
    op.region.add_block([i32]).arguments[0].name_hint = "tid"
    return op


def join(b: Builder, first: int, count: int) -> Operation:
    """Wait for the scopes running on these threads."""
    return b.create(JOIN, [], [], {"first": first, "count": count})


def _threads(op: Operation) -> range:
    first = op.attrs.get("first", 0)
    return range(first, first + op.attrs.get("count", 0))


def _check_threads(block: Block) -> Optional[str]:
    running: dict[int, Operation] = {}
    pending_main = False
    for op in block.ops:
        if op.name == SCOPE:
            threads = _threads(op)
            if any(t in running for t in threads):
                return "a thread is started again before it is joined"
            for t in threads:
                running[t] = op
            pending_main = pending_main or 0 in threads
        elif op.name == JOIN:
            pending_main = False
            threads = set(_threads(op))
            for scope in {running.get(t) for t in threads}:
                if scope is None or not set(_threads(scope)) <= threads:
                    return "join must match whole running scopes"
            for t in threads:
                del running[t]
        elif pending_main and op.name != CONST:
            return "only scopes may follow a scope that includes thread 0 until the next join"
        elif running:
            for inner in op.walk():
                if inner.name == RETURN:
                    return "cannot return before running scopes are joined"
                if inner.name == SCOPE and any(t in running for t in _threads(inner)):
                    return "a thread is started again before it is joined"
    if running:
        return "every scope must be joined in the same block"
    return None


@register_verifier(CALL)
def _verify_call(op: Operation) -> Optional[str]:
    if not isinstance(op.attrs.get("callee"), str) or not op.attrs["callee"]:
        return "missing callee"
    return None


def _check_range(op: Operation) -> Optional[str]:
    first, count = op.attrs.get("first"), op.attrs.get("count")
    if not isinstance(first, int) or not isinstance(count, int) or first < 0 or count <= 0:
        return "invalid thread range"
    outer = op.parent.parent_op if op.parent is not None else None
    while outer is not None:
        if outer.name == SCOPE:
            return f"{op.name} cannot be nested in a scope"
        outer = outer.parent.parent_op if outer.parent is not None else None
    return None


@register_verifier(SCOPE)
def _verify_scope(op: Operation) -> Optional[str]:
    if op.results or len(op.body.arguments) != 1:
        return "expects one thread index and no results"
    return _check_range(op) or _check_yield(op, op.body)


@register_verifier(JOIN)
def _verify_join(op: Operation) -> Optional[str]:
    return _check_range(op)


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------
def _storage_attrs(name: str, align: int, init: Any, attrs: dict[str, Any]) -> dict[str, Any]:
    check_align(align)
    out: dict[str, Any] = {"name": name, **attrs}
    if align:
        out["align"] = align
    if init is not None:
        out["init"] = init
    return out


def var(b: Builder, name: str, type: Type, align: int = 0, init: Any = None, static: bool = False,
        extents: Sequence[Value] = (), **attrs: Any) -> Value:
    """Declare a local variable and return a reference to it.

    ``init`` is a compile-time initializer: a literal, a list for arrays,
    or a dict of fields for structs. An empty list or dict zero-initializes.
    ``extents`` supplies one scalar integer per runtime array dimension.
    """
    extents = list(extents)
    _check_extents(type, extents, static=static, init=init)
    storage = _storage_attrs(name, align, init, attrs)
    if static:
        storage["static"] = True
    ref = b.create(VAR, extents, [RefType(type)], attrs=storage).result
    ref.name_hint = name
    return ref


def make_global(name: str, type: Type, align: int = 0, init: Any = None, **attrs: Any) -> Operation:
    """A module-level variable; append it to ``Module.body``."""
    if isinstance(type, ArrayType) and type.dynamic:
        raise TypeError("a global array needs compile-time extents")
    RefType(type)
    return Operation(GLOBAL, attrs={**_storage_attrs(name, align, init, attrs), "type": type})


def _check_extents(type: Type, extents: Sequence[Value], static: bool = False, init: Any = None) -> None:
    rank = type.dynamic_rank if isinstance(type, ArrayType) else 0
    if len(extents) != rank:
        raise TypeError(f"{type} needs {rank} runtime extents, got {len(extents)}")
    if rank and (static or init is not None):
        raise TypeError("a dynamic array cannot be static or initialized")
    for extent in extents:
        if not isinstance(extent.type, ScalarType) or not extent.type.is_int:
            raise TypeError(f"array extent must be a scalar integer, got {extent.type}")


@register_verifier(VAR)
def _verify_var(op: Operation) -> Optional[str]:
    if not op.results or not isinstance(op.result.type, RefType):
        return "var must return a reference"
    try:
        _check_extents(op.result.type.value, op.operands, static=bool(op.attrs.get("static")),
                       init=op.attrs.get("init"))
    except TypeError as exc:
        return str(exc)
    return None


def global_ref(b: Builder, glob: Operation) -> Value:
    if glob.name != GLOBAL:
        raise TypeError(f"{glob.name} is not a global")
    return b.create(GLOBAL_REF, result_types=[RefType(glob.attrs["type"])],
                    attrs={"sym_name": glob.attrs["name"]}).result


def _ref(value: Value, what: str) -> Type:
    if not isinstance(value.type, RefType):
        raise TypeError(f"{what} expects a reference, got {value.type}")
    return value.type.value


def index(b: Builder, base: Value, *indices: Value) -> Value:
    """Reference to an element of an array, or of the memory behind a pointer."""
    if not indices or not all(isinstance(i.type, ScalarType) and is_integer(i.type) for i in indices):
        raise TypeError("index expects scalar integer indices")
    if isinstance(base.type, PtrType):
        if len(indices) != 1:
            raise TypeError("a pointer takes one index")
        target = base.type.pointee
    else:
        array = _ref(base, "index")
        if not isinstance(array, ArrayType):
            raise TypeError(f"index expects an array, got {array}")
        target = array.indexed(len(indices))
    return b.create(INDEX, [base, *indices], [RefType(target)]).result


def field(b: Builder, base: Value, name: str) -> Value:
    """Reference to a struct field, through a reference or a pointer."""
    struct = base.type.pointee if isinstance(base.type, PtrType) else _ref(base, "field")
    if not isinstance(struct, StructType):
        raise TypeError(f"field expects a struct, got {struct}")
    return b.create(FIELD, [base], [RefType(struct.field(name).type)], {"field": name}).result


def deref(b: Builder, ptr: Value) -> Value:
    if not isinstance(ptr.type, PtrType):
        raise TypeError(f"deref expects a pointer, got {ptr.type}")
    return b.create(DEREF, [ptr], [RefType(ptr.type.pointee)]).result


def get(b: Builder, ref: Value) -> Value:
    return b.create(GET, [ref], [_ref(ref, "get")]).result


def set_(b: Builder, ref: Value, value: Value) -> Operation:
    target = _ref(ref, "set")
    if not is_assignable(value.type, target):
        raise TypeError(f"cannot assign {value.type} to {target}")
    return b.create(SET, [ref, value])


def addr(b: Builder, ref: Value, memory_space: str = "global") -> Value:
    """Pointer to a stored value. A 1-D array decays to a pointer to its element."""
    stored = _ref(ref, "addr")
    if isinstance(stored, ArrayType):
        if len(stored.shape) != 1:
            raise TypeError("only a 1-D array decays to a pointer")
        stored = stored.element
    return b.create(ADDR, [ref], [PtrType(stored, memory_space)]).result


@register_verifier(SET)
def _verify_set(op: Operation) -> Optional[str]:
    ref, value = op.operands
    if not isinstance(ref.type, RefType):
        return "target is not a reference"
    if not is_assignable(value.type, ref.type.value):
        return f"cannot assign {value.type} to {ref.type.value}"
    return None
