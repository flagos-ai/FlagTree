"""Shared AST parser. Backends subclass it to customize parsing."""
from __future__ import annotations

import ast
import inspect
import operator
import textwrap
import types
from typing import Any, Callable, Optional

from ..ir import Module, Value, ops
from ..ir.builder import Builder
from ..ir.types import (
    ArrayType,
    OpaqueType,
    PtrType,
    RefType,
    ScalarType,
    StructType,
    TensorType,
    Type,
    element_type,
    f32,
    i1,
    i32,
    i64,
    is_pointer,
    opaque,
    shape_of,
)
from ..language import Primitive, Threads, to_ir_type


class ParseError(Exception):
    pass


_BINARY = {
    ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.FloorDiv: "floordiv",
    ast.Mod: "mod", ast.BitAnd: "and", ast.BitOr: "or", ast.BitXor: "xor",
    ast.LShift: "shl", ast.RShift: "shr",
}
_FOLD = {
    "add": operator.add, "sub": operator.sub, "mul": operator.mul, "div": operator.truediv,
    "floordiv": operator.floordiv, "mod": operator.mod, "and": operator.and_, "or": operator.or_,
    "xor": operator.xor, "shl": operator.lshift, "shr": operator.rshift,
    "min": min, "max": max,
}
_CMP = {ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge", ast.Eq: "eq", ast.NotEq: "ne"}
_CMP_FOLD = {"lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge,
             "eq": operator.eq, "ne": operator.ne}


def _is_const(value: Any) -> bool:
    return isinstance(value, (bool, int, float, str))


def _const_type(value: Any) -> ScalarType:
    if isinstance(value, bool):
        return i1
    if isinstance(value, float):
        return f32
    return i32 if -2**31 <= value < 2**31 else i64


def _assigned_names(body: list) -> list[str]:
    names: list[str] = []
    for stmt in body:
        for node in ast.walk(stmt):
            targets = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id not in names:
                    names.append(target.id)
    return names


class ASTParser:
    def __init__(self, backend: Any) -> None:
        self.backend = backend

    # ------------------------------------------------------------------
    # Entry
    # ------------------------------------------------------------------
    def parse(self, fn: Callable[..., Any], signature: dict, constexprs: dict) -> Module:
        source = textwrap.dedent(inspect.getsource(fn))
        tree = ast.parse(source).body[0]
        self.globals = dict(fn.__globals__)
        self.globals.update(inspect.getclosurevars(fn).nonlocals)
        self.env: dict[str, Any] = dict(constexprs)
        self.hidden: set[str] = set()

        names = [a.arg for a in tree.args.args if a.arg in signature]
        module = Module({"vendor": self.backend.vendor, "target": self.backend.target})
        func = ops.make_func(fn.__name__, [signature[n] for n in names], arg_names=names)
        module.body.append(func)
        for name, arg in zip(names, ops.func_arguments(func)):
            self.env[name] = arg
        self.b = Builder(func.body)
        self.block(tree.body)
        if func.body.terminator is None or func.body.terminator.name != ops.RETURN:
            ops.make_return(self.b)
        return module

    def error(self, node: ast.AST, message: str):
        raise ParseError(f"line {getattr(node, 'lineno', '?')}: {message}")

    # ------------------------------------------------------------------
    # Statements
    # ------------------------------------------------------------------
    def block(self, body: list) -> None:
        for stmt in body:
            method = getattr(self, f"stmt_{type(stmt).__name__}", None)
            if method is None:
                self.error(stmt, f"unsupported statement {type(stmt).__name__}")
            method(stmt)

    def stmt_Pass(self, node: ast.Pass) -> None:
        pass

    def stmt_Expr(self, node: ast.Expr) -> None:
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return
        self.expr(node.value, statement=True)

    def stmt_Return(self, node: ast.Return) -> None:
        if node.value is not None:
            self.error(node, "kernel cannot return a value")
        ops.make_return(self.b)

    def stmt_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            self.error(node, "only single-target assignment is supported")
        target = node.targets[0]
        if isinstance(target, ast.Name):
            value = self.expr(node.value, name=target.id)
            if self._is_struct_ref(value) and not self._is_alloc_call(node.value):
                self.error(node, "cannot copy a struct by assignment")
            if isinstance(value, Value) and not value.name_hint:
                value.name_hint = target.id
            self.bind_name(target.id, value)
            return
        ref = self.lvalue(target)
        if isinstance(ref.type.value, StructType):
            self.error(node, "assign struct fields individually")
        ops.set_(self.b, ref, self.value(self.expr(node.value), ref.type.value))

    def stmt_AnnAssign(self, node: ast.AnnAssign) -> None:
        if not isinstance(node.target, ast.Name) or node.value is None:
            self.error(node, "unsupported annotated assignment")
        value = self.expr(node.value, name=node.target.id)
        if self.callee(node.annotation) == "tl.constexpr":
            self.bind_name(node.target.id, self.constant(node.value, value))
        else:
            self.bind_name(node.target.id, self.value(value, self.dtype(node.annotation)))

    def stmt_AugAssign(self, node: ast.AugAssign) -> None:
        op = _BINARY[type(node.op)]
        if isinstance(node.target, ast.Name):
            self.bind_name(node.target.id, self.binary(node, op, self.env[node.target.id], self.expr(node.value)))
            return
        ref = self.lvalue(node.target)
        ops.set_(self.b, ref, self.value(self.binary(node, op, ops.get(self.b, ref), self.expr(node.value))))

    def stmt_For(self, node: ast.For) -> None:
        if not isinstance(node.target, ast.Name) or not isinstance(node.iter, ast.Call):
            self.error(node, "unsupported for loop")
        kind = self.callee(node.iter.func)
        args = [self.expr(a) for a in node.iter.args]
        if len(args) == 1:
            lower, upper, step = 0, args[0], 1
        elif len(args) == 2:
            (lower, upper), step = args, 1
        elif len(args) == 3:
            lower, upper, step = args
        else:
            self.error(node, "bad range arguments")

        if kind == "tl.static_range":
            bounds = [self.constant(node, v) for v in (lower, upper, step)]
            for i in range(*bounds):
                self.bind_name(node.target.id, i)
                self.block(node.body)
            self.env.pop(node.target.id, None)
            self.hidden.add(node.target.id)
            return

        index_type = i32
        for v in (lower, upper, step):
            if isinstance(v, Value):
                index_type = v.type
                break
        bounds = [self.value(v, index_type) for v in (lower, upper, step)]

        if kind not in ("tl.range", "range"):
            self.error(node, f"unsupported loop {kind}")
        carried = [n for n in _assigned_names(node.body)
                   if n in self.env and n != node.target.id and self._carriable(self.env[n])]
        inits = [self.value(self.env[n]) for n in carried]
        op = ops.make_for(self.b, *bounds, inits)
        iv = ops.for_induction_var(op)
        iv.name_hint = node.target.id
        saved = dict(self.env)
        with self.b.at_end(op.body):
            self.bind_name(node.target.id, iv)
            for name, arg in zip(carried, ops.for_iter_args(op)):
                arg.name_hint = name
                self.bind_name(name, arg)
            self.block(node.body)
            ops.make_yield(self.b, [self.value(self.env[n], init.type) for n, init in zip(carried, inits)])
        loop_locals = [name for name in self.env if name not in saved]
        self.env = saved
        self.hidden.update(loop_locals)
        for name, result in zip(carried, op.results):
            result.name_hint = name
            self.bind_name(name, result)

    def stmt_If(self, node: ast.If) -> None:
        condition = self.expr(node.test)
        if _is_const(condition):
            self.block(node.body if condition else node.orelse)
            return
        names = [n for n in _assigned_names(node.body + node.orelse)
                 if n in self.env and self._carriable(self.env[n])]
        before = {n: self.value(self.env[n]) for n in names}
        op = ops.make_if(self.b, self.value(condition, i1), [before[n].type for n in names],
                         has_else=bool(node.orelse))
        saved = dict(self.env)
        declared: set[str] = set()
        for region, body in zip(op.regions, (node.body, node.orelse)):
            self.env = dict(saved)
            self.env.update(before)
            with self.b.at_end(region.block):
                self.block(body)
                ops.make_yield(self.b, [self.value(self.env[n], before[n].type) for n in names])
            declared.update(name for name in self.env if name not in saved)
        self.env = saved
        self.hidden.update(declared)
        for name, result in zip(names, op.results):
            result.name_hint = name
            self.bind_name(name, result)

    def stmt_With(self, node: ast.With) -> None:
        if len(node.items) != 1:
            self.error(node, "only one tlec.scope is allowed in a with")
        item = node.items[0]
        call = item.context_expr
        if not isinstance(call, ast.Call) or self.callee(call.func) != "tlec.scope":
            self.error(node, "only tlec.scope is supported in with")
        if len(call.args) != 1 or call.keywords:
            self.error(node, "tlec.scope takes one thread group")
        group = self.thread_group(call.args[0])
        op = ops.make_scope(self.b, group.start, group.count)
        tid = op.body.arguments[0]
        saved = dict(self.env)
        if item.optional_vars is not None:
            if not isinstance(item.optional_vars, ast.Name):
                self.error(node, "tlec.scope binds a single name")
            tid.name_hint = item.optional_vars.id
            self.bind_name(item.optional_vars.id, tid)
        with self.b.at_end(op.body):
            self.block(node.body)
            ops.make_yield(self.b)
        self.leave_scope(saved)

    def thread_group(self, node: ast.AST) -> Threads:
        group = self.expr(node)
        if not isinstance(group, Threads):
            self.error(node, "expected a thread group")
        return group

    # ------------------------------------------------------------------
    # Values
    # ------------------------------------------------------------------
    @staticmethod
    def _is_ref(value: Any) -> bool:
        return isinstance(value, Value) and isinstance(value.type, RefType)

    @classmethod
    def _is_array_ref(cls, value: Any) -> bool:
        return cls._is_ref(value) and isinstance(value.type.value, ArrayType)

    @classmethod
    def _is_struct_ref(cls, value: Any) -> bool:
        return cls._is_ref(value) and isinstance(value.type.value, StructType)

    def _is_alloc_call(self, node: ast.AST) -> bool:
        return isinstance(node, ast.Call) and self.callee(node.func) == "tlec.alloc"

    @classmethod
    def _carriable(cls, value: Any) -> bool:
        return not cls._is_ref(value) and not isinstance(value, Threads)

    def pointer(self, v: Any) -> Value:
        """A pointer value. A 1-D array reference decays like a C array."""
        if self._is_ref(v) and isinstance(v.type.value, ArrayType):
            if len(v.type.value.shape) != 1:
                raise ParseError("only a 1-D array can be used as a pointer")
            return ops.addr(self.b, v)
        value = self.value(v)
        if not is_pointer(value.type) and not isinstance(value.type, PtrType):
            raise ParseError(f"expected a pointer, got {value.type}")
        return value

    def value(self, v: Any, ty: Optional[Type] = None) -> Value:
        if isinstance(v, Value):
            if self._is_ref(v):
                v = ops.get(self.b, v)
            if ty is not None and v.type != ty:
                return self.coerce(v, ty)
            return v
        if not _is_const(v) or isinstance(v, str):
            raise ParseError(f"expected a value, got {v!r}")
        inferred = _const_type(v)
        target = element_type(ty) if ty is not None else inferred
        if not isinstance(target, ScalarType):
            if isinstance(inferred, ScalarType) and inferred.is_float:
                v = float(v)
            const = ops.const(self.b, v, inferred)
            return self.coerce(const, ty) if ty is not None else const
        if target.is_float:
            v = float(v)
        const = ops.const(self.b, v, target)
        return self.coerce(const, ty) if ty is not None and const.type != ty else const

    def coerce(self, value: Value, ty: Type) -> Value:
        """Convert ``value`` to a known destination type."""
        if value.type == ty:
            return value
        if isinstance(value.type, ScalarType) and isinstance(ty, ScalarType):
            return ops.cast(self.b, value, ty)
        vector = getattr(self.backend.language, "vector", None)
        if vector is not None and ty == vector and self._tensor_fits_vector(value.type):
            return ops.to_native(self.b, value, vector)
        if isinstance(ty, TensorType) and value.type == vector and self._tensor_fits_vector(ty):
            return ops.from_native(self.b, value, ty)
        if isinstance(value.type, OpaqueType) and value.type.is_auto:
            return value
        raise ParseError(f"expected {ty}, got {value.type}")

    def _tensor_fits_vector(self, ty: Type) -> bool:
        width = self.backend.vector_bytes
        return (isinstance(ty, TensorType) and bool(width) and len(ty.shape) == 1
                and isinstance(ty.element, ScalarType) and bool(ty.element.bits)
                and ty.shape[0] * ty.element.bits == width * 8)

    def constant(self, node: ast.AST, v: Any = None) -> Any:
        if v is None:
            v = self.expr(node)
        if isinstance(v, Value):
            self.error(node, "expected a compile-time constant")
        return v

    def dtype(self, node: ast.AST) -> Type:
        return to_ir_type(self.expr(node))

    def binary(self, node: ast.AST, op: str, lhs: Any, rhs: Any) -> Any:
        if _is_const(lhs) and _is_const(rhs):
            return _FOLD[op](lhs, rhs)
        if self._is_array_ref(lhs) or (isinstance(lhs, Value) and is_pointer(lhs.type)):
            if op == "sub":
                rhs = self.negate(rhs)
            elif op != "add":
                self.error(node, f"unsupported pointer operation {op}")
            return ops.addptr(self.b, self.pointer(lhs), self.value(rhs))
        if op == "add" and (self._is_array_ref(rhs) or (isinstance(rhs, Value) and is_pointer(rhs.type))):
            return ops.addptr(self.b, self.pointer(rhs), self.value(lhs))
        a, c = self.promote(lhs, rhs, float_result=op == "div")
        return ops.binary(self.b, op, a, c)

    def negate(self, v: Any) -> Any:
        return -v if _is_const(v) else ops.unary(self.b, "neg", v)

    def promote(self, lhs: Any, rhs: Any, float_result: bool = False) -> tuple[Value, Value]:
        types_ = [element_type(v.type) for v in (lhs, rhs) if isinstance(v, Value)]
        target = types_[0]
        for t in types_[1:]:
            if isinstance(t, ScalarType) and isinstance(target, ScalarType) and t != target:
                if t.is_float and not target.is_float:
                    target = t
                elif t.is_float == target.is_float and (t.bits or 64) > (target.bits or 64):
                    target = t
        if isinstance(target, ScalarType) and target.is_int and (
                float_result or isinstance(lhs, float) or isinstance(rhs, float)):
            target = f32

        def convert(v: Any) -> Value:
            v = self.value(v, None if isinstance(v, Value) else target)
            return v if element_type(v.type) == target else ops.cast(self.b, v, target)

        return convert(lhs), convert(rhs)

    # ------------------------------------------------------------------
    # Expressions
    # ------------------------------------------------------------------
    def expr(self, node: ast.AST, name: str = "", statement: bool = False) -> Any:
        if isinstance(node, ast.Call):
            return self.call(node, name, statement)
        method = getattr(self, f"expr_{type(node).__name__}", None)
        if method is None:
            self.error(node, f"unsupported expression {type(node).__name__}")
        return method(node)

    def expr_Constant(self, node: ast.Constant) -> Any:
        return node.value

    def bind_name(self, name: str, value: Any) -> None:
        self.hidden.discard(name)
        self.env[name] = value

    def leave_scope(self, saved: dict[str, Any]) -> None:
        """Drop names declared in the scope. Outer names stay visible."""
        self.hidden.update(name for name in self.env if name not in saved)
        self.env = saved

    def expr_Name(self, node: ast.Name) -> Any:
        if node.id in self.env:
            return self.env[node.id]
        if node.id in self.hidden:
            self.error(node, f"name {node.id!r} is not visible here")
        if node.id in self.globals:
            return self.globals[node.id]
        if node.id in ("range", "min", "max", "int", "float"):
            return node.id
        self.error(node, f"undefined name {node.id!r}")

    def expr_Attribute(self, node: ast.Attribute) -> Any:
        base = self.expr(node.value)
        if isinstance(base, Value):
            ref = self.lvalue(node)
            return ref if isinstance(ref.type.value, (ArrayType, StructType)) else ops.get(self.b, ref)
        return getattr(base, node.attr)

    def expr_Subscript(self, node: ast.Subscript) -> Any:
        if isinstance(node.value, ast.Name):
            base = self.env.get(node.value.id)
            if isinstance(base, Threads):
                index = node.slice
                if isinstance(index, ast.Slice):
                    key = slice(*(None if part is None else self.constant(part)
                                  for part in (index.lower, index.upper, index.step)))
                else:
                    key = self.constant(index)
                try:
                    return base[key]
                except (IndexError, ValueError, TypeError) as exc:
                    self.error(node, str(exc))
        ref = self.lvalue(node)
        return ref if isinstance(ref.type.value, (ArrayType, StructType)) else ops.get(self.b, ref)

    def lvalue(self, node: ast.AST) -> Value:
        if isinstance(node, ast.Subscript):
            base = self.expr(node.value)
            index = node.slice
            items = index.elts if isinstance(index, ast.Tuple) else [index]
            return ops.index(self.b, base, *[self.value(self.expr(i)) for i in items])
        if isinstance(node, ast.Attribute):
            try:
                return ops.field(self.b, self.expr(node.value), node.attr)
            except (TypeError, KeyError) as exc:
                self.error(node, str(exc))
        self.error(node, "unsupported assignment target")

    def expr_BinOp(self, node: ast.BinOp) -> Any:
        return self.binary(node, _BINARY[type(node.op)], self.expr(node.left), self.expr(node.right))

    def expr_UnaryOp(self, node: ast.UnaryOp) -> Any:
        v = self.expr(node.operand)
        if isinstance(node.op, ast.USub):
            return self.negate(v)
        if isinstance(node.op, (ast.Not, ast.Invert)):
            if _is_const(v):
                return (not v) if isinstance(node.op, ast.Not) else ~v
            return ops.unary(self.b, "not", v)
        if isinstance(node.op, ast.UAdd):
            return v
        self.error(node, "unsupported unary operation")

    def expr_Compare(self, node: ast.Compare) -> Any:
        if len(node.ops) != 1:
            self.error(node, "chained comparisons are not supported")
        pred = _CMP[type(node.ops[0])]
        lhs, rhs = self.expr(node.left), self.expr(node.comparators[0])
        if _is_const(lhs) and _is_const(rhs):
            return _CMP_FOLD[pred](lhs, rhs)
        a, c = self.promote(lhs, rhs)
        return ops.cmp(self.b, pred, a, c)

    def expr_BoolOp(self, node: ast.BoolOp) -> Any:
        op = "and" if isinstance(node.op, ast.And) else "or"
        result = self.expr(node.values[0])
        for item in node.values[1:]:
            result = self.binary(node, op, result, self.expr(item))
        return result

    def expr_IfExp(self, node: ast.IfExp) -> Any:
        return self.select(self.expr(node.test), self.expr(node.body), self.expr(node.orelse))

    def select(self, cond: Any, a: Any, c: Any) -> Any:
        if _is_const(cond):
            return a if cond else c
        x, y = self.promote(a, c)
        return ops.select(self.b, self.value(cond), x, y)

    # ------------------------------------------------------------------
    # Calls
    # ------------------------------------------------------------------
    def callee(self, node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            if node.id in ("range", "min", "max", "int", "float") and node.id not in self.env:
                return node.id
            obj = self.globals.get(node.id)
            return f"tlec.{obj.__clike__}" if hasattr(obj, "__clike__") else node.id
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            owner = self.globals.get(node.value.id)
            if isinstance(owner, types.ModuleType):
                if owner.__name__ == "triton.language":
                    return f"tl.{node.attr}"
                obj = getattr(owner, node.attr, None)
                if hasattr(obj, "__clike__"):
                    return f"tlec.{obj.__clike__}"
        return ast.dump(node)

    def call(self, node: ast.Call, name: str, statement: bool) -> Any:
        kind = self.callee(node.func)
        handler = getattr(self, "call_" + kind.replace(".", "_"), None)
        if handler is None:
            self.error(node, f"unsupported call {kind}")
        kwargs = {kw.arg: kw.value for kw in node.keywords}
        return handler(node, node.args, kwargs, name=name, statement=statement)

    def _arg(self, args: list, kwargs: dict, i: int, key: str) -> Optional[ast.AST]:
        return args[i] if i < len(args) else kwargs.get(key)

    def call_tl_load(self, node, args, kwargs, **_):
        ptr = self.pointer(self.expr(self._arg(args, kwargs, 0, "pointer")))
        mask = self._arg(args, kwargs, 1, "mask")
        other = self._arg(args, kwargs, 2, "other")
        mask_v = self.value(self.expr(mask)) if mask is not None else None
        other_v = None
        if other is not None:
            other_v = self.value(self.expr(other), element_type(ptr.type).pointee)
        return ops.load(self.b, ptr, mask_v, other_v)

    def call_tl_store(self, node, args, kwargs, **_):
        ptr = self.pointer(self.expr(self._arg(args, kwargs, 0, "pointer")))
        raw = self.expr(self._arg(args, kwargs, 1, "value"))
        pointee = element_type(ptr.type).pointee
        shape = shape_of(ptr.type)
        target = TensorType(shape, pointee) if shape else pointee
        value = self.value(raw, target)
        mask = self._arg(args, kwargs, 2, "mask")
        ops.store(self.b, ptr, value, self.value(self.expr(mask)) if mask is not None else None)

    def call_tl_arange(self, node, args, kwargs, **_):
        return ops.make_range(self.b, self.constant(args[0]), self.constant(args[1]))

    def call_tl_where(self, node, args, kwargs, **_):
        return self.select(*[self.expr(a) for a in args])

    def call_tl_minimum(self, node, args, kwargs, **_):
        return self.binary(node, "min", self.expr(args[0]), self.expr(args[1]))

    def call_tl_maximum(self, node, args, kwargs, **_):
        return self.binary(node, "max", self.expr(args[0]), self.expr(args[1]))

    call_min = call_tl_minimum
    call_max = call_tl_maximum

    def call_int(self, node, args, kwargs, **_):
        v = self.expr(args[0])
        return int(v) if _is_const(v) else ops.cast(self.b, v, i32)

    def call_float(self, node, args, kwargs, **_):
        v = self.expr(args[0])
        return float(v) if _is_const(v) else ops.cast(self.b, v, f32)

    def call_tlec_call(self, node, args, kwargs, **_):
        if not args:
            self.error(node, "tlec.call needs a callee")
        unknown = set(kwargs) - {"dtype", "pure"}
        if unknown:
            self.error(node, f"unsupported tlec.call argument {sorted(unknown)[0]}")
        callee = self.constant(args[0])
        if not isinstance(callee, str) or not callee:
            self.error(node, "tlec.call callee must be a string")
        signature = self.backend.calls.get(callee)
        if not isinstance(signature, Primitive):
            self.error(node, f"unregistered call {callee!r}")
        if len(args) - 1 != len(signature.args):
            self.error(node, f"{callee} expects {len(signature.args)} arguments, got {len(args) - 1}")
        operands = [self.match_arg(node, self.expr(arg), expected)
                    for arg, expected in zip(args[1:], signature.args)]
        result = signature.result
        if "dtype" in kwargs:
            dtype_node = kwargs["dtype"]
            given = None if isinstance(dtype_node, ast.Constant) and dtype_node.value is None \
                else self.dtype(dtype_node)
            if given != result:
                self.error(node, f"{callee} returns {result}, not {given}")
        pure = self.constant(kwargs["pure"]) if "pure" in kwargs else False
        op = ops.call(self.b, callee, operands, result, pure)
        return op.result if result is not None else None

    def match_arg(self, node, raw: Any, expected: Type) -> Value:
        if _is_const(raw) and not isinstance(raw, str):
            return self.value(raw, expected)
        value = self.value(raw)
        try:
            return self.coerce(value, expected)
        except ParseError as exc:
            self.error(node, str(exc))

    def call_tlec_alloc(self, node, args, kwargs, name="", **_):
        if not args:
            self.error(node, "tlec.alloc needs a type")
        try:
            ty = to_ir_type(self.expr(args[0]))
        except TypeError as exc:
            self.error(node, str(exc))
        if not isinstance(ty, StructType):
            self.error(node, "tlec.alloc declares a struct")
        return self._alloc_struct(node, args, kwargs, name, ty)

    def call_tlec_array(self, node, args, kwargs, name="", **_):
        if not args:
            self.error(node, "tlec.array needs an element type")
        if len(args) < 2:
            self.error(node, "tlec.array needs at least one dimension")
        try:
            element = to_ir_type(self.expr(args[0]))
        except TypeError as exc:
            self.error(node, str(exc))
        return self._alloc_array(node, args, kwargs, name, element)

    def _alloc_struct(self, node, args, kwargs, name, ty):
        if len(args) > 2:
            self.error(node, "tlec.alloc of a struct takes a type and an optional {}")
        if len(args) == 2 and "init" in kwargs:
            self.error(node, "tlec.alloc got two struct initializers")
        unknown = set(kwargs) - {"align", "init", "static"}
        if unknown:
            self.error(node, f"unsupported tlec.alloc argument {sorted(unknown)[0]}")
        init_node = args[1] if len(args) == 2 else kwargs.get("init")
        init = self._struct_init(init_node) if init_node is not None else None
        align = self.constant(kwargs["align"]) if "align" in kwargs else 0
        static = self.constant(kwargs["static"]) if "static" in kwargs else False
        try:
            return ops.var(self.b, name or "obj", ty, align=align, init=init, static=static)
        except (TypeError, ValueError) as exc:
            self.error(node, str(exc))

    def _struct_init(self, node: ast.AST) -> dict:
        if not isinstance(node, ast.Dict) or node.keys:
            self.error(node, "struct initializer must be {}")
        return {}

    def _alloc_array(self, node, args, kwargs, name, element):
        unknown = set(kwargs) - {"align", "static"}
        if unknown:
            self.error(node, f"unsupported tlec.array argument {sorted(unknown)[0]}")
        shape: list[Optional[int]] = []
        extents = []
        for arg in args[1:]:
            raw = self.expr(arg)
            if _is_const(raw):
                if not isinstance(raw, int) or isinstance(raw, bool) or raw <= 0:
                    self.error(node, f"array extent must be a positive integer, got {raw!r}")
                shape.append(raw)
                continue
            extent = self.value(raw)
            if not isinstance(extent.type, ScalarType) or not extent.type.is_int:
                self.error(node, f"array extent must be a scalar integer, got {extent.type}")
            shape.append(None)
            extents.append(extent)
        if extents and len(shape) != 1:
            self.error(node, "a dynamic array must be 1-D")
        align = self.constant(kwargs["align"]) if "align" in kwargs else 0
        static = self.constant(kwargs["static"]) if "static" in kwargs else False
        if extents and static:
            self.error(node, "a dynamic array cannot be static")
        try:
            return ops.var(self.b, name or "buf", ArrayType(element, tuple(shape)),
                           align=align, static=static, extents=extents)
        except (TypeError, ValueError) as exc:
            self.error(node, str(exc))

    def call_tlec_bitcast(self, node, args, kwargs, **_):
        return ops.bitcast(self.b, self.value(self.expr(args[0])), self.dtype(args[1]))

    def call_tlec_ptrcast(self, node, args, kwargs, **_):
        return ops.ptrcast(self.b, self.value(self.expr(args[0])), PtrType(self.dtype(args[1])))

    def call_tlec_cast(self, node, args, kwargs, **_):
        return ops.cast(self.b, self.value(self.expr(args[0])), self.dtype(args[1]))

    def call_tlec_to_vector(self, node, args, kwargs, **_):
        target = self.dtype(args[1]) if len(args) > 1 else getattr(self.backend.language, "vector", None)
        if target is None:
            self.error(node, "backend defines no vector type")
        return ops.to_native(self.b, self.value(self.expr(args[0])), target)

    def call_tlec_from_vector(self, node, args, kwargs, **_):
        element = self.dtype(args[1])
        shape = tuple(self.constant(a) for a in args[2:])
        return ops.from_native(self.b, self.value(self.expr(args[0])), TensorType(shape, element))

    def call_tlec_num_elements(self, node, args, kwargs, **_):
        if len(args) != 2 or kwargs:
            self.error(node, "tlec.num_elements takes a vector type and an element dtype")
        vector = self.expr(args[0])
        expected = getattr(self.backend.language, "vector", None)
        if expected is None or vector != expected:
            self.error(node, "tlec.num_elements expects the backend vector type")
        element = self.dtype(args[1])
        width = self.backend.vector_bytes
        if not width or not isinstance(element, ScalarType) or not element.bits or (width * 8) % element.bits:
            self.error(node, f"{element} does not fit in a {width}-byte vector")
        return (width * 8) // element.bits

    def call_tlec_threads(self, node, args, kwargs, **_):
        if len(args) > 1 or kwargs:
            self.error(node, "tlec.threads takes at most one thread count")
        limit = self.backend.num_threads
        count = self.constant(args[0]) if args else limit
        if not isinstance(count, int) or not 0 < count <= limit:
            self.error(node, f"thread count must be between 1 and {limit}")
        return Threads(0, count)

    def call_tlec_join(self, node, args, kwargs, **_):
        if len(args) != 1 or kwargs:
            self.error(node, "tlec.join takes one thread group")
        group = self.thread_group(args[0])
        ops.join(self.b, group.start, group.count)
