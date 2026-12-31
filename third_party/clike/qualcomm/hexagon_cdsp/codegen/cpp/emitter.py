"""Emit Hexagon C++ from the clike IR."""
from __future__ import annotations

import math
from dataclasses import dataclass

from triton.experimental.clike.ir import ops
from triton.experimental.clike.ir.ir import Block, Module, Operation, Value
from triton.experimental.clike.ir.types import (
    ArrayType,
    OpaqueType,
    PtrType,
    RefType,
    ScalarType,
    StructType,
    TensorType,
    Type,
    VoidType,
    structs_in,
)

VECTOR_BYTES = 128
SCALAR_SLOT = 8

_SCALARS = {
    "i1": "bool", "i8": "int8_t", "i16": "int16_t", "i32": "int32_t", "i64": "int64_t",
    "u8": "uint8_t", "u16": "uint16_t", "u32": "uint32_t", "u64": "uint64_t",
    "f16": "_Float16", "f32": "float", "f64": "double",
    "isize": "intptr_t", "usize": "size_t",
}
_BINARY = {
    "add": "+", "sub": "-", "mul": "*", "div": "/", "floordiv": "/", "mod": "%",
    "and": "&", "or": "|", "xor": "^", "shl": "<<", "shr": ">>",
}
_CMP = {"lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "==", "ne": "!="}


class CodegenError(Exception):
    pass


def ctype(ty: Type) -> str:
    if isinstance(ty, ScalarType):
        if ty.kind not in _SCALARS:
            raise CodegenError(f"unsupported scalar {ty}")
        return _SCALARS[ty.kind]
    if isinstance(ty, VoidType):
        return "void"
    if isinstance(ty, PtrType):
        return f"{ctype(ty.pointee)} *"
    if isinstance(ty, RefType):
        return f"{ctype(ty.value)} &"
    if isinstance(ty, (OpaqueType, StructType)):
        return ty.name
    if isinstance(ty, TensorType):
        _check_vector(ty)
        return "HVX_Vector"
    raise CodegenError(f"unsupported type {ty}")


def declare(ty: Type, name: str) -> str:
    if isinstance(ty, ArrayType):
        if ty.dynamic:
            raise CodegenError(f"dynamic array {ty} is declared through allocation")
        dims = "".join(f"[{d}]" for d in ty.shape)
        return declare(ty.element, f"{name}{dims}")
    text = ctype(ty)
    return f"{text}{name}" if text.endswith("*") else f"{text} {name}"


def _check_vector(ty: TensorType) -> None:
    element = ty.element
    if len(ty.shape) != 1 or not isinstance(element, ScalarType) or not element.bits \
            or ty.shape[0] * element.bits != VECTOR_BYTES * 8:
        raise CodegenError(f"{ty} does not fill one {VECTOR_BYTES}-byte HVX vector")


def _literal(value, ty: Type) -> str:
    if isinstance(ty, ScalarType) and ty.is_float:
        value = float(value)
        if math.isinf(value):
            text = "__builtin_inff()" if value > 0 else "-__builtin_inff()"
            return text
        text = repr(value)
        return f"{text}f" if ty.kind != "f64" else text
    if isinstance(value, bool):
        return "true" if value else "false"
    return f"{ctype(ty)}({value})"


@dataclass
class _Range:
    """A contiguous run of indices: ``base + i`` for i in [0, n)."""
    base: str


@dataclass
class _Address:
    """Contiguous addresses starting at ``ptr``."""
    ptr: str


def _plus(a: str, b: str) -> str:
    if a == "0":
        return b
    if b == "0":
        return a
    return f"({a} + {b})"


class Emitter:
    def __init__(self, module: Module, profile: bool = False) -> None:
        self.module = module
        self.profile = profile
        self.lines: list[str] = []
        self.depth = 0
        self.names: dict[int, object] = {}
        self.taken: set[str] = set()
        self.counter = 0
        self.yields: dict[int, list[str]] = {}
        self.frees: list[list[str]] = []

    def line(self, text: str) -> None:
        self.lines.append("    " * self.depth + text)

    def fresh(self, hint: str = "") -> str:
        if hint:
            name, n = hint, 0
            while name in self.taken:
                n += 1
                name = f"{hint}_{n}"
        else:
            name = f"v{self.counter}"
            self.counter += 1
            while name in self.taken:
                name = f"v{self.counter}"
                self.counter += 1
        self.taken.add(name)
        return name

    def bind(self, value: Value, expr) -> None:
        self.names[id(value)] = expr

    def ref(self, value: Value):
        return self.names[id(value)]

    def scalar(self, value: Value) -> str:
        expr = self.ref(value)
        if not isinstance(expr, str):
            raise CodegenError(f"expected a scalar, got {value.type}")
        return expr

    def define(self, value: Value, expr: str, const: bool = True) -> None:
        name = self.fresh(value.name_hint)
        prefix = "const " if const and not isinstance(value.type, PtrType) else ""
        self.line(f"{prefix}{declare(value.type, name)} = {expr};")
        self.bind(value, name)

    # ------------------------------------------------------------------
    def emit(self) -> str:
        self.line("#include <hexagon_types.h>")
        self.line("#include <hvx_hexagon_protos.h>")
        self.line("#include <math.h>")
        self.line("#include <stdint.h>")
        self.line("#include <string.h>")
        self.line('#include "HAP_mem.h"')
        if self.profile:
            self.line('#include "HAP_perf.h"')
        self.line('#include "qurt.h"')
        self.line('#include "clike_threads.h"')
        self.line('#include "clike_mem.h"')
        self.line("")
        self.line("template <class T, class F> static inline T clike_bitcast(F from) {")
        self.line("    T to; memcpy(&to, &from, sizeof(T)); return to;")
        self.line("}")
        self.line("")
        self.structs()
        for op in self.module.body.ops:
            if op.name == ops.GLOBAL:
                self.taken.add(op.attrs["name"])
                self.line(self.storage(op, op.attrs["type"], op.attrs["name"]))
        functions = self.module.functions
        if len(functions) != 1:
            raise CodegenError("expected exactly one kernel")
        self.function(functions[0])
        self.entry(functions[0])
        return "\n".join(self.lines) + "\n"

    def structs(self) -> None:
        found: dict[str, StructType] = {}
        for op in self.module.walk():
            types = [r.type for r in op.results]
            types += [a.type for r in op.regions for b in r.blocks for a in b.arguments]
            types += [v for v in op.attrs.values() if isinstance(v, Type)]
            for ty in types:
                for s in structs_in(ty):
                    found.setdefault(s.name, s)
        for s in found.values():
            align = f"alignas({s.align}) " if s.align else ""
            self.line(f"struct {align}{s.name} {{")
            for f in s.fields:
                falign = f"alignas({f.align}) " if f.align else ""
                default = f" = {_literal(f.default, f.type)}" if f.default is not None else ""
                self.line(f"    {falign}{declare(f.type, f.name)}{default};")
            self.line("};")
            self.line("")

    def storage(self, op: Operation, ty: Type, name: str) -> str:
        prefix = "static " if op.attrs.get("static") else ""
        if op.attrs.get("align"):
            prefix += f"alignas({op.attrs['align']}) "
        init = op.attrs.get("init")
        tail = ""
        if init is not None:
            if isinstance(init, (list, tuple)):
                element = ty.element if isinstance(ty, ArrayType) else ty
                tail = " = {" + ", ".join(_literal(v, element) for v in init) + "}"
            elif isinstance(init, dict):
                if init:
                    raise CodegenError("only empty struct initializers are supported")
                tail = " = {}"
            else:
                tail = f" = {_literal(init, ty)}"
        return f"{prefix}{declare(ty, name)}{tail};"

    def function(self, func: Operation) -> None:
        args = ops.func_arguments(func)
        params = []
        for arg in args:
            name = self.fresh(arg.name_hint)
            self.bind(arg, name)
            params.append(declare(arg.type, name))
        self.line(f"static void {func.attrs['sym_name']}({', '.join(params)}) {{")
        self.depth += 1
        self.block(func.body)
        self.depth -= 1
        self.line("}")
        self.line("")

    def block(self, block: Block) -> None:
        self.frees.append([])
        try:
            for op in block.ops:
                if op.name == ops.RETURN:
                    self._free_owned()
                handler = getattr(self, "op_" + op.name.replace(".", "_"), None)
                if handler is None:
                    raise CodegenError(f"unsupported operation {op.name}")
                handler(op)
            if not block.ops or block.ops[-1].name != ops.RETURN:
                self._free_owned()
        finally:
            self.frees.pop()

    def _free_owned(self) -> None:
        for name in reversed(self.frees[-1]):
            self.line(f"clike_free({name});")
        self.frees[-1].clear()

    def nested(self, block: Block) -> None:
        self.depth += 1
        self.block(block)
        self.depth -= 1

    # ------------------------------------------------------------------
    def op_tt_return(self, op):
        if op.parent.ops[-1] is not op:
            self.line("return;")

    def op_scf_yield(self, op):
        owner = op.parent.parent_op
        targets = self.yields.get(id(owner), [])
        pairs = [(t, self.scalar(v), v.type) for t, v in zip(targets, op.operands)]
        pairs = [p for p in pairs if p[0] != p[1]]
        for i, (target, value, ty) in enumerate(pairs):
            if value in targets:
                tmp = self.fresh()
                self.line(f"{declare(ty, tmp)} = {value};")
                pairs[i] = (target, tmp, ty)
        for target, value, _ in pairs:
            self.line(f"{target} = {value};")

    def op_arith_constant(self, op):
        self.bind(op.result, _literal(op.attrs["value"], op.result.type))

    def op_tt_make_range(self, op):
        start = op.attrs["start"]
        self.bind(op.result, _Range(str(start)))

    def op_arith_binary(self, op):
        kind = op.attrs["op"]
        lhs, rhs = (self.ref(v) for v in op.operands)
        if isinstance(lhs, _Range) or isinstance(rhs, _Range):
            if kind == "add" and isinstance(lhs, _Range) and isinstance(rhs, str):
                self.bind(op.result, _Range(_plus(lhs.base, rhs)))
            elif kind == "add" and isinstance(rhs, _Range) and isinstance(lhs, str):
                self.bind(op.result, _Range(_plus(lhs, rhs.base)))
            elif kind == "sub" and isinstance(lhs, _Range) and isinstance(rhs, str):
                self.bind(op.result, _Range(f"({lhs.base} - {rhs})"))
            else:
                raise CodegenError(f"unsupported tensor arithmetic {kind}")
            return
        if isinstance(op.result.type, TensorType):
            raise CodegenError(f"unsupported tensor arithmetic {kind}; use hardware vectors")
        if kind in ("min", "max"):
            cmp = "<" if kind == "min" else ">"
            self.define(op.result, f"({lhs} {cmp} {rhs} ? {lhs} : {rhs})")
            return
        symbol = _BINARY[kind]
        if op.result.type == ScalarType("i1"):
            symbol = {"and": "&&", "or": "||"}.get(kind, symbol)
        self.define(op.result, f"{lhs} {symbol} {rhs}")

    def op_arith_unary(self, op):
        v = self.scalar(op.operand(0))
        if op.attrs["op"] == "neg":
            self.define(op.result, f"-{v}")
        else:
            self.define(op.result, f"{'!' if op.result.type == ScalarType('i1') else '~'}{v}")

    def op_arith_cmp(self, op):
        lhs, rhs = (self.scalar(v) for v in op.operands)
        self.define(op.result, f"{lhs} {_CMP[op.attrs['predicate']]} {rhs}")

    def op_arith_select(self, op):
        c, a, b = (self.scalar(v) for v in op.operands)
        self.define(op.result, f"{c} ? {a} : {b}")

    def op_arith_cast(self, op):
        self.define(op.result, f"static_cast<{ctype(op.result.type)}>({self.scalar(op.operand(0))})")

    def op_clike_bitcast(self, op):
        self.define(op.result, f"clike_bitcast<{ctype(op.result.type)}>({self.scalar(op.operand(0))})")

    def op_clike_ptrcast(self, op):
        self.define(op.result, f"reinterpret_cast<{ctype(op.result.type)}>({self.scalar(op.operand(0))})")

    def op_clike_to_native(self, op):
        _check_vector(op.operand(0).type)
        if op.result.type.name != "HVX_Vector":
            raise CodegenError(f"cannot convert a tensor to {op.result.type}")
        self.bind(op.result, self.scalar(op.operand(0)))

    def op_clike_from_native(self, op):
        _check_vector(op.result.type)
        if op.operand(0).type.name not in ("HVX_Vector", "auto"):
            raise CodegenError(f"cannot convert {op.operand(0).type} to a tensor")
        self.bind(op.result, self.scalar(op.operand(0)))

    # ------------------------------------------------------------------
    def op_tt_addptr(self, op):
        base, offset = (self.ref(v) for v in op.operands)
        if isinstance(offset, _Range):
            start = base.ptr if isinstance(base, _Address) else base
            self.bind(op.result, _Address(f"({start} + {offset.base})"))
        elif isinstance(base, _Address):
            self.bind(op.result, _Address(f"({base.ptr} + {offset})"))
        else:
            self.bind(op.result, f"({base} + {offset})")

    def op_tt_load(self, op):
        if op.attrs.get("has_mask"):
            raise CodegenError("masked loads are not supported")
        ptr = self.ref(op.operand(0))
        if isinstance(ptr, _Address):
            self.define(op.result, f"*reinterpret_cast<const HVX_UVector *>({ptr.ptr})")
        else:
            self.define(op.result, f"*{ptr}")

    def op_tt_store(self, op):
        if op.attrs.get("has_mask"):
            raise CodegenError("masked stores are not supported")
        ptr, value = self.ref(op.operand(0)), self.scalar(op.operand(1))
        if isinstance(ptr, _Address):
            _check_vector(op.operand(1).type)
            self.line(f"*reinterpret_cast<HVX_UVector *>({ptr.ptr}) = {value};")
        else:
            self.line(f"*{ptr} = {value};")

    def op_clike_call(self, op):
        text = f"{op.attrs['callee']}({', '.join(self.scalar(v) for v in op.operands)})"
        if op.results:
            self.define(op.result, text)
        else:
            self.line(f"{text};")

    # ------------------------------------------------------------------
    def op_clike_var(self, op):
        """Declare local storage. Runtime-length arrays use heap; other objects use C++ locals."""
        name = self.fresh(op.attrs["name"])
        ty = op.result.type.value
        if isinstance(ty, ArrayType) and ty.dynamic:
            if len(ty.shape) != 1 or len(op.operands) != 1:
                raise CodegenError(f"dynamic array {ty} must be 1-D")
            if op.attrs.get("static") or "init" in op.attrs:
                raise CodegenError("a dynamic array cannot be static or initialized")
            element = ctype(ty.element)
            extent = self.scalar(op.operand(0))
            self.line(f"{element} *{name} = static_cast<{element} *>("
                      f"clike_alloc((size_t)({extent}) * sizeof({element})));")
            self.frees[-1].append(name)
        else:
            if op.operands:
                raise CodegenError(f"{ty} does not take a runtime extent")
            self.line(self.storage(op, ty, name))
        self.bind(op.result, name)

    def op_clike_global_ref(self, op):
        self.bind(op.result, op.attrs["sym_name"])

    def op_clike_index(self, op):
        base = self.scalar(op.operand(0))
        self.bind(op.result, base + "".join(f"[{self.scalar(i)}]" for i in op.operands[1:]))

    def op_clike_field(self, op):
        base = op.operand(0)
        arrow = "->" if isinstance(base.type, PtrType) else "."
        self.bind(op.result, f"{self.scalar(base)}{arrow}{op.attrs['field']}")

    def op_clike_deref(self, op):
        self.bind(op.result, f"(*{self.scalar(op.operand(0))})")

    def op_clike_get(self, op):
        self.define(op.result, self.scalar(op.operand(0)))

    def op_clike_set(self, op):
        self.line(f"{self.scalar(op.operand(0))} = {self.scalar(op.operand(1))};")

    def op_clike_addr(self, op):
        base = op.operand(0)
        name = self.scalar(base)
        stored = base.type.value if isinstance(base.type, RefType) else None
        self.bind(op.result, name if isinstance(stored, ArrayType) else f"(&{name})")

    # ------------------------------------------------------------------
    def _set_yields(self, op, targets):
        self.yields[id(op)] = targets

    def op_scf_for(self, op):
        lower, upper, step = (self.scalar(v) for v in ops.for_bounds(op))
        carried = []
        for init, arg, result in zip(op.operands[3:], ops.for_iter_args(op), op.results):
            name = self.fresh(arg.name_hint)
            self.line(f"{declare(arg.type, name)} = {self.scalar(init)};")
            self.bind(arg, name)
            self.bind(result, name)
            carried.append(name)
        self._set_yields(op, carried)
        iv = ops.for_induction_var(op)
        name = self.fresh(iv.name_hint)
        self.bind(iv, name)
        self.line(f"for ({declare(iv.type, name)} = {lower}; {name} < {upper}; {name} += {step}) {{")
        self.nested(op.body)
        self.line("}")

    def op_clike_scope(self, op):
        tid = op.body.arguments[0]
        name = self.fresh(tid.name_hint)
        self.bind(tid, name)
        body = self.fresh(f"{name}_body")
        self.line(f"auto {body} = [&](int32_t {name}) {{")
        self.nested(op.body)
        self.line("};")
        self.line(f"clike::start({op.attrs['first']}, {op.attrs['count']}, {body});")

    def op_clike_join(self, op):
        self.line(f"clike::join({op.attrs['first']}, {op.attrs['count']});")

    def op_scf_if(self, op):
        targets = []
        for result in op.results:
            name = self.fresh(result.name_hint)
            self.line(f"{declare(result.type, name)};")
            self.bind(result, name)
            targets.append(name)
        self._set_yields(op, targets)
        self.line(f"if ({self.scalar(op.operand(0))}) {{")
        self.nested(op.regions[0].block)
        if len(op.regions) > 1:
            self.line("} else {")
            self.nested(op.regions[1].block)
        self.line("}")

    # ------------------------------------------------------------------
    def entry(self, func: Operation) -> None:
        args = ops.func_arguments(func)
        pointers = [a for a in args if isinstance(a.type, PtrType)]
        scalars = [a for a in args if not isinstance(a.type, PtrType)]
        count = len(pointers) + 1
        self.line('extern "C" int hexagon_forward_buffers(const unsigned char *in, int in_len, '
                  'unsigned char *out, int out_len, unsigned long long *us) {')
        self.depth += 1
        if self.profile:
            self.line("const uint64_t t0 = HAP_perf_get_time_us();")
        for text in (
            "uint32_t count;",
            "memcpy(&count, in, 4);",
            f"if (count != {count}) return 1;",
            f"int fd[{count}];",
            f"void *buf[{count}];",
            f"for (int i = 0; i < {count}; ++i) {{",
            "    uint64_t offset, phys;",
            "    void *base = nullptr;",
            "    memcpy(&fd[i], in + 4 + 16 * i, 4);",
            "    memcpy(&offset, in + 12 + 16 * i, 8);",
            "    if (HAP_mmap_get(fd[i], &base, &phys)) return 2;",
            "    buf[i] = static_cast<char *>(base) + offset;",
            "}",
            "qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);",
            f"const char *scalars = static_cast<const char *>(buf[{len(pointers)}]);",
            "(void)scalars;",
        ):
            self.line(text)
        call_args = []
        p = s = 0
        for i, arg in enumerate(args):
            if isinstance(arg.type, PtrType):
                call_args.append(f"static_cast<{ctype(arg.type)}>(buf[{p}])")
                p += 1
            else:
                self.line(f"{declare(arg.type, f's{i}')};")
                self.line(f"memcpy(&s{i}, scalars + {s * SCALAR_SLOT}, sizeof(s{i}));")
                call_args.append(f"s{i}")
                s += 1
        assert s == len(scalars)
        self.line(f"{func.attrs['sym_name']}({', '.join(call_args)});")
        for text in (
            "qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);",
            f"for (int i = 0; i < {count}; ++i) HAP_mmap_put(fd[i]);",
            "const int32_t status = 0;",
            "*us = HAP_perf_get_time_us() - t0;" if self.profile else "*us = 0;",
            "memset(out, 0, out_len);",
            "memcpy(out, &status, 4);",
            "memcpy(out + 8, us, 8);",
            "return 0;",
        ):
            self.line(text)
        self.depth -= 1
        self.line("}")


def emit(module: Module, profile: bool = False) -> str:
    return Emitter(module, profile).emit()
