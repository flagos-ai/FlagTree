"""Deterministic textual form of the IR."""
from __future__ import annotations

from typing import Any

from .core import Block, Module, Operation, Value
from .types import StructType, Type, structs_in


class _Names:
    def __init__(self) -> None:
        self._names: dict[int, str] = {}
        self._taken: set[str] = set()
        self._anonymous = 0

    def define(self, value: Value) -> str:
        hint = value.name_hint
        if hint:
            name, count = hint, 0
            while name in self._taken:
                count += 1
                name = f"{hint}_{count}"
        else:
            name = str(self._anonymous)
            self._anonymous += 1
        self._taken.add(name)
        self._names[id(value)] = f"%{name}"
        return self._names[id(value)]

    def get(self, value: Value) -> str:
        return self._names.get(id(value), "%<unknown>")


def _format_attr(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_format_attr(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k} = {_format_attr(v)}" for k, v in sorted(value.items())) + "}"
    return str(value)


def _attr_dict(attrs: dict[str, Any]) -> str:
    return f" {_format_attr(attrs)}" if attrs else ""


_FUNC_HEADER_ATTRS = ("sym_name", "arg_names", "arg_attrs", "result_types")


class Printer:
    def __init__(self, indent: str = "  ") -> None:
        self._indent = indent
        self._lines: list[str] = []
        self._names = _Names()

    def print_module(self, module: Module) -> str:
        self._emit(0, f"module{_attr_dict(module.attrs)} {{")
        for struct in _module_structs(module):
            align = f" align({struct.align})" if struct.align else ""
            fields = ", ".join(map(str, struct.fields))
            self._emit(1, f"clike.struct @{struct.name}{align} {{{fields}}}")
        for op in module.body.ops:
            self._print_op(op, 1)
        self._emit(0, "}")
        return "\n".join(self._lines)

    def print_op(self, op: Operation) -> str:
        self._print_op(op, 0)
        return "\n".join(self._lines)

    def _emit(self, depth: int, text: str) -> None:
        self._lines.append(self._indent * depth + text)

    def _print_op(self, op: Operation, depth: int) -> None:
        if op.name == "tt.func":
            self._print_func(op, depth)
            return
        results = ", ".join(self._names.define(r) for r in op.results)
        lhs = f"{results} = " if results else ""
        operands = ", ".join(self._names.get(v) for v in op.operands)
        signature = ""
        if op.operands or op.results:
            inputs = ", ".join(str(v.type) for v in op.operands)
            outputs = ", ".join(str(r.type) for r in op.results)
            signature = f" : ({inputs}) -> ({outputs})"
        head = f'{lhs}"{op.name}"({operands}){_attr_dict(op.attrs)}'
        if not op.regions:
            self._emit(depth, head + signature)
            return
        self._emit(depth, head + " (")
        for region in op.regions:
            self._emit(depth + 1, "{")
            for block in region.blocks:
                self._print_block(block, depth + 2)
            self._emit(depth + 1, "}")
        self._emit(depth, ")" + signature)

    def _print_func(self, op: Operation, depth: int) -> None:
        block = op.body
        arg_attrs = op.attrs.get("arg_attrs", [{}] * len(block.arguments))
        args = ", ".join(f"{self._names.define(a)}: {a.type}{_attr_dict(at)}"
                         for a, at in zip(block.arguments, arg_attrs))
        results = op.attrs.get("result_types", [])
        returns = f" -> ({', '.join(map(str, results))})" if results else ""
        rest = {k: v for k, v in op.attrs.items() if k not in _FUNC_HEADER_ATTRS}
        self._emit(depth, f'tt.func @{op.attrs.get("sym_name", "?")}({args}){returns}{_attr_dict(rest)} {{')
        for nested in block.ops:
            self._print_op(nested, depth + 1)
        self._emit(depth, "}")

    def _print_block(self, block: Block, depth: int) -> None:
        if block.arguments:
            args = ", ".join(f"{self._names.define(a)}: {a.type}" for a in block.arguments)
            self._emit(depth, f"^bb({args}):")
        for op in block.ops:
            self._print_op(op, depth)


def _module_structs(module: Module) -> list[StructType]:
    found: dict[str, StructType] = {}
    for op in module.walk():
        types = [r.type for r in op.results]
        types += [a.type for region in op.regions for block in region.blocks for a in block.arguments]
        types += [v for v in op.attrs.values() if isinstance(v, Type)]
        for ty in types:
            for struct in structs_in(ty):
                found.setdefault(struct.name, struct)
    return list(found.values())


def to_string(obj: Module | Operation) -> str:
    printer = Printer()
    return printer.print_module(obj) if isinstance(obj, Module) else printer.print_op(obj)
