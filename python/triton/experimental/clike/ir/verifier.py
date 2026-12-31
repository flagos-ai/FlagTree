"""Structural checks and per-operation verifiers."""
from __future__ import annotations

from typing import Callable, Optional

from .ir import BlockArgument, Module, Operation, OpResult, Value


class VerificationError(Exception):
    pass


OP_VERIFIERS: dict[str, Callable[[Operation], Optional[str]]] = {}


def register_verifier(name: str):
    def decorate(fn: Callable[[Operation], Optional[str]]):
        OP_VERIFIERS[name] = fn
        return fn

    return decorate


def _is_visible(value: Value, user: Operation) -> bool:
    """Whether ``value`` is defined before ``user`` in an enclosing block."""
    current: Optional[Operation] = user
    while current is not None and current.parent is not None:
        block = current.parent
        if isinstance(value, BlockArgument) and value.block is block:
            return True
        if isinstance(value, OpResult) and value.op.parent is block:
            return block.ops.index(value.op) < block.ops.index(current)
        current = block.parent_op
    return False


def verify(module: Module) -> None:
    errors = []
    globals_ = {op.attrs["name"]: op.attrs["type"] for op in module.body.ops if op.name == "clike.global"}
    for op in module.walk():
        if op.name == "clike.global_ref":
            name = op.attrs.get("sym_name")
            if globals_.get(name) != op.result.type.value:
                errors.append(f"{op.name}: no matching global {name!r}")
        for i, operand in enumerate(op.operands):
            if not _is_visible(operand, op):
                errors.append(f"{op.name}: operand #{i} is not visible here")
        checker = OP_VERIFIERS.get(op.name)
        if checker is not None:
            message = checker(op)
            if message:
                errors.append(f"{op.name}: {message}")
    if errors:
        raise VerificationError("\n".join(errors))
