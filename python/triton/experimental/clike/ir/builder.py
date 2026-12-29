"""Insertion-point builder."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Optional, Sequence

from .core import Block, Operation, Value
from .types import Type


class Builder:
    def __init__(self, block: Optional[Block] = None, index: Optional[int] = None) -> None:
        self.block = block
        self.index = index  # None appends to the end of the block.

    @classmethod
    def before(cls, op: Operation) -> "Builder":
        assert op.parent is not None, "operation is not in a block"
        return cls(op.parent, op.parent.ops.index(op))

    @classmethod
    def after(cls, op: Operation) -> "Builder":
        assert op.parent is not None, "operation is not in a block"
        return cls(op.parent, op.parent.ops.index(op) + 1)

    @contextmanager
    def at_end(self, block: Block) -> Iterator["Builder"]:
        """Temporarily insert at the end of ``block``."""
        saved = self.block, self.index
        self.block, self.index = block, None
        try:
            yield self
        finally:
            self.block, self.index = saved

    def insert(self, op: Operation) -> Operation:
        if self.block is None:
            raise ValueError("builder has no insertion point")
        if self.index is None:
            self.block.append(op)
        else:
            self.block.insert(self.index, op)
            self.index += 1
        return op

    def create(
        self,
        name: str,
        operands: Sequence[Value] = (),
        result_types: Sequence[Type] = (),
        attrs: Optional[dict[str, Any]] = None,
        regions: int = 0,
        loc: Any = None,
    ) -> Operation:
        return self.insert(Operation(name, operands, result_types, attrs, regions, loc))
