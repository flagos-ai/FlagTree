"""Core data model: Value, Operation, Block, Region and Module."""
from __future__ import annotations

from typing import Any, Iterator, Optional, Sequence

from .types import Type


class Use:
    __slots__ = ("user", "index")

    def __init__(self, user: "Operation", index: int) -> None:
        self.user = user
        self.index = index


class Value:
    """An SSA value, either an operation result or a block argument."""

    __slots__ = ("type", "name_hint", "_uses")

    def __init__(self, type: Type, name_hint: str = "") -> None:
        self.type = type
        self.name_hint = name_hint
        self._uses: list[Use] = []

    @property
    def uses(self) -> tuple[Use, ...]:
        return tuple(self._uses)

    @property
    def users(self) -> tuple["Operation", ...]:
        return tuple({id(u.user): u.user for u in self._uses}.values())

    def replace_all_uses_with(self, other: "Value") -> None:
        if other is self:
            return
        for use in tuple(self._uses):
            use.user.set_operand(use.index, other)

    def _remove_use(self, user: "Operation", index: int) -> None:
        for i, use in enumerate(self._uses):
            if use.user is user and use.index == index:
                del self._uses[i]
                return
        raise AssertionError("use list out of sync")

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name_hint or '?'}: {self.type}>"


class OpResult(Value):
    __slots__ = ("op", "index")

    def __init__(self, op: "Operation", index: int, type: Type) -> None:
        super().__init__(type)
        self.op = op
        self.index = index


class BlockArgument(Value):
    __slots__ = ("block", "index")

    def __init__(self, block: "Block", index: int, type: Type, name_hint: str = "") -> None:
        super().__init__(type, name_hint)
        self.block = block
        self.index = index


class Operation:
    """A generic operation. Its meaning is given by ``name`` and ``attrs``."""

    __slots__ = ("name", "_operands", "results", "attrs", "regions", "parent", "loc")

    def __init__(
        self,
        name: str,
        operands: Sequence[Value] = (),
        result_types: Sequence[Type] = (),
        attrs: Optional[dict[str, Any]] = None,
        regions: int = 0,
        loc: Any = None,
    ) -> None:
        self.name = name
        self.attrs: dict[str, Any] = dict(attrs or {})
        self.loc = loc
        self.parent: Optional[Block] = None
        self._operands = list(operands)
        for i, value in enumerate(self._operands):
            value._uses.append(Use(self, i))
        self.results = [OpResult(self, i, ty) for i, ty in enumerate(result_types)]
        self.regions = [Region(self) for _ in range(regions)]

    @property
    def operands(self) -> tuple[Value, ...]:
        return tuple(self._operands)

    def operand(self, index: int) -> Value:
        return self._operands[index]

    def set_operand(self, index: int, value: Value) -> None:
        old = self._operands[index]
        if old is value:
            return
        old._remove_use(self, index)
        self._operands[index] = value
        value._uses.append(Use(self, index))

    @property
    def result(self) -> OpResult:
        if len(self.results) != 1:
            raise ValueError(f"{self.name} has {len(self.results)} results")
        return self.results[0]

    @property
    def region(self) -> "Region":
        if len(self.regions) != 1:
            raise ValueError(f"{self.name} has {len(self.regions)} regions")
        return self.regions[0]

    @property
    def body(self) -> "Block":
        return self.region.block

    def add_region(self) -> "Region":
        region = Region(self)
        self.regions.append(region)
        return region

    def erase(self) -> None:
        if any(r.uses for r in self.results):
            raise ValueError(f"cannot erase {self.name}: results still used")
        self._unlink()
        self._drop_uses()

    def _drop_uses(self) -> None:
        for region in self.regions:
            for block in region.blocks:
                for op in block.ops:
                    op._drop_uses()
        for i, value in enumerate(self._operands):
            value._remove_use(self, i)
        self._operands = []

    def _unlink(self) -> None:
        if self.parent is not None:
            self.parent.ops.remove(self)
            self.parent = None

    def walk(self) -> Iterator["Operation"]:
        yield self
        for region in self.regions:
            for block in region.blocks:
                yield from block.walk()

    def __repr__(self) -> str:
        return f"<Operation {self.name}>"


class Block:
    __slots__ = ("arguments", "ops", "parent")

    def __init__(self, arg_types: Sequence[Type] = (), parent: Optional["Region"] = None) -> None:
        self.parent = parent
        self.ops: list[Operation] = []
        self.arguments = [BlockArgument(self, i, ty) for i, ty in enumerate(arg_types)]

    @property
    def parent_op(self) -> Optional[Operation]:
        return self.parent.parent_op if self.parent is not None else None

    def append(self, op: Operation) -> Operation:
        op._unlink()
        self.ops.append(op)
        op.parent = self
        return op

    def insert(self, index: int, op: Operation) -> Operation:
        op._unlink()
        self.ops.insert(index, op)
        op.parent = self
        return op

    @property
    def terminator(self) -> Optional[Operation]:
        return self.ops[-1] if self.ops else None

    def walk(self) -> Iterator[Operation]:
        for op in list(self.ops):
            yield from op.walk()

    def __iter__(self) -> Iterator[Operation]:
        return iter(self.ops)

    def __len__(self) -> int:
        return len(self.ops)


class Region:
    __slots__ = ("blocks", "parent_op")

    def __init__(self, parent_op: Optional[Operation] = None) -> None:
        self.parent_op = parent_op
        self.blocks: list[Block] = []

    def add_block(self, arg_types: Sequence[Type] = ()) -> Block:
        block = Block(arg_types, self)
        self.blocks.append(block)
        return block

    @property
    def block(self) -> Block:
        if len(self.blocks) != 1:
            raise ValueError(f"region has {len(self.blocks)} blocks, expected 1")
        return self.blocks[0]


class Module:
    __slots__ = ("region", "attrs")

    def __init__(self, attrs: Optional[dict[str, Any]] = None) -> None:
        self.attrs: dict[str, Any] = dict(attrs or {})
        self.region = Region()
        self.region.add_block()

    @property
    def body(self) -> Block:
        return self.region.block

    @property
    def functions(self) -> list[Operation]:
        return [op for op in self.body.ops if op.name == "tt.func"]

    def function(self, name: str) -> Operation:
        for op in self.functions:
            if op.attrs.get("sym_name") == name:
                return op
        raise KeyError(f"no function named {name!r}")

    def walk(self) -> Iterator[Operation]:
        yield from self.body.walk()

    def __str__(self) -> str:
        from .printer import to_string
        return to_string(self)
