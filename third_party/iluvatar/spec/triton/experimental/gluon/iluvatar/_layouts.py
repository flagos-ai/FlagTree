from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from triton.language.core import _unwrap_if_constexpr

from triton.experimental.gluon.language._layouts import (
    BlockedLayout,
    DistributedLayout,
    DotOperandLayout,
    SwizzledSharedLayout,
)

__all__ = [
    "IluvatarBlockedLayout",
    "IluvatarDotOperandLayout",
    "IluvatarMMALayout",
    "IluvatarSwizzledSharedLayout",
]


@dataclass(frozen=True, eq=True)
class IluvatarMMALayout(DistributedLayout):
    """
    Represents a layout for Iluvatar TCU (tensor core unit) operations.

    Args:
        version (List[int]): [major, minor] version of the MMA instruction. The TCU is MMA v1 only,
            so major must be 1. Minor selects the operand swizzling variant and is 0 unless a
            compiler pass rewrote it.
        warps_per_cta (List[int]): The warp layout in the block. Each warp computes a 16x16 tile.
        instr_shape (List[int]): The shape in the form of (M, N, K) of the TCU instruction:
            [16, 16, 32] for int8 operands, [16, 16, 16] otherwise.
        cga_layout (Optional[List[List[int]]]): Bases describing CTA tiling.
    """
    version: List[int]
    warps_per_cta: List[int]
    instr_shape: List[int]
    cga_layout: List[List[int]] = field(default_factory=list)

    def __post_init__(self):
        super().__setattr__("version", _unwrap_if_constexpr(self.version))
        super().__setattr__("warps_per_cta", _unwrap_if_constexpr(self.warps_per_cta))
        super().__setattr__("instr_shape", _unwrap_if_constexpr(self.instr_shape))

        object.__setattr__(self, "cga_layout", self.cga_layout)
        self.verify()

    def _to_ir(self, builder):
        return builder.get_iluvatar_mma_layout(
            self.version,
            self.warps_per_cta,
            self.cga_layout,
            self.instr_shape,
        )

    def mangle(self) -> str:
        cga_layout = "_".join("~".join(map(str, vec)) for vec in self.cga_layout) if self.cga_layout else ""
        return f"IMMA_{self.version}_{self.warps_per_cta}_{self.instr_shape}_{cga_layout}_IMMA"

    def verify(self):
        assert len(self.version) == 2, "version must be in the [major, minor] form"
        assert self.version[0] == 1, f"the Iluvatar TCU is MMA v1 only, got major version {self.version[0]}"
        assert 0 <= self.version[1] <= 3, "minor version must be in the [0, 3] range"
        assert len(self.instr_shape) == 3, "instr_shape must follow the (M, N, K) format"
        assert list(self.instr_shape[0:2]) == [16,
                                               16], f"invalid intrinsic shape {self.instr_shape}, M and N must be 16"
        assert self.instr_shape[2] in [16, 32], f"invalid intrinsic shape {self.instr_shape}, K must be 16 or 32"

        rank = len(self.warps_per_cta)
        assert all(len(vec) == rank for vec in self.cga_layout), "cga_layout basis rank mismatch"

    def __hash__(self):
        return hash((tuple(self.version), tuple(self.warps_per_cta), tuple(self.instr_shape),
                     tuple(tuple(vec) for vec in self.cga_layout)))

    @property
    def rank(self):
        return len(self.warps_per_cta)


# The layouts below extend core layouts with Iluvatar-only fields. Their `__eq__`
# and `__hash__` treat an all-default instance as its core counterpart, so mixing
# them with core layouts in layout comparisons stays well-defined.
@dataclass(frozen=True, eq=False)
class IluvatarBlockedLayout(BlockedLayout):
    """
    A BlockedLayout describing an Iluvatar SME (streaming memory engine) access.

    Args:
        load_type (int): CorexLoadType. ``0`` is a normal blocked layout; any
            other value distributes the tensor in hardware tiles and says how
            they are addressed. ivcore11 uses ``CorexLoadSME`` (1).
        sme_mask (bool): Whether this layout carries an SME mask.
        sme_warps_per_cta (Optional[List[int]]): Warp distribution used by SME.
    """
    load_type: int = 0
    sme_mask: bool = False
    sme_warps_per_cta: List[int] = field(default_factory=list)

    def __post_init__(self):
        super().__post_init__()
        super().__setattr__("load_type", _unwrap_if_constexpr(self.load_type))
        super().__setattr__("sme_mask", _unwrap_if_constexpr(self.sme_mask))
        super().__setattr__("sme_warps_per_cta", _unwrap_if_constexpr(self.sme_warps_per_cta))
        assert not self.sme_warps_per_cta or len(self.sme_warps_per_cta) == len(self.order)

    def _to_ir(self, builder):
        return builder.get_blocked_layout(
            self.size_per_thread,
            self.threads_per_warp,
            self.warps_per_cta,
            self.order,
            self.cga_layout,
            self.load_type,
            self.sme_mask,
            self.sme_warps_per_cta,
        )

    def mangle(self) -> str:
        result = super().mangle()
        if self.load_type or self.sme_mask or self.sme_warps_per_cta:
            sme_warps_per_cta = "_".join(map(str, self.sme_warps_per_cta))
            result += f"SME{self.load_type}_{int(self.sme_mask)}_{sme_warps_per_cta}SME"
        return result

    def __repr__(self):
        fields = (f"size_per_thread={self.size_per_thread!r}, threads_per_warp={self.threads_per_warp!r}, "
                  f"warps_per_cta={self.warps_per_cta!r}, order={self.order!r}, cga_layout={self.cga_layout!r}")
        if self.load_type or self.sme_mask or self.sme_warps_per_cta:
            fields += (f", load_type={self.load_type!r}, sme_mask={self.sme_mask!r}, "
                       f"sme_warps_per_cta={self.sme_warps_per_cta!r}")
        return f"IluvatarBlockedLayout({fields})"

    def __eq__(self, other):
        if not isinstance(other, BlockedLayout):
            return NotImplemented
        return _base_eq(BlockedLayout, self, other) and _sme_extra(self) == _sme_extra(other)

    def __hash__(self):
        values = (tuple(self.size_per_thread), tuple(self.threads_per_warp), tuple(self.warps_per_cta),
                  tuple(self.order), tuple(tuple(vec) for vec in self.cga_layout))
        return hash(values + _sme_extra(self))


@dataclass(frozen=True, eq=False)
class IluvatarDotOperandLayout(DotOperandLayout):
    """
    A DotOperandLayout whose operand is fed by the Iluvatar SME.

    Args:
        use_sme (int): SME operand selector. Defaults to 0.
        k_rotate (int): Iluvatar chain-dot K rotation. Defaults to 0.
    """
    use_sme: int = 0
    k_rotate: int = 0

    def __post_init__(self):
        super().__post_init__()
        super().__setattr__("use_sme", _unwrap_if_constexpr(self.use_sme))
        super().__setattr__("k_rotate", _unwrap_if_constexpr(self.k_rotate))

    def _to_ir(self, builder):
        return builder.get_dot_operand_layout(self.operand_index, self.parent._to_ir(builder), self.k_width,
                                              self.use_sme, self.k_rotate)

    def mangle(self) -> str:
        result = super().mangle()
        if self.use_sme or self.k_rotate:
            result += f"SME{self.use_sme}_{self.k_rotate}SME"
        return result

    def __repr__(self):
        fields = f"operand_index={self.operand_index!r}, parent={self.parent!r}, k_width={self.k_width!r}"
        if self.use_sme or self.k_rotate:
            fields += f", use_sme={self.use_sme!r}, k_rotate={self.k_rotate!r}"
        return f"IluvatarDotOperandLayout({fields})"

    def __eq__(self, other):
        if not isinstance(other, DotOperandLayout):
            return NotImplemented
        return (_base_eq(DotOperandLayout, self, other) and self.use_sme == getattr(other, "use_sme", 0)
                and self.k_rotate == getattr(other, "k_rotate", 0))

    def __hash__(self):
        values = (self.operand_index, self.parent, self.k_width)
        if self.use_sme or self.k_rotate:
            values += (self.use_sme, self.k_rotate)
        return hash(values)


@dataclass(frozen=True, eq=False)
class IluvatarSwizzledSharedLayout(SwizzledSharedLayout):
    """
    A SwizzledSharedLayout laid out for the Iluvatar TCU.

    Args:
        use_tcu (bool): Whether this is a TCU shared layout.
    """
    use_tcu: bool = False

    def __post_init__(self):
        super().__post_init__()
        super().__setattr__("use_tcu", _unwrap_if_constexpr(self.use_tcu))

    def _to_ir(self, builder):
        return builder.get_swizzled_shared_layout(
            self.vec,
            self.per_phase,
            self.max_phase,
            self.order,
            self.cga_layout,
            self.use_tcu,
        )

    def mangle(self) -> str:
        result = super().mangle()
        if self.use_tcu:
            result += "TCU"
        return result

    def __repr__(self):
        fields = (f"vec={self.vec!r}, per_phase={self.per_phase!r}, max_phase={self.max_phase!r}, "
                  f"order={self.order!r}, cga_layout={self.cga_layout!r}")
        if self.use_tcu:
            fields += f", use_tcu={self.use_tcu!r}"
        return f"IluvatarSwizzledSharedLayout({fields})"

    def __eq__(self, other):
        if not isinstance(other, SwizzledSharedLayout):
            return NotImplemented
        return _base_eq(SwizzledSharedLayout, self, other) and self.use_tcu == getattr(other, "use_tcu", False)

    def __hash__(self):
        values = (self.vec, self.per_phase, self.max_phase, tuple(self.order),
                  tuple(tuple(vec) for vec in self.cga_layout))
        if self.use_tcu:
            values += (self.use_tcu, )
        return hash(values)


def _base_eq(base_cls, lhs, rhs):
    getter = base_cls.__dataclass_fields__
    return all(getattr(lhs, name) == getattr(rhs, name) for name in getter)


def _sme_extra(layout):
    load_type = getattr(layout, "load_type", 0)
    sme_mask = getattr(layout, "sme_mask", False)
    sme_warps_per_cta = tuple(getattr(layout, "sme_warps_per_cta", ()) or ())
    if not (load_type or sme_mask or sme_warps_per_cta):
        return ()
    return (load_type, sme_mask, sme_warps_per_cta)
