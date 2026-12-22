from __future__ import annotations

from triton.language import core, standard
from triton.runtime.jit import jit

_VALID_LAYOUTS = ("sw3", "kpe")
_VALID_PV_LAYOUTS = ("sw3", )


def _validate_layout(layout: str, valid_layouts=_VALID_LAYOUTS) -> str:
    layout = core._unwrap_if_constexpr(layout)
    if not isinstance(layout, str) or layout not in valid_layouts:
        raise ValueError(f"Unsupported direct_lds layout {layout!r}; expected one of {valid_layouts}")
    return layout


@core.builtin
def direct_lds_load(
    pointer,
    mask=None,
    other=None,
    boundary_check=(),
    padding_option="",
    cache_modifier="",
    eviction_policy="",
    volatile=False,
    layout="sw3",
    p_nocvt=False,
    _semantic=None,
):
    """Load a 2D tensor into LDS using HCU direct-to-LDS swizzle attributes."""
    layout = _validate_layout(layout)
    mask = core._unwrap_if_constexpr(mask)
    other = core._unwrap_if_constexpr(other)
    boundary_check = core._unwrap_if_constexpr(boundary_check)
    padding_option = core._unwrap_if_constexpr(padding_option)
    eviction_policy = core._unwrap_if_constexpr(eviction_policy)
    volatile = bool(core._unwrap_if_constexpr(volatile))
    if mask is not None or other is not None:
        raise ValueError("direct_lds_load does not support 'mask' or 'other'")
    if boundary_check:
        raise ValueError("direct_lds_load does not support 'boundary_check'")
    if padding_option != "":
        raise ValueError("direct_lds_load does not support 'padding_option'")
    if eviction_policy != "":
        raise ValueError("direct_lds_load does not support 'eviction_policy'")
    if volatile:
        raise ValueError("direct_lds_load does not support 'volatile=True'")
    # p_nocvt is accepted for caller compatibility; it is a no-op for sw3/kpe.
    _ = core._unwrap_if_constexpr(p_nocvt)

    res = core.load(
        pointer,
        mask=mask,
        other=other,
        boundary_check=boundary_check,
        padding_option=padding_option,
        cache_modifier=cache_modifier,
        eviction_policy=eviction_policy,
        volatile=volatile,
        _semantic=_semantic,
    )
    builder = _semantic.builder
    res.handle.set_attr("hcug.direct_lds", builder.get_bool_attr(True))
    res.handle.set_attr("hcug.direct_lds_layout", builder.get_string_attr(layout))
    return res


@core.builtin
def pv_dot(
    input,
    other,
    acc=None,
    input_precision=None,
    allow_tf32=None,
    max_num_imprecise_acc=None,
    out_dtype=core.float32,
    layout="sw3",
    tile_mode="default",
    imm=True,
    sched_barrier=0,
    p_in_regs=False,
    p_nocvt=False,
    _semantic=None,
):
    """Emit a ``tt.dot`` annotated for HCU direct-LDS PV fast lowering."""
    layout = _validate_layout(layout, _VALID_PV_LAYOUTS)
    tile_mode = core._unwrap_if_constexpr(tile_mode)
    if tile_mode != "default":
        raise ValueError(f"Unsupported pv_dot tile_mode {tile_mode!r}; expected 'default'")
    imm = bool(core._unwrap_if_constexpr(imm))
    if not imm:
        raise ValueError("pv_dot requires imm=True")
    sched_barrier = core._unwrap_if_constexpr(sched_barrier)
    if isinstance(sched_barrier, bool) or not isinstance(sched_barrier, int) or not (0 <= sched_barrier <= 8):
        raise ValueError(f"pv_dot sched_barrier must be an integer in [0, 8], got {sched_barrier!r}")
    p_in_regs = bool(core._unwrap_if_constexpr(p_in_regs))
    p_nocvt = bool(core._unwrap_if_constexpr(p_nocvt))

    res = core.dot(
        input,
        other,
        acc=acc,
        input_precision=input_precision,
        allow_tf32=allow_tf32,
        max_num_imprecise_acc=max_num_imprecise_acc,
        out_dtype=out_dtype,
        _semantic=_semantic,
    )
    builder = _semantic.builder
    res.handle.set_attr("hcug.pv_fast", builder.get_bool_attr(True))
    res.handle.set_attr("hcug.pv_fast_layout", builder.get_string_attr(layout))
    res.handle.set_attr("hcug.pv_fast_barrier", builder.get_int32_attr(sched_barrier))
    if p_in_regs:
        res.handle.set_attr("hcug.p_in_regs", builder.get_bool_attr(True))
    if p_nocvt:
        res.handle.set_attr("hcug.p_nocvt", builder.get_bool_attr(True))
    return res


@core.builtin
def dot_operand_nocvt(x, in_regs=True, _semantic=None):
    """Mark an op-produced dot operand A tensor as in-register MFMA operand (nocvt)."""
    in_regs = bool(core._unwrap_if_constexpr(in_regs))
    builder = _semantic.builder
    x.handle.set_attr("hcug.p_nocvt", builder.get_bool_attr(True))
    if in_regs:
        x.handle.set_attr("hcug.p_in_regs", builder.get_bool_attr(True))
    return x


@core.builtin
def _mark_lane_any(cmp, _semantic=None):
    cmp.handle.set_attr("hcug.lane_any", _semantic.builder.get_bool_attr(True))
    return cmp


@jit
def lane_any(x):
    """Compute ``tl.max(x, axis=0) > 0.0`` tagged for HCU ``hcug.lane_any`` lowering."""
    return _mark_lane_any(standard.max(x, axis=0) > 0.0)


__all__ = [
    "direct_lds_load",
    "pv_dot",
    "dot_operand_nocvt",
    "lane_any",
]
