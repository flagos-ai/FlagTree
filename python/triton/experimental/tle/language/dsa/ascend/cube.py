# Copyright 2026- FlagOS Contributors
"""Unified Ascend 910B Cube / Load3D TLE frontend builtins.

Provides a clean, Pythonic TLE frontend on top of the 8 atomic `custom_ops`
primitives (`copy_gm_to_l1`, `load3d_l1_to_l0a/b`, `load2d_l1_to_l0a/b`,
`mmad_l0`, `fixpipe_l0c_to_gm/l1`):

  - ``tle.dsa.ascend.copy_gm_to_l1(...)``
  - ``tle.dsa.ascend.load3d(..., target=L0A | L0B)``
  - ``tle.dsa.ascend.load2d(..., target=L0A | L0B)``
  - ``tle.dsa.ascend.mmad(...)``
  - ``tle.dsa.ascend.fixpipe(..., dst_gm=... | None)``

All builtins expand completely at Triton AST-to-TTIR compile time into the
exact same ``hivm.hir.custom`` IR with zero runtime or memory overhead, and
decouple operator code from future BiShengIR native ``hivm.hir.load3d``
lowering.
"""

import triton.language as tl

from . import core as _ascend_core
from .compat import builtin


def _unwrap(val):
    val = tl.core._unwrap_if_constexpr(val)
    if hasattr(val, "values"):
        return tuple(_unwrap(v) for v in val.values)
    if isinstance(val, (tuple, list)):
        return tuple(_unwrap(v) for v in val)
    return val


def _pair(val, name):
    val = _unwrap(val)
    if isinstance(val, tuple):
        if len(val) != 2:
            raise ValueError(f"{name} must be an int or 2-tuple, got length {len(val)}")
        return val[0], val[1]
    return val, val


def _quad_padding(val):
    """Normalize padding into (pad_left, pad_right, pad_top, pad_bot)."""
    val = _unwrap(val)
    if isinstance(val, tuple):
        if len(val) == 2:
            ph, pw = val
            return pw, pw, ph, ph
        if len(val) == 4:
            return val[0], val[1], val[2], val[3]
        raise ValueError(f"padding must be int, (ph, pw), or (left, right, top, bot), got length {len(val)}")
    return val, val, val, val


def _same_addr_space(val, ref) -> bool:
    if val == ref:
        return True
    if type(val) is type(ref) and getattr(val, "__dict__", None) == getattr(ref, "__dict__", None):
        return True
    return False


def _resolve_l0_target(target, op_prefix, default_suffix):
    target_val = _unwrap(target)
    if target_val is None:
        return f"{op_prefix}_l1_to_{default_suffix}"
    if isinstance(target_val, str):
        norm = target_val.lower()
        if norm in ("l0a", "l0b"):
            return f"{op_prefix}_l1_to_{norm}"
    if _same_addr_space(target_val, _ascend_core.L0A):
        return f"{op_prefix}_l1_to_l0a"
    if _same_addr_space(target_val, _ascend_core.L0B):
        return f"{op_prefix}_l1_to_l0b"
    raise ValueError(f"{op_prefix} target must be L0A or L0B, got {target_val!r}")


def _as_arg(val):
    """Preserve runtime tl.tensor values and wrap Python scalars as tl.constexpr."""
    val = _unwrap(val)
    if isinstance(val, tl.tensor):
        return val
    if isinstance(val, bool):
        return tl.constexpr(1 if val else 0)
    if isinstance(val, int):
        return tl.constexpr(int(val))
    return val


def _to_i64(val, _semantic):
    val = _unwrap(val)
    if isinstance(val, tl.tensor):
        if val.dtype == tl.int64:
            return val
        return tl.cast(val, tl.int64, _semantic=_semantic)
    return tl.cast(tl.constexpr(int(val)), tl.int64, _semantic=_semantic)


def _scalar_dtype(value):
    dtype = value.dtype
    while hasattr(dtype, "element_ty"):
        dtype = dtype.element_ty
    return dtype


def _dispatch(op_name, args, out, _semantic):
    norm_args = [_as_arg(a) for a in args]
    return _ascend_core.raw(op_name, *norm_args, out=out, _semantic=_semantic)


@builtin
def copy_gm_to_l1(
    src,
    out,
    len_burst_32b,
    src_offset=0,
    dst_offset=0,
    n_burst=1,
    src_gap_32b=0,
    dst_gap_32b=0,
    _semantic=None,
):
    """Linear burst DMA from GM to L1/CBUF in units of 32-byte blocks."""
    args = [src, _to_i64(src_offset, _semantic), dst_offset, n_burst, len_burst_32b, src_gap_32b, dst_gap_32b]
    return _dispatch("copy_gm_to_l1", args, out, _semantic)


@builtin
def load3d(
    src_l1,
    out,
    hw,
    channels,
    kernel_size,
    m_ext,
    k_ext,
    target=None,
    stride=1,
    padding=0,
    dilation=1,
    m_start=0,
    k_start=0,
    src_offset=0,
    dst_byte_offset=0,
    _semantic=None,
):
    """Unified hardware LoadData3Dv2 (L1/CBUF -> L0A or L0B).

    Args:
        src_l1: 1D L1/CBUF 5HD feature-map buffer (C0=16 for fp16/bf16, C0=8 for fp32).
        out: 1D L1 SSA dependency token buffer (same dtype as src_l1).
        hw: (l1_h, l1_w) feature-map height and width in L1.
        channels: Input channel count (C1 * C0).
        kernel_size: int or (kh, kw).
        m_ext, k_ext: im2col output M and K tile extents.
        target: ``tle.dsa.ascend.L0A`` (default, forward Conv) or
            ``tle.dsa.ascend.L0B`` (backward dW).
        stride: int or (sh, sw), default 1.
        padding: int, (ph, pw), or (pad_left, pad_right, pad_top, pad_bot), default 0.
        dilation: int or (dh, dw), default 1.
        m_start, k_start: Starting M and K coordinates in the im2col matrix.
        src_offset: Starting element offset in src_l1.
        dst_byte_offset: Hardware L0A/L0B destination byte offset (e.g. 0 or 32768).
    """
    op_name = _resolve_l0_target(target, "load3d", "l0a")
    l1_h, l1_w = _pair(hw, "hw")
    kh, kw = _pair(kernel_size, "kernel_size")
    sh, sw = _pair(stride, "stride")
    dh, dw = _pair(dilation, "dilation")
    pad_left, pad_right, pad_top, pad_bot = _quad_padding(padding)
    args = [
        src_l1, src_offset, dst_byte_offset, l1_h, l1_w, channels, pad_left, pad_right, pad_top, pad_bot, kh, kw, sh,
        sw, dh, dw, m_start, k_start, m_ext, k_ext
    ]
    return _dispatch(op_name, args, out, _semantic)


@builtin
def load2d(
    src_l1,
    out,
    repeat,
    target=None,
    src_offset=0,
    dst_byte_offset=0,
    src_stride_512b=1,
    transpose=False,
    _semantic=None,
):
    """Unified hardware LoadData2D (L1/CBUF -> L0A or L0B) in 512B fractal blocks."""
    op_name = _resolve_l0_target(target, "load2d", "l0b")
    transpose_val = _unwrap(transpose)
    if _scalar_dtype(src_l1) == tl.float32 and isinstance(transpose_val, (bool, int)) and transpose_val != 0:
        raise ValueError("load2d does not support transpose=True for fp32 on dav-c220")
    args = [src_l1, src_offset, dst_byte_offset, repeat, src_stride_512b, transpose]
    return _dispatch(op_name, args, out, _semantic)


@builtin
def mmad(
    a_tok,
    b_tok,
    out,
    m,
    k,
    n,
    init_c=True,
    a_byte_offset=0,
    b_byte_offset=0,
    c_byte_offset=0,
    _semantic=None,
):
    """Cube matrix multiply-accumulate: L0C[M, N] (+)= L0A[M, K] @ L0B[K, N]."""
    args = [a_tok, b_tok, a_byte_offset, b_byte_offset, c_byte_offset, m, k, n, init_c]
    return _dispatch("mmad_l0", args, out, _semantic)


@builtin
def fixpipe(
    c_tok,
    out,
    m,
    n,
    dst_gm=None,
    c_byte_offset=0,
    dst_offset=0,
    src_stride=None,
    dst_stride=None,
    relu=False,
    nz2nd=True,
    _semantic=None,
):
    """Unified Cube Fixpipe from L0C (fp32) to GM or L1/CBUF.

    When ``dst_gm`` is provided, stores L0C -> GM (``fixpipe_l0c_to_gm``) and
    uses ``out`` as the 2D L1 completion token (e.g. shape ``(16, 16)``). When
    ``dst_gm`` is None, stores L0C -> L1 directly into ``out``
    (``fixpipe_l0c_to_l1``) for on-chip fusion.

    Note:
        When ``nz2nd=True``, ``dst_stride`` is in elements (defaults to ``n``).
        When ``nz2nd=False`` (NZ layout), ``dst_stride`` is in 32-byte blocks
        (for 16-bit fp16/bf16 this equals ``m``).
    """
    m_val = _unwrap(m)
    n_val = _unwrap(n)
    nz2nd_val = _unwrap(nz2nd)
    nz2nd_i32 = (1 if nz2nd_val else 0) if isinstance(nz2nd_val, bool) else nz2nd_val
    src_s = m_val if _unwrap(src_stride) is None else _unwrap(src_stride)
    dst_s = (n_val if nz2nd_i32 != 0 else m_val) if _unwrap(dst_stride) is None else _unwrap(dst_stride)

    dst_gm_val = _unwrap(dst_gm)
    if dst_gm_val is not None:
        args = [
            c_tok, dst_gm_val, c_byte_offset,
            _to_i64(dst_offset, _semantic), m_val, n_val, src_s, dst_s, relu, nz2nd_i32
        ]
        return _dispatch("fixpipe_l0c_to_gm", args, out, _semantic)

    args = [c_tok, c_byte_offset, dst_offset, m_val, n_val, src_s, dst_s, relu, nz2nd_i32]
    return _dispatch("fixpipe_l0c_to_l1", args, out, _semantic)


__all__ = [
    "copy_gm_to_l1",
    "load3d",
    "load2d",
    "mmad",
    "fixpipe",
]
