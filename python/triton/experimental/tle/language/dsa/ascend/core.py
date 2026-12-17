# Copyright 2026- Xcoresigma Technology Co., Ltd

from dataclasses import dataclass

import triton.language.core as tl

from triton.language.extra.cann.extension.core import ascend_address_space, sub_vec_id, sub_vec_num, sync_block_set, sync_block_wait, sync_block_all
import triton.language.extra.cann.extension as ascend_langugage_cann_extension
from triton.language.extra.cann.extension import compile_hint, custom as raw, multibuffer
from .. import semantic as _tle_semantic
from ..types import buffer as _tle_buffer

UB = ascend_address_space.UB
L1 = ascend_address_space.L1
L0A = ascend_address_space.L0A
L0B = ascend_address_space.L0B
L0C = ascend_address_space.L0C

sub_vec_id = sub_vec_id
sub_vec_num = sub_vec_num
sync_block_set = sync_block_set
sync_block_wait = sync_block_wait
sync_block_all = sync_block_all
compile_hint = compile_hint
raw = raw
multibuffer = multibuffer
PIPE = ascend_langugage_cann_extension.PIPE


@dataclass(frozen=True)
class SyncSpec:
    __triton_compile_time_value__ = True
    backend = "ascend"

    sender: str
    receiver: str
    sender_pipe: PIPE
    receiver_pipe: PIPE

    def __post_init__(self):
        if self.sender not in ("cube", "vector"):
            raise ValueError(f"sender must be 'cube' or 'vector', got {self.sender!r}")
        if self.receiver not in ("cube", "vector"):
            raise ValueError(f"receiver must be 'cube' or 'vector', got {self.receiver!r}")
        if self.sender == self.receiver:
            raise ValueError("sender and receiver must be different")
        if not isinstance(self.sender_pipe, PIPE):
            raise TypeError("sender_pipe must be an instance of PIPE")
        if not isinstance(self.receiver_pipe, PIPE):
            raise TypeError("receiver_pipe must be an instance of PIPE")


_ND2NZ_C0_BY_DTYPE = {
    tl.int8: 32,
    tl.uint8: 32,
    tl.float16: 16,
    tl.bfloat16: 16,
    tl.int16: 16,
    tl.uint16: 16,
}


def _unwrap_nd2nz_constexpr(value):
    while isinstance(value, tl.constexpr):
        value = value.value
    return value


def _nd2nz_element_dtype(value):
    dtype = value.dtype
    while hasattr(dtype, "element_ty"):
        dtype = dtype.element_ty
    return dtype


def _nd2nz_as_i64(value, name, _semantic):
    value = _unwrap_nd2nz_constexpr(value)
    if isinstance(value, bool):
        raise TypeError(f"nd2nz requires {name} to be an integer or scalar tensor, got bool {value!r}")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"nd2nz requires positive {name}, got {value}")
        return tl.tensor(_semantic.builder.get_int64(value), tl.int64)
    if isinstance(value, tl.tensor):
        if value.type.is_block():
            raise TypeError(f"nd2nz requires scalar {name}, got block tensor {value.type}")
        if value.dtype == tl.int64:
            return value
        return _semantic.cast(value, tl.int64)
    raise TypeError(f"nd2nz requires {name} to be an integer or scalar tensor, got {type(value).__name__}")


@ascend_langugage_cann_extension.builtin
def nd2nz(src, dst, rows, cols, src_stride=None, _semantic=None):
    """Copy a 2D GM ND matrix into an L1 NZ buffer via native `hivm.hir.nd2nz`.

    Args:
        src: GM scalar pointer (`ptr + off`) or 1D/2D `tl.make_block_ptr`.
        dst: 4D `[c1, m1, 16, c0]` or 3D `[c1, m_alloc, c0]` (`m_alloc % 16 == 0`)
            L1 buffer or subview, with `c0 = 32` for B8 and `c0 = 16` for B16.
        rows: Number of rows to transfer (compile-time int or runtime scalar).
        cols: Number of columns to transfer (compile-time int or runtime scalar).
        src_stride: Leading row stride in GM elements (defaults to `cols`).
    """
    src_ty = getattr(src, "type", getattr(src, "dtype", None))
    if src_ty is None or not hasattr(src_ty, "is_ptr") or not src_ty.is_ptr():
        raise TypeError(
            f"nd2nz requires src to be a GM pointer or 1D/2D block pointer, got {type(src).__name__} ({src_ty})")
    pointee = getattr(src_ty, "element_ty", None)
    if pointee is not None and hasattr(pointee, "is_block") and pointee.is_block():
        if len(pointee.shape) not in (1, 2):
            raise ValueError(f"nd2nz supports 1D/2D GM block pointers for src, got {len(pointee.shape)}D")

    if not isinstance(dst, _tle_buffer):
        raise TypeError(f"nd2nz requires dst to be a TLE L1 buffer, got {type(dst).__name__}")
    if dst.space != L1:
        raise ValueError(f"nd2nz requires dst in L1 address space, got {dst.space}")

    src_dtype = _nd2nz_element_dtype(src)
    dst_dtype = _nd2nz_element_dtype(dst)
    if src_dtype != dst_dtype:
        raise ValueError(f"nd2nz requires src dtype ({src_dtype}) to match dst dtype ({dst_dtype})")
    c0 = _ND2NZ_C0_BY_DTYPE.get(dst_dtype)
    if c0 is None:
        raise ValueError(f"nd2nz does not support dtype {dst_dtype}")

    dst_shape = tuple(int(s) for s in dst.shape)
    if len(dst_shape) == 4:
        c1, m1, m0, d0 = dst_shape
        if c1 <= 0 or m1 <= 0 or m0 != 16 or d0 != c0:
            raise ValueError(f"nd2nz requires 4D L1 dst shape [c1, m1, 16, {c0}], got {dst_shape}")
        dst_rows, dst_cols = m1 * 16, c1 * c0
    elif len(dst_shape) == 3:
        c1, m_alloc, d0 = dst_shape
        if c1 <= 0 or m_alloc <= 0 or m_alloc % 16 != 0 or d0 != c0:
            raise ValueError(
                f"nd2nz requires 3D L1 dst shape [c1, m_alloc, {c0}] with m_alloc % 16 == 0, got {dst_shape}")
        dst_rows, dst_cols = m_alloc, c1 * c0
    else:
        raise ValueError(f"nd2nz requires 3D or 4D L1 dst buffer, got {len(dst_shape)}D shape {dst_shape}")

    rows_val = _unwrap_nd2nz_constexpr(rows)
    if isinstance(rows_val, int) and not isinstance(rows_val, bool) and rows_val > dst_rows:
        raise ValueError(f"nd2nz rows ({rows_val}) exceeds dst capacity ({dst_rows})")
    cols_val = _unwrap_nd2nz_constexpr(cols)
    if isinstance(cols_val, int) and not isinstance(cols_val, bool) and cols_val > dst_cols:
        raise ValueError(f"nd2nz cols ({cols_val}) exceeds dst capacity ({dst_cols})")

    stride_arg = _unwrap_nd2nz_constexpr(src_stride)
    if stride_arg is None:
        stride_arg = cols

    rows_i64 = _nd2nz_as_i64(rows, "rows", _semantic)
    cols_i64 = _nd2nz_as_i64(cols, "cols", _semantic)
    stride_i64 = _nd2nz_as_i64(stride_arg, "src_stride", _semantic)

    dst_t = _tle_semantic.to_tensor(dst, True, _semantic.builder)
    builder = getattr(_semantic.builder, "_ascend_builder")
    attrs = {
        "hivm.tcore_type": builder.get_core_type_attr(ascend_langugage_cann_extension.CORE.CUBE.value),
        "hivm.pipe": builder.get_pipe_attr(PIPE.PIPE_MTE2.value),
        "hivm.vf_mode": builder.get_vf_mode_attr(ascend_langugage_cann_extension.MODE.SIMD.value),
        "symbol": builder.get_string_attr("__builtin_nd2nz"),
    }
    res = builder.create_custom_op(
        "__builtin_nd2nz",
        attrs,
        [src.handle, rows_i64.handle, cols_i64.handle, stride_i64.handle],
        [dst_t.handle],
        [],
    )
    out_t = tl.tensor(res[0], dst_t.type)
    _tle_semantic.to_buffer(out_t, None, dst, _semantic.builder)
    return None
