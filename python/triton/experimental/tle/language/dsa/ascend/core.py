# Copyright 2026- Xcoresigma Technology Co., Ltd

from dataclasses import dataclass

import triton.language.core as tl

from triton.language.extra.cann.extension.core import ascend_address_space, sub_vec_id, sub_vec_num, sync_block_set, sync_block_wait, sync_block_all
import triton.language.extra.cann.extension as ascend_langugage_cann_extension
from triton.language.extra.cann.extension import compile_hint, custom as raw, multibuffer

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


def _is_cann_92_or_newer(version: str) -> bool:
    parts = version.split(".")
    if len(parts) < 2:
        return False
    try:
        return (int(parts[0]), int(parts[1])) >= (9, 2)
    except ValueError:
        return False


@ascend_langugage_cann_extension.builtin
def mmad_l1(a, b, acc, init=True, transpose_b=False, keep_l0c=False, _semantic=None):
    """Multiply two Ascend tiles using native HIVM L1 MMAD, returning the accumulator.

    Rank-2 operands use logical matrix shapes. Rank-4 operands describe physical
    NZ storage [column_blocks, row_blocks, 16, c0], with c0=32 for INT8 or
    16 for BF16; L0C uses c0=16. transpose_b operates on the unpacked B.
    init=True clears the accumulator. init=False adds to its previous value.
    For signed INT8, every partial sum must fit in INT32. Overflow can
    saturate on Cube or wrap when the initial value is added separately.
    Set keep_l0c=True only when the caller keeps the result in an L0C buffer
    and handles its eventual Fixpipe writeback. On 910B with CANN >= 9.2,
    when the Cube primitives are installed, supported packed tiles lower
    directly to LoadData and MMAD. This path uses L0A/L0B from offset zero
    and reserves events 4 and 5 between the M, MTE1 and FIX pipelines. Do not
    keep other L0 operands live across a call. The NZ views must have
    contiguous physical strides.
    """
    transpose_b = tl._unwrap_if_constexpr(transpose_b)
    if not isinstance(transpose_b, bool):
        raise ValueError("transpose_b must be a compile-time boolean")
    keep_l0c = tl._unwrap_if_constexpr(keep_l0c)
    if not isinstance(keep_l0c, bool):
        raise ValueError("keep_l0c must be a compile-time boolean")
    if not all(isinstance(x, tl.tensor) and x.type.is_block() for x in (a, b, acc)):
        raise TypeError("mmad_l1 requires three matrix tiles")
    if a.dtype not in (tl.int8, tl.bfloat16) or a.dtype != b.dtype:
        raise TypeError("mmad_l1 requires matching signed INT8 or BF16 inputs")
    expected = tl.int32 if a.dtype == tl.int8 else tl.float32
    if acc.dtype != expected:
        raise TypeError(f"mmad_l1 requires a {expected} accumulator")
    sa, sb, sc = (list(tile.type.shape) for tile in (a, b, acc))
    if len(sa) == len(sb) == len(sc) == 2:
        (m, k), (bk, n), (cm, cn) = sa, sb, sc
        if transpose_b:
            bk, n = n, bk
    elif len(sa) == len(sb) == len(sc) == 4:
        c0 = 32 if a.dtype == tl.int8 else 16
        if sa[2:] != [16, c0] or sb[2:] != [16, c0] or sc[2:] != [16, 16]:
            raise ValueError("invalid NZ inner dimensions for mmad_l1")
        m, k = sa[1] * 16, sa[0] * c0
        bk, n = sb[1] * 16, sb[0] * c0
        if transpose_b:
            bk, n = n, bk
        cm, cn = sc[1] * 16, sc[0] * 16
    else:
        raise ValueError("mmad_l1 expects three rank-2 or three rank-4 tiles")
    if (bk, cm, cn) != (k, m, n):
        raise ValueError("mmad_l1 operand and accumulator shapes do not agree")
    clear = _semantic.to_tensor(init)
    if clear.type != tl.int1:
        raise TypeError("mmad_l1 init must be a scalar boolean")
    if keep_l0c and len(sa) == 4:
        from triton.backends.ascend.utils import get_cann_version, is_ascend_910b_arch
        from .custom_ops import registry
        # BiShengIR >= 2.0 (CANN >= 9.2) NormalizeMatmul rejects hivm.hir.mmadL1
        # on reused, subviewed 4D NZ L1 allocations.
        lower_nz = getattr(registry, "lower_mmad_l1_nz", None)
        if (lower_nz is not None and is_ascend_910b_arch(_semantic.builder.options.arch)
                and _is_cann_92_or_newer(get_cann_version()) and max(m, n) <= 256
                and ((a.dtype == tl.int8 and k % 128 == 0 and (transpose_b or n % 32 == 0)) or
                     (a.dtype == tl.bfloat16 and transpose_b and k == 64))):
            return lower_nz(a, b, acc, clear, m, k, n, transpose_b, _semantic)
    value = _semantic.builder.create_mmad_l1(a.handle, b.handle, acc.handle, clear.handle, m, k, n, transpose_b)
    if keep_l0c:
        value.set_attr("fixpipe_for_result_already_inserted", _semantic.builder.get_bool_attr(True))
    return tl.tensor(value, acc.type)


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
