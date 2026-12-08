# Copyright 2026- Xcoresigma Technology Co., Ltd
# Copyright 2026- FlagOS Contributors
from enum import IntEnum

import triton.language as tl


class SortImpl(IntEnum):
    SORT_IMPL_BASE = 0
    SORT_IMPL_S4096_K129_512 = 1
    SORT_IMPL_S4096_K1_128_K2048 = 2


SORT_IMPL_BASE = tl.constexpr(SortImpl.SORT_IMPL_BASE)
SORT_IMPL_S4096_K129_512 = tl.constexpr(SortImpl.SORT_IMPL_S4096_K129_512)
SORT_IMPL_S4096_K1_128_K2048 = tl.constexpr(SortImpl.SORT_IMPL_S4096_K1_128_K2048)


# CANN 9.1 dav-c220 QuantMode_t values (FixpipeParamsV220::quantPre).
class QuantMode(IntEnum):
    NO_QUANT = 0
    F322F16 = 1
    VREQ8 = 8
    REQ8 = 9
    VDEQF16 = 10
    DEQF16 = 11
    F322BF16 = 16


QUANT_MODE_NO_QUANT = tl.constexpr(int(QuantMode.NO_QUANT))
QUANT_MODE_F322F16 = tl.constexpr(int(QuantMode.F322F16))
QUANT_MODE_DEQF16 = tl.constexpr(int(QuantMode.DEQF16))
QUANT_MODE_F322BF16 = tl.constexpr(int(QuantMode.F322BF16))


# CANN 9.1 impl/basic_api/kernel_event.h HardEvent enum values (Cube subset).
class HardEvent(IntEnum):
    MTE2_MTE1 = 0
    MTE1_MTE2 = 1
    MTE1_M = 2
    M_MTE1 = 3
    MTE2_M = 14
    M_MTE2 = 15
    M_FIX = 17
    FIX_M = 18
    S_MTE2 = 23
    MTE2_S = 24
    MTE2_FIX = 27
    FIX_MTE2 = 28
    FIX_S = 29
    M_S = 30
    MTE1_FIX = 32
    FIX_MTE1 = 33
    FIX_FIX = 34


HARD_EVENT_MTE2_MTE1 = tl.constexpr(int(HardEvent.MTE2_MTE1))
HARD_EVENT_MTE1_MTE2 = tl.constexpr(int(HardEvent.MTE1_MTE2))
HARD_EVENT_MTE1_M = tl.constexpr(int(HardEvent.MTE1_M))
HARD_EVENT_M_MTE1 = tl.constexpr(int(HardEvent.M_MTE1))
HARD_EVENT_MTE2_M = tl.constexpr(int(HardEvent.MTE2_M))
HARD_EVENT_M_MTE2 = tl.constexpr(int(HardEvent.M_MTE2))
HARD_EVENT_M_FIX = tl.constexpr(int(HardEvent.M_FIX))
HARD_EVENT_FIX_M = tl.constexpr(int(HardEvent.FIX_M))
HARD_EVENT_S_MTE2 = tl.constexpr(int(HardEvent.S_MTE2))
HARD_EVENT_MTE2_S = tl.constexpr(int(HardEvent.MTE2_S))
HARD_EVENT_MTE2_FIX = tl.constexpr(int(HardEvent.MTE2_FIX))
HARD_EVENT_FIX_MTE2 = tl.constexpr(int(HardEvent.FIX_MTE2))
HARD_EVENT_FIX_S = tl.constexpr(int(HardEvent.FIX_S))
HARD_EVENT_M_S = tl.constexpr(int(HardEvent.M_S))
HARD_EVENT_MTE1_FIX = tl.constexpr(int(HardEvent.MTE1_FIX))
HARD_EVENT_FIX_MTE1 = tl.constexpr(int(HardEvent.FIX_MTE1))
HARD_EVENT_FIX_FIX = tl.constexpr(int(HardEvent.FIX_FIX))


# CANN 9.1 dav-c220 pipe_t enum values (PipeBarrier<pipe_t> Cube subset).
class PipeType(IntEnum):
    PIPE_S = 0
    PIPE_M = 2
    PIPE_MTE1 = 3
    PIPE_MTE2 = 4
    PIPE_ALL = 6
    PIPE_FIX = 10


PIPE_TYPE_S = tl.constexpr(int(PipeType.PIPE_S))
PIPE_TYPE_M = tl.constexpr(int(PipeType.PIPE_M))
PIPE_TYPE_MTE1 = tl.constexpr(int(PipeType.PIPE_MTE1))
PIPE_TYPE_MTE2 = tl.constexpr(int(PipeType.PIPE_MTE2))
PIPE_TYPE_ALL = tl.constexpr(int(PipeType.PIPE_ALL))
PIPE_TYPE_FIX = tl.constexpr(int(PipeType.PIPE_FIX))
