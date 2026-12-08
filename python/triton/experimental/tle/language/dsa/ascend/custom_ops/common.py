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
