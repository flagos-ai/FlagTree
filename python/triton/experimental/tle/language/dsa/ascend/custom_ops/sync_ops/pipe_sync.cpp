/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */
#include "Utils.h"

// CANN 9.1 impl/basic_api/kernel_event.h:
// SetFlagImpl<HardEvent>(eventID), WaitFlagImpl<HardEvent>(eventID),
// and PipeBarrierInternal<pipe_t>() for dav-c220 Cube pipelines.
#define DEFINE_CUBE_FLAG_PAIR(NAME, SRC_PIPE, DST_PIPE)                        \
  extern "C" __aicore__                                                        \
      __attribute__((always_inline)) void _mlir_ciface_custom_set_flag_##NAME( \
          int32_t /*event*/, int32_t eventID) {                                \
    set_flag(SRC_PIPE, DST_PIPE, static_cast<event_t>(eventID));               \
  }                                                                            \
  extern "C" __aicore__ __attribute__((always_inline)) void                    \
      _mlir_ciface_custom_wait_flag_##NAME(int32_t /*event*/,                  \
                                           int32_t eventID) {                  \
    wait_flag(SRC_PIPE, DST_PIPE, static_cast<event_t>(eventID));              \
  }

DEFINE_CUBE_FLAG_PAIR(mte2_mte1, PIPE_MTE2, PIPE_MTE1)
DEFINE_CUBE_FLAG_PAIR(mte1_mte2, PIPE_MTE1, PIPE_MTE2)
DEFINE_CUBE_FLAG_PAIR(mte1_m, PIPE_MTE1, PIPE_M)
DEFINE_CUBE_FLAG_PAIR(m_mte1, PIPE_M, PIPE_MTE1)
DEFINE_CUBE_FLAG_PAIR(mte2_m, PIPE_MTE2, PIPE_M)
DEFINE_CUBE_FLAG_PAIR(m_mte2, PIPE_M, PIPE_MTE2)
DEFINE_CUBE_FLAG_PAIR(m_fix, PIPE_M, PIPE_FIX)
DEFINE_CUBE_FLAG_PAIR(fix_m, PIPE_FIX, PIPE_M)
DEFINE_CUBE_FLAG_PAIR(s_mte2, PIPE_S, PIPE_MTE2)
DEFINE_CUBE_FLAG_PAIR(mte2_s, PIPE_MTE2, PIPE_S)
DEFINE_CUBE_FLAG_PAIR(mte2_fix, PIPE_MTE2, PIPE_FIX)
DEFINE_CUBE_FLAG_PAIR(fix_mte2, PIPE_FIX, PIPE_MTE2)
DEFINE_CUBE_FLAG_PAIR(fix_s, PIPE_FIX, PIPE_S)
DEFINE_CUBE_FLAG_PAIR(m_s, PIPE_M, PIPE_S)
DEFINE_CUBE_FLAG_PAIR(mte1_fix, PIPE_MTE1, PIPE_FIX)
DEFINE_CUBE_FLAG_PAIR(fix_mte1, PIPE_FIX, PIPE_MTE1)

// Per kernel_event.h: HardEvent::FIX_FIX lowers to pipe_barrier(PIPE_FIX).
extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_custom_set_flag_fix_fix(int32_t /*event*/, int32_t /*eventID*/) {
  pipe_barrier(PIPE_FIX);
}
extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_custom_wait_flag_fix_fix(int32_t /*event*/, int32_t /*eventID*/) {
  pipe_barrier(PIPE_FIX);
}

#define DEFINE_CUBE_BARRIER(NAME, PIPE_VAL)                                    \
  extern "C" __aicore__ __attribute__((always_inline)) void                    \
      _mlir_ciface_custom_pipe_barrier_##NAME(int32_t /*pipe*/) {              \
    pipe_barrier(PIPE_VAL);                                                    \
  }

DEFINE_CUBE_BARRIER(s, PIPE_S)
DEFINE_CUBE_BARRIER(m, PIPE_M)
DEFINE_CUBE_BARRIER(mte1, PIPE_MTE1)
DEFINE_CUBE_BARRIER(mte2, PIPE_MTE2)
DEFINE_CUBE_BARRIER(fix, PIPE_FIX)
DEFINE_CUBE_BARRIER(all, PIPE_ALL)

#undef DEFINE_CUBE_BARRIER
#undef DEFINE_CUBE_FLAG_PAIR
