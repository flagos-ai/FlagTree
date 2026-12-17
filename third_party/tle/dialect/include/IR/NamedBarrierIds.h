/*
 * Copyright (c) 2026 T-Head Semiconductor Co., Ltd. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
 * LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
 * CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#ifndef TRITON_TLE_NAMED_BARRIER_IDS_H
#define TRITON_TLE_NAMED_BARRIER_IDS_H

#include <cstdint>

namespace mlir::triton::tle {

// The named barrier id space shared by the TLE named barrier allocator and the
// backend lowerings that budget physical ids. Ids at or above
// kFirstVirtualNamedBarrierId are virtual and are mapped to physical ids
// [0, kNumPhysicalNamedBarriers) at the end of the TTGIR pipeline.
inline constexpr int64_t kFirstVirtualNamedBarrierId = 16;
inline constexpr int64_t kNumPhysicalNamedBarriers = 16;

// Physical ids reserved by warp specialization: the default warp group's
// barrier and the switch loop's barrier. Partition barriers follow.
inline constexpr int64_t kDefaultWarpGroupBarrierIdx = 0;
inline constexpr int64_t kSwitchLoopBarrierIdx = 1;
inline constexpr int64_t kNumWarpSpecializeReservedBarriers = 2;

} // namespace mlir::triton::tle

#endif // TRITON_TLE_NAMED_BARRIER_IDS_H
