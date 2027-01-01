/*
 * Copyright 2026- FlagOS Contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef TRITON_DIALECT_TRITONGPU_IR_SHAREDMEMORYALIGNMENT_H_
#define TRITON_DIALECT_TRITONGPU_IR_SHAREDMEMORYALIGNMENT_H_

namespace mlir::triton::gpu {
inline constexpr unsigned kNvidiaSharedMemorySymbolAlignment = 16;

// The backend reserves padding for this alignment of the kernel frame.
inline constexpr char kSharedMemoryAlignmentAttr[] =
    "ttg.shared_memory_alignment";
} // namespace mlir::triton::gpu

#endif // TRITON_DIALECT_TRITONGPU_IR_SHAREDMEMORYALIGNMENT_H_
