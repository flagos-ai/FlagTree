// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
//===- KernelDialect.td - EVAS Kernel dialect entry --------------*- tablegen -*-===//

#ifndef EVAS_DIALECT_KERNEL_IR_KERNELDIALECT
#define EVAS_DIALECT_KERNEL_IR_KERNELDIALECT

// Dialect-generation entry. KernelOps.td defines SDK primitives and
// KernelElementwiseOps.td defines the executable elementwise subset;
// CMake generates their operation tables separately.
include "evas/Dialect/Kernel/IR/KernelBase.td"

#endif // EVAS_DIALECT_KERNEL_IR_KERNELDIALECT
