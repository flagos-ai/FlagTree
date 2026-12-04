// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#ifndef EVAS_TRANSFORM_LINALG_PASSES_H
#define EVAS_TRANSFORM_LINALG_PASSES_H

#include "mlir/Pass/Pass.h"

namespace mlir::triton::evas {

/// Normalize boolean pointers, supported byte-buffer bitcasts, and broadcast
/// addptr chains before FLIR pointer analysis.
std::unique_ptr<Pass> createNormalizePointerTypesPass();
/// Lower read-only byte-buffer gathers while original bounds are available.
std::unique_ptr<Pass> createLowerByteBufferViewsPass();
/// Preserve strided DMA, select payloads and tensor branches through the SDK.
std::unique_ptr<Pass> createPrepareSDKInputPass();
/// Reject residual Triton/FLIR operations or pointer types at the SDK boundary.
std::unique_ptr<Pass> createVerifyEvasPointerBoundaryPass();
/// Remove inverse transpose pairs around a closed, static, supported subgraph.
std::unique_ptr<Pass> createEliminateInverseTransposesPass();

// Keep generated registration helpers in the same namespace as their factories.
#define GEN_PASS_REGISTRATION
#include "evas/Transform/Linalg/Passes.h.inc"
} // namespace mlir::triton::evas

#endif // EVAS_TRANSFORM_LINALG_PASSES_H
