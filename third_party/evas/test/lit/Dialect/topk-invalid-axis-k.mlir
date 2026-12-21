// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: not triton-opt  %s 2>&1 | FileCheck %s
// CHECK: dimension must be within

// Dialect contract: ../../../docs/dialect-analysis.rst.
// Reproduce: triton-opt topk-invalid-axis-k.mlir
// Positive and diagnostic expectations are tested by test/python/test_dialect_contracts.py.

module {func.func @topk(%a: tensor<4xf32>, %out: tensor<4xf32>, %idx: tensor<4xui32>) -> (tensor<4xf32>, tensor<4xui32>) {
 %v, %i = kernel.topk ins(%a : tensor<4xf32>) outs(%out, %idx : tensor<4xf32>, tensor<4xui32>) {k : -1, dimension : 7, largest : true} -> tensor<4xf32>, tensor<4xui32>
 return %v, %i : tensor<4xf32>, tensor<4xui32>
 }}
