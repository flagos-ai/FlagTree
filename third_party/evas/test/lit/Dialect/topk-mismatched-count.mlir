// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: not triton-opt  %s 2>&1 | FileCheck %s
// CHECK: values shape must replace

// Dialect contract: ../../../docs/dialect-analysis.rst.
// Reproduce: triton-opt topk-mismatched-count.mlir
// Positive and diagnostic expectations are tested by test/python/test_dialect_contracts.py.

module {func.func @topk(%a: tensor<4xf32>, %out: tensor<2xf32>, %idx: tensor<1xui32>) -> (tensor<2xf32>, tensor<1xui32>) {
 %v, %i = kernel.topk ins(%a : tensor<4xf32>) outs(%out, %idx : tensor<2xf32>, tensor<1xui32>) {k : 3, dimension : 0, largest : true} -> tensor<2xf32>, tensor<1xui32>
 return %v, %i : tensor<2xf32>, tensor<1xui32>
 }}
