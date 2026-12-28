// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: not triton-opt  %s 2>&1 | FileCheck %s
// CHECK: dimension must be within

// Dialect contract: ../../../docs/dialect-analysis.rst.
// Reproduce: triton-opt argmax-invalid-axis.mlir
// Positive and diagnostic expectations are tested by test/python/test_dialect_contracts.py.

module {func.func @reduce(%a: tensor<4xf32>, %out: tensor<1xui32>) -> tensor<1xui32> {
 %r = kernel.argmax ins(%a : tensor<4xf32>) outs(%out : tensor<1xui32>) {dimensions : [7]} -> tensor<1xui32>
 return %r : tensor<1xui32>
 }}
