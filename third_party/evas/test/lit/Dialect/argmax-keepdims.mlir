// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt  %s | FileCheck %s
// CHECK: kernel.argmax

// Dialect contract: ../../../docs/dialect-analysis.rst.
// Reproduce: triton-opt argmax-keepdims.mlir
// Positive and diagnostic expectations are tested by test/python/test_dialect_contracts.py.

module {func.func @reduce(%a: tensor<2x4xf32>, %out: tensor<2x1xui32>) -> tensor<2x1xui32> {
 %r = kernel.argmax ins(%a : tensor<2x4xf32>) outs(%out : tensor<2x1xui32>) {dimensions : [1]} -> tensor<2x1xui32>
 return %r : tensor<2x1xui32>
 }}
