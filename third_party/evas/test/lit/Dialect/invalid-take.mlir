// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: not triton-opt  %s 2>&1 | FileCheck %s
// CHECK: dimension must be within

// Dialect contract: ../../../docs/dialect-analysis.rst.
// Reproduce: triton-opt invalid-take.mlir
// Positive and diagnostic expectations are tested by test/python/test_dialect_contracts.py.

module {func.func @take(%a: tensor<4xf32>, %i: tensor<2xf32>, %out: tensor<2xf32>) -> tensor<2xf32> {
 %r = kernel.take ins(%a, %i : tensor<4xf32>, tensor<2xf32>) outs(%out : tensor<2xf32>) {dimension : 7} -> tensor<2xf32>
 return %r : tensor<2xf32>
 }}
