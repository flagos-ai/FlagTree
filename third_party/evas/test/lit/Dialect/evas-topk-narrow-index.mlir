// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: not triton-opt  %s 2>&1 | FileCheck %s
// CHECK: indices element type must be signless i32

// Dialect contract: ../../../docs/dialect-analysis.rst.
// Reproduce: triton-opt evas-topk-narrow-index.mlir
// Positive and diagnostic expectations are tested by test/python/test_dialect_contracts.py.

module {tt.func @bad(%a: tensor<512xf32>) -> (tensor<2xf32>, tensor<2xi8>) {
 %v, %i = evas.topk %a {k = 2 : i64, dimension = 0 : i64, largest = true} : tensor<512xf32> -> tensor<2xf32>, tensor<2xi8>
 tt.return %v, %i : tensor<2xf32>, tensor<2xi8>
 }}
