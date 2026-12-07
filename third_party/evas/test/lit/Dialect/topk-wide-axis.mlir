// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: not triton-opt --triton-to-evas %s 2>&1 | FileCheck %s
// CHECK: cannot represent

// Dialect contract: ../../../docs/dialect-analysis.rst.
// Reproduce: triton-opt topk-wide-axis.mlir --triton-to-evas
// Positive and diagnostic expectations are tested by test/python/test_dialect_contracts.py.

module {tt.func @topk(%a: tensor<131072xf16>) -> (tensor<2xf16>, tensor<2xi32>) {
 %v, %i = evas.topk %a {k = 2 : i64, dimension = 0 : i64, largest = true} : tensor<131072xf16> -> tensor<2xf16>, tensor<2xi32>
 tt.return %v, %i : tensor<2xf16>, tensor<2xi32>
 }}
