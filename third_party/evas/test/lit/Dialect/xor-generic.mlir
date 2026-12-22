// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --triton-to-evas --linalg-generalize-named-ops %s | FileCheck %s --implicit-check-not=kernel.bitwise_xor
// CHECK: arith.xori

// Dialect contract: ../../../docs/dialect-analysis.rst.
// Reproduce: triton-opt xor-generic.mlir --triton-to-evas --linalg-generalize-named-ops
// Positive and diagnostic expectations are tested by test/python/test_dialect_contracts.py.

module {tt.func @xor(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
 %r = arith.xori %a, %b : tensor<4xi32>
 tt.return %r : tensor<4xi32>
 }}
