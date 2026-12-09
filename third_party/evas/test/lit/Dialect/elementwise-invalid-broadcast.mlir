// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: not triton-opt  %s 2>&1 | FileCheck %s
// CHECK: broadcast dimensions must match

// Dialect contract: ../../../docs/dialect-analysis.rst.
// Reproduce: triton-opt elementwise-invalid-broadcast.mlir
// Positive and diagnostic expectations are tested by test/python/test_dialect_contracts.py.

module {func.func @bad(%a: tensor<3xi32>, %b: tensor<4xi32>, %out: tensor<4xi32>) -> tensor<4xi32> {
 %r = "kernel.bitwise_xor"(%a, %b, %out) <{operandSegmentSizes = array<i32: 2, 1>}> ({
 ^bb0(%x: i32, %y: i32, %o: i32):
 linalg.yield %o : i32
 }) : (tensor<3xi32>, tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
 return %r : tensor<4xi32>
 }}
