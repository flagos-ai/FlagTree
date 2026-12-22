// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: not triton-opt  %s 2>&1 | FileCheck %s
// CHECK: ranks must match

// Dialect contract: ../../../docs/dialect-analysis.rst.
// Reproduce: triton-opt scatter-rank-mismatch.mlir
// Positive and diagnostic expectations are tested by test/python/test_dialect_contracts.py.

module {func.func @scatter(%i: tensor<2xi32>, %v: tensor<2xf32>, %out: tensor<2x4xf32>) -> tensor<2x4xf32> {
 %r = "kernel.ev_scatter"(%i, %v, %out) <{operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0>, dimension = 0 : i64, reduce_mode = 0 : i64}> : (tensor<2xi32>, tensor<2xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
 return %r : tensor<2x4xf32>
 }}
