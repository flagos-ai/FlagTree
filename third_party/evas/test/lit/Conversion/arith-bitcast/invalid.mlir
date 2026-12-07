// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --verify-diagnostics %s
module {
  func.func @wrong_width(%src: tensor<16xi8>, %out: tensor<16xf32>) -> tensor<16xf32> {
    // expected-error @+1 {{bitcast element widths must match}}
    %result = "kernel.bitcast"(%src, %out) ({
      ^bb0(%in: i8, %init: f32):
        linalg.yield %init : f32
    }) {operandSegmentSizes = array<i32: 1, 1>} : (tensor<16xi8>, tensor<16xf32>) -> tensor<16xf32>
    return %result : tensor<16xf32>
  }
}
