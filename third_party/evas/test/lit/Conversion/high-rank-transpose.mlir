// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --evas-triton-arith-to-linalg -split-input-file %s | FileCheck %s --implicit-check-not=tt.trans

// CHECK-LABEL: @butterfly_transpose
// CHECK: tensor.empty() : tensor<4x2x8xbf16>
// CHECK: linalg.transpose
// CHECK-SAME: ins(%{{.*}} : tensor<4x8x2xbf16>)
// CHECK-SAME: outs(%{{.*}} : tensor<4x2x8xbf16>)
// CHECK-SAME: permutation = [0, 2, 1]
module {
  tt.func public @butterfly_transpose(%x: tensor<4x8x2xbf16>) -> tensor<4x2x8xbf16> {
    %t = tt.trans %x {order = array<i32: 0, 2, 1>} : tensor<4x8x2xbf16> -> tensor<4x2x8xbf16>
    tt.return %t : tensor<4x2x8xbf16>
  }
}

// -----

// CHECK-LABEL: @permuted_four_axes
// CHECK: tensor.empty() : tensor<8x2x16x4xi32>
// CHECK: linalg.transpose
// CHECK-SAME: ins(%{{.*}} : tensor<2x4x8x16xi32>)
// CHECK-SAME: outs(%{{.*}} : tensor<8x2x16x4xi32>)
// CHECK-SAME: permutation = [2, 0, 3, 1]
module {
  tt.func public @permuted_four_axes(%x: tensor<2x4x8x16xi32>) -> tensor<8x2x16x4xi32> {
    %t = tt.trans %x {order = array<i32: 2, 0, 3, 1>} : tensor<2x4x8x16xi32> -> tensor<8x2x16x4xi32>
    tt.return %t : tensor<8x2x16x4xi32>
  }
}
