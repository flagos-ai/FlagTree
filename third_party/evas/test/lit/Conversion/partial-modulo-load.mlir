// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --triton-to-evas %s | FileCheck %s

// Partial periods are valid when lowered through gather, not a repeated copy.
// CHECK-LABEL: func.func @incomplete_repeat
// CHECK: kernel.where
// CHECK: scf.if
// CHECK: kernel.take
// CHECK: kernel.where
module {
  tt.func public @incomplete_repeat(%cos: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %zero = arith.constant dense<0.000000e+00> : tensor<16xf32>
    %three = arith.constant dense<3> : tensor<16xi32>
    %eight = arith.constant dense<8> : tensor<16xi32>
    %col = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %mask = arith.cmpi slt, %col, %eight : tensor<16xi32>
    %wrapped = arith.remsi %col, %three : tensor<16xi32>
    %src = tt.splat %cos : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %src_ptr = tt.addptr %src, %wrapped : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %values = tt.load %src_ptr, %mask, %zero : tensor<16x!tt.ptr<f32>>
    %dst = tt.splat %out : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %dst_ptr = tt.addptr %dst, %col : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    tt.store %dst_ptr, %values, %mask : tensor<16x!tt.ptr<f32>>
    tt.return
  }
}
