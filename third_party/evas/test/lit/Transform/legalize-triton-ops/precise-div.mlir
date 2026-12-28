// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --expand-tt-ops -split-input-file %s | FileCheck %s

// CHECK-LABEL: tt.func @reduce_div_scalar
// CHECK: tt.precise_divf
// CHECK-SAME: tensor<1xf32>
// CHECK: tt.store
module {
  tt.func @reduce_div_scalar(%input: tensor<8xf32>, %out: !tt.ptr<f32>) {
    %denominator = arith.constant 127.0 : f32
    %sum = "tt.reduce"(%input) ({
    ^bb0(%a: f32, %b: f32):
      %value = arith.addf %a, %b : f32
      tt.reduce.return %value : f32
    }) {axis = 0 : i32} : (tensor<8xf32>) -> f32
    %result = tt.precise_divf %sum, %denominator : f32
    tt.store %out, %result : !tt.ptr<f32>
    tt.return
  }
}

// -----

// CHECK-LABEL: tt.func @scalar_div_reduce
// CHECK: tt.precise_divf
// CHECK-SAME: tensor<1xf32>
// CHECK: tt.store
module {
  tt.func @scalar_div_reduce(%input: tensor<8xf32>, %out: !tt.ptr<f32>) {
    %numerator = arith.constant 127.0 : f32
    %sum = "tt.reduce"(%input) ({
    ^bb0(%a: f32, %b: f32):
      %value = arith.addf %a, %b : f32
      tt.reduce.return %value : f32
    }) {axis = 0 : i32} : (tensor<8xf32>) -> f32
    %result = tt.precise_divf %numerator, %sum : f32
    tt.store %out, %result : !tt.ptr<f32>
    tt.return
  }
}

// -----

// CHECK-LABEL: tt.func @reduce_div_reduce
// CHECK: tt.precise_divf
// CHECK-SAME: tensor<1xf32>
// CHECK: tt.store
module {
  tt.func @reduce_div_reduce(%input: tensor<8xf32>, %out: !tt.ptr<f32>) {
    %sum = "tt.reduce"(%input) ({
    ^bb0(%a: f32, %b: f32):
      %value = arith.addf %a, %b : f32
      tt.reduce.return %value : f32
    }) {axis = 0 : i32} : (tensor<8xf32>) -> f32
    %result = tt.precise_divf %sum, %sum : f32
    tt.store %out, %result : !tt.ptr<f32>
    tt.return
  }
}

// -----

// CHECK-LABEL: tt.func @scalar_div_scalar
// CHECK: tt.precise_divf
// CHECK-SAME: : f32
module {
  tt.func @scalar_div_scalar(%a: f32, %b: f32, %out: !tt.ptr<f32>) {
    %result = tt.precise_divf %a, %b : f32
    tt.store %out, %result : !tt.ptr<f32>
    tt.return
  }
}
