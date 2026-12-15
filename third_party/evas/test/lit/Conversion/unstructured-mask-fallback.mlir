// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --triton-to-structured %s | FileCheck %s

// A lane mask cannot be represented by rectangular load/store dimensions.
// The selected FLIR structured conversion retains the masked Triton
// operations for the subsequent unstructured conversion.
// CHECK-LABEL: tt.func @preserve_lane_mask
// CHECK: %[[MASK:.*]] = tt.broadcast {{.*}} : tensor<1x4xi1> -> tensor<2x4xi1>
// CHECK: tt.load {{.*}}, %[[MASK]], {{.*}} : tensor<2x4x!tt.ptr<f32>>
// CHECK: tt.store {{.*}}, {{.*}}, %[[MASK]] : tensor<2x4x!tt.ptr<f32>>
module {
  tt.func @preserve_lane_mask(%base: !tt.ptr<f32>, %lane_mask: tensor<4xi1>) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %r1 = tt.expand_dims %r {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %r2 = tt.broadcast %r1 : tensor<1x4xi32> -> tensor<2x4xi32>
    %p = tt.splat %base : !tt.ptr<f32> -> tensor<2x4x!tt.ptr<f32>>
    %ptr = tt.addptr %p, %r2 : tensor<2x4x!tt.ptr<f32>>, tensor<2x4xi32>
    %m1 = tt.expand_dims %lane_mask {axis = 0 : i32} : tensor<4xi1> -> tensor<1x4xi1>
    %mask = tt.broadcast %m1 : tensor<1x4xi1> -> tensor<2x4xi1>
    %zero = arith.constant dense<0.0> : tensor<2x4xf32>
    %v = tt.load %ptr, %mask, %zero : tensor<2x4x!tt.ptr<f32>>
    tt.store %ptr, %v, %mask : tensor<2x4x!tt.ptr<f32>>
    tt.return
  }
}
