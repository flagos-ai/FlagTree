// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --triton-to-structured %s | FileCheck %s
// RUN: triton-opt --triton-to-evas %s | FileCheck %s --check-prefix=E2E --implicit-check-not=tts.

// A mask computed from loaded data is a lane predicate, never a rectangular
// extent. Preserve it on both memory operations for unstructured lowering.
// CHECK-LABEL: tt.func @loaded_lane_mask
// CHECK: tt.load {{.*}} : tensor<2x4x!tt.ptr<f32>>
// CHECK: tt.store {{.*}} : tensor<2x4x!tt.ptr<f32>>
// E2E-LABEL: func.func @loaded_lane_mask
// E2E: kernel.take
// E2E: kernel.ev_scatter
module {
  tt.func @loaded_lane_mask(%base: !tt.ptr<f32>, %keys: !tt.ptr<f32>) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %kp = tt.splat %keys : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %kps = tt.addptr %kp, %r : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %k = tt.load %kps : tensor<4x!tt.ptr<f32>>
    %z = arith.constant dense<0.0> : tensor<4xf32>
    %lane_mask = arith.cmpf une, %k, %z : tensor<4xf32>
    %r1 = tt.expand_dims %r {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %r2 = tt.broadcast %r1 : tensor<1x4xi32> -> tensor<2x4xi32>
    %rr = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %rr1 = tt.expand_dims %rr {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %rr2 = tt.broadcast %rr1 : tensor<2x1xi32> -> tensor<2x4xi32>
    %stride = arith.constant dense<4> : tensor<2x4xi32>
    %row = arith.muli %rr2, %stride : tensor<2x4xi32>
    %offset = arith.addi %r2, %row : tensor<2x4xi32>
    %p = tt.splat %base : !tt.ptr<f32> -> tensor<2x4x!tt.ptr<f32>>
    %ptr = tt.addptr %p, %offset : tensor<2x4x!tt.ptr<f32>>, tensor<2x4xi32>
    %m1 = tt.expand_dims %lane_mask {axis = 0 : i32} : tensor<4xi1> -> tensor<1x4xi1>
    %mask = tt.broadcast %m1 : tensor<1x4xi1> -> tensor<2x4xi1>
    %zero = arith.constant dense<0.0> : tensor<2x4xf32>
    %v = tt.load %ptr, %mask, %zero : tensor<2x4x!tt.ptr<f32>>
    tt.store %ptr, %v, %mask : tensor<2x4x!tt.ptr<f32>>
    tt.return
  }
}
