// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --triton-to-unstructured -split-input-file %s | FileCheck %s

// Offset propagation must preserve the expansion axis when cloning pointer
// operations. The gather result keeps the generated offset chain live.

// CHECK-LABEL: tt.func @gather_axis_0
// CHECK: %[[EXPAND:.*]] = tt.expand_dims {{.*}} {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
// CHECK: tt.broadcast %[[EXPAND]] : tensor<1x4xi32> -> tensor<2x4xi32>
// CHECK: tts.gather
module {
  tt.func @gather_axis_0(%base: !tt.ptr<f32>, %ids: !tt.ptr<i32>, %out: !tt.ptr<f32>) {
    %cols = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ip = tt.splat %ids : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ipp = tt.addptr %ip, %cols : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %indices = tt.load %ipp : tensor<4x!tt.ptr<i32>>
    %bp = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %bp2 = tt.addptr %bp, %indices : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %ex = tt.expand_dims %bp2 {axis = 0 : i32} : tensor<4x!tt.ptr<f32>> -> tensor<1x4x!tt.ptr<f32>>
    %bc = tt.broadcast %ex : tensor<1x4x!tt.ptr<f32>> -> tensor<2x4x!tt.ptr<f32>>
    %values = tt.load %bc : tensor<2x4x!tt.ptr<f32>>
    %flat = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %offsets = tt.reshape %flat : tensor<8xi32> -> tensor<2x4xi32>
    %op = tt.splat %out : !tt.ptr<f32> -> tensor<2x4x!tt.ptr<f32>>
    %opp = tt.addptr %op, %offsets : tensor<2x4x!tt.ptr<f32>>, tensor<2x4xi32>
    tt.store %opp, %values : tensor<2x4x!tt.ptr<f32>>
    tt.return
  }
}

// -----

// CHECK-LABEL: tt.func @gather_axis_1
// CHECK: %[[EXPAND:.*]] = tt.expand_dims {{.*}} {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
// CHECK: tt.broadcast %[[EXPAND]] : tensor<4x1xi32> -> tensor<4x2xi32>
// CHECK: tts.gather
module {
  tt.func @gather_axis_1(%base: !tt.ptr<f32>, %ids: !tt.ptr<i32>, %out: !tt.ptr<f32>) {
    %cols = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ip = tt.splat %ids : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ipp = tt.addptr %ip, %cols : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %indices = tt.load %ipp : tensor<4x!tt.ptr<i32>>
    %bp = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %bp2 = tt.addptr %bp, %indices : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %ex = tt.expand_dims %bp2 {axis = 1 : i32} : tensor<4x!tt.ptr<f32>> -> tensor<4x1x!tt.ptr<f32>>
    %bc = tt.broadcast %ex : tensor<4x1x!tt.ptr<f32>> -> tensor<4x2x!tt.ptr<f32>>
    %values = tt.load %bc : tensor<4x2x!tt.ptr<f32>>
    %flat = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %offsets = tt.reshape %flat : tensor<8xi32> -> tensor<4x2xi32>
    %op = tt.splat %out : !tt.ptr<f32> -> tensor<4x2x!tt.ptr<f32>>
    %opp = tt.addptr %op, %offsets : tensor<4x2x!tt.ptr<f32>>, tensor<4x2xi32>
    tt.store %opp, %values : tensor<4x2x!tt.ptr<f32>>
    tt.return
  }
}
