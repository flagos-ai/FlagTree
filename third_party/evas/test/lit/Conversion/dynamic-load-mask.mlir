// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --triton-to-evas %s | FileCheck %s

// The 128-lane tile reads only enabled lanes within the first 100 elements.
// The loaded lower bound must never turn this into a 128-element DDR copy.
// CHECK-LABEL: func.func @load_window_mask
// CHECK: kernel.bitwise_and
// CHECK: kernel.argmax
// CHECK: kernel.where
// CHECK: scf.if
// CHECK: kernel.take
// CHECK: kernel.where
module {
  tt.func @load_window_mask(%base: !tt.ptr<f32>, %start_p: !tt.ptr<i32>, %out: !tt.ptr<f32>) {
    %pad = arith.constant dense<0xFF800000> : tensor<128xf32>
    %n = arith.constant dense<100> : tensor<128xi32>
    %sp = tt.splat %start_p : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
    %start1 = tt.load %sp : tensor<1x!tt.ptr<i32>>
    %start = tt.broadcast %start1 : tensor<1xi32> -> tensor<128xi32>
    %range = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
    %bound = arith.cmpi slt, %range, %n : tensor<128xi32>
    %win = arith.cmpi sge, %range, %start : tensor<128xi32>
    %mask = arith.andi %bound, %win : tensor<128xi1>
    %bp = tt.splat %base : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %ptrs = tt.addptr %bp, %range : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %v = tt.load %ptrs, %mask, %pad : tensor<128x!tt.ptr<f32>>
    %op = tt.splat %out : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %op2 = tt.addptr %op, %range : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    tt.store %op2, %v : tensor<128x!tt.ptr<f32>>
    tt.return
  }
}
