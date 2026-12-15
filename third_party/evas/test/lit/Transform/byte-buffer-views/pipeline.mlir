// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --triton-to-evas %s | FileCheck %s --implicit-check-not=ptr. --implicit-check-not=tptr. --implicit-check-not=tts. --implicit-check-not=linalg.generic

// Bounds come from the existing runtime mask, not capacity metadata.
// CHECK-LABEL: func.func @read_two_views
// CHECK: memref.view {{.*}} : memref<?xi8> to memref<?xbf16>
// CHECK: kernel.take
// CHECK: linalg.broadcast
// CHECK: kernel.take
module {
  tt.func public @read_two_views(%base: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %ids: !tt.ptr<i32>, %out: !tt.ptr<bf16>, %out8: !tt.ptr<i8>, %limit: i32) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %ip = tt.splat %ids : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ips = tt.addptr %ip, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %ix = tt.load %ips : tensor<4x!tt.ptr<i32>>
    %limits = tt.splat %limit : i32 -> tensor<4xi32>
    %zeros = arith.constant dense<0> : tensor<4xi32>
    %upper = arith.cmpi slt, %ix, %limits : tensor<4xi32>
    %lower = arith.cmpi sge, %ix, %zeros : tensor<4xi32>
    %mask = arith.andi %upper, %lower : tensor<4xi1>
    %other = arith.constant dense<0.0> : tensor<4xbf16>
    %addr = tt.ptr_to_int %base : !tt.ptr<i8> -> i64
    %bf = tt.int_to_ptr %addr : i64 -> !tt.ptr<bf16>
    %bp = tt.splat %bf : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %bps = tt.addptr %bp, %ix : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %b = tt.load %bps, %mask, %other : tensor<4x!tt.ptr<bf16>>
    %op = tt.splat %out : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %ops = tt.addptr %op, %r : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    tt.store %ops, %b : tensor<4x!tt.ptr<bf16>>
    %bytep = tt.splat %base : !tt.ptr<i8> -> tensor<4x!tt.ptr<i8>>
    %byteps = tt.addptr %bytep, %ix : tensor<4x!tt.ptr<i8>>, tensor<4xi32>
    %ex = tt.expand_dims %byteps {axis = 0 : i32} : tensor<4x!tt.ptr<i8>> -> tensor<1x4x!tt.ptr<i8>>
    %bc = tt.broadcast %ex : tensor<1x4x!tt.ptr<i8>> -> tensor<2x4x!tt.ptr<i8>>
    %mask_ex = tt.expand_dims %mask {axis = 0 : i32} : tensor<4xi1> -> tensor<1x4xi1>
    %mask_bc = tt.broadcast %mask_ex : tensor<1x4xi1> -> tensor<2x4xi1>
    %other8 = arith.constant dense<0> : tensor<2x4xi8>
    %a = tt.load %bc, %mask_bc, %other8 : tensor<2x4x!tt.ptr<i8>>
    %r8 = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %r2 = tt.reshape %r8 : tensor<8xi32> -> tensor<2x4xi32>
    %o8 = tt.splat %out8 : !tt.ptr<i8> -> tensor<2x4x!tt.ptr<i8>>
    %o8p = tt.addptr %o8, %r2 : tensor<2x4x!tt.ptr<i8>>, tensor<2x4xi32>
    tt.store %o8p, %a : tensor<2x4x!tt.ptr<i8>>
    tt.return
  }
}
