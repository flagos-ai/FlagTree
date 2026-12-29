// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --triton-to-evas -split-input-file %s | FileCheck %s

// Flattening an exact sign extension must retain its word-sized indices.
// CHECK-LABEL: @signed_word_rows
// CHECK: %[[FLAT:.*]] = tensor.collapse_shape {{.*}} : tensor<2x8xi32> into tensor<16xi32>
// CHECK: kernel.take ins(%[[FLAT]],
// CHECK: "kernel.where"({{.*}}%[[FLAT]],
// CHECK: -> tensor<16xi32>
// CHECK: scf.if
// CHECK: kernel.take
module {
  tt.func public @signed_word_rows(%base: !tt.ptr<f32>, %indices: tensor<2x8xi32>, %mask: tensor<2x8xi1>) -> tensor<2x8xf32> {
    %wide = arith.extsi %indices : tensor<2x8xi32> to tensor<2x8xi64>
    %ptrs = tt.splat %base : !tt.ptr<f32> -> tensor<2x8x!tt.ptr<f32>>
    %addresses = tt.addptr %ptrs, %wide : tensor<2x8x!tt.ptr<f32>>, tensor<2x8xi64>
    %zero = arith.constant dense<0.0> : tensor<2x8xf32>
    %values = tt.load %addresses, %mask, %zero : tensor<2x8x!tt.ptr<f32>>
    tt.return %values : tensor<2x8xf32>
  }
}

// -----

// Byte-buffer views use the same redirection before arith.extsi becomes a
// kernel.cast. Both the safe offsets and their temporary buffer stay i32.
// CHECK-LABEL: @signed_word_byte_view
// CHECK: %[[FLAT:.*]] = tensor.collapse_shape {{.*}} : tensor<2x8xi32> into tensor<16xi32>
// CHECK: kernel.take ins(%[[FLAT]],
// CHECK: %[[SAFE:.*]] = "kernel.where"({{.*}}%[[FLAT]],
// CHECK: -> tensor<16xi32>
// CHECK: %[[BUFFER:.*]] = bufferization.to_buffer %[[SAFE]] read_only : tensor<16xi32> to memref<16xi32>
// CHECK: scf.if
// CHECK: kernel.take ins({{.*}}, %[[BUFFER]], {{.*}} : memref<?xbf16>, memref<16xi32>, memref<16xi32>)
module {
  tt.func public @signed_word_byte_view(%base: !tt.ptr<i8> {tt.divisibility = 16 : i32}, %indices: tensor<2x8xi32>, %enabled: tensor<2x8xi1>) -> tensor<2x8xbf16> {
    %z = arith.constant dense<0> : tensor<2x8xi32>
    %limit = arith.constant dense<64> : tensor<2x8xi32>
    %lower = arith.cmpi sge, %indices, %z : tensor<2x8xi32>
    %upper = arith.cmpi slt, %indices, %limit : tensor<2x8xi32>
    %valid = arith.andi %lower, %upper : tensor<2x8xi1>
    %mask = arith.andi %valid, %enabled : tensor<2x8xi1>
    %wide = arith.extsi %indices : tensor<2x8xi32> to tensor<2x8xi64>
    %address = tt.ptr_to_int %base : !tt.ptr<i8> -> i64
    %typed = tt.int_to_ptr %address : i64 -> !tt.ptr<bf16>
    %ptrs = tt.splat %typed : !tt.ptr<bf16> -> tensor<2x8x!tt.ptr<bf16>>
    %addresses = tt.addptr %ptrs, %wide : tensor<2x8x!tt.ptr<bf16>>, tensor<2x8xi64>
    %zero = arith.constant dense<0.0> : tensor<2x8xbf16>
    %values = tt.load %addresses, %mask, %zero : tensor<2x8x!tt.ptr<bf16>>
    tt.return %values : tensor<2x8xbf16>
  }
}

// -----

// A reshape cannot justify truncating unknown i64 offsets; only the SDK
// boundary bridges kernel.where through i8/i32 while gather indices stay i64.
// CHECK-LABEL: @genuine_wide_rows
// CHECK: %[[FLAT:.*]] = tensor.collapse_shape {{.*}} : tensor<2x8xi64> into tensor<16xi64>
// CHECK: kernel.take ins(%[[FLAT]],
// CHECK: %[[W_IN:.*]] = builtin.unrealized_conversion_cast %[[FLAT]] : tensor<16xi64> to tensor<16xi32>
// CHECK: %[[W_OUT:.*]] = "kernel.where"({{.*}}%[[W_IN]],
// CHECK: -> tensor<16xi32>
// CHECK: %[[SAFE:.*]] = builtin.unrealized_conversion_cast %[[W_OUT]] : tensor<16xi32> to tensor<16xi64>
// CHECK: kernel.take ins({{.*}}, %[[SAFE]], {{.*}} : tensor<1xf32>, tensor<16xi64>, tensor<16xi64>)
module {
  tt.func public @genuine_wide_rows(%base: !tt.ptr<f32>, %indices: tensor<2x8xi64>, %mask: tensor<2x8xi1>) -> tensor<2x8xf32> {
    %ptrs = tt.splat %base : !tt.ptr<f32> -> tensor<2x8x!tt.ptr<f32>>
    %addresses = tt.addptr %ptrs, %indices : tensor<2x8x!tt.ptr<f32>>, tensor<2x8xi64>
    %zero = arith.constant dense<0.0> : tensor<2x8xf32>
    %values = tt.load %addresses, %mask, %zero : tensor<2x8x!tt.ptr<f32>>
    tt.return %values : tensor<2x8xf32>
  }
}

// -----

// Zero extension of the full u32 domain does not embed signed i32 values;
// gather indices remain i64 and kernel.where is bridged at the SDK boundary.
// CHECK-LABEL: @unsigned_word_rows
// CHECK: %[[FLAT:.*]] = tensor.collapse_shape {{.*}} : tensor<2x8xi64> into tensor<16xi64>
// CHECK: kernel.take ins(%[[FLAT]],
// CHECK: %[[W_IN:.*]] = builtin.unrealized_conversion_cast %[[FLAT]] : tensor<16xi64> to tensor<16xi32>
// CHECK: %[[W_OUT:.*]] = "kernel.where"({{.*}}%[[W_IN]],
// CHECK: -> tensor<16xi32>
// CHECK: %[[SAFE:.*]] = builtin.unrealized_conversion_cast %[[W_OUT]] : tensor<16xi32> to tensor<16xi64>
// CHECK: kernel.take ins({{.*}}, %[[SAFE]], {{.*}} : tensor<1xf32>, tensor<16xi64>, tensor<16xi64>)
module {
  tt.func public @unsigned_word_rows(%base: !tt.ptr<f32>, %indices: tensor<2x8xi32>, %mask: tensor<2x8xi1>) -> tensor<2x8xf32> {
    %wide = arith.extui %indices : tensor<2x8xi32> to tensor<2x8xi64>
    %ptrs = tt.splat %base : !tt.ptr<f32> -> tensor<2x8x!tt.ptr<f32>>
    %addresses = tt.addptr %ptrs, %wide : tensor<2x8x!tt.ptr<f32>>, tensor<2x8xi64>
    %zero = arith.constant dense<0.0> : tensor<2x8xf32>
    %values = tt.load %addresses, %mask, %zero : tensor<2x8x!tt.ptr<f32>>
    tt.return %values : tensor<2x8xf32>
  }
}
