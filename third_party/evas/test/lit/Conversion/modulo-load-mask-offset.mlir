// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --split-input-file --triton-to-evas --verify-diagnostics %s | FileCheck %s

// A shifted mask interval [2, 4) fits inside period 4 without wrapping.
// CHECK-LABEL: func.func @shifted_modulo_contiguous
// CHECK: memref.subview {{.*}}[2] [2] [1]
// CHECK: memref.copy
module {
  tt.func @shifted_modulo_contiguous(%base: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %ptr = tts.make_tptr %base to sizes: [16], strides: [1], offsets: [0], shape: [4], order: [] : <f32> to tensor<16x!tt.ptr<f32>>
    %r = "tts.load"(%ptr) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_mask_dims = array<i64: 2>, static_mask_offsets = array<i64: 2>}> : (tensor<16x!tt.ptr<f32>>) -> tensor<16xf32>
    %dst = tts.make_tptr %out to sizes: [16], strides: [1], offsets: [0], shape: [0], order: [] : <f32> to tensor<16x!tt.ptr<f32>>
    "tts.store"(%dst, %r) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, static_mask_dims = array<i64>, static_mask_offsets = array<i64>}> : (tensor<16x!tt.ptr<f32>>, tensor<16xf32>) -> ()
    tt.return
  }
}

// -----

// A shifted mask interval [2, 6) wraps past period 4 and must be rejected.
module {
  tt.func @shifted_modulo_wraps(%base: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %ptr = tts.make_tptr %base to sizes: [16], strides: [1], offsets: [0], shape: [4], order: [] : <f32> to tensor<16x!tt.ptr<f32>>
    // expected-error @+1 {{unsupported wrapped modulo load; cannot use a contiguous copy}}
    %r = "tts.load"(%ptr) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_mask_dims = array<i64: 4>, static_mask_offsets = array<i64: 2>}> : (tensor<16x!tt.ptr<f32>>) -> tensor<16xf32>
    %dst = tts.make_tptr %out to sizes: [16], strides: [1], offsets: [0], shape: [0], order: [] : <f32> to tensor<16x!tt.ptr<f32>>
    "tts.store"(%dst, %r) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, static_mask_dims = array<i64>, static_mask_offsets = array<i64>}> : (tensor<16x!tt.ptr<f32>>, tensor<16xf32>) -> ()
    tt.return
  }
}

// -----

// RepeatedModuloLoadConverter assumes prefix copies starting at lane 0;
// reject repeated modulo loads with a non-zero mask offset.
module {
  tt.func @shifted_modulo_repeated_rejected(%base: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %ptr = tts.make_tptr %base to sizes: [16], strides: [1], offsets: [0], shape: [4], order: [] : <f32> to tensor<16x!tt.ptr<f32>>
    // expected-error @+1 {{unsupported wrapped modulo load; cannot use a contiguous copy}}
    %r = "tts.load"(%ptr) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_mask_dims = array<i64: 8>, static_mask_offsets = array<i64: 4>}> : (tensor<16x!tt.ptr<f32>>) -> tensor<16xf32>
    %dst = tts.make_tptr %out to sizes: [16], strides: [1], offsets: [0], shape: [0], order: [] : <f32> to tensor<16x!tt.ptr<f32>>
    "tts.store"(%dst, %r) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, static_mask_dims = array<i64>, static_mask_offsets = array<i64>}> : (tensor<16x!tt.ptr<f32>>, tensor<16xf32>) -> ()
    tt.return
  }
}
