// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --evas-unstructured-to-linalg -split-input-file %s | FileCheck %s

// A scatter result is tied to its destination, including unstructured base views.
// CHECK-LABEL: @direct
// CHECK: kernel.ev_scatter
// CHECK-SAME: tensor<4xi32>, tensor<4xf32>, tensor<4xf32>
// CHECK-SAME: -> tensor<4xf32>
// CHECK: bufferization.materialize_in_destination
module {
  func.func @direct(%base: !tt.ptr<f32>, %indices: tensor<4xi32>, %values: tensor<4xf32>) {
    tts.scatter %values into %base[%indices] : tensor<4xf32> into (<f32>, tensor<4xi32>)
    return
  }
}

// -----

// Masked rows expand both indices and mask to the SDK W == 1 path.
// CHECK-LABEL: @rows
// CHECK: kernel.ev_scatter
// CHECK-SAME: tensor<32xi32>, tensor<32xf32>, tensor<32xf32>, tensor<32xui8>, tensor<32xi32>, tensor<516xui8>
// CHECK-SAME: -> tensor<32xf32>
// CHECK: bufferization.materialize_in_destination
module {
  func.func @rows(%base: !tt.ptr<f32>, %indices: tensor<4xi32>, %mask: tensor<4xi1>, %values: tensor<4x8xf32>) {
    %ptr = tts.make_gather_scatter_tptr %base to sizes: [4, 8] gather_scatter_dim: 0 gather_scatter_offset: %indices gather_scatter_mask: %mask, shape: [0, 0], strides: [8, 1], offsets: [0, 0] : tensor<4xi32> tensor<4xi1> <f32> to tensor<4x8x!tt.ptr<f32>>
    "tts.store"(%ptr, %values) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, static_mask_dims = array<i64>, static_mask_offsets = array<i64>}> : (tensor<4x8x!tt.ptr<f32>>, tensor<4x8xf32>) -> ()
    return
  }
}

// -----

// Column selection with non-unit physical strides uses the same element path.
// CHECK-LABEL: @columns
// CHECK: arith.constant 16 : i32
// CHECK: kernel.range
// CHECK: linalg.add
// CHECK: kernel.ev_scatter
// CHECK-SAME: tensor<32xi32>, tensor<32xf32>, tensor<32xf32>, tensor<32xui8>, tensor<32xi32>, tensor<516xui8>
// CHECK-SAME: -> tensor<32xf32>
module {
  func.func @columns(%base: !tt.ptr<f32>, %indices: tensor<8xi32>, %mask: tensor<8xi1>, %values: tensor<4x8xf32>) {
    %ptr = tts.make_gather_scatter_tptr %base to sizes: [4, 8] gather_scatter_dim: 1 gather_scatter_offset: %indices gather_scatter_mask: %mask, shape: [0, 0], strides: [16, 2], offsets: [0, 0] : tensor<8xi32> tensor<8xi1> <f32> to tensor<4x8x!tt.ptr<f32>>
    "tts.store"(%ptr, %values) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, static_mask_dims = array<i64>, static_mask_offsets = array<i64>}> : (tensor<4x8x!tt.ptr<f32>>, tensor<4x8xf32>) -> ()
    return
  }
}
