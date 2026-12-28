// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --triton-to-evas %s | FileCheck %s --implicit-check-not=linalg.div

// Preserve the per-row address in element units; do not divide by row width.
// The SDK masked scatter supports W == 1, so expand offsets and masks together.
// CHECK-LABEL: func.func @rows
// CHECK: linalg.broadcast
// CHECK: kernel.range
// CHECK: linalg.add
// CHECK: kernel.ev_scatter
// CHECK-SAME: tensor<32xi32>, tensor<32xf32>, tensor<32xf32>, tensor<32xui8>, tensor<32xi32>, tensor<516xui8>
// CHECK-SAME: -> tensor<32xf32>
module {
  tt.func @rows(%ip: !tt.ptr<i32>, %vp: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %ix = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %vx = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %indices = tts.gather %ip[%ix] : (<i32>, tensor<4xi32>) -> tensor<4xi32>
    %flat = tts.gather %vp[%vx] : (<f32>, tensor<32xi32>) -> tensor<32xf32>
    %values = tt.reshape %flat : tensor<32xf32> -> tensor<4x8xf32>
    %zero = arith.constant dense<0> : tensor<4xi32>
    %eight = arith.constant dense<8> : tensor<4xi32>
    %mask = arith.cmpi sge, %indices, %zero : tensor<4xi32>
    %offsets = arith.muli %indices, %eight : tensor<4xi32>
    %ptr = tts.make_gather_scatter_tptr %out to sizes: [4, 8] gather_scatter_dim: 0 gather_scatter_offset: %offsets gather_scatter_mask: %mask, shape: [0, 0], strides: [8, 1], offsets: [0, 0] : tensor<4xi32> tensor<4xi1> <f32> to tensor<4x8x!tt.ptr<f32>>
    "tts.store"(%ptr, %values) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, static_mask_dims = array<i64>, static_mask_offsets = array<i64>}> : (tensor<4x8x!tt.ptr<f32>>, tensor<4x8xf32>) -> ()
    tt.return
  }
}
