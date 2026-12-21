// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --evas-unstructured-to-linalg -split-input-file %s | FileCheck %s

// Disabled indices may be negative or far outside the source allocation.
// Pick an enabled index, not zero, so a shifted base is safe too. A zero/false
// flag skips the only take from DDR, including an entirely masked null source.
// CHECK-LABEL: @direct_mask
// CHECK: %[[SOURCE:.*]] = bufferization.to_tensor
// CHECK-NOT: kernel.take ins(%[[SOURCE]],
// CHECK: kernel.argmax
// CHECK: linalg.reduce
// CHECK: arith.addf
// CHECK: bufferization.materialize_in_destination {{.*}} : (tensor<1xf32>, memref<1xf32, 3>) -> ()
// CHECK: %[[COND:.*]] = emitc.call_opaque "__evas_read_mask_predicate"
// CHECK: %[[SAFE:.*]] = "kernel.where"(%arg2, %arg1,
// CHECK-NOT: kernel.take ins(%[[SOURCE]],
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK: scf.if %[[COND]] {
// CHECK: kernel.take ins(%[[SOURCE]], %[[SAFE]],
// CHECK: kernel.where
// CHECK: bufferization.materialize_in_destination
// CHECK: } else {
// CHECK-NOT: kernel.take
// CHECK: bufferization.materialize_in_destination
// CHECK-NOT: kernel.take
// CHECK: return
module {
  func.func @direct_mask(%base: !tt.ptr<f32>, %indices: tensor<16xi32>, %mask: tensor<16xi1>) -> tensor<16xf32> {
    %other = arith.constant -1.0 : f32
    %r = tts.gather %base[%indices] mask = %mask default = %other : (<f32>, tensor<16xi32>) -> tensor<16xf32>
    return %r : tensor<16xf32>
  }
}

// -----

// A tensor pointer uses the same guarded read with a per-row mask.
// CHECK-LABEL: @row_mask
// CHECK: %[[SOURCE:.*]] = bufferization.to_tensor
// CHECK-NOT: kernel.take ins(%[[SOURCE]],
// CHECK: kernel.argmax
// CHECK: linalg.reduce
// CHECK: arith.addf
// CHECK: bufferization.materialize_in_destination {{.*}} : (tensor<1xf32>, memref<1xf32, 3>) -> ()
// CHECK: %[[COND:.*]] = emitc.call_opaque "__evas_read_mask_predicate"
// CHECK: %[[SAFE:.*]] = "kernel.where"
// CHECK-NOT: kernel.take ins(%[[SOURCE]],
// CHECK-NOT: bufferization.materialize_in_destination
// CHECK: scf.if %[[COND]] {
// CHECK: kernel.take ins(%[[SOURCE]], %[[SAFE]],
// CHECK: kernel.where
// CHECK: bufferization.materialize_in_destination
// CHECK: } else {
// CHECK-NOT: kernel.take
// CHECK: bufferization.materialize_in_destination
// CHECK-NOT: kernel.take
// CHECK: return
module {
  func.func @row_mask(%base: !tt.ptr<f32>, %indices: tensor<4xi32>, %mask: tensor<4xi1>) -> tensor<4x8xf32> {
    %ptr = tts.make_gather_scatter_tptr %base to sizes: [4, 8] gather_scatter_dim: 0 gather_scatter_offset: %indices gather_scatter_mask: %mask, shape: [0, 0], strides: [8, 1], offsets: [0, 0] : tensor<4xi32> tensor<4xi1> <f32> to tensor<4x8x!tt.ptr<f32>>
    %r = "tts.load"(%ptr) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_mask_dims = array<i64>, static_mask_offsets = array<i64>}> : (tensor<4x8x!tt.ptr<f32>>) -> tensor<4x8xf32>
    return %r : tensor<4x8xf32>
  }
}

// -----

// An all-false mask permits a null source and invalid offsets. Even here the
// source take must stay inside the guarded branch; the false branch broadcasts
// the original scalar fallback without touching source memory.
// CHECK-LABEL: @all_disabled_null
// CHECK: %[[OTHER:.*]] = arith.constant 7.500000e+00 : f32
// CHECK: %[[SOURCE:.*]] = bufferization.to_tensor
// CHECK: %[[FALLBACK:.*]] = linalg.fill ins(%[[OTHER]]
// CHECK-NOT: kernel.take ins(%[[SOURCE]],
// CHECK: bufferization.materialize_in_destination {{.*}} : (tensor<1xf32>, memref<1xf32, 3>) -> ()
// CHECK-NOT: kernel.take ins(%[[SOURCE]],
// CHECK: %[[COND:.*]] = emitc.call_opaque "__evas_read_mask_predicate"
// CHECK: %[[OUTPUT:.*]] = memref.alloc()
// CHECK-NEXT: scf.if %[[COND]] {
// CHECK: kernel.take ins(%[[SOURCE]],
// CHECK: } else {
// CHECK-NOT: kernel.take
// CHECK-NEXT: bufferization.materialize_in_destination %[[FALLBACK]] in writable %[[OUTPUT]]
// CHECK-NOT: kernel.take
// CHECK: return
module {
  func.func @all_disabled_null() -> tensor<4xf32> {
    %zero = arith.constant 0 : i64
    %base = tt.int_to_ptr %zero : i64 -> !tt.ptr<f32>
    %indices = arith.constant dense<[-1, 1000000, -1000000, 7]> : tensor<4xi32>
    %mask = arith.constant dense<false> : tensor<4xi1>
    %other = arith.constant 7.5 : f32
    %r = tts.gather %base[%indices] mask = %mask default = %other : (<f32>, tensor<4xi32>) -> tensor<4xf32>
    return %r : tensor<4xf32>
  }
}

// -----

// The unmasked path remains a direct take, with no mask reduction, control
// bridge or fallback allocation/copy.
// CHECK-LABEL: @unmasked
// CHECK: %[[SOURCE:.*]] = bufferization.to_tensor
// CHECK-NOT: kernel.argmax
// CHECK-NOT: __evas_read_mask_predicate
// CHECK-NOT: scf.if
// CHECK-NOT: memref.alloc
// CHECK: %[[RESULT:.*]] = kernel.take ins(%[[SOURCE]], %arg1,
// CHECK-NEXT: return %[[RESULT]]
module {
  func.func @unmasked(%base: !tt.ptr<f32>, %indices: tensor<16xi32>) -> tensor<16xf32> {
    %r = tts.gather %base[%indices] : (<f32>, tensor<16xi32>) -> tensor<16xf32>
    return %r : tensor<16xf32>
  }
}

// -----

// Multiple masked gathers sharing the same mask in one block compute argmax
// and the MM predicate read only once.
// CHECK-LABEL: @shared_mask_two_gathers
// CHECK: kernel.argmax
// CHECK: %[[COND:.*]] = emitc.call_opaque "__evas_read_mask_predicate"
// CHECK-NOT: kernel.argmax
// CHECK-NOT: __evas_read_mask_predicate
// CHECK: scf.if %[[COND]] {
// CHECK: kernel.take
// CHECK: } else {
// CHECK: scf.if %[[COND]] {
// CHECK: kernel.take
// CHECK: } else {
// CHECK: return
module {
  func.func @shared_mask_two_gathers(%base0: !tt.ptr<f32>, %base1: !tt.ptr<f32>, %idx0: tensor<16xi32>, %idx1: tensor<16xi32>, %mask: tensor<16xi1>) -> (tensor<16xf32>, tensor<16xf32>) {
    %other = arith.constant 0.0 : f32
    %a = tts.gather %base0[%idx0] mask = %mask default = %other : (<f32>, tensor<16xi32>) -> tensor<16xf32>
    %b = tts.gather %base1[%idx1] mask = %mask default = %other : (<f32>, tensor<16xi32>) -> tensor<16xf32>
    return %a, %b : tensor<16xf32>, tensor<16xf32>
  }
}

// -----

// 2D masked gathers sharing one 2D mask deduplicate through tensor.collapse_shape.
// CHECK-LABEL: @shared_2d_mask_two_gathers
// CHECK: kernel.argmax
// CHECK: %[[COND:.*]] = emitc.call_opaque "__evas_read_mask_predicate"
// CHECK-NOT: kernel.argmax
// CHECK-NOT: __evas_read_mask_predicate
// CHECK: scf.if %[[COND]] {
// CHECK: kernel.take
// CHECK: scf.if %[[COND]] {
// CHECK: kernel.take
// CHECK: return
module {
  func.func @shared_2d_mask_two_gathers(%base0: !tt.ptr<f32>, %base1: !tt.ptr<f32>, %idx0: tensor<2x8xi32>, %idx1: tensor<2x8xi32>, %mask: tensor<2x8xi1>) -> (tensor<2x8xf32>, tensor<2x8xf32>) {
    %other = arith.constant 0.0 : f32
    %a = tts.gather %base0[%idx0] mask = %mask default = %other : (<f32>, tensor<2x8xi32>) -> tensor<2x8xf32>
    %b = tts.gather %base1[%idx1] mask = %mask default = %other : (<f32>, tensor<2x8xi32>) -> tensor<2x8xf32>
    return %a, %b : tensor<2x8xf32>, tensor<2x8xf32>
  }
}

// -----

// Masked gathers in separate control-flow blocks never share cached mask values.
// CHECK-LABEL: @different_blocks_not_shared
// CHECK: scf.if %arg0 -> (tensor<16xf32>) {
// CHECK: kernel.argmax
// CHECK: emitc.call_opaque "__evas_read_mask_predicate"
// CHECK: } else {
// CHECK: kernel.argmax
// CHECK: emitc.call_opaque "__evas_read_mask_predicate"
// CHECK: }
module {
  func.func @different_blocks_not_shared(%cond: i1, %base0: !tt.ptr<f32>, %base1: !tt.ptr<f32>, %idx: tensor<16xi32>, %mask: tensor<16xi1>) -> tensor<16xf32> {
    %other = arith.constant 0.0 : f32
    %r = scf.if %cond -> (tensor<16xf32>) {
      %a = tts.gather %base0[%idx] mask = %mask default = %other : (<f32>, tensor<16xi32>) -> tensor<16xf32>
      scf.yield %a : tensor<16xf32>
    } else {
      %b = tts.gather %base1[%idx] mask = %mask default = %other : (<f32>, tensor<16xi32>) -> tensor<16xf32>
      scf.yield %b : tensor<16xf32>
    }
    return %r : tensor<16xf32>
  }
}

// -----

// Distinct masks in the same block keep independent argmax and predicate reads.
// CHECK-LABEL: @distinct_masks_not_merged
// CHECK: kernel.argmax
// CHECK: emitc.call_opaque "__evas_read_mask_predicate"
// CHECK: kernel.argmax
// CHECK: emitc.call_opaque "__evas_read_mask_predicate"
module {
  func.func @distinct_masks_not_merged(%base0: !tt.ptr<f32>, %base1: !tt.ptr<f32>, %idx: tensor<16xi32>, %mask0: tensor<16xi1>, %mask1: tensor<16xi1>) -> (tensor<16xf32>, tensor<16xf32>) {
    %other = arith.constant 0.0 : f32
    %a = tts.gather %base0[%idx] mask = %mask0 default = %other : (<f32>, tensor<16xi32>) -> tensor<16xf32>
    %b = tts.gather %base1[%idx] mask = %mask1 default = %other : (<f32>, tensor<16xi32>) -> tensor<16xf32>
    return %a, %b : tensor<16xf32>, tensor<16xf32>
  }
}
