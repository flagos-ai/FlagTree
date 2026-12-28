// RUN: triton-opt %s --triton-to-commonir="enable=true" --tile-resolve-memory-space="target=ascend" --commonir-to-hivm="direct-gm-access=true" | FileCheck %s

// A block pointer advanced across loop iterations, in its simplest form: one
// unconditional step per trip.
//
// The pointer analysis has no state for a loop argument, so the loop is first
// rewritten to carry the tile offsets, one i32 per dimension, and each read
// rebuilds its own pointer from the loop-invariant frame plus the offsets this
// trip carries. The arithmetic the loop already does is the answer; the offset
// is not reconstructed from the trip count.
//
// That matters even here, where `origin + trip * movement` would have worked:
// one model covers this loop and the double-buffered one in
// loop_geometry_varying_movement.mlir, which no fixed movement can describe.
module {
  // CHECK-LABEL: tt.func public @loop_block_ptr
  // CHECK-DAG: %[[C0:[^ ]*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[C128:[^ ]*]] = arith.constant 128 : i32
  // CHECK: scf.for %{{[^ ]*}} = %c0 to %c4 step %c1
  // CHECK-SAME: %[[ROW:[^ ]*]] = %[[C0]], %[[COL:[^ ]*]] = %[[C0]]
  // CHECK: %[[STRIDE:[^ ]*]] = arith.index_cast %arg2
  // CHECK: %[[R:[^ ]*]] = arith.index_cast %[[ROW]] : i32 to index
  // CHECK: %[[RS:[^ ]*]] = arith.muli %[[R]], %[[STRIDE]]
  // CHECK: %[[C:[^ ]*]] = arith.index_cast %[[COL]] : i32 to index
  // CHECK: %[[OFF:[^ ]*]] = arith.addi %[[RS]], %[[C]]
  // CHECK: %[[GM:[^ ]*]] = memref.reinterpret_cast %arg0 to offset: [%[[OFF]]], sizes: [128, 128], strides: [%[[STRIDE]], 1]
  // CHECK: memref.copy %[[GM]]
  // The row never moves and the column steps once a trip, which is what the
  // loop now carries forward instead of a pointer.
  // CHECK: %[[NEXT:[^ ]*]] = arith.addi %[[COL]], %[[C128]]
  // CHECK: scf.yield %{{[^ ]*}}, %{{[^ ]*}}, %[[ROW]], %[[NEXT]] :
  // CHECK-NOT: tt.load
  // CHECK-NOT: tt.advance
  // CHECK-NOT: tile.
  tt.func public @loop_block_ptr(%arg0: memref<?xf16, #hivm.address_space<gm>>, %m: i64, %n: i64) -> tensor<128x128xf16> {
    %c0_i32 = arith.constant 0 : i32
    %c1_i64 = arith.constant 1 : i64
    %c128_i32 = arith.constant 128 : i32
    %zero = arith.constant dense<0.000000e+00> : tensor<128x128xf16>
    %lb = arith.constant 0 : index
    %ubound = arith.constant 4 : index
    %step = arith.constant 1 : index
    %ptr = builtin.unrealized_conversion_cast %arg0 : memref<?xf16, #hivm.address_space<gm>> to !tt.ptr<f16>
    %bp = tt.make_tensor_ptr %ptr, [%m, %n], [%n, %c1_i64], [%c0_i32, %c0_i32] {order = array<i32: 1, 0>} : <tensor<128x128xf16>>
    %r:2 = scf.for %i = %lb to %ubound step %step iter_args(%p = %bp, %acc = %zero) -> (!tt.ptr<tensor<128x128xf16>>, tensor<128x128xf16>) {
      %v = tt.load %p : !tt.ptr<tensor<128x128xf16>>
      %s = arith.addf %acc, %v : tensor<128x128xf16>
      %next = tt.advance %p, [%c0_i32, %c128_i32] : <tensor<128x128xf16>>
      scf.yield %next, %s : !tt.ptr<tensor<128x128xf16>>, tensor<128x128xf16>
    }
    tt.return %r#1 : tensor<128x128xf16>
  }
}
