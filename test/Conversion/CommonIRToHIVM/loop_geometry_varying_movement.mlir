// RUN: triton-opt %s --triton-to-commonir="enable=true" --tile-resolve-memory-space="target=ascend" --commonir-to-hivm="direct-gm-access=true" | FileCheck %s

// The case no closed form over the trip count can describe. A double-buffered
// loop advances its block pointer once unconditionally and again inside an
// scf.if, so a trip moves the tile one step or two depending on a runtime
// condition: the offset is not `origin + trip * movement` for any fixed
// movement.
//
// Carrying the offsets instead of the pointer makes the question go away. The
// loop keeps two i32 offsets, the conditional advance becomes an arith.select
// on the same condition, and the read rebuilds its own pointer from the frame
// plus the offsets this trip carries. Nothing has to be predicted.
module {
  tt.func public @varying_movement(%arg0: memref<?xf16, #hivm.address_space<gm>>, %m: i64, %n: i64, %flag: i1) -> tensor<128x128xf16> {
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
      %maybe = scf.if %flag -> (!tt.ptr<tensor<128x128xf16>>) {
        %again = tt.advance %next, [%c0_i32, %c128_i32] : <tensor<128x128xf16>>
        scf.yield %again : !tt.ptr<tensor<128x128xf16>>
      } else {
        scf.yield %next : !tt.ptr<tensor<128x128xf16>>
      }
      scf.yield %maybe, %s : !tt.ptr<tensor<128x128xf16>>, tensor<128x128xf16>
    }
    tt.return %r#1 : tensor<128x128xf16>
  }
}

// The loop gained one i32 iter arg per tile dimension, both starting at the
// origin the block pointer was made with.
// CHECK-LABEL: @varying_movement
// CHECK: %[[C0:[^ ]*]] = arith.constant 0 : i32
// CHECK: %[[C128:[^ ]*]] = arith.constant 128 : i32
// CHECK: scf.for
// CHECK-SAME: iter_args
// CHECK-SAME: %[[ROW:[^ ]*]] = %[[C0]], %[[COL:[^ ]*]] = %[[C0]]
// CHECK-SAME: i32, i32)

// The read is a memref view cut at the offsets carried to this trip, not a
// re-emitted tt.load.
// CHECK: %[[STRIDE:.*]] = arith.index_cast
// CHECK: %[[R:.*]] = arith.index_cast %[[ROW]] : i32 to index
// CHECK: %[[RS:.*]] = arith.muli %[[R]], %[[STRIDE]]
// CHECK: %[[C:.*]] = arith.index_cast %[[COL]] : i32 to index
// CHECK: %[[OFF:.*]] = arith.addi %[[RS]], %[[C]]
// CHECK: memref.reinterpret_cast %arg0 to offset: [%[[OFF]]], sizes: [128, 128]
// CHECK: memref.copy

// One step is unconditional, the second is not, so what the next trip starts
// from is a select between the two -- the thing a fixed movement could not say.
// CHECK: %[[ONE:[^ ]*]] = arith.addi %[[COL]], %[[C128]]
// CHECK: %[[TWO:[^ ]*]] = arith.addi %[[ONE]], %[[C128]]
// CHECK: %[[NEXT:[^ ]*]] = arith.select %arg3, %[[TWO]], %[[ONE]]
// CHECK: scf.yield %{{[^ ]*}}, %{{[^ ]*}}, %[[ROW]], %[[NEXT]] :

// Nothing below TritonIR is left holding a pointer it has to re-advance.
// CHECK-NOT: tt.advance
// CHECK-NOT: tt.load
