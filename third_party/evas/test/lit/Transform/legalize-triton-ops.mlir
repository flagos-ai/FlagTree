// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --expand-tt-ops -split-input-file %s | FileCheck %s

// Unsigned pointer remainder is expanded so FLIR cannot drop wrapping.
// CHECK-LABEL: tt.func public @unsigned_pointer_rem
// CHECK: %[[Q:.*]] = arith.divui
// CHECK: %[[P:.*]] = arith.muli %[[Q]],
// CHECK: %[[R:.*]] = arith.subi {{.*}}, %[[P]]
// CHECK-NOT: arith.remui
// CHECK: tt.addptr {{.*}}, %[[R]]
module {
  tt.func public @unsigned_pointer_rem(%base: !tt.ptr<f32>) -> tensor<8xf32> {
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %c4 = arith.constant dense<4> : tensor<8xi32>
    %rem = arith.remui %r, %c4 : tensor<8xi32>
    %ptrs = tt.splat %base : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %addr = tt.addptr %ptrs, %rem : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %v = tt.load %addr : tensor<8x!tt.ptr<f32>>
    tt.return %v : tensor<8xf32>
  }
}

// -----

// A loop-carried scalar promoted to tensor<1xT> extracts back to scalar when
// used as an scf.if condition.
// CHECK-LABEL: tt.func public @for_promoted_feeds_if
// CHECK: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%{{.*}} = %{{.*}}) -> (tensor<1xf32>)
// CHECK: %[[EXT:.*]] = tensor.extract %[[LOOP]][%c0] : tensor<1xf32>
// CHECK: %[[CMP:.*]] = arith.cmpf ogt, %[[EXT]],
// CHECK: scf.if %[[CMP]]
module {
  tt.func public @for_promoted_feeds_if(%x: tensor<4xf32>, %out: !tt.ptr<f32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %zero = arith.constant 0.0 : f32
    %acc = scf.for %i = %c0 to %c2 step %c1 iter_args(%cur = %zero) -> (f32) {
      %s = "tt.reduce"(%x) <{axis = 0 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %sum = arith.addf %a, %b : f32
        tt.reduce.return %sum : f32
      }) : (tensor<4xf32>) -> f32
      %bits = tt.bitcast %s : f32 -> i32
      %next = tt.bitcast %bits : i32 -> f32
      scf.yield %next : f32
    }
    %cond = arith.cmpf ogt, %acc, %zero : f32
    scf.if %cond {
      tt.store %out, %acc : !tt.ptr<f32>
    }
    tt.return
  }
}

// -----

// A scalar reduction accumulated inside scf.while promotes the while loop's
// carried accumulator to tensor<1xT> while keeping the loop index scalar.
// CHECK-LABEL: tt.func public @while_reduce_accumulator
// CHECK: %[[INIT:.*]] = arith.constant dense<0.000000e+00> : tensor<1xf32>
// CHECK: %[[RES:.*]]:2 = scf.while (%[[B0:.*]] = %[[INIT]], %[[B1:.*]] = %c0_i32) : (tensor<1xf32>, i32) -> (tensor<1xf32>, i32)
// CHECK: %[[CMP:.*]] = arith.cmpi slt, %[[B1]], %arg2 : i32
// CHECK: scf.condition(%[[CMP]]) %[[B0]], %[[B1]] : tensor<1xf32>, i32
// CHECK: } do {
// CHECK: ^bb0(%[[A0:.*]]: tensor<1xf32>, %[[A1:.*]]: i32):
// CHECK: %[[RED:.*]] = "tt.reduce"({{.*}}) <{axis = 0 : i32}>
// CHECK: -> tensor<1xf32>
// CHECK: %[[NEXT:.*]] = arith.addf %[[A0]], %[[RED]] : tensor<1xf32>
// CHECK: scf.yield %[[NEXT]], {{.*}} : tensor<1xf32>, i32
// CHECK: tt.store {{.*}}, %[[RES]]#0 : tensor<1x!tt.ptr<f32>>
module {
  tt.func public @while_reduce_accumulator(%x: tensor<4xf32>, %out: !tt.ptr<f32>, %limit: i32) {
    %zero = arith.constant 0.0 : f32
    %c0 = arith.constant 0 : i32
    %c4 = arith.constant 4 : i32
    %res:2 = scf.while (%acc = %zero, %i = %c0) : (f32, i32) -> (f32, i32) {
      %cond = arith.cmpi slt, %i, %limit : i32
      scf.condition(%cond) %acc, %i : f32, i32
    } do {
    ^bb0(%acc: f32, %i: i32):
      %s = "tt.reduce"(%x) <{axis = 0 : i32}> ({
      ^bb0(%a: f32, %b: f32):
        %sum = arith.addf %a, %b : f32
        tt.reduce.return %sum : f32
      }) : (tensor<4xf32>) -> f32
      %next = arith.addf %acc, %s : f32
      %next_i = arith.addi %i, %c4 : i32
      scf.yield %next, %next_i : f32, i32
    }
    tt.store %out, %res#0 : !tt.ptr<f32>
    tt.return
  }
}
