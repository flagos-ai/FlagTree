// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt %s --triton-to-hfusion --split-input-file | FileCheck %s

// Loaded non-zero INT32 accumulator in a pure INT8 dot loop is hoisted out of
// scf.for on 910B/910C so Cube L0C starts from zero and adds init once after.
// CHECK-LABEL: tt.func @hoist_loaded_acc_910b
// CHECK-SAME: (%{{.*}}: tensor<16x64xi8>, %{{.*}}: tensor<64x32xi8>, %[[INIT:.*]]: tensor<16x32xi32>, %[[N:.*]]: i32)
// CHECK: %[[ZERO:.*]] = arith.constant dense<0> : tensor<16x32xi32>
// CHECK: %[[LOOP:.*]] = scf.for %{{.*}} = %{{.*}} to %[[N]] step %{{.*}} iter_args(%[[ACC:.*]] = %[[ZERO]]) -> (tensor<16x32xi32>)
// CHECK:   %[[DOT:.*]] = tt.dot %{{.*}}, %{{.*}}, %[[ACC]]
// CHECK:   scf.yield %[[DOT]] : tensor<16x32xi32>
// CHECK: %[[SUM:.*]] = arith.addi %[[LOOP]], %[[INIT]] : tensor<16x32xi32>
// CHECK: tt.return %[[SUM]] : tensor<16x32xi32>
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  tt.func @hoist_loaded_acc_910b(%a: tensor<16x64xi8>, %b: tensor<64x32xi8>,
                                 %init: tensor<16x32xi32>, %n: i32) -> tensor<16x32xi32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %init) -> (tensor<16x32xi32>) : i32 {
      %next = tt.dot %a, %b, %acc : tensor<16x64xi8> * tensor<64x32xi8> -> tensor<16x32xi32>
      scf.yield %next : tensor<16x32xi32>
    }
    tt.return %res : tensor<16x32xi32>
  }
}

// -----

// Zero-initialized INT8 dot loops remain untouched (no redundant post-loop addi).
// CHECK-LABEL: tt.func @keep_zero_init_910b
// CHECK: %[[ZERO:.*]] = arith.constant dense<0> : tensor<16x32xi32>
// CHECK: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[ZERO]])
// CHECK-NOT: arith.addi
// CHECK: tt.return %[[LOOP]] : tensor<16x32xi32>
module attributes {hacc.target = #hacc.target<"Ascend910_9391">} {
  tt.func @keep_zero_init_910b(%a: tensor<16x64xi8>, %b: tensor<64x32xi8>, %n: i32) -> tensor<16x32xi32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %zero = arith.constant dense<0> : tensor<16x32xi32>
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %zero) -> (tensor<16x32xi32>) : i32 {
      %next = tt.dot %a, %b, %acc : tensor<16x64xi8> * tensor<64x32xi8> -> tensor<16x32xi32>
      scf.yield %next : tensor<16x32xi32>
    }
    tt.return %res : tensor<16x32xi32>
  }
}

// -----

// Non-910B/910C targets (Ascend 950) are left untouched.
// CHECK-LABEL: tt.func @untouched_950
// CHECK-SAME: (%{{.*}}: tensor<16x64xi8>, %{{.*}}: tensor<64x32xi8>, %[[INIT:.*]]: tensor<16x32xi32>, %[[N:.*]]: i32)
// CHECK: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[INIT]])
// CHECK-NOT: arith.addi
// CHECK: tt.return %[[LOOP]] : tensor<16x32xi32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func @untouched_950(%a: tensor<16x64xi8>, %b: tensor<64x32xi8>,
                         %init: tensor<16x32xi32>, %n: i32) -> tensor<16x32xi32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %res = scf.for %iv = %c0 to %n step %c1 iter_args(%acc = %init) -> (tensor<16x32xi32>) : i32 {
      %next = tt.dot %a, %b, %acc : tensor<16x64xi8> * tensor<64x32xi8> -> tensor<16x32xi32>
      scf.yield %next : tensor<16x32xi32>
    }
    tt.return %res : tensor<16x32xi32>
  }
}
