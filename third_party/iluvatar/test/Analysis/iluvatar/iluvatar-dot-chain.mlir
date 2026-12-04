// RUN: triton-opt %s --test-iluvatar-dot-chain | FileCheck %s
// Flags: useAsA, useAsB, defAsA, defAsB. A dot is a traversal boundary.
module {
  // CHECK-LABEL: tt.func @three_dot_a_then_b
  // CHECK: test.chain = array<i32: 1, 0, 0, 0>
  // CHECK: test.chain = array<i32: 0, 1, 1, 0>
  // CHECK: test.chain = array<i32: 0, 0, 0, 1>
  tt.func @three_dot_a_then_b(%a: tensor<64x64xbf16>, %b: tensor<64x64xbf16>, %count: index, %cond: i1) -> tensor<64x64xf32> {
    %zero = arith.constant dense<0.0> : tensor<64x64xf32>
    %p = tt.dot %a, %b, %zero : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    %ph = arith.truncf %p : tensor<64x64xf32> to tensor<64x64xbf16>
    %q = tt.dot %ph, %b, %zero : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    %qh = arith.truncf %q : tensor<64x64xf32> to tensor<64x64xbf16>
    %r = tt.dot %a, %qh, %zero : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    tt.return %r : tensor<64x64xf32>
  }
  // CHECK-LABEL: tt.func @dual_use
  // CHECK: test.chain = array<i32: 1, 1, 0, 0>
  // CHECK: test.chain = array<i32: 0, 0, 1, 0>
  // CHECK: test.chain = array<i32: 0, 0, 0, 1>
  tt.func @dual_use(%a: tensor<64x64xbf16>, %b: tensor<64x64xbf16>, %count: index, %cond: i1) -> tensor<64x64xf32> {
    %zero = arith.constant dense<0.0> : tensor<64x64xf32>
    %p = tt.dot %a, %b, %zero : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    %ph = arith.truncf %p : tensor<64x64xf32> to tensor<64x64xbf16>
    %q = tt.dot %ph, %b, %zero : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    %r = tt.dot %a, %ph, %zero : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    %s = arith.addf %q, %r : tensor<64x64xf32>
    tt.return %s : tensor<64x64xf32>
  }
  // CHECK-LABEL: tt.func @c_is_a_boundary
  // CHECK: test.chain = array<i32: 0, 0, 0, 0>
  // CHECK: test.chain = array<i32: 1, 0, 0, 0>
  // CHECK: test.chain = array<i32: 0, 0, 1, 0>
  tt.func @c_is_a_boundary(%a: tensor<64x64xbf16>, %b: tensor<64x64xbf16>, %count: index, %cond: i1) -> tensor<64x64xf32> {
    %zero = arith.constant dense<0.0> : tensor<64x64xf32>
    %p = tt.dot %a, %b, %zero : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    %q = tt.dot %a, %b, %p : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    %qh = arith.truncf %q : tensor<64x64xf32> to tensor<64x64xbf16>
    %r = tt.dot %qh, %b, %zero : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    tt.return %r : tensor<64x64xf32>
  }
  // CHECK-LABEL: tt.func @view_and_elementwise
  // CHECK: test.chain = array<i32: 0, 1, 0, 0>
  // CHECK: test.chain = array<i32: 0, 0, 0, 1>
  tt.func @view_and_elementwise(%a: tensor<64x64xbf16>, %b: tensor<64x64xbf16>, %count: index, %cond: i1) -> tensor<64x64xf32> {
    %zero = arith.constant dense<0.0> : tensor<64x64xf32>
    %p = tt.dot %a, %b, %zero : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    %t = tt.trans %p {order = array<i32: 1, 0>} : tensor<64x64xf32> -> tensor<64x64xf32>
    %s = arith.addf %t, %zero : tensor<64x64xf32>
    %sh = arith.truncf %s : tensor<64x64xf32> to tensor<64x64xbf16>
    %r = tt.dot %a, %sh, %zero : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    tt.return %r : tensor<64x64xf32>
  }
  // CHECK-LABEL: tt.func @loop_result_slots
  // CHECK: test.chain = array<i32: 1, 0, 0, 0>
  // CHECK: test.chain = array<i32: 0, 0, 1, 0>
  // CHECK: test.chain = array<i32: 0, 0, 0, 0>
  tt.func @loop_result_slots(%a: tensor<64x64xbf16>, %b: tensor<64x64xbf16>, %count: index, %cond: i1) -> tensor<64x64xf32> {
    %zero = arith.constant dense<0.0> : tensor<64x64xf32>
    %p = tt.dot %a, %b, %zero : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %loop:2 = scf.for %i = %c0 to %count step %c1 iter_args(%x = %p, %y = %zero) -> (tensor<64x64xf32>, tensor<64x64xf32>) {
      scf.yield %x, %y : tensor<64x64xf32>, tensor<64x64xf32>
    }
    %lh = arith.truncf %loop#0 : tensor<64x64xf32> to tensor<64x64xbf16>
    %rh = arith.truncf %loop#1 : tensor<64x64xf32> to tensor<64x64xbf16>
    %q = tt.dot %lh, %b, %zero : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    %r = tt.dot %rh, %b, %zero : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    %s = arith.addf %q, %r : tensor<64x64xf32>
    tt.return %s : tensor<64x64xf32>
  }
  // CHECK-LABEL: tt.func @yield_to_consumer
  // CHECK: test.chain = array<i32: 0, 1, 0, 0>
  // CHECK: test.chain = array<i32: 0, 0, 0, 1>
  tt.func @yield_to_consumer(%a: tensor<64x64xbf16>, %b: tensor<64x64xbf16>, %count: index, %cond: i1) -> tensor<64x64xf32> {
    %zero = arith.constant dense<0.0> : tensor<64x64xf32>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %loop = scf.for %i = %c0 to %count step %c1 iter_args(%x = %zero) -> (tensor<64x64xf32>) {
      %p = tt.dot %a, %b, %x : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
      scf.yield %p : tensor<64x64xf32>
    }
    %lh = arith.truncf %loop : tensor<64x64xf32> to tensor<64x64xbf16>
    %r = tt.dot %a, %lh, %zero : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    tt.return %r : tensor<64x64xf32>
  }
  // CHECK-LABEL: tt.func @loop_iter_argument
  // CHECK: test.chain = array<i32: 1, 0, 0, 0>
  // CHECK: test.chain = array<i32: 0, 0, 1, 0>
  tt.func @loop_iter_argument(%a: tensor<64x64xbf16>, %b: tensor<64x64xbf16>, %count: index, %cond: i1) -> tensor<64x64xf32> {
    %zero = arith.constant dense<0.0> : tensor<64x64xf32>
    %p = tt.dot %a, %b, %zero : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %loop:2 = scf.for %i = %c0 to %count step %c1 iter_args(%x = %p, %acc = %zero) -> (tensor<64x64xf32>, tensor<64x64xf32>) {
      %xh = arith.truncf %x : tensor<64x64xf32> to tensor<64x64xbf16>
      %q = tt.dot %xh, %b, %acc : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
      scf.yield %x, %q : tensor<64x64xf32>, tensor<64x64xf32>
    }
    tt.return %loop#1 : tensor<64x64xf32>
  }
  // CHECK-LABEL: tt.func @if_result_slots
  // CHECK: test.chain = array<i32: 0, 1, 0, 0>
  // CHECK: test.chain = array<i32: 0, 0, 0, 0>
  // CHECK: test.chain = array<i32: 0, 0, 0, 1>
  tt.func @if_result_slots(%a: tensor<64x64xbf16>, %b: tensor<64x64xbf16>, %count: index, %cond: i1) -> tensor<64x64xf32> {
    %zero = arith.constant dense<0.0> : tensor<64x64xf32>
    %r:2 = scf.if %cond -> (tensor<64x64xf32>, tensor<64x64xf32>) {
      %p = tt.dot %a, %b, %zero : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
      scf.yield %p, %zero : tensor<64x64xf32>, tensor<64x64xf32>
    } else {
      scf.yield %zero, %zero : tensor<64x64xf32>, tensor<64x64xf32>
    }
    %rh = arith.truncf %r#1 : tensor<64x64xf32> to tensor<64x64xbf16>
    %q = tt.dot %rh, %b, %zero : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    %lh = arith.truncf %r#0 : tensor<64x64xf32> to tensor<64x64xbf16>
    %s = tt.dot %a, %lh, %zero : tensor<64x64xbf16> * tensor<64x64xbf16> -> tensor<64x64xf32>
    tt.return %s : tensor<64x64xf32>
  }
}
