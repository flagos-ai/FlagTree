// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --expand-tt-ops -split-input-file %s | FileCheck %s
// RUN: triton-opt --triton-to-evas -split-input-file %s | FileCheck %s --check-prefix=FULL

// A scalar reduction feeding arithmetic and a for bound must stay scalar.
// CHECK-LABEL: @reduce_loop
// CHECK: %[[R:.*]] = "tt.reduce"
// CHECK: %[[N:.*]] = tensor.extract %[[R]][%{{.*}}] : tensor<1xi32>
// CHECK: arith.addi %[[N]], {{.*}} : i32
// CHECK: arith.index_cast {{.*}} : i32 to index
// CHECK: scf.for
module {
  tt.func @reduce_loop(%input: tensor<16xi32>, %out: !tt.ptr<i32>) {
    %n = "tt.reduce"(%input) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %sum = arith.addi %a, %b : i32
      tt.reduce.return %sum : i32
    }) : (tensor<16xi32>) -> i32
    %one = arith.constant 1 : i32
    %bound = arith.addi %n, %one : i32
    %upper = arith.index_cast %bound : i32 to index
    %zero = arith.constant 0 : index
    %step = arith.constant 1 : index
    scf.for %i = %zero to %upper step %step {
      tt.store %out, %n : !tt.ptr<i32>
    }
    tt.return
  }
}

// -----

// CHECK-LABEL: @extract_vector_element
// CHECK: tensor.extract {{.*}} : tensor<16xi32>
module {
  tt.func @extract_vector_element(%input: tensor<16xi32>, %out: !tt.ptr<i32>) {
    %zero = arith.constant 0 : index
    %first = tensor.extract %input[%zero] : tensor<16xi32>
    tt.store %out, %first : !tt.ptr<i32>
    tt.return
  }
}

// -----

// FULL-LABEL: @if_result_bound(
// FULL: emitc.call_opaque "__evas_read_scalar_i32"
// FULL: scf.for
// CHECK-LABEL: @if_result_bound(
// CHECK: tensor.extract
// CHECK: scf.for
module {
  tt.func @if_result_bound(%input: tensor<16xi32>, %out: !tt.ptr<i32>, %iterations: i32, %condition: i1) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %n = scf.if %condition -> i32 {
      %reduced = "tt.reduce"(%input) <{axis = 0 : i32}> ({
      ^bb0(%a: i32, %b: i32):
        %v = arith.addi %a, %b : i32
        tt.reduce.return %v : i32
      }) : (tensor<16xi32>) -> i32
      scf.yield %reduced : i32
    } else {
      scf.yield %one : i32
    }
    scf.for %j = %zero to %n step %one : i32 {
      tt.store %out, %j : !tt.ptr<i32>
    }
    tt.return
  }
}

// -----

// FULL-LABEL: @loop_result_bound(
// FULL: emitc.call_opaque "__evas_read_scalar_i32"
// FULL: scf.for
// CHECK-LABEL: @loop_result_bound(
// CHECK: tensor.extract
// CHECK: scf.for
module {
  tt.func @loop_result_bound(%input: tensor<16xi32>, %out: !tt.ptr<i32>, %iterations: i32, %condition: i1) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %zero_index = arith.constant 0 : index
    %one_index = arith.constant 1 : index
    %limit = arith.index_cast %iterations : i32 to index
    %n = scf.for %i = %zero_index to %limit step %one_index iter_args(%value = %zero) -> i32 {
      %reduced = "tt.reduce"(%input) <{axis = 0 : i32}> ({
      ^bb0(%a: i32, %b: i32):
        %v = arith.addi %a, %b : i32
        tt.reduce.return %v : i32
      }) : (tensor<16xi32>) -> i32
      scf.yield %reduced : i32
    }
    scf.for %j = %zero to %n step %one : i32 {
      tt.store %out, %j : !tt.ptr<i32>
    }
    tt.return
  }
}

// -----

// CHECK-LABEL: @while_condition
// CHECK: tensor.extract
// CHECK: scf.condition
module {
  tt.func @while_condition(%input: tensor<16xi32>, %limit: i32) -> i32 {
    %zero = arith.constant 0 : i32
    %r = scf.while (%v = %zero) : (i32) -> i32 {
      %n = "tt.reduce"(%input) <{axis = 0 : i32}> ({
      ^bb0(%a: i32, %b: i32):
        %sum = arith.addi %a, %b : i32
        tt.reduce.return %sum : i32
      }) : (tensor<16xi32>) -> i32
      %condition = arith.cmpi slt, %n, %limit : i32
      scf.condition(%condition) %v : i32
    } do {
    ^bb0(%v: i32):
      scf.yield %v : i32
    }
    tt.return %r : i32
  }
}

// -----

// CHECK-LABEL: @scalar_return
// CHECK: tensor.extract
// CHECK: tt.return {{.*}} : i32
module {
  tt.func @scalar_return(%input: tensor<16xi32>) -> i32 {
    %n = "tt.reduce"(%input) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %sum = arith.addi %a, %b : i32
      tt.reduce.return %sum : i32
    }) : (tensor<16xi32>) -> i32
    tt.return %n : i32
  }
}

// -----

// The value flows through a loop init/iter_arg and has scalar and tensor users.
// CHECK-LABEL: @carried_bound_and_tensor
// CHECK: %[[VALUE:.*]] = tensor.extract
// CHECK: scf.for {{.*}} iter_args({{.*}} = %[[VALUE]]) -> (i32)
// CHECK: tt.splat {{.*}} : i32 -> tensor<16xi32>
// CHECK: scf.for
module {
  tt.func @carried_bound_and_tensor(%input: tensor<16xi32>, %out: !tt.ptr<i32>, %iterations: i32) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %r = "tt.reduce"(%input) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %sum = arith.addi %a, %b : i32
      tt.reduce.return %sum : i32
    }) : (tensor<16xi32>) -> i32
    %final = scf.for %i = %zero to %iterations step %one iter_args(%bound = %r) -> (i32) : i32 {
      %vector = tt.splat %bound : i32 -> tensor<16xi32>
      %base = tt.splat %out : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
      %offsets = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
      %ptrs = tt.addptr %base, %offsets : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
      tt.store %ptrs, %vector : tensor<16x!tt.ptr<i32>>
      scf.for %j = %zero to %bound step %one : i32 {
        tt.store %out, %j : !tt.ptr<i32>
      }
      scf.yield %bound : i32
    }
    tt.return
  }
}

// -----

// A floating reduction may pass through math before becoming an integer bound.
// CHECK-LABEL: @math_bound
// CHECK: %[[SCALAR:.*]] = tensor.extract
// CHECK: math.floor %[[SCALAR]] : f32
// CHECK: arith.fptosi {{.*}} : f32 to i32
// CHECK: scf.for
module {
  tt.func @math_bound(%input: tensor<16xf32>, %out: !tt.ptr<i32>) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %r = "tt.reduce"(%input) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %sum = arith.addf %a, %b : f32
      tt.reduce.return %sum : f32
    }) : (tensor<16xf32>) -> f32
    %rounded = math.floor %r : f32
    %bound = arith.fptosi %rounded : f32 to i32
    scf.for %j = %zero to %bound step %one : i32 {
      tt.store %out, %j : !tt.ptr<i32>
    }
    tt.return
  }
}
