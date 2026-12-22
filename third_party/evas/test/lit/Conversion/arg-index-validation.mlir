// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --evas-triton-arith-to-linalg --split-input-file --verify-diagnostics %s

// -----

// Tagged reductions must satisfy the arg-index lowering contract.

module {
  tt.func @tagged(%a: tensor<16xf32>, %out: !tt.ptr<f32>) {
    // expected-error @+1 {{requires two operands and two results}}
    %r = "tt.reduce"(%a) <{axis = 0 : i32}> ({
    ^bb0(%x: f32, %y: f32):
      %sum = arith.addf %x, %y : f32
      tt.reduce.return %sum : f32
    }) {evas.reduce_kind = "argmax"} : (tensor<16xf32>) -> f32
    tt.store %out, %r : !tt.ptr<f32>
    tt.return
  }
}

// -----

module {
  tt.func @live(%a: tensor<16xf32>, %indices: tensor<16xi32>, %out: !tt.ptr<f32>) {
    %range = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %zero = arith.constant 0.0 : f32
    // expected-error @+1 {{requires an unused value result}}
    %r:2 = "tt.reduce"(%a, %range) <{axis = 0 : i32}> ({
    ^bb0(%x: f32, %i: i32, %y: f32, %j: i32):
      %sum = arith.addf %x, %y : f32
      %idx = arith.addi %i, %j : i32
      tt.reduce.return %sum, %idx : f32, i32
    }) {evas.reduce_kind = "argmax"} : (tensor<16xf32>, tensor<16xi32>) -> (f32, i32)
    tt.store %out, %r#0 : !tt.ptr<f32>
    tt.return
  }
}

// -----

module {
  tt.func @body(%a: tensor<16xf32>, %indices: tensor<16xi32>, %out: !tt.ptr<f32>) {
    %range = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %zero = arith.constant 0.0 : f32
    // expected-error @+1 {{requires the matching tie-break-left combiner}}
    %r:2 = "tt.reduce"(%a, %range) <{axis = 0 : i32}> ({
    ^bb0(%x: f32, %i: i32, %y: f32, %j: i32):
      %sum = arith.addf %x, %y : f32
      %idx = arith.addi %i, %j : i32
      tt.reduce.return %sum, %idx : f32, i32
    }) {evas.reduce_kind = "argmax"} : (tensor<16xf32>, tensor<16xi32>) -> (f32, i32)
    tt.store %out, %zero : !tt.ptr<f32>
    tt.return
  }
}

// -----

module {
  tt.func @indices(%a: tensor<16xf32>, %indices: tensor<16xi32>, %out: !tt.ptr<f32>) {
    %range = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %zero = arith.constant 0.0 : f32
    // expected-error @+1 {{requires zero-based axis indices}}
    %r:2 = "tt.reduce"(%a, %indices) <{axis = 0 : i32}> ({
    ^bb0(%x: f32, %i: i32, %y: f32, %j: i32):
      %sum = arith.addf %x, %y : f32
      %idx = arith.addi %i, %j : i32
      tt.reduce.return %sum, %idx : f32, i32
    }) {evas.reduce_kind = "argmax"} : (tensor<16xf32>, tensor<16xi32>) -> (f32, i32)
    tt.store %out, %zero : !tt.ptr<f32>
    tt.return
  }
}

// -----

module {
  tt.func @kind(%a: tensor<16xf32>, %indices: tensor<16xi32>, %out: !tt.ptr<f32>) {
    %range = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %zero = arith.constant 0.0 : f32
    // expected-error @+1 {{must be argmax or argmin}}
    %r:2 = "tt.reduce"(%a, %range) <{axis = 0 : i32}> ({
    ^bb0(%x: f32, %i: i32, %y: f32, %j: i32):
      %sum = arith.addf %x, %y : f32
      %idx = arith.addi %i, %j : i32
      tt.reduce.return %sum, %idx : f32, i32
    }) {evas.reduce_kind = "bogus"} : (tensor<16xf32>, tensor<16xi32>) -> (f32, i32)
    tt.store %out, %zero : !tt.ptr<f32>
    tt.return
  }
}

// -----

// A zero splat is not the index sequence for an axis longer than one.
module {
  tt.func @zero_on_long_axis(%a: tensor<2xf32>, %out: !tt.ptr<i32>) {
    %indices = arith.constant dense<0> : tensor<2xi32>
    // expected-error @+1 {{requires zero-based axis indices}}
    %r:2 = "tt.reduce"(%a, %indices) <{axis = 0 : i32}> ({
    ^bb0(%x: f32, %i: i32, %y: f32, %j: i32):
      %sum = arith.addf %x, %y : f32
      %idx = arith.addi %i, %j : i32
      tt.reduce.return %sum, %idx : f32, i32
    }) {evas.reduce_kind = "argmax"} : (tensor<2xf32>, tensor<2xi32>) -> (f32, i32)
    tt.store %out, %r#1 : !tt.ptr<i32>
    tt.return
  }
}

// -----

// The only valid index of a singleton axis is zero.
module {
  tt.func @nonzero_singleton_index(%a: tensor<1xf32>, %out: !tt.ptr<i32>) {
    %indices = arith.constant dense<1> : tensor<1xi32>
    // expected-error @+1 {{requires zero-based axis indices}}
    %r:2 = "tt.reduce"(%a, %indices) <{axis = 0 : i32}> ({
    ^bb0(%x: f32, %i: i32, %y: f32, %j: i32):
      %sum = arith.addf %x, %y : f32
      %idx = arith.addi %i, %j : i32
      tt.reduce.return %sum, %idx : f32, i32
    }) {evas.reduce_kind = "argmin"} : (tensor<1xf32>, tensor<1xi32>) -> (f32, i32)
    tt.store %out, %r#1 : !tt.ptr<i32>
    tt.return
  }
}
