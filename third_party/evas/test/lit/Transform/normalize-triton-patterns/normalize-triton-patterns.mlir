// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --ev-normalize-triton-patterns -split-input-file %s | FileCheck %s

// A pointer-based true branch with a passthrough false branch is represented
// as a zero-or-one-trip loop for downstream pointer analysis.
// CHECK-LABEL: tt.func @normalize_pointer_if
// CHECK-NOT: scf.if
// CHECK: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK: %[[ONE:.*]] = arith.constant 1 : index
// CHECK: %[[UPPER:.*]] = arith.select %{{.*}}, %[[ONE]], %[[ZERO]] : index
// CHECK: %[[RESULT:.*]] = scf.for %{{.*}} = %[[ZERO]] to %[[UPPER]] step %[[ONE]] iter_args(%{{.*}} = %{{.*}}) -> (f32)
// CHECK:   tt.addptr
// CHECK:   scf.yield %{{.*}} : f32
module {
  tt.func @normalize_pointer_if(%condition: i1, %base: !tt.ptr<f32>,
                                %offset: i32, %initial: f32) -> f32 {
    %result = scf.if %condition -> f32 {
      %ptr = tt.addptr %base, %offset : !tt.ptr<f32>, i32
      %value = tt.load %ptr : !tt.ptr<f32>
      scf.yield %value : f32
    } else {
      scf.yield %initial : f32
    }
    tt.return %result : f32
  }
}

// -----

// An if without pointer work is outside this pass's normalization contract.
// CHECK-LABEL: tt.func @keep_non_pointer_if
// CHECK: scf.if
module {
  tt.func @keep_non_pointer_if(%condition: i1, %lhs: f32,
                               %rhs: f32) -> f32 {
    %result = scf.if %condition -> f32 {
      %sum = arith.addf %lhs, %rhs : f32
      scf.yield %sum : f32
    } else {
      scf.yield %lhs : f32
    }
    tt.return %result : f32
  }
}

// -----

// Pointer results are deliberately retained: downstream lowering would still
// need to merge two possible base pointers.
// CHECK-LABEL: tt.func @keep_pointer_result_if
// CHECK: scf.if
module {
  tt.func @keep_pointer_result_if(%condition: i1, %base: !tt.ptr<f32>,
                                  %offset: i32) -> !tt.ptr<f32> {
    %result = scf.if %condition -> !tt.ptr<f32> {
      %ptr = tt.addptr %base, %offset : !tt.ptr<f32>, i32
      scf.yield %ptr : !tt.ptr<f32>
    } else {
      scf.yield %base : !tt.ptr<f32>
    }
    tt.return %result : !tt.ptr<f32>
  }
}
