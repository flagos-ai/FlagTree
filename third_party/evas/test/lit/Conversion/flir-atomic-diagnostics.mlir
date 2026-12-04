// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// RUN: triton-opt --triton-to-evas --split-input-file --verify-diagnostics --mlir-print-ir-after-failure %s -o /dev/null
// Reject before pointer lowering, including when dumping failed IR.
module {
  tt.func @atomic_add(%base: !tt.ptr<f32>) {
    %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %p = tt.splat %base : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %ptr = tt.addptr %p, %r : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %one = arith.constant dense<1.0> : tensor<16xf32>
    %mask = arith.constant dense<true> : tensor<16xi1>
    // expected-error @+1 {{EVAS FLIR does not support atomic operations yet}}
    %old = tt.atomic_rmw fadd, acq_rel, gpu, %ptr, %one, %mask : (tensor<16x!tt.ptr<f32>>, tensor<16xf32>, tensor<16xi1>) -> tensor<16xf32>
    tt.return
  }
}

// -----
module {
  tt.func @atomic_cas(%base: !tt.ptr<i32>, %old: i32, %new: i32) {
    // expected-error @+1 {{EVAS FLIR does not support atomic operations yet}}
    %r = tt.atomic_cas acq_rel, gpu, %base, %old, %new : (!tt.ptr<i32>, i32, i32) -> i32
    tt.return
  }
}

// -----
module {
  tt.func @scalar_atomic(%base: !tt.ptr<i32>, %value: i32) {
    // expected-error @+1 {{EVAS FLIR does not support atomic operations yet}}
    %r = tt.atomic_rmw add, acq_rel, gpu, %base, %value : (!tt.ptr<i32>, i32) -> i32
    tt.return
  }
}
